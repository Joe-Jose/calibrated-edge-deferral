"""Sentinel raw-stream frame (SNR1): the wire format of recording mode (USB) and of MQTT `sentinel/<dev>/raw`.

Mirror of firmware/components/sn_frame/include/sn_frame.h. All fields little-endian.

    off  size  field
      0     4  magic  b"SNR1"
      4     1  version (1)
      5     1  channel (CH_*)
      6     1  n_axes  (interleaved axes per sample; 0 for STATUS)
      7     1  flags   (FLAG_*)
      8     4  boot_id
     12     4  seq     (per channel, +1 per frame)
     16     8  t0_us   (esp_timer time of the first sample)
     24     4  fs_mhz  (nominal sample rate x 1000)
     28     2  n       (samples per axis; payload bytes for STATUS)
     30     2  payload_len (bytes)
     32     L  payload (int16 LE samples, axis-interleaved; UTF-8 JSON for STATUS)
   32+L     4  crc32   (zlib CRC-32 of bytes [0, 32+L))
"""
from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAGIC = b"SNR1"
VERSION = 1
HDR = struct.Struct("<4sBBBBIIQIHH")
HDR_LEN = HDR.size  # 32
TRL_LEN = 4
MAX_PAYLOAD = 4096

CH_STATUS, CH_ADXL345, CH_ACS712, CH_INMP441, CH_IIS3DWB, CH_IRTACH = 0, 1, 2, 3, 4, 5
CH_NAMES = {CH_STATUS: "status", CH_ADXL345: "adxl345", CH_ACS712: "acs712", CH_INMP441: "inmp441",
            CH_IIS3DWB: "iis3dwb", CH_IRTACH: "irtach"}
FLAG_GAP = 0x01        # samples were lost before this frame (FIFO/DMA overrun or a dropped TX frame)
FLAG_UNCAL = 0x02      # ACS712: ADC calibration scheme unavailable, mV is a linear estimate

assert HDR_LEN == 32


def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


@dataclass
class Frame:
    channel: int
    n_axes: int
    flags: int
    boot_id: int
    seq: int
    t0_us: int
    fs_mhz: int
    n: int
    payload: bytes

    @property
    def fs(self) -> float:
        return self.fs_mhz / 1000.0

    def samples(self) -> np.ndarray:
        """(n, n_axes) int16 array; STATUS frames have no samples."""
        if self.channel == CH_STATUS:
            raise ValueError("STATUS frame has no samples")
        return np.frombuffer(self.payload, dtype="<i2").reshape(self.n, self.n_axes)

    def status(self) -> dict:
        return json.loads(self.payload.decode("utf-8"))


def encode(channel: int, n_axes: int, flags: int, boot_id: int, seq: int, t0_us: int, fs_mhz: int,
           payload: bytes, n: int | None = None) -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload too large")
    if n is None:
        n = len(payload) if channel == CH_STATUS else len(payload) // (2 * n_axes)
    head = HDR.pack(MAGIC, VERSION, channel, n_axes, flags, boot_id, seq, t0_us, fs_mhz, n, len(payload))
    body = head + payload
    return body + struct.pack("<I", crc32(body))


def encode_samples(channel: int, x: np.ndarray, *, boot_id: int, seq: int, t0_us: int, fs_mhz: int,
                   flags: int = 0) -> bytes:
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    return encode(channel, x.shape[1], flags, boot_id, seq, t0_us, fs_mhz, x.astype("<i2").tobytes(), n=x.shape[0])


def golden_frame() -> bytes:
    """Fixed frame shared with the firmware STREAM SELFTEST and the host-C test."""
    i = np.arange(4)
    x = np.stack([i * 100 - 150, -i, 256 + i], axis=1)
    return encode_samples(CH_ADXL345, x, boot_id=0x01020304, seq=7, t0_us=1234567890123, fs_mhz=3200000)


@dataclass
class ParserStats:
    frames: int = 0
    crc_errors: int = 0
    bad_headers: int = 0
    skipped_bytes: int = 0


class FrameParser:
    """Incremental, resynchronising parser. Feed arbitrary byte chunks; get whole CRC-valid frames.

    Bytes outside frames (boot text, partial frames, noise) are skipped and counted.
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self.stats = ParserStats()

    def feed(self, data: bytes) -> list[tuple[Frame, bytes]]:
        """Returns (frame, raw_bytes) pairs; raw_bytes is the exact wire frame (for verbatim logging)."""
        self._buf += data
        out = []
        buf = self._buf
        while True:
            i = buf.find(MAGIC)
            if i < 0:
                keep = 3  # a magic may straddle chunks
                drop = max(0, len(buf) - keep)
                self.stats.skipped_bytes += drop
                del buf[:drop]
                break
            if i:
                self.stats.skipped_bytes += i
                del buf[:i]
            if len(buf) < HDR_LEN:
                break
            (_, ver, ch, nax, flags, boot, seq, t0, fs, n, plen) = HDR.unpack_from(buf, 0)
            if ver != VERSION or plen > MAX_PAYLOAD or ch not in CH_NAMES or (
                    ch != CH_STATUS and (nax == 0 or plen != 2 * n * nax)):
                self.stats.bad_headers += 1
                self.stats.skipped_bytes += 1
                del buf[:1]
                continue
            total = HDR_LEN + plen + TRL_LEN
            if len(buf) < total:
                break
            body = bytes(buf[:HDR_LEN + plen])
            (crc,) = struct.unpack_from("<I", buf, HDR_LEN + plen)
            if crc != crc32(body):
                self.stats.crc_errors += 1
                self.stats.skipped_bytes += 1
                del buf[:1]
                continue
            raw = bytes(buf[:total])
            del buf[:total]
            self.stats.frames += 1
            out.append((Frame(ch, nax, flags, boot, seq, t0, fs, n, body[HDR_LEN:]), raw))
        return out


@dataclass
class ChannelTrack:
    """Continuity bookkeeping for one channel (drop detection for gate G-M1)."""
    frames: int = 0
    samples: int = 0
    seq_gaps: int = 0          # frames missing according to seq
    gap_flags: int = 0         # frames the device flagged with FLAG_GAP
    reboots: int = 0           # boot_id changes: data was lost, but seq restarts so seq_gaps cannot count it
    first_t0_us: int | None = None
    last_t0_us: int | None = None
    fs_nominal: float = 0.0
    _last_seq: int | None = field(default=None, repr=False)
    _last_boot: int | None = field(default=None, repr=False)
    _last_n: int = field(default=0, repr=False)

    def add(self, f: Frame) -> None:
        if self._last_seq is not None:
            if self._last_boot == f.boot_id:
                self.seq_gaps += (f.seq - self._last_seq - 1) & 0xFFFFFFFF
            else:
                self.reboots += 1
        self._last_seq, self._last_boot = f.seq, f.boot_id
        self.frames += 1
        self.gap_flags += bool(f.flags & FLAG_GAP)
        if f.channel != CH_STATUS:
            if self.first_t0_us is None:
                self.first_t0_us = f.t0_us
            self.last_t0_us = f.t0_us
            self.fs_nominal = f.fs
            self.samples += f.n
            self._last_n = f.n

    def summary(self) -> dict:
        d = {"frames": self.frames, "samples": self.samples, "seq_gaps": self.seq_gaps, "gap_flags": self.gap_flags,
             "reboots": self.reboots, "fs_nominal": self.fs_nominal}
        # fs estimate from device timestamps: samples before the last frame / time span (plan §4.1 step 6).
        if self.first_t0_us is not None and self.last_t0_us and self.last_t0_us > self.first_t0_us and self.frames > 1:
            span_s = (self.last_t0_us - self.first_t0_us) * 1e-6
            d["fs_measured"] = round((self.samples - self._last_n) / span_s, 3)
        return d


def read_file(path: str | Path) -> dict[str, dict]:
    """Load a recorded stream.bin into per-channel arrays.

    Returns {name: {"x": (N, axes) int16, "t0_us": [...], "n": [...], "fs": nominal, "frames": [...]}};
    "status" holds the decoded status dicts.
    """
    p = FrameParser()
    data = Path(path).read_bytes()
    chans: dict[str, dict] = {}
    for f, _ in p.feed(data):
        name = CH_NAMES[f.channel]
        if f.channel == CH_STATUS:
            chans.setdefault(name, {"items": []})["items"].append(f.status())
            continue
        c = chans.setdefault(name, {"blocks": [], "t0_us": [], "n": [], "seq": [], "flags": [], "fs": f.fs})
        c["blocks"].append(f.samples())
        c["t0_us"].append(f.t0_us)
        c["n"].append(f.n)
        c["seq"].append(f.seq)
        c["flags"].append(f.flags)
    for name, c in chans.items():
        if name != "status":
            c["x"] = np.concatenate(c.pop("blocks"), axis=0)
    chans["_parser"] = vars(p.stats)
    return chans
