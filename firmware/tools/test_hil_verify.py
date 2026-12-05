"""Host-only tests of the Mode A HIL framing (no board, no QEMU): pytest firmware/tools"""
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hil_verify as H  # noqa: E402


class BytesPort:
    """read(n) returns up to n bytes, b'' when empty (like pyserial with a timeout)."""

    def __init__(self, data: bytes = b""):
        self.buf = bytearray(data)

    def read(self, n: int) -> bytes:
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out


class MockDevice:
    """Parses request frames written by the host and answers like firmware/main/hil_protocol.cc."""

    def __init__(self, prefix: bytes = b"", corrupt: bool = False, seq_offset: int = 0):
        self.rx, self.tx = BytesPort(), BytesPort(prefix)
        self.corrupt, self.seq_offset = corrupt, seq_offset

    def write(self, data: bytes) -> int:
        self.rx.buf += data
        ftype, payload = H.read_frame(self.rx, timeout=1.0)
        (seq,) = struct.unpack("<H", payload[:2])
        if ftype in (H.INFER, H.INFER_DUMP):
            x = np.frombuffer(payload[2:], "<f4")
            assert len(x) == H.N_SAMPLES
            q = np.clip(np.round(x[: H.N_Q] * 10), -128, 127).astype(np.int8)
            S = x[: H.N_Q].reshape(2, 128).astype("<f4")
        else:
            q = np.frombuffer(payload[2:], np.int8)
            assert len(q) == H.N_Q
            S = None
        logits = [int(q[0]), int(q[1]), int(q[2])]
        resp = H.RESP.pack(seq + self.seq_offset, 0, *logits, 1.5, 1234, 567, 200000, 190000)
        if ftype == H.INFER_DUMP:
            resp += S.tobytes() + q.tobytes()
        frame = bytearray(H.build_frame(ftype | 0x80, resp))
        if self.corrupt:
            frame[10] ^= 0xFF
        self.tx.buf += frame
        return len(data)

    def read(self, n: int) -> bytes:
        return self.tx.read(n)


def test_crc16_check_value():
    assert H.crc16_ccitt(b"123456789") == 0x29B1  # CRC-16/CCITT-FALSE; firmware checks the same at boot


def test_infer_frame_layout():
    x = np.arange(H.N_SAMPLES, dtype=np.float32)
    f = H.build_infer(7, x)
    assert f[:4] == H.MAGIC and f[4] == H.VERSION and f[5] == H.INFER
    assert struct.unpack("<H", f[6:8])[0] == 2 + 4 * H.N_SAMPLES == len(f) - 10
    assert struct.unpack("<H", f[8:10])[0] == 7
    assert np.array_equal(np.frombuffer(f[10:-2], "<f4"), x)
    assert struct.unpack("<H", f[-2:])[0] == H.crc16_ccitt(f[:-2])
    assert H.build_infer(7, x, dump=True)[5] == H.INFER_DUMP
    assert len(H.build_infer_q(1, np.zeros(H.N_Q, np.int8))) == 8 + 2 + H.N_Q + 2


def test_roundtrip_infer_dump_and_q():
    dev = MockDevice()
    c = H.HilClient(dev, timeout=1.0)
    x = np.linspace(-1, 1, H.N_SAMPLES, dtype=np.float32)
    r = c.infer(x, dump=True)
    assert r["seq"] == 1 and r["type"] == H.INFER_DUMP and r["status"] == 0
    assert r["S"].shape == (2, 128) and np.array_equal(r["S"].ravel(), x[: H.N_Q])
    assert r["q"].dtype == np.int8 and r["q"].shape == (H.N_Q,)
    assert (r["dsp_us"], r["cnn_us"], r["free_internal"], r["min_free_internal"]) == (1234, 567, 200000, 190000)
    assert r["margin"] == pytest.approx(1.5)
    q = np.arange(-128, 128, dtype=np.int8)
    r = c.infer_q(q)
    assert r["seq"] == 2 and r["logits"].tolist() == [-128, -127, -126] and "S" not in r


def test_resync_after_boot_log_and_partial_magic():
    junk = b"BOOT V2 edge firmware\r\nHIL READY\r\n\xA5\x5A\x56\x00\xA5\xA5\x5A"
    dev = MockDevice(prefix=junk)
    r = H.HilClient(dev, timeout=1.0).infer_q(np.ones(H.N_Q, np.int8))
    assert r["logits"].tolist() == [1, 1, 1]


def test_bad_crc_rejected():
    with pytest.raises(H.FrameError, match="CRC"):
        H.HilClient(MockDevice(corrupt=True), timeout=1.0).infer_q(np.zeros(H.N_Q, np.int8))


def test_seq_mismatch_rejected():
    with pytest.raises(H.FrameError, match="seq"):
        H.HilClient(MockDevice(seq_offset=1), timeout=1.0).infer_q(np.zeros(H.N_Q, np.int8))


def test_device_error_frame():
    port = BytesPort(H.build_frame(H.ERROR, struct.pack("<HB", 0, 1)))
    with pytest.raises(H.FrameError, match="BAD_CRC"):
        H.parse_response(*H.read_frame(port, timeout=1.0))


def test_truncated_frame_times_out():
    frame = H.build_frame(H.INFER_Q | 0x80, b"\x00" * H.RESP.size)
    with pytest.raises(TimeoutError):
        H.read_frame(BytesPort(frame[:-5]), timeout=0.2)


def test_wrong_payload_length_rejected():
    with pytest.raises(H.FrameError, match="payload"):
        H.parse_response(H.INFER | 0x80, b"\x00" * (H.RESP.size + 1))
