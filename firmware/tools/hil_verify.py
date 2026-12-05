"""Mode A HIL host: stream golden raw windows to the ESP32-S3 (or QEMU) and check parity.

Protocol: firmware/main/hil_protocol.h (keep in sync). Ports: a serial device (COM5, /dev/ttyACM0) or any
pyserial URL, e.g. socket://localhost:5555 for QEMU started with `-serial tcp::5555,server`.

Per golden window: INFER_Q (golden int8 input -> model-only logits) and INFER_DUMP (raw -> S, int8 input,
logits). Tolerances are the pre-registered ones (also in firmware/main/main.cc); never widened.

Usage: python firmware/tools/hil_verify.py --port socket://localhost:5555 --wait-ready
"""
import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np

MAGIC = b"\xA5\x5A\x56\x32"
VERSION = 1
INFER, INFER_DUMP, INFER_Q, ERROR = 0x01, 0x02, 0x03, 0xFF
STATUS = {0: "OK", 1: "BAD_CRC", 2: "BAD_FRAME", 3: "INFER_FAIL"}
N_SAMPLES, N_Q = 4096, 256
RESP = struct.Struct("<HB3bfIIII")  # seq, status, logits[3], margin, dsp_us, cnn_us, free, min_free (26 B)
TOL_S, TOL_Q_MATCH, TOL_Q_LSB, TOL_LOGIT_LSB = 1e-3, 0.99, 1, 1


class FrameError(Exception):
    pass


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF)."""
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def build_frame(ftype: int, payload: bytes) -> bytes:
    body = MAGIC + struct.pack("<BBH", VERSION, ftype, len(payload)) + payload
    return body + struct.pack("<H", crc16_ccitt(body))


def build_infer(seq: int, x: np.ndarray, dump: bool = False) -> bytes:
    x = np.asarray(x, "<f4")
    assert x.shape == (N_SAMPLES,), x.shape
    return build_frame(INFER_DUMP if dump else INFER, struct.pack("<H", seq) + x.tobytes())


def build_infer_q(seq: int, q: np.ndarray) -> bytes:
    q = np.asarray(q, np.int8)
    assert q.shape == (N_Q,), q.shape
    return build_frame(INFER_Q, struct.pack("<H", seq) + q.tobytes())


def _read_exact(ser, n: int, deadline: float) -> bytes:
    buf = b""
    while len(buf) < n:
        if time.monotonic() > deadline:
            raise TimeoutError(f"timeout: got {len(buf)}/{n} bytes")
        buf += ser.read(n - len(buf))
    return buf


def read_frame(ser, timeout: float = 10.0):
    """Skip any bytes (boot log, junk) until MAGIC, then return (type, payload). Raises FrameError on bad CRC."""
    deadline = time.monotonic() + timeout
    matched = 0
    while matched < 4:
        c = _read_exact(ser, 1, deadline)[0]
        matched = matched + 1 if c == MAGIC[matched] else (1 if c == MAGIC[0] else 0)
    hdr = _read_exact(ser, 4, deadline)
    ver, ftype, length = struct.unpack("<BBH", hdr)
    if ver != VERSION:
        raise FrameError(f"bad version {ver}")
    payload = _read_exact(ser, length, deadline)
    (crc,) = struct.unpack("<H", _read_exact(ser, 2, deadline))
    if crc != crc16_ccitt(MAGIC + hdr + payload):
        raise FrameError("bad CRC")
    return ftype, payload


def parse_response(ftype: int, payload: bytes) -> dict:
    if ftype == ERROR:
        seq, status = struct.unpack("<HB", payload[:3])
        raise FrameError(f"device error {STATUS.get(status, status)} (seq {seq})")
    if ftype not in (INFER | 0x80, INFER_DUMP | 0x80, INFER_Q | 0x80):
        raise FrameError(f"unexpected frame type 0x{ftype:02X}")
    seq, status, l0, l1, l2, margin, dsp_us, cnn_us, free, min_free = RESP.unpack(payload[: RESP.size])
    r = {"type": ftype & 0x7F, "seq": seq, "status": status, "logits": np.array([l0, l1, l2], np.int8),
         "margin": margin, "dsp_us": dsp_us, "cnn_us": cnn_us, "free_internal": free, "min_free_internal": min_free}
    if ftype == INFER_DUMP | 0x80:
        want = RESP.size + N_Q * 4 + N_Q
        if len(payload) != want:
            raise FrameError(f"dump payload {len(payload)} B, expected {want}")
        r["S"] = np.frombuffer(payload[RESP.size : RESP.size + N_Q * 4], "<f4").reshape(2, 128).copy()
        r["q"] = np.frombuffer(payload[RESP.size + N_Q * 4 :], np.int8).copy()
    elif len(payload) != RESP.size:
        raise FrameError(f"payload {len(payload)} B, expected {RESP.size}")
    return r


class HilClient:
    def __init__(self, ser, timeout: float = 30.0):
        self.ser, self.timeout, self.seq = ser, timeout, 0

    def _call(self, frame_fn, *args) -> dict:
        self.seq = (self.seq + 1) & 0xFFFF
        self.ser.write(frame_fn(self.seq, *args))
        r = parse_response(*read_frame(self.ser, self.timeout))
        if r["seq"] != self.seq or r["status"] != 0:
            raise FrameError(f"seq {r['seq']} status {r['status']} (sent seq {self.seq})")
        return r

    def infer(self, x, dump: bool = False) -> dict:
        return self._call(build_infer, x, dump)

    def infer_q(self, q) -> dict:
        return self._call(build_infer_q, q)


def wait_ready(ser, timeout: float) -> str:
    """Collect the boot log until 'HIL READY'; returns the text seen."""
    deadline, buf = time.monotonic() + timeout, b""
    while b"HIL READY" not in buf:
        if time.monotonic() > deadline:
            raise TimeoutError("no 'HIL READY' from device")
        buf += ser.read(256)
    time.sleep(0.5)  # device installs the port driver after the banner
    return buf.decode("ascii", "replace")


def verify(client: HilClient, g: dict) -> bool:
    n, ok_all = len(g["y"]), True
    s_worst, q_same, q_worst, lm_worst, le_worst, arg_ok = 0.0, 0, 0, 0, 0, 0
    print(" i  y meta                          | model-only dLSB | max|dS|   q_same q_maxd | e2e logits       dLSB argmax "
          "margin | dsp_us cnn_us free_int")
    for i in range(n):
        gl = g["logits_q"][i].astype(int)
        rm = client.infer_q(g["q_in"][i])
        re = client.infer(g["X"][i], dump=True)
        dm = int(np.max(np.abs(rm["logits"].astype(int) - gl)))
        de = int(np.max(np.abs(re["logits"].astype(int) - gl)))
        ds = float(np.max(np.abs(re["S"] - g["S"][i])))
        same = int((re["q"] == g["q_in"][i]).sum())
        dq = int(np.max(np.abs(re["q"].astype(int) - g["q_in"][i].astype(int))))
        am = int(np.argmax(re["logits"])) == int(np.argmax(gl))
        s_worst, q_same, q_worst = max(s_worst, ds), q_same + same, max(q_worst, dq)
        lm_worst, le_worst, arg_ok = max(lm_worst, dm), max(le_worst, de), arg_ok + am
        print(f"{i:2d} {int(g['y'][i]):2d} {str(g['meta'][i])[:29]:29s} | {dm:14d} | {ds:.3e} {same:3d}/256 {dq:6d} | "
              f"{str(re['logits'].tolist()):16s} {de:4d} {'ok' if am else 'MISMATCH':>6s} {re['margin']:6.3f} | "
              f"{re['dsp_us']:6d} {re['cnn_us']:6d} {re['free_internal']:8d}")
    q_frac = q_same / (n * N_Q)
    checks = [
        (f"S      max|dS| {s_worst:.3e} (tol {TOL_S:.0e})", s_worst <= TOL_S),
        (f"int8in identical {q_same}/{n * N_Q} = {q_frac:.4f} (tol >= {TOL_Q_MATCH}), max |dq| {q_worst} "
         f"(tol {TOL_Q_LSB})", q_frac >= TOL_Q_MATCH and q_worst <= TOL_Q_LSB),
        (f"model  max |dlogit| {lm_worst} LSB (tol {TOL_LOGIT_LSB})", lm_worst <= TOL_LOGIT_LSB),
        (f"e2e    max |dlogit| {le_worst} LSB (tol {TOL_LOGIT_LSB}), argmax {arg_ok}/{n}",
         le_worst <= TOL_LOGIT_LSB and arg_ok == n),
    ]
    for text, ok in checks:
        print(f"HIL {text} {'PASS' if ok else 'FAIL'}")
        ok_all &= ok
    print(f"HIL {n} windows {'PASS' if ok_all else 'FAIL'}")
    return ok_all


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="COMx, /dev/ttyACMx or a pyserial URL (socket://localhost:5555)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--golden", default=str(Path(__file__).resolve().parents[1] / "tests" / "v2_golden.npz"))
    ap.add_argument("--wait-ready", action="store_true", help="wait for 'HIL READY' (boot log) before streaming")
    ap.add_argument("--ready-timeout", type=float, default=120.0)
    ap.add_argument("--timeout", type=float, default=30.0, help="per-request response timeout (s)")
    args = ap.parse_args(argv)

    import serial  # pyserial

    with np.load(args.golden, allow_pickle=False) as z:
        g = {k: z[k] for k in z.files}
    print(f"golden {args.golden}: {len(g['y'])} windows, cfg_hash {g['cfg_hash']}, fold {int(g['fold'])}")
    ser = serial.serial_for_url(args.port, baudrate=args.baud, timeout=0.2)
    try:
        if args.wait_ready:
            boot = wait_ready(ser, args.ready_timeout)
            for line in boot.splitlines():
                if line.startswith(("BOOT", "MEM", "SELFTEST", "HIL")):
                    print(f"device> {line}")
        return 0 if verify(HilClient(ser, args.timeout), g) else 1
    finally:
        ser.close()


if __name__ == "__main__":
    sys.exit(main())
