"""Deployed IIS3DWB decimation chain (PHASE1_SPEC sec 14.5): 26.667 kHz int16 -> /2 half-band FIR -> 13.333 kHz.

The /2 filter is the one `resample_poly(x, 1, 2)` designs by default (41-tap Kaiser(5) windowed sinc, cutoff
fs/4, every second tap zero), so its response tracks the training chain `resample_poly(x_64k, 5, 24)` (481-tap
Kaiser(5), same relative transition width). On the device it runs in Q15 integers, so Python and C++ agree
bit for bit (firmware/main/dsp_decim.cc).

Q15 algorithm (zero history at reset; output n is centred on input 2n, i.e. available once input 2n + 20 is in):
    y[n] = (sum_j hq[j] * x[2n + 20 - j] + 2**14) >> 15,   x[i < 0] = 0
"""
import numpy as np
from scipy.signal import butter, firwin, resample_poly, sosfilt

FS_IN = 64000.0
TRAIN_UP_DOWN = (5, 24)                  # 64 kHz -> 13.333 kHz (build_paderborn, profile wideband)
SENSOR_UP_DOWN = (5, 12)                 # 64 kHz -> 26.667 kHz: stand-in for the IIS3DWB ODR
FS_SENSOR = FS_IN * 5 / 12
N_TAPS = 41
DELAY = (N_TAPS - 1) // 2                # input samples
Q_SHIFT = 15
COUNTS_PEAK = 8192                       # simulated sensor quantization: file peak at 1/4 int16 full scale
LPF1_HZ = 6300.0                         # IIS3DWB LPF1 (sensitivity model only: 2nd-order Butterworth, assumed)


def halfband_taps() -> np.ndarray:
    """Float taps: exactly scipy's default resample_poly(., 1, 2) design."""
    return firwin(N_TAPS, 0.5, window=("kaiser", 5.0))


def q15_taps() -> np.ndarray:
    """int32 taps round-half-up(h * 2^15); the mathematically zero taps stay exactly 0."""
    return np.floor(halfband_taps() * (1 << Q_SHIFT) + 0.5).astype(np.int32)


def decimate2_q15(x: np.ndarray, hq: np.ndarray = None) -> np.ndarray:
    """Q15 /2 decimator over a whole stream with zero initial history. x: int16. Returns int32 outputs
    n = 0 .. (len(x) - 1 - DELAY) // 2."""
    hq = q15_taps() if hq is None else hq
    assert x.dtype == np.int16
    xp = np.concatenate([np.zeros(DELAY, np.int64), x.astype(np.int64)])
    acc = np.convolve(xp, hq.astype(np.int64), mode="valid")[::2]  # acc[n] = sum_j hq[j] xp[2n + 40 - j]
    assert np.abs(acc).max(initial=0) < 2**31, "int32 accumulator overflow"
    return ((acc + (1 << (Q_SHIFT - 1))) >> Q_SHIFT).astype(np.int32)


class Decim2Stream:
    """Chunked form of decimate2_q15 (same state machine as the C++ Decim2): push any chunk size."""

    def __init__(self, hq: np.ndarray = None):
        self.hq = (q15_taps() if hq is None else hq).astype(np.int64)
        self.reset()

    def reset(self):
        self.hist = np.zeros(N_TAPS, np.int64)  # newest sample last
        self.count = 0

    def push(self, x: np.ndarray) -> np.ndarray:
        out = []
        for v in x.astype(np.int64):
            self.hist = np.roll(self.hist, -1)
            self.hist[-1] = v
            i = self.count
            self.count += 1
            if i >= DELAY and (i - DELAY) % 2 == 0:
                acc = int(np.dot(self.hq[::-1], self.hist))  # sum_j hq[j] * x[i - j]
                out.append((acc + (1 << (Q_SHIFT - 1))) >> Q_SHIFT)
        return np.array(out, np.int32)


def training_chain(vib_64k: np.ndarray) -> np.ndarray:
    up, down = TRAIN_UP_DOWN
    return resample_poly(vib_64k, up=up, down=down).astype(np.float32)  # as build_paderborn


def sensor_stream(vib_64k: np.ndarray, lpf1: bool = False) -> np.ndarray:
    up, down = SENSOR_UP_DOWN
    x = resample_poly(vib_64k, up=up, down=down)
    if lpf1:
        x = sosfilt(butter(2, LPF1_HZ, fs=FS_SENSOR, output="sos"), x)
    return x


def to_counts(x: np.ndarray, peak: int = COUNTS_PEAK) -> tuple:
    """int16 sensor counts with the file peak at `peak` counts; returns (counts, scale)."""
    scale = peak / float(np.max(np.abs(x)))
    return np.clip(np.round(x * scale), -32768, 32767).astype(np.int16), scale


def deployed_chain_float(vib_64k: np.ndarray) -> np.ndarray:
    return resample_poly(sensor_stream(vib_64k), up=1, down=2).astype(np.float32)


def deployed_chain_q15(vib_64k: np.ndarray, lpf1: bool = False) -> tuple:
    """(int32 13.333 kHz stream aligned with training_chain, counts scale)."""
    counts, scale = to_counts(sensor_stream(vib_64k, lpf1))
    return decimate2_q15(counts), scale
