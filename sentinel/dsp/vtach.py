"""Virtual tach (plan §4.1): shaft RPM from one BLDC phase current. Float reference for the future sn_vtach.

RPM = 60 * f_phase / p (p = 7). Per frame: de-mean, Hann, rFFT; harmonic-sum search over m in {1, 5, 7}
(six-step current carries 6k +- 1); parabolic sub-bin refinement on log|X|; confidence = peak over the
median floor of the search band (dB). Valid iff C >= C_min and I_rms >= I_off.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sentinel import config


@dataclass(frozen=True)
class VtachResult:
    rpm: float
    f_e: float       # electrical frequency (Hz)
    c_db: float      # confidence
    i_rms: float     # A, after the zero offset
    valid: bool


def mv_to_amps(mv: np.ndarray, zero_mv: float | None = None) -> np.ndarray:
    """ADC-pin millivolts (after the divider) -> phase amps. zero_mv = sensor-side zero (motor-off measurement)."""
    c = config.load()["acs712"]
    z = c["vcc_zero_mv"] if zero_mv is None else zero_mv
    return (np.asarray(mv, dtype=np.float64) / c["divider"] - z) / c["sens_mv_per_a"]


def vtach_frame(i_amps: np.ndarray, fs: float, cfg: dict | None = None, pole_pairs: int | None = None) -> VtachResult:
    full = config.load()
    v = cfg or full["vtach"]
    p = pole_pairs or full["motor"]["pole_pairs"]
    x = np.asarray(i_amps, dtype=np.float64)
    n = len(x)
    i_rms = float(np.sqrt(np.mean(x ** 2)))
    X = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n)))
    df = fs / n
    k_lo = max(1, int(np.ceil(v["f_min_hz"] / df)))
    k_hi = min(len(X) - 2, int(np.floor(v["f_max_hz"] / df)))
    k_ny = v["nyquist_frac"] * (fs / 2) / df
    ks = np.arange(k_lo, k_hi + 1)
    H = np.zeros(len(ks))
    for m in v["harmonics"]:
        km = np.rint(m * ks).astype(int)
        ok = km <= k_ny
        H[ok] += X[km[ok]]
    k = int(ks[np.argmax(H)])
    a, b, c = np.log(X[k - 1:k + 2] + 1e-12)
    den = a - 2 * b + c
    delta = 0.5 * (a - c) / den if den < 0 else 0.0
    f_e = (k + float(np.clip(delta, -0.5, 0.5))) * df
    floor = float(np.median(X[k_lo:k_hi + 1])) + 1e-12
    c_db = float(20 * np.log10(X[k] / floor + 1e-12))
    valid = c_db >= v["c_min_db"] and i_rms >= v["i_off_a"]
    return VtachResult(rpm=60.0 * f_e / p, f_e=f_e, c_db=c_db, i_rms=i_rms, valid=bool(valid))


def is_stationary(rpms: list[float], tol: float | None = None) -> bool:
    """Window is stationary iff (max - min) / mean <= tol (plan §4.1 step 5)."""
    tol = config.load()["vtach"]["stationary_tol"] if tol is None else tol
    r = np.asarray(rpms, dtype=np.float64)
    return len(r) > 0 and r.mean() > 0 and (r.max() - r.min()) / r.mean() <= tol
