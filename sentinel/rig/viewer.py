"""Live rig viewer (M1 bring-up scope): time waveforms + FFT per channel and the prototype virtual tach.

    python -m sentinel.rig.viewer --port COM7          # node in recording mode (view only, nothing saved)
    python -m sentinel.rig.viewer --synth --ramp        # synthetic node, speed profile
    python -m sentinel.rig.viewer --replay data/rig/<id>/stream.bin
    python -m sentinel.rig.record --session <id> --port COM7 --view   # record and view

Rows: ADXL345 (3 axes, g) | ACS712 (phase A, with the vtach f_e and harmonics marked) | INMP441 | RPM trace.
The ADXL345 spectrum marks 1X and the nominal 608ZZ BPFO/BPFI from the virtual-tach speed.
"""
from __future__ import annotations

import argparse
import threading
from collections import deque

import numpy as np

from sentinel import config
from sentinel.dsp.vtach import VtachResult, mv_to_amps, vtach_frame
from sentinel.rig import frame as fr

BPFO, BPFI = 2.574, 4.426  # 608ZZ nominal orders (plan §4.2); measured geometry replaces these at M1


class Ring:
    def __init__(self, cap: int, axes: int):
        self.buf = np.zeros((cap, axes), dtype=np.float64)
        self.n = 0
        self.fs = 0.0
        self.t_last_us = 0

    def push(self, x: np.ndarray, fs: float, t0_us: int) -> None:
        k = len(x)
        cap = len(self.buf)
        if k >= cap:
            self.buf[:] = x[-cap:]
        else:
            self.buf = np.roll(self.buf, -k, axis=0)
            self.buf[-k:] = x
        self.n += k
        self.fs = fs
        self.t_last_us = t0_us + int(k * 1e6 / fs)

    def last(self, m: int) -> np.ndarray:
        return self.buf[-min(m, self.n, len(self.buf)):]


class Buffers:
    """Thread-safe channel rings + virtual-tach history; no GUI (tested headless)."""

    def __init__(self, zero_mv: float | None = None):
        cfg = config.load()
        self.cfg = cfg
        self.zero_mv = zero_mv  # ACS712 sensor-side zero (cal_acs712.json); None = nominal
        self.lock = threading.Lock()
        fft = cfg["viewer"]["fft"]
        self.rings = {fr.CH_ADXL345: Ring(fft["adxl345"], 3), fr.CH_ACS712: Ring(max(fft["acs712"], 4096), 1),
                      fr.CH_INMP441: Ring(fft["inmp441"], 1)}
        self.rpm_hist: deque[tuple[float, float, bool]] = deque(maxlen=600)
        self.status: dict | None = None
        self.gaps = 0
        self._acs_since = 0

    def push(self, f: fr.Frame) -> None:
        with self.lock:
            if f.channel == fr.CH_STATUS:
                self.status = f.status()
                return
            r = self.rings.get(f.channel)
            if r is None:
                return
            self.gaps += bool(f.flags & fr.FLAG_GAP)
            r.push(f.samples().astype(np.float64), f.fs, f.t0_us)
            if f.channel == fr.CH_ACS712:
                self._acs_since += f.n
                n = self.cfg["vtach"]["frame"]
                if self._acs_since >= n and r.n >= n:  # one vtach frame per 2048 new samples
                    self._acs_since = 0
                    v = vtach_frame(mv_to_amps(r.last(n)[:, 0], self.zero_mv), r.fs)
                    self.rpm_hist.append((r.t_last_us * 1e-6, v.rpm, v.valid))
                    self.last_vtach = v

    last_vtach: VtachResult | None = None


def spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    x = x - x.mean()
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) * 2 / max(1, np.hanning(len(x)).sum())
    return np.fft.rfftfreq(len(x), 1 / fs), 20 * np.log10(X + 1e-9)


class Viewer:
    def __init__(self, zero_mv: float | None = None):
        self.b = Buffers(zero_mv)

    def push(self, f: fr.Frame) -> None:
        self.b.push(f)

    def setup(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(4, 2, figsize=(14, 10), gridspec_kw={"height_ratios": [1, 1, 1, 0.8]})
        fig.canvas.manager.set_window_title("Sentinel rig viewer")
        gs = ax[3, 0].get_gridspec()
        ax[3, 0].remove()
        ax[3, 1].remove()
        self.fig, self.ax, self.ax_rpm = fig, ax, fig.add_subplot(gs[3, :])
        return fig

    def render(self, _=None) -> None:
        ax, ax_rpm, b = self.ax, self.ax_rpm, self.b
        win_s = b.cfg["viewer"]["window_s"]
        g = b.cfg["adxl345"]["g_per_lsb"]
        with b.lock:
            snap = {c: (r.last(len(r.buf)).copy(), r.fs, r.n) for c, r in b.rings.items()}
            hist = list(b.rpm_hist)
            v = b.last_vtach
            status, gaps = b.status, b.gaps
        rows = [(fr.CH_ADXL345, "ADXL345 [g]", g), (fr.CH_ACS712, "ACS712 [A]", None), (fr.CH_INMP441, "INMP441", 1)]
        for i, (c, name, scale) in enumerate(rows):
            x, fs, n = snap[c]
            a_t, a_f = ax[i, 0], ax[i, 1]
            a_t.cla()
            a_f.cla()
            a_t.set_title(f"{name}  ({n} samples, fs {fs:g} Hz)", fontsize=9)
            if n == 0 or fs == 0:
                continue
            y = mv_to_amps(x, b.zero_mv) if scale is None else x * scale
            m = int(min(len(y), win_s * fs))
            t = np.arange(m) / fs
            for k in range(y.shape[1]):
                a_t.plot(t, y[-m:, k], lw=0.6, label="xyz"[k] if y.shape[1] == 3 else None)
            if y.shape[1] == 3:
                a_t.legend(loc="upper right", fontsize=7)
            f_hz, db = spectrum(y[:, -1] if c == fr.CH_ADXL345 else y[:, 0], fs)  # ADXL: Z (radial)
            a_f.plot(f_hz, db, lw=0.6)
            a_f.set_xlim(0, fs / 2)
            a_f.set_ylabel("dB", fontsize=8)
            if v is not None and v.valid:
                fr_hz = v.rpm / 60
                if c == fr.CH_ACS712:
                    for h in b.cfg["vtach"]["harmonics"]:
                        a_f.axvline(h * v.f_e, color="r", lw=0.8, ls="--")
                    a_f.set_title(f"f_e {v.f_e:.1f} Hz (harmonics 1/5/7 dashed)", fontsize=9)
                elif c == fr.CH_ADXL345:
                    for o, col in ((1, "r"), (BPFO, "g"), (BPFI, "m")):
                        a_f.axvline(o * fr_hz, color=col, lw=0.8, ls="--")
                    a_f.set_xlim(0, min(fs / 2, 10 * fr_hz))
                    a_f.set_title("Z spectrum: 1X red, BPFO green, BPFI magenta (nominal 608ZZ)", fontsize=9)
        ax_rpm.cla()
        if hist:
            th_, rp, ok = map(np.asarray, zip(*hist))
            ax_rpm.plot(th_ - th_[-1], np.where(ok, rp, np.nan), "b.-", ms=3, lw=0.6)
        ttl = "virtual tach: no data"
        if v is not None:
            ttl = (f"virtual tach  RPM {v.rpm:7.1f}   C {v.c_db:5.1f} dB   I_rms {v.i_rms:.3f} A   "
                   f"{'VALID' if v.valid else 'invalid'}   | device gap flags {gaps}")
        ax_rpm.set_title(ttl, fontsize=10)
        ax_rpm.set_xlabel("s (device time, relative)")
        ax_rpm.set_ylabel("RPM")
        self.fig.suptitle(f"status: {status}" if status else "waiting for STATUS frame", fontsize=7)

    def run_with_pump(self, pump_fn) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        stop = threading.Event()
        pump = threading.Thread(target=lambda: pump_fn(stop.is_set), daemon=True)
        pump.start()
        try:
            fig = self.setup()
            self._anim = FuncAnimation(fig, self.render, interval=250, cache_frame_data=False)
            fig.tight_layout()
            plt.show()
        finally:  # also on Ctrl+C: the caller closes stream.bin next, so the pump must be done writing
            stop.set()
            pump.join(timeout=5)


def main() -> None:
    from sentinel.rig import cal as calmod
    from sentinel.rig.record import add_source_args, load_cal, open_source, pump

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_args(ap)
    a = ap.parse_args()
    a.view = True
    cal = load_cal(a)
    _, chunks = open_source(a)
    v = Viewer(calmod.zero_mv(cal))
    v.run_with_pump(lambda st: pump(chunks, lambda f, raw: v.push(f), stop=st))


if __name__ == "__main__":
    main()
