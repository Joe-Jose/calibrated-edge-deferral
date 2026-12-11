"""Synthetic node: emits SNR1 frames exactly as the firmware recording mode does, so the base-station pipeline
(parser -> recorder -> viewer -> virtual tach) can be verified before any wiring. Never use as rig data.

Signals follow a speed profile (phase-continuous):
- ACS712: six-step-like phase current, harmonics 6k +- 1 with 1/m amplitude, a fixed PWM alias spur and noise,
  through the ACS712 + divider model to ADC-pin millivolts.
- ADXL345: 1X + 2X + a small BPFO-like line (608ZZ nominal 2.574X) + noise, 1 g on Z, 3.9 mg/LSB.
- INMP441: 7X electrical tone + 1X + broadband noise.

Run standalone to publish over MQTT (needs paho-mqtt):
    python -m sentinel.rig.synth --mqtt localhost --rpm 3000
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from sentinel import config
from sentinel.rig import frame as fr

SIX_STEP = (1, 5, 7, 11, 13, 17, 19)
BPFO_ORDER = 2.574


def rpm_profile(segments: list[tuple[float, float]]):
    """[(duration_s, rpm_at_end), ...] piecewise-linear from the first rpm; returns rpm(t)."""
    ts, rs = [0.0], [segments[0][1]]
    for d, r in segments:
        ts.append(ts[-1] + d)
        rs.append(r)
    return lambda t: np.interp(t, ts, rs)


class SynthNode:
    def __init__(self, rpm=3000.0, i_amp=0.6, seed=0, boot_id=1, t_start_us=1_000_000, profile=None, vib=1.0):
        cfg = config.load()
        self.p = cfg["motor"]["pole_pairs"]
        self.acs = cfg["acs712"]
        self.rng = np.random.default_rng(seed)
        self.boot_id = boot_id
        self.t_start_us = t_start_us
        self.i_amp = i_amp
        self.vib = vib  # 0 = motor off: no shaft-synchronous vibration
        self.profile = profile or (lambda t: np.full_like(t, rpm, dtype=np.float64))
        # (fs, samples per frame); frame sizes as in firmware sn_rig.c
        self.ch = {fr.CH_ADXL345: [cfg["adxl345"]["fs_hz"], 32], fr.CH_ACS712: [self.acs["fs_hz"], 256],
                   fr.CH_INMP441: [cfg["inmp441"]["fs_hz"], 256]}
        self.idx = {c: 0 for c in self.ch}      # samples emitted so far
        self.phase = {c: 0.0 for c in self.ch}  # shaft revolutions at the next sample
        self.seq = {c: 0 for c in self.ch}
        self.status_seq = 0
        self.t_s = 0.0                          # time generated so far

    def _shaft(self, c: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Shaft revolutions (cycles of 1X) and rpm for the next n samples of channel c."""
        fs = self.ch[c][0]
        t = (self.idx[c] + np.arange(n)) / fs
        rpm = self.profile(t)
        rev = self.phase[c] + np.concatenate([[0.0], np.cumsum(rpm[:-1] / 60.0 / fs)])
        self.phase[c] = rev[-1] + rpm[-1] / 60.0 / fs
        return rev, rpm

    def _block(self, c: int, n: int) -> np.ndarray:
        rev, _ = self._shaft(c, n)
        th = 2 * np.pi * rev
        r = self.rng
        if c == fr.CH_ACS712:
            fs = self.ch[c][0]
            el = self.p * th
            i = sum((1.0 / m) * np.sin(m * el) * (1 if k % 2 == 0 else -1) for k, m in enumerate(SIX_STEP))
            t = (self.idx[c] + np.arange(n)) / fs
            i = self.i_amp * i + 0.03 * np.sin(2 * np.pi * 1234.0 * t) + 0.02 * r.standard_normal(n)
            mv = (self.acs["vcc_zero_mv"] + self.acs["sens_mv_per_a"] * i) * self.acs["divider"]
            return np.rint(mv)[:, None]
        if c == fr.CH_ADXL345:
            g = 1 / 0.0039
            x = self.vib * 0.05 * g * np.sin(th) + self.vib * 0.02 * g * np.sin(2 * th + 0.3) + self.vib * 0.01 * g * np.sin(BPFO_ORDER * th)
            out = np.stack([x + 0.01 * g * r.standard_normal(n), 0.5 * x + 0.01 * g * r.standard_normal(n),
                            g + 0.8 * x + 0.01 * g * r.standard_normal(n)], axis=1)
            return np.rint(out)
        # INMP441: int16 full scale
        a = 2000 * np.sin(self.p * th) + 800 * np.sin(th) + 300 * r.standard_normal(n)
        return np.rint(a)[:, None]

    def frames_until(self, t_s: float) -> list[bytes]:
        """All frames whose last sample falls before t_s (seconds since start), time-ordered."""
        out = []
        for c, (fs, nf) in self.ch.items():
            while (self.idx[c] + nf) / fs <= t_s:
                t0 = self.t_start_us + round(self.idx[c] * 1e6 / fs)
                x = np.clip(self._block(c, nf), -32768, 32767)
                out.append((t0, fr.encode_samples(c, x, boot_id=self.boot_id, seq=self.seq[c], t0_us=t0,
                                                  fs_mhz=int(fs * 1000))))
                self.idx[c] += nf
                self.seq[c] += 1
        while self.status_seq + 1 <= t_s:  # 1 Hz status, like the firmware
            self.status_seq += 1
            t = self.t_start_us + self.status_seq * 1_000_000
            ch = {n: {"init": "ESP_OK", "frames": self.seq[c], "gaps": 0, "tx_drop": 0}
                  for n, c in (("adxl345", fr.CH_ADXL345), ("acs712", fr.CH_ACS712), ("inmp441", fr.CH_INMP441))}
            js = json.dumps({"fw": "synth", "boot_id": self.boot_id, "up_us": t,
                             "adxl_int1": 2 * self.seq[fr.CH_ADXL345],  # 2 watermark (16) edges per 32-sample frame
                             "adxl_int1_mode": "live", "adxl_int1_storms": 0,
                             "pins": "synthetic", "ch": ch}).encode()  # same fields as firmware sn_rig status_task
            out.append((t, fr.encode(fr.CH_STATUS, 0, 0, self.boot_id, self.status_seq - 1, t, 0, js)))
        self.t_s = t_s
        return [b for _, b in sorted(out, key=lambda z: z[0])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mqtt", required=True, help="broker host")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--dev", default="synth-01")
    ap.add_argument("--rpm", type=float, default=3000.0)
    ap.add_argument("--seconds", type=float, default=60.0)
    a = ap.parse_args()
    import paho.mqtt.client as mqtt  # optional dependency (sentinel/requirements.txt)

    cli = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=a.dev)
    cli.connect(a.mqtt, a.port)
    cli.loop_start()
    node, t0 = SynthNode(rpm=a.rpm), time.monotonic()
    while (t := time.monotonic() - t0) < a.seconds:
        for b in node.frames_until(t):
            cli.publish(f"sentinel/{a.dev}/raw", b, qos=1)
        time.sleep(0.02)
    cli.loop_stop()


if __name__ == "__main__":
    main()
