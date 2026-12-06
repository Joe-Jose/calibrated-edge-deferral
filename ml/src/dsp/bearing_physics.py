"""Bearing kinematics and the line-resolvability paper check (PHASE1_SPEC sec 14.2). Reads no data.

A fault line is resolvable only if its distance to every interfering line exceeds the uncertainty of where
the fault line sits (rolling-element slip, 1-2% textbook) plus the Hann main-lobe half width (2 bins).
Interferers: shaft harmonics k * f_r (on Paderborn's synchronous PMSM the supply lines 4 f_r and 8 f_r are
shaft harmonics too) and the other fault family's harmonics.

    python -m ml.src.dsp.bearing_physics > runs/line_resolvability.log
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Geometry:
    name: str
    n_balls: int
    ball_d_mm: float
    pitch_d_mm: float
    contact_deg: float = 0.0


# Paderborn test bearing (type 6203). NOT IN REPO: the values commonly cited for the PU dataset; verify them
# against the PU documentation before citing.
PU_6203 = Geometry("PU 6203", 8, 6.75, 28.55, 0.0)
PU_SHAFT_HZ = {"N09": 15.0, "N15": 25.0}  # 900 / 1500 rpm operating conditions (file-name prefix)

SLIP = 0.02          # rolling-element slip bound used for the check (textbook 1-2%)
LOBE_BINS = 2.0      # Hann main-lobe half width in bins
F_MAX_HZ = 420.0     # top of the envelope channel (k = 129 at 3.255 Hz/bin)
RECORDS_S = (0.3072, 1.536, 4.0, np.inf)  # V2 window, 5-window burst, a 4 s record, infinite record


def fault_orders(g: Geometry) -> dict:
    """Fault frequencies as multiples of the shaft rate."""
    r = g.ball_d_mm / g.pitch_d_mm * np.cos(np.deg2rad(g.contact_deg))
    return {"BPFO": g.n_balls / 2 * (1 - r), "BPFI": g.n_balls / 2 * (1 + r)}


def resolvability(g: Geometry, f_r: float, record_s: float, slip: float = SLIP, lobe_bins: float = LOBE_BINS,
                  f_max: float = F_MAX_HZ, harmonics: int = 3) -> dict:
    """Per fault family: fundamental, nearest interferer, gap and the separation needed; PASS iff all pass."""
    df = 0.0 if np.isinf(record_s) else 1.0 / record_s
    orders = fault_orders(g)
    shaft = [(f"{k}*f_r", k * f_r, False) for k in range(1, int(f_max // f_r) + 1)]
    rows = {}
    for name, order in orders.items():
        f = order * f_r
        other = [n for n in orders if n != name][0]
        lines = shaft + [(f"{m}*{other}", m * orders[other] * f_r, True) for m in range(1, harmonics + 1)]
        label, f_i, is_fault = min(lines, key=lambda t: abs(t[1] - f))
        need = slip * (f + (f_i if is_fault else 0.0)) + lobe_bins * df
        gap = abs(f - f_i)
        rows[name] = {"f_hz": f, "nearest": label, "nearest_hz": f_i, "gap_hz": gap, "need_hz": need,
                      "pass": bool(gap > need)}
    return {"f_r": f_r, "record_s": record_s, "df_hz": df, "rows": rows,
            "pass": all(r["pass"] for r in rows.values())}


def main():
    g = PU_6203
    o = fault_orders(g)
    print(f"=== Line-resolvability paper check (spec sec 14.2) | {g.name}: {g.n_balls} balls, d {g.ball_d_mm} mm, "
          f"D {g.pitch_d_mm} mm, contact {g.contact_deg} deg (NOT IN REPO; verify) ===")
    print(f"Fault orders: BPFO {o['BPFO']:.4f} x f_r, BPFI {o['BPFI']:.4f} x f_r | slip bound {SLIP:.0%}, "
          f"Hann lobe {LOBE_BINS:.0f} bins, interferers = shaft harmonics <= {F_MAX_HZ:.0f} Hz + other fault family")
    print(f"{'rpm':>5s} {'record':>8s} {'bin Hz':>7s} | {'fault':5s} {'f Hz':>7s} {'nearest':>9s} {'at Hz':>7s} "
          f"{'gap Hz':>7s} {'need Hz':>8s} verdict")
    verdicts = []
    for cond, f_r in PU_SHAFT_HZ.items():
        for rec in RECORDS_S:
            res = resolvability(g, f_r, rec)
            verdicts.append(res["pass"])
            for name, r in res["rows"].items():
                print(f"{f_r * 60:5.0f} {('inf' if np.isinf(rec) else f'{rec:.4g} s'):>8s} {res['df_hz']:7.3f} | "
                      f"{name:5s} {r['f_hz']:7.2f} {r['nearest']:>9s} {r['nearest_hz']:7.2f} {r['gap_hz']:7.2f} "
                      f"{r['need_hz']:8.2f} {'PASS' if r['pass'] else 'FAIL'}")
    cross = abs(o["BPFI"] * PU_SHAFT_HZ["N09"] - o["BPFO"] * PU_SHAFT_HZ["N15"])
    print(f"Speed-blind aliasing: BPFI at 900 rpm {o['BPFI'] * 15:.2f} Hz vs BPFO at 1500 rpm {o['BPFO'] * 25:.2f} Hz "
          f"(gap {cross:.2f} Hz = {cross / (13333.333 / 4096):.2f} V2 bins)")
    print(f"VERDICT PU 6203: {'PASS' if all(verdicts) else 'FAIL'} ({sum(verdicts)}/{len(verdicts)} speed x record "
          f"cases resolvable) | KP08 rig insert: TBD (geometry not measured)")


if __name__ == "__main__":
    main()
