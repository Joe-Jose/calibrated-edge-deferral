"""Path B bandwidth curve + pre-registered buy rule (PHASE1_SPEC sec 13). Reads OOF npz from runs/ only.

    python -m ml.src.models.report_bandwidth
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from ml.src.models import data as D
from ml.src.models.eval_machine_shift import load_runs, macro_f1, oof_summary
from ml.src.models.eval_phase1 import mf1_ci, paired_delta_ci, per_bearing_acc
from ml.src.models.train_cv import run_dir

MODEL = "E1-noRMS"
ROWS = [  # (label, arm, rate kHz)
    ("3.2k frozen (ADXL345)", "3k2", 3.2),
    ("3.2k V1 (log fix)", "v1", 3.2),
    ("3.2k v2_3k2 (CPW)", "v2_3k2", 3.2),
    ("6.667k v2_6k67 (CPW)", "v2_6k67", 6.667),
    ("13.333k V2 (CPW, locked)", "v2", 13.333),
]
SHOW_BEARINGS = ["K002", "KA15", "KI04", "KI14", "KI16"]
REF, CAND = "v2", "v2_6k67"  # buy rule: Delta = REF - CAND


def summarize(arm: str, folds: list, seeds: list) -> dict:
    cfg_hash = D.expected_cfg_hash(arm, D.data_dir(arm))
    runs = load_runs(run_dir(False, arm), folds, seeds, False, model=MODEL, cfg_hash=cfg_hash)
    s = oof_summary(runs, folds, seeds)
    s["acc"] = per_bearing_acc(runs, folds, seeds)
    s["ci"] = mf1_ci(s["win_cms"], s["classes"])
    s["cfg_hash"] = cfg_hash
    return s


def main():
    cfg = D.load_cfg()
    p1 = cfg["phase1"]
    folds = [sorted(p1["folds"][k]) for k in sorted(p1["folds"])]
    seeds, g0 = p1["seeds"], p1["gate_g0"]
    S = {arm: summarize(arm, folds, seeds) for _, arm, _ in ROWS}

    hdr = (f"{'Arm':26s} {'cfg_hash':12s} {'MF1':>15s} {'ensMF1 [95% CI]':>24s} {'worst':>6s} "
           f"{'fold MF1 f0/f1/f2':>20s} {'G0':>5s} | " + " ".join(f"{b:>5s}" for b in SHOW_BEARINGS))
    print("=== Bandwidth vs performance | E1-noRMS OOF, 3 bearing-disjoint folds x 3 seeds ===")
    print(hdr)
    out = []
    for label, arm, rate in ROWS:
        s = S[arm]
        mf1, worst, fm = s["win_pooled"].mean(), s["pooled_worst"].mean(), s["win_fold"].mean(0)
        ens = macro_f1(s["win_cms"].sum(0))
        meets = mf1 >= g0["min_mf1"] and worst >= g0["min_worst_recall"]
        print(f"{label:26s} {s['cfg_hash']:12s} {mf1:.4f}+/-{s['win_pooled'].std():.4f} "
              f"{ens:.4f} [{s['ci'][0]:.4f}, {s['ci'][1]:.4f}] {worst:6.4f} "
              f"{'/'.join(f'{v:.4f}' for v in fm):>20s} {'PASS' if meets else 'FAIL':>5s} | "
              + " ".join(f"{s['acc'][b]:5.3f}" for b in SHOW_BEARINGS))
        out.append({"arm": arm, "label": label, "rate_khz": rate, "cfg_hash": s["cfg_hash"], "mf1": mf1,
                    "mf1_std": s["win_pooled"].std(), "ens_mf1": ens, "ci_lo": s["ci"][0], "ci_hi": s["ci"][1],
                    "worst_recall": worst, **{f"mf1_fold{k}": v for k, v in enumerate(fm)}, "g0": meets,
                    **{f"acc_{b}": s["acc"][b] for b in sorted(s["acc"])}})

    print("\nDelta vs V2 (V2 - arm): per fold (seed means) | mean | paired bearing-bootstrap 95% CI of pooled ensMF1")
    for _, arm, _ in ROWS[:-1]:
        d = S[REF]["win_fold"].mean(0) - S[arm]["win_fold"].mean(0)
        lo, hi = paired_delta_ci(S[arm]["win_cms"], S[REF]["win_cms"], S[REF]["classes"])
        print(f"  {arm:8s} " + " / ".join(f"{v:+.4f}" for v in d) + f" | mean {d.mean():+.4f} | [{lo:+.4f}, {hi:+.4f}]")

    c = S[CAND]
    delta = float((S[REF]["win_fold"].mean(0) - c["win_fold"].mean(0)).mean())
    g0_pass = bool(c["win_pooled"].mean() >= g0["min_mf1"] and c["pooled_worst"].mean() >= g0["min_worst_recall"])
    outcome = ("C" if not g0_pass else "A" if delta < 0.04 else "B")
    buy = {"A": "6.667 kHz SPI sensor", "B": "IIS3DWB", "C": "IIS3DWB"}[outcome]
    print(f"\nBuy rule (spec sec 13.2): {CAND} G0 {'PASS' if g0_pass else 'FAIL'} "
          f"(MF1 {c['win_pooled'].mean():.4f} vs {g0['min_mf1']}, worst {c['pooled_worst'].mean():.4f} vs "
          f"{g0['min_worst_recall']}) | Delta = {delta:+.4f} (threshold 0.04) -> OUTCOME {outcome}: buy {buy}")

    path = D.ROOT / "runs" / "bandwidth_curve.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"Table written to {path}")


if __name__ == "__main__":
    main()
