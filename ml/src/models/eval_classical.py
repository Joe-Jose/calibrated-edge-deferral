"""Frozen classical envelope baseline (PHASE1_SPEC sec 14.4): one fixed physics rule on the CPW envelope
channel of S, on the same 3 bearing-disjoint folds and OOF windows as the E1-noRMS Edge. Evaluated once.

Rule: peak height over a local median floor at the BPFO / BPFI harmonics 1-3 (speed from the operating
condition, PU 6203 geometry); Healthy if neither class score reaches tau. tau is the only fitted constant and is
chosen on each fold's 6 training bearings; held-out bearings are never used to fit anything.

    python -m ml.src.models.eval_classical > runs/classical_baseline.log
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ml.src.dsp.bearing_physics import PU_6203, PU_SHAFT_HZ, fault_orders
from ml.src.models import data as D
from ml.src.models.eval_machine_shift import confusion, load_runs, macro_f1, majority, oof_summary
from ml.src.models.eval_phase1 import mf1_ci, paired_delta_ci
from ml.src.models.train_cv import run_dir

# Frozen constants (spec sec 14.4)
HARMONICS = 3
SLIP = 0.02
FLOOR_HALF = 8
TAU_GRID = np.round(np.arange(0.0, 3.0 + 1e-9, 0.05), 2)
ARMS = [  # (label, arm, rate kHz); the last row is the primary comparison
    ("3.2k v2_3k2 (CPW)", "v2_3k2", 3.2),
    ("6.667k v2_6k67 (CPW)", "v2_6k67", 6.667),
    ("13.333k V2 (CPW)", "v2", 13.333),
]
PRIMARY = "v2"
MODEL = "E1-noRMS"
SHOW = ["K001", "K002", "K003", "KA04", "KA15", "KA16", "KI04", "KI14", "KI16"]


def shaft_hz(meta: np.ndarray) -> np.ndarray:
    """Nominal shaft rate per window from the operating condition in the file name (N09 / N15)."""
    out = np.empty(len(meta))
    for i, m in enumerate(meta):
        cond = str(m).split(":")[1][:3]
        assert cond in PU_SHAFT_HZ, f"unknown operating condition in {m!r}"
        out[i] = PU_SHAFT_HZ[cond]
    return out


def env_freqs(fs: float, win_len: int, n_bins: int = 128, first_bin: int = 2) -> np.ndarray:
    return (first_bin + np.arange(n_bins)) * (fs / win_len)


def peak_height(E: np.ndarray, half: int = FLOOR_HALF) -> np.ndarray:
    """E - running median over [i - half, i + half], the window clipped at both ends."""
    n = E.shape[1]
    pad = np.pad(E.astype(np.float64), ((0, 0), (half, half)), constant_values=np.nan)
    floor = np.nanmedian(sliding_window_view(pad, 2 * half + 1, axis=1), axis=2)
    assert floor.shape == E.shape and n == E.shape[1]
    return E - floor


def harmonic_bins(freqs: np.ndarray, f_fault: float, m: int) -> np.ndarray:
    target = m * f_fault
    df = freqs[1] - freqs[0]
    sel = np.flatnonzero(np.abs(freqs - target) <= max(SLIP * target, df / 2))
    assert len(sel), f"no bin near {target:.2f} Hz"
    return sel


def class_scores(S_env: np.ndarray, f_r: np.ndarray, freqs: np.ndarray, orders: dict = None) -> np.ndarray:
    """(N, 2) [s_OR, s_IR]: mean over harmonics 1..3 of the max peak height inside the slip window."""
    orders = orders or fault_orders(PU_6203)
    h = peak_height(S_env)
    out = np.empty((len(S_env), 2))
    for fr in np.unique(f_r):
        rows = f_r == fr
        for c, name in enumerate(("BPFO", "BPFI")):
            g = [h[np.ix_(rows, harmonic_bins(freqs, orders[name] * fr, m))].max(1) for m in range(1, HARMONICS + 1)]
            out[rows, c] = np.mean(g, axis=0)
    return out


def predict(scores: np.ndarray, tau: float) -> np.ndarray:
    pred = np.where(scores[:, 0] >= scores[:, 1], 1, 2)
    return np.where(scores.max(1) < tau, 0, pred)


def fit_tau(scores: np.ndarray, y: np.ndarray) -> tuple:
    """Grid value with the highest pooled MF1 on the given (training) rows; ties -> smallest tau."""
    f1 = np.array([macro_f1(confusion(y, predict(scores, t))) for t in TAU_GRID])
    best = int(np.argmax(f1))  # first maximum = smallest tau (grid ascending)
    return float(TAU_GRID[best]), float(f1[best])


def evaluate_arm(arm: str, cfg: dict) -> dict:
    ds = D.arm_dataset(cfg, arm)
    assert D.ARMS[arm]["env_offset"] == 2, "the rule is defined on the Hz envelope axis"
    data = D.load_features("train", arm=arm)
    y, meta, bearing = data["y"], data["meta"], data["bearing"]
    folds = D.frozen_folds(cfg)
    D.assert_matches_sgkf(y, bearing, folds)
    masks = D.build_folds(y, bearing, folds)
    freqs = env_freqs(float(ds["fs_target"]), int(ds["win_len"]))
    scores = class_scores(data["S"][:, 1], shaft_hz(meta), freqs)

    cfg_hash = D.expected_cfg_hash(arm, D.data_dir(arm))
    seeds = cfg["phase1"]["seeds"]
    edge = load_runs(run_dir(False, arm), folds, seeds, False, model=MODEL, cfg_hash=cfg_hash)

    taus, tr_f1, ys, preds, brgs, fold_mf1 = [], [], [], [], [], []
    for k, (tr_mask, va_mask) in enumerate(masks):
        tr = D.nonoverlap_indices(meta, tr_mask)
        va = D.nonoverlap_indices(meta, va_mask)
        assert not set(bearing[tr]) & set(folds[k]), "held-out bearing in the tau fit"
        assert np.array_equal(meta[va], edge[k, seeds[0]]["meta"]), f"fold {k}: OOF windows differ from the Edge's"
        tau, f1 = fit_tau(scores[tr], y[tr])
        p = predict(scores[va], tau)
        taus.append(tau), tr_f1.append(f1), ys.append(y[va]), preds.append(p), brgs.append(bearing[va])
        fold_mf1.append(macro_f1(confusion(y[va], p)))

    y_all, p_all, b_all = np.concatenate(ys), np.concatenate(preds), np.concatenate(brgs)
    bearings = sorted(b for f in folds for b in f)
    classes = np.array([int(y_all[b_all == b][0]) for b in bearings])
    cm = confusion(y_all, p_all)
    win_cms = np.stack([confusion(y_all[b_all == b], p_all[b_all == b]) for b in bearings])
    brg_pred = np.array([majority(p_all[b_all == b]) for b in bearings])
    edge_s = oof_summary(edge, folds, seeds)
    assert np.array_equal(edge_s["classes"], classes)
    d_fold = edge_s["win_fold"].mean(0) - np.array(fold_mf1)
    return {
        "arm": arm, "cfg_hash": cfg_hash, "taus": taus, "tau_train_mf1": tr_f1, "n_windows": int(len(y_all)),
        "mf1": macro_f1(cm), "worst": float(np.min(np.diag(cm) / np.maximum(cm.sum(1), 1))),
        "fold_mf1": fold_mf1, "ci": mf1_ci(win_cms, classes),
        "brg_mf1": macro_f1(confusion(classes, brg_pred)),
        "acc": {b: float(np.mean(p_all[b_all == b] == y_all[b_all == b])) for b in bearings},
        "pred_frac": {b: np.bincount(p_all[b_all == b], minlength=3) / np.sum(b_all == b) for b in bearings},
        "cm": cm, "edge_mf1": float(edge_s["win_pooled"].mean()), "edge_fold": edge_s["win_fold"].mean(0),
        "d_fold": d_fold, "d_mean": float(d_fold.mean()),
        "d_ci": paired_delta_ci(win_cms, edge_s["win_cms"], classes),  # CI of MF1(edge) - MF1(classical)
    }


def outcome(r: dict) -> str:
    if r["d_mean"] < 0.04:
        return "B (rule ties or beats the CNN)"
    return "A (CNN adds value over the rule)" if r["d_ci"][0] > 0 else "C (inconclusive)"


def main():
    cfg = D.load_cfg()
    g0 = cfg["phase1"]["gate_g0"]
    o = fault_orders(PU_6203)
    print(f"=== Frozen classical envelope baseline (spec sec 14.4) | PU 6203 BPFO {o['BPFO']:.4f} / BPFI "
          f"{o['BPFI']:.4f} x f_r | harmonics 1-{HARMONICS}, slip {SLIP:.0%}, floor median +-{FLOOR_HALF} bins, "
          f"tau grid {TAU_GRID[0]}..{TAU_GRID[-1]} step 0.05 fit on each fold's 6 training bearings ===")
    print("Same OOF windows as the E1-noRMS runs (asserted); deterministic, one run. Test / KB24 / KB27 never opened.")
    res = [evaluate_arm(arm, cfg) for _, arm, _ in ARMS]

    print(f"\n{'Arm':22s} {'cfg_hash':12s} {'MF1':>6s} {'[95% CI]':>18s} {'worst':>6s} {'fold MF1 f0/f1/f2':>20s} "
          f"{'brgMF1':>6s} {'G0':>5s} {'tau f0/f1/f2':>15s} | " + " ".join(f"{b:>5s}" for b in SHOW))
    for (label, _, _), r in zip(ARMS, res):
        meets = r["mf1"] >= g0["min_mf1"] and r["worst"] >= g0["min_worst_recall"]
        print(f"{label:22s} {r['cfg_hash']:12s} {r['mf1']:6.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] {r['worst']:6.4f} "
              f"{'/'.join(f'{v:.4f}' for v in r['fold_mf1']):>20s} {r['brg_mf1']:6.4f} {'meets' if meets else 'below':>5s} "
              f"{'/'.join(f'{t:.2f}' for t in r['taus']):>15s} | " + " ".join(f"{r['acc'][b]:5.3f}" for b in SHOW))
    print("(G0 is descriptive here; per-bearing = window accuracy)")

    print("\nPredicted-class fractions per held-out bearing [H, OR, IR]:")
    for (label, _, _), r in zip(ARMS, res):
        print(f"  {label:22s} " + " ".join(f"{b}:{'/'.join(f'{v:.2f}' for v in r['pred_frac'][b])}" for b in SHOW))
    print("tau training-bearing MF1 per fold: " + " | ".join(
        f"{a}: {'/'.join(f'{v:.4f}' for v in r['tau_train_mf1'])}" for (_, a, _), r in zip(ARMS, res)))

    print("\nDelta = same-arm E1-noRMS - classical: per fold (seed-mean Edge) | mean | paired bearing-bootstrap 95% CI")
    for (label, _, _), r in zip(ARMS, res):
        print(f"  {label:22s} Edge MF1 {r['edge_mf1']:.4f} vs rule {r['mf1']:.4f} | "
              + " / ".join(f"{v:+.4f}" for v in r["d_fold"]) + f" | mean {r['d_mean']:+.4f} | "
              f"[{r['d_ci'][0]:+.4f}, {r['d_ci'][1]:+.4f}]")
    p = res[[a for _, a, _ in ARMS].index(PRIMARY)]
    print(f"\nPRIMARY (13.333k, spec sec 14.4): Delta = {p['d_mean']:+.4f} (threshold 0.04), CI lower "
          f"{p['d_ci'][0]:+.4f} -> OUTCOME {outcome(p)}")
    print(f"Confusion (13.333k, rows true H/OR/IR, cols pred): {p['cm'].tolist()}")

    path = D.ROOT / "runs" / "classical_baseline.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "rate_khz", "cfg_hash", "mf1", "ci_lo", "ci_hi", "worst_recall", "mf1_fold0", "mf1_fold1",
                    "mf1_fold2", "brg_mf1", "tau_fold0", "tau_fold1", "tau_fold2", "edge_mf1", "delta_mean",
                    "delta_ci_lo", "delta_ci_hi", *[f"acc_{b}" for b in SHOW]])
        for (_, arm, rate), r in zip(ARMS, res):
            w.writerow([arm, rate, r["cfg_hash"], r["mf1"], *r["ci"], r["worst"], *r["fold_mf1"], r["brg_mf1"],
                        *r["taus"], r["edge_mf1"], r["d_mean"], *r["d_ci"], *[r["acc"][b] for b in SHOW]])
    print(f"Table written to {path}")


if __name__ == "__main__":
    main()
