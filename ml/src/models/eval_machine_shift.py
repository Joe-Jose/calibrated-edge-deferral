"""Gate G-M: does window-level deferral break per machine? (PHASE1_SPEC sec 4.4 / 6)."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from ml.src.models import data as D
from ml.src.models.train_cv import run_dir

CLASS_NAMES = ("H", "OR", "IR")
STATS = ("acc", "err_auroc", "cw_share", "lac_cov", "lac_size", "r_b", "r_target", "defer_rate")


def load_runs(path: Path, folds: list, seeds: list, smoke: bool) -> dict:
    """{(fold, seed): arrays} for all E1 runs, checked for mutual consistency."""
    files = {(k, s): path / f"E1_f{k}_s{s}.npz" for k in range(len(folds)) for s in seeds}
    missing = [p.name for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing OOF files in {path}: {missing}")
    runs = {}
    for (k, s), p in files.items():
        with np.load(p, allow_pickle=False) as z:
            r = {key: z[key] for key in z.files}
        assert str(r["model"]) == "E1" and int(r["fold"]) == k and int(r["seed"]) == s, f"{p.name}: wrong run"
        assert bool(r["smoke"]) == smoke, f"{p.name}: smoke={bool(r['smoke'])}, expected {smoke}"
        assert str(r["cfg_hash"]) == ("synthetic" if smoke else D.FROZEN_CFG_HASH), f"{p.name}: cfg_hash"
        assert sorted(set(r["bearing"].tolist())) == folds[k], f"{p.name}: held-out bearings != frozen fold"
        assert np.isfinite(r["logits"]).all(), f"{p.name}: non-finite logits"
        runs[k, s] = r
    for (k, s), r in runs.items():
        assert np.array_equal(r["meta"], runs[k, seeds[0]]["meta"]), f"fold {k}: window order differs by seed"
        assert np.array_equal(r["y"], runs[k, seeds[0]]["y"]), f"fold {k}: labels differ by seed"
    return runs


def margins(logits: np.ndarray) -> np.ndarray:
    top = np.sort(logits, axis=1)
    return top[:, -1] - top[:, -2]


def conformal_qhat(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest calibration score (inf if that exceeds n)."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))
    return float(np.inf) if k > n else float(np.sort(scores)[k - 1])


def bearing_stats(logits, y, cal_logits, cal_y, gm: dict) -> dict:
    """G-M statistics of one held-out bearing; every threshold comes from the calibration folds."""
    m, m_cal = margins(logits), margins(cal_logits)
    err, err_cal = logits.argmax(1) != y, cal_logits.argmax(1) != cal_y
    n_err, n_ok = int(err.sum()), int((~err).sum())

    enough = min(n_err, n_ok) >= gm["min_count_for_auroc"]
    auroc = float(roc_auc_score(err, -m)) if enough else np.nan
    cw = float(np.mean(m[err] > np.percentile(m_cal, gm["confident_wrong_pct"]))) if n_err else np.nan

    # LAC split-CP: nonconformity 1 - p_y at T=1
    cal_scores = 1.0 - softmax(cal_logits.astype(np.float64), axis=1)[np.arange(len(cal_y)), cal_y]
    qhat = conformal_qhat(cal_scores, gm["alpha"])
    in_set = (1.0 - softmax(logits.astype(np.float64), axis=1)) <= qhat

    # Defer the lowest-margin windows; threshold = budget quantile on the calibration folds
    theta = np.quantile(m_cal, gm["deferral_budget"])
    defer, defer_cal = m <= theta, m_cal <= theta

    return {
        "acc": float(np.mean(~err)),
        "err_auroc": auroc,
        "cw_share": cw,
        "lac_cov": float(np.mean(in_set[np.arange(len(y)), y])),
        "lac_size": float(in_set.sum(1).mean()),
        "r_b": float(np.mean(err & ~defer)),
        "r_target": float(np.mean(err_cal & ~defer_cal)),
        "defer_rate": float(np.mean(defer)),
    }


def gate_verdict(cov: np.ndarray, auroc: np.ndarray, gm: dict) -> tuple:
    """(verdict, failing-bearing mask). NaN AUROC (NA) never counts as a failure."""
    cov, auroc = np.asarray(cov, float), np.asarray(auroc, float)
    low_auroc = np.nan_to_num(auroc, nan=1.0) < gm["err_auroc_floor"]
    failing = (cov < gm["confirmed_cov_below"]) | low_auroc
    if failing.sum() >= gm["confirmed_min_bearings"]:
        return "CONFIRMED", failing
    near_nominal = np.abs(cov - (1 - gm["alpha"])) <= gm["null_cov_tolerance"] + 1e-12
    if np.all(near_nominal & ~low_auroc):
        return "NULL", failing
    return "INCONCLUSIVE", failing


def confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.bincount(3 * y + pred, minlength=9).reshape(3, 3)


def macro_f1(cm: np.ndarray) -> float:
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.divide(2 * np.diag(cm), denom, out=np.zeros(3), where=denom > 0)))


def majority(pred: np.ndarray) -> int:
    return int(np.bincount(pred, minlength=3).argmax())  # ties -> lowest class index


def bootstrap_ci(cms: np.ndarray, classes: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple:
    """95% CI of Macro-F1, resampling bearings with replacement within each class. cms: (B, 3, 3)."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(classes == c) for c in range(3)]
    vals = [
        macro_f1(cms[np.concatenate([rng.choice(g, len(g)) for g in groups])].sum(0)) for _ in range(n_boot)
    ]
    return tuple(np.percentile(vals, [2.5, 97.5]))


def fmt(x: float) -> str:
    return "NA" if np.isnan(x) else f"{x:.4f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="read the synthetic smoke outputs")
    args = ap.parse_args(argv)

    cfg = D.load_cfg()
    gm, seeds, folds = cfg["phase1"]["gate_gm"], cfg["phase1"]["seeds"], D.frozen_folds(cfg)
    runs = load_runs(run_dir(args.smoke), folds, seeds, args.smoke)

    bearings = sorted(b for f in folds for b in f)
    fold_of = {b: k for k, f in enumerate(folds) for b in f}
    label_of = {b: int(runs[fold_of[b], seeds[0]]["y"][runs[fold_of[b], seeds[0]]["bearing"] == b][0])
                for b in bearings}
    n_windows = {b: int((runs[fold_of[b], seeds[0]]["bearing"] == b).sum()) for b in bearings}

    table = np.full((len(seeds), len(bearings), len(STATS)), np.nan)
    for i, s in enumerate(seeds):
        for k in range(len(folds)):
            cal_logits = np.concatenate([runs[j, s]["logits"] for j in range(len(folds)) if j != k])
            cal_y = np.concatenate([runs[j, s]["y"] for j in range(len(folds)) if j != k])
            r = runs[k, s]
            for b in folds[k]:
                sel = r["bearing"] == b
                st = bearing_stats(r["logits"][sel], r["y"][sel], cal_logits, cal_y, gm)
                table[i, bearings.index(b)] = [st[name] for name in STATS]

    # Median over seeds, ignoring NA seeds (all-NA stays NA)
    med = np.array([[np.median(c[~np.isnan(c)]) if (~np.isnan(c)).any() else np.nan for c in row.T]
                    for row in table.transpose(1, 0, 2)])
    col = {name: med[:, j] for j, name in enumerate(STATS)}
    na_seeds = np.isnan(table[:, :, STATS.index("err_auroc")]).sum(0)
    verdict, failing = gate_verdict(col["lac_cov"], col["err_auroc"], gm)

    tag = "SMOKE: synthetic data, numbers and verdict are meaningless" if args.smoke \
        else f"cfg_hash={D.FROZEN_CFG_HASH}"
    print(f"=== Gate G-M | E1 3.2 kHz | {tag} ===")
    print(f"Per held-out bearing, median over seeds {seeds}. Thresholds from the other two folds (same seed).")
    print(f"LAC alpha={gm['alpha']}; margin-deferral budget={gm['deferral_budget']:.0%}; "
          f"cw = share of errors above the calibration p{gm['confident_wrong_pct']} margin.")
    head = (f"{'bearing':8}{'cls':>4}{'fold':>5}{'n':>6}{'acc':>8}{'errAUROC':>9}{'cw':>8}{'LACcov':>8}"
            f"{'size':>7}{'R_b':>8}{'target':>8}{'defer':>8}  flag")
    print(head)
    for i, b in enumerate(bearings):
        flags = []
        if col["lac_cov"][i] < gm["confirmed_cov_below"]:
            flags.append("cov")
        if col["err_auroc"][i] < gm["err_auroc_floor"]:
            flags.append("auroc")
        if na_seeds[i]:
            flags.append(f"AUROC-NA {na_seeds[i]}/{len(seeds)} seeds")
        v = {name: col[name][i] for name in STATS}
        print(f"{b:8}{CLASS_NAMES[label_of[b]]:>4}{fold_of[b]:>5}{n_windows[b]:>6}{fmt(v['acc']):>8}"
              f"{fmt(v['err_auroc']):>9}{fmt(v['cw_share']):>8}{fmt(v['lac_cov']):>8}{v['lac_size']:>7.3f}"
              f"{fmt(v['r_b']):>8}{fmt(v['r_target']):>8}{fmt(v['defer_rate']):>8}  {','.join(flags)}")

    # --- Macro-F1: per seed, then summarised; CI from seed-mean logits ---
    win_pooled, brg_level = [], []
    win_fold = np.zeros((len(seeds), len(folds)))
    worst_rec = np.zeros((len(seeds), len(folds)))
    for i, s in enumerate(seeds):
        y = np.concatenate([runs[k, s]["y"] for k in range(len(folds))])
        pred = np.concatenate([runs[k, s]["logits"].argmax(1) for k in range(len(folds))])
        brg = np.concatenate([runs[k, s]["bearing"] for k in range(len(folds))])
        win_pooled.append(macro_f1(confusion(y, pred)))
        brg_level.append(macro_f1(confusion(np.array([label_of[b] for b in bearings]),
                                            np.array([majority(pred[brg == b]) for b in bearings]))))
        for k in range(len(folds)):
            cm = confusion(runs[k, s]["y"], runs[k, s]["logits"].argmax(1))
            win_fold[i, k] = macro_f1(cm)
            worst_rec[i, k] = np.min(np.diag(cm) / np.maximum(cm.sum(1), 1))

    mean_logits = np.concatenate([np.mean([runs[k, s]["logits"] for s in seeds], axis=0)
                                  for k in range(len(folds))])
    y = np.concatenate([runs[k, seeds[0]]["y"] for k in range(len(folds))])
    brg = np.concatenate([runs[k, seeds[0]]["bearing"] for k in range(len(folds))])
    pred = mean_logits.argmax(1)
    classes = np.array([label_of[b] for b in bearings])
    win_cms = np.stack([confusion(y[brg == b], pred[brg == b]) for b in bearings])
    brg_cms = np.stack([confusion(np.array([label_of[b]]), np.array([majority(pred[brg == b])]))
                        for b in bearings])

    print("\nPer fold (mean +/- std over seeds):")
    for k in range(len(folds)):
        print(f"  fold {k} {folds[k]}: window MF1 {win_fold[:, k].mean():.4f} +/- {win_fold[:, k].std():.4f} "
              f"| worst-class recall {worst_rec[:, k].mean():.4f}")
    for label, per_seed, cms in (("Window-level ", win_pooled, win_cms), ("Bearing-level", brg_level, brg_cms)):
        lo, hi = bootstrap_ci(cms, classes)
        print(f"{label} Macro-F1 (pooled): {np.mean(per_seed):.4f} +/- {np.std(per_seed):.4f} over seeds | "
              f"seed-mean logits {macro_f1(cms.sum(0)):.4f}, bearing-bootstrap 95% CI [{lo:.4f}, {hi:.4f}]")
    print("  (bearing-level = majority vote per bearing, n=9 decisions)")

    out_csv = run_dir(True) / "gate_gm.csv" if args.smoke else D.ROOT / "runs" / "gate_gm.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bearing", "class", "fold", "n_windows", *STATS, "auroc_na_seeds", "failing", "verdict"])
        for i, b in enumerate(bearings):
            w.writerow([b, CLASS_NAMES[label_of[b]], fold_of[b], n_windows[b], *med[i].tolist(),
                        int(na_seeds[i]), bool(failing[i]), verdict])

    failed = [b for b, f in zip(bearings, failing) if f]
    print(f"\nBearings with LAC cov < {gm['confirmed_cov_below']} or err-AUROC < {gm['err_auroc_floor']}: "
          f"{len(failed)}/{len(bearings)} {failed}")
    print(f"GATE G-M VERDICT: {verdict}" + (" (SMOKE, meaningless)" if args.smoke else ""))
    print(f"Table written to {out_csv}")


if __name__ == "__main__":
    main()
