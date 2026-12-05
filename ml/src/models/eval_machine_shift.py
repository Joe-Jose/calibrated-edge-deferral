"""Gate G-M: does window-level deferral break per machine? (PHASE1_SPEC sec 4.4 / 6).

Also reads out Gate G0 (edge viability, sec 7) for every edge model with a complete set of runs.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from ml.src.models import data as D
from ml.src.models.edge import MODEL_NAMES
from ml.src.models.train_cv import run_dir

CLASS_NAMES = ("H", "OR", "IR")
STATS = ("acc", "err_auroc", "cw_share", "lac_cov", "lac_size", "r_b", "r_target", "defer_rate",
         "rb_ratio", "lac_nonsingleton")
LEDGER = D.ROOT / "runs" / "hp_ledger.csv"
LEDGER_COLS = ("arm", "model", "cfg_hash", "mf1_mean", "mf1_std", "worst_recall", "ens_mf1", "ens_ci_lo",
               "ens_ci_hi", "brg_mf1", "brg_ci_lo", "brg_ci_hi", "mf1_fold0", "mf1_fold1", "mf1_fold2",
               "gate_gm", "g0_status", "amp_agree", "amp_mf1", "input_probe", "bid_probe", "note")


def load_runs(path: Path, folds: list, seeds: list, smoke: bool, model: str = "E1", cfg_hash: str = None) -> dict:
    """{(fold, seed): arrays} for all runs of one model, checked for mutual consistency."""
    want_hash = "synthetic" if smoke else (cfg_hash or D.FROZEN_CFG_HASH)
    files = {(k, s): path / f"{model}_f{k}_s{s}.npz" for k in range(len(folds)) for s in seeds}
    missing = [p.name for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing OOF files in {path}: {missing}")
    runs = {}
    for (k, s), p in files.items():
        with np.load(p, allow_pickle=False) as z:
            r = {key: z[key] for key in z.files}
        assert str(r["model"]) == model and int(r["fold"]) == k and int(r["seed"]) == s, f"{p.name}: wrong run"
        assert bool(r["smoke"]) == smoke, f"{p.name}: smoke={bool(r['smoke'])}, expected {smoke}"
        assert str(r["cfg_hash"]) == want_hash, f"{p.name}: cfg_hash"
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

    r_b, r_target = float(np.mean(err & ~defer)), float(np.mean(err_cal & ~defer_cal))
    return {
        "acc": float(np.mean(~err)),
        "err_auroc": auroc,
        "cw_share": cw,
        "lac_cov": float(np.mean(in_set[np.arange(len(y)), y])),
        "lac_size": float(in_set.sum(1).mean()),
        "r_b": r_b,
        "r_target": r_target,
        "defer_rate": float(np.mean(defer)),
        # Readouts only (not part of the pre-registered verdict): realized risk relative to the cross-fit
        # target, and the share of windows whose LAC set is not a singleton (= deferred by |set| != 1).
        "rb_ratio": r_b / r_target if r_target > 0 else np.nan,
        "lac_nonsingleton": float(np.mean(in_set.sum(1) != 1)),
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


def oof_summary(runs: dict, folds: list, seeds: list) -> dict:
    """Window- and bearing-level Macro-F1 of one model: per seed, per fold, and from seed-mean logits."""
    bearings = sorted(b for f in folds for b in f)
    fold_of = {b: k for k, f in enumerate(folds) for b in f}
    label_of = {b: int(runs[fold_of[b], seeds[0]]["y"][runs[fold_of[b], seeds[0]]["bearing"] == b][0])
                for b in bearings}
    classes = np.array([label_of[b] for b in bearings])

    win_pooled, brg_level, pooled_worst = [], [], []
    win_fold = np.zeros((len(seeds), len(folds)))
    worst_rec = np.zeros((len(seeds), len(folds)))
    for i, s in enumerate(seeds):
        y = np.concatenate([runs[k, s]["y"] for k in range(len(folds))])
        pred = np.concatenate([runs[k, s]["logits"].argmax(1) for k in range(len(folds))])
        brg = np.concatenate([runs[k, s]["bearing"] for k in range(len(folds))])
        cm = confusion(y, pred)
        win_pooled.append(macro_f1(cm))
        pooled_worst.append(np.min(np.diag(cm) / np.maximum(cm.sum(1), 1)))
        brg_level.append(macro_f1(confusion(classes, np.array([majority(pred[brg == b]) for b in bearings]))))
        for k in range(len(folds)):
            cm = confusion(runs[k, s]["y"], runs[k, s]["logits"].argmax(1))
            win_fold[i, k] = macro_f1(cm)
            worst_rec[i, k] = np.min(np.diag(cm) / np.maximum(cm.sum(1), 1))

    mean_logits = np.concatenate([np.mean([runs[k, s]["logits"] for s in seeds], axis=0)
                                  for k in range(len(folds))])
    y = np.concatenate([runs[k, seeds[0]]["y"] for k in range(len(folds))])
    brg = np.concatenate([runs[k, seeds[0]]["bearing"] for k in range(len(folds))])
    pred = mean_logits.argmax(1)
    win_cms = np.stack([confusion(y[brg == b], pred[brg == b]) for b in bearings])
    brg_cms = np.stack([confusion(np.array([label_of[b]]), np.array([majority(pred[brg == b])]))
                        for b in bearings])

    # Shortcut diagnostics (written by train_cv since the audit; NaN for older runs)
    def run_mean(fn):
        vals = [fn(r) for r in runs.values()]
        return float(np.mean(vals)) if all(v is not None for v in vals) else np.nan

    has = lambda key: (lambda r: r[key] if key in r else None)
    amp_agree = run_mean(lambda r: np.mean(r["amp_pred"] == r["logits"].argmax(1)) if "amp_pred" in r else None)
    amp_mf1 = run_mean(lambda r: macro_f1(confusion(r["y"], r["amp_pred"])) if "amp_pred" in r else None)
    return {
        "win_pooled": np.array(win_pooled), "brg_level": np.array(brg_level),
        "pooled_worst": np.array(pooled_worst), "win_fold": win_fold, "worst_rec": worst_rec,
        "win_cms": win_cms, "brg_cms": brg_cms, "classes": classes,
        "amp_agree": amp_agree, "amp_mf1": amp_mf1,
        "input_probe": run_mean(has("input_probe")), "bid_probe": run_mean(has("probe")),
    }


def gate_g0(summaries: dict, g0: dict) -> tuple:
    """(verdict, {model: meets both thresholds}). Only E1 and E1-noRMS can pass the gate."""
    meets = {
        m: bool(s["win_pooled"].mean() >= g0["min_mf1"] and s["pooled_worst"].mean() >= g0["min_worst_recall"])
        for m, s in summaries.items() if m in ("E1", "E1-noRMS")
    }
    if any(meets.values()):
        return "PASS", meets
    return ("FAIL" if len(meets) == 2 else "INCOMPLETE"), meets


def fmt(x: float) -> str:
    return "NA" if np.isnan(x) else f"{x:.4f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="read the synthetic smoke outputs")
    ap.add_argument("--arm", choices=list(D.ARMS), default="3k2", help="sensor arm (dataset build)")
    ap.add_argument("--data-dir", default=None, help="override the arm's processed data folder")
    ap.add_argument("--out-dir", default=None, help="override the arm's runs/ folder")
    ap.add_argument("--model", choices=MODEL_NAMES, default="E1", help="model whose OOF runs feed Gate G-M")
    args = ap.parse_args(argv)

    cfg = D.load_cfg()
    gm, seeds, folds = cfg["phase1"]["gate_gm"], cfg["phase1"]["seeds"], D.frozen_folds(cfg)
    path = run_dir(args.smoke, args.arm, args.out_dir)
    cfg_hash = "synthetic" if args.smoke else D.expected_cfg_hash(args.arm, D.data_dir(args.arm, args.data_dir))
    runs = load_runs(path, folds, seeds, args.smoke, args.model, cfg_hash=cfg_hash)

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
        else f"cfg_hash={cfg_hash}"
    print(f"=== Gate G-M | {args.model} {D.ARMS[args.arm]['label']} | {tag} ===")
    print(f"Per held-out bearing, median over seeds {seeds}. Thresholds from the other two folds (same seed).")
    print(f"LAC alpha={gm['alpha']}; margin-deferral budget={gm['deferral_budget']:.0%}; "
          f"cw = share of errors above the calibration p{gm['confident_wrong_pct']} margin.")
    head = (f"{'bearing':8}{'cls':>4}{'fold':>5}{'n':>6}{'acc':>8}{'errAUROC':>9}{'cw':>8}{'LACcov':>8}"
            f"{'size':>7}{'R_b':>8}{'target':>8}{'Rb/tgt':>8}{'defer':>8}{'|C|!=1':>8}  flag")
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
              f"{fmt(v['r_b']):>8}{fmt(v['r_target']):>8}{fmt(v['rb_ratio']):>8}{fmt(v['defer_rate']):>8}"
              f"{fmt(v['lac_nonsingleton']):>8}  {','.join(flags)}")
    print("(Rb/tgt and |C|!=1 are readouts only; the verdict rule is unchanged: LAC cov and err-AUROC.)")

    # --- Macro-F1: per seed, then summarised; CI from seed-mean logits ---
    e1 = oof_summary(runs, folds, seeds)
    win_fold, worst_rec, classes = e1["win_fold"], e1["worst_rec"], e1["classes"]

    print("\nPer fold (mean +/- std over seeds):")
    for k in range(len(folds)):
        print(f"  fold {k} {folds[k]}: window MF1 {win_fold[:, k].mean():.4f} +/- {win_fold[:, k].std():.4f} "
              f"| worst-class recall {worst_rec[:, k].mean():.4f}")
    brg_ci = None
    for label, per_seed, cms in (("Window-level ", e1["win_pooled"], e1["win_cms"]),
                                 ("Bearing-level", e1["brg_level"], e1["brg_cms"])):
        lo, hi = bootstrap_ci(cms, classes)
        brg_ci = (macro_f1(cms.sum(0)), lo, hi)  # the last pass is the bearing-level one
        print(f"{label} Macro-F1 (pooled): {np.mean(per_seed):.4f} +/- {np.std(per_seed):.4f} over seeds | "
              f"seed-mean logits {macro_f1(cms.sum(0)):.4f}, bearing-bootstrap 95% CI [{lo:.4f}, {hi:.4f}]")
    print("  (bearing-level = majority vote per bearing, n=9 decisions)")
    print(f"Shortcut diagnostics: amplitude-only agreement {fmt(e1['amp_agree'])} (amp-only MF1 "
          f"{fmt(e1['amp_mf1'])}) | bearing probe input S {fmt(e1['input_probe'])} vs penultimate "
          f"{fmt(e1['bid_probe'])}")

    # The default 3.2 kHz E1 run keeps its original CSV location; every other run writes into its own folder
    legacy = args.arm == "3k2" and not args.smoke and not args.out_dir and args.model == "E1"
    csv_dir = D.ROOT / "runs" if legacy else path
    suffix = "" if args.model == "E1" else f"_{args.model}"
    out_csv = csv_dir / f"gate_gm{suffix}.csv"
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

    g0_status = report_g0(path, folds, seeds, args.smoke, cfg_hash, e1, cfg["phase1"]["gate_g0"],
                          csv_dir / f"gate_g0{suffix}.csv", args.model)
    if not args.smoke:
        write_ledger(args.arm, args.model, cfg_hash, e1, brg_ci, verdict, g0_status)


def write_ledger(arm, model, cfg_hash, s, brg_ci, gm_verdict, g0_status, path=LEDGER) -> None:
    """Upserts one row per (arm, model, cfg_hash) into runs/hp_ledger.csv."""
    lo, hi = bootstrap_ci(s["win_cms"], s["classes"])
    note = ("frozen reference" if arm in ("3k2", "13k3") else
            "Path B bandwidth-curve arm (spec sec 13), pre-registered, trained once, not selected"
            if arm in ("v2_3k2", "v2_6k67") else
            "pre-registered representation variant; selection among V1-V3 is made on OOF -> selection-biased")
    row = dict(zip(LEDGER_COLS, (
        arm, model, cfg_hash, s["win_pooled"].mean(), s["win_pooled"].std(), s["pooled_worst"].mean(),
        macro_f1(s["win_cms"].sum(0)), lo, hi, *brg_ci, *s["win_fold"].mean(axis=0), gm_verdict, g0_status,
        s["amp_agree"], s["amp_mf1"], s["input_probe"], s["bid_probe"], note)))
    rows = []
    if path.exists():
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f)
                    if (r["arm"], r["model"], r["cfg_hash"]) != (arm, model, cfg_hash)]
    rows.append({k: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"Ledger row written to {path}")


def report_g0(path, folds, seeds, smoke, cfg_hash, e1_summary, g0, out_csv, primary: str = "E1") -> str:
    """Prints the G0 table; returns the primary model's status (meets / below / reference)."""
    summaries = {primary: e1_summary}
    skipped = []
    for model in MODEL_NAMES:
        if model == primary:
            continue
        have = sum((path / f"{model}_f{k}_s{s}.npz").exists() for k in range(len(folds)) for s in seeds)
        if have == len(folds) * len(seeds):
            summaries[model] = oof_summary(load_runs(path, folds, seeds, smoke, model, cfg_hash), folds, seeds)
        else:
            skipped.append(f"{model} ({have}/{len(folds) * len(seeds)} runs)")
    verdict, meets = gate_g0(summaries, g0)

    print(f"\n=== Gate G0 | pooled OOF window MF1 >= {g0['min_mf1']} and worst-class recall >= "
          f"{g0['min_worst_recall']} (both seed means) ===")
    print(f"{'model':10}{'MF1':>8}{'std':>8}{'worstRec':>10}{'ensMF1':>8}  {'ensMF1 95% CI':20} {'fold MF1 (f0/f1/f2)':22} G0")
    rows = []
    for model, s in summaries.items():
        lo, hi = bootstrap_ci(s["win_cms"], s["classes"])
        ens = macro_f1(s["win_cms"].sum(0))  # seed-mean logits; the bootstrap CI belongs to this
        folds_txt = "/".join(f"{v:.4f}" for v in s["win_fold"].mean(axis=0))
        status = ("meets" if meets[model] else "below") if model in meets else "reference"
        ci = f"[{lo:.4f}, {hi:.4f}]"
        print(f"{model:10}{s['win_pooled'].mean():>8.4f}{s['win_pooled'].std():>8.4f}"
              f"{s['pooled_worst'].mean():>10.4f}{ens:>8.4f}  {ci:20} {folds_txt:22} {status}  "
              f"ampAgree={fmt(s['amp_agree'])} inProbe={fmt(s['input_probe'])} bidProbe={fmt(s['bid_probe'])}")
        rows.append([model, s["win_pooled"].mean(), s["win_pooled"].std(), s["pooled_worst"].mean(),
                     ens, lo, hi, *s["win_fold"].mean(axis=0), status, verdict])
    print("(ensMF1 = Macro-F1 of seed-mean logits; its CI resamples bearings within class)")
    if skipped:
        print(f"Not evaluated: {', '.join(skipped)}")
    print(f"GATE G0 VERDICT: {verdict}" + (" (SMOKE, meaningless)" if smoke else ""))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "mf1_mean", "mf1_std", "worst_recall", "ens_mf1", "ci_lo", "ci_hi",
                    *[f"mf1_fold{k}" for k in range(len(folds))], "status", "verdict"])
        w.writerows(rows)
    print(f"Table written to {out_csv}")
    return ("meets" if meets[primary] else "below") if primary in meets else "reference"


if __name__ == "__main__":
    main()
