"""Gate G1 (PHASE1_SPEC sec 7): is the Cloud better on the windows the Edge would defer? One sensor arm per call.

  --arm v2  : Edge V2 (E1-noRMS, 13.333 kHz CPW S) vs C-W (G1 candidate) and C-W-B5 (trained burst).
  --arm 3k2 : Edge 3.2 kHz E1-noRMS (secondary, matched input: E1) vs C1 and C2 (both candidates).
Same folds, seeds and OOF windows: alignment is asserted row by row before any number is computed. The
verdict uses the best NON-burst candidate (pre-registered); burst arms are compared with the Edge-burst control
(Edge logits averaged over the same 5-window burst), the fair active-sensing gap (sec 1 Q1(d)).
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from ml.src.models import data as D
from ml.src.models.cloud import CLOUD_MODELS
from ml.src.models.eval_machine_shift import CLASS_NAMES, confusion, fmt, load_runs, macro_f1, margins, oof_summary
from ml.src.models.train_cv import oof_rows, run_dir


def expected_oof_rows(arm: str, smoke: bool, folds: list) -> list:
    """Per fold, the OOF row indices into the arm's train set, recomputed from meta alone (no raw X)."""
    if smoke:
        data = D.make_synthetic(folds, win=D.arm_dataset(D.load_cfg(), arm)["win_len"])
    else:
        with np.load(D.data_dir(arm) / "features_train.npz", allow_pickle=False) as z:
            meta, y = z["meta"], z["y"]
        keep = ~np.isin(D.parse_bearings(meta), D.OOD_TEST_BEARINGS)
        data = {"meta": meta[keep], "y": y[keep], "bearing": D.parse_bearings(meta[keep])}
    masks = D.build_folds(data["y"], data["bearing"], folds)
    return [oof_rows(data, held) for _, held in masks]


def assert_aligned(edge: dict, cloud: dict, rows: list) -> None:
    """Cloud and Edge OOF outputs must describe the same windows, in the same order, for every fold/seed."""
    assert set(edge) == set(cloud), "Edge and Cloud runs cover different (fold, seed) pairs"
    for (k, s), c in cloud.items():
        e = edge[k, s]
        assert np.array_equal(c["row_idx"], rows[k]), f"fold {k} seed {s}: Cloud rows != OOF rows"
        assert len(e["y"]) == len(rows[k]), f"fold {k} seed {s}: Edge has {len(e['y'])} windows, expected {len(rows[k])}"
        for key in ("meta", "y", "bearing"):
            assert np.array_equal(c[key], e[key]), f"fold {k} seed {s}: {key} differs between Edge and Cloud"
        br = c["burst_rows"]
        assert np.array_equal(br[np.arange(len(br)), np.argmax(br == c["row_idx"][:, None], 1)], c["row_idx"]), (
            f"fold {k} seed {s}: a burst does not contain its own window")


def burst_positions(run: dict) -> np.ndarray:
    """(n, k) positions in the OOF list of each window's burst rows."""
    pos = np.searchsorted(run["row_idx"], run["burst_rows"])
    assert np.array_equal(run["row_idx"][pos], run["burst_rows"]), "burst rows outside the OOF set"
    return pos


def with_logits(runs: dict, fn) -> dict:
    return {key: {**r, "logits": fn(key, r)} for key, r in runs.items()}


def paired_delta_ci(cms_a: np.ndarray, cms_b: np.ndarray, classes: np.ndarray, n_boot: int = 2000,
                    seed: int = 0) -> tuple:
    """95% CI of MF1(b) - MF1(a), resampling bearings within class jointly for both arms."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(classes == c) for c in range(3)]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        vals.append(macro_f1(cms_b[idx].sum(0)) - macro_f1(cms_a[idx].sum(0)))
    return tuple(np.percentile(vals, [2.5, 97.5]))


def mf1_ci(cms: np.ndarray, classes: np.ndarray) -> tuple:
    lo, hi = paired_delta_ci(np.zeros_like(cms), cms, classes)
    return lo, hi


def per_bearing_acc(runs: dict, folds: list, seeds: list) -> dict:
    out = {}
    for k, held in enumerate(folds):
        for b in held:
            out[b] = float(np.mean([np.mean(runs[k, s]["logits"].argmax(1)[runs[k, s]["bearing"] == b]
                                            == runs[k, s]["y"][runs[k, s]["bearing"] == b]) for s in seeds]))
    return out


def deferral(edge_logits, cloud_logits, y, budget: float) -> dict:
    """Edge-margin deferral of the lowest-margin round(b*N) windows (pooled, exact budget)."""
    n = len(y)
    n_def = int(round(budget * n))
    order = np.argsort(margins(edge_logits), kind="stable")
    defer = np.zeros(n, bool)
    defer[order[:n_def]] = True
    pe, pc = edge_logits.argmax(1), cloud_logits.argmax(1)
    e_ok, c_ok = pe == y, pc == y
    hyb = np.where(defer, pc, pe)
    nan = float("nan")
    return {
        "hyb_acc": float(np.mean(hyb == y)),
        "hyb_mf1": macro_f1(confusion(y, hyb)),
        "crr": float(np.mean(c_ok[defer & ~e_ok])) if (defer & ~e_ok).any() else nan,
        "hr": float(np.mean(~c_ok[defer & e_ok])) if (defer & e_ok).any() else nan,
        "precision": float(np.mean(~e_ok[defer])) if n_def else nan,
        # best possible at this budget: defer windows the Edge gets wrong and the Cloud gets right first
        "oracle_acc": float(np.mean(e_ok) + min(n_def, int(np.sum(~e_ok & c_ok))) / n),
        # random deferral, in expectation
        "random_acc": float(np.mean(e_ok) + budget * (np.mean(c_ok) - np.mean(e_ok))),
        "edge_acc": float(np.mean(e_ok)),
        "per_window_hyb_ok": hyb == y,
    }


def g1_gap(e: dict, c: dict, classes: np.ndarray, g1: dict) -> dict:
    """Pre-registered G1 statistics of Cloud summary c against Edge summary e (both from oof_summary)."""
    d_fold = c["win_fold"].mean(0) - e["win_fold"].mean(0)
    lo, hi = paired_delta_ci(e["win_cms"], c["win_cms"], classes)
    crit = {
        f"mean fold dMF1 >= {g1['min_delta']}": bool(d_fold.mean() >= g1["min_delta"]),
        "dMF1 > 0 in 3/3 folds": bool(np.all(d_fold > 0)),
        "bearing-bootstrap CI lower bound > 0": bool(lo > 0),
    }
    if all(crit.values()):
        verdict = "GO"
    elif d_fold.mean() >= g1["partial_delta"]:
        verdict = "NO-GO, partial gap (0.04-0.08 band, or >= 0.08 but inconsistent) -> P1-D / P1-E, then re-test"
    else:
        verdict = "NO-GO, gap < 0.04 on this arm (P-1 needs < 0.04 on both arms)"
    return {"d_fold": d_fold, "d_ens": macro_f1(c["win_cms"].sum(0)) - macro_f1(e["win_cms"].sum(0)),
            "ci": (lo, hi), "crit": crit, "verdict": verdict}


def print_gap(title: str, g: dict) -> None:
    print(f"{title}: per fold " + " / ".join(f"{v:+.4f}" for v in g["d_fold"]) +
          f" | mean {g['d_fold'].mean():+.4f} | seed-mean-logit pooled {g['d_ens']:+.4f}, "
          f"paired bearing-bootstrap 95% CI [{g['ci'][0]:+.4f}, {g['ci'][1]:+.4f}]")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["v2", "3k2"], default="v2", help="sensor arm (Edge + Cloud ladder)")
    ap.add_argument("--smoke", action="store_true", help="read the synthetic smoke outputs")
    ap.add_argument("--cloud-dir", default=None)
    ap.add_argument("--edge-dir", default=None)
    args = ap.parse_args(argv)

    cfg = D.load_cfg()
    g1, seeds, folds = cfg["phase1"]["gate_g1"], cfg["phase1"]["seeds"], D.frozen_folds(cfg)
    arm = args.arm
    ac = g1["arms"][arm]
    edge_model, k_burst = ac["edge_model"], g1["burst"]
    cfg_hash = "synthetic" if args.smoke else D.expected_cfg_hash(arm, D.data_dir(arm))
    edge_dir = run_dir(args.smoke, arm, args.edge_dir)
    cloud_dir = run_dir(args.smoke, arm, args.cloud_dir, cloud=True)
    n_runs = len(folds) * len(seeds)

    def complete(path, name):
        return sum((path / f"{name}_f{k}_s{s}.npz").exists() for k in range(len(folds)) for s in seeds)

    rows = expected_oof_rows(arm, args.smoke, folds)
    edges = {edge_model: load_runs(edge_dir, folds, seeds, args.smoke, edge_model, cfg_hash)}
    for name in ac.get("secondary_edges", []):
        if complete(edge_dir, name) == n_runs:
            edges[name] = load_runs(edge_dir, folds, seeds, args.smoke, name, cfg_hash)
    edge = edges[edge_model]
    clouds = {}
    for name in ac["clouds"]:
        have = complete(cloud_dir, name)
        if have == n_runs:
            clouds[name] = load_runs(cloud_dir, folds, seeds, args.smoke, name, cfg_hash)
            for e in edges.values():
                assert_aligned(e, clouds[name], rows)
        elif have:
            print(f"NOTE: {name} has {have}/{n_runs} runs, skipped")
    cands = [c for c in ac["candidates"] if c in clouds]
    if not cands:
        raise FileNotFoundError(f"No complete G1 candidate {ac['candidates']} in {cloud_dir}")

    # (fold, seed) -> (n, k) OOF positions of each window's active-sensing burst (same rule as training)
    bursts = {key: D.burst_slots(r["meta"], k_burst) for key, r in edge.items()}
    for name, runs in clouds.items():
        if CLOUD_MODELS[name]["burst"] > 1:
            for key, r in runs.items():
                assert np.array_equal(burst_positions(r), bursts[key]), f"{name} {key}: bursts differ from the rule"
    avg = lambda runs: with_logits(runs, lambda key, r: r["logits"][bursts[key]].mean(1))
    edge_label = f"Edge {arm} ({edge_model})"
    arms = {f"Edge {arm} ({m})": r for m, r in edges.items()}
    arms.update({c: clouds[c] for c in cands})
    eb_label = f"Edge-burst{k_burst} (logit avg, control)"
    arms[eb_label] = avg(edge)
    for c in cands:
        arms[f"{c} burst{k_burst} logit avg (C4)"] = avg(clouds[c])
    for name, runs in clouds.items():
        if name not in cands:
            arms[f"{name} (trained burst)" if CLOUD_MODELS[name]["burst"] > 1 else name] = runs

    tag = "SMOKE: synthetic data, numbers and verdict are meaningless" if args.smoke else f"cfg_hash={cfg_hash}"
    print(f"=== Gate G1 | arm {arm} | Edge {edge_model} vs Cloud {list(clouds)} | {tag} ===")
    print(f"Alignment: {len(clouds)} Cloud model(s) x {n_runs} runs match the OOF windows of Edge {list(edges)} "
          f"row by row ({sum(len(r) for r in rows)} windows, folds {[len(r) for r in rows]})")

    summ = {name: oof_summary(runs, folds, seeds) for name, runs in arms.items()}
    classes = summ[edge_label]["classes"]
    bearings = sorted(b for f in folds for b in f)
    acc = {name: per_bearing_acc(runs, folds, seeds) for name, runs in arms.items()}

    print("\nWindow MF1 per fold = seed mean; pooled = mean +/- std over seeds; ens = seed-mean logits with "
          "bearing-bootstrap 95% CI; worst = pooled worst-class recall (seed mean); ampAgree = agreement with "
          "the amplitude-only LogReg; bidProbe = within-class bearing-ID probe on penultimate features.")
    print(f"{'arm':38}{'f0':>7}{'f1':>7}{'f2':>7}{'pooled':>17}{'ens':>7} {'ens CI':17}{'brgMF1':>7} {'brg CI':17}"
          f"{'worst':>7}{'ampAgr':>7}{'bidPrb':>7}")
    rows_csv = []
    for name, s in summ.items():
        f = s["win_fold"].mean(0)
        ens, ens_ci = macro_f1(s["win_cms"].sum(0)), mf1_ci(s["win_cms"], classes)
        brg, brg_ci = macro_f1(s["brg_cms"].sum(0)), mf1_ci(s["brg_cms"], classes)
        pooled = f"{s['win_pooled'].mean():.4f}+/-{s['win_pooled'].std():.4f}"
        diag = "logit avg" in name  # diagnostics belong to the underlying runs, not to logit-averaged controls
        amp = np.nan if diag else s["amp_agree"]
        bid = np.nan if diag else s["bid_probe"]
        print(f"{name:38}{f[0]:>7.4f}{f[1]:>7.4f}{f[2]:>7.4f}{pooled:>17}{ens:>7.4f} "
              f"[{ens_ci[0]:.3f}, {ens_ci[1]:.3f}]  {brg:>7.4f} [{brg_ci[0]:.3f}, {brg_ci[1]:.3f}]  "
              f"{s['pooled_worst'].mean():>7.4f}{fmt(amp):>7}{fmt(bid):>7}")
        rows_csv.append([name, *f, s["win_pooled"].mean(), s["win_pooled"].std(), ens, *ens_ci, brg, *brg_ci,
                         s["pooled_worst"].mean(), amp, bid, *[acc[name][b] for b in bearings]])

    print("\nPer-bearing window accuracy (mean over seeds):")
    print(f"{'arm':38}" + "".join(f"{b:>7}" for b in bearings))
    print(f"{'':38}" + "".join(f"{CLASS_NAMES[c]:>7}" for c in classes))
    for name in arms:
        print(f"{name:38}" + "".join(f"{acc[name][b]:>7.3f}" for b in bearings))

    # --- Gate G1 (pre-registered): best non-burst Cloud vs the arm's Edge comparator ---
    gaps = {c: g1_gap(summ[edge_label], summ[c], classes, g1) for c in cands}
    best = max(cands, key=lambda c: gaps[c]["d_fold"].mean())
    print(f"\n=== Gate G1 | arm {arm}: Cloud - {edge_label} (window MF1) ===")
    for c in cands:
        print_gap(f"{c} - Edge {edge_model}", gaps[c])
    if len(cands) > 1:
        print(f"Best non-burst Cloud = {best} (larger mean fold dMF1; chosen on OOF -> selection-biased)")
    for k, v in gaps[best]["crit"].items():
        print(f"  [{'x' if v else ' '}] {k}")
    for m in edges:
        if m != edge_model:
            print_gap(f"Secondary (matched input) {best} - Edge {m}", g1_gap(summ[f"Edge {arm} ({m})"], summ[best],
                                                                                   classes, g1))
    for name in summ:
        if "burst" in name and name != eb_label:
            print_gap(f"Secondary (fair burst gap) {name} - Edge-burst{k_burst}",
                      g1_gap(summ[eb_label], summ[name], classes, g1))
    if arm != "v2" and not args.smoke:
        ref = g1["arms"]["v2"]["edge_model"]
        v2_dir = run_dir(False, "v2")
        if complete(v2_dir, ref) == n_runs:
            v2 = oof_summary(load_runs(v2_dir, folds, seeds, False, ref, D.expected_cfg_hash("v2", D.data_dir("v2"))),
                             folds, seeds)
            print(f"Cross-arm (unpaired; different OOF windows): best {arm} Cloud {best} pooled MF1 "
                  f"{summ[best]['win_pooled'].mean():.4f} vs Edge v2 ({ref}) {v2['win_pooled'].mean():.4f}")
    verdict = gaps[best]["verdict"]
    print(f"GATE G1 VERDICT (arm {arm}): {verdict}" + (" (SMOKE, meaningless)" if args.smoke else ""))

    # --- Deferral: Edge-margin ranking, pooled OOF, per seed then mean over seeds ---
    budgets = [0.0, *g1["budgets"], 1.0]
    print("\nEdge-margin deferral (lowest-margin share of all OOF windows; Edge seed s paired with Cloud seed s;"
          " mean over seeds). oracle = defer Edge-wrong & Cloud-right first; random = expected.")
    print(f"{'Cloud on deferral':34}{'budget':>7}{'edgeAcc':>8}{'hybAcc':>8}{'hybMF1':>8}{'oracle':>8}"
          f"{'random':>8}{'CRR':>7}{'HR':>7}{'prec':>7}")
    def_rows, def_bearing = [], {}
    cloud_arms = {n: r for n, r in arms.items() if not n.startswith("Edge")}
    for name, runs in cloud_arms.items():
        for b in budgets:
            per_seed, ok_by_seed = [], []
            for s in seeds:
                cat = lambda key, rr=runs: np.concatenate([rr[k, s][key] for k in range(len(folds))])
                el = np.concatenate([edge[k, s]["logits"] for k in range(len(folds))])
                d = deferral(el, cat("logits"), cat("y"), b)
                ok_by_seed.append(d.pop("per_window_hyb_ok"))
                per_seed.append(d)
            vals = {key: np.array([d[key] for d in per_seed]) for key in per_seed[0]}
            m = {key: float(v[~np.isnan(v)].mean()) if (~np.isnan(v)).any() else np.nan for key, v in vals.items()}
            print(f"{name:34}{b:>7.0%}{m['edge_acc']:>8.4f}{m['hyb_acc']:>8.4f}{m['hyb_mf1']:>8.4f}"
                  f"{m['oracle_acc']:>8.4f}{m['random_acc']:>8.4f}{m['crr']:>7.3f}{m['hr']:>7.3f}"
                  f"{m['precision']:>7.3f}")
            def_rows.append([name, b, *[m[key] for key in ("edge_acc", "hyb_acc", "hyb_mf1", "oracle_acc",
                                                             "random_acc", "crr", "hr", "precision")]])
            if b == 0.2:
                brg = np.concatenate([edge[k, seeds[0]]["bearing"] for k in range(len(folds))])
                ok = np.mean(ok_by_seed, axis=0)
                def_bearing[name] = {bb: float(ok[brg == bb].mean()) for bb in bearings}
    print("\nPer-bearing accuracy, Edge alone vs hybrid @20% (mean over seeds):")
    print(f"{'':34}" + "".join(f"{b:>7}" for b in bearings))
    print(f"{'Edge ' + arm + ' alone':34}" + "".join(f"{acc[edge_label][b]:>7.3f}" for b in bearings))
    for name, v in def_bearing.items():
        print(f"{'hybrid@20% -> ' + name:34}" + "".join(f"{v[b]:>7.3f}" for b in bearings))

    out = cloud_dir
    with open(out / "gate_g1_arms.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "mf1_fold0", "mf1_fold1", "mf1_fold2", "mf1_mean", "mf1_std", "ens_mf1", "ens_ci_lo",
                    "ens_ci_hi", "brg_mf1", "brg_ci_lo", "brg_ci_hi", "worst_recall", "amp_agree", "bid_probe",
                    *[f"acc_{b}" for b in bearings]])
        w.writerows(rows_csv)
    with open(out / "gate_g1_deferral.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cloud", "budget", "edge_acc", "hyb_acc", "hyb_mf1", "oracle_acc", "random_acc", "crr", "hr",
                    "precision"])
        w.writerows(def_rows)
    with open(out / "gate_g1.csv", "w", newline="") as f:
        w = csv.writer(f)
        crit_names = list(gaps[best]["crit"])
        w.writerow(["arm", "edge", "cloud", "best", "d_fold0", "d_fold1", "d_fold2", "d_mean", "d_ens", "ci_lo",
                    "ci_hi", *crit_names, "verdict"])
        for c in cands:
            g = gaps[c]
            w.writerow([arm, edge_model, c, c == best, *g["d_fold"], g["d_fold"].mean(), g["d_ens"], *g["ci"],
                        *g["crit"].values(), g["verdict"]])
    print(f"\nTables written to {out / 'gate_g1.csv'}, gate_g1_arms.csv, gate_g1_deferral.csv")


if __name__ == "__main__":
    main()
