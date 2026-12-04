"""P1-C: abstain-and-inspect risk control on the locked V2 Edge (E1-noRMS, runs/v2/). CPU only.

Pre-registered 2026-12-04 (docs/PHASE1_SPEC.md sec 4.4 / 4.6 / 7 G2-A; experiment.yaml phase1.p1c):
- r(x): higher = more uncertain; abstain iff r >= theta. Every threshold, T, q-hat, theta-hat of fold k comes
  from the OOF outputs of folds != k with the same seed.
- G2-A is read on the margin rule. Failure or Not met triggers ONE re-test with the fixed P-2 score
  (tied Ledoit-Wolf class-conditional Mahalanobis on penultimate features). Terminal rule: if that is not
  Success or Partial, the result is negative and the work stops.
- OOD = KB23 only; test, features_test, KB24, KB27 are never opened (data.load_features).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from ml.src.calibration import risk as K
from ml.src.calibration.ptq import Int8Edge
from ml.src.models import data as D
from ml.src.models.edge import build_model
from ml.src.models.eval_machine_shift import CLASS_NAMES, confusion, load_runs, macro_f1
from ml.src.models.train_cv import oof_rows, run_dir

RULES = ("margin", "entropy", "ts_cost")


def fmt(x, w=7, p=3):
    return f"{'NA':>{w}}" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:>{w}.{p}f}"


# ---------------------------------------------------------------- inputs
def smoke_kb23(n: int = 60, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    meta = np.array([f"KB23:N15_M07_F10_KB23_{1 + i // 20}.mat" for i in range(n)])
    return {"S": rng.standard_normal((n, 2, 128)).astype(np.float32), "meta": meta, "bearing": D.parse_bearings(meta)}


def build_inputs(smoke: bool, int8: bool) -> tuple:
    """{variant: {(k, s): run dict}} with OOF logits/features, fold-training features and KB23 outputs."""
    cfg = D.load_cfg()
    pc, folds, seeds = cfg["phase1"]["p1c"], D.frozen_folds(cfg), cfg["phase1"]["seeds"]
    arm, model_name = pc["edge_arm"], pc["edge_model"]
    cfg_hash = "synthetic" if smoke else D.expected_cfg_hash(arm, D.data_dir(arm))
    edge_dir = run_dir(smoke, arm)
    runs = load_runs(edge_dir, folds, seeds, smoke, model_name, cfg_hash)
    if smoke:
        data, kb = D.make_synthetic(folds, win=D.arm_dataset(cfg, arm)["win_len"]), smoke_kb23()
    else:
        data, kb = D.load_features("train", arm=arm), D.load_features("ood_combined", arm=arm)
        D.assert_matches_sgkf(data["y"], data["bearing"], folds)
    assert set(kb["bearing"]) == {"KB23"}
    masks = D.build_folds(data["y"], data["bearing"], folds)
    S_all, S_kb = torch.from_numpy(data["S"]), torch.from_numpy(kb["S"])
    out = {"fp32": {}, "int8": {}} if int8 else {"fp32": {}}
    max_diff = 0.0
    for (k, s), r in runs.items():
        tr, va = np.flatnonzero(masks[k][0]), oof_rows(data, masks[k][1])
        assert np.array_equal(data["meta"][va], r["meta"]) and np.array_equal(data["y"][va], r["y"]), "OOF rows"
        ck = torch.load(edge_dir / f"{model_name}_f{k}_s{s}.pt", map_location="cpu")
        model = build_model(model_name).eval()
        model.load_state_dict(ck["state_dict"])
        with torch.no_grad():
            f_va = model.features(S_all[va]).numpy()
            lg_va = model.head(torch.from_numpy(f_va)).numpy()
            f_tr = model.features(S_all[tr]).numpy()
            f_kb = model.features(S_kb).numpy()
            lg_kb = model.head(torch.from_numpy(f_kb)).numpy()
        max_diff = max(max_diff, float(np.abs(lg_va - r["logits"]).max()))
        base = {"y": r["y"], "bearing": r["bearing"], "tr_y": data["y"][tr]}
        out["fp32"][k, s] = {**base, "logits": r["logits"].astype(np.float64), "feat": f_va, "tr_feat": f_tr,
                             "kb_logits": lg_kb, "kb_feat": f_kb}
        if int8:
            q = Int8Edge(model).calibrate(S_all[tr])  # activation ranges: fold-training windows only
            lq_va, fq_va = q.forward(S_all[va])
            _, fq_tr = q.forward(S_all[tr])
            lq_kb, fq_kb = q.forward(S_kb)
            out["int8"][k, s] = {**base, "logits": lq_va.astype(np.float64), "feat": fq_va, "tr_feat": fq_tr,
                                 "kb_logits": lq_kb, "kb_feat": fq_kb}
    info = {"cfg_hash": cfg_hash, "max_logit_reinfer_diff": max_diff, "n_kb23": len(kb["S"]),
            "n_oof": [len(runs[k, seeds[0]]["y"]) for k in range(len(folds))]}
    return out, info, cfg, folds, seeds


# ---------------------------------------------------------------- analysis of one variant with one main rule
def analyze(R: dict, cfg: dict, folds: list, seeds: list, main: str = "margin") -> dict:
    pc, C = cfg["phase1"]["p1c"], K.cost_matrix(cfg["phase1"]["cost_matrix"])
    g, gm_min = pc["g2a"], cfg["phase1"]["gate_gm"]["min_count_for_auroc"]
    nf = len(folds)
    bearings = sorted(b for f in folds for b in f)
    maha = {key: K.TiedMahalanobis().fit(r["tr_feat"], r["tr_y"]) for key, r in R.items()}

    def score(rule, key, T):
        r = R[key]
        if rule == "margin":
            return K.r_margin(r["logits"])
        if rule == "entropy":
            return K.r_entropy(r["logits"])
        if rule == "ts_cost":
            return K.r_ts_cost(r["logits"], T, C)
        if rule == "p2":
            return maha[key].score(r["feat"])
        raise ValueError(rule)

    rules = tuple(dict.fromkeys((main,) + RULES))
    per_seed = []
    for s in seeds:
        S = {"T": [], "win": {}, "crc": {}, "cal_abst": {}, "astar": {}, "lac": {}, "ood": {}, "calib": {}}
        cat = {key: [] for key in ("y", "pred", "bearing", "fold")}
        r_rule = {rule: [] for rule in rules}
        abst = {(rule, b): [] for rule in rules for b in pc["budgets"]}
        crc_rows = {}
        for k in range(nf):
            cal = [j for j in range(nf) if j != k]
            cl = np.concatenate([R[j, s]["logits"] for j in cal])
            cy = np.concatenate([R[j, s]["y"] for j in cal])
            T = K.fit_temperature(cl, cy)
            S["T"].append(T)
            rk = R[k, s]
            cat["y"].append(rk["y"]); cat["pred"].append(rk["logits"].argmax(1))
            cat["bearing"].append(rk["bearing"]); cat["fold"].append(np.full(len(rk["y"]), k))
            for rule in rules:
                r_cal = np.concatenate([score(rule, (j, s), T) for j in cal])
                r_k = score(rule, (k, s), T)
                r_rule[rule].append(r_k)
                for b in pc["budgets"]:
                    abst[rule, b].append(K.abstain(r_k, K.budget_threshold(r_cal, b)))
            # CRC (main rule), both losses, on the 6 calibration bearings of folds != k
            r_cal_b, loss_cal_b = [], {"cost": [], "01": []}
            for j in cal:
                rj, sj = R[j, s], score(main, (j, s), T)
                for b in folds[j]:
                    sel = rj["bearing"] == b
                    r_cal_b.append(sj[sel])
                    for kind in loss_cal_b:
                        loss_cal_b[kind].append(K.window_loss(rj["y"][sel], rj["logits"][sel].argmax(1), C, kind))
            r_k = score(main, (k, s), T)
            for kind in ("cost", "01"):
                for a in pc["crc_alphas"]:
                    th = K.crc_threshold(r_cal_b, loss_cal_b[kind], a)
                    crc_rows[kind, a, k] = th
                    if th["status"] == "OK":
                        S["cal_abst"][kind, a, k] = float(np.mean(K.abstain(np.concatenate(r_cal_b), th["theta"])))
                        crc_rows[kind, a, k] = {**th, "abst_k": K.abstain(r_k, th["theta"])}
                for b in pc["alpha_star_budgets"]:
                    th_b = K.budget_threshold(np.concatenate(r_cal_b), b)
                    S["astar"].setdefault((kind, b), []).append(K.alpha_star(r_cal_b, loss_cal_b[kind], th_b))
            # LAC per held-out bearing
            for a in pc["lac_alphas"]:
                sets = K.lac_sets(cl, cy, rk["logits"], a)
                for b in folds[k]:
                    sel = rk["bearing"] == b
                    S["lac"][a, b] = (float(np.mean(sets[sel][np.arange(sel.sum()), rk["y"][sel]])),
                                      float(sets[sel].sum(1).mean()), float(np.mean(sets[sel].sum(1) != 1)))
            # calibration (fold k under T=1 and its cross-fitted T)
            S["calib"].setdefault("p1", []).append(K.probs(rk["logits"]))
            S["calib"].setdefault("pT", []).append(K.probs(rk["logits"], T))
            # OOD: ID = fold k OOF windows, OOD = KB23 through the same model; tau from folds != k ID windows
            id_sc = {**K.ood_scores(rk["logits"]), "Mahalanobis": maha[k, s].score(rk["feat"])}
            kb_sc = {**K.ood_scores(rk["kb_logits"]), "Mahalanobis": maha[k, s].score(rk["kb_feat"])}
            cal_sc = {}
            for j in cal:
                for name, v in {**K.ood_scores(R[j, s]["logits"]), "Mahalanobis": maha[j, s].score(R[j, s]["feat"])}.items():
                    cal_sc.setdefault(name, []).append(v)
            m_cal = np.concatenate([score("margin", (j, s), T) for j in cal])
            kb_abst = K.abstain(K.r_margin(rk["kb_logits"]), K.budget_threshold(m_cal, g["budget"]))
            kb_pred = rk["kb_logits"].argmax(1)
            S["ood"].setdefault("pred_dist", []).append(np.bincount(kb_pred, minlength=3) / len(kb_pred))
            S["ood"].setdefault("smr_margin_only", []).append(float(np.mean((kb_pred == 0) & ~kb_abst)))
            for name in id_sc:
                tau = float(np.quantile(np.concatenate(cal_sc[name]), pc["ood_id_tpr"]))
                flag_kb, flag_id = kb_sc[name] >= tau, id_sc[name] >= tau
                S["ood"].setdefault(name, []).append((
                    K.auroc(np.r_[np.zeros(len(id_sc[name])), np.ones(len(kb_sc[name]))].astype(bool),
                            np.r_[id_sc[name], kb_sc[name]]),
                    float(np.mean(~flag_kb)), float(np.mean(~flag_id)),
                    float(np.mean((kb_pred == 0) & ~kb_abst & ~flag_kb))))
        y, pred = np.concatenate(cat["y"]), np.concatenate(cat["pred"])
        brg = np.concatenate(cat["bearing"])
        err = (pred != y)
        loss = {"01": err.astype(float), "cost": K.window_loss(y, pred, C, "cost")}
        S["mf1"] = macro_f1(confusion(y, pred))
        S["y"], S["pred"], S["bearing"], S["err"], S["loss"] = y, pred, brg, err, loss
        for rule in rules:
            r = np.concatenate(r_rule[rule])
            S["win"][rule, "r"] = r
            S["win"][rule, "auroc"] = K.auroc(err, r)
            S["win"][rule, "aurc"] = K.aurc(r, loss["01"])
            for b in pc["budgets"]:
                a = np.concatenate(abst[rule, b])
                S["win"][rule, b] = {
                    "abst": float(a.mean()), "R01": K.selective_risk(loss["01"], a),
                    "Rcost": K.selective_risk(loss["cost"], a),
                    "prec": float(err[a].mean()) if a.any() else np.nan,
                    "acc_risk": float(err[~a].mean()) if (~a).any() else np.nan, "mask": a}
        for b in pc["budgets"]:
            S["win"]["random", b] = {"abst": b, "R01": K.random_risk(loss["01"], b),
                                     "Rcost": K.random_risk(loss["cost"], b), "prec": float(err.mean())}
        # CRC realized on held-out bearings
        for kind in ("cost", "01"):
            for a in pc["crc_alphas"]:
                if crc_rows[kind, a, 0]["status"] != "OK":
                    S["crc"][kind, a] = {"status": crc_rows[kind, a, 0]["status"]}
                    continue
                ab = np.concatenate([crc_rows[kind, a, k]["abst_k"] for k in range(nf)])
                S["crc"][kind, a] = {
                    "status": "OK", "theta": [crc_rows[kind, a, k]["theta"] for k in range(nf)],
                    "abst": float(ab.mean()), "cal_abst": [S["cal_abst"][kind, a, k] for k in range(nf)],
                    "R_b": {b: float(np.mean(loss[kind][brg == b] * ~ab[brg == b])) for b in bearings},
                    "abst_b": {b: float(ab[brg == b].mean()) for b in bearings}}
        S["calib"] = {key: np.concatenate(v) for key, v in S["calib"].items()}
        per_seed.append(S)
    return {"seeds": per_seed, "bearings": bearings, "main": main, "rules": rules, "C": C, "gm_min": gm_min}


# ---------------------------------------------------------------- summaries
def per_bearing_table(A: dict, cfg: dict) -> list:
    pc, bearings, rows = cfg["phase1"]["p1c"], A["bearings"], []
    b20 = pc["g2a"]["budget"]
    for b in bearings:
        vals = []
        for S in A["seeds"]:
            sel = S["bearing"] == b
            y, pred, err = S["y"][sel], S["pred"][sel], S["err"][sel]
            ab = S["win"][A["main"], b20]["mask"][sel]
            enough = min(err.sum(), (~err).sum()) >= A["gm_min"]
            vals.append([
                err.mean(), S["loss"]["cost"][sel].mean(),
                np.mean(err & ~ab), np.mean(S["loss"]["cost"][sel] * ~ab), ab.mean(),
                np.mean((y > 0) & (pred == 0)), np.mean((y == 0) & (pred > 0)), np.mean((y > 0) & (pred > 0) & err),
                K.auroc(err, S["win"][A["main"], "r"][sel]) if enough else np.nan,
                *[S["lac"][a, b][0] for a in pc["lac_alphas"]]])
        v = np.array(vals, float)
        med = [np.median(c[~np.isnan(c)]) if (~np.isnan(c)).any() else np.nan for c in v.T]
        rows.append([b, CLASS_NAMES[int(A["seeds"][0]["y"][A["seeds"][0]["bearing"] == b][0])], *med])
    return rows


def boot_g2a(A: dict, cfg: dict, n_boot: int, rule: str = None) -> dict:
    """Bearing-bootstrap (within class) CIs; seeds averaged inside each resample."""
    pc = cfg["phase1"]["p1c"]
    rule = rule or A["main"]
    b20 = pc["g2a"]["budget"]
    bearings = A["bearings"]
    S0 = A["seeds"][0]
    classes = np.array([int(S0["y"][S0["bearing"] == b][0]) for b in bearings])
    idx = K.bearing_resamples(classes, n_boot)
    mc = np.random.default_rng(1)  # random-abstention baseline: one Monte Carlo draw per resample
    per = []
    for S in A["seeds"]:
        pos = {b: np.flatnonzero(S["bearing"] == b) for b in bearings}
        per.append((S, pos))

    def stat(sel_bearings, draw):
        d, au, ad = [], [], []
        for S, pos in per:
            w = np.concatenate([pos[bearings[i]] for i in sel_bearings])
            err, ab = S["err"][w], S["win"][rule, b20]["mask"][w]
            r_rand = np.mean(err & ~(mc.random(len(w)) < b20)) if draw else (1 - b20) * err.mean()
            d.append(r_rand - np.mean(err & ~ab))
            au.append(K.auroc(err, S["win"][rule, "r"][w]))
            ad.append(K.aurc(S["win"][rule, "r"][w], err.astype(float)) - K.aurc(S["win"]["entropy", "r"][w], err.astype(float)))
        return np.nanmean(d), np.nanmean(au), np.nanmean(ad)

    point = stat(np.arange(len(bearings)), False)  # point estimate: closed-form R_rand
    boots = np.array([stat(i, True) for i in idx])
    ci = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return {"delta": point[0], "delta_ci": tuple(ci[:, 0]), "auroc": point[1], "auroc_ci": tuple(ci[:, 1]),
            "aurc_diff": point[2], "aurc_diff_ci": tuple(ci[:, 2])}


def g2a(A: dict, cfg: dict, boot: dict) -> dict:
    pc, g = cfg["phase1"]["p1c"], cfg["phase1"]["p1c"]["g2a"]
    rule = A["main"]
    crc = [S["crc"]["cost", g["crc_alpha"]] for S in A["seeds"]]
    abst = float(np.mean([c["abst"] for c in crc]))
    cal_abst = np.mean([c["cal_abst"] for c in crc], axis=0)
    rb = {b: float(np.median([c["R_b"][b] for c in crc])) for b in A["bearings"]}
    n_ok = sum(v <= g["crc_alpha"] + 1e-12 for v in rb.values())
    flag = K.crc_flag(abst, cal_abst, pc["degenerate_abstain"], pc["usable_abstain"])
    degenerate = flag == "DEGENERATE"
    aurc_rule = float(np.mean([S["win"][rule, "aurc"] for S in A["seeds"]]))
    aurc_ent = float(np.mean([S["win"]["entropy", "aurc"] for S in A["seeds"]]))
    cond = {
        "A": boot["auroc"] >= g["auroc_min"],
        "B": boot["delta"] >= g["delta_min"] and boot["delta_ci"][0] > 0,
        "C": aurc_rule <= aurc_ent,
        "D": flag == "usable" and n_ok >= g["crc_min_bearings"],
        "F": boot["auroc"] < g["fail_auroc"] or boot["delta_ci"][0] <= 0,
    }
    out = K.g2a_outcome(*(bool(cond[c]) for c in "ABCDF"))
    return {"cond": {c: bool(v) for c, v in cond.items()}, "outcome": out, "route": K.route(out),
            "crc_abst": abst, "crc_cal_abst": cal_abst.tolist(), "crc_n_ok": n_ok, "crc_degenerate": degenerate,
            "crc_R_b": rb, "aurc_rule": aurc_rule, "aurc_entropy": aurc_ent, **boot}


def print_g2a(A: dict, cfg: dict, res: dict, label: str) -> None:
    g = cfg["phase1"]["p1c"]["g2a"]
    real_abst = np.mean([S["win"][A["main"], g["budget"]]["abst"] for S in A["seeds"]])
    print(f"\n=== Gate G2-A | rule r = {label} | abstain iff r >= theta ===")
    print(f"  A pooled error-AUROC {res['auroc']:.4f} CI [{res['auroc_ci'][0]:.4f}, {res['auroc_ci'][1]:.4f}] "
          f">= {g['auroc_min']}: {res['cond']['A']}")
    print(f"  B delta20 = R_rand - R_rule {res['delta']:+.4f} CI [{res['delta_ci'][0]:+.4f}, {res['delta_ci'][1]:+.4f}] "
          f">= {g['delta_min']} and CI lo > 0: {res['cond']['B']}  (realized abstention {real_abst:.4f}; "
          f"R_rand uses nominal b={g['budget']})")
    print(f"  C AURC rule {res['aurc_rule']:.4f} <= AURC entropy {res['aurc_entropy']:.4f}: {res['cond']['C']} "
          f"(diff {res['aurc_diff']:+.4f} CI [{res['aurc_diff_ci'][0]:+.4f}, {res['aurc_diff_ci'][1]:+.4f}])")
    print(f"  D CRC-CV alpha={g['crc_alpha']} (cost): held-out abstention {res['crc_abst']:.4f}, calibration abstention "
          f"per fold {np.round(res['crc_cal_abst'], 4).tolist()}, degenerate={res['crc_degenerate']}, "
          f"bearings R_b<=alpha {res['crc_n_ok']}/9: {res['cond']['D']}")
    print(f"  F (AUROC < {g['fail_auroc']} or delta20 CI lo <= 0): {res['cond']['F']}")
    print(f"G2-A OUTCOME ({label}): {res['outcome']} -> route: {res['route']}")


def report(A: dict, cfg: dict, out: Path, tag: str) -> None:
    pc = cfg["phase1"]["p1c"]
    seeds = A["seeds"]
    def mean(f):
        v = np.array([f(S) for S in seeds], float)
        return float(np.nanmean(v)) if (~np.isnan(v)).any() else np.nan
    print(f"\n--- Per held-out bearing ({tag}; median over seeds; main rule {A['main']}, b={pc['g2a']['budget']:.0%}) ---")
    print("R01/Rcost at b=0 (no abstention) and at b=20% (abstained = 0); error mix = share of the bearing's windows")
    head = (f"{'bearing':8}{'cls':>4}{'R01_0':>7}{'Rc_0':>7}{'R01_20':>7}{'Rc_20':>7}{'abst':>7}{'miss':>7}{'FA':>7}"
            f"{'OR<>IR':>7}{'errAUC':>7}" + "".join(f"{'LAC' + str(a):>8}" for a in pc["lac_alphas"]))
    print(head)
    rows = per_bearing_table(A, cfg)
    for r in rows:
        print(f"{r[0]:8}{r[1]:>4}" + "".join(fmt(v) for v in r[2:11]) + "".join(fmt(v, 8) for v in r[11:]))
    with open(out / f"per_bearing_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bearing", "class", "R01_0", "Rcost_0", "R01_20", "Rcost_20", "abst_20", "miss", "false_alarm",
                    "or_ir", "err_auroc", *[f"lac_cov_{a}" for a in pc["lac_alphas"]]])
        w.writerows(rows)

    print(f"\n--- Risk curves ({tag}; pooled, mean over seeds; selective risk = loss over ALL windows, abstained = 0) ---")
    print(f"{'rule':9}{'budget':>7}{'abst':>7}{'R01':>8}{'Rcost':>8}{'prec':>7}{'accRisk':>8}")
    curve = []
    for rule in (*A["rules"], "random"):
        for b in pc["budgets"]:
            m = {key: mean(lambda S: S["win"][rule, b].get(key, np.nan)) for key in ("abst", "R01", "Rcost", "prec", "acc_risk")}
            curve.append([rule, b, *m.values()])
            if b in (0.0, 0.10, 0.20, 0.30, 0.50):
                print(f"{rule:9}{b:>7.0%}{fmt(m['abst'])}{fmt(m['R01'], 8, 4)}{fmt(m['Rcost'], 8, 4)}{fmt(m['prec'])}"
                      f"{fmt(m['acc_risk'], 8)}")
    print("AURC (0/1): " + " | ".join(f"{r} {mean(lambda S: S['win'][r, 'aurc']):.4f}" for r in A["rules"])
          + " ; pooled error-AUROC: " + " | ".join(f"{r} {mean(lambda S: S['win'][r, 'auroc']):.4f}" for r in A["rules"]))
    with open(out / f"risk_curves_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "budget", "abst", "R01", "Rcost", "precision", "risk_accepted"])
        w.writerows(curve)

    print(f"\n--- CRC-CV (approximate; n=6 calibration bearings; {tag}, rule {A['main']}) ---")
    crc_rows = []
    for kind in ("cost", "01"):
        for a in pc["crc_alphas"]:
            cs = [S["crc"][kind, a] for S in seeds]
            if cs[0]["status"] != "OK":
                print(f"  loss={kind:4} alpha={a:.2f}: INFEASIBLE (floor 1/(n+1)=0.143 > alpha)")
                crc_rows.append([kind, a, "INFEASIBLE"] + [""] * 4)
                continue
            abst = float(np.mean([c["abst"] for c in cs]))
            cal = np.mean([c["cal_abst"] for c in cs], axis=0)
            rb = {b: float(np.median([c["R_b"][b] for c in cs])) for b in A["bearings"]}
            n_ok = sum(v <= a + 1e-12 for v in rb.values())
            flag = K.crc_flag(abst, cal, pc["degenerate_abstain"], pc["usable_abstain"])
            print(f"  loss={kind:4} alpha={a:.2f}: held-out abstention {abst:.4f} | calibration abstention per fold "
                  f"{np.round(cal, 4).tolist()} | bearings R_b<=alpha {n_ok}/9 | {flag}")
            print("     R_b: " + " ".join(f"{b}={v:.3f}" for b, v in rb.items()))
            print("     abstention_b: " + " ".join(
                f"{b}={np.median([c['abst_b'][b] for c in cs]):.3f}" for b in A["bearings"]))
            crc_rows.append([kind, a, flag, abst, n_ok, json.dumps(rb), json.dumps(cal.tolist())])
        astar = " | ".join(f"b={b:.0%}: {np.mean([np.mean(S['astar'][kind, b]) for S in seeds]):.4f}"
                           for b in pc["alpha_star_budgets"])
        print(f"  certifiable alpha*(b), loss={kind}: {astar}")
    with open(out / f"crc_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["loss", "alpha", "flag", "heldout_abst", "n_bearings_ok", "R_b", "cal_abst_per_fold"])
        w.writerows(crc_rows)


def miss_cost_sweep(R, cfg, folds, seeds) -> None:
    pc = cfg["phase1"]["p1c"]
    print("\n--- Miss-cost sensitivity (spec 4.5; only C[fault, H] changes; margin rule) ---")
    base = cfg["phase1"]["cost_matrix"]
    for mc in pc["miss_costs"]:
        cfg2 = json.loads(json.dumps(cfg))
        cfg2["phase1"]["cost_matrix"] = K.cost_matrix(base, mc).tolist()
        A = analyze(R, cfg2, folds, seeds, "margin")
        rc0 = np.mean([S["win"]["margin", 0.0]["Rcost"] for S in A["seeds"]])
        rc20 = np.mean([S["win"]["margin", 0.2]["Rcost"] for S in A["seeds"]])
        cs = [S["crc"]["cost", 0.2] for S in A["seeds"]]
        rb = [np.median([c["R_b"][b] for c in cs]) for b in A["bearings"]]
        print(f"  miss cost {mc:>2}: Rcost b=0 {rc0:.4f} | b=20% {rc20:.4f} | CRC alpha=0.20 held-out abstention "
              f"{np.mean([c['abst'] for c in cs]):.4f}, bearings R_b<=0.20 {sum(v <= 0.2 for v in rb)}/9")


def calib_ood_report(A: dict, cfg: dict, out: Path, tag: str) -> dict:
    pc = cfg["phase1"]["p1c"]
    seeds = A["seeds"]
    res = {}
    for key, name in (("p1", "T=1"), ("pT", "cross-fit T")):
        ys = [S["y"] for S in seeds]
        res[key] = [np.mean([K.ece(S["calib"][key], y, pc["ece_bins"]) for S, y in zip(seeds, ys)]),
                    np.mean([K.nll(S["calib"][key], y) for S, y in zip(seeds, ys)]),
                    np.mean([K.brier(S["calib"][key], y) for S, y in zip(seeds, ys)])]
    res["T"] = np.mean([S["T"] for S in seeds], axis=0).tolist()
    print(f"\n--- Calibration ({tag}; pooled OOF, mean over seeds) ---")
    print(f"  T per fold (cross-fit, mean over seeds): {np.round(res['T'], 4).tolist()}")
    for key, name in (("p1", "T=1"), ("pT", "cross-fit T")):
        print(f"  {name:12} ECE(15) {res[key][0]:.4f} | NLL {res[key][1]:.4f} | Brier {res[key][2]:.4f}")
    print(f"\n--- OOD: KB23 vs each fold's held-out ID windows ({tag}; tau = ID {pc['ood_id_tpr']:.0%} quantile from "
          f"folds != k; mean over 9 runs) ---")
    dist = np.mean([np.mean(S["ood"]["pred_dist"], axis=0) for S in seeds], axis=0)
    print(f"  KB23 Edge predictions H/OR/IR: {dist[0]:.3f}/{dist[1]:.3f}/{dist[2]:.3f} | Silent Miss Rate @20% "
          f"(margin abstention only): {np.mean([np.mean(S['ood']['smr_margin_only']) for S in seeds]):.4f}")
    print(f"  {'score':15}{'AUROC':>8}{'FPR@95TPR':>11}{'ID TPR':>8}{'SMR@20%':>9}")
    rows = []
    for name in ("MSP", "entropy", "energy", "a(x)=pOR*pIR", "Mahalanobis"):
        v = np.mean([np.mean(S["ood"][name], axis=0) for S in seeds], axis=0)
        res[name] = v.tolist()
        rows.append([name, *v])
        print(f"  {name:15}{v[0]:>8.4f}{v[1]:>11.4f}{v[2]:>8.4f}{v[3]:>9.4f}")
    best = max(("MSP", "entropy", "energy", "a(x)=pOR*pIR", "Mahalanobis"), key=lambda n: res[n][0])
    runs_au = np.concatenate([np.array(S["ood"][best])[:, 0] for S in seeds])
    runs_smr = np.concatenate([np.array(S["ood"][best])[:, 3] for S in seeds])
    g3 = "PASS" if res[best][0] >= 0.75 and res[best][3] <= 0.05 else (
        "FAIL (AUROC < 0.65: negative result)" if res[best][0] < 0.65 else "neither pass nor fail branch")
    print(f"  G3 (spec sec 7, soft): best KB23 score {best} AUROC {res[best][0]:.4f} [9-run range {runs_au.min():.4f}, "
          f"{runs_au.max():.4f}], SMR {res[best][3]:.4f} [{runs_smr.min():.4f}, {runs_smr.max():.4f}] -> {g3}. "
          f"Bearing-bootstrap CI not computable (one OOD bearing); 'best' is chosen on KB23 itself.")
    with open(out / f"ood_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["score", "auroc", "fpr_at_95tpr", "id_tpr", "silent_miss_rate_20"])
        w.writerows(rows)
    with open(out / f"calibration_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "ece", "nll", "brier"])
        w.writerow(["T=1", *res["p1"]]); w.writerow(["cross-fit T", *res["pT"]])
    return res


def ptq_report(Rf, Ri, Af, Ai, cf, ci, cfg, folds, seeds, out) -> None:
    """INT8 vs FP32, and FP32-calibrated thresholds applied to INT8 logits."""
    pc = cfg["phase1"]["p1c"]
    C = K.cost_matrix(cfg["phase1"]["cost_matrix"])
    mf = lambda A: float(np.mean([S["mf1"] for S in A["seeds"]]))
    agree = np.mean([np.mean(Rf[key]["logits"].argmax(1) == Ri[key]["logits"].argmax(1)) for key in Rf])
    print("\n--- INT8 PTQ-sim (E1-noRMS, amended sec 4.6; activation ranges = fold-training min/max) ---")
    print(f"  argmax agreement INT8 vs FP32 {agree:.4f} | MF1 FP32 {mf(Af):.4f} INT8 {mf(Ai):.4f} (d {mf(Ai) - mf(Af):+.4f})")
    print(f"  ECE(T=1) FP32 {cf['p1'][0]:.4f} INT8 {ci['p1'][0]:.4f} (d {ci['p1'][0] - cf['p1'][0]:+.4f}) | "
          f"T per fold FP32 {np.round(cf['T'], 4).tolist()} INT8 {np.round(ci['T'], 4).tolist()}")
    print("  KB23 AUROC FP32 -> INT8: " + " | ".join(
        f"{n} {cf[n][0]:.4f}->{ci[n][0]:.4f}" for n in ("MSP", "entropy", "energy", "a(x)=pOR*pIR", "Mahalanobis")))
    # threshold transfer: thresholds fit on FP32 calibration folds, applied to INT8 fold-k outputs
    bearings = Af["bearings"]
    nf, a_lac, b20, a_crc = len(folds), 0.10, pc["g2a"]["budget"], pc["g2a"]["crc_alpha"]
    tab = {key: {b: [] for b in bearings} for key in ("cov_f", "cov_x", "r20_f", "r20_x", "crc_f", "crc_x")}
    for s in seeds:
        for k in range(nf):
            cal = [j for j in range(nf) if j != k]
            cl = np.concatenate([Rf[j, s]["logits"] for j in cal]); cy = np.concatenate([Rf[j, s]["y"] for j in cal])
            sets_f = K.lac_sets(cl, cy, Rf[k, s]["logits"], a_lac)
            sets_x = K.lac_sets(cl, cy, Ri[k, s]["logits"], a_lac)
            th20 = K.budget_threshold(np.concatenate([K.r_margin(Rf[j, s]["logits"]) for j in cal]), b20)
            r_cal_b, l_cal_b = [], []
            for j in cal:
                for b in folds[j]:
                    sel = Rf[j, s]["bearing"] == b
                    r_cal_b.append(K.r_margin(Rf[j, s]["logits"][sel]))
                    l_cal_b.append(K.window_loss(Rf[j, s]["y"][sel], Rf[j, s]["logits"][sel].argmax(1), C, "cost"))
            th_crc = K.crc_threshold(r_cal_b, l_cal_b, a_crc)["theta"]
            for b in folds[k]:
                sel = Rf[k, s]["bearing"] == b
                y = Rf[k, s]["y"][sel]
                for v, R_, sets in (("f", Rf, sets_f), ("x", Ri, sets_x)):
                    lg = R_[k, s]["logits"][sel]
                    r = K.r_margin(lg)
                    tab["cov_" + v][b].append(np.mean(sets[sel][np.arange(sel.sum()), y]))
                    tab["r20_" + v][b].append(np.mean((lg.argmax(1) != y) & ~K.abstain(r, th20)))
                    tab["crc_" + v][b].append(np.mean(K.window_loss(y, lg.argmax(1), C, "cost") * ~K.abstain(r, th_crc)))
    med = {key: {b: float(np.median(v)) for b, v in d.items()} for key, d in tab.items()}
    print("  FP32-calibrated thresholds applied to FP32 (f) vs INT8 (x) logits, per bearing (median over seeds):")
    print(f"  {'bearing':8}{'LACcov f':>9}{'x':>7}{'R01@20 f':>10}{'x':>7}{'CRCcost f':>10}{'x':>7}")
    rows = []
    for b in bearings:
        r = [med[key][b] for key in ("cov_f", "cov_x", "r20_f", "r20_x", "crc_f", "crc_x")]
        rows.append([b, *r])
        print(f"  {b:8}{r[0]:>9.3f}{r[1]:>7.3f}{r[2]:>10.3f}{r[3]:>7.3f}{r[4]:>10.3f}{r[5]:>7.3f}")
    viol = lambda key: sum(med[key][b] > a_crc + 1e-12 for b in bearings)
    under = lambda key: sum(med[key][b] < 1 - a_lac - 1e-12 for b in bearings)
    print(f"  LAC alpha=0.10 under-covered bearings: FP32 {under('cov_f')}/9 -> INT8 {under('cov_x')}/9 | "
          f"CRC alpha=0.20 (cost) bearings with R_b > alpha: FP32 {viol('crc_f')}/9 -> INT8 {viol('crc_x')}/9")
    with open(out / "ptq.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bearing", "lac_cov_fp32", "lac_cov_int8", "r01_20_fp32", "r01_20_int8", "crc_cost_fp32",
                    "crc_cost_int8"])
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--int8", action="store_true", help="also run the INT8 PTQ-sim")
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    R, info, cfg, folds, seeds = build_inputs(args.smoke, args.int8)
    pc = cfg["phase1"]["p1c"]
    n_boot = 50 if args.smoke else pc["n_boot"]
    out = D.ROOT / "runs" / ("p1c_smoke" if args.smoke else "p1c")
    out.mkdir(parents=True, exist_ok=True)
    tag = "SMOKE: synthetic data, numbers and verdicts are meaningless" if args.smoke else f"cfg_hash={info['cfg_hash']}"
    print(f"=== P1-C | Edge {pc['edge_arm']} {pc['edge_model']} | abstain-and-inspect | {tag} ===")
    print(f"OOF windows per fold {info['n_oof']} | KB23 windows {info['n_kb23']} (OOD-dev only) | "
          f"CPU re-inference vs saved OOF logits: max |diff| {info['max_logit_reinfer_diff']:.2e}")

    Af = analyze(R["fp32"], cfg, folds, seeds, "margin")
    report(Af, cfg, out, "fp32_margin")
    res = g2a(Af, cfg, boot_g2a(Af, cfg, n_boot))
    print_g2a(Af, cfg, res, "-margin")
    verdicts = {"primary": {"rule": "margin", **{k: v for k, v in res.items() if k in ("cond", "outcome", "route")}}}

    if res["outcome"] in ("Failure", "Not met"):
        print("\nPre-registered route -> P-2: ONE re-test with the fixed score r = min_c Mahalanobis^2 "
              "(tied Ledoit-Wolf, fold-training penultimate features)")
        Ap = analyze(R["fp32"], cfg, folds, seeds, "p2")
        report(Ap, cfg, out, "fp32_p2")
        res2 = g2a(Ap, cfg, boot_g2a(Ap, cfg, n_boot))
        print_g2a(Ap, cfg, res2, "P-2 Mahalanobis")
        verdicts["p2"] = {"rule": "p2", **{k: v for k, v in res2.items() if k in ("cond", "outcome", "route")}}
        if res2["outcome"] not in ("Success", "Partial"):
            print("TERMINAL RULE: P-2 did not reach Success or Partial -> negative result; stop. "
                  "No further scores, thresholds or levers without approval.")
    else:
        print("P-2 re-test not triggered.")

    miss_cost_sweep(R["fp32"], cfg, folds, seeds)
    cf = calib_ood_report(Af, cfg, out, "fp32")
    if args.int8:
        Ai = analyze(R["int8"], cfg, folds, seeds, "margin")
        ci = calib_ood_report(Ai, cfg, out, "int8")
        ptq_report(R["fp32"], R["int8"], Af, Ai, cf, ci, cfg, folds, seeds, out)
    with open(out / "g2a.json", "w") as f:
        json.dump(verdicts, f, indent=2)
    print(f"\nTables written to {out}")


if __name__ == "__main__":
    main()
