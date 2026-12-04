"""P1-C calibration / risk-control / PTQ tests (all synthetic, CPU)."""
import itertools

import numpy as np
import pytest
import torch
from sklearn.metrics import log_loss, roc_auc_score

from ml.src.calibration import risk as K
from ml.src.calibration.ptq import Int8Edge, act_qparams, fold_bn, quant_bias, quant_weight
from ml.src.models import data as D
from ml.src.models.edge import build_model
from ml.src.models.eval_machine_shift import bearing_stats, margins

C = K.cost_matrix([[0, 1, 1], [10, 0, 2], [10, 2, 0]])
GM = {"min_count_for_auroc": 10, "confident_wrong_pct": 80, "alpha": 0.10, "deferral_budget": 0.20}


def rng_logits(n, seed=0, scale=2.0):
    return np.random.default_rng(seed).normal(0, scale, (n, 3))


# ---------------------------------------------------------------- score direction (higher r = more uncertain)
def test_margin_score_direction_and_tie_rule():
    lg = np.array([[5.0, 0.0, 0.0], [1.0, 0.9, 0.0], [2.0, 1.0, 0.0]])  # margins 5, 0.1, 1
    r = K.r_margin(lg)
    assert np.allclose(r, -margins(lg))
    assert np.argmax(r) == 1 and np.argmin(r) == 0  # lowest margin = most uncertain
    th = K.budget_threshold(r, 1 / 3 + 1e-9)
    assert list(K.abstain(r, th)) == [False, True, False]
    assert K.abstain(np.array([0.5]), 0.5)[0]       # exactly at theta -> abstains (inclusive)
    assert not K.abstain(r, np.inf).any() and K.abstain(r, -np.inf).all()


def test_entropy_and_cost_scores_higher_is_more_uncertain():
    sure, unsure = np.array([[8.0, 0.0, 0.0]]), np.array([[0.1, 0.0, 0.05]])
    assert K.r_entropy(unsure)[0] > K.r_entropy(sure)[0]
    assert K.r_ts_cost(unsure, 1.0, C)[0] > K.r_ts_cost(sure, 1.0, C)[0]
    assert 0.0 <= K.r_entropy(unsure)[0] <= 1.0


def test_budget_quantile_gives_about_b_abstention():
    r = np.random.default_rng(1).normal(size=20000)
    for b in (0.05, 0.10, 0.20, 0.50):
        assert abs(K.abstain(r, K.budget_threshold(r, b)).mean() - b) < 2e-3
    assert K.budget_threshold(r, 0.0) == np.inf and K.budget_threshold(r, 1.0) == -np.inf


def test_abstention_set_matches_gm_rule():
    """r = -m, theta = (1-b)-quantile of r gives the same set as G-M's m <= b-quantile of m."""
    rng = np.random.default_rng(2)
    cal, lg = rng_logits(3001, 3), rng_logits(800, 4)
    cal_y, y = rng.integers(0, 3, 3001), rng.integers(0, 3, 800)
    gm = bearing_stats(lg, y, cal, cal_y, GM)
    ab = K.abstain(K.r_margin(lg), K.budget_threshold(K.r_margin(cal), 0.20))
    assert ab.mean() == pytest.approx(gm["defer_rate"])
    assert np.mean((lg.argmax(1) != y) & ~ab) == pytest.approx(gm["r_b"])


# ---------------------------------------------------------------- CRC
def crc_case(seed=0, n=6, w=200):
    rng = np.random.default_rng(seed)
    rs, ls = [], []
    for _ in range(n):
        r = rng.normal(size=w)
        ls.append((rng.random(w) < 1 / (1 + np.exp(-2 * r))).astype(float))  # uncertain -> more errors
        rs.append(r)
    return rs, ls


def test_crc_hand_case():
    # one bearing per call is not allowed by construction; 2 bearings, n=2 -> floor 1/3
    rs = [np.array([0.0, 1.0, 2.0]), np.array([0.5, 1.5, 2.5])]
    ls = [np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 1.0])]
    # L(theta): theta=+inf -> mean(1/3, 2/3)=1/2 ; theta=2.5 -> (1/3+1/3)/2=1/3 ; theta=2.0 -> (0+1/3)/2=1/6 ;
    # theta=1.5 -> 0. bound = 2/3 L + 1/3. alpha=0.5 needs L <= 1/4 -> largest theta = 2.0
    out = K.crc_threshold(rs, ls, 0.5)
    assert out["status"] == "OK" and out["theta"] == 2.0
    assert K.crc_threshold(rs, ls, 0.70)["theta"] == np.inf  # bound(+inf) = 2/3*1/2 + 1/3 = 2/3 <= 0.70


def test_crc_curve_monotone_in_theta():
    rs, ls = crc_case()
    th = np.sort(np.r_[-np.inf, np.concatenate(rs), np.inf])
    L = K.crc_curve(rs, ls, th)
    assert np.all(np.diff(L) >= -1e-12) and L[0] == 0.0


def test_crc_theta_hat_is_largest_valid_theta():
    """theta-hat satisfies the bound and NO larger candidate theta (observed r values and +inf) does."""
    for seed, alpha in itertools.product(range(5), (0.15, 0.20, 0.30, 0.50)):
        rs, ls = crc_case(seed)
        n = len(rs)
        out = K.crc_threshold(rs, ls, alpha)
        assert out["status"] == "OK"
        th = out["theta"]
        assert K.crc_bound(K.crc_curve(rs, ls, np.array([th])), n)[0] <= alpha + 1e-12
        cands = np.r_[np.unique(np.concatenate(rs)), np.inf]
        larger = cands[cands > th]
        assert not np.any(K.crc_bound(K.crc_curve(rs, ls, larger), n) <= alpha + 1e-12)


def test_crc_alpha_010_infeasible_with_six_bearings():
    rs, ls = crc_case()
    out = K.crc_threshold(rs, ls, 0.10)
    assert out["status"] == "INFEASIBLE" and out["theta"] is None and out["floor"] == pytest.approx(1 / 7)


def test_crc_flag():
    assert K.crc_flag(0.85, [0.1, 0.1, 0.1]) == "DEGENERATE"
    assert K.crc_flag(0.40, [0.1, 0.81, 0.1]) == "DEGENERATE"
    assert K.crc_flag(0.80, [0.1]) == "DEGENERATE"
    assert K.crc_flag(0.50, [0.5]) == "usable"
    assert K.crc_flag(0.60, [0.5]) == "costly"


def test_alpha_star_formula():
    rs, ls = crc_case()
    th = K.budget_threshold(np.concatenate(rs), 0.3)
    L = np.mean([np.mean(l * (r < th)) for r, l in zip(rs, ls)])
    assert K.alpha_star(rs, ls, th) == pytest.approx(6 / 7 * L + 1 / 7)


# ---------------------------------------------------------------- losses and baselines
def test_cost_and_01_losses():
    y = np.array([0, 0, 1, 1, 2, 2, 1, 2, 0])
    p = np.array([0, 1, 0, 2, 0, 1, 1, 2, 2])
    assert np.allclose(K.window_loss(y, p, C, "cost"), [0, 0.1, 1.0, 0.2, 1.0, 0.2, 0, 0, 0.1])
    assert np.allclose(K.window_loss(y, p, C, "01"), (y != p).astype(float))
    for mc in (5, 20):
        C2 = K.cost_matrix([[0, 1, 1], [10, 0, 2], [10, 2, 0]], mc)
        diff = C2 != C
        assert diff[1, 0] and diff[2, 0] and diff.sum() == 2 and C2[1, 0] == mc


def test_random_abstention_expectation():
    rng = np.random.default_rng(0)
    loss = (rng.random(5000) < 0.3).astype(float)
    b = 0.2
    mc = [K.selective_risk(loss, rng.random(5000) < b) for _ in range(2000)]
    assert np.mean(mc) == pytest.approx(K.random_risk(loss, b), abs=1e-3)


def test_auroc_and_aurc():
    rng = np.random.default_rng(0)
    pos, s = rng.random(500) < 0.3, rng.normal(size=500)
    assert K.auroc(pos, s) == pytest.approx(roc_auc_score(pos, s))
    loss = np.array([0, 0, 1, 1.0])
    assert K.aurc(np.array([0, 1, 2, 3.0]), loss) < K.aurc(np.array([3, 2, 1, 0.0]), loss)


# ---------------------------------------------------------------- calibration and LAC
def test_temperature_recovers_known_t():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, (20000, 3))
    y = np.array([rng.choice(3, p=p) for p in K.probs(z)])
    assert K.fit_temperature(z * 2.0, y) == pytest.approx(2.0, rel=0.05)


def test_ece_nll_brier():
    p = np.array([[0.9, 0.05, 0.05], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.3, 0.3, 0.4]])
    y = np.array([0, 1, 1, 2])
    # bins (15): 0.9 -> bin 13 acc 1; 0.6 -> bin 9 acc 0; 0.7 -> bin 10 acc 1; 0.4 -> bin 6 acc 1
    assert K.ece(p, y) == pytest.approx((0.1 + 0.6 + 0.3 + 0.6) / 4)
    assert K.nll(p, y) == pytest.approx(log_loss(y, p))
    assert K.brier(p, y) == pytest.approx(np.mean(np.sum((p - np.eye(3)[y]) ** 2, 1)))


def test_lac_coverage_exchangeable():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, (6000, 3))
    y = np.array([rng.choice(3, p=p) for p in K.probs(z)])
    for a in (0.05, 0.10, 0.20):
        sets = K.lac_sets(z[:3000], y[:3000], z[3000:], a)
        assert sets[np.arange(3000), y[3000:]].mean() >= 1 - a - 0.02


# ---------------------------------------------------------------- gate logic
def test_g2a_outcomes_exhaustive_exclusive():
    seen = set()
    for A, B, Cc, Dd, F in itertools.product((False, True), repeat=5):
        out = K.g2a_outcome(A, B, Cc, Dd, F)
        assert out in K.OUTCOMES
        seen.add(out)
        if F:
            assert out == "Failure"
        elif A and B and Cc:
            assert out == ("Success" if Dd else "Partial")
        else:
            assert out == "Not met"
    assert seen == set(K.OUTCOMES)
    assert K.route("Failure") == K.route("Not met") == "P-2"


def test_mahalanobis_fit_only_on_passed_arrays():
    rng = np.random.default_rng(0)
    f_tr, y_tr = rng.normal(size=(300, 8)), rng.integers(0, 3, 300)
    m = K.TiedMahalanobis().fit(f_tr, y_tr)
    assert m.n_fit == 300
    s0 = m.score(rng.normal(size=(50, 8)))
    far = m.score(rng.normal(size=(50, 8)) + 10)
    assert far.mean() > s0.mean()  # higher = more atypical
    m2 = K.TiedMahalanobis().fit(f_tr, y_tr)
    m2.score(rng.normal(size=(50, 8)) + 100)  # scoring never refits
    assert np.allclose(m.prec, m2.prec) and np.allclose(m.means, m2.means)


# ---------------------------------------------------------------- PTQ
def trained_like_edge(seed=0):
    torch.manual_seed(seed)
    model = build_model("E1-noRMS").eval()
    for mod in model.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2)
    model.head.weight.data.mul_(100.0)  # trained-scale logits (an untrained head gives margins of ~5 INT8 steps)
    return model


def test_folded_bn_matches_float_model():
    model = trained_like_edge()
    S = torch.randn(64, 2, 128)
    q = Int8Edge(model)
    with torch.no_grad():
        ref = model(S).numpy()
    assert np.allclose(q.float_logits(S), ref, atol=1e-5)


def test_weight_and_bias_quantization():
    w = torch.randn(16, 2, 7)
    wq, s, q = quant_weight(w)
    assert q.abs().max() <= 127 and torch.all(q == torch.round(q))
    assert torch.allclose(q.reshape(16, -1).abs().amax(1), torch.full((16,), 127.0))  # per-channel symmetric
    assert (wq - w).abs().max() <= s.max() / 2 + 1e-7
    b = torch.randn(16)
    bq, qb = quant_bias(b, 0.02, s)
    assert torch.all(qb == torch.round(qb)) and torch.allclose(bq, qb * 0.02 * s)
    sc, zp = act_qparams(-1.0, 3.0)
    assert -128 <= zp <= 127 and sc == pytest.approx(4.0 / 255)


def test_int8_agreement_and_calibration_ranges():
    model = trained_like_edge()
    S_cal, S = torch.randn(512, 2, 128), torch.randn(512, 2, 128)
    q = Int8Edge(model).calibrate(S_cal)
    assert q.n_calib == 512
    lq, fq = q.forward(S)
    assert fq.shape == (512, 256)
    lf = q.float_logits(S)
    dis = lq.argmax(1) != lf.argmax(1)
    assert np.mean(~dis) >= 0.95
    top = np.sort(lf, 1)
    assert np.all((top[:, -1] - top[:, -2])[dis] < 8 * q.qp[-1][0])  # flips only on near-ties
    r0 = list(q.ranges)
    q.forward(S * 50)                           # inference never changes the ranges
    assert q.ranges == r0
    assert Int8Edge(model).calibrate(S_cal * 2).ranges != r0  # ranges come from the windows passed in


# ---------------------------------------------------------------- loader guards
def test_load_features_whitelist_and_no_raw(monkeypatch):
    with pytest.raises(ValueError):
        D.load_features("test")
    opened = []
    real = np.load

    def spy(path, *a, **k):
        opened.append(str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(np, "load", spy)
    try:
        out = D.load_features("ood_combined", arm="v2")
    except FileNotFoundError:
        pytest.skip("V2 features not built")
    assert set(out["bearing"]) == {"KB23"}
    assert all("features_" in p.replace("\\", "/").split("/")[-1] for p in opened)
    assert not any(x in p for p in opened for x in ("features_test", "KB24", "KB27"))


def test_crossfit_thresholds_ignore_heldout_fold():
    """Thresholds/T for fold k must not change when fold k's own outputs change."""
    from ml.src.models.eval_p1c import analyze
    cfg = D.load_cfg()
    folds, seeds = D.frozen_folds(cfg), [0]
    rng = np.random.default_rng(0)

    def make(perturb):
        R = {}
        for k, f in enumerate(folds):
            n = 60 * len(f)
            y = np.repeat(np.arange(3), 60)
            lg = rng_logits(n, 10 + k) + 2 * np.eye(3)[y]
            if perturb and k == 0:
                lg = lg + np.random.default_rng(99).normal(0, 5, lg.shape)
            R[k, 0] = {"y": y, "bearing": np.repeat(np.array(f), 60), "tr_y": np.tile(np.arange(3), 40),
                       "logits": lg, "feat": rng_logits(n, 20 + k), "tr_feat": rng_logits(120, 30 + k),
                       "kb_logits": rng_logits(30, 40 + k), "kb_feat": rng_logits(30, 50 + k)}
        return R

    a, b = analyze(make(False), cfg, folds, seeds), analyze(make(True), cfg, folds, seeds)
    assert a["seeds"][0]["T"][0] == b["seeds"][0]["T"][0]
    assert a["seeds"][0]["T"][1] != b["seeds"][0]["T"][1]  # sanity: fold 0 does calibrate fold 1
    ta, tb = a["seeds"][0]["crc"]["cost", 0.2]["theta"], b["seeds"][0]["crc"]["cost", 0.2]["theta"]
    assert ta[0] == tb[0]


def test_eval_p1c_smoke_end_to_end(capsys):
    from ml.src.models.eval_p1c import main
    if not (D.ROOT / "runs" / "v2_smoke").exists():
        pytest.skip("no V2 smoke runs")
    main(["--smoke", "--int8"])
    out = capsys.readouterr().out
    assert "G2-A OUTCOME (-margin)" in out and "INFEASIBLE (floor 1/(n+1)=0.143 > alpha)" in out
    assert "KB24" not in out and "KB27" not in out
