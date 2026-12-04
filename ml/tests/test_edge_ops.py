"""Slice 1/2 guards. Runs without data/: every npz and .mat used here is synthetic and lives in tmp dirs."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
import torch
import torch.nn as nn
import scipy.io as sio

from ml.src.data.build_paderborn import build_dataset, segment_windows, split_bearings
from ml.src.dsp import features as F
from ml.src.dsp.features import compute_artifact_hash
from ml.src.models import data as D
from ml.src.models.edge import MODEL_NAMES, build_model, inspect_model
from ml.src.models.eval_machine_shift import bearing_stats, conformal_qhat, gate_g0, gate_verdict
from ml.src.models.train_cv import assert_out_dir_compatible, run_dir

CFG = D.load_cfg()
# compute_artifact_hash of the pre-Phase-1 config with no npz files present: covers
# dataset + dsp + FEATURE_NAMES, i.e. every non-data input of cfg_hash=cdc1e23be589.
CONFIG_ONLY_HASH = "82631f605e03"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_allow_list_params_and_shapes(name):
    model = build_model(name).eval()
    info = inspect_model(model)
    assert info["n_params"] < 30_000
    S, z = torch.randn(4, 2, 128), torch.randn(4, 1)
    assert model(S, z).shape == (4, 3)
    assert model.features(S, z).shape == (4, 257 if name == "E1" else 256)


def test_param_counts_match_spec():
    counts = {n: inspect_model(build_model(n))["n_params"] for n in MODEL_NAMES}
    assert counts == {"E1": 17862, "E1-noRMS": 17859, "E0": 10035}


def test_inspector_rejects_disallowed_op_and_oversize():
    with pytest.raises(ValueError, match="allow-list"):
        inspect_model(nn.Sequential(nn.Sequential(nn.AdaptiveAvgPool1d(4))))
    with pytest.raises(ValueError, match="params"):
        inspect_model(nn.Sequential(nn.Linear(200, 200)))


@pytest.mark.parametrize("name", ["test", "features_test", "ood_test", "TEST"])
def test_load_split_refuses_test(name, tmp_path):
    with pytest.raises(ValueError, match="forbidden"):
        D.load_split(name, proc_dir=tmp_path)


def _write_split(path, name, bearings, labels, wins=4):
    """Fake {name}.npz + features_{name}.npz with exact 50% overlap per file."""
    rng = np.random.default_rng(0)
    X, y, meta = [], [], []
    for b, label in zip(bearings, labels):
        sig = rng.standard_normal((2, 1024 + 512 * (wins - 1))).astype(np.float32)
        X += [sig[:, j * 512 : j * 512 + 1024] for j in range(wins)]
        y += [label] * wins
        meta += [f"{b}:N15_M07_F10_{b}_1.mat"] * wins
    X, y, meta = np.stack(X), np.array(y), np.array(meta)
    np.savez(path / f"{name}.npz", X=X, y=y, meta=meta)
    ids = np.ones(len(y), bool) if name == "ood_combined" else y < 3
    np.savez(path / f"features_{name}.npz", S=np.zeros((ids.sum(), 2, 128), np.float32),
             F_raw=np.ones((ids.sum(), 19), np.float32), y=y[ids], meta=meta[ids], cfg_hash=D.FROZEN_CFG_HASH)


def test_ood_test_bearings_excluded(tmp_path):
    assert tuple(CFG["phase1"]["ood_test"]) == D.OOD_TEST_BEARINGS
    _write_split(tmp_path, "ood_combined", ["KB23", "KB24", "KB27"], [3, 3, 3])
    out = D.load_split("ood_combined", proc_dir=tmp_path)
    assert set(out["bearing"]) == {"KB23"} and len(out["X"]) == len(out["S"]) == 4


def test_train_drops_ood_rows_and_stays_aligned(tmp_path):
    _write_split(tmp_path, "train", ["K001", "KB24", "KA04"], [0, 3, 1])
    out = D.load_split("train", proc_dir=tmp_path)
    assert sorted(set(out["bearing"])) == ["K001", "KA04"] and len(out["X"]) == 8


def test_foreign_bearing_in_train_raises(tmp_path):
    _write_split(tmp_path, "train", ["K001", "K005"], [0, 0])
    with pytest.raises(AssertionError, match="Unexpected bearings"):
        D.load_split("train", proc_dir=tmp_path)


def test_chronology_assertions():
    data = D.make_synthetic(D.frozen_folds(CFG), wins_per_file=5)
    X, meta = data["X"], data["meta"]
    D.assert_chronological(X, meta, overlap=True)

    shuffled = X.copy()
    shuffled[[1, 3]] = shuffled[[3, 1]]  # two windows of the same file swapped
    with pytest.raises(AssertionError, match="chronological"):
        D.assert_chronological(shuffled, meta, overlap=True)

    split_file = meta.copy()
    split_file[[0, 5]] = split_file[[5, 0]]  # windows of one file no longer contiguous
    with pytest.raises(AssertionError, match="contiguous"):
        D.assert_chronological(X, split_file, overlap=False)


def test_meta_with_window_index_is_rejected():
    with pytest.raises(AssertionError, match="meta format"):
        D.parse_bearings(np.array(["K001:file.mat:3"]))


def test_nonoverlap_subsampling_is_per_file():
    meta = np.array(["K001:a.mat"] * 5 + ["K001:b.mat"] * 4 + ["K002:c.mat"] * 3)
    idx = D.nonoverlap_indices(meta, np.char.startswith(meta, "K001"))
    assert idx.tolist() == [0, 2, 4, 5, 7]


def test_frozen_folds_one_bearing_per_class():
    data = D.make_synthetic(D.frozen_folds(CFG), wins_per_file=3)
    masks = D.build_folds(data["y"], data["bearing"], D.frozen_folds(CFG))
    assert len(masks) == 3
    for train, held in masks:
        assert not set(data["bearing"][train]) & set(data["bearing"][held])
        assert len(set(data["bearing"][held])) == 3
    train_split = {b for bs in CFG["splits"]["train"].values() for b in bs}
    assert set(data["bearing"]) == train_split
    with pytest.raises(AssertionError, match="per class"):
        D.build_folds(data["y"], data["bearing"],
                      [["K001", "K002", "KI16"], ["KA04", "KA16", "KI04"], ["K003", "KA15", "KI14"]])


def test_scaler_uses_f_raw_training_windows_only():
    F_raw = np.ones((6, 19), np.float32)
    F_raw[:, D.VIB_RMS] = np.exp([0.0, 1.0, 2.0, 50.0, 50.0, 50.0])
    mu, sd = D.fit_scaler(D.log_vib_rms(F_raw)[:3])
    assert mu == pytest.approx(1.0) and sd == pytest.approx(np.std([0, 1, 2]), rel=1e-5)


def test_augmentations_shape_range_and_seeding():
    S = torch.randn(16, 2, 128) * 4
    aug, original = CFG["phase1"]["augment"], S.clone()
    a = D.augment_s(S, torch.Generator().manual_seed(1), aug, 6.0)
    b = D.augment_s(S, torch.Generator().manual_seed(1), aug, 6.0)
    assert a.shape == S.shape and a.abs().max() <= 6.0 and torch.equal(a, b)
    assert torch.equal(S, original) and not torch.equal(a, S)
    lr = D.augment_log_rms(torch.zeros(1000, 1), torch.Generator().manual_seed(1), aug["log_rms_jitter"])
    assert lr.abs().max() <= 0.2 and lr.std() > 0.05


def test_cfg_hash_inputs_unchanged(tmp_path):
    assert compute_artifact_hash(CFG, str(tmp_path)) == CONFIG_ONLY_HASH


def test_conformal_quantile():
    scores = np.arange(1, 10) / 10.0  # n = 9
    assert conformal_qhat(scores, 0.10) == pytest.approx(0.9)  # ceil(10 * 0.9) = 9th
    assert conformal_qhat(scores, 0.05) == np.inf              # ceil(10 * 0.95) = 10 > n


def test_gate_verdicts():
    gm = CFG["phase1"]["gate_gm"]
    cov, auc = np.full(9, 0.90), np.full(9, 0.80)
    assert gate_verdict(cov, auc, gm)[0] == "NULL"
    auc[0] = np.nan
    assert gate_verdict(cov, auc, gm)[0] == "NULL"  # NA is not a failure
    cov[1] = 0.70
    assert gate_verdict(cov, auc, gm)[0] == "INCONCLUSIVE"  # only one failing bearing
    auc[2] = 0.50
    verdict, failing = gate_verdict(cov, auc, gm)
    assert verdict == "CONFIRMED" and np.flatnonzero(failing).tolist() == [1, 2]


def test_bearing_stats_hand_case():
    gm = dict(CFG["phase1"]["gate_gm"], min_count_for_auroc=1)
    y = np.zeros(4, int)
    logits = np.array([[5, 0, 0], [4, 0, 0], [0, 0.1, 0], [0, 6, 0]], float)  # last two are errors
    cal = np.array([[float(i), 0, 0] for i in range(1, 11)])                   # margins 1..10, all correct
    st = bearing_stats(logits, y, cal, np.zeros(10, int), gm)
    assert st["acc"] == 0.5 and st["r_target"] == 0.0
    assert st["cw_share"] == 0.0                # calibration p80 margin = 8.2
    assert st["err_auroc"] == pytest.approx(0.5)
    assert st["defer_rate"] == 0.25 and st["r_b"] == 0.25  # theta = 2.8: only the 0.1-margin error
    assert st["lac_cov"] == 0.5


# --- Slice 2: list-valued splits, wideband profile, arm separation ---

def test_list_valued_split_goes_to_ood_pool():
    assert split_bearings(["KB23", "KB24"]) == [(3, "KB23"), (3, "KB24")]
    assert split_bearings({0: ["K001"], "1": ["KA04", "KA15"]}) == [(0, "K001"), (1, "KA04"), (1, "KA15")]
    assert isinstance(CFG["splits"]["ood_combined"], list)  # the shape that used to crash on .items()
    for spec in CFG["splits"].values():
        assert split_bearings(spec)


def test_wideband_profile_leaves_frozen_blocks_alone():
    wide = F.load_config(str(D.CONFIG_PATH), profile="wideband")
    ds = wide["dataset"]
    assert ds["fs_target"] == pytest.approx(ds["fs_orig"] * ds["resample_up"] / ds["resample_down"])
    assert (ds["win_len"], ds["train_stride"], ds["eval_stride"]) == (4096, 2048, 4096)
    assert ds["processed_dir"] != CFG["dataset"]["processed_dir"]
    assert wide["dsp"]["bp_low_hz"] is None  # never inherits the 3.2 kHz band
    base = F.load_config(str(D.CONFIG_PATH))
    assert base["dataset"] == CFG["dataset"] and base["dsp"] == CFG["dsp"]
    assert np.array_equal(F.DSPFeatureExtractor(base).raw_spec_edges, np.linspace(0, 448, 129, dtype=int))
    edges = F.DSPFeatureExtractor(dict(wide, dsp=dict(wide["dsp"], bp_low_hz=2000.0, bp_high_hz=4000.0))).raw_spec_edges
    assert edges[-1] * ds["fs_target"] / ds["win_len"] <= 6000.0 and np.all(np.diff(edges) > 0)


def test_wideband_stride_2048_overlap():
    sig = np.random.default_rng(0).standard_normal((2, 4096 + 2048 * 6 + 100)).astype(np.float32)
    X = segment_windows(sig[0], sig[1], 4096, 2048)
    meta = np.array(["K001:a.mat"] * len(X))
    assert X.shape == (7, 2, 4096)
    assert np.array_equal(X[:-1, :, 2048:], X[1:, :, :2048])
    D.assert_chronological(X, meta, overlap=True)
    idx = D.nonoverlap_indices(meta, np.ones(len(X), bool))
    assert np.array_equal(np.concatenate(list(X[idx]), axis=1), sig[:, : 4096 * len(idx)])  # stride 4096
    with pytest.raises(AssertionError, match="chronological"):
        D.assert_chronological(segment_windows(sig[0], sig[1], 4096, 4096), meta[:3], overlap=True)


def test_frozen_directory_is_never_overwritten(tmp_path):
    F.assert_not_frozen(tmp_path, frozen_dir=tmp_path)  # empty: a first build is allowed
    np.savez(tmp_path / "train.npz", a=1)
    with pytest.raises(RuntimeError, match="frozen"):
        F.assert_not_frozen(tmp_path, frozen_dir=tmp_path)
    F.assert_not_frozen(tmp_path / "other", frozen_dir=tmp_path)


def test_hash_covers_ood_only_when_requested(tmp_path):
    splits = ("train", "val", "test", "ood_combined")
    base, wide = compute_artifact_hash(CFG, str(tmp_path)), compute_artifact_hash(CFG, str(tmp_path), splits)
    np.savez(tmp_path / "ood_combined.npz", a=1)
    assert compute_artifact_hash(CFG, str(tmp_path)) == base
    assert compute_artifact_hash(CFG, str(tmp_path), splits) != wide


def _write_mat(path, label, rng, seconds=1.0, fs=64000):
    """Paderborn-shaped record: 100 Hz current; faulty vibration rings at 3.5 kHz 90 times a second."""
    n = int(seconds * fs)
    t = np.arange(n) / fs
    vib = 0.1 * rng.standard_normal(n)
    if label:
        tau = t % (1 / 90)
        vib += np.exp(-tau * 1500) * np.sin(2 * np.pi * 3500 * tau)
    cur = np.sin(2 * np.pi * 100 * t) + 0.01 * rng.standard_normal(n)
    Y = np.zeros((1, 2), dtype=[("Name", "O"), ("Data", "O")])
    Y[0, 0], Y[0, 1] = ("vibration_1", vib), ("phase_current_1", cur)
    sio.savemat(path, {"rec": {"Y": Y}})


@pytest.fixture(scope="module")
def wideband_build(tmp_path_factory):
    """Full wideband build (raw .mat -> npz -> band selection -> features) on synthetic signals."""
    root = tmp_path_factory.mktemp("wideband")
    cfg = F.load_config(str(D.CONFIG_PATH), profile="wideband")
    cfg["dataset"].update(raw_dir=str(root / "raw"), processed_dir=str(root / "proc"))
    rng = np.random.default_rng(0)
    for spec in cfg["splits"].values():
        for label, b in split_bearings(spec):
            (root / "raw" / b).mkdir(parents=True)
            _write_mat(root / "raw" / b / f"N15_M07_F10_{b}_1.mat", label, rng)
    build_dataset(cfg=cfg)
    F.run_step2(cfg=cfg)
    return cfg, root / "proc"


def test_wideband_build_end_to_end(wideband_build):
    cfg, proc = wideband_build
    train = D.load_split("train", proc, arm="13k3")  # runs the stride-2048 overlap assertion
    assert train["X"].shape[1:] == (2, 4096) and train["S"].shape[1:] == (2, 128)
    assert len(set(train["bearing"])) == 9
    first = train["meta"] == train["meta"][0]
    assert first.sum() == 5  # 13334 samples -> starts 0, 2048, ..., 8192
    assert np.array_equal(train["X"][first][:-1, :, 2048:], train["X"][first][1:, :, :2048])

    val = D.load_split("val", proc, arm="13k3")
    assert (val["meta"] == val["meta"][0]).sum() == 3  # eval stride 4096
    assert set(D.load_split("ood_combined", proc, arm="13k3")["bearing"]) == {"KB23"}
    with np.load(proc / "ood_combined.npz") as z:
        assert set(z["y"].tolist()) == {3}

    lo, hi = cfg["dsp"]["bp_low_hz"], cfg["dsp"]["bp_high_hz"]
    assert lo <= 3500 <= hi  # the sweep finds the impulsive resonance
    h = D.expected_cfg_hash("13k3", proc)
    assert h == compute_artifact_hash(cfg, str(proc), cfg["dataset"]["hash_splits"]) != D.FROZEN_CFG_HASH
    with pytest.raises(AssertionError, match="cfg_hash"):
        D.load_split("train", proc, arm="3k2")  # arms cannot be mixed
    with pytest.raises(ValueError, match="forbidden"):
        D.load_split("test", proc, arm="13k3")


def test_band_selection_rejects_other_bearings():
    cfg = F.load_config(str(D.CONFIG_PATH), profile="wideband")
    train = sorted(b for bs in cfg["splits"]["train"].values() for b in bs)
    vib = np.zeros((10, 4096), np.float32)
    for wrong in (train + ["K004"], train[:-1] + ["KB24"], train):
        bearing = np.array((wrong + ["x"] * 10)[:10])
        with pytest.raises(ValueError, match="training bearings"):
            F.select_envelope_band(vib, bearing, cfg)


def test_build_prints_nothing_about_locked_splits(tmp_path, capsys):
    cfg = F.load_config(str(D.CONFIG_PATH), profile="wideband")
    cfg["dataset"].update(raw_dir=str(tmp_path / "raw"), processed_dir=str(tmp_path / "proc"))
    cfg["splits"] = {"test": {0: ["K005"]}, "ood_combined": ["KB24"]}
    rng = np.random.default_rng(0)
    for b in ("K005", "KB24"):
        (tmp_path / "raw" / b).mkdir(parents=True)
        _write_mat(tmp_path / "raw" / b / f"N15_M07_F10_{b}_1.mat", 0, rng, seconds=0.5)
    build_dataset(cfg=cfg)
    out = capsys.readouterr()
    assert out.out.count("Saved") == 2
    assert all(word not in out.out + out.err for word in ("X=", "class_counts", "Building"))


def test_arm_output_directories(tmp_path):
    assert run_dir(False).name == "slice1" and run_dir(True).name == "slice1_smoke"
    assert run_dir(False, "13k3").name == "slice2_13k3" and run_dir(True, "13k3").name == "slice2_13k3_smoke"
    assert run_dir(False, "13k3", tmp_path / "x") == tmp_path / "x"
    assert run_dir(True, "13k3", tmp_path / "x").name == "x_smoke"
    np.savez(tmp_path / "E1_f0_s0.npz", cfg_hash="aaa")
    assert_out_dir_compatible(tmp_path, "aaa")
    with pytest.raises(RuntimeError, match="another --out-dir"):
        assert_out_dir_compatible(tmp_path, "bbb")


def test_gate_g0():
    g0 = CFG["phase1"]["gate_g0"]

    def summary(mf1, worst):
        return {"win_pooled": np.array([mf1] * 3), "pooled_worst": np.array([worst] * 3)}

    good, bad = summary(0.61, 0.36), summary(0.70, 0.34)
    assert gate_g0({"E1": bad, "E1-noRMS": good}, g0)[0] == "PASS"
    assert gate_g0({"E1": bad, "E1-noRMS": bad, "E0": good}, g0)[0] == "FAIL"  # E0 cannot pass the gate
    assert gate_g0({"E1": bad}, g0)[0] == "INCOMPLETE"


# --- Audit fixes: B1 gain-invariant log, CPW envelope, order axis, B4 augmentation, frozen parity ---

GOLDEN = D.ROOT / "data" / "processed" / "golden_vectors.npz"  # 20 frozen train windows, read-only


def _window(win, fs, rng, f_cur=100.0, f_imp=90.0):
    """Noise + a resonance excited f_imp times a second (vibration) and an f_cur supply sinusoid (current)."""
    t = np.arange(win) / fs
    tau = t % (1 / f_imp)
    vib = 0.05 * rng.standard_normal(win) + 0.3 * np.exp(-tau * 1500) * np.sin(2 * np.pi * min(3500, fs / 4) * tau)
    cur = np.sin(2 * np.pi * f_cur * t) + 0.01 * rng.standard_normal(win)
    return np.stack([vib, cur]).astype(np.float32)


def _extractor(profile=None):
    cfg = F.load_config(str(D.CONFIG_PATH), profile=profile)
    return F.DSPFeatureExtractor(cfg), cfg


def test_variant_profiles_resolve():
    base = F.load_config(str(D.CONFIG_PATH))
    v1, v2, v3 = (F.load_config(str(D.CONFIG_PATH), profile=p) for p in ("v1", "v2", "v3"))
    # V1 = the frozen 3.2 kHz recipe with ONLY the log changed
    assert {k: v for k, v in v1["dsp"].items() if k not in ("spec_log", "spec_log_eps")} == base["dsp"]
    assert v1["dataset"]["fs_target"] == base["dataset"]["fs_target"] == 3200
    assert v1["dataset"]["source_npz_dir"] == base["dataset"]["processed_dir"] != v1["dataset"]["processed_dir"]
    assert v2["dataset"]["win_len"] == 4096 and v2["dataset"]["source_npz_dir"] == "data/processed_13k3"
    assert v2["dsp"]["envelope"] == "cpw" and v2["dsp"]["band_search"] is None and "env_axis" not in v2["dsp"]
    assert v3["dsp"]["envelope"] == "cpw" and v3["dsp"]["env_axis"] == "order"
    assert v3["dataset"]["source_npz_dir"] == "data/processed_13k3"
    assert len({c["dataset"]["processed_dir"] for c in (base, v1, v2, v3)}) == 4
    for c in (v1, v2, v3):
        assert c["dataset"]["hash_splits"] == ["train"]
    for arm in ("v1", "v2", "v3"):
        assert D.arm_dataset(CFG, arm) == F.load_config(str(D.CONFIG_PATH), profile=arm)["dataset"]
    assert (D.ARMS["v2"]["env_offset"], D.ARMS["v3"]["env_offset"]) == (2, 1)


@pytest.mark.parametrize("profile", ["v1", "v2", "v3"])
def test_variant_spectra_are_gain_invariant(profile):
    ex, cfg = _extractor(profile)
    w = _window(ex.win_len, float(ex.fs), np.random.default_rng(0))
    S1 = ex.extract_one(w)[1]
    assert np.all(np.isfinite(S1))
    for g in (0.01, 100.0):
        np.testing.assert_allclose(ex.extract_one(w * np.float32(g))[1], S1, atol=2e-4)


def test_frozen_log1p_is_not_gain_invariant():
    """Documents B1 on the frozen recipe, which stays unchanged."""
    ex, _ = _extractor()
    w = _window(ex.win_len, float(ex.fs), np.random.default_rng(0))
    assert np.abs(ex.extract_one(w * np.float32(0.01))[1] - ex.extract_one(w)[1]).max() > 0.5


@pytest.mark.parametrize("profile", ["v2", "v3"])
def test_cpw_is_finite_on_degenerate_windows(profile):
    ex, _ = _extractor(profile)
    for w in (np.zeros((2, ex.win_len), np.float32), np.ones((2, ex.win_len), np.float32),
              np.r_[[np.r_[1.0, np.zeros(ex.win_len - 1)]], np.zeros((1, ex.win_len))].astype(np.float32)):
        feats, S, f_dom, _, _ = ex.extract_one(w)
        assert np.all(np.isfinite(S)) and np.all(np.isfinite(feats)) and np.isfinite(f_dom)
        assert np.abs(S).max() <= 6.0
    env = ex._cpw_squared_envelope(np.zeros(ex.win_len, np.float32))
    assert np.all(env == 0)


def _impact_train(win, fs, rng, rate=90.0, slip=0.01, noise=0.05):
    """3.3 kHz resonance excited at `rate` with 1% random slip between impacts, plus white noise."""
    t = np.arange(win) / fs
    v = noise * rng.standard_normal(win)
    t0 = rng.uniform(0, 1 / rate)
    while t0 < t[-1]:
        m = t >= t0
        v[m] += 0.3 * np.exp(-(t[m] - t0) * 1500) * np.sin(2 * np.pi * 3333 * (t[m] - t0))
        t0 += (1 / rate) * (1 + slip * rng.standard_normal())
    return np.stack([v, np.sin(2 * np.pi * 100 * t)]).astype(np.float32)


@pytest.mark.parametrize("seed", range(4))
def test_cpw_envelope_peaks_on_the_impact_rate_or_a_harmonic(seed):
    """Whitening spreads the impact train over its harmonics; the peak must sit on one of them, and
    never in the lowest bins (where a Hann-tapered whitening put it)."""
    ex, _ = _extractor("v2")
    S = ex.extract_one(_impact_train(ex.win_len, float(ex.fs), np.random.default_rng(seed)))[1]
    f_peak = (np.argmax(S[1]) + 2) * float(ex.fs) / ex.win_len  # env channel index i = FFT bin i + 2
    assert min(abs(f_peak - 90.0 * k) for k in range(1, 5)) < 5.0


def test_order_axis_uses_refined_shaft_speed():
    ex, _ = _extractor("v3")
    w = _impact_train(ex.win_len, float(ex.fs), np.random.default_rng(2))  # 100 Hz supply -> 25 Hz shaft
    _, S, f_dom, _, _ = ex.extract_one(w)
    assert abs(f_dom - 100.0) < 0.3                  # 100 Hz lies between FFT bins; parabolic refinement
    order_peak = (np.argmax(S[1]) + 1) * 16.0 / 128   # env index i = order (i + 1) * 0.125
    assert min(abs(order_peak - 3.6 * k) for k in range(1, 5)) < 0.25  # 90 Hz / 25 Hz = 3.6 orders


def test_variant_build_is_train_only(tmp_path):
    """run_variant reads train.npz from source_npz_dir and never opens test/ood (garbage files here)."""
    cfg = F.load_config(str(D.CONFIG_PATH), profile="v3")
    src, proc = tmp_path / "src", tmp_path / "proc"
    src.mkdir()
    rng = np.random.default_rng(0)
    X, y, meta = [], [], []
    for label, b in split_bearings(cfg["splits"]["train"]):
        for _ in range(2):
            X.append(_window(4096, float(cfg["dataset"]["fs_target"]), rng))
            y.append(label)
            meta.append(f"{b}:N15_M07_F10_{b}_1.mat")
    np.savez(src / "train.npz", X=np.stack(X), y=np.array(y), meta=np.array(meta))
    for name in ("test.npz", "ood_combined.npz", "val.npz"):
        (src / name).write_bytes(b"not an npz")
    cfg["dataset"].update(processed_dir=str(proc), source_npz_dir=str(src))
    h = F.run_variant("v3", cfg=cfg)
    with np.load(proc / "features_train.npz") as z:
        assert str(z["cfg_hash"]) == h and z["S"].shape == (18, 2, 128) and np.all(np.isfinite(z["S"]))
    assert json.loads((proc / F.MANIFEST_NAME).read_text())["cfg_hash"] == h
    with pytest.raises(AssertionError, match="never touch"):
        F.run_variant("v3", cfg=cfg, splits=("train", "test"))


def test_scale_jitter_touches_envelope_channel_only():
    S = torch.randn(64, 2, 128)
    aug = dict(CFG["phase1"]["augment"], freq_mask_p=0.0, noise_std=0.0)
    out = D.augment_s(S, torch.Generator().manual_seed(0), aug, 6.0)
    assert torch.equal(out[:, 0], S[:, 0].clamp(-6, 6))
    assert not torch.allclose(out[:, 1], S[:, 1].clamp(-6, 6))


@pytest.mark.parametrize("offset", [1, 2])
def test_scale_jitter_scales_the_axis_value_with_offset(offset):
    """On a ramp equal to the axis value (i + offset), jitter must give (i + offset) * scale exactly."""
    ramp = (torch.arange(128, dtype=torch.float32) + offset).expand(8, 2, 128).clone()
    aug = dict(CFG["phase1"]["augment"], freq_mask_p=0.0, noise_std=0.0)
    out = D.augment_s(ramp, torch.Generator().manual_seed(3), aug, 1e9, env_offset=offset)
    # index 0 reads offset*(scale-1) < 0 when scale < 1 and is clamped; the top end is clamped too
    ratio = out[:, 1, 1:100] / ramp[:, 1, 1:100]
    assert torch.allclose(ratio, ratio[:, :1].expand_as(ratio), atol=1e-5)
    assert (ratio[:, 0] - 1).abs().max() <= 0.03 + 1e-6 and (ratio[:, 0] - 1).abs().max() > 0


def test_frequency_masks_are_independent_per_channel():
    aug = dict(CFG["phase1"]["augment"], freq_mask_p=1.0, noise_std=0.0, freq_scale_jitter=0.0)
    out = D.augment_s(torch.ones(64, 2, 128), torch.Generator().manual_seed(0), aug, 6.0)
    masked = out == 0
    assert masked.any(-1).all()                          # every channel of every sample got a mask
    assert (masked[:, 0] != masked[:, 1]).any(-1).float().mean() > 0.9


@pytest.mark.skipif(not GOLDEN.exists(), reason="frozen golden vectors need data/ (Windows box only)")
def test_frozen_golden_vector_parity():
    """The default (frozen 3.2 kHz) extractor still reproduces the cdc1e23be589 golden vectors."""
    ex, _ = _extractor()
    with np.load(GOLDEN, allow_pickle=False) as g:
        X, S, F_raw = g["X"], g["S"], g["F_raw"]
        assert str(g["cfg_hash"]) == D.FROZEN_CFG_HASH
        assert np.array_equal(g["sos_bp"], ex.sos_bp) and np.array_equal(g["raw_spec_edges"], ex.raw_spec_edges)
    for i in range(len(X)):
        feats, s = ex.extract_one(X[i])[:2]
        np.testing.assert_allclose(s, S[i], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(feats, F_raw[i], rtol=1e-5, atol=1e-6)
