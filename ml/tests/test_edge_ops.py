"""Slice 1 guards. Runs without data/: every npz used here is synthetic and lives in tmp_path."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
import torch
import torch.nn as nn

from ml.src.dsp.features import compute_artifact_hash
from ml.src.models import data as D
from ml.src.models.edge import MODEL_NAMES, build_model, inspect_model
from ml.src.models.eval_machine_shift import bearing_stats, conformal_qhat, gate_verdict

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
