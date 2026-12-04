"""Slice 3A guards: Edge V2 <-> Cloud C-W OOF alignment, in-file bursts, test / OOD-test guards, and Cloud
model invariances. Runs without data/: everything here is synthetic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
import torch

from ml.src.dsp import features as F
from ml.src.models import data as D
from ml.src.models import train_cv
from ml.src.models.cloud import CLOUD_MODELS, augment_raw, build_cloud, burst_of
from ml.src.models.eval_machine_shift import load_runs
from ml.src.models.eval_phase1 import assert_aligned, burst_positions, deferral

CFG = D.load_cfg()
FOLDS = D.frozen_folds(CFG)


# ---------------------------------------------------------------- bursts never cross a file
def _meta(lengths):
    return np.concatenate([[f"K001:N15_M07_F10_K001_{i + 1}.mat"] * n for i, n in enumerate(lengths)])


@pytest.mark.parametrize("k", [1, 3, 5])
def test_oof_bursts_stay_in_file_contain_their_window_and_are_causal(k):
    meta = _meta([11, 13, 10])                     # stride-win/2 rows; files abut with no gap
    idx = D.nonoverlap_indices(meta, np.ones(len(meta), bool))
    b = D.oof_bursts(meta, idx, k)
    assert b.shape == (len(idx), k)
    assert np.all(meta[b] == meta[idx][:, None]), "burst crosses a file boundary"
    assert np.all(np.diff(b, axis=1) == 2), "burst windows are not consecutive non-overlapping windows"
    assert np.all((b == idx[:, None]).any(1)), "a burst does not contain its own window"
    for s, e in D.file_runs(meta[idx]):           # causal ring buffer once k-1 earlier windows exist
        p = np.arange(s, e)
        late = p - s >= k - 1
        assert np.all(b[p[late], -1] == idx[p[late]])
        assert np.all(b[p[~late], 0] == idx[s])     # file start: shifted forward, never back into the last file


def test_burst_slots_match_oof_bursts_on_positions():
    meta = _meta([11, 9, 12])
    idx = D.nonoverlap_indices(meta, np.ones(len(meta), bool))
    assert np.array_equal(idx[D.burst_slots(meta[idx], 5)], D.oof_bursts(meta, idx, 5))


def test_short_file_and_bad_index_raise():
    meta = _meta([11, 7])                         # second file: 4 non-overlapping windows < 5
    idx = D.nonoverlap_indices(meta, np.ones(len(meta), bool))
    with pytest.raises(AssertionError, match="burst 5"):
        D.oof_bursts(meta, idx, 5)
    meta = _meta([11, 11])
    with pytest.raises(AssertionError, match=r"\[::2\]"):
        D.oof_bursts(meta, np.arange(0, 11), 3)   # overlapping rows are not OOF windows


def test_train_bursts_are_contiguous_signal_within_one_file():
    data = D.make_synthetic(FOLDS, files_per_bearing=2, wins_per_file=9, win=256)
    X, meta = data["X"], data["meta"]
    b = D.train_bursts(meta, np.ones(len(meta), bool), 3)
    assert np.all(meta[b] == meta[b[:, :1]])
    hop = X.shape[-1] // 2
    for r in b:                                    # window r+2 starts exactly where window r ends
        for a, c in zip(r[:-1], r[1:]):
            assert c - a == 2
            assert np.array_equal(X[a][:, hop:], X[a + 1][:, :hop]) and np.array_equal(X[a + 1][:, hop:], X[c][:, :hop])
    per_file = {m: int((meta == m).sum()) for m in np.unique(meta)}
    assert len(b) == sum(n - 4 for n in per_file.values())  # every in-file start, none past the end


# ---------------------------------------------------------------- Edge <-> Cloud 1-to-1 alignment
ARM_MODELS = {"v2": ("E1-noRMS", "CW", "CW-B5"), "3k2": ("E1-noRMS", "C1", "C2")}


@pytest.fixture(scope="module")
def smoke_runs(tmp_path_factory):
    """Real train_cv smoke runs (fold 0, seed 0) of each arm's Edge and Cloud models, one tmp dir per arm."""
    dirs = {}
    for arm, models in ARM_MODELS.items():
        out = tmp_path_factory.mktemp(f"runs_{arm}")
        for model in models:
            train_cv.main(["--model", model, "--arm", arm, "--smoke", "--fold", "0", "--seed", "0",
                           "--device", "cpu", "--out-dir", str(out)])
        dirs[arm] = train_cv.run_dir(True, arm, out)
    return dirs


@pytest.mark.parametrize("arm", list(ARM_MODELS))
def test_edge_and_cloud_score_the_same_oof_windows(smoke_runs, arm):
    data = D.make_synthetic(FOLDS, win=D.arm_dataset(CFG, arm)["win_len"])
    masks = D.build_folds(data["y"], data["bearing"], FOLDS)
    rows = train_cv.oof_rows(data, masks[0][1])
    with np.load(smoke_runs[arm] / "E1-noRMS_f0_s0.npz") as z:
        edge = {k: z[k] for k in z.files}
    for name in ARM_MODELS[arm][1:]:
        with np.load(smoke_runs[arm] / f"{name}_f0_s0.npz") as z:
            cloud = {k: z[k] for k in z.files}
        k = burst_of(name)
        assert np.array_equal(cloud["row_idx"], rows)
        assert len(cloud["logits"]) == len(edge["logits"]) == len(rows)
        assert np.array_equal(cloud["meta"], edge["meta"]) and np.array_equal(cloud["y"], edge["y"])
        assert np.array_equal(cloud["burst_rows"], D.oof_bursts(data["meta"], rows, k))
        assert_aligned({(0, 0): edge}, {(0, 0): cloud}, [rows])
        assert np.array_equal(burst_positions(cloud), D.burst_slots(cloud["meta"], k))
        if CLOUD_MODELS[name]["use_rms"]:  # the log(vib_rms) scaler comes from fold-training windows only
            mu, sd = D.fit_scaler(D.log_vib_rms(data["F_raw"])[masks[0][0]])
            assert float(cloud["rms_mean"]) == pytest.approx(mu) and float(cloud["rms_std"]) == pytest.approx(sd)
        else:
            assert np.isnan(float(cloud["rms_mean"]))


def _fake_runs():
    data = D.make_synthetic(FOLDS, win=64)
    masks = D.build_folds(data["y"], data["bearing"], FOLDS)
    rows = [train_cv.oof_rows(data, held) for _, held in masks]
    edge, cloud = {}, {}
    for k, r in enumerate(rows):
        base = {"meta": data["meta"][r], "y": data["y"][r], "bearing": data["bearing"][r],
                "logits": np.zeros((len(r), 3), np.float32)}
        edge[k, 0] = dict(base)
        cloud[k, 0] = {**base, "row_idx": r.copy(), "burst_rows": D.oof_bursts(data["meta"], r, 5)}
    return edge, cloud, rows


def test_assert_aligned_catches_misalignment():
    edge, cloud, rows = _fake_runs()
    assert_aligned(edge, cloud, rows)

    bad = {**cloud, (1, 0): {**cloud[1, 0], "row_idx": cloud[1, 0]["row_idx"][::-1].copy()}}
    with pytest.raises(AssertionError, match="Cloud rows"):
        assert_aligned(edge, bad, rows)
    bad = {**edge, (2, 0): {**edge[2, 0], "y": np.roll(edge[2, 0]["y"], 1)}}
    with pytest.raises(AssertionError, match="y differs"):
        assert_aligned(bad, cloud, rows)
    bad = {**edge, (0, 0): {k: v[:-1] for k, v in edge[0, 0].items()}}
    with pytest.raises(AssertionError, match="Edge has"):
        assert_aligned(bad, cloud, rows)
    with pytest.raises(AssertionError, match="different"):
        assert_aligned({(0, 0): edge[0, 0]}, cloud, rows)


def test_load_runs_rejects_wrong_fold_bearings(tmp_path):
    edge, cloud, rows = _fake_runs()
    for (k, s), r in cloud.items():
        np.savez(tmp_path / f"CW_f{k}_s{s}.npz", **r, model="CW", fold=k, seed=s, smoke=True, cfg_hash="synthetic")
    load_runs(tmp_path, FOLDS, [0], True, "CW", "synthetic")
    np.savez(tmp_path / "CW_f0_s0.npz", **cloud[1, 0], model="CW", fold=0, seed=0, smoke=True, cfg_hash="synthetic")
    with pytest.raises(AssertionError, match="frozen fold"):
        load_runs(tmp_path, FOLDS, [0], True, "CW", "synthetic")


# ---------------------------------------------------------------- test / OOD-test guards
@pytest.mark.parametrize("name", ["test", "features_test"])
def test_load_split_refuses_test_on_v2(name, tmp_path):
    with pytest.raises(ValueError, match="forbidden"):
        D.load_split(name, proc_dir=tmp_path, arm="v2")


def test_ood_test_rows_dropped_when_features_omit_them(tmp_path):
    """Variant builds never extract KB24/KB27; raw keeps them. load_split must still align and drop them."""
    rng = np.random.default_rng(0)
    X, meta = [], []
    for b in ("KB23", "KB24", "KB27"):
        sig = rng.standard_normal((2, 1024 * 4)).astype(np.float32)
        X += [sig[:, j * 1024 : (j + 1) * 1024] for j in range(4)]
        meta += [f"{b}:N15_M07_F10_{b}_1.mat"] * 4
    X, meta, y = np.stack(X), np.array(meta), np.full(12, 3)
    np.savez(tmp_path / "ood_combined.npz", X=X, y=y, meta=meta)
    keep = np.char.startswith(meta, "KB23")
    np.savez(tmp_path / "features_ood_combined.npz", S=np.zeros((4, 2, 128), np.float32),
             F_raw=np.ones((4, 19), np.float32), y=y[keep], meta=meta[keep], cfg_hash=D.FROZEN_CFG_HASH)
    out = D.load_split("ood_combined", proc_dir=tmp_path)
    assert set(out["bearing"]) == {"KB23"} and np.array_equal(out["X"], X[keep])


def test_extend_variant_refuses_locked_splits():
    for bad in (("test",), ("train",), ("val", "test")):
        with pytest.raises(AssertionError, match="never touches"):
            F.extend_variant("v2", bad)
    assert F.OOD_TEST_BEARINGS == D.OOD_TEST_BEARINGS


@pytest.mark.parametrize("model,arm", [("CW", "3k2"), ("CW-B5", "3k2"), ("C1", "v2"), ("C2", "v2")])
def test_cloud_cli_refuses_other_arms(model, arm):
    with pytest.raises(SystemExit):
        train_cv.main(["--model", model, "--arm", arm, "--smoke"])


# ---------------------------------------------------------------- Cloud model
def _inputs(name, b=3):
    spec = CLOUD_MODELS[name]
    L, k = D.arm_dataset(CFG, spec["arm"])["win_len"], spec["burst"]
    z = torch.randn(b, k, 1) if spec["use_rms"] else None
    return torch.randn(b, k, L), torch.randn(b, k, 2, 128), z


@pytest.mark.parametrize("name", list(CLOUD_MODELS))
def test_cloud_shapes_and_raw_gain_invariance(name):
    torch.manual_seed(0)
    spec = CLOUD_MODELS[name]
    model = build_cloud(name).eval()
    raw, S, z = _inputs(name)
    with torch.no_grad():
        out = model(raw, S, z)
        assert out.shape == (3, 3) and model.features(raw, S, z).shape == (3, 128)
        if "stft" in spec["branches"]:
            L = raw.shape[-1]
            assert model.log_stft(raw[:, 0]).shape == (3, spec["n_fft"] // 2 + 1, L // spec["hop"] + 1)
        for g in (0.05, 37.0):                     # raw gain never changes the decision (S and z held fixed)
            assert torch.allclose(model(raw * g, S, z), out, atol=1e-3)
    with pytest.raises(AssertionError, match="use_rms"):
        model(raw, S, None if spec["use_rms"] else torch.zeros(3, spec["burst"], 1))


def test_cloud_sizes_and_ladder():
    n = {name: sum(p.numel() for p in build_cloud(name).parameters()) for name in CLOUD_MODELS}
    assert n["CW"] == n["CW-B5"] == 671_923           # unchanged by the Slice 3B refactor
    assert n["C1"] < 300_000 and n["C2"] < 700_000
    c1, c2 = build_cloud("C1"), build_cloud("C2")
    assert not hasattr(c1, "raw_net") and not hasattr(c1, "stft_net")
    # C2 = C1 + raw + stft branches: the S trunk is the same architecture
    assert {k: v.shape for k, v in c1.s_net.state_dict().items()} == {k: v.shape for k, v in c2.s_net.state_dict().items()}
    assert CLOUD_MODELS["C2"]["n_fft"] == 128 and CLOUD_MODELS["C2"]["hop"] == 16
    assert (CLOUD_MODELS["C2"]["stem_k"], CLOUD_MODELS["C2"]["stem_s"]) == (32, 4)


def test_cw_state_dict_keys_unchanged():
    keys = set(build_cloud("CW").state_dict())
    assert {k.split(".")[0] for k in keys} == {"s_net", "s_fc", "raw_net", "raw_fc", "stft_net", "stft_fc", "fc", "head"}
    assert len(keys) == len(set(build_cloud("CW-B5").state_dict()))


def test_adaptive_frequency_pool_matches_old_cw_pool():
    st = torch.randn(4, 128, 16)                    # C-W: 257 bins -> 16 after four 2x max-pools
    assert torch.equal(torch.nn.functional.adaptive_avg_pool1d(st, 4), torch.nn.functional.avg_pool1d(st, 4))


def test_c1_uses_rms_and_ignores_raw():
    torch.manual_seed(0)
    model = build_cloud("C1").eval()
    raw, S, z = _inputs("C1")
    with torch.no_grad():
        out = model(raw, S, z)
        assert torch.equal(model(torch.randn_like(raw), S, z), out)
        assert not torch.allclose(model(raw, S, z + 3.0), out)


def test_burst_of_identical_windows_equals_one_window():
    torch.manual_seed(0)
    one, five = build_cloud("CW").eval(), build_cloud("CW-B5").eval()
    five.load_state_dict(one.state_dict())
    raw, S = torch.randn(2, 1, 4096), torch.randn(2, 1, 2, 128)
    with torch.no_grad():
        assert torch.allclose(five(raw.expand(2, 5, 4096), S.expand(2, 5, 2, 128)), one(raw, S), atol=1e-5)
    with pytest.raises(AssertionError, match="bursts of 5"):
        five(raw, S)


def test_raw_augmentation_snr_and_seeding():
    aug = CFG["phase1"]["cloud_augment"]
    x = torch.randn(64, 2, 4096)
    a = augment_raw(x, torch.Generator().manual_seed(1), aug)
    b = augment_raw(x, torch.Generator().manual_seed(1), aug)
    assert torch.equal(a, b) and a.shape == x.shape
    clean = torch.where((a * x).sum(-1, keepdim=True) > 0, x, -x)  # undo the polarity flip
    snr = 10 * torch.log10(clean.pow(2).mean(-1) / (a - clean).pow(2).mean(-1))
    assert snr.min() > aug["snr_db"][0] - 1.0 and snr.max() < aug["snr_db"][1] + 1.0


def test_deferral_hand_case():
    y = np.array([0, 0, 1, 1, 2])
    edge = np.array([[5, 0, 0], [0.1, 0, 0], [0, 0.2, 0], [0, 0, 3], [0, 4, 0]], float)  # wrong: rows 3, 4
    cloud = np.array([[0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]], float)    # wrong: row 0
    d = deferral(edge, cloud, y, 0.4)               # lowest margins: rows 1 (0.1), 2 (0.2)
    assert d["edge_acc"] == 0.6 and d["hyb_acc"] == 0.6 and np.isnan(d["crr"]) and d["hr"] == 0.0
    assert d["precision"] == 0.0 and d["oracle_acc"] == 1.0
    assert d["random_acc"] == pytest.approx(0.6 + 0.4 * (0.8 - 0.6))
