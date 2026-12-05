"""Path B bandwidth-curve arms (PHASE1_SPEC sec 13): midband_6k67 / v2_6k67 / v2_3k2. Synthetic, CPU."""
import numpy as np
import pytest

from ml.src.data import build_paderborn as B
from ml.src.dsp import features as F
from ml.src.models import data as D

RECIPE_KEYS = ("spec_log", "spec_log_eps", "envelope", "env_lp_hz", "env_lp_order", "spec_bins", "z_clip", "eps")


def cfg(profile=None):
    return F.load_config(str(D.CONFIG_PATH), profile=profile)


def test_midband_rate_window_and_bins_match_v2():
    m, v2 = cfg("v2_6k67"), cfg("v2")
    ds = m["dataset"]
    assert ds["fs_orig"] * ds["resample_up"] / ds["resample_down"] == pytest.approx(6666.6667, abs=1e-3)
    assert ds["fs_target"] == pytest.approx(64000 * 5 / 48, rel=1e-12)
    assert (ds["win_len"], ds["train_stride"], ds["eval_stride"]) == (2048, 1024, 2048)
    df = ds["fs_target"] / ds["win_len"]
    assert df == pytest.approx(v2["dataset"]["fs_target"] / v2["dataset"]["win_len"]) == pytest.approx(3.2552, abs=1e-4)
    assert ds["win_len"] / ds["fs_target"] == pytest.approx(0.3072)
    assert m["dsp"]["trim_samples"] / ds["fs_target"] == pytest.approx(0.0192)
    k = m["dsp"]["raw_spec_max_bin"]
    assert k * df <= 3000.0 < (k + 1) * df
    assert m["dsp"]["cpw_band_hz"] == [500.0, 3000.0] and max(m["dsp"]["hf_band_hz"]) < ds["fs_target"] / 2
    assert ds["source_npz_dir"] == "data/processed_6k67" and ds["hash_splits"] == ["train"]
    assert ds["build_splits"] == ["train"]


@pytest.mark.parametrize("profile", ["v2_6k67", "v2_3k2"])
def test_matched_recipe(profile):
    """Every V2-recipe arm differs from V2 only in rate and band edges."""
    c, v2 = cfg(profile), cfg("v2")
    assert all(c["dsp"][k] == v2["dsp"][k] for k in RECIPE_KEYS)
    assert c["dsp"].get("env_axis", "hz") == "hz" and c["dsp"]["cpw_band_hz"][0] == 500.0
    assert c["dataset"]["processed_dir"] not in ("data/processed", "data/processed_v2_13k3_cpw")
    assert D.arm_dataset(D.load_cfg(), profile) == c["dataset"] and D.ARMS[profile]["env_offset"] == 2


def test_v2_3k2_reads_frozen_windows_and_keeps_frozen_rate():
    c, base = cfg("v2_3k2"), cfg()
    assert c["dataset"]["source_npz_dir"] == base["dataset"]["processed_dir"] == "data/processed"
    assert (c["dataset"]["fs_target"], c["dataset"]["win_len"]) == (3200, 1024)
    assert c["dsp"]["cpw_band_hz"] == [500.0, 1400.0] and c["dsp"].get("raw_spec_max_bin", 448) == 448
    with pytest.raises(RuntimeError):
        F.assert_not_frozen(base["dataset"]["processed_dir"])


def test_resample_gives_6667hz_and_rejects_above_nyquist():
    fs0, n = 64000, 64000 * 3  # 3 s
    t = np.arange(n) / fs0
    lo = B.downsample_anti_aliased(np.sin(2 * np.pi * 1000.0 * t).astype(np.float32), down=48, up=5)
    hi = B.downsample_anti_aliased(np.sin(2 * np.pi * 4000.0 * t).astype(np.float32), down=48, up=5)
    assert len(lo) == n * 5 // 48 == 20000
    fs = fs0 * 5 / 48
    P = np.abs(np.fft.rfft(lo[1000:-1000])) ** 2
    assert np.argmax(P) * fs / (len(lo) - 2000) == pytest.approx(1000.0, abs=fs / (len(lo) - 2000))
    # 4 kHz is above the 3.333 kHz Nyquist: the polyphase FIR must suppress it (>= 40 dB), not alias it to 2.67 kHz
    assert np.sqrt(np.mean(hi[1000:-1000] ** 2)) < 0.01 * np.sqrt(np.mean(lo[1000:-1000] ** 2))


def _window(win, fs, rng, f_imp=90.0):
    t = np.arange(win) / fs
    tau = t % (1 / f_imp)
    vib = 0.05 * rng.standard_normal(win) + 0.3 * np.exp(-tau * 1500) * np.sin(2 * np.pi * fs / 4 * tau)
    cur = np.sin(2 * np.pi * 100.0 * t) + 0.01 * rng.standard_normal(win)
    return np.stack([vib, cur]).astype(np.float32)


@pytest.mark.parametrize("profile", ["v2_6k67", "v2_3k2"])
def test_spectra_gain_invariant(profile):
    ex = F.DSPFeatureExtractor(cfg(profile))
    w = _window(ex.win_len, float(ex.fs), np.random.default_rng(0))
    S1 = ex.extract_one(w)[1]
    assert S1.shape == (2, 128) and np.all(np.isfinite(S1))
    for g in (0.01, 100.0):
        np.testing.assert_allclose(ex.extract_one(w * np.float32(g))[1], S1, atol=2e-4)


@pytest.mark.parametrize("profile", ["v2_6k67", "v2_3k2"])
def test_cpw_finite_on_degenerate_windows(profile):
    ex = F.DSPFeatureExtractor(cfg(profile))
    assert ex.cpw_idx[-1] < ex.win_len // 2
    impulse = np.r_[[np.r_[1.0, np.zeros(ex.win_len - 1)]], np.zeros((1, ex.win_len))].astype(np.float32)
    for w in (np.zeros((2, ex.win_len), np.float32), np.ones((2, ex.win_len), np.float32), impulse):
        feats, S, f_dom, _, _ = ex.extract_one(w)
        assert np.all(np.isfinite(S)) and np.all(np.isfinite(feats)) and np.isfinite(f_dom)
        assert np.abs(S).max() <= 6.0
    assert np.all(ex._cpw_squared_envelope(np.zeros(ex.win_len, np.float32)) == 0)


def test_stride_overlap_guards():
    sig = np.arange(20000, dtype=np.float32)
    tr = B.segment_windows(sig, -sig, 2048, 1024)
    ev = B.segment_windows(sig, -sig, 2048, 2048)
    assert tr.shape == (18, 2, 2048) and ev.shape == (9, 2, 2048)
    meta = np.array(["K001:f.mat"] * len(tr))
    D.assert_chronological(tr, meta, overlap=True)  # exact 50% overlap
    assert np.array_equal(tr[1:, :, :1024], tr[:-1, :, 1024:])
    assert np.all(ev[1:, 0, 0] - ev[:-1, 0, -1] == 1)  # eval windows touch, never overlap
    with pytest.raises(AssertionError):
        D.assert_chronological(tr[::-1].copy(), meta, overlap=True)


def test_midband_build_reads_train_bearings_only(tmp_path, monkeypatch):
    """Only the 9 train bearings have folders here: reading any val/test/OOD bearing would raise."""
    c = cfg("midband_6k67")
    train = [b for _, b in B.split_bearings(c["splits"]["train"])]
    for b in train:
        (tmp_path / "raw" / b).mkdir(parents=True)
        (tmp_path / "raw" / b / f"N15_M07_F10_{b}_1.mat").write_bytes(b"")
    read = []

    def fake_mat(path):
        read.append(path)
        x = np.random.default_rng(len(read)).standard_normal(64000).astype(np.float32)
        return x, x

    monkeypatch.setattr(B, "extract_channels_from_mat", fake_mat)
    c["dataset"].update(raw_dir=str(tmp_path / "raw"), processed_dir=str(tmp_path / "out"))
    B.build_dataset(cfg=c)
    assert len(read) == 9
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["train.npz"]
    with np.load(tmp_path / "out" / "train.npz") as z:
        X, meta = z["X"], z["meta"]
    assert X.shape[1:] == (2, 2048) and len(X) == 9 * 5  # ceil(64000 * 5 / 48) = 6667 samples -> 5 windows
    D.assert_chronological(X, meta, overlap=True)
