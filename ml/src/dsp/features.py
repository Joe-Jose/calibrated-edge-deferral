import os
import hashlib
import json
import yaml
import numpy as np
from tqdm import tqdm
from scipy.signal import butter, sosfilt
from scipy.signal.windows import hann
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, recall_score, roc_auc_score

CONFIG_PATH = os.path.join("ml", "configs", "experiment.yaml")
ALLOW_DIAG_WARN = False

# 19 features (no hardcoded shaft/bearing frequencies)
FEATURE_NAMES = [
    # Group A: Vibration Time-Domain (0-5)
    "vib_rms", "vib_p2p", "vib_crest", "vib_kurtosis", "vib_skewness", "vib_shape",
    # Group B: Vibration Raw Spectrum (6-9)
    "vib_spec_centroid", "vib_spec_spread", "vib_spec_entropy", "vib_hf_ratio",
    # Group C: Vibration Envelope Spectrum (10-14)
    "env_kurtosis", "env_spec_entropy", "env_low_ratio", "env_mid_ratio", "env_peak_ratio",
    # Group D: Motor Current MCSA (15-18)
    "cur_rms", "cur_crest", "cur_nonfund_ratio", "cur_spec_entropy",
]


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if not cfg.get("dataset", {}).get("step1_verified", False):
        raise RuntimeError("Step 1 gate not verified! Set dataset.step1_verified: true in experiment.yaml.")
    return cfg


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_artifact_hash(cfg: dict, proc_dir: str) -> str:
    """Reproducible hash over dataset config, dsp config, feature names, and split file contents."""
    file_hashes = {}
    for split in ["train", "val", "test"]:
        p = os.path.join(proc_dir, f"{split}.npz")
        file_hashes[split] = file_sha256(p) if os.path.exists(p) else None
    payload = {
        "dataset": cfg["dataset"],
        "dsp": cfg["dsp"],
        "features": FEATURE_NAMES,
        "input_sha256": file_hashes,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


class DSPFeatureExtractor:
    """Float32-emulated DSP extractor producing 19 scalar features + (2, 128) spectral tensor."""

    def __init__(self, cfg: dict):
        self.fs = np.float32(cfg["dataset"]["fs_target"])
        self.win_len = int(cfg["dataset"]["win_len"])
        self.dsp = cfg["dsp"]
        self.eps = np.float32(self.dsp["eps"])
        self.trim = int(self.dsp["trim_samples"])
        self.n_bands = int(self.dsp["entropy_bands"])
        self.spec_bins = int(self.dsp["spec_bins"])
        self.z_clip = np.float32(self.dsp["z_clip"])

        # Precompute symmetric Hann windows once (matches esp-dsp dsps_wind_hann_f32)
        self.hann_full = hann(self.win_len, sym=True).astype(np.float32)
        self.hann_trim = hann(self.win_len - self.trim, sym=True).astype(np.float32)

        # Biquad IIR filters (float32 SOS saved for C++ dsps_biquad_f32 parity)
        self.sos_bp = butter(
            self.dsp["bp_order"],
            [self.dsp["bp_low_hz"], self.dsp["bp_high_hz"]],
            btype="bandpass",
            fs=float(self.fs),
            output="sos",
        ).astype(np.float32)

        self.sos_lp = butter(
            self.dsp["env_lp_order"],
            self.dsp["env_lp_hz"],
            btype="lowpass",
            fs=float(self.fs),
            output="sos",
        ).astype(np.float32)

        # Frequency axis for 1024-pt RFFT (k = 1..511, excluding DC; df = 3.125 Hz)
        self.freqs = (
            np.arange(1, self.win_len // 2, dtype=np.float32)
            * (self.fs / np.float32(self.win_len))
        )

        # Precompute bin masks
        self.hf_mask = self._band_mask(self.dsp["hf_band_hz"])
        self.env_low_mask = self._band_mask(self.dsp["env_low_hz"])
        self.env_mid_mask = self._band_mask(self.dsp["env_mid_hz"])
        self.env_ent_mask = self._band_mask(self.dsp["env_entropy_hz"])
        self.env_peak_mask = self._band_mask([self.dsp["env_low_hz"][0], self.dsp["env_mid_hz"][1]])
        self.cur_search_mask = self._band_mask(self.dsp["cur_fund_search_hz"])

        # Raw spectrum pooling edges: k=1..448 (3.125 - 1400.0 Hz) -> 128 bins (trivial integer loop in C++)
        self.raw_spec_edges = np.linspace(0, 448, self.spec_bins + 1, dtype=int)

    def _band_mask(self, band_hz):
        return (self.freqs >= np.float32(band_hz[0])) & (self.freqs <= np.float32(band_hz[1]))

    def _grouped_entropy(self, power: np.ndarray) -> np.float32:
        n = len(power)
        n_b = min(self.n_bands, n)
        edges = np.linspace(0, n, n_b + 1, dtype=int)
        band_p = np.array(
            [np.sum(power[edges[i] : edges[i + 1]], dtype=np.float32) for i in range(n_b)],
            dtype=np.float32,
        )
        tot = np.sum(band_p, dtype=np.float32)
        p = band_p / (tot + self.eps)
        ent = -np.sum(p * np.log(p + self.eps), dtype=np.float32) / np.float32(np.log(n_b))
        return np.float32(ent)

    def _rfft_power(self, sig_windowed: np.ndarray) -> np.ndarray:
        spec = np.fft.rfft(sig_windowed.astype(np.float32), n=self.win_len)
        re = spec[1:-1].real.astype(np.float32)
        im = spec[1:-1].imag.astype(np.float32)
        return (re * re + im * im).astype(np.float32)

    def _norm_log_spec(self, p_bins: np.ndarray) -> np.ndarray:
        s = np.log1p(p_bins).astype(np.float32)
        m = np.mean(s, dtype=np.float32)
        sd = np.sqrt(np.mean((s - m) ** 2, dtype=np.float32))
        return np.clip((s - m) / (sd + self.eps), -self.z_clip, self.z_clip).astype(np.float32)

    def extract_one(self, window: np.ndarray):
        """Extracts 19 float32 features, (2, 128) spectral tensor, and (f_dom, P_v_tot, P_e_tot)."""
        v_raw = window[0].astype(np.float32)
        c_raw = window[1].astype(np.float32)

        # --- Group A: Vibration Time-Domain ---
        v = v_raw - np.mean(v_raw, dtype=np.float32)
        v_rms = np.sqrt(np.mean(v * v, dtype=np.float32))
        v_p2p = np.max(v) - np.min(v)
        v_crest = np.max(np.abs(v)) / (v_rms + self.eps)
        v_norm = v / (v_rms + self.eps)
        v_kurt = np.mean(v_norm ** 4, dtype=np.float32)
        v_skew = np.mean(v_norm ** 3, dtype=np.float32)
        v_shape = v_rms / (np.mean(np.abs(v), dtype=np.float32) + self.eps)

        # --- Group B: Vibration Raw Spectrum ---
        P_v = self._rfft_power(v * self.hann_full)
        P_v_tot = np.sum(P_v, dtype=np.float32)
        p_v = P_v / (P_v_tot + self.eps)
        v_cent = np.sum(self.freqs * p_v, dtype=np.float32)
        v_spread = np.sqrt(np.sum(((self.freqs - v_cent) ** 2) * p_v, dtype=np.float32))
        v_ent = self._grouped_entropy(P_v)
        v_hf = np.sum(P_v[self.hf_mask], dtype=np.float32) / (P_v_tot + self.eps)

        # --- Group C: Vibration Envelope Spectrum ---
        v_bp = sosfilt(self.sos_bp, v).astype(np.float32)
        v_rect = np.abs(v_bp).astype(np.float32)
        v_env_full = sosfilt(self.sos_lp, v_rect).astype(np.float32)
        e = v_env_full[self.trim :]
        e = e - np.mean(e, dtype=np.float32)
        e_std = np.sqrt(np.mean(e * e, dtype=np.float32))
        e_kurt = np.mean((e / (e_std + self.eps)) ** 4, dtype=np.float32)

        e_padded = np.zeros(self.win_len, dtype=np.float32)
        e_padded[: len(e)] = e * self.hann_trim
        P_e = self._rfft_power(e_padded)
        P_e_tot = np.sum(P_e, dtype=np.float32)

        e_ent = self._grouped_entropy(P_e[self.env_ent_mask])
        e_low = np.sum(P_e[self.env_low_mask], dtype=np.float32) / (P_e_tot + self.eps)
        e_mid = np.sum(P_e[self.env_mid_mask], dtype=np.float32) / (P_e_tot + self.eps)
        P_e_band = P_e[self.env_peak_mask]
        e_peak = np.max(P_e_band) / (np.mean(P_e_band, dtype=np.float32) + self.eps)

        # --- Compact (2, 128) Spectral Tensor (reuses P_v and P_e, zero extra FFTs) ---
        raw_128 = np.array(
            [np.mean(P_v[self.raw_spec_edges[i] : self.raw_spec_edges[i + 1]], dtype=np.float32)
             for i in range(self.spec_bins)],
            dtype=np.float32,
        )
        env_128 = P_e[1 : 1 + self.spec_bins]  # Exact bins k=2..129 (6.25 - 403.125 Hz)
        spec_2x128 = np.stack([self._norm_log_spec(raw_128), self._norm_log_spec(env_128)], axis=0)

        # --- Group D: Motor Current MCSA ---
        c = c_raw - np.mean(c_raw, dtype=np.float32)
        c_rms = np.sqrt(np.mean(c * c, dtype=np.float32))
        c_crest = np.max(np.abs(c)) / (c_rms + self.eps)

        P_c = self._rfft_power(c * self.hann_full)
        P_c_tot = np.sum(P_c, dtype=np.float32)
        search_idx = np.where(self.cur_search_mask)[0]
        dom_idx = search_idx[np.argmax(P_c[search_idx])]
        f_dom = self.freqs[dom_idx]
        fund_mask = np.abs(self.freqs - f_dom) <= np.float32(self.dsp["cur_fund_bw_hz"])
        c_nonfund = np.float32(1.0) - (np.sum(P_c[fund_mask], dtype=np.float32) / (P_c_tot + self.eps))
        c_ent = self._grouped_entropy(P_c)

        feats = np.array([
            v_rms, v_p2p, v_crest, v_kurt, v_skew, v_shape,
            v_cent, v_spread, v_ent, v_hf,
            e_kurt, e_ent, e_low, e_mid, e_peak,
            c_rms, c_crest, c_nonfund, c_ent,
        ], dtype=np.float32)
        return feats, spec_2x128, np.float32(f_dom), np.float32(P_v_tot), np.float32(P_e_tot)

    def extract_batch(self, X: np.ndarray, desc: str = "Extracting"):
        N = X.shape[0]
        F = np.empty((N, len(FEATURE_NAMES)), dtype=np.float32)
        S = np.empty((N, 2, self.spec_bins), dtype=np.float32)
        f_doms = np.empty(N, dtype=np.float32)
        pv_tots = np.empty(N, dtype=np.float32)
        pe_tots = np.empty(N, dtype=np.float32)
        for i in tqdm(range(N), desc=desc, leave=True):
            F[i], S[i], f_doms[i], pv_tots[i], pe_tots[i] = self.extract_one(X[i])
        return F, S, f_doms, pv_tots, pe_tots


def compute_lobo_ood_threshold(F_healthy: np.ndarray, bearing_ids: np.ndarray, pct: float, n_boot: int = 1000):
    """Leave-One-Healthy-Bearing-Out (LOBO) D^2 percentile in float64 + bearing-level bootstrap CI."""
    unique_b = np.unique(bearing_ids)
    blocks = []
    for b in unique_b:
        tr_mask = bearing_ids != b
        va_mask = bearing_ids == b
        lw = LedoitWolf().fit(F_healthy[tr_mask].astype(np.float64))
        diff = F_healthy[va_mask].astype(np.float64) - lw.location_
        dm2 = np.einsum("ij,jk,ik->i", diff, lw.precision_, diff)
        blocks.append(dm2)

    all_dm2 = np.concatenate(blocks)
    point_est = float(np.percentile(all_dm2, pct))

    rng = np.random.default_rng(42)
    boot_vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(blocks), size=len(blocks))
        sample = np.concatenate([blocks[i] for i in idx])
        boot_vals.append(float(np.percentile(sample, pct)))
    ci_lo, ci_hi = float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))
    return point_est, (ci_lo, ci_hi), blocks, unique_b


def run_step2():
    cfg = load_config()
    proc_dir = cfg["dataset"]["processed_dir"]
    z_clip = float(cfg["dsp"]["z_clip"])
    ood_pct = float(cfg["dsp"]["ood_percentile"])
    eps = float(cfg["dsp"]["eps"])
    ood_names = cfg["dsp"]["ood_features"]
    ood_idx = np.array([FEATURE_NAMES.index(n) for n in ood_names], dtype=np.int64)

    extractor = DSPFeatureExtractor(cfg)
    cfg_hash = compute_artifact_hash(cfg, proc_dir)
    expected_train_bearings = {b for bs in cfg["splits"]["train"].values() for b in bs}

    raw_splits = {}
    ood_X_list, ood_meta_list = [], []

    for split in ["train", "val", "test"]:
        d = np.load(os.path.join(proc_dir, f"{split}.npz"), allow_pickle=False)
        id_mask = d["y"] < 3
        ood_mask = d["y"] == 3

        # Pool Combined (KB) bearings as non-overlapping OOD holdout
        if np.any(ood_mask):
            step = 2 if split == "train" else 1  # train had 50% overlap -> ::2 makes it non-overlapping
            ood_X_list.append(d["X"][ood_mask][::step])
            ood_meta_list.append(d["meta"][ood_mask][::step])

        X_id, y_id, meta_id = d["X"][id_mask], d["y"][id_mask], d["meta"][id_mask]
        F_raw, S, f_dom, pv_tot, pe_tot = extractor.extract_batch(X_id, desc=f"DSP {split:5s}")
        assert np.all(np.isfinite(F_raw)) and np.all(np.isfinite(S)), f"NaN/Inf in {split}!"
        assert np.all(np.std(F_raw, axis=0) > 0), f"Zero-variance feature in {split}!"
        raw_splits[split] = (F_raw, S, y_id, meta_id, f_dom, X_id, pv_tot, pe_tot)

    # Extract OOD Combined holdout (KB23, KB24, KB27)
    X_ood = np.concatenate(ood_X_list, axis=0)
    meta_ood = np.concatenate(ood_meta_list, axis=0)
    y_ood = np.full(len(X_ood), 3, dtype=np.int64)
    F_ood_raw, S_ood, f_dom_ood, _, _ = extractor.extract_batch(X_ood, desc="DSP ood  ")
    assert np.all(np.isfinite(F_ood_raw)) and np.all(np.isfinite(S_ood)), "NaN/Inf in ood!"
    np.savez_compressed(os.path.join(proc_dir, "ood_combined.npz"), X=X_ood, y=y_ood, meta=meta_ood)

    F_tr_raw, S_tr, y_tr, meta_tr, f_dom_tr, X_tr, pv_tr, pe_tr = raw_splits["train"]

    # --- VERIFY BEARING-ID PARSING ---
    bearings_tr = np.array([str(m).split(":")[0] for m in meta_tr])
    assert set(np.unique(bearings_tr)) <= expected_train_bearings, f"Unexpected bearings: {np.unique(bearings_tr)}"
    bearings_per_class = {int(c): len(set(bearings_tr[y_tr == c])) for c in np.unique(y_tr)}

    # --- DIAGNOSTICS & GATES ---
    print(f"\n=== STEP 2 FINAL DIAGNOSTICS (cfg_hash={cfg_hash}) ===")
    min_pv, min_pe, min_crms = float(pv_tr.min()), float(pe_tr.min()), float(F_tr_raw[:, 15].min())
    print(f"Scale check (train min): P_v_tot={min_pv:.3e} | P_e_tot={min_pe:.3e} | cur_rms={min_crms:.3e}")
    scale_ok = (min_pv > 10 * eps) and (min_pe > 10 * eps) and (min_crms > 10 * eps)
    assert scale_ok or ALLOW_DIAG_WARN, "Scale check failed!"

    expected_felec = np.array([60.0 if ":N09_" in str(m) else 100.0 for m in meta_tr], dtype=np.float32)
    frac_supply_lock = float(np.mean(np.abs(f_dom_tr - expected_felec) <= 1.0))
    print(f"Supply freq check (train, 4-pole-pair PMSM): {frac_supply_lock * 100:.2f}% locked (60/100 Hz)")
    assert frac_supply_lock >= 0.95 or ALLOW_DIAG_WARN, "Supply-frequency check failed!"
    print(f"Bearings per class (3-class train): {bearings_per_class} | OOD Combined windows: {len(X_ood)}")

    # --- STANDARDIZATION (Fit strictly on 3-class train) ---
    mu = np.mean(F_tr_raw, axis=0, dtype=np.float32)
    sigma = np.std(F_tr_raw, axis=0, dtype=np.float32)

    std_splits = {}
    for split, (F_raw, S, y, meta, f_dom, _, _, _) in raw_splits.items():
        F_std = np.clip((F_raw - mu) / (sigma + np.float32(eps)), -z_clip, z_clip).astype(np.float32)
        std_splits[split] = (F_std, S, y, meta)
        np.savez_compressed(
            os.path.join(proc_dir, f"features_{split}.npz"),
            F_raw=F_raw, F_std=F_std, S=S, y=y, meta=meta, f_dom=f_dom,
            feature_names=np.array(FEATURE_NAMES), cfg_hash=cfg_hash,
            diagnostics_ok=np.bool_(scale_ok and frac_supply_lock >= 0.95),
        )

    F_ood_std = np.clip((F_ood_raw - mu) / (sigma + np.float32(eps)), -z_clip, z_clip).astype(np.float32)
    np.savez_compressed(
        os.path.join(proc_dir, "features_ood_combined.npz"),
        F_raw=F_ood_raw, F_std=F_ood_std, S=S_ood, y=y_ood, meta=meta_ood, f_dom=f_dom_ood,
        feature_names=np.array(FEATURE_NAMES), cfg_hash=cfg_hash,
    )

    # --- EXPORT GOLDEN VECTORS (20 windows: raw X, 19 scalars, 2x128 S, stats, SOS) ---
    F_tr_std = std_splits["train"][0]
    idx_golden = np.linspace(0, len(X_tr) - 1, 20, dtype=int)
    np.savez_compressed(
        os.path.join(proc_dir, "golden_vectors.npz"),
        X=X_tr[idx_golden].astype(np.float32),
        F_raw=F_tr_raw[idx_golden].astype(np.float32),
        F_std=F_tr_std[idx_golden].astype(np.float32),
        S=S_tr[idx_golden].astype(np.float32),
        mu=mu, sigma=sigma, z_clip=np.float32(z_clip),
        sos_bp=extractor.sos_bp, sos_lp=extractor.sos_lp,
        raw_spec_edges=extractor.raw_spec_edges,
        cfg_hash=cfg_hash,
    )
    print("Saved golden_vectors.npz (20 windows + 2x128 S + mu/sigma/sos) for C++ parity.")

    # --- FIT LOW-DRIFT LEDOIT-WOLF OOD DETECTOR (12 features, float64 diagnostics) ---
    healthy_mask = y_tr == 0
    Z_h = F_tr_std[healthy_mask][:, ood_idx].astype(np.float64)
    lw = LedoitWolf().fit(Z_h)
    ev = np.linalg.eigvalsh(lw.covariance_)
    tau_ood_sq, (ci_lo, ci_hi), lobo_blocks, lobo_bs = compute_lobo_ood_threshold(
        Z_h, bearings_tr[healthy_mask], ood_pct
    )

    np.savez_compressed(
        os.path.join(proc_dir, "feature_stats.npz"),
        mu=mu, sigma=sigma, z_clip=np.float32(z_clip),
        sos_bp=extractor.sos_bp, sos_lp=extractor.sos_lp,
        raw_spec_edges=extractor.raw_spec_edges,
        ood_feature_idx=ood_idx,
        healthy_mu=lw.location_.astype(np.float32),
        healthy_prec=lw.precision_.astype(np.float32),
        tau_ood_sq=np.float32(tau_ood_sq),
        feature_names=np.array(FEATURE_NAMES), cfg_hash=cfg_hash,
    )

    print(f"\n=== LOW-DRIFT OOD GATE ({len(ood_idx)} features) ===")
    print(f"Covariance health: shrinkage={lw.shrinkage_:.4f} | eig_min={ev.min():.3e} | cond={ev.max()/ev.min():.1e}")
    for b, blk in zip(lobo_bs, lobo_blocks):
        print(f"  LOBO {b}: median D^2={np.median(blk):6.1f} | p99={np.percentile(blk, 99):6.1f}")
    print(f"Provisional LOBO 99th-pct tau_ood_sq = {tau_ood_sq:.2f} (95% CI: [{ci_lo:.2f}, {ci_hi:.2f}])")

    # Smoke tests on Val (K004 vs Outer/Inner) and OOD Combined (KB23/24/27)
    F_va_std, _, y_va, _ = std_splits["val"]
    diff_va = F_va_std[:, ood_idx].astype(np.float64) - lw.location_
    dm2_val = np.einsum("ij,jk,ik->i", diff_va, lw.precision_, diff_va)
    diff_ood = F_ood_std[:, ood_idx].astype(np.float64) - lw.location_
    dm2_ood = np.einsum("ij,jk,ik->i", diff_ood, lw.precision_, diff_ood)

    print(f"[SMOKE TEST - K004] Val Healthy FAR (D^2 > tau): {np.mean(dm2_val[y_va == 0] > tau_ood_sq)*100:.2f}%")
    print(f"[SMOKE TEST - K004] Val OOD AUROC (Healthy vs OR/IR): {roc_auc_score((y_va != 0).astype(int), dm2_val):.4f}")
    print(f"[OOD COMBINED - KB23/24/27] Flagged > tau: {np.mean(dm2_ood > tau_ood_sq)*100:.2f}% | median D^2={np.median(dm2_ood):.1f}")

    # --- BALANCED 3-FOLD BEARING-GROUPED CV ABLATION (L2 LogReg, in-fold z-scoring) ---
    groups = {
        "A (Vib Time)": list(range(0, 6)),
        "A+B (+Raw Spec)": list(range(0, 10)),
        "A+B+C (+Envelope)": list(range(0, 15)),
        "All (+Current MCSA)": list(range(0, 19)),
    }
    sgkf = StratifiedGroupKFold(n_splits=3)
    splits_idx = list(sgkf.split(F_tr_raw, y_tr, groups=bearings_tr))

    print("\nBalanced 3-Fold Grouped-CV Validation Class Counts:")
    for fold_i, (_, va_i) in enumerate(splits_idx):
        counts = {int(c): int(np.sum(y_tr[va_i] == c)) for c in range(3)}
        print(f"  Fold {fold_i}: {counts} | bearings={sorted(set(bearings_tr[va_i]))}")

    print("\nFeature-Group Ablation (3-Fold Bearing-Grouped CV, L2 LogReg, in-fold z-scoring):")
    for name, cols in groups.items():
        fold_f1s, fold_min_rec = [], []
        for tr_i, va_i in splits_idx:
            f_mu = np.mean(F_tr_raw[tr_i][:, cols], axis=0, dtype=np.float32)
            f_sig = np.std(F_tr_raw[tr_i][:, cols], axis=0, dtype=np.float32)
            X_tr_f = np.clip((F_tr_raw[tr_i][:, cols] - f_mu) / (f_sig + np.float32(eps)), -z_clip, z_clip)
            X_va_f = np.clip((F_tr_raw[va_i][:, cols] - f_mu) / (f_sig + np.float32(eps)), -z_clip, z_clip)

            clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000)
            clf.fit(X_tr_f, y_tr[tr_i])
            preds = clf.predict(X_va_f)

            fold_f1s.append(f1_score(y_tr[va_i], preds, average="macro"))
            fold_min_rec.append(float(np.min(recall_score(y_tr[va_i], preds, average=None))))

        f1_str = ", ".join(f"{x:.3f}" for x in fold_f1s)
        print(
            f"  {name:22s} -> Macro-F1: {np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f} "
            f"[{f1_str}] | Min-Class Recall: mean={np.mean(fold_min_rec):.4f}, worst={np.min(fold_min_rec):.4f}"
        )


if __name__ == "__main__":
    run_step2()