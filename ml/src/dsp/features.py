import argparse
import copy
import csv
import os
import hashlib
import json
from pathlib import Path
import yaml
import numpy as np
from tqdm import tqdm
from scipy.signal import butter, sosfilt
from scipy.signal.windows import hann
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, recall_score

CONFIG_PATH = os.path.join("ml", "configs", "experiment.yaml")
ALLOW_DIAG_WARN = False
FROZEN_PROC_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"
HASH_SPLITS = ("train", "val", "test")  # inputs of the frozen cfg_hash=cdc1e23be589
MANIFEST_NAME = "build_manifest.json"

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


VARIANT_PROFILES = ("v1", "v2", "v3", "v2_6k67", "v2_3k2")  # train-only builds, never open test/ood npz


def apply_profile(cfg: dict, profile: str = None) -> dict:
    """Copy of cfg with `profiles.<profile>` (and the chain of profiles it `extends`) shallow-merged
    over `dataset` and `dsp`, root profile first."""
    cfg = copy.deepcopy(cfg)
    chain = []
    while profile:
        chain.append(cfg["profiles"][profile])
        profile = chain[-1].get("extends")
    for prof in reversed(chain):
        for block, override in prof.items():
            if block != "extends":
                cfg[block] = {**cfg[block], **override}
    return cfg


def load_config(path: str = CONFIG_PATH, profile: str = None) -> dict:
    """Config with `profiles.<profile>` shallow-merged over `dataset` and `dsp`."""
    with open(path, "r") as f:
        cfg = apply_profile(yaml.safe_load(f), profile)
    if not cfg.get("dataset", {}).get("step1_verified", False):
        raise RuntimeError("Step 1 gate not verified! Set dataset.step1_verified: true in experiment.yaml.")
    return cfg


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_not_frozen(proc_dir, frozen_dir=FROZEN_PROC_DIR) -> None:
    """Refuses to write into the 3.2 kHz artifact directory once it holds any npz."""
    if Path(proc_dir).resolve() == Path(frozen_dir).resolve() and any(Path(frozen_dir).glob("*.npz")):
        raise RuntimeError(
            f"{frozen_dir} holds the frozen 3.2 kHz artifacts and is never overwritten. Use --profile wideband."
        )


def compute_artifact_hash(cfg: dict, proc_dir: str, splits=HASH_SPLITS) -> str:
    """Reproducible hash over dataset config, dsp config, feature names, and split file contents."""
    file_hashes = {}
    for split in splits:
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

        # Spectrum log: "log1p" (frozen 3.2 kHz arm) or "rel_floor" = log(p + eps*mean(p)), which is
        # exactly gain-invariant after the per-window z-score (fix B1).
        self.spec_log = self.dsp.get("spec_log", "log1p")
        assert self.spec_log in ("log1p", "rel_floor"), self.spec_log
        self.log_eps = np.float32(self.dsp.get("spec_log_eps", 1e-4))
        # Envelope: "bandpass" (Butterworth BP -> |.| -> LPF) or "cpw" (cepstrum pre-whitening:
        # phase-only spectrum, band-limited analytic signal, squared envelope). No band selection for cpw.
        self.envelope = self.dsp.get("envelope", "bandpass")
        assert self.envelope in ("bandpass", "cpw"), self.envelope
        self.env_axis = self.dsp.get("env_axis", "hz")
        assert self.env_axis in ("hz", "order"), self.env_axis
        assert not (self.env_axis == "order" and self.envelope != "cpw"), "order axis is defined for cpw only"

        # Biquad IIR filters (float32 SOS saved for C++ dsps_biquad_f32 parity)
        self.sos_bp = None if self.envelope == "cpw" else butter(
            self.dsp["bp_order"],
            [self.dsp["bp_low_hz"], self.dsp["bp_high_hz"]],
            btype="bandpass",
            fs=float(self.fs),
            output="sos",
        ).astype(np.float32)
        if self.envelope == "cpw":
            rfreqs = np.arange(self.win_len // 2 + 1) * (float(self.fs) / self.win_len)
            lo, hi = self.dsp["cpw_band_hz"]
            self.cpw_idx = np.flatnonzero((rfreqs >= lo) & (rfreqs <= hi))
            assert len(self.cpw_idx) and self.cpw_idx[-1] < self.win_len // 2, "cpw band must lie below Nyquist"
        if self.env_axis == "order":
            self.pole_pairs = float(self.dsp["pole_pairs"])
            self.orders = (np.arange(1, self.spec_bins + 1, dtype=np.float32)
                           * np.float32(self.dsp["order_max"] / self.spec_bins))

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

        # Raw spectrum pooling edges -> 128 bins (trivial integer loop in C++).
        # Default k=1..448 (3.125 - 1400.0 Hz at 3.2 kHz); the wideband profile sets its own top bin.
        max_bin = int(self.dsp.get("raw_spec_max_bin", 448))
        assert self.spec_bins <= max_bin <= len(self.freqs), f"raw_spec_max_bin={max_bin} out of range"
        self.raw_spec_edges = np.linspace(0, max_bin, self.spec_bins + 1, dtype=int)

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
        if self.spec_log == "log1p":  # frozen arm: linear for p << 1, so S still carries absolute level
            s = np.log1p(p_bins).astype(np.float32)
        else:  # the floor scales with p, so gain becomes an additive constant that the z-score removes
            floor = self.log_eps * np.mean(p_bins, dtype=np.float32) + np.float32(1e-30)
            s = np.log(p_bins + floor).astype(np.float32)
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
        if self.envelope == "cpw":
            e = self._cpw_squared_envelope(v)
            e = e - np.mean(e, dtype=np.float32)
            e_windowed = e * self.hann_full  # circular analytic signal: no IIR transient to trim
        else:
            v_bp = sosfilt(self.sos_bp, v).astype(np.float32)
            v_rect = np.abs(v_bp).astype(np.float32)
            v_env_full = sosfilt(self.sos_lp, v_rect).astype(np.float32)
            e = v_env_full[self.trim :]
            e = e - np.mean(e, dtype=np.float32)
            e_windowed = np.zeros(self.win_len, dtype=np.float32)
            e_windowed[: len(e)] = e * self.hann_trim
        e_std = np.sqrt(np.mean(e * e, dtype=np.float32))
        e_kurt = np.mean((e / (e_std + self.eps)) ** 4, dtype=np.float32)

        P_e = self._rfft_power(e_windowed)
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
        # --- Group D: Motor Current MCSA ---
        c = c_raw - np.mean(c_raw, dtype=np.float32)
        c_rms = np.sqrt(np.mean(c * c, dtype=np.float32))
        c_crest = np.max(np.abs(c)) / (c_rms + self.eps)

        P_c = self._rfft_power(c * self.hann_full)
        P_c_tot = np.sum(P_c, dtype=np.float32)
        search_idx = np.where(self.cur_search_mask)[0]
        dom_idx = search_idx[np.argmax(P_c[search_idx])]
        f_dom = self.freqs[dom_idx]

        if self.env_axis == "order":
            # Shaft speed = supply frequency / pole pairs (synchronous PMSM). On the device this is the
            # VFD speed readout; here it is the current peak refined by parabolic interpolation.
            f_dom_ref = self._refine_peak(P_c, dom_idx)
            f_q = self.orders * (f_dom_ref / np.float32(self.pole_pairs))
            env_128 = np.interp(f_q, self.freqs, P_e).astype(np.float32)  # linear interp, P_e[j] at freqs[j]
        else:
            env_128 = P_e[1 : 1 + self.spec_bins]  # Exact bins k=2..129 (6.25-403 Hz at 3.2k, 6.5-420 Hz at 13.3k)
        spec_2x128 = np.stack([self._norm_log_spec(raw_128), self._norm_log_spec(env_128)], axis=0)
        fund_mask = np.abs(self.freqs - f_dom) <= np.float32(self.dsp["cur_fund_bw_hz"])
        c_nonfund = np.float32(1.0) - (np.sum(P_c[fund_mask], dtype=np.float32) / (P_c_tot + self.eps))
        c_ent = self._grouped_entropy(P_c)

        feats = np.array([
            v_rms, v_p2p, v_crest, v_kurt, v_skew, v_shape,
            v_cent, v_spread, v_ent, v_hf,
            e_kurt, e_ent, e_low, e_mid, e_peak,
            c_rms, c_crest, c_nonfund, c_ent,
        ], dtype=np.float32)
        if self.env_axis == "order":
            f_dom = f_dom_ref
        return feats, spec_2x128, np.float32(f_dom), np.float32(P_v_tot), np.float32(P_e_tot)

    def _cpw_squared_envelope(self, v: np.ndarray) -> np.ndarray:
        """Cepstrum pre-whitening (X/|X|, i.e. zeroed real cepstrum except c0) band-limited to cpw_band_hz,
        then the squared magnitude of the analytic signal. Gain-invariant; all-zero input -> zeros.
        The spectrum is NOT Hann-tapered: whitening a tapered spectrum leaves the taper as a slow
        modulation of the squared envelope that swamps the lowest envelope bins (seen on synthetic
        impact trains); the Hann window is applied to the squared envelope instead.
        Device cost: one N-point rFFT, N/2 divides, one N-point complex IFFT (+ the envelope rFFT)."""
        V = np.fft.rfft(v.astype(np.float32)).astype(np.complex64)
        mag = np.abs(V).astype(np.float32)
        floor = np.float32(1e-6) * np.mean(mag, dtype=np.float32) + np.float32(1e-30)  # zero-division guard
        Z = np.zeros(self.win_len, dtype=np.complex64)
        Z[self.cpw_idx] = 2.0 * V[self.cpw_idx] / np.maximum(mag[self.cpw_idx], floor)
        a = np.fft.ifft(Z).astype(np.complex64)
        return (a.real * a.real + a.imag * a.imag).astype(np.float32)

    def _refine_peak(self, P: np.ndarray, idx: int) -> np.float32:
        """Parabolic interpolation of a spectral peak on log power (P[j] sits at self.freqs[j])."""
        df = self.freqs[1] - self.freqs[0]
        if idx <= 0 or idx >= len(P) - 1:
            return self.freqs[idx]
        a, b, c = np.log(P[idx - 1 : idx + 2].astype(np.float64) + 1e-30)
        den = a - 2.0 * b + c
        delta = 0.0 if den >= 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        return np.float32(self.freqs[idx] + delta * df)

    def extract_batch(self, X: np.ndarray, desc: str = "Extracting", progress: bool = True):
        N = X.shape[0]
        F = np.empty((N, len(FEATURE_NAMES)), dtype=np.float32)
        S = np.empty((N, 2, self.spec_bins), dtype=np.float32)
        f_doms = np.empty(N, dtype=np.float32)
        pv_tots = np.empty(N, dtype=np.float32)
        pe_tots = np.empty(N, dtype=np.float32)
        for i in tqdm(range(N), desc=desc, leave=True, disable=not progress):
            F[i], S[i], f_doms[i], pv_tots[i], pe_tots[i] = self.extract_one(X[i])
        return F, S, f_doms, pv_tots, pe_tots


def candidate_bands(search: dict) -> list:
    """[(f_low, f_high)] for every bandwidth, slid by step_hz inside [f_min_hz, f_max_hz]."""
    bands = []
    for bw in search["bandwidths_hz"]:
        n = int((search["f_max_hz"] - search["f_min_hz"] - bw) // search["step_hz"]) + 1
        for i in range(max(n, 0)):
            lo = float(search["f_min_hz"] + i * search["step_hz"])
            bands.append((lo, lo + float(bw)))
    return bands


def band_spectral_kurtosis(windows: np.ndarray, fs: float, bands: list, trim: int, chunk: int = 512) -> np.ndarray:
    """(n_windows, n_bands) spectral kurtosis E|a|^4 / E[|a|^2]^2 - 2 of each band's complex envelope a."""
    n, L = windows.shape
    freqs = np.fft.rfftfreq(L, 1.0 / fs)
    out = np.empty((n, len(bands)))
    for s in range(0, n, chunk):
        w = windows[s : s + chunk].astype(np.float64)
        spec = np.fft.rfft(w - w.mean(axis=1, keepdims=True), axis=1)
        for j, (lo, hi) in enumerate(bands):
            sel = np.flatnonzero((freqs >= lo) & (freqs < hi))
            Z = np.zeros((len(w), L), dtype=np.complex128)
            Z[:, sel] = 2.0 * spec[:, sel]  # positive frequencies only -> analytic signal
            p = np.abs(np.fft.ifft(Z, axis=1)[:, trim : L - trim]) ** 2
            out[s : s + len(w), j] = np.mean(p * p, axis=1) / (np.mean(p, axis=1) ** 2 + 1e-30) - 2.0
    return out


def select_envelope_band(vib: np.ndarray, bearing: np.ndarray, cfg: dict) -> dict:
    """Label-free kurtogram sweep over the 9 training bearings, and no others.

    Band score = mean over bearings of the bearing's median window spectral kurtosis.
    `fold_bands` is a diagnostic: the band each CV fold's 6 training bearings alone would pick.
    """
    train = {b for bs in cfg["splits"]["train"].values() for b in bs}
    found = set(bearing.tolist())
    if found != train:
        raise ValueError(f"Band selection needs exactly the training bearings {sorted(train)}, got {sorted(found)}")

    bands = candidate_bands(cfg["dsp"]["band_search"])
    fs = float(cfg["dataset"]["fs_target"])
    trim = int(cfg["dsp"]["trim_samples"])
    names = sorted(train)
    per_bearing = np.stack([
        np.median(band_spectral_kurtosis(vib[bearing == b], fs, bands, trim), axis=0)
        for b in tqdm(names, desc="Kurtogram (train)")
    ])
    scores = per_bearing.mean(axis=0)
    best = int(np.argmax(scores))
    fold_bands = {
        int(k): bands[int(np.argmax(per_bearing[[b not in held for b in names]].mean(axis=0)))]
        for k, held in cfg["phase1"]["folds"].items()
    }
    return {
        "band": bands[best],
        "bands": bands,
        "scores": scores,
        "bearings": names,
        "per_bearing": per_bearing,
        "best": best,
        "fold_bands": fold_bands,
    }


def report_band_selection(sel: dict, search: dict, proc_dir: str) -> None:
    lo, hi = sel["band"]
    print("\n=== ENVELOPE BAND SELECTION (spectral kurtosis, 9 training bearings only) ===")
    print(f"Candidates: {len(sel['bands'])} | top 5 by mean(per-bearing median SK):")
    for j in np.argsort(-sel["scores"], kind="stable")[:5]:
        print(f"  [{sel['bands'][j][0]:6.0f}, {sel['bands'][j][1]:6.0f}] Hz  SK={sel['scores'][j]:.4f}")
    print("Per-bearing median SK at the chosen band: "
          + " ".join(f"{b}={v:.2f}" for b, v in zip(sel["bearings"], sel["per_bearing"][:, sel["best"]])))
    print("Diagnostic, band from each fold's 6 training bearings: "
          + " | ".join(f"fold {k}: [{a:.0f}, {b:.0f}]" for k, (a, b) in sel["fold_bands"].items()))
    if lo <= search["f_min_hz"] or hi >= search["f_max_hz"]:
        print("NOTE: the chosen band touches the edge of the search range.")
    print(f"CHOSEN ENVELOPE BAND: [f_low, f_high] = [{lo:.0f}, {hi:.0f}] Hz")

    with open(os.path.join(proc_dir, "band_selection.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["f_low_hz", "f_high_hz", "score", *sel["bearings"]])
        for j, (a, b) in enumerate(sel["bands"]):
            w.writerow([a, b, sel["scores"][j], *sel["per_bearing"][:, j].tolist()])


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


def run_step2(profile: str = None, cfg: dict = None):
    cfg = cfg or load_config(profile=profile)
    proc_dir = cfg["dataset"]["processed_dir"]
    assert_not_frozen(proc_dir)
    manifest_path = os.path.join(proc_dir, MANIFEST_NAME)
    if os.path.exists(manifest_path):
        os.remove(manifest_path)  # re-written only if this build completes
    z_clip = float(cfg["dsp"]["z_clip"])
    ood_pct = float(cfg["dsp"]["ood_percentile"])
    eps = float(cfg["dsp"]["eps"])
    ood_names = cfg["dsp"]["ood_features"]
    ood_idx = np.array([FEATURE_NAMES.index(n) for n in ood_names], dtype=np.int64)

    # Envelope band: must be fixed before the extractor is built and before hashing
    search = cfg["dsp"].get("band_search")
    selection = None
    if search:
        with np.load(os.path.join(proc_dir, "train.npz"), allow_pickle=False) as d:
            rows = d["y"] < 3
            vib = d["X"][rows, 0]
            bearing = np.array([str(m).split(":")[0] for m in d["meta"][rows]])
        selection = select_envelope_band(vib, bearing, cfg)
        del vib
        cfg["dsp"]["bp_low_hz"], cfg["dsp"]["bp_high_hz"] = selection["band"]
        report_band_selection(selection, search, proc_dir)

    extractor = DSPFeatureExtractor(cfg)
    cfg_hash = compute_artifact_hash(cfg, proc_dir, cfg["dataset"].get("hash_splits", HASH_SPLITS))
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
        F_raw, S, f_dom, pv_tot, pe_tot = extractor.extract_batch(
            X_id, desc=f"DSP {split:5s}", progress=split != "test"
        )
        assert np.all(np.isfinite(F_raw)) and np.all(np.isfinite(S)), f"NaN/Inf in {split}!"
        assert np.all(np.std(F_raw, axis=0) > 0), f"Zero-variance feature in {split}!"
        raw_splits[split] = (F_raw, S, y_id, meta_id, f_dom, X_id, pv_tot, pe_tot)

    # Extract OOD Combined holdout (KB23, KB24, KB27). No statistics of it are ever printed.
    ood_path = os.path.join(proc_dir, "ood_combined.npz")
    if ood_X_list:  # KB rows pooled out of the train/val/test npz
        X_ood = np.concatenate(ood_X_list, axis=0)
        meta_ood = np.concatenate(ood_meta_list, axis=0)
        np.savez_compressed(ood_path, X=X_ood, y=np.full(len(X_ood), 3, dtype=np.int64), meta=meta_ood)
    else:  # list-valued split: build_paderborn.py wrote it; it is a hashed input and is not rewritten
        with np.load(ood_path, allow_pickle=False) as d:
            X_ood, meta_ood = d["X"], d["meta"]
    y_ood = np.full(len(X_ood), 3, dtype=np.int64)
    F_ood_raw, S_ood, f_dom_ood, _, _ = extractor.extract_batch(X_ood, progress=False)
    assert np.all(np.isfinite(F_ood_raw)) and np.all(np.isfinite(S_ood)), "NaN/Inf in ood!"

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
    supply_tol = float(cfg["dsp"].get("supply_tol_hz", 1.0))
    frac_supply_lock = float(np.mean(np.abs(f_dom_tr - expected_felec) <= supply_tol))
    print(f"Supply freq check (train, 4-pole-pair PMSM): {frac_supply_lock * 100:.2f}% locked (60/100 Hz)")
    assert frac_supply_lock >= 0.95 or ALLOW_DIAG_WARN, "Supply-frequency check failed!"
    print(f"Bearings per class (3-class train): {bearings_per_class}")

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

    if selection:  # data.py reads the expected cfg_hash of this build from here
        with open(manifest_path, "w") as f:
            json.dump({
                "cfg_hash": cfg_hash,
                "fs_target": cfg["dataset"]["fs_target"],
                "win_len": cfg["dataset"]["win_len"],
                "envelope_band_hz": list(selection["band"]),
                "fold_band_diagnostic_hz": selection["fold_bands"],
            }, f, indent=2)
        print(f"\nBuild manifest written: {manifest_path} (cfg_hash={cfg_hash})")


def run_variant(profile: str, cfg: dict = None, splits=("train",)) -> str:
    """Train-only feature build of a pre-registered representation variant (V1-V3).

    Reads windowed raw npz from `source_npz_dir` (read-only), never opens test or OOD npz, and writes
    features_{split}.npz + build_manifest.json into `processed_dir`. Returns the cfg_hash.
    """
    cfg = cfg or load_config(profile=profile)
    ds = cfg["dataset"]
    proc_dir, src_dir = ds["processed_dir"], ds.get("source_npz_dir", ds["processed_dir"])
    bad = set(splits) - {"train", "val"}
    assert not bad, f"variant builds never touch {sorted(bad)}"
    assert list(ds["hash_splits"]) == list(splits), "hash_splits must name exactly the built splits"
    assert_not_frozen(proc_dir)
    os.makedirs(proc_dir, exist_ok=True)
    manifest_path = os.path.join(proc_dir, MANIFEST_NAME)
    if os.path.exists(manifest_path):
        os.remove(manifest_path)

    extractor = DSPFeatureExtractor(cfg)
    cfg_hash = compute_artifact_hash(cfg, src_dir, splits)
    supply_tol = float(cfg["dsp"].get("supply_tol_hz", 1.0))
    summary = {}
    for split in splits:
        with np.load(os.path.join(src_dir, f"{split}.npz"), allow_pickle=False) as d:
            id_rows = d["y"] < 3
            X, y, meta = d["X"][id_rows], d["y"][id_rows], d["meta"][id_rows]
        F_raw, S, f_dom, _, _ = extractor.extract_batch(X, desc=f"{profile} {split}")
        assert np.all(np.isfinite(F_raw)) and np.all(np.isfinite(S)), f"NaN/Inf in {split}!"
        expected = np.array([60.0 if ":N09_" in str(m) else 100.0 for m in meta], dtype=np.float32)
        lock = float(np.mean(np.abs(f_dom - expected) <= supply_tol))
        if extractor.env_axis == "order":  # the order axis is only as good as the speed estimate
            assert lock >= 0.95, f"supply lock {lock:.3f} < 0.95"
        np.savez_compressed(
            os.path.join(proc_dir, f"features_{split}.npz"),
            F_raw=F_raw, S=S, y=y, meta=meta, f_dom=f_dom,
            feature_names=np.array(FEATURE_NAMES), cfg_hash=cfg_hash,
        )
        summary[split] = {"windows": int(len(y)), "supply_lock": lock,
                          "f_dom_abs_err_median_hz": float(np.median(np.abs(f_dom - expected)))}
    with open(manifest_path, "w") as f:
        json.dump({"cfg_hash": cfg_hash, "profile": profile, "source_npz_dir": src_dir,
                   "fs_target": ds["fs_target"], "win_len": ds["win_len"],
                   "spec_log": extractor.spec_log, "envelope": extractor.envelope,
                   "env_axis": extractor.env_axis, "splits": summary}, f, indent=2)
    print(f"{profile}: cfg_hash={cfg_hash} | " + " | ".join(
        f"{s}: {v['windows']} windows, supply lock {v['supply_lock']:.4f}, "
        f"median |f_dom - f_supply| {v['f_dom_abs_err_median_hz']:.3f} Hz" for s, v in summary.items()))
    return cfg_hash


EXTENDABLE_SPLITS = ("val", "ood_combined")
OOD_TEST_BEARINGS = ("KB24", "KB27")  # locked: their features are never computed by extend_variant


def extend_variant(profile: str, splits=EXTENDABLE_SPLITS, cfg: dict = None) -> str:
    """Adds features_{val,ood_combined}.npz to an existing variant build without changing its cfg_hash.

    Variant features are per-window and fit no statistics, so the train features do not depend on these
    splits; the cfg_hash (DSP config + train input) is recomputed and must match the manifest. Each added
    split records the sha256 of its source npz in the manifest. OOD-test rows (KB24, KB27) are dropped
    before extraction. Nothing about the added splits is printed except the file names.
    """
    cfg = cfg or load_config(profile=profile)
    ds = cfg["dataset"]
    proc_dir, src_dir = ds["processed_dir"], ds.get("source_npz_dir", ds["processed_dir"])
    bad = set(splits) - set(EXTENDABLE_SPLITS)
    assert not bad, f"extend_variant never touches {sorted(bad)}"
    assert_not_frozen(proc_dir)
    manifest_path = os.path.join(proc_dir, MANIFEST_NAME)
    with open(manifest_path) as f:
        manifest = json.load(f)
    cfg_hash = compute_artifact_hash(cfg, src_dir, ds["hash_splits"])
    assert cfg_hash == manifest["cfg_hash"], (
        f"config or train input changed since the build ({cfg_hash} != {manifest['cfg_hash']}): rebuild first")

    extractor = DSPFeatureExtractor(cfg)
    extra = manifest.get("extra_splits", {})
    for split in splits:
        src = os.path.join(src_dir, f"{split}.npz")
        with np.load(src, allow_pickle=False) as d:
            bearing = np.array([str(m).split(":")[0] for m in d["meta"]])
            rows = ~np.isin(bearing, OOD_TEST_BEARINGS)
            if split != "ood_combined":
                rows &= d["y"] < 3
            X, y, meta = d["X"][rows], d["y"][rows], d["meta"][rows]
        F_raw, S, f_dom, _, _ = extractor.extract_batch(X, progress=False)
        assert np.all(np.isfinite(F_raw)) and np.all(np.isfinite(S)), f"NaN/Inf in {split}!"
        out = os.path.join(proc_dir, f"features_{split}.npz")
        np.savez_compressed(out, F_raw=F_raw, S=S, y=y, meta=meta, f_dom=f_dom,
                            feature_names=np.array(FEATURE_NAMES), cfg_hash=cfg_hash)
        extra[split] = {"source_sha256": file_sha256(src), "dropped_bearings": list(OOD_TEST_BEARINGS)}
        print(f"{profile}: wrote {out}")
    manifest["extra_splits"] = extra
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return cfg_hash


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Step 2 DSP features")
    ap.add_argument("--profile", choices=["wideband", *VARIANT_PROFILES], default=None)
    ap.add_argument("--extend", nargs="+", choices=EXTENDABLE_SPLITS, default=None,
                    help="variant profiles only: add these splits to an existing build (cfg_hash unchanged)")
    args = ap.parse_args()
    prof = args.profile
    if args.extend:
        assert prof in VARIANT_PROFILES, "--extend needs a variant --profile"
        extend_variant(prof, args.extend)
    else:
        run_variant(prof) if prof in VARIANT_PROFILES else run_step2(prof)