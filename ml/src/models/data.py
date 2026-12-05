"""Edge data layer: guarded loading, ordering asserts, folds, in-fold scaling, S augmentations."""
import json
import re
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from ml.src.dsp.features import FEATURE_NAMES, MANIFEST_NAME, apply_profile

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "ml" / "configs" / "experiment.yaml"
FROZEN_CFG_HASH = "cdc1e23be589"
LOADABLE_SPLITS = ("train", "val", "ood_combined")  # whitelist: `test` can never be named
OOD_TEST_BEARINGS = ("KB24", "KB27")                # locked, dropped at load time
META_RE = re.compile(r"^(K[ABI]?\d+):[^:/\\]+\.mat$")  # "{bearing}:{file.mat}", no window index
VIB_RMS = FEATURE_NAMES.index("vib_rms")
# Sensor arms: build profile, default runs/ folder, label, and env_offset = axis position of S[:, 1, 0]
# in units of its bin spacing (FFT bin k=2 for the Hz envelope; order 1 x 0.125 for the order axis).
ARMS = {
    "3k2": {"profile": None, "runs": "slice1", "label": "3.2 kHz", "env_offset": 2},
    "13k3": {"profile": "wideband", "runs": "slice2_13k3", "label": "13.333 kHz", "env_offset": 2},
    "v1": {"profile": "v1", "runs": "v1", "label": "V1 3.2 kHz log-fix", "env_offset": 2},
    "v2": {"profile": "v2", "runs": "v2", "label": "V2 13.333 kHz CPW", "env_offset": 2},
    "v3": {"profile": "v3", "runs": "v3", "label": "V3 13.333 kHz CPW order", "env_offset": 1},
    "v2_6k67": {"profile": "v2_6k67", "runs": "v2_6k67", "label": "V2 recipe 6.667 kHz CPW", "env_offset": 2},
    "v2_3k2": {"profile": "v2_3k2", "runs": "v2_3k2", "label": "V2 recipe 3.2 kHz CPW", "env_offset": 2},
}


def load_cfg() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def arm_dataset(cfg: dict, arm: str) -> dict:
    """The `dataset` block of an arm (its profile chain merged over the base block)."""
    return apply_profile(cfg, ARMS[arm]["profile"])["dataset"]


def data_dir(arm: str, override=None) -> Path:
    return Path(override) if override else ROOT / arm_dataset(load_cfg(), arm)["processed_dir"]


def expected_cfg_hash(arm: str, proc: Path) -> str:
    """The frozen constant for 3.2 kHz; for a profile build, what its manifest records."""
    if ARMS[arm]["profile"] is None:
        return FROZEN_CFG_HASH
    manifest = Path(proc) / MANIFEST_NAME
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} missing: run features.py --profile {ARMS[arm]['profile']}")
    with open(manifest) as f:
        return json.load(f)["cfg_hash"]


def parse_bearings(meta: np.ndarray) -> np.ndarray:
    """Bearing ID per window. The file key is the meta string itself."""
    out = []
    for m in meta:
        match = META_RE.match(str(m))
        assert match, f"Unexpected meta format: {m!r}"
        out.append(match.group(1))
    return np.array(out)


def file_runs(meta: np.ndarray) -> list:
    """[(start, end)] per file; asserts every file's windows are contiguous."""
    starts = np.r_[0, np.flatnonzero(meta[1:] != meta[:-1]) + 1]
    ends = np.r_[starts[1:], len(meta)]
    assert len(starts) == len(np.unique(meta)), "A file's windows are not contiguous"
    return list(zip(starts.tolist(), ends.tolist()))


def assert_chronological(X: np.ndarray, meta: np.ndarray, overlap: bool) -> None:
    """Contiguity per file; with overlap=True (train, stride = win/2) also exact 50% overlap."""
    runs = file_runs(meta)
    if not overlap:
        return
    hop = X.shape[-1] // 2
    for s, e in runs:
        assert np.array_equal(X[s : e - 1, :, hop:], X[s + 1 : e, :, :hop]), (
            f"Windows out of chronological order in {meta[s]}"
        )


def load_split(name: str, proc_dir=None, arm: str = "3k2") -> dict:
    """Aligned raw X + features for a whitelisted split, with OOD-test bearings removed."""
    if name not in LOADABLE_SPLITS:
        raise ValueError(f"load_split({name!r}) is forbidden; only {LOADABLE_SPLITS}. `test` is locked.")
    cfg = load_cfg()
    proc = data_dir(arm, proc_dir)
    ds = arm_dataset(cfg, arm)
    want_hash, win_len = expected_cfg_hash(arm, proc), ds["win_len"]
    # Variant builds keep only features; their windowed raw npz is read (read-only) from the source build
    own_dir = Path(proc).resolve() == (ROOT / ds["processed_dir"]).resolve()
    raw_dir = ROOT / ds["source_npz_dir"] if own_dir and "source_npz_dir" in ds else proc

    # OOD-test rows are dropped by meta before any array is aligned or returned (variant builds never
    # extract them; full builds hold them in features_ood_combined.npz).
    def allowed_rows(m):
        return ~np.isin(parse_bearings(m), OOD_TEST_BEARINGS)

    with np.load(proc / f"features_{name}.npz", allow_pickle=False) as feat:
        cfg_hash = str(feat["cfg_hash"])
        keep = allowed_rows(feat["meta"])
        S, F_raw, y, meta = (feat[k][keep] for k in ("S", "F_raw", "y", "meta"))
    assert cfg_hash == want_hash, f"features_{name}.npz has cfg_hash={cfg_hash}, arm {arm} expects {want_hash}"

    with np.load(raw_dir / f"{name}.npz", allow_pickle=False) as raw:
        y_raw, meta_raw = raw["y"], raw["meta"]
        # features.py builds train/val features from ID rows only (y < 3)
        rows = allowed_rows(meta_raw) & (np.ones(len(y_raw), bool) if name == "ood_combined" else y_raw < 3)
        X = raw["X"][rows]
    assert np.array_equal(meta_raw[rows], meta) and np.array_equal(y_raw[rows], y), (
        f"{name}.npz and features_{name}.npz rows are not aligned"
    )

    assert X.shape[-1] == win_len, f"{name}.npz windows are {X.shape[-1]} long, arm {arm} expects {win_len}"
    bearing = parse_bearings(meta)
    assert not np.isin(bearing, OOD_TEST_BEARINGS).any()

    spec = cfg["splits"][name]
    allowed = set(spec) if isinstance(spec, list) else {b for bs in spec.values() for b in bs}
    assert set(bearing) <= allowed, f"Unexpected bearings in {name}: {sorted(set(bearing) - allowed)}"

    assert_chronological(X, meta, overlap=name == "train")
    return {"X": X, "S": S, "F_raw": F_raw, "y": y, "meta": meta, "bearing": bearing}


OOD_DEV_BEARINGS = ("KB23",)


def load_features(name: str, proc_dir=None, arm: str = "v2") -> dict:
    """S, F_raw, y, meta, bearing from features_{name}.npz ONLY (never a raw {split}.npz), with the same
    whitelist, cfg_hash check and OOD-test drop as load_split. For ood_combined the bearings must be
    exactly the OOD-dev set (KB23)."""
    if name not in LOADABLE_SPLITS:
        raise ValueError(f"load_features({name!r}) is forbidden; only {LOADABLE_SPLITS}. `test` is locked.")
    proc = data_dir(arm, proc_dir)
    with np.load(Path(proc) / f"features_{name}.npz", allow_pickle=False) as feat:
        cfg_hash = str(feat["cfg_hash"])
        keep = ~np.isin(parse_bearings(feat["meta"]), OOD_TEST_BEARINGS)
        out = {k: feat[k][keep] for k in ("S", "F_raw", "y", "meta")}
    want = expected_cfg_hash(arm, proc)
    assert cfg_hash == want, f"features_{name}.npz has cfg_hash={cfg_hash}, arm {arm} expects {want}"
    out["bearing"] = parse_bearings(out["meta"])
    if name == "ood_combined":
        assert set(out["bearing"]) == set(OOD_DEV_BEARINGS), f"OOD set must be {OOD_DEV_BEARINGS}"
    else:
        spec = load_cfg()["splits"][name]
        assert set(out["bearing"]) <= {b for bs in spec.values() for b in bs}, f"Unexpected bearings in {name}"
    file_runs(out["meta"])  # per-file contiguity
    return out


def frozen_folds(cfg: dict) -> list:
    return [sorted(cfg["phase1"]["folds"][k]) for k in range(len(cfg["phase1"]["folds"]))]


def build_folds(y: np.ndarray, bearing: np.ndarray, folds: list) -> list:
    """[(train_mask, heldout_mask)] from the frozen lists; asserts 1 held-out bearing per class."""
    assert sorted(b for f in folds for b in f) == sorted(set(bearing)), "Folds must partition the bearings"
    out = []
    for held in folds:
        va = np.isin(bearing, held)
        classes = []
        for b in held:
            c = np.unique(y[bearing == b])
            assert len(c) == 1, f"Bearing {b} has several classes"
            classes.append(int(c[0]))
        assert sorted(classes) == [0, 1, 2], f"Fold {held} is not 1 bearing per class"
        out.append((~va, va))
    return out


def assert_matches_sgkf(y: np.ndarray, bearing: np.ndarray, folds: list) -> None:
    """The frozen assignment must be what StratifiedGroupKFold yields on this data."""
    sgkf = StratifiedGroupKFold(n_splits=len(folds), shuffle=False)
    got = [sorted(set(bearing[va].tolist())) for _, va in sgkf.split(y, y, groups=bearing)]
    assert got == folds, f"StratifiedGroupKFold gives {got}, config freezes {folds}"


def nonoverlap_indices(meta: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Every second window of each selected file (stride 512 -> 1024). Run assert_chronological first."""
    return np.concatenate([np.arange(s, e, 2) for s, e in file_runs(meta) if mask[s]])


def oof_bursts(meta: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    """(len(idx), k) rows: the active-sensing burst of every non-overlapping window in `idx` (from
    nonoverlap_indices). Burst = the k consecutive non-overlapping windows of the SAME file ending at the
    window (a causal ring buffer), shifted forward only where the file has fewer than k-1 earlier windows.
    Never crosses a file; a file with fewer than k non-overlapping windows raises. Row j of the result
    belongs to idx[j], so outputs stay 1-to-1 with the single-window OOF set."""
    pos = 0
    for s, e in file_runs(meta):
        rows = idx[(idx >= s) & (idx < e)]
        if not len(rows):
            continue
        assert np.array_equal(rows, idx[pos : pos + len(rows)]), "idx is not ordered by file"
        assert np.all(np.diff(rows) == 2) and (rows[0] - s) % 2 == 0, f"{meta[s]}: idx is not [::2] per file"
        pos += len(rows)
    assert pos == len(idx), "idx holds rows outside the file runs"
    return idx[burst_slots(meta[idx], k)]


def burst_slots(meta_seq: np.ndarray, k: int) -> np.ndarray:
    """(n, k) positions into a sequence of consecutive non-overlapping windows (grouped by file, in time
    order): for each window, the k windows of its own file ending at it, shifted forward near a file start."""
    out = np.empty((len(meta_seq), k), dtype=np.int64)
    for s, e in file_runs(meta_seq):
        n = e - s
        assert n >= k, f"{meta_seq[s]} has {n} non-overlapping windows < burst {k}"
        for p in range(n):
            q = min(max(p - k + 1, 0), n - k)
            out[s + p] = s + q + np.arange(k)
    return out


def train_bursts(meta: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    """(n, k) rows: every burst of k consecutive non-overlapping windows (rows r, r+2, ...) inside one
    file of the stride-win/2 training array, over the files selected by `mask`."""
    out = [np.arange(s, e - 2 * (k - 1))[:, None] + 2 * np.arange(k) for s, e in file_runs(meta) if mask[s]]
    out = np.concatenate(out)
    assert np.all(meta[out] == meta[out[:, :1]]), "burst crosses a file boundary"
    return out


def log_vib_rms(F_raw: np.ndarray) -> np.ndarray:
    rms = F_raw[:, VIB_RMS].astype(np.float32)
    assert np.all(rms > 0), "vib_rms must be positive"
    return np.log(rms)


def fit_scaler(log_rms_train: np.ndarray) -> tuple:
    """(mean, std) from fold-training windows only."""
    return float(log_rms_train.mean()), float(log_rms_train.std()) + 1e-7


def augment_s(S: torch.Tensor, gen: torch.Generator, aug: dict, z_clip: float, env_offset: float = 2.0,
              env_ch: int = 1) -> torch.Tensor:
    """Per sample: 1 frequency mask per channel (independent: the channels have different axes),
    scale jitter of the ENVELOPE channel only (speed changes move fault lines, not structural
    resonances), additive noise, reclip. S: (B, C, L).

    Scale jitter maps axis value u = (i + env_offset) * spacing to u * scale, i.e. output index i reads
    input index (i + env_offset) * scale - env_offset.
    """
    B, C, L = S.shape
    dev = S.device

    def rand(*shape):
        return torch.rand(*shape, generator=gen, device=dev)

    pos = torch.arange(L, device=dev)
    width = torch.randint(1, aug["freq_mask_max_bins"] + 1, (B, C, 1), generator=gen, device=dev)
    start = (rand(B, C, 1) * (L - width + 1)).long()
    mask = (pos >= start) & (pos < start + width) & (rand(B, C, 1) < aug["freq_mask_p"])
    S = S.masked_fill(mask, 0.0)  # 0 = per-window mean of S

    scale = 1.0 + (2.0 * rand(B, 1) - 1.0) * aug["freq_scale_jitter"]
    src = ((pos + env_offset) * scale - env_offset).clamp(0, L - 1)
    lo = src.floor().long()
    hi = (lo + 1).clamp(max=L - 1)
    w = src - lo
    env = S[:, env_ch]
    env = env.gather(1, lo) * (1 - w) + env.gather(1, hi) * w
    S = torch.cat([S[:, :env_ch], env[:, None], S[:, env_ch + 1 :]], dim=1)

    S = S + torch.randn(S.shape, generator=gen, device=dev) * aug["noise_std"]
    return S.clamp(-z_clip, z_clip)


def augment_log_rms(log_rms: torch.Tensor, gen: torch.Generator, jitter: float) -> torch.Tensor:
    u = torch.rand(log_rms.shape, generator=gen, device=log_rms.device)
    return log_rms + (2.0 * u - 1.0) * jitter


def make_synthetic(folds: list, seed: int = 0, files_per_bearing: int = 3, wins_per_file: int = 21,
                   win: int = 1024) -> dict:
    """Smoke-test stand-in for load_split('train'): same keys, meta strings and 50% overlap."""
    rng = np.random.default_rng(seed)
    hop = win // 2
    X, S, F_raw, y, meta = [], [], [], [], []
    for b in sorted(b for f in folds for b in f):
        label = 1 if b.startswith("KA") else 2 if b.startswith("KI") else 0
        amp = rng.lognormal(0.0, 0.3)  # between-bearing drift
        for i in range(files_per_bearing):
            sig = (amp * rng.standard_normal((2, win + hop * (wins_per_file - 1)))).astype(np.float32)
            w = np.stack([sig[:, j * hop : j * hop + win] for j in range(wins_per_file)])
            s = rng.standard_normal((wins_per_file, 2, 128)).astype(np.float32)
            s[:, :, 20 + 35 * label : 30 + 35 * label] += 0.8  # weak class signature
            f = rng.uniform(0.5, 1.5, (wins_per_file, len(FEATURE_NAMES))).astype(np.float32)
            f[:, VIB_RMS] = w[:, 0].std(axis=1)
            X.append(w)
            S.append(s)
            F_raw.append(f)
            y += [label] * wins_per_file
            meta += [f"{b}:N15_M07_F10_{b}_{i + 1}.mat"] * wins_per_file
    meta = np.array(meta)
    data = {
        "X": np.concatenate(X), "S": np.concatenate(S), "F_raw": np.concatenate(F_raw),
        "y": np.array(y, dtype=np.int64), "meta": meta, "bearing": parse_bearings(meta),
    }
    assert_chronological(data["X"], data["meta"], overlap=True)
    return data
