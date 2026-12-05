import argparse
import os
import sys
import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly
from tqdm import tqdm

from ml.src.dsp.features import MANIFEST_NAME, assert_not_frozen, load_config

OOD_LABEL = 3
LOCKED_SPLITS = ("test", "ood_combined")  # built and saved; nothing about their contents is printed

def extract_channels_from_mat(mat_path: str):
    """Extracts 64 kHz vibration and phase current 1 from a Paderborn .mat file."""
    mat = sio.loadmat(mat_path, simplify_cells=True)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    record = mat[keys[0]]

    vib_64k, cur_64k = None, None
    for ch in record["Y"]:
        name = ch["Name"]
        if name == "vibration_1":
            vib_64k = np.asarray(ch["Data"], dtype=np.float32)
        elif name == "phase_current_1":
            cur_64k = np.asarray(ch["Data"], dtype=np.float32)

    if vib_64k is None or cur_64k is None:
        raise ValueError(f"Missing expected channels in {mat_path}")
    return vib_64k, cur_64k

def downsample_anti_aliased(sig_64k: np.ndarray, down: int, up: int = 1) -> np.ndarray:
    """Zero-phase FIR anti-aliased rational resampling from 64 kHz (rate * up / down)."""
    return resample_poly(sig_64k, up=up, down=down).astype(np.float32)

def segment_windows(vib: np.ndarray, cur: np.ndarray, win_len: int, stride: int) -> np.ndarray:
    """Slices 1D signals into shape (N, 2, win_len)."""
    n_samples = min(len(vib), len(cur))
    windows = [
        np.stack([vib[start : start + win_len], cur[start : start + win_len]], axis=0)
        for start in range(0, n_samples - win_len + 1, stride)
    ]
    return np.asarray(windows, dtype=np.float32)

def split_bearings(split_spec) -> list:
    """[(label, bearing)]. Dict splits map class -> bearings; list splits (KB) are OOD, label 3."""
    if isinstance(split_spec, list):
        return [(OOD_LABEL, b) for b in split_spec]
    return [(int(label), b) for label, bearings in split_spec.items() for b in bearings]


def build_dataset(profile: str = None, cfg: dict = None):
    cfg = cfg or load_config(profile=profile)
    ds = cfg["dataset"]
    raw_dir = ds["raw_dir"]
    out_dir = ds["processed_dir"]
    up = int(ds.get("resample_up", 1))
    down = int(ds["resample_down"]) if "resample_down" in ds else ds["fs_orig"] // ds["fs_target"]
    assert abs(ds["fs_orig"] * up / down - ds["fs_target"]) < 1e-6, "up/down do not give fs_target"
    win_len = ds["win_len"]

    assert_not_frozen(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    manifest = os.path.join(out_dir, MANIFEST_NAME)
    if os.path.exists(manifest):
        os.remove(manifest)  # features built from the old npz are no longer valid

    build_splits = ds.get("build_splits", list(cfg["splits"]))  # midband_6k67: train only
    for split_name, split_spec in cfg["splits"].items():
        if split_name not in build_splits:
            continue  # its .mat files are never read
        X_list, y_list, meta_list = [], [], []
        stride = ds["train_stride"] if split_name == "train" else ds["eval_stride"]
        locked = split_name in LOCKED_SPLITS

        file_tasks = []
        for label, b_id in split_bearings(split_spec):
            mat_files = sorted(glob.glob(os.path.join(raw_dir, b_id, "*.mat")))
            if not mat_files:
                raise FileNotFoundError(f"No .mat files in {os.path.join(raw_dir, b_id)}")
            file_tasks += [(label, b_id, fpath) for fpath in mat_files]

        for label, b_id, fpath in tqdm(file_tasks, desc=f"Building {split_name:5s}", disable=locked):
            vib_64k, cur_64k = extract_channels_from_mat(fpath)
            vib_ds = downsample_anti_aliased(vib_64k, down, up)
            cur_ds = downsample_anti_aliased(cur_64k, down, up)

            wins = segment_windows(vib_ds, cur_ds, win_len, stride)
            X_list.append(wins)
            y_list.append(np.full(len(wins), label, dtype=np.int64))
            meta_list.extend([f"{b_id}:{os.path.basename(fpath)}"] * len(wins))

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        out_path = os.path.join(out_dir, f"{split_name}.npz")
        np.savez_compressed(out_path, X=X, y=y, meta=np.array(meta_list))
        detail = "" if locked else f" | X={X.shape} | class_counts={np.bincount(y)}"
        print(f"[{split_name.upper()}] Saved {out_path}{detail}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Paderborn .mat -> windowed npz")
    ap.add_argument("--profile", choices=["wideband", "midband_6k67"], default=None)
    build_dataset(ap.parse_args().profile)
