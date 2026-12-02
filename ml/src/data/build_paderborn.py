import os
import glob
import yaml
import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly
from tqdm import tqdm

CONFIG_PATH = os.path.join("ml", "configs", "experiment.yaml")

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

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

def downsample_anti_aliased(sig_64k: np.ndarray, decim: int) -> np.ndarray:
    """Zero-phase FIR anti-aliased decimation from 64 kHz to target Hz."""
    return resample_poly(sig_64k, up=1, down=decim).astype(np.float32)

def segment_windows(vib: np.ndarray, cur: np.ndarray, win_len: int, stride: int) -> np.ndarray:
    """Slices 1D signals into shape (N, 2, win_len)."""
    n_samples = min(len(vib), len(cur))
    windows = [
        np.stack([vib[start : start + win_len], cur[start : start + win_len]], axis=0)
        for start in range(0, n_samples - win_len + 1, stride)
    ]
    return np.asarray(windows, dtype=np.float32)

def build_dataset():
    cfg = load_config(CONFIG_PATH)
    ds = cfg["dataset"]
    raw_dir = ds["raw_dir"]
    out_dir = ds["processed_dir"]
    decim = ds["fs_orig"] // ds["fs_target"]
    win_len = ds["win_len"]

    os.makedirs(out_dir, exist_ok=True)

    for split_name, class_dict in cfg["splits"].items():
        X_list, y_list, meta_list = [], [], []
        stride = ds["train_stride"] if split_name == "train" else ds["eval_stride"]

        file_tasks = []
        for label_str, bearings in class_dict.items():
            label = int(label_str)
            for b_id in bearings:
                mat_files = sorted(glob.glob(os.path.join(raw_dir, b_id, "*.mat")))
                for fpath in mat_files:
                    file_tasks.append((label, b_id, fpath))

        for label, b_id, fpath in tqdm(file_tasks, desc=f"Building {split_name:5s}"):
            vib_64k, cur_64k = extract_channels_from_mat(fpath)
            vib_ds = downsample_anti_aliased(vib_64k, decim)
            cur_ds = downsample_anti_aliased(cur_64k, decim)

            wins = segment_windows(vib_ds, cur_ds, win_len, stride)
            X_list.append(wins)
            y_list.append(np.full(len(wins), label, dtype=np.int64))
            meta_list.extend([f"{b_id}:{os.path.basename(fpath)}"] * len(wins))

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        out_path = os.path.join(out_dir, f"{split_name}.npz")
        np.savez_compressed(out_path, X=X, y=y, meta=np.array(meta_list))
        print(f"[{split_name.upper():5s}] Saved {out_path} | X={X.shape} | class_counts={np.bincount(y)}")

if __name__ == "__main__":
    build_dataset()