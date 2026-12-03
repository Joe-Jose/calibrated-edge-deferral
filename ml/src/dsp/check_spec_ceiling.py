import glob
import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly, butter, sosfilt
from scipy.signal.windows import hann
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, classification_report

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TR_BEARINGS = {0: ["K001", "K002", "K003"], 1: ["KA04", "KA15", "KA16"], 2: ["KI04", "KI14", "KI16"]}
VA_BEARINGS = {0: ["K004"], 1: ["KA22"], 2: ["KI17"]}
N_BINS = 256


def load_spec_windows(b_map, fs_target, win_len, bp_band):
    decim = 64000 // fs_target
    sos_bp = butter(2, bp_band, btype="bandpass", fs=fs_target, output="sos")
    sos_lp = butter(2, 500.0, btype="lowpass", fs=fs_target, output="sos")
    w_full = hann(win_len, sym=True).astype(np.float32)
    w_env = hann(win_len - 64, sym=True).astype(np.float32)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / fs_target)

    raw_grid = np.linspace(10.0, fs_target * 0.45, N_BINS)
    env_grid = np.linspace(5.0, 500.0, N_BINS)

    Xs, ys = [], []
    for cls, bs in b_map.items():
        for b in bs:
            files = sorted(glob.glob(f"data/raw/{b}/*.mat"))[::4]  # 20 files/bearing (5 per regime)
            for fp in files:
                m = sio.loadmat(fp, simplify_cells=True)
                k = [k for k in m.keys() if not k.startswith("__")][0]
                vib = [c["Data"] for c in m[k]["Y"] if c["Name"] == "vibration_1"][0].astype(np.float32)
                if decim > 1:
                    vib = resample_poly(vib, 1, decim).astype(np.float32)
                n_w = len(vib) // win_len
                for wi in range(n_w):
                    v = vib[wi * win_len : (wi + 1) * win_len]
                    v = v - v.mean()

                    # Channel 0: Per-window normalized log raw spectrum
                    P_raw = np.abs(np.fft.rfft(v * w_full)) ** 2
                    s_raw = np.log1p(np.interp(raw_grid, freqs, P_raw))
                    s_raw = (s_raw - s_raw.mean()) / (s_raw.std() + 1e-6)

                    # Channel 1: Per-window normalized log envelope spectrum (5-500 Hz)
                    env = sosfilt(sos_lp, np.abs(sosfilt(sos_bp, v)))[64:]
                    env = env - env.mean()
                    P_env = np.abs(np.fft.rfft(env * w_env, n=win_len)) ** 2
                    s_env = np.log1p(np.interp(env_grid, freqs, P_env))
                    s_env = (s_env - s_env.mean()) / (s_env.std() + 1e-6)

                    Xs.append(np.stack([s_raw, s_env], axis=0).astype(np.float32))
                    ys.append(cls)
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.int64)


class SpecCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 4, 3),
        )

    def forward(self, x):
        return self.net(x)


def run_test(fs_target, win_len, bp_band):
    print(f"\nLoading {fs_target} Hz spectral windows (bp={bp_band})...")
    X_tr, y_tr = load_spec_windows(TR_BEARINGS, fs_target, win_len, bp_band)
    X_va, y_va = load_spec_windows(VA_BEARINGS, fs_target, win_len, bp_band)
    print(f"  Shapes: train={X_tr.shape}, val={X_va.shape}")

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=128, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)), batch_size=256, shuffle=False)

    torch.manual_seed(42)
    model = SpecCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    best_f1, best_preds = 0.0, None
    for epoch in range(1, 26):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in va_loader:
                preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
        preds = np.concatenate(preds)
        mf1 = f1_score(y_va, preds, average="macro")
        if mf1 > best_f1:
            best_f1, best_preds = mf1, preds
        if epoch in [1, 5, 10, 15, 20, 25]:
            print(f"  Epoch {epoch:2d} -> Val Macro-F1: {mf1:.4f}")

    print(f"=== SPEC-CNN RESULT: {fs_target} Hz | Best Val 3-Class Macro-F1: {best_f1:.4f} ===")
    print(classification_report(y_va, best_preds, target_names=["Healthy", "Outer", "Inner"], digits=3))


for cfg in [
    (3200,  1024, [600.0, 1400.0]),
    (16000, 4096, [3000.0, 7000.0]),
]:
    run_test(*cfg)