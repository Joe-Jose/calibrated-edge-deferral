import glob
import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, classification_report

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TR_BEARINGS = {0: ["K001", "K002", "K003"], 1: ["KA04", "KA15", "KA16"], 2: ["KI04", "KI14", "KI16"]}
VA_BEARINGS = {0: ["K004"], 1: ["KA22"], 2: ["KI17"]}

def load_windows(b_map, fs_target, win_len):
    decim = 64000 // fs_target
    Xs, ys = [], []
    for cls, bs in b_map.items():
        for b in bs:
            # 20 files per bearing (every 4th file -> 5 per operating regime)
            files = sorted(glob.glob(f"data/raw/{b}/*.mat"))[::4]
            for fp in files:
                m = sio.loadmat(fp, simplify_cells=True)
                k = [k for k in m.keys() if not k.startswith("__")][0]
                chans = {c["Name"]: c["Data"].astype(np.float32) for c in m[k]["Y"]}
                vib = resample_poly(chans["vibration_1"], 1, decim).astype(np.float32)
                cur = resample_poly(chans["phase_current_1"], 1, decim).astype(np.float32)
                n_w = len(vib) // win_len
                if n_w == 0:
                    continue
                v_w = vib[: n_w * win_len].reshape(n_w, win_len)
                c_w = cur[: n_w * win_len].reshape(n_w, win_len)
                w = np.stack([v_w, c_w], axis=1)  # (n_w, 2, win_len)
                # Per-window zero-mean, unit-std normalization
                w = (w - w.mean(axis=-1, keepdims=True)) / (w.std(axis=-1, keepdims=True) + 1e-6)
                Xs.append(w)
                ys.append(np.full(n_w, cls, dtype=np.int64))
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)

class SmallWDCNN(nn.Module):
    def __init__(self, k1=33, s1=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=k1, stride=s1, padding=k1 // 2), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=9, stride=2, padding=4),        nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),        nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 3),
        )
    def forward(self, x):
        return self.net(x)

def run_test(fs_target, win_len, k1, s1):
    print(f"\nLoading {fs_target} Hz (win={win_len})...")
    X_tr, y_tr = load_windows(TR_BEARINGS, fs_target, win_len)
    X_va, y_va = load_windows(VA_BEARINGS, fs_target, win_len)
    print(f"  Shapes: train={X_tr.shape}, val={X_va.shape}")

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=128, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)), batch_size=256, shuffle=False)

    torch.manual_seed(42)
    model = SmallWDCNN(k1=k1, s1=s1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    best_f1, best_preds = 0.0, None
    for epoch in range(1, 21):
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
        if epoch in [1, 5, 10, 15, 20]:
            print(f"  Epoch {epoch:2d} -> Val Macro-F1: {mf1:.4f}")

    print(f"=== RESULT: {fs_target} Hz | Best Val 3-Class Macro-F1: {best_f1:.4f} ===")
    print(classification_report(y_va, best_preds, target_names=["Healthy", "Outer", "Inner"], digits=3))

for cfg in [
    (3200,  1024, 33, 4),   # ADXL345 (3.2 kHz)
    (16000, 4096, 65, 8),   # ICM-42688-P (16 kHz, captures 3.2-6.4 kHz resonance)
]:
    run_test(*cfg)