import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
proc = "data/processed"

# Load 3-class subset (0: Healthy, 1: Outer, 2: Inner; hold out Combined KB for OOD)
def load_3class(fname):
    d = np.load(os.path.join(proc, fname), allow_pickle=False)
    mask = d["y"] < 3
    return {k: d[k][mask] for k in ["X", "y"] if k in d} | {k: d[k][mask] for k in ["F_std"] if k in d}

f_tr = load_3class("features_train.npz")
f_va = load_3class("features_val.npz")

# 1. Regularized Logistic Regression on 19 features (tests RF overfitting vs feature limit)
print("=== 1. L2 LOGISTIC REGRESSION ON 19 FEATURES (3.2 kHz, 3-Class) ===")
lr = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000)
lr.fit(f_tr["F_std"], f_tr["y"])
pred_lr = lr.predict(f_va["F_std"])
print(f"Val 3-Class Macro-F1: {f1_score(f_va['y'], pred_lr, average='macro'):.4f}")
print(classification_report(f_va["y"], pred_lr, target_names=["Healthy", "Outer", "Inner"], digits=3))

# 2. Quick 1D-CNN on per-window-normalized raw waveforms (3.2 kHz, 3-Class)
print(f"=== 2. 1D-CNN ON RAW 3.2 kHz WAVEFORMS (Device: {device}) ===")
w_tr = load_3class("train.npz")
w_va = load_3class("val.npz")

# Per-window zero-mean unit-std normalization removes amplitude/gain drift between bearings!
def norm_windows(X):
    X = X.astype(np.float32)
    m = X.mean(axis=-1, keepdims=True)
    s = X.std(axis=-1, keepdims=True) + 1e-6
    return (X - m) / s

X_tr = torch.from_numpy(norm_windows(w_tr["X"]))
y_tr = torch.from_numpy(w_tr["y"].astype(np.int64))
X_va = torch.from_numpy(norm_windows(w_va["X"]))
y_va = torch.from_numpy(w_va["y"].astype(np.int64))

tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=128, shuffle=True)
va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=256, shuffle=False)

class SmallWDCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=33, stride=4, padding=16), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=9, stride=2, padding=4),  nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),  nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 3)
        )
    def forward(self, x):
        return self.net(x)

torch.manual_seed(42)
model = SmallWDCNN().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
loss_fn = nn.CrossEntropyLoss()

best_f1, best_preds = 0.0, None
for epoch in range(1, 16):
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
    mf1 = f1_score(w_va["y"], preds, average="macro")
    if mf1 > best_f1:
        best_f1, best_preds = mf1, preds
    if epoch in [1, 5, 10, 15]:
        print(f"  Epoch {epoch:2d} -> Val Macro-F1: {mf1:.4f}")

print(f"\nBest 1D-CNN Val 3-Class Macro-F1: {best_f1:.4f}")
print(classification_report(w_va["y"], best_preds, target_names=["Healthy", "Outer", "Inner"], digits=3))