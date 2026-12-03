import os, glob
import numpy as np
import scipy.io as sio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

proc = "data/processed"
tr = np.load(os.path.join(proc, "features_train.npz"), allow_pickle=False)
va = np.load(os.path.join(proc, "features_val.npz"), allow_pickle=False)
names = list(tr["feature_names"])

# 1. Per-feature drift across Healthy bearings (K001, K002, K003 vs K004)
print("=== 1. HEALTHY BEARING DRIFT (Mean z-score per healthy bearing) ===")
b_tr = np.array([str(m).split(":")[0] for m in tr["meta"]])
b_va = np.array([str(m).split(":")[0] for m in va["meta"]])
h_means = {}
for b in ["K001", "K002", "K003"]:
    h_means[b] = tr["F_std"][b_tr == b].mean(axis=0)
h_means["K004"] = va["F_std"][b_va == "K004"].mean(axis=0)

print(f"{'Feature':20s} | {'K001':>7s} {'K002':>7s} {'K003':>7s} | {'K004':>7s} | {'MaxSpread':>9s}")
for i, n in enumerate(names):
    vals = [h_means[b][i] for b in ["K001", "K002", "K003", "K004"]]
    spread = max(vals) - min(vals)
    flag = " <-- DRIFT!" if spread > 1.0 else ""
    print(f"{n:20s} | {vals[0]:7.2f} {vals[1]:7.2f} {vals[2]:7.2f} | {vals[3]:7.2f} | {spread:9.2f}{flag}")

# 2. Val Confusion Matrix (RF trained on all train)
print("\n=== 2. VAL CONFUSION MATRIX (3.2 kHz features) ===")
clf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
clf.fit(tr["F_std"], tr["y"])
preds = clf.predict(va["F_std"])
print("Rows=True, Cols=Pred [0:Healthy, 1:Outer, 2:Inner, 3:Combined]:")
print(confusion_matrix(va["y"], preds))
print(classification_report(va["y"], preds, target_names=["Healthy", "Outer", "Inner", "Combined"], digits=3))

# 3. Raw 64 kHz Spectral Energy Distribution (Where does the bearing fault signal live?)
print("=== 3. RAW 64 kHz BAND ENERGY BY CLASS (N15_M07_F10) ===")
bands = [(0, 1600), (1600, 3200), (3200, 6400), (6400, 12800), (12800, 25600)]
sample_bearings = {"Healthy": ["K001", "K004"], "Outer": ["KA04", "KA22"], "Inner": ["KI04", "KI17"], "Combined": ["KB23", "KB27"]}

header = f"{'Class':10s} | " + " | ".join(f"{lo/1e3:.1f}-{hi/1e3:.1f}k" for lo, hi in bands)
print(header)
for cname, bs in sample_bearings.items():
    band_energies = np.zeros(len(bands))
    cnt = 0
    for b in bs:
        files = sorted(glob.glob(f"data/raw/{b}/N15_M07_F10_*.mat"))[:5]
        for fp in files:
            m = sio.loadmat(fp, simplify_cells=True)
            key = [k for k in m.keys() if not k.startswith("__")][0]
            vib = [c["Data"] for c in m[key]["Y"] if c["Name"] == "vibration_1"][0].astype(np.float64)
            vib -= vib.mean()
            P = np.abs(np.fft.rfft(vib)) ** 2
            freqs = np.fft.rfftfreq(len(vib), d=1.0 / 64000.0)
            tot = P[1:].sum()
            for bi, (lo, hi) in enumerate(bands):
                band_energies[bi] += P[(freqs >= lo) & (freqs < hi)].sum() / tot
            cnt += 1
    band_energies = (band_energies / cnt) * 100.0
    print(f"{cname:10s} | " + " | ".join(f"{e:8.1f}%" for e in band_energies))