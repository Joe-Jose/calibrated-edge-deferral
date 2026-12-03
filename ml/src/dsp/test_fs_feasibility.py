import glob
import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly, butter, sosfilt
from scipy.signal.windows import hann
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report

# 3-class real-damage split (KB held out as unseen compound-fault OOD)
TR_BEARINGS = {0: ["K001", "K002", "K003"], 1: ["KA04", "KA15", "KA16"], 2: ["KI04", "KI14", "KI16"]}
VA_BEARINGS = {0: ["K004"], 1: ["KA22"], 2: ["KI17"]}

def extract_quick(vib, fs, bp_band, win_len):
    sos_bp = butter(2, bp_band, btype="bandpass", fs=fs, output="sos")
    sos_lp = butter(2, 500.0, btype="lowpass", fs=fs, output="sos")
    w = hann(win_len, sym=True)
    freqs = np.arange(1, win_len // 2) * (fs / win_len)
    feats = []
    for s in range(0, len(vib) - win_len + 1, win_len):
        v = vib[s : s + win_len]
        v = v - v.mean()
        rms = np.sqrt(np.mean(v * v)) + 1e-9
        kurt = np.mean((v / rms) ** 4)
        crest = np.max(np.abs(v)) / rms
        # Raw spectrum
        P = np.abs(np.fft.rfft(v * w))[1:-1] ** 2
        P_tot = P.sum() + 1e-9
        cent = np.sum(freqs * P) / P_tot
        hf = P[(freqs >= bp_band[0]) & (freqs <= bp_band[1])].sum() / P_tot
        # Envelope spectrum
        env = sosfilt(sos_lp, np.abs(sosfilt(sos_bp, v)))[64:]
        env = env - env.mean()
        e_std = np.sqrt(np.mean(env * env)) + 1e-9
        e_kurt = np.mean((env / e_std) ** 4)
        Pe = np.abs(np.fft.rfft(env * hann(len(env), sym=True), n=win_len))[1:-1] ** 2
        Pe_tot = Pe.sum() + 1e-9
        e_low = Pe[(freqs >= 15) & (freqs <= 140)].sum() / Pe_tot
        e_mid = Pe[(freqs >= 140) & (freqs <= 400)].sum() / Pe_tot
        band_p = Pe[(freqs >= 15) & (freqs <= 400)]
        e_peak = band_p.max() / (band_p.mean() + 1e-9)
        feats.append([rms, kurt, crest, cent, hf, e_kurt, e_low, e_mid, e_peak])
    return np.array(feats, dtype=np.float32)

def eval_fs(fs_target, bp_band, win_len):
    decim = 64000 // fs_target
    def load_split(b_map):
        X, y = [], []
        for cls, bs in b_map.items():
            for b in bs:
                # Sample 12 files per bearing (3 per operating regime) for fast check
                files = sorted(glob.glob(f"data/raw/{b}/*.mat"))[::6]
                for fp in files:
                    m = sio.loadmat(fp, simplify_cells=True)
                    k = [k for k in m.keys() if not k.startswith("__")][0]
                    vib = [c["Data"] for c in m[k]["Y"] if c["Name"] == "vibration_1"][0].astype(np.float32)
                    if decim > 1:
                        vib = resample_poly(vib, 1, decim).astype(np.float32)
                    f = extract_quick(vib, fs_target, bp_band, win_len)
                    X.append(f)
                    y.append(np.full(len(f), cls))
        return np.vstack(X), np.concatenate(y)

    X_tr, y_tr = load_split(TR_BEARINGS)
    X_va, y_va = load_split(VA_BEARINGS)
    clf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_va)
    print(f"\n=== FS = {fs_target} Hz | Bandpass = {bp_band} Hz | Win = {win_len} ===")
    print(f"Val 3-Class Macro-F1: {f1_score(y_va, preds, average='macro'):.4f}")
    print(classification_report(y_va, preds, target_names=["Healthy", "Outer", "Inner"], digits=3))

for cfg in [
    (3200,  [600, 1400],  1024),   # ADXL345
    (12800, [2500, 5800], 2048),   # IIS3DWB / SPI MEMS
    (16000, [3000, 7000], 4096),   # ICM-42688-P (exact 64k/4)
]:
    eval_fs(*cfg)