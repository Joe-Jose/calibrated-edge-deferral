"""Bearing-level diagnostics: which features survive bearing-to-bearing variation?
Unit of analysis = BEARING (not window). Run from repo root."""
import os, numpy as np
from scipy.stats import f_oneway
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

proc = "data/processed"
tr = np.load(os.path.join(proc, "features_train.npz"), allow_pickle=False)
va = np.load(os.path.join(proc, "features_val.npz"), allow_pickle=False)
names = [str(n) for n in tr["feature_names"]]
F = np.concatenate([tr["F_std"], va["F_std"]]).astype(np.float64)
y = np.concatenate([tr["y"], va["y"]]).astype(int)
meta = np.concatenate([tr["meta"], va["meta"]]).astype(str)
bear = np.array([m.split(":")[0] for m in meta])
regime = np.array(["_".join(m.split(":", 1)[1].split("_")[:3]) for m in meta])
ub = sorted(set(bear)); cls_of = {b: int(y[bear == b][0]) for b in ub}
print(f"{len(ub)} bearings (train+val):", {c: [b for b in ub if cls_of[b] == c] for c in range(4)})
print("regimes:", sorted(set(regime)))

def bearing_stats(mask):
    M = np.stack([F[(bear == b) & mask].mean(0) for b in ub])           # (B, 19) bearing means
    return M

def anova(M, classes):
    out = []
    for j in range(M.shape[1]):
        groups = [M[[cls_of[b] == c for b in ub], j] for c in classes]
        out.append(f_oneway(*groups).statistic)
    return np.array(out)

print("\n=== A. Bearing-level ANOVA F (bearing means as units; classes 0-2 | all 4) ===")
M_all = bearing_stats(np.ones(len(y), bool))
M_one = bearing_stats(regime == "N15_M07_F10")
F_all, F_all4 = anova(M_all, [0, 1, 2]), anova(M_all, [0, 1, 2, 3])
F_one = anova(M_one, [0, 1, 2])
print(f"{'feature':20s} {'F(c0-2,allreg)':>14s} {'F(all4)':>9s} {'F(c0-2,N15_M07_F10)':>20s}")
for j in np.argsort(-F_all):
    print(f"{names[j]:20s} {F_all[j]:14.2f} {F_all4[j]:9.2f} {F_one[j]:20.2f}")

print("\n=== B. Healthy: within-bearing sigma vs between-bearing sigma of means (z-units) ===")
hb = [b for b in ub if cls_of[b] == 0]
within = np.mean([F[bear == b].std(0) for b in hb], 0)
between = np.stack([F[bear == b].mean(0) for b in hb]).std(0, ddof=1)
for j in np.argsort(-(between / (within + 1e-9))):
    print(f"{names[j]:20s} within={within[j]:6.3f} between={between[j]:6.3f} ratio={between[j]/(within[j]+1e-9):6.2f}")

print("\n=== C. OOD covariance health (healthy train, standardised features) ===")
trh = tr["y"] == 0
Zh = tr["F_std"][trh].astype(np.float64); bh = np.array([m.split(":")[0] for m in tr["meta"]])[trh]
lw = LedoitWolf().fit(Zh); ev = np.linalg.eigvalsh(lw.covariance_)
print(f"shrinkage={lw.shrinkage_:.4f}  eig min={ev.min():.3e} max={ev.max():.3e} cond={ev.max()/ev.min():.2e}")
worst = None
for b in sorted(set(bh)):
    l = LedoitWolf().fit(Zh[bh != b]); d = Zh[bh == b] - l.location_
    contrib = (d @ l.precision_) * d                                  # per-feature share of D^2
    D2 = contrib.sum(1); print(f"  LOBO {b}: median D2={np.median(D2):8.1f}  p99={np.percentile(D2,99):8.1f}")
    if worst is None or np.median(D2) > worst[0]: worst = (np.median(D2), b, contrib.mean(0))
top = np.argsort(-np.abs(worst[2]))[:4]
print(f"  worst bearing {worst[1]}: top D2 contributors:", [(names[j], round(float(worst[2][j]), 1)) for j in top])

print("\n=== D. Val per-feature AUROC healthy(K004) vs fault, folded to >=0.5 ===")
yb = (va["y"] != 0).astype(int)
au = [roc_auc_score(yb, va["F_std"][:, j]) for j in range(len(names))]
for j in np.argsort(-np.abs(np.array(au) - 0.5)):
    print(f"{names[j]:20s} AUROC={au[j]:.3f}")
