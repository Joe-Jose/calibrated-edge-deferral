"""Abstain-and-inspect risk control (PHASE1_SPEC sec 4.4-4.6, P1-C). Numpy only.

ONE convention everywhere: r(x) is an uncertainty score, higher = more uncertain, and a window is
abstained (sent to inspection, loss 0) iff r(x) >= theta (inclusive). theta = +inf abstains on none,
-inf on all. Budget thresholds are the (1 - b)-quantile of r on calibration windows.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, logsumexp, softmax
from scipy.stats import rankdata

from ml.src.models.eval_machine_shift import conformal_qhat, margins

OUTCOMES = ("Failure", "Success", "Partial", "Not met")


# ---------------------------------------------------------------- scores (higher = more uncertain / more OOD)
def probs(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    return softmax(np.asarray(logits, np.float64) / T, axis=1)


def r_margin(logits: np.ndarray) -> np.ndarray:
    return -margins(np.asarray(logits, np.float64))


def r_entropy(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    p = probs(logits, T)
    return -(p * np.log(np.clip(p, 1e-300, None))).sum(1) / np.log(p.shape[1])


def r_ts_cost(logits: np.ndarray, T: float, C: np.ndarray) -> np.ndarray:
    """Bayes expected cost of the Edge's prediction (argmax logits) under temperature T: sum_i p_i C[i, pred]."""
    p = probs(logits, T)
    pred = np.asarray(logits).argmax(1)
    return (p @ np.asarray(C, np.float64))[np.arange(len(pred)), pred]


def ood_scores(logits: np.ndarray) -> dict:
    """Softmax-family OOD scores of spec sec 4.6 (higher = more OOD)."""
    p = probs(logits)
    return {"MSP": 1.0 - p.max(1), "entropy": r_entropy(logits), "energy": -logsumexp(np.asarray(logits, np.float64), axis=1),
            "a(x)=pOR*pIR": p[:, 1] * p[:, 2]}


class TiedMahalanobis:
    """Class-conditional Mahalanobis with a shared Ledoit-Wolf covariance; score = min_c distance^2.
    Fit ONLY on the arrays passed to fit() (fold-training features)."""

    def fit(self, feats: np.ndarray, y: np.ndarray) -> "TiedMahalanobis":
        from sklearn.covariance import LedoitWolf
        feats = np.asarray(feats, np.float64)
        self.classes = np.unique(y)
        self.means = np.stack([feats[y == c].mean(0) for c in self.classes])
        centered = feats - self.means[np.searchsorted(self.classes, y)]
        self.prec = LedoitWolf().fit(centered).precision_
        self.n_fit = len(feats)
        return self

    def score(self, feats: np.ndarray) -> np.ndarray:
        feats = np.asarray(feats, np.float64)
        d = [np.einsum("ij,jk,ik->i", feats - m, self.prec, feats - m) for m in self.means]
        return np.min(d, axis=0)


# ---------------------------------------------------------------- losses
def cost_matrix(base: list, miss_cost: float = None) -> np.ndarray:
    """C[true, pred]; the sensitivity sweep changes only the miss entries (fault -> Healthy)."""
    C = np.array(base, np.float64)
    if miss_cost is not None:
        C[1:, 0] = miss_cost
    return C


def window_loss(y: np.ndarray, pred: np.ndarray, C: np.ndarray, kind: str) -> np.ndarray:
    """Per-window loss in [0, 1]: '01' = error indicator; 'cost' = C[y, pred] / C_max."""
    if kind == "01":
        return (pred != y).astype(np.float64)
    assert kind == "cost", kind
    return C[y, pred] / C.max()


# ---------------------------------------------------------------- thresholds and abstention
def abstain(r: np.ndarray, theta: float) -> np.ndarray:
    return np.asarray(r) >= theta


def budget_threshold(r_cal: np.ndarray, b: float) -> float:
    if b <= 0:
        return np.inf
    if b >= 1:
        return -np.inf
    return float(np.quantile(r_cal, 1.0 - b))


def selective_risk(loss: np.ndarray, abst: np.ndarray) -> float:
    """Loss averaged over ALL windows, abstained windows counting 0."""
    return float(np.mean(loss * ~abst))


def random_risk(loss: np.ndarray, b: float) -> float:
    """Expected selective risk of abstaining on a random share b."""
    return float((1.0 - b) * np.mean(loss))


def aurc(r: np.ndarray, loss: np.ndarray) -> float:
    """Area under the risk-coverage curve: accept the most certain windows first (lowest r)."""
    order = np.argsort(r, kind="stable")
    cum = np.cumsum(loss[order])
    return float(np.mean(cum / np.arange(1, len(r) + 1)))


def auroc(pos: np.ndarray, score: np.ndarray) -> float:
    """P(score of a positive > score of a negative), ties half (Mann-Whitney)."""
    pos = np.asarray(pos, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(score)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------------------------------------------------------------- machine-level CRC (spec sec 4.4)
def crc_bound(L: np.ndarray, n: int) -> np.ndarray:
    return n / (n + 1) * L + 1.0 / (n + 1)


def crc_curve(r_by_bearing: list, loss_by_bearing: list, thetas: np.ndarray) -> np.ndarray:
    """mean_c L_c(theta) for every theta, L_c(theta) = mean over c's windows of loss * 1[r < theta]."""
    out = np.zeros(len(thetas))
    for r, loss in zip(r_by_bearing, loss_by_bearing):
        order = np.argsort(r, kind="stable")
        rs, cum = np.asarray(r)[order], np.r_[0.0, np.cumsum(np.asarray(loss)[order])]
        out += cum[np.searchsorted(rs, thetas, side="left")] / len(r)
    return out / len(r_by_bearing)


def crc_threshold(r_by_bearing: list, loss_by_bearing: list, alpha: float) -> dict:
    """Largest theta (least abstention) with (n/(n+1)) mean_c L_c(theta) + 1/(n+1) <= alpha.
    Candidates: observed r values, +inf (abstain on none) and -inf (abstain on all)."""
    n = len(r_by_bearing)
    floor = 1.0 / (n + 1)
    if floor > alpha:
        return {"status": "INFEASIBLE", "theta": None, "floor": floor}
    cands = np.r_[-np.inf, np.unique(np.concatenate(r_by_bearing)), np.inf]
    ok = crc_bound(crc_curve(r_by_bearing, loss_by_bearing, cands), n) <= alpha + 1e-12
    theta = float(cands[np.flatnonzero(ok)[-1]])  # ok[0] is always True when floor <= alpha
    return {"status": "OK", "theta": theta, "floor": floor}


def crc_flag(heldout_abst: float, cal_abst, degenerate: float = 0.80, usable: float = 0.50) -> str:
    """DEGENERATE if pooled or any calibration-fold abstention >= `degenerate`; usable if pooled <= `usable`."""
    if heldout_abst >= degenerate or bool(np.any(np.asarray(cal_abst) >= degenerate)):
        return "DEGENERATE"
    return "usable" if heldout_abst <= usable else "costly"


def alpha_star(r_by_bearing: list, loss_by_bearing: list, theta: float) -> float:
    n = len(r_by_bearing)
    return float(crc_bound(crc_curve(r_by_bearing, loss_by_bearing, np.array([theta]))[0], n))


# ---------------------------------------------------------------- calibration
def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    z = np.asarray(logits, np.float64)

    def nll_t(log_t):
        return -log_softmax(z / np.exp(log_t), axis=1)[np.arange(len(y)), y].mean()

    return float(np.exp(minimize_scalar(nll_t, bounds=(-4.0, 4.0), method="bounded").x))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = p.max(1), p.argmax(1)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            total += sel.mean() * abs(np.mean(pred[sel] == y[sel]) - conf[sel].mean())
    return float(total)


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-300, None))))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(p.shape[1])[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def lac_sets(cal_logits, cal_y, logits, alpha: float) -> np.ndarray:
    """Boolean (n, 3) LAC prediction sets, nonconformity 1 - p_y at T = 1, q-hat from calibration windows."""
    cal = 1.0 - probs(cal_logits)[np.arange(len(cal_y)), cal_y]
    return (1.0 - probs(logits)) <= conformal_qhat(cal, alpha)


# ---------------------------------------------------------------- bootstrap and gate
def bearing_resamples(classes: np.ndarray, n_boot: int, seed: int = 0) -> np.ndarray:
    """(n_boot, n_bearings) bearing indices, resampled with replacement within each class (spec 4.1)."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(classes == c) for c in np.unique(classes)]
    return np.stack([np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(n_boot)])


def g2a_outcome(A: bool, B: bool, C: bool, D: bool, F: bool) -> str:
    """Exhaustive, mutually exclusive, evaluated top to bottom (pre-registered)."""
    if F:
        return "Failure"
    if A and B and C:
        return "Success" if D else "Partial"
    return "Not met"


def route(outcome: str) -> str:
    return {"Failure": "P-2", "Not met": "P-2", "Success": "UORED guarantee", "Partial": "UORED decisive"}[outcome]
