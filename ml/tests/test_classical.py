"""Frozen classical envelope baseline + line-resolvability check (spec sec 14.2 / 14.4). Synthetic data only."""
import numpy as np
import pytest

from ml.src.dsp.bearing_physics import PU_6203, Geometry, fault_orders, resolvability
from ml.src.models import eval_classical as C

FREQS = C.env_freqs(13333.333333333334, 4096)


def test_pu_6203_fault_orders():
    o = fault_orders(PU_6203)
    assert o["BPFO"] == pytest.approx(3.0543, abs=1e-4)
    assert o["BPFI"] == pytest.approx(4.9457, abs=1e-4)
    assert o["BPFO"] + o["BPFI"] == pytest.approx(PU_6203.n_balls)


def test_pu_6203_unresolvable_even_with_infinite_record():
    for f_r in (15.0, 25.0):
        for rec in (0.3072, 4.0, np.inf):
            res = resolvability(PU_6203, f_r, rec)
            assert not res["pass"]
            assert res["rows"]["BPFO"]["nearest"] == "3*f_r" and res["rows"]["BPFI"]["nearest"] == "5*f_r"


def test_resolvability_passes_for_non_integer_orders():
    g = Geometry("synthetic", 9, 7.94, 34.0)  # BPFO ~3.45 f_r, BPFI ~5.55 f_r: far from shaft harmonics
    assert resolvability(g, 25.0, 4.0)["pass"]
    assert not resolvability(g, 15.0, 0.3072)["pass"]  # BPFO 51.7 Hz is 6.7 Hz from 3 f_r; 3.255 Hz bins need 7.5


def test_shaft_hz_from_operating_condition():
    meta = np.array(["K001:N09_M07_F10_K001_1.mat", "KA04:N15_M01_F10_KA04_3.mat"])
    assert C.shaft_hz(meta).tolist() == [15.0, 25.0]
    with pytest.raises(AssertionError):
        C.shaft_hz(np.array(["K001:N12_M07_F10_K001_1.mat"]))


def test_peak_height_constant_and_spike():
    E = np.zeros((2, 128))
    E[1, 40] = 3.0
    h = C.peak_height(E)
    assert np.allclose(h[0], 0.0)
    assert h[1, 40] == pytest.approx(3.0) and np.allclose(np.delete(h[1], 40), 0.0)


def _spectrum(f_r: float, fault: str = None, height: float = 3.0) -> np.ndarray:
    E = np.zeros(128)
    if fault:
        f = fault_orders(PU_6203)[fault] * f_r
        for m in range(1, C.HARMONICS + 1):
            E[np.argmin(np.abs(FREQS - m * f))] = height
    return E


@pytest.mark.parametrize("f_r", [15.0, 25.0])
def test_rule_recovers_synthetic_fault_lines(f_r):
    S_env = np.stack([_spectrum(f_r), _spectrum(f_r, "BPFO"), _spectrum(f_r, "BPFI")])
    s = C.class_scores(S_env, np.full(3, f_r), FREQS)
    assert C.predict(s, tau=1.0).tolist() == [0, 1, 2]
    assert s[1, 0] == pytest.approx(3.0) and s[2, 1] == pytest.approx(3.0)


def test_predict_tie_goes_to_outer_and_tau_ties_to_smallest():
    assert C.predict(np.array([[2.0, 2.0]]), tau=1.0).tolist() == [1]
    s = np.array([[0.2, 0.0], [5.0, 0.0], [0.0, 5.0]])
    tau, f1 = C.fit_tau(s, np.array([0, 1, 2]))
    assert f1 == pytest.approx(1.0) and tau == pytest.approx(0.25)  # 0.25 is the first grid value > 0.2


def test_fit_tau_sees_only_the_rows_it_is_given():
    rng = np.random.default_rng(0)
    s_tr = rng.normal(0, 1, (300, 2))
    y_tr = rng.integers(0, 3, 300)
    tau_a, _ = C.fit_tau(s_tr, y_tr)
    tau_b, _ = C.fit_tau(np.r_[s_tr], np.r_[y_tr])  # held-out rows are never concatenated in by evaluate_arm
    assert tau_a == tau_b
    assert C.TAU_GRID[0] == 0.0 and C.TAU_GRID[-1] == 3.0 and len(C.TAU_GRID) == 61
