import numpy as np
import pytest

from sentinel.dsp.vtach import is_stationary, mv_to_amps, vtach_frame
from sentinel.rig import frame as fr
from sentinel.rig.synth import SynthNode


def acs_amps(node: SynthNode, seconds: float) -> np.ndarray:
    out = []
    for b in node.frames_until(seconds):
        for f, _ in fr.FrameParser().feed(b):
            if f.channel == fr.CH_ACS712:
                out.append(f.samples()[:, 0])
    return mv_to_amps(np.concatenate(out))


@pytest.mark.parametrize("rpm", [1800.0, 3000.0, 4500.0, 6000.0])
def test_vtach_tracks_synthetic_six_step(rpm):
    i = acs_amps(SynthNode(rpm=rpm, seed=int(rpm)), 1.0)
    errs = []
    for k in range(4):
        v = vtach_frame(i[k * 2048:(k + 1) * 2048], 10000.0)
        assert v.valid, v
        errs.append(abs(v.rpm - rpm) / rpm)
    assert max(errs) < 0.005  # synthetic sanity only; C1 is measured against the IR tach on rig data


def test_vtach_invalid_when_motor_off_or_noise():
    rng = np.random.default_rng(0)
    off = vtach_frame(0.005 * rng.standard_normal(2048), 10000.0)  # below I_off
    assert not off.valid
    noise = vtach_frame(0.5 * rng.standard_normal(2048), 10000.0)  # strong but no line
    assert not noise.valid and noise.c_db < 12


def test_stationarity():
    assert is_stationary([3000, 3010, 2995])
    assert not is_stationary([3000, 3100])
