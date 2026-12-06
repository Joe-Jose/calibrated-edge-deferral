"""IIS3DWB /2 decimation chain (spec sec 14.5): Python reference, Q15 design, host C++ bit-exactness. Synthetic data."""
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import firwin, freqz, resample_poly

from ml.src.dsp import decim

ROOT = Path(__file__).resolve().parents[2]
FW_MAIN = ROOT / "firmware" / "main"


def _rand_counts(n: int, seed: int = 0, peak: int = 8192) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / decim.FS_SENSOR
    x = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3)) for f in (97.0, 1210.0, 4420.0, 5900.0, 9100.0))
    x = x + rng.normal(0, 0.5, n)
    return np.round(x / np.abs(x).max() * peak).astype(np.int16)


def test_float_taps_are_scipys_resample_poly_1_2():
    x = np.random.default_rng(1).normal(size=1001)
    h = decim.halfband_taps()
    xp = np.pad(x, decim.DELAY)
    mine = np.convolve(xp, h, mode="valid")[::2]
    np.testing.assert_allclose(mine, resample_poly(x, 1, 2), atol=1e-12)


def test_q15_taps_halfband_structure_and_headroom():
    hq = decim.q15_taps()
    c = decim.DELAY
    assert len(hq) == decim.N_TAPS == 41 and np.array_equal(hq, hq[::-1])
    assert all(hq[c + k] == 0 for k in range(2, c + 1, 2))  # every second tap is exactly zero
    assert hq.sum() == 32772 and np.abs(hq).sum() * 32768 < 2**31


def test_stream_equals_one_shot_for_irregular_chunks():
    x = _rand_counts(3001, seed=2)
    ref = decim.decimate2_q15(x)
    assert len(ref) == (len(x) - 1 - decim.DELAY) // 2 + 1
    st, out, i = decim.Decim2Stream(), [], 0
    for n in [1, 7, 64, 333, 2, 1000, 5, 4096]:
        out.append(st.push(x[i : i + n]))
        i += n
    np.testing.assert_array_equal(np.concatenate(out), ref)
    st.reset()
    np.testing.assert_array_equal(st.push(x[:500]), ref[: len(decim.decimate2_q15(x[:500]))])


def test_q15_vs_float_snr_above_70_db():
    x = _rand_counts(40000, seed=3)
    yq = decim.decimate2_q15(x).astype(np.float64)
    yf = np.convolve(np.pad(x.astype(np.float64), (decim.DELAY, 0)), decim.halfband_taps(), mode="valid")[::2]
    err = yq - yf[: len(yq)]
    assert 10 * np.log10(np.sum(yf[: len(yq)] ** 2) / np.sum(err**2)) > 70


def test_deployed_response_tracks_training_chain_within_0p02_db():
    f = np.linspace(0, 6000, 601)
    _, ht = freqz(firwin(481, 1 / 24, window=("kaiser", 5.0)), worN=f, fs=320000)
    _, hs = freqz(firwin(241, 1 / 12, window=("kaiser", 5.0)), worN=f, fs=320000)
    _, h2 = freqz(decim.q15_taps() / 2**15, worN=f, fs=decim.FS_SENSOR)
    d_db = 20 * np.log10(np.abs(hs) * np.abs(h2) / np.abs(ht))
    assert np.max(np.abs(d_db)) < 0.02


def test_chains_are_time_aligned():
    t = np.arange(64000) / 64000.0
    vib = (np.sin(2 * np.pi * 1000.0 * t) + 0.3 * np.sin(2 * np.pi * 3700.0 * t)).astype(np.float32)
    a, b = decim.training_chain(vib), decim.deployed_chain_float(vib)
    assert len(a) == len(b)
    mid = slice(500, len(a) - 500)
    assert np.max(np.abs(a[mid] - b[mid])) < 5e-3  # 0.012 dB ripple difference on a 1.3-peak tone; 1-sample lag gives ~0.9
    assert np.max(np.abs(a[mid] - np.roll(b, 1)[mid])) > 0.5
    dq, scale = decim.deployed_chain_q15(vib)
    assert len(dq) == len(b) - decim.DELAY // 2  # no end padding in the streaming form
    assert np.max(np.abs(dq[500:12000] / scale - b[500:12000])) < 5e-3


def test_committed_config_header_matches_python_taps():
    txt = (FW_MAIN / "dsp_decim_config.h").read_text()
    body = re.search(r"kDecimTapsQ15\[kDecimTaps\] = \{([^}]*)\}", txt).group(1)
    taps = np.array([int(v) for v in body.replace("\n", " ").split(",") if v.strip()])
    np.testing.assert_array_equal(taps, decim.q15_taps())
    assert f"kDecimDelay = {decim.DELAY};" in txt and f"kDecimShift = {decim.Q_SHIFT};" in txt


HARNESS = r"""
#include <cstdio>
#include <vector>
#include "dsp_decim.h"
int main(int argc, char** argv) {  // in.bin (int16) -> out.bin (int32), pushed in irregular chunks
  FILE* f = std::fopen(argv[1], "rb"); std::vector<int16_t> x(1 << 20);
  const size_t n = std::fread(x.data(), 2, x.size(), f); std::fclose(f);
  std::vector<int32_t> y(n / 2 + 2); Decim2 d; size_t off = 0, got = 0; int c = 0;
  const int chunks[] = {1, 7, 64, 333, 1000, 2, 4096};
  while (off < n) { size_t k = chunks[c++ % 7]; if (k > n - off) k = n - off;
    got += d.push(x.data() + off, static_cast<int>(k), y.data() + got); off += k; }
  f = std::fopen(argv[2], "wb"); std::fwrite(y.data(), 4, got, f); std::fclose(f); return 0;
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="host g++ not available")
def test_cpp_decimator_bit_exact_on_host(tmp_path):
    (tmp_path / "harness.cc").write_text(HARNESS)
    exe = tmp_path / "harness.exe"
    subprocess.run(["g++", "-std=c++20", "-O2", f"-I{FW_MAIN}", str(tmp_path / "harness.cc"),
                    str(FW_MAIN / "dsp_decim.cc"), "-o", str(exe)], check=True, capture_output=True)
    x = np.concatenate([_rand_counts(30001, seed=4), np.array([32767, -32768] * 50, np.int16)])  # full-scale edge
    x.tofile(tmp_path / "in.bin")
    subprocess.run([str(exe), str(tmp_path / "in.bin"), str(tmp_path / "out.bin")], check=True)
    np.testing.assert_array_equal(np.fromfile(tmp_path / "out.bin", np.int32), decim.decimate2_q15(x))
