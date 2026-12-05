"""TFLite INT8 exporter (PHASE1_SPEC sec 13.3): layout parity, TFLM op set, ptq.py parity, C array. Synthetic, CPU."""
import numpy as np
import pytest
import torch

tf = pytest.importorskip("tensorflow")

from ml.src.calibration.ptq import Int8Edge  # noqa: E402
from ml.src.export import tflite_export as X  # noqa: E402
from ml.src.models.edge import build_model  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = build_model("E1-noRMS")
    with torch.no_grad():  # non-trivial BN statistics, so folding is exercised
        for bn in (x for x in m.modules() if isinstance(x, torch.nn.BatchNorm1d)):
            bn.running_mean.uniform_(-0.5, 0.5)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.2, 0.2)
    return m.eval()


@pytest.fixture(scope="module")
def S():
    rng = np.random.default_rng(0)
    s = rng.standard_normal((400, 2, 128)).astype(np.float32)
    s[:, :, 20:30] += 3.0 * (rng.random((400, 1, 1)) > 0.5)  # a class-like localized bump
    return np.clip(s, -6, 6).astype(np.float32)


def test_fp32_and_fp64_layout_parity(model, S):
    km = X.build_keras(model)
    with torch.no_grad():
        ref = model(torch.from_numpy(S)).numpy()
    assert np.abs(X.keras_logits(km, S, batch=200) - ref).max() < X.FP32_TOL
    m64 = build_model("E1-noRMS").eval()  # float64 removes round-off: any residual would be a layout bug
    m64.load_state_dict(model.state_dict())
    km64 = X.build_keras(m64.double(), dtype="float64")
    with torch.no_grad():
        ref64 = m64(torch.from_numpy(S).double()).numpy()
    out64 = km64(X.to_nhwc(S.astype(np.float64)), training=False).numpy()
    assert out64.dtype == np.float64 and np.abs(out64 - ref64).max() < 1e-10


def test_flatten_order_is_not_trivially_symmetric(model, S):
    """A head permuted with the wrong (c, w) order must break parity (guards the test above)."""
    km = X.build_keras(model)
    W, b = km.get_layer("logits").get_weights()
    km.get_layer("logits").set_weights([W.reshape(4, 64, 3).transpose(1, 0, 2).reshape(256, 3), b])
    with torch.no_grad():
        ref = model(torch.from_numpy(S)).numpy()
    assert np.abs(X.keras_logits(km, S, batch=200) - ref).max() > 1e-3


def test_int8_export_ops_parity_and_c_array(model, S, tmp_path):
    km = X.build_keras(model)
    tfl = X.convert_int8(km, S[:300])
    ops = X.op_names(tfl)
    assert set(ops) <= X.TFLM_OPS and ops.count("CONV_2D") == 4 and ops[-1] == "FULLY_CONNECTED"
    q = X.io_qparams(X.interpreter(tfl))
    ptq = Int8Edge(model).calibrate(torch.from_numpy(S[:300]))
    s_in, zp_in = ptq.qp[0]
    assert q["in_scale"] == pytest.approx(s_in, rel=1e-5) and q["in_zp"] == zp_in  # same min/max calibration
    lg_ptq, _ = ptq.forward(torch.from_numpy(S[300:]))
    with torch.no_grad():
        lg32 = model(torch.from_numpy(S[300:])).numpy()
    r = X.parity(lg32.argmax(1), lg32, X.tflite_int8(tfl, S[300:]), lg_ptq, q["out_scale"], q["out_zp"])
    assert r["frac_within_lsb"] >= 0.95 and r["max_lsb"] <= 3
    h, cc = tmp_path / "inc" / "m.h", tmp_path / "src" / "m.cc"
    X.write_c_array(tfl, h, cc, {"ckpt": "synthetic", "arm": "v2", "cfg_hash": "x", "fold": 0, "seed": 0,
                                 "ops": ops, **q})
    assert X.parse_c_array(cc) == tfl
    txt = h.read_text()
    assert "resolver.AddConv2D();" in txt and "resolver.AddFullyConnected();" in txt and "kEdgeInputZeroPoint" in txt
    assert "alignas(16)" in cc.read_text()
