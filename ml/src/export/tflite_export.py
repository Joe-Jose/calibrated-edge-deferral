"""PyTorch EdgeSpecCNN (E1-noRMS) checkpoint -> full-integer INT8 TFLite FlatBuffer + C array for TFLite Micro.

Route (PHASE1_SPEC sec 13.3): native Keras rebuild in 2-D form, so the graph holds only TFLM core ops
(CONV_2D, MAX_POOL_2D, AVERAGE_POOL_2D, RESHAPE, FULLY_CONNECTED):
    input (1, 1, 128, 2) = (N, H=1, W=128 bins, C=[raw, env])
    Conv2D(1 x k, same) with BN folded + ReLU fused -> MaxPool2D(1 x 2) | AvgPool2D(1 x 4) -> Flatten -> Dense(3)
Order of checks: (1) FP32 Keras vs FP32 PyTorch, max |dlogit| < 1e-5 (layout proof) BEFORE conversion;
(2) TFLite INT8 (reference kernels) vs ptq.py Int8Edge on the fold's held-out OOF windows.
Representative dataset = the fold-training windows (the windows ptq.calibrate() uses). Train split only.

    python -m ml.src.export.tflite_export --arm v2 --ckpt runs/v2/E1-noRMS_f0_s0.pt
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # plain FP32 kernels for the parity check
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch
import torch.nn as nn

from ml.src.calibration.ptq import Int8Edge, fold_bn
from ml.src.models import data as D
from ml.src.models.edge import build_model
from ml.src.models.eval_machine_shift import confusion, macro_f1

TFLM_OPS = {"CONV_2D", "MAX_POOL_2D", "AVERAGE_POOL_2D", "RESHAPE", "FULLY_CONNECTED"}
FP32_TOL = 1e-5
ACCEPT = {"argmax_agree": 0.99, "lsb": 2, "lsb_frac": 0.99, "dmf1": 0.005}  # spec sec 13.3


def tf():
    import tensorflow
    return tensorflow


# ---------------------------------------------------------------- Keras rebuild
def build_keras(model: nn.Module, dtype: str = "float32"):
    """Keras 2-D twin of an E1-noRMS EdgeNet (eval mode), BN folded into the convs, batch fixed to 1.
    dtype="float64" (with model.double()) removes round-off from the layout check."""
    T = tf()
    L = T.keras.layers
    mods = list(model.backbone)
    assert not model.use_rms, "export is defined for E1-noRMS (no scalar input)"
    n_bins, c_in = 128, mods[0].in_channels
    x = inp = T.keras.Input(shape=(1, n_bins, c_in), batch_size=1, name="S", dtype=dtype)
    weights = []
    for i in range(0, len(mods), 4):
        conv, bn, relu, pool = mods[i : i + 4]
        assert isinstance(conv, nn.Conv1d) and isinstance(bn, nn.BatchNorm1d) and isinstance(relu, nn.ReLU)
        k = conv.kernel_size[0]
        assert k % 2 == 1 and conv.padding[0] == k // 2 and conv.stride[0] == 1, "only odd-k 'same' convs"
        w, b = fold_bn(conv, bn)  # (out, in, k), (out,)
        layer = L.Conv2D(conv.out_channels, (1, k), padding="same", activation="relu", name=f"conv{i // 4}",
                         dtype=dtype)
        x = layer(x)
        weights.append((layer, [w.permute(2, 1, 0).unsqueeze(0).numpy(), b.numpy()]))  # (1, k, in, out)
        if isinstance(pool, nn.MaxPool1d):
            x = L.MaxPooling2D((1, pool.kernel_size), name=f"maxpool{i // 4}", dtype=dtype)(x)
        elif isinstance(pool, nn.AvgPool1d):
            x = L.AveragePooling2D((1, pool.kernel_size[0]), name=f"avgpool{i // 4}", dtype=dtype)(x)
        else:
            raise ValueError(f"unsupported pool {type(pool).__name__}")
    _, h, wd, c = x.shape
    x = L.Flatten(name="flatten", dtype=dtype)(x)  # Keras order (w, c); PyTorch flattens (c, w)
    head = L.Dense(model.head.out_features, name="logits", dtype=dtype)
    out = head(x)
    km = T.keras.Model(inp, out, name="edge_spec_cnn")
    for layer, wts in weights:
        layer.set_weights(wts)
    W = model.head.weight.detach().numpy().reshape(-1, c, wd)          # (3, c, w) in PyTorch order
    head.set_weights([W.transpose(2, 1, 0).reshape(wd * c, -1), model.head.bias.detach().numpy()])
    return km


def to_nhwc(S: np.ndarray) -> np.ndarray:
    """(N, 2, 128) PyTorch layout -> (N, 1, 128, 2)."""
    return np.ascontiguousarray(S.transpose(0, 2, 1)[:, None])


def keras_logits(km, S: np.ndarray, batch: int = 1) -> np.ndarray:
    x = to_nhwc(S.astype(np.float32))
    return np.concatenate([km(x[i : i + batch], training=False).numpy() for i in range(0, len(x), batch)])


# ---------------------------------------------------------------- conversion + inference
def convert_int8(km, S_rep: np.ndarray) -> bytes:
    T = tf()
    x_rep = to_nhwc(S_rep.astype(np.float32))

    def rep():
        for i in range(len(x_rep)):
            yield [x_rep[i : i + 1]]

    conv = T.lite.TFLiteConverter.from_keras_model(km)  # freezes the weights (a raw concrete fn keeps READ_VARIABLE)
    conv.optimizations = [T.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [T.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = T.int8
    conv.inference_output_type = T.int8
    return conv.convert()


def interpreter(tfl: bytes):
    T = tf()
    it = T.lite.Interpreter(model_content=tfl,
                            experimental_op_resolver_type=T.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    return it


def io_qparams(it) -> dict:
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    assert i["dtype"] == np.int8 and o["dtype"] == np.int8, "expected int8 in/out"
    return {"in_scale": float(i["quantization"][0]), "in_zp": int(i["quantization"][1]),
            "out_scale": float(o["quantization"][0]), "out_zp": int(o["quantization"][1]),
            "in_shape": [int(v) for v in i["shape"]], "out_shape": [int(v) for v in o["shape"]]}


def tflite_int8(tfl: bytes, S: np.ndarray) -> np.ndarray:
    """Raw int8 logits (N, 3), input quantized exactly as the device must: round(x / s) + zp, clip."""
    it = interpreter(tfl)
    q = io_qparams(it)
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    x = to_nhwc(S.astype(np.float32))
    xq = np.clip(np.round(x / q["in_scale"]) + q["in_zp"], -128, 127).astype(np.int8)
    out = np.empty((len(x), q["out_shape"][-1]), np.int8)
    for n in range(len(x)):
        it.set_tensor(i, xq[n : n + 1])
        it.invoke()
        out[n] = it.get_tensor(o)[0]
    return out


def op_names(tfl: bytes) -> list:
    return [d["op_name"] for d in interpreter(tfl)._get_ops_details()]


# ---------------------------------------------------------------- C array
def write_c_array(tfl: bytes, h_path: Path, cc_path: Path, meta: dict, name: str = "g_edge_model_data") -> None:
    ops = sorted(set(meta["ops"]))
    resolver = "\n".join(f"//   resolver.Add{''.join(p.capitalize() for p in o.split('_')).replace('2d', '2D')}();"
                         for o in ops)
    h = f"""// Generated by ml/src/export/tflite_export.py -- do not edit.
// Source: {meta['ckpt']} (arm {meta['arm']}, cfg_hash {meta['cfg_hash']}, fold {meta['fold']}, seed {meta['seed']})
// Full-integer INT8 TFLite FlatBuffer, {len(tfl)} bytes. Input S (1, 1, 128, 2) int8 = [log raw | log env] per bin,
// NHWC: element (w, c) at offset 2 * w + c. Output: int8 logits [Healthy, Outer_Race, Inner_Race].
// Op resolver (MicroMutableOpResolver<{len(ops)}>):
{resolver}
#pragma once
#include <cstdint>

extern const unsigned char {name}[];
extern const unsigned int {name}_len;

constexpr float kEdgeInputScale = {meta['in_scale']!r}f;
constexpr int32_t kEdgeInputZeroPoint = {meta['in_zp']};
constexpr float kEdgeOutputScale = {meta['out_scale']!r}f;
constexpr int32_t kEdgeOutputZeroPoint = {meta['out_zp']};
constexpr int kEdgeSpecBins = 128;
constexpr int kEdgeSpecChannels = 2;
constexpr int kEdgeNumClasses = 3;
"""
    body = ",\n".join("  " + ", ".join(f"0x{b:02x}" for b in tfl[i : i + 16]) for i in range(0, len(tfl), 16))
    cc = f"""// Generated by ml/src/export/tflite_export.py -- do not edit.
#include "edge_model_data.h"

alignas(16) const unsigned char {name}[] = {{
{body}
}};
const unsigned int {name}_len = {len(tfl)};
"""
    h_path.parent.mkdir(parents=True, exist_ok=True)
    cc_path.parent.mkdir(parents=True, exist_ok=True)
    h_path.write_text(h, newline="\n")
    cc_path.write_text(cc, newline="\n")


def parse_c_array(cc_path: Path) -> bytes:
    txt = cc_path.read_text()
    body = txt[txt.index("{") + 1 : txt.index("};")]
    return bytes(int(t, 16) for t in body.replace("\n", " ").split(",") if t.strip())


# ---------------------------------------------------------------- parity
def parity(y, lg_fp32, q_tfl, lg_ptq, out_scale, out_zp) -> dict:
    """TFLite INT8 vs ptq.py sim (both on the TFLite output grid), and both vs FP32."""
    q_ptq = np.clip(np.round(lg_ptq / out_scale) + out_zp, -128, 127)
    lsb = np.abs(q_tfl.astype(np.int64) - q_ptq.astype(np.int64)).max(1)
    p_t, p_s, p_f = q_tfl.argmax(1), lg_ptq.argmax(1), lg_fp32.argmax(1)
    mf1 = lambda p: macro_f1(confusion(y, p))
    r = {"n": int(len(y)), "argmax_agree_tfl_ptq": float(np.mean(p_t == p_s)),
         "argmax_agree_tfl_fp32": float(np.mean(p_t == p_f)), "argmax_agree_ptq_fp32": float(np.mean(p_s == p_f)),
         "max_lsb": int(lsb.max()), "frac_within_lsb": float(np.mean(lsb <= ACCEPT["lsb"])),
         "lsb_hist": {str(k): int(np.sum(lsb == k)) for k in range(int(lsb.max()) + 1)},
         "mf1_fp32": mf1(p_f), "mf1_ptq": mf1(p_s), "mf1_tflite": mf1(p_t)}
    r["dmf1_tfl_ptq"] = r["mf1_tflite"] - r["mf1_ptq"]
    r["pass"] = {"argmax": r["argmax_agree_tfl_ptq"] >= ACCEPT["argmax_agree"],
                 "lsb": r["frac_within_lsb"] >= ACCEPT["lsb_frac"],
                 "dmf1": abs(r["dmf1_tfl_ptq"]) <= ACCEPT["dmf1"]}
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="v2", choices=list(D.ARMS))
    ap.add_argument("--ckpt", default="runs/v2/E1-noRMS_f0_s0.pt")
    ap.add_argument("--tflite", default="firmware/models/edge_v2_f0s0.tflite")
    ap.add_argument("--header", default="firmware/include/edge_model_data.h")
    ap.add_argument("--source", default="firmware/src/edge_model_data.cc")
    ap.add_argument("--json", default="runs/export_tflite.json")
    args = ap.parse_args(argv)
    T = tf()
    root = D.ROOT
    ck = torch.load(root / args.ckpt, map_location="cpu")
    assert ck["model"] == "E1-noRMS", f"export is defined for E1-noRMS, got {ck['model']}"
    fold, seed = int(ck["fold"]), int(ck["seed"])
    model = build_model(ck["model"]).eval()
    model.load_state_dict(ck["state_dict"])

    cfg = D.load_cfg()
    data = D.load_features("train", arm=args.arm)  # features only; train split
    folds = D.frozen_folds(cfg)
    tr_mask, va_mask = D.build_folds(data["y"], data["bearing"], folds)[fold]
    tr, va = np.flatnonzero(tr_mask), D.nonoverlap_indices(data["meta"], va_mask)
    S_tr, S_va, y_va = data["S"][tr], data["S"][va], data["y"][va]
    cfg_hash = D.expected_cfg_hash(args.arm, D.data_dir(args.arm))
    print(f"ckpt {args.ckpt} | arm {args.arm} cfg_hash {cfg_hash} | fold {fold} seed {seed} | "
          f"rep windows {len(S_tr)} (fold-train) | parity windows {len(S_va)} (fold {fold} OOF {folds[fold]}) | "
          f"tf {T.__version__} torch {torch.__version__}")

    # (1) FP32 layout proof, before any quantization
    with torch.no_grad():
        lg_fp32 = model(torch.from_numpy(S_va)).numpy()
    km = build_keras(model)
    lg_k = keras_logits(km, S_va, batch=256)
    d32 = float(np.abs(lg_k - lg_fp32).max())
    print(f"[1] FP32 Keras vs PyTorch: max |dlogit| = {d32:.3e} over {len(S_va)} windows "
          f"(max |logit| {np.abs(lg_fp32).max():.2f}) -> {'PASS' if d32 < FP32_TOL else 'FAIL'} (< {FP32_TOL:g})")
    assert d32 < FP32_TOL, "FP32 parity failed: layout bug; no INT8 conversion"
    m64 = build_model(ck["model"]).eval()
    m64.load_state_dict(ck["state_dict"])
    with torch.no_grad():
        ref64 = m64.double()(torch.from_numpy(S_va).double()).numpy()
    d64 = float(np.abs(build_keras(m64, "float64")(to_nhwc(S_va.astype(np.float64)), training=False).numpy() - ref64).max())
    print(f"    FP64 Keras vs PyTorch (round-off removed): max |dlogit| = {d64:.3e}")

    # (2) INT8
    ptq = Int8Edge(model).calibrate(torch.from_numpy(S_tr))
    lg_ptq, _ = ptq.forward(torch.from_numpy(S_va))
    tfl = convert_int8(km, S_tr)
    it = interpreter(tfl)
    q = io_qparams(it)
    ops = op_names(tfl)
    q_tfl = tflite_int8(tfl, S_va)
    r = parity(y_va, lg_fp32, q_tfl, lg_ptq, q["out_scale"], q["out_zp"])
    s_ptq_in, zp_ptq_in = ptq.qp[0]
    s_ptq_out, zp_ptq_out = ptq.qp[-1]
    print(f"[2] FlatBuffer {len(tfl)} bytes | ops (execution order) {ops} | unique {sorted(set(ops))}")
    print(f"    input  q: TFLite scale {q['in_scale']:.6g} zp {q['in_zp']} | ptq.py scale {s_ptq_in:.6g} zp {zp_ptq_in}")
    print(f"    output q: TFLite scale {q['out_scale']:.6g} zp {q['out_zp']} | ptq.py scale {s_ptq_out:.6g} zp {zp_ptq_out}")
    print(f"    TFLite INT8 vs ptq.py: argmax agreement {r['argmax_agree_tfl_ptq']:.4f} (>= {ACCEPT['argmax_agree']}) | "
          f"|dq| <= {ACCEPT['lsb']} LSB on {r['frac_within_lsb']:.4f} (>= {ACCEPT['lsb_frac']}), max {r['max_lsb']} LSB, "
          f"hist {r['lsb_hist']}")
    print(f"    MF1 fold {fold} OOF: FP32 {r['mf1_fp32']:.4f} | ptq.py {r['mf1_ptq']:.4f} | TFLite {r['mf1_tflite']:.4f} "
          f"| dMF1 TFLite-ptq {r['dmf1_tfl_ptq']:+.4f} (|.| <= {ACCEPT['dmf1']})")
    print(f"    argmax agreement vs FP32: TFLite {r['argmax_agree_tfl_fp32']:.4f} | ptq.py {r['argmax_agree_ptq_fp32']:.4f}")
    off = sorted(set(ops) - TFLM_OPS)
    print(f"    TFLM op check: {'PASS' if not off else 'FAIL ' + str(off)} | parity "
          + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in r["pass"].items()))

    meta = {"ckpt": args.ckpt, "arm": args.arm, "cfg_hash": cfg_hash, "fold": fold, "seed": seed, "ops": ops, **q}
    tfl_path = root / args.tflite
    tfl_path.parent.mkdir(parents=True, exist_ok=True)
    tfl_path.write_bytes(tfl)
    write_c_array(tfl, root / args.header, root / args.source, meta)
    assert parse_c_array(root / args.source) == tfl, "C array does not round-trip"
    with open(root / args.json, "w") as f:
        json.dump({**meta, "bytes": len(tfl), "fp32_max_abs_dlogit": d32, "fp64_max_abs_dlogit": d64, "parity": r,
                   "ptq_in": [s_ptq_in, zp_ptq_in], "ptq_out": [s_ptq_out, zp_ptq_out]}, f, indent=2)
    print(f"wrote {args.tflite}, {args.header}, {args.source} (round-trip OK), {args.json}")
    return r


if __name__ == "__main__":
    main()
