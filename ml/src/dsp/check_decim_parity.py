"""Decimation-chain parity (PHASE1_SPEC sec 14.5, acceptance 1-2): training chain T vs the deployed IIS3DWB
chain (26.667 kHz -> /2 half-band) on the 3,126 fold-0 OOF windows, through the V2 DSP and the deployed fold-0
INT8 TFLite model. Reads only the fold-0 held-out TRAIN bearings' .mat files (K001, KA04, KI16).

    python -m ml.src.dsp.check_decim_parity > runs/decim_parity.log
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
from tqdm import tqdm

from ml.src.data.build_paderborn import extract_channels_from_mat
from ml.src.dsp import decim
from ml.src.dsp.features import DSPFeatureExtractor, apply_profile
from ml.src.export.tflite_export import interpreter, io_qparams, parse_c_array, tflite_int8, to_nhwc
from ml.src.models import data as D
from ml.src.models.eval_machine_shift import confusion, macro_f1

ARM, FOLD = "v2", 0
TOL_ARGMAX, TOL_DMF1 = 0.99, 0.005  # acceptance 1 (fixed in sec 14.5 before running)
TOL_REPRO = 1e-5                     # acceptance 2
VARIANTS = ("T", "DF", "DQ", "DQL")


def oof_windows(cfg: dict) -> tuple:
    """Fold-0 OOF rows (non-overlapping) of the V2 train features, checked against the Edge's OOF set."""
    data = D.load_features("train", arm=ARM)
    folds = D.frozen_folds(cfg)
    assert folds[FOLD] == ["K001", "KA04", "KI16"], folds[FOLD]
    train_bearings = {b for bs in cfg["splits"]["train"].values() for b in bs}
    assert set(folds[FOLD]) <= train_bearings
    _, va = D.build_folds(data["y"], data["bearing"], folds)[FOLD]
    oof = D.nonoverlap_indices(data["meta"], va)
    ref = np.load(D.ROOT / "runs" / "v2" / f"E1-noRMS_f{FOLD}_s0.npz")["meta"]
    assert np.array_equal(data["meta"][oof], ref), "OOF windows differ from the Edge run's"
    starts = {m: s for s, _ in D.file_runs(data["meta"]) for m in [data["meta"][s]]}
    pos = np.array([i - starts[data["meta"][i]] for i in oof])  # window index inside its file (train stride)
    return data, oof, pos


def main():
    cfg = D.load_cfg()
    pcfg = apply_profile(cfg, D.ARMS[ARM]["profile"])
    win, stride = int(pcfg["dataset"]["win_len"]), int(pcfg["dataset"]["train_stride"])
    raw_dir = D.ROOT / cfg["dataset"]["raw_dir"]
    data, oof, pos = oof_windows(cfg)
    ex = DSPFeatureExtractor(pcfg)
    meta, y = data["meta"][oof], data["y"][oof]

    S = {v: np.empty((len(oof), 2, 128), np.float32) for v in VARIANTS}
    snr_db, files = [], list(dict.fromkeys(meta))
    for m in tqdm(files, desc="files", file=sys.stderr):
        bearing, fname = m.split(":")
        assert bearing in ("K001", "KA04", "KI16")
        vib, _ = extract_channels_from_mat(str(raw_dir / bearing / fname))
        streams = {"T": decim.training_chain(vib), "DF": decim.deployed_chain_float(vib)}
        dq, scale = decim.deployed_chain_q15(vib)
        streams["DQ"] = dq.astype(np.float32)  # what the device feeds the DSP (gain-invariant: no rescale)
        streams["DQL"] = decim.deployed_chain_q15(vib, lpf1=True)[0].astype(np.float32)
        rows = np.flatnonzero(meta == m)
        for r in rows:
            a = pos[r] * stride
            for v in VARIANTS:
                seg = streams[v][a : a + win]
                assert len(seg) == win, f"{m}: window {pos[r]} runs past the {v} stream"
                S[v][r] = ex.extract_one(np.stack([seg, np.zeros(win, np.float32)]))[1]
            df = streams["DF"][a : a + win].astype(np.float64)
            err = dq[a : a + win] / scale - df
            snr_db.append(10 * np.log10(np.sum(df**2) / max(np.sum(err**2), 1e-30)))

    repro = float(np.max(np.abs(S["T"] - data["S"][oof])))
    tfl = parse_c_array(D.ROOT / "firmware" / "src" / "edge_model_data.cc")
    q = io_qparams(interpreter(tfl))
    qin = {v: np.clip(np.round(to_nhwc(S[v]) / np.float32(q["in_scale"])) + q["in_zp"], -128, 127).astype(np.int8)
           for v in VARIANTS}
    lg = {v: tflite_int8(tfl, S[v]) for v in VARIANTS}
    mf1 = {v: macro_f1(confusion(y, lg[v].argmax(1))) for v in VARIANTS}

    print(f"=== Decimation-chain parity (spec sec 14.5) | arm {ARM} fold-{FOLD} OOF: {len(oof)} windows from "
          f"{len(files)} .mat files (K001, KA04, KI16) | deployed INT8 TFLite (reference kernels) ===")
    print(f"T = resample_poly(5,24); DF = resample_poly(5,12) -> /2 half-band ({decim.N_TAPS} taps, Kaiser 5); "
          f"DQ = DF with int16 counts (peak {decim.COUNTS_PEAK}) + Q15 FIR; DQL = DQ after an assumed 2nd-order "
          f"{decim.LPF1_HZ:.0f} Hz LPF1 (sensitivity)")
    print(f"[2] T recomputed from .mat vs stored V2 S: max |dS| {repro:.3e} (tol {TOL_REPRO:.0e}) "
          f"{'PASS' if repro < TOL_REPRO else 'FAIL'}")
    print(f"Q15 fixed-point vs float /2 output (time domain, per window): SNR median {np.median(snr_db):.1f} dB, "
          f"min {np.min(snr_db):.1f} dB")
    print(f"{'chain':5s} {'max|dS|':>9s} {'p99|dS|':>9s} {'raw ch':>9s} {'env ch':>9s} {'int8in same':>12s} "
          f"{'logit LSB 0/1/2/>2':>22s} {'argmax=T':>9s} {'MF1':>7s} {'dMF1':>8s}")
    out = {"windows": int(len(oof)), "repro_max_dS": repro, "snr_db_median": float(np.median(snr_db)),
           "snr_db_min": float(np.min(snr_db)), "chains": {}}
    for v in VARIANTS:
        d = np.abs(S[v] - S["T"])
        lsb = np.abs(lg[v].astype(int) - lg["T"].astype(int)).max(1)
        hist = [int((lsb == 0).sum()), int((lsb == 1).sum()), int((lsb == 2).sum()), int((lsb > 2).sum())]
        same = float(np.mean(qin[v] == qin["T"]))
        agree = float(np.mean(lg[v].argmax(1) == lg["T"].argmax(1)))
        print(f"{v:5s} {d.max():9.3e} {np.percentile(d, 99):9.3e} {d[:, 0].max():9.3e} {d[:, 1].max():9.3e} "
              f"{same:12.4f} {'/'.join(map(str, hist)):>22s} {agree:9.4f} {mf1[v]:7.4f} {mf1[v] - mf1['T']:+8.4f}")
        out["chains"][v] = {"max_dS": float(d.max()), "p99_dS": float(np.percentile(d, 99)),
                            "max_dS_raw": float(d[:, 0].max()), "max_dS_env": float(d[:, 1].max()),
                            "int8_in_identical": same, "logit_lsb_hist_0_1_2_gt2": hist, "argmax_agree_T": agree,
                            "mf1": mf1[v], "dmf1_vs_T": mf1[v] - mf1["T"]}
    dq = out["chains"]["DQ"]
    ok = dq["argmax_agree_T"] >= TOL_ARGMAX and abs(dq["dmf1_vs_T"]) <= TOL_DMF1 and repro < TOL_REPRO
    out["verdict"] = "PASS" if ok else "FAIL"
    print(f"[1] DQ vs T: argmax agreement {dq['argmax_agree_T']:.4f} (tol >= {TOL_ARGMAX}), |dMF1| "
          f"{abs(dq['dmf1_vs_T']):.4f} (tol <= {TOL_DMF1}) -> CHAIN PARITY {out['verdict']}")
    with open(D.ROOT / "runs" / "decim_parity.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Written runs/decim_parity.json")


if __name__ == "__main__":
    main()
