"""Hardware bring-up and calibration for the recording-mode node (firmware build_stream).

    python -m sentinel.calibrate --port COM7                # board still, motor OFF
    python -m sentinel.calibrate --port COM7 --only adxl    # one sensor only: adxl | acs712 | inmp441
    python -m sentinel.calibrate --synth                    # dry run on the synthetic node

One capture of --seconds (default 5) of device time, after a short warm-up:
- ADXL345: SPI link (status init, 0 seq gaps, 0 FIFO overruns), measured fs ~3200 Hz, ~1 g gravity on Z,
  per-axis RMS noise floor.
- ACS712: motor-off zero offset (mV at the ADC pin and sensor-side) and noise floor; saved to
  data/rig/cal_acs712.json only if every ACS712 check passes (or --force), whatever the other sensors do.
  record.py / viewer.py load it.
- INMP441: I2S link (status init, 0 seq gaps, 0 overruns), measured fs ~16 kHz, a signal that varies (constant =
  unwired SD, L/R or slot fault; all zero is the usual unwired case) and is not clipped at int16 full scale.

Limits are in sentinel.yaml `bringup:`. Exit code 0 iff every check that ran passed.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime, timezone

import numpy as np

from sentinel import config
from sentinel.rig import cal as calmod
from sentinel.rig import frame as fr
from sentinel.rig import sources


class CaptureError(RuntimeError):
    pass


def capture(chunks, seconds: float, warmup_s: float, timeout_s: float = 30.0) -> dict:
    """Collect frames by device time: skip warmup_s after the first sample frame, keep `seconds`, then stop
    once every channel seen has streamed past the window end."""
    parser = fr.FrameParser()
    frames: dict[int, list[fr.Frame]] = {}
    latest: dict[int, float] = {}  # device time (us) each channel has reached
    status, start, end = None, None, None
    t_wall = time.monotonic()
    for chunk in chunks:
        for f, _ in parser.feed(chunk):
            if f.channel == fr.CH_STATUS:
                status = f.status()
                continue
            f_end = f.t0_us + f.n * 1e6 / f.fs
            latest[f.channel] = f_end
            if start is None:
                start = f.t0_us + warmup_s * 1e6
                end = start + seconds * 1e6
            if f.t0_us >= start and f_end <= end:
                frames.setdefault(f.channel, []).append(f)
        if end is not None and all(t >= end for t in latest.values()):
            break
        if time.monotonic() - t_wall > timeout_s + seconds + warmup_s:
            if start is None:
                raise CaptureError("no SNR1 sample frames: is build_stream flashed and the native USB port selected?")
            break
    return {"frames": frames, "status": status, "parser": vars(parser.stats)}


def _track(frames: list[fr.Frame]) -> dict:
    t = fr.ChannelTrack()
    for f in frames:
        t.add(f)
    return t.summary()


def _init_ok(status: dict | None, name: str) -> tuple[bool, str]:
    if status is None:
        return True, "no STATUS frame yet"
    init = status.get("ch", {}).get(name, {}).get("init", "?")
    return init == "ESP_OK", f"init {init}"


def _link_checks(frames, status, name, fs_nom, b) -> tuple[list, dict]:
    tr = _track(frames)
    ok_init, init_msg = _init_ok(status, name)
    fs = tr.get("fs_measured", 0.0)
    checks = [
        ("link", ok_init and tr["frames"] > 0 and tr["seq_gaps"] == 0 and tr["gap_flags"] == 0
         and tr["reboots"] == 0,
         f"{init_msg}, {tr['frames']} frames, seq gaps {tr['seq_gaps']}, device overruns {tr['gap_flags']}, "
         f"reboots {tr['reboots']}"),
        ("fs", abs(fs / fs_nom - 1) <= b["fs_tol"], f"{fs:.1f} Hz measured (nominal {fs_nom:g}, tol {b['fs_tol']:.0%})"),
    ]
    return checks, tr


def check_adxl(frames: list[fr.Frame], status: dict | None, cfg: dict | None = None) -> dict:
    cfg = cfg or config.load()
    b, g = cfg["bringup"], cfg["adxl345"]["g_per_lsb"]
    checks, tr = _link_checks(frames, status, "adxl345", cfg["adxl345"]["fs_hz"], b)
    res = {"checks": checks, "track": tr}
    if not frames:
        return res
    x = np.concatenate([f.samples() for f in frames]).astype(np.float64) * g
    mean = x.mean(axis=0)
    mag = float(np.linalg.norm(mean))
    tilt = math.degrees(math.acos(min(1.0, abs(mean[2]) / mag))) if mag > 0 else 90.0
    noise_mg = x.std(axis=0) * 1000
    checks += [
        ("gravity", b["adxl_g_min"] <= mag <= b["adxl_g_max"] and tilt <= b["adxl_tilt_max_deg"],
         f"mean [{mean[0]:+.3f} {mean[1]:+.3f} {mean[2]:+.3f}] g, |g| {mag:.3f}, tilt from Z {tilt:.1f} deg"),
        ("noise", bool((noise_mg <= b["adxl_noise_max_mg"]).all()),
         f"RMS x {noise_mg[0]:.1f} / y {noise_mg[1]:.1f} / z {noise_mg[2]:.1f} mg (max {b['adxl_noise_max_mg']:g})"),
    ]
    res.update(mean_g=mean.tolist(), g_mag=mag, tilt_deg=tilt, noise_mg_rms=noise_mg.tolist(), n=len(x))
    return res


def check_acs712(frames: list[fr.Frame], status: dict | None, cfg: dict | None = None) -> dict:
    cfg = cfg or config.load()
    b, a = cfg["bringup"], cfg["acs712"]
    checks, tr = _link_checks(frames, status, "acs712", a["fs_hz"], b)
    res = {"checks": checks, "track": tr}
    if not frames:
        return res
    mv = np.concatenate([f.samples()[:, 0] for f in frames]).astype(np.float64)
    zero_pin, noise_pin = float(mv.mean()), float(mv.std())
    noise_a = noise_pin / a["divider"] / a["sens_mv_per_a"]
    nominal_pin = a["vcc_zero_mv"] * a["divider"]
    uncal = sum(bool(f.flags & fr.FLAG_UNCAL) for f in frames)
    checks += [
        ("range", b["acs_pin_min_mv"] <= zero_pin <= b["acs_pin_max_mv"],
         f"pin mean {zero_pin:.1f} mV (min {mv.min():.0f}, max {mv.max():.0f})"),
        ("zero", abs(zero_pin - nominal_pin) <= b["acs_zero_pin_tol_mv"],
         f"zero {zero_pin:.1f} mV at pin vs nominal {nominal_pin:.1f} +- {b['acs_zero_pin_tol_mv']:g}"),
        ("motor_off", noise_a <= b["acs_off_noise_max_a"],
         f"noise {noise_pin:.2f} mV RMS at pin = {noise_a * 1000:.1f} mA RMS (max {b['acs_off_noise_max_a'] * 1000:g})"),
        ("adc_cal", uncal == 0, f"{uncal} frames without ADC calibration (linear mV estimate)"),
    ]
    res.update(zero_pin_mv=zero_pin, zero_sensor_mv=zero_pin / a["divider"], noise_pin_mv_rms=noise_pin,
               noise_ma_rms=noise_a * 1000, n=len(mv), uncal_frames=uncal)
    return res


def check_inmp441(frames: list[fr.Frame], status: dict | None, cfg: dict | None = None) -> dict:
    cfg = cfg or config.load()
    b = cfg["bringup"]
    checks, tr = _link_checks(frames, status, "inmp441", cfg["inmp441"]["fs_hz"], b)
    res = {"checks": checks, "track": tr}
    if not frames:
        return res
    x = np.concatenate([f.samples()[:, 0] for f in frames]).astype(np.int32)
    rms, clip = float(x.std()), float(np.mean((x <= -32768) | (x >= 32767)))
    why = "" if rms > 0 else (" (all zero: SD/L-R not wired?)" if not x.any() else f" (stuck at {x[0]}: SD or L/R fault?)")
    checks += [
        ("signal", rms > 0, f"RMS {rms:.1f} LSB, mean {x.mean():+.1f}, min {x.min()}, max {x.max()}{why}"),
        ("clip", clip <= b["mic_clip_max_frac"],
         f"{clip:.3%} of samples at int16 full scale (max {b['mic_clip_max_frac']:.1%})"),
    ]
    res.update(rms_lsb=rms, clip_frac=clip, n=len(x))
    return res


def passed(res: dict) -> bool:
    return all(ok for _, ok, _ in res["checks"])


def print_result(name: str, res: dict) -> None:
    print(f"\n{name}: {'PASS' if passed(res) else 'FAIL'}")
    for k, ok, msg in res["checks"]:
        print(f"  [{'ok ' if ok else 'BAD'}] {k:<9} {msg}")


def cal_doc(res: dict, status: dict | None, source: str, seconds: float) -> dict:
    a = config.load()["acs712"]
    return {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "boot_id": (status or {}).get("boot_id"), "source": source, "seconds": seconds, "n_samples": res["n"],
            "fs_measured": res["track"].get("fs_measured"), "zero_pin_mv": round(res["zero_pin_mv"], 3),
            "zero_sensor_mv": round(res["zero_sensor_mv"], 3), "noise_pin_mv_rms": round(res["noise_pin_mv_rms"], 3),
            "noise_ma_rms": round(res["noise_ma_rms"], 3), "divider": a["divider"],
            "sens_mv_per_a": a["sens_mv_per_a"], "uncal_frames": res["uncal_frames"],
            "config_sha256": config.sha256()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--port", help="native USB port of the S3 (the board's 'USB' connector), e.g. COM7")
    g.add_argument("--synth", action="store_true", help="dry run on the synthetic node, motor off (no save)")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--only", choices=("adxl", "acs712", "inmp441"))
    ap.add_argument("--cal-out", default=str(calmod.CAL_ACS712))
    ap.add_argument("--force", action="store_true", help="save the ACS712 zero even if a check failed")
    a = ap.parse_args(argv)
    b = config.load()["bringup"]

    if a.synth:
        from sentinel.rig.synth import SynthNode
        source, chunks = "synth", sources.synth_source(SynthNode(i_amp=0.0, vib=0.0), realtime=False)
    else:
        source, chunks = f"serial:{a.port}", sources.serial_source(a.port)
    print(f"capturing {a.seconds:g} s from {source} (board still, motor OFF) ...", flush=True)
    try:
        cap = capture(chunks, a.seconds, b["warmup_s"])
    except CaptureError as e:
        print(f"FAIL: {e}")
        return 2
    st = cap["status"]
    if st:
        print(f"node: fw {st.get('fw')}, boot_id {st.get('boot_id')}, pins {st.get('pins')}")
        if "adxl_int1" in st:  # info only: the firmware drains on a 5 ms timer whenever INT1 is not live
            mode = st.get("adxl_int1_mode", "?")
            why = {"dead": " (no edges: INT1 wire loose/unwired; timer drains)",
                   "storm": f" (edge storm, {st.get('adxl_int1_storms', '?')}x: INT1 ignored, timer drains)"}
            print(f"adxl345 INT1: mode {mode}, {st['adxl_int1']} edges since boot{why.get(mode, '')}")
    print(f"parser: {cap['parser']}")

    ok = True
    if a.only in (None, "adxl"):
        r = check_adxl(cap["frames"].get(fr.CH_ADXL345, []), st)
        print_result("ADXL345", r)
        ok &= passed(r)
    if a.only in (None, "acs712"):
        r = check_acs712(cap["frames"].get(fr.CH_ACS712, []), st)
        print_result("ACS712", r)
        ok &= passed(r)
        if "zero_pin_mv" in r:
            if a.synth:
                print("  (synth dry run: calibration not saved)")
            elif passed(r) or a.force:
                p = calmod.save_acs712(cal_doc(r, st, source, a.seconds), a.cal_out)
                print(f"  saved {p}{'  (FORCED despite failed checks)' if not passed(r) else ''}")
            else:
                print("  calibration NOT saved (fix the failed check, or --force)")
    if a.only in (None, "inmp441"):
        r = check_inmp441(cap["frames"].get(fr.CH_INMP441, []), st)
        print_result("INMP441", r)
        ok &= passed(r)
    print(f"\nOVERALL {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
