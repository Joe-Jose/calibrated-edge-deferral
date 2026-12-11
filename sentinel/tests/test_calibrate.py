import json

import numpy as np
import pytest

from sentinel import calibrate as cb
from sentinel import config
from sentinel.dsp.vtach import mv_to_amps
from sentinel.rig import cal as calmod
from sentinel.rig import frame as fr
from sentinel.rig import sources
from sentinel.rig.synth import SynthNode

STATUS_OK = {"boot_id": 3, "ch": {"adxl345": {"init": "ESP_OK"}, "acs712": {"init": "ESP_OK"},
                                  "inmp441": {"init": "ESP_OK"}}}


def mic_frames(x, fs=16000, n=256):
    """Encodes int16 mic samples as firmware-shaped INMP441 frames and parses them back."""
    p, out = fr.FrameParser(), []
    for k in range(len(x) // n):
        raw = fr.encode_samples(fr.CH_INMP441, x[k * n:(k + 1) * n], boot_id=1, seq=k,
                                t0_us=round(k * n * 1e6 / fs), fs_mhz=fs * 1000)
        out += [f for f, _ in p.feed(raw)]
    return out


def cap(node, seconds=5.0, drop_adxl_seq=None):
    chunks = sources.synth_source(node, realtime=False)
    if drop_adxl_seq is not None:  # remove one ADXL frame from the wire
        def dropped(src):
            p = fr.FrameParser()
            for c in src:
                yield b"".join(raw for f, raw in p.feed(c)
                               if not (f.channel == fr.CH_ADXL345 and f.seq == drop_adxl_seq))
        chunks = dropped(chunks)
    return cb.capture(chunks, seconds, warmup_s=0.5)


def test_motor_off_bench_passes_and_zero_is_exact():
    c = cap(SynthNode(i_amp=0.0, vib=0.0, seed=2))
    adxl = cb.check_adxl(c["frames"][fr.CH_ADXL345], STATUS_OK)
    acs = cb.check_acs712(c["frames"][fr.CH_ACS712], STATUS_OK)
    assert cb.passed(adxl), adxl["checks"]
    assert cb.passed(acs), acs["checks"]
    assert adxl["n"] == 5 * 3200 and acs["n"] >= 49000          # exactly the 5 s window, warm-up dropped
    assert adxl["g_mag"] == pytest.approx(1.0, abs=0.01) and adxl["tilt_deg"] < 2
    a = config.load()["acs712"]
    assert acs["zero_sensor_mv"] == pytest.approx(a["vcc_zero_mv"], abs=1.0)
    assert 15 < acs["noise_ma_rms"] < 40                          # synthetic PWM spur + noise
    mic = cb.check_inmp441(c["frames"][fr.CH_INMP441], STATUS_OK)
    assert cb.passed(mic), mic["checks"]
    assert mic["clip_frac"] == 0 and mic["rms_lsb"] > 100


def test_inmp441_unwired_stuck_clipped_and_bad_rate_fail():
    def bad(x, fs=16000):
        r = cb.check_inmp441(mic_frames(np.asarray(x, dtype=np.int16), fs=fs), STATUS_OK)
        return {k for k, ok, _ in r["checks"] if not ok}, r

    rng = np.random.default_rng(0)
    quiet = np.rint(300 * rng.standard_normal(16000 * 2))
    assert bad(quiet)[0] == set()
    failed, r = bad(np.zeros(16000 * 2))
    assert failed == {"signal"} and "all zero" in r["checks"][2][2]
    failed, r = bad(np.full(16000 * 2, -1))
    assert failed == {"signal"} and "stuck at -1" in r["checks"][2][2]
    clipped = quiet.copy()
    clipped[::100] = 32767                                        # 1 % of samples at full scale
    assert bad(clipped)[0] == {"clip"}
    assert bad(quiet, fs=8000)[0] == {"fs"}                       # wrong clock: measured fs vs nominal 16 kHz
    r = cb.check_inmp441([], {"ch": {"inmp441": {"init": "ESP_ERR_TIMEOUT"}}})
    assert not cb.passed(r) and "ESP_ERR_TIMEOUT" in r["checks"][0][2]


def test_overrun_seq_gap_and_init_failure_fail_the_link():
    c = cap(SynthNode(i_amp=0.0, vib=0.0), drop_adxl_seq=200)
    r = cb.check_adxl(c["frames"][fr.CH_ADXL345], STATUS_OK)
    assert not dict((k, ok) for k, ok, _ in r["checks"])["link"]
    bad = {"ch": {"adxl345": {"init": "ESP_ERR_NOT_FOUND"}}}
    r = cb.check_adxl([], bad)
    assert not cb.passed(r) and "ESP_ERR_NOT_FOUND" in r["checks"][0][2]


def test_motor_running_fails_the_zero_calibration():
    c = cap(SynthNode(i_amp=0.6, vib=1.0))
    acs = cb.check_acs712(c["frames"][fr.CH_ACS712], STATUS_OK)
    assert not dict((k, ok) for k, ok, _ in acs["checks"])["motor_off"] and not cb.passed(acs)


def test_cal_roundtrip_and_offset_used_by_conversion(tmp_path):
    c = cap(SynthNode(i_amp=0.0, vib=0.0))
    acs = cb.check_acs712(c["frames"][fr.CH_ACS712], STATUS_OK)
    p = calmod.save_acs712(cb.cal_doc(acs, STATUS_OK, "synth", 5.0), tmp_path / "cal.json")
    cal = calmod.load_acs712(p)
    assert cal["schema"] == calmod.SCHEMA and cal["boot_id"] == 3
    mv = np.concatenate([f.samples()[:, 0] for f in c["frames"][fr.CH_ACS712]])
    assert abs(mv_to_amps(mv, calmod.zero_mv(cal)).mean()) < 1e-3   # zero removed
    assert calmod.load_acs712(tmp_path / "missing.json") is None
    (tmp_path / "other.json").write_text(json.dumps({"schema": "x"}))
    assert calmod.load_acs712(tmp_path / "other.json") is None


def test_cli_synth_dry_run(capsys, tmp_path):
    rc = cb.main(["--synth", "--seconds", "2", "--cal-out", str(tmp_path / "c.json")])
    out = capsys.readouterr().out
    assert rc == 0 and "OVERALL PASS" in out and "not saved" in out and "INMP441: PASS" in out
    assert not (tmp_path / "c.json").exists()
    rc = cb.main(["--synth", "--seconds", "2", "--only", "inmp441", "--cal-out", str(tmp_path / "c.json")])
    out = capsys.readouterr().out
    assert rc == 0 and "INMP441: PASS" in out and "ADXL345" not in out and "ACS712" not in out
