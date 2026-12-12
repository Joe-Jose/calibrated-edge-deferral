"""End-to-end without hardware: synth node -> wire bytes (with noise) -> recorder -> stream.bin -> replay -> vtach."""
import json

import numpy as np
import pytest

from sentinel import config
from sentinel.dsp.vtach import mv_to_amps, vtach_frame
from sentinel.rig import frame as fr
from sentinel.rig import session as ses
from sentinel.rig import sources
from sentinel.rig.record import Recorder, pump
from sentinel.rig.synth import SynthNode, rpm_profile
from sentinel.rig.viewer import Buffers


def noisy(chunks):
    for i, c in enumerate(chunks):
        yield (b"I (42) log line\r\n" if i % 7 == 0 else b"") + c


def test_session_rules(tmp_path):
    with pytest.raises(ses.SessionError):
        ses.load("nope", root=tmp_path)
    with pytest.raises(ses.SessionError):
        ses.create("test", root=tmp_path)
    if not config.FREEZE_JSON.exists():
        with pytest.raises(ses.SessionError, match="FREEZE_M4"):
            ses.create("report", root=tmp_path)
    d = ses.create("dev", "s1", root=tmp_path, notes="pytest")
    assert ses.load("s1", root=tmp_path)["label"] == "dev"
    with pytest.raises(ses.SessionError):
        ses.create("dev", "s1", root=tmp_path)
    assert json.loads((d / "session.json").read_text())["config_sha256"] == config.sha256()


def test_record_replay_vtach_end_to_end(tmp_path):
    d = ses.create("dev", "synth", root=tmp_path)
    rec = Recorder(d, "synth")
    node = SynthNode(rpm=3000.0, seed=3)
    p = pump(noisy(sources.synth_source(node, realtime=False, seconds=6.0)), rec.write)
    s = rec.close(p)

    ch = s["channels"]
    for name, fs in (("adxl345", 3200), ("acs712", 10000), ("inmp441", 16000)):
        assert ch[name]["seq_gaps"] == 0 and ch[name]["gap_flags"] == 0
        assert ch[name]["samples"] >= int(5.9 * fs)
        assert ch[name]["fs_measured"] == pytest.approx(fs, rel=1e-3)
    assert ch["status"]["frames"] == 6
    assert p.stats.skipped_bytes > 0 and p.stats.crc_errors == 0

    data = fr.read_file(d / "stream.bin")
    assert data["acs712"]["x"].shape == (ch["acs712"]["samples"], 1)
    assert data["adxl345"]["x"].shape[1] == 3
    i = mv_to_amps(data["acs712"]["x"][:, 0])
    rpms = [vtach_frame(i[k:k + 2048], 10000.0).rpm for k in range(0, len(i) - 2048, 2048)]
    assert np.max(np.abs(np.array(rpms) / 3000.0 - 1)) < 0.005

    with pytest.raises(ses.SessionError):  # one recording per session
        Recorder(d, "synth")


def test_viewer_buffers_track_speed_ramp():
    node = SynthNode(profile=rpm_profile([(2, 1800), (2, 4500)]), seed=5)
    b = Buffers()
    pump(sources.synth_source(node, realtime=False, seconds=4.0), lambda f, raw: b.push(f))
    t, rpm, ok = map(np.asarray, zip(*b.rpm_hist))
    assert ok.all() and len(rpm) >= 15
    assert rpm[0] < 2000 and rpm[-1] > 4200
    assert b.status is not None and b.rings[fr.CH_INMP441].n >= 60000


def test_viewer_renders_headless(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from sentinel.rig.viewer import Viewer

    v = Viewer()
    pump(sources.synth_source(SynthNode(rpm=3000.0), realtime=False, seconds=2.5), lambda f, raw: v.push(f))
    fig = v.setup()
    v.render()
    fig.savefig(tmp_path / "viewer.png")
    assert "VALID" in v.ax_rpm.get_title() and len(v.ax[1, 1].lines) == 4  # spectrum + 3 harmonic markers


def test_viewer_waits_for_the_pump_before_returning(monkeypatch):
    """record --view closes stream.bin right after run_with_pump: the pump thread must have finished writing."""
    import time

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sentinel.rig.viewer import Viewer

    monkeypatch.setattr(plt, "show", lambda: None)  # window closed at once
    done = []

    def pump_fn(stopped):
        while not stopped():
            time.sleep(0.01)
        time.sleep(0.2)  # still handling the last chunk
        done.append(True)

    Viewer().run_with_pump(pump_fn)
    assert done
