"""Recording mode (plan §8.1): SNR1 stream -> data/rig/<session>/stream.bin (+ record_summary.json).

The session must exist first (python -m sentinel.rig.session --new --label dev|report).

    python -m sentinel.rig.record --session <id> --port COM7 [--view]      # the node over USB
    python -m sentinel.rig.record --session <id> --mqtt localhost           # node/synth over MQTT
    python -m sentinel.rig.record --session <id> --synth --seconds 30       # pipeline check, dev sessions only
    python -m sentinel.rig.viewer --replay data/rig/<id>/stream.bin         # look at a recording

stream.bin holds the CRC-valid wire frames verbatim, so a replay feeds exactly the bytes the node sent.
The summary reports per-channel frames, seq gaps, device-flagged gaps, node reboots and the fs measured from
device timestamps (gate G-M1: 0 dropped frames over 30 min, so all three counts must be 0).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from sentinel.rig import cal as calmod
from sentinel.rig import frame as fr
from sentinel.rig import session as ses
from sentinel.rig import sources


class Recorder:
    def __init__(self, session_dir: Path, source_name: str):
        self.dir = Path(session_dir)
        self.path = self.dir / "stream.bin"
        if self.path.exists():
            raise ses.SessionError(f"{self.path} exists; one recording per session")
        self.f = open(self.path, "wb")
        self.source = source_name
        self.tracks: dict[str, fr.ChannelTrack] = {}
        self.t_start = time.time()
        self.bytes = 0
        self.last_status: dict | None = None
        self.cal: dict | None = None

    def write(self, f: fr.Frame, raw: bytes) -> None:
        self.f.write(raw)
        self.bytes += len(raw)
        self.tracks.setdefault(fr.CH_NAMES[f.channel], fr.ChannelTrack()).add(f)
        if f.channel == fr.CH_STATUS:
            self.last_status = f.status()

    def summary(self, parser: fr.FrameParser) -> dict:
        return {"source": self.source, "wall_s": round(time.time() - self.t_start, 3), "bytes": self.bytes,
                "parser": vars(parser.stats), "channels": {k: t.summary() for k, t in sorted(self.tracks.items())},
                "last_status": self.last_status, "cal_acs712": self.cal}

    def close(self, parser: fr.FrameParser) -> dict:
        self.f.close()
        s = self.summary(parser)
        (self.dir / "record_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        return s


def pump(chunks: Iterable[bytes], on_frame: Callable[[fr.Frame, bytes], None], parser: fr.FrameParser | None = None,
         stop: Callable[[], bool] = lambda: False) -> fr.FrameParser:
    parser = parser or fr.FrameParser()
    for chunk in chunks:
        for f, raw in parser.feed(chunk):
            on_frame(f, raw)
        if stop():
            break
    return parser


def open_source(a: argparse.Namespace):
    if a.port:
        return f"serial:{a.port}", sources.serial_source(a.port)
    if a.mqtt:
        return f"mqtt:{a.mqtt}", sources.mqtt_source(a.mqtt, a.mqtt_port)
    if a.replay:
        return f"replay:{a.replay}", sources.replay_source(a.replay, realtime=a.view)
    from sentinel.rig.synth import SynthNode, rpm_profile
    prof = rpm_profile([(5, 1800), (5, 1800), (10, 4500), (5, 4500), (10, 3000)]) if a.ramp else None
    return "synth", sources.synth_source(SynthNode(rpm=a.rpm, profile=prof), realtime=True)


def add_source_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--port", help="node USB-Serial/JTAG port, e.g. COM7")
    g.add_argument("--mqtt", help="broker host; subscribes sentinel/+/raw")
    g.add_argument("--synth", action="store_true", help="synthetic node (pipeline check)")
    g.add_argument("--replay", help="recorded stream.bin")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--rpm", type=float, default=3000.0, help="synth speed")
    ap.add_argument("--ramp", action="store_true", help="synth speed profile 1800 -> 4500 -> 3000 RPM")
    ap.add_argument("--cal", default=str(calmod.CAL_ACS712),
                    help="ACS712 zero calibration (default data/rig/cal_acs712.json; ignored for --synth)")


def load_cal(a: argparse.Namespace) -> dict | None:
    """Bench ACS712 zero for real-sensor sources; the synthetic node always uses the nominal zero."""
    cal = None if a.synth else calmod.load_acs712(a.cal)
    print(calmod.describe(cal) if not a.synth else "ACS712 zero: nominal (synthetic node)", file=sys.stderr)
    return cal


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--seconds", type=float, help="stop after this many seconds (default: Ctrl+C)")
    ap.add_argument("--view", action="store_true", help="live viewer while recording")
    ap.add_argument("--root", default=str(ses.DATA_RIG), help="sessions root (default data/rig)")
    add_source_args(ap)
    a = ap.parse_args()
    try:
        doc = ses.load(a.session, root=Path(a.root))
        if doc["label"] == "report" and (a.synth or a.replay):
            raise ses.SessionError("synthetic/replayed data cannot go into a report session")
        cal = load_cal(a)
        name, chunks = open_source(a)
        rec = Recorder(Path(a.root) / a.session, name)
        if cal:  # the session keeps the exact calibration it was recorded with
            calmod.save_acs712({k: v for k, v in cal.items() if k != "schema"}, rec.dir / "cal_acs712.json")
            rec.cal = cal
    except ses.SessionError as e:
        raise SystemExit(f"refused: {e}")
    t_end = time.monotonic() + a.seconds if a.seconds else None
    stop = (lambda: time.monotonic() >= t_end) if t_end else (lambda: False)
    parser = fr.FrameParser()
    viewer = None
    if a.view:
        from sentinel.rig.viewer import Viewer
        viewer = Viewer(calmod.zero_mv(cal))

    def on_frame(f, raw):
        rec.write(f, raw)
        if viewer:
            viewer.push(f)

    print(f"recording {name} -> {rec.path}", file=sys.stderr)
    try:
        if viewer:
            viewer.run_with_pump(lambda st: pump(chunks, on_frame, parser, lambda: st() or stop()))
        else:
            last = time.monotonic()
            def stop_and_report():
                nonlocal last
                if time.monotonic() - last >= 5:
                    last = time.monotonic()
                    ch = rec.summary(parser)["channels"]
                    print(" | ".join(f"{k} {v['frames']}f gaps {v['seq_gaps']}+{v['gap_flags']} reboots {v['reboots']}" for k, v in ch.items()),
                          file=sys.stderr)
                return stop()
            pump(chunks, on_frame, parser, stop_and_report)
    except KeyboardInterrupt:
        pass
    s = rec.close(parser)
    print(json.dumps({k: s[k] for k in ("source", "wall_s", "bytes", "parser", "channels")}, indent=1))


if __name__ == "__main__":
    main()
