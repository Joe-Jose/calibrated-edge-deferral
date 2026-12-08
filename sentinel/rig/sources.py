"""Byte sources for the recorder / viewer. Each is an iterator of byte chunks carrying SNR1 frames.

- serial: the node's native USB-Serial/JTAG port (recording mode, firmware CONFIG_SENTINEL_STREAM)
- synth:  SynthNode in real time (or as fast as possible), optional garbage injection
- replay: a recorded stream.bin, optionally paced at real time
- mqtt:   subscribe to sentinel/+/raw on a local broker (one frame per message)
"""
from __future__ import annotations

import queue
import time
from collections.abc import Iterator
from pathlib import Path

from sentinel.rig.synth import SynthNode


def serial_source(port: str, baud: int = 2_000_000) -> Iterator[bytes]:
    import serial  # pyserial

    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port, baud, 0.05
    s.dtr = s.rts = False  # do not drive the S3 USB-Serial/JTAG reset/boot lines when opening
    s.open()
    with s:
        while True:
            yield s.read(min(65536, max(1, s.in_waiting)))  # b"" on timeout so callers can time out


def synth_source(node: SynthNode | None = None, realtime: bool = True, seconds: float | None = None,
                 step_s: float = 0.05) -> Iterator[bytes]:
    node = node or SynthNode()
    t0, t = time.monotonic(), 0.0
    while seconds is None or t < seconds:
        t = (time.monotonic() - t0) if realtime else t + step_s
        if seconds is not None:
            t = min(t, seconds)
        chunk = b"".join(node.frames_until(t))
        if chunk:
            yield chunk
        if realtime:
            time.sleep(step_s)


def replay_source(path: str | Path, realtime: bool = False, chunk: int = 8192, rate_bps: float = 80_000) -> Iterator[bytes]:
    data = Path(path).read_bytes()
    for i in range(0, len(data), chunk):
        yield data[i:i + chunk]
        if realtime:
            time.sleep(chunk / rate_bps)


def mqtt_source(host: str, port: int = 1883, topic: str = "sentinel/+/raw",
                user: str | None = None, password: str | None = None) -> Iterator[bytes]:
    import paho.mqtt.client as mqtt  # optional dependency (sentinel/requirements.txt)

    q: queue.Queue[bytes] = queue.Queue()
    cli = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if user:
        cli.username_pw_set(user, password)
    cli.on_connect = lambda c, u, f, rc, p=None: c.subscribe(topic, qos=1)
    cli.on_message = lambda c, u, m: q.put(bytes(m.payload))
    cli.connect(host, port)
    cli.loop_start()
    try:
        while True:
            try:
                yield q.get(timeout=0.5)
            except queue.Empty:
                continue
    finally:
        cli.loop_stop()
