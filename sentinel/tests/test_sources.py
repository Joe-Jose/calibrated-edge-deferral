import sys
import types

import serial

from sentinel.rig import sources


class FakePosixSerial:
    """Models pyserial on Linux: open() asserts DTR+RTS (kernel), then applies the DTR setting, then RTS.
    Records every (dtr, rts) line state the device sees while the port is open."""

    def __init__(self):
        self.port = self.baudrate = self.timeout = None
        self.cfg_dtr = self.cfg_rts = True    # pyserial defaults
        self.line = None                      # (dtr, rts) at the device; None while closed
        self.states = []
        self.in_waiting = 0

    def _emit(self, dtr, rts):
        self.line = (dtr, rts)
        self.states.append(self.line)

    @property
    def dtr(self):
        return self.cfg_dtr

    @dtr.setter
    def dtr(self, v):
        self.cfg_dtr = bool(v)
        if self.line is not None:
            self._emit(self.cfg_dtr, self.line[1])

    @property
    def rts(self):
        return self.cfg_rts

    @rts.setter
    def rts(self, v):
        self.cfg_rts = bool(v)
        if self.line is not None:
            self._emit(self.line[0], self.cfg_rts)

    def open(self):
        self._emit(True, True)                # kernel raises both lines on open
        self._emit(self.cfg_dtr, True)        # pyserial applies DTR first ...
        self._emit(self.cfg_dtr, self.cfg_rts)  # ... then RTS

    stale = True                              # backlog the node buffered while no host was reading

    def read(self, n):
        return b"stale" if self.stale else b"x"

    def reset_input_buffer(self):
        self.stale = False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.line = None


def test_serial_open_never_passes_through_the_s3_reset_state(monkeypatch):
    made = []
    monkeypatch.setattr(serial, "Serial", lambda: made.append(FakePosixSerial()) or made[-1])
    monkeypatch.setattr(sources, "SERIAL_FLUSH_S", 0.01)
    src = sources.serial_source("/dev/ttyACM0")
    assert next(src) == b"x"                              # stale backlog dropped, first chunk is live
    states = made[0].states
    assert (False, True) not in states, states           # DTR deasserted + RTS asserted = chip reset
    assert states[-1] == (False, False)                   # both lines released while streaming


def test_mqtt_source_yields_empty_chunks_when_idle(monkeypatch):
    """Like serial_source: a silent broker must not block the caller's stop / --seconds check."""
    class Client:
        def __init__(self, *a):
            pass

        def connect(self, *a):
            pass

        loop_start = loop_stop = connect

    client = types.ModuleType("paho.mqtt.client")
    client.Client, client.CallbackAPIVersion = Client, types.SimpleNamespace(VERSION2=2)
    mqtt = types.ModuleType("paho.mqtt")
    mqtt.client = client
    paho = types.ModuleType("paho")
    paho.mqtt = mqtt
    for name, mod in (("paho", paho), ("paho.mqtt", mqtt), ("paho.mqtt.client", client)):
        monkeypatch.setitem(sys.modules, name, mod)
    src = sources.mqtt_source("localhost")
    assert next(src) == b""
    src.close()
