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
