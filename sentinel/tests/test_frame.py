import zlib

import numpy as np
import pytest

from sentinel.rig import frame as fr

# Shared with firmware/components/sn_frame/sn_frame_selftest.c (STREAM SELFTEST). Change both or neither.
GOLDEN_LEN = 60
GOLDEN_CRC = 0x2144DF1C


def test_crc32_matches_zlib_and_check_value():
    assert fr.crc32(b"123456789") == 0xCBF43926
    assert fr.crc32(b"sentinel") == zlib.crc32(b"sentinel")


def test_golden_frame_constants():
    g = fr.golden_frame()
    assert len(g) == GOLDEN_LEN
    assert fr.crc32(g) == GOLDEN_CRC
    assert fr.HDR_LEN == 32


def test_roundtrip_samples():
    x = np.arange(-30, 30, dtype=np.int16).reshape(20, 3)
    b = fr.encode_samples(fr.CH_ADXL345, x, boot_id=9, seq=41, t0_us=123, fs_mhz=3200000, flags=fr.FLAG_GAP)
    (f, raw), = fr.FrameParser().feed(b)
    assert raw == b
    assert (f.channel, f.n_axes, f.n, f.seq, f.boot_id, f.t0_us, f.fs) == (fr.CH_ADXL345, 3, 20, 41, 9, 123, 3200.0)
    assert f.flags & fr.FLAG_GAP
    np.testing.assert_array_equal(f.samples(), x)


def test_parser_resyncs_through_garbage_corruption_and_random_splits():
    rng = np.random.default_rng(1)
    frames = [fr.encode_samples(fr.CH_ACS712, rng.integers(-2000, 2000, 256), boot_id=1, seq=i, t0_us=i, fs_mhz=10**7)
              for i in range(50)]
    corrupt = bytearray(frames[10])
    corrupt[100] ^= 0xFF
    stream = b"I (123) boot: text SNR1 noise\n" + b"".join(frames[:10]) + bytes(corrupt) + b"\x00SNR" + \
        b"".join(frames[11:])
    p = fr.FrameParser()
    got = []
    i = 0
    while i < len(stream):
        k = int(rng.integers(1, 700))
        got += p.feed(stream[i:i + k])
        i += k
    seqs = [f.seq for f, _ in got]
    assert seqs == [s for s in range(50) if s != 10]
    assert p.stats.crc_errors >= 1
    t = fr.ChannelTrack()
    for f, _ in got:
        t.add(f)
    assert t.seq_gaps == 1 and t.frames == 49


def test_parser_rejects_oversize_and_bad_lengths():
    with pytest.raises(ValueError):
        fr.encode(fr.CH_STATUS, 0, 0, 0, 0, 0, 0, b"x" * (fr.MAX_PAYLOAD + 1))
    hdr = fr.HDR.pack(fr.MAGIC, fr.VERSION, fr.CH_ACS712, 1, 0, 0, 0, 0, 0, 10, 7)  # odd length != 2*n
    good = fr.encode(fr.CH_STATUS, 0, 0, 1, 0, 0, 0, b'{"a":1}')
    out = fr.FrameParser().feed(hdr + b"\x00" * 11 + good)
    assert len(out) == 1 and out[0][0].status() == {"a": 1}


def test_track_counts_node_reboots():
    """seq restarts at 0 after a reboot, so seq gaps cannot see it: the lost data must show up as a reboot."""
    t = fr.ChannelTrack()
    for boot, seq in ((1, 0), (1, 1), (2, 0), (2, 1)):
        (f, _), = fr.FrameParser().feed(fr.encode_samples(fr.CH_ACS712, np.zeros(4), boot_id=boot, seq=seq,
                                                          t0_us=seq, fs_mhz=10**7))
        t.add(f)
    s = t.summary()
    assert s["seq_gaps"] == 0 and s["reboots"] == 1
