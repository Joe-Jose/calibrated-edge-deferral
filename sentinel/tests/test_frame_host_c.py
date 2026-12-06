"""Host-compiled firmware framing (sn_frame.c) must produce the exact bytes of sentinel/rig/frame.py."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sentinel.rig import frame as fr

COMP = Path(__file__).resolve().parents[2] / "firmware" / "components" / "sn_frame"

HARNESS = r"""
#include <stdio.h>
#include "sn_frame.h"
int main(void) {
  int16_t x[100][2];
  for (int i = 0; i < 100; ++i) { x[i][0] = (int16_t)(i * 37 - 1800); x[i][1] = (int16_t)(-i * 11); }
  sn_frame_hdr_t h = {SN_CH_INMP441, 2, SN_FLAG_GAP, 0xDEADBEEFu, 4000000000u, 0x0123456789ABull, 16000000u, 100};
  static uint8_t out[SN_FRAME_MAX_LEN];
  size_t n = sn_frame_encode(&h, x, sizeof(x), out, sizeof(out));
  FILE* f = fopen(OUT_PATH, "wb"); fwrite(out, 1, n, f); fclose(f);
  return sn_frame_selftest() ? 0 : 1;
}
"""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="host gcc not available")
def test_host_c_encoder_matches_python(tmp_path):
    out = tmp_path / "frame.bin"
    (tmp_path / "h.c").write_text(HARNESS.replace("OUT_PATH", '"' + out.as_posix() + '"'))
    exe = tmp_path / "h.exe"
    subprocess.run(["gcc", "-std=c11", "-O2", f"-I{COMP / 'include'}", str(tmp_path / "h.c"), str(COMP / "sn_frame.c"),
                    str(COMP / "sn_frame_selftest.c"), "-o", str(exe)], check=True)
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
    assert "STREAM SELFTEST PASS" in r.stdout
    i = np.arange(100)
    x = np.stack([i * 37 - 1800, -i * 11], axis=1)
    want = fr.encode_samples(fr.CH_INMP441, x, boot_id=0xDEADBEEF, seq=4000000000, t0_us=0x0123456789AB,
                             fs_mhz=16000000, flags=fr.FLAG_GAP)
    assert out.read_bytes() == want
