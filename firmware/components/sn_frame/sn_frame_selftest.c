#include <stdio.h>

#include "sn_frame.h"

// Golden values from sentinel/rig/frame.py golden_frame(); asserted on the Python side too
// (sentinel/tests/test_frame.py). Change both together or neither.
#define SN_GOLDEN_LEN 60
#define SN_GOLDEN_CRC 0x2144DF1Cu

int sn_frame_selftest(void) {
  const uint8_t check[] = "123456789";
  const uint32_t c = sn_crc32(check, 9, 0);
  int16_t xyz[4][3];
  for (int i = 0; i < 4; ++i) {
    xyz[i][0] = (int16_t)(i * 100 - 150);
    xyz[i][1] = (int16_t)(-i);
    xyz[i][2] = (int16_t)(256 + i);
  }
  const sn_frame_hdr_t h = {.channel = SN_CH_ADXL345, .n_axes = 3, .flags = 0, .boot_id = 0x01020304u, .seq = 7,
                            .t0_us = 1234567890123ull, .fs_mhz = 3200000u, .n = 4};
  uint8_t out[SN_GOLDEN_LEN + 8];
  const size_t len = sn_frame_encode(&h, xyz, sizeof(xyz), out, sizeof(out));
  const uint32_t g = sn_crc32(out, len, 0);
  uint8_t small[16];
  const int refuses = sn_frame_encode(&h, xyz, sizeof(xyz), small, sizeof(small)) == 0;
  const int ok = c == 0xCBF43926u && len == SN_GOLDEN_LEN && g == SN_GOLDEN_CRC && refuses;
  printf("STREAM crc32(\"123456789\") 0x%08lX | golden frame %u B crc 0x%08lX (want %u B 0x%08lX) | overflow refused %d\n",
         (unsigned long)c, (unsigned)len, (unsigned long)g, SN_GOLDEN_LEN, (unsigned long)SN_GOLDEN_CRC, refuses);
  printf("STREAM SELFTEST %s\n", ok ? "PASS" : "FAIL");
  return ok;
}
