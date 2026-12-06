// SNR1 raw-stream frame: recording mode (USB) and MQTT sentinel/<dev>/raw.
// Python mirror: sentinel/rig/frame.py (layout table there). All fields little-endian.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SN_FRAME_VERSION 1
#define SN_FRAME_HDR_LEN 32
#define SN_FRAME_TRL_LEN 4
#define SN_FRAME_MAX_PAYLOAD 4096
#define SN_FRAME_MAX_LEN (SN_FRAME_HDR_LEN + SN_FRAME_MAX_PAYLOAD + SN_FRAME_TRL_LEN)

enum { SN_CH_STATUS = 0, SN_CH_ADXL345 = 1, SN_CH_ACS712 = 2, SN_CH_INMP441 = 3, SN_CH_IIS3DWB = 4, SN_CH_IRTACH = 5 };
enum { SN_FLAG_GAP = 0x01, SN_FLAG_UNCAL = 0x02 };

typedef struct {
  uint8_t channel;
  uint8_t n_axes;   // interleaved axes per sample; 0 for STATUS
  uint8_t flags;
  uint32_t boot_id;
  uint32_t seq;     // per channel
  uint64_t t0_us;   // esp_timer time of the first sample
  uint32_t fs_mhz;  // nominal sample rate x 1000
  uint16_t n;       // samples per axis (payload bytes for STATUS)
} sn_frame_hdr_t;

// zlib-compatible CRC-32 (start with crc = 0; chainable).
uint32_t sn_crc32(const uint8_t* data, size_t n, uint32_t crc);

// Writes header + payload + CRC into out. Returns the frame length, or 0 if it does not fit.
size_t sn_frame_encode(const sn_frame_hdr_t* h, const void* payload, size_t payload_len, uint8_t* out, size_t out_cap);

// Boot self-test: CRC check value + golden frame shared with Python. Prints "STREAM SELFTEST PASS|FAIL".
int sn_frame_selftest(void);

#ifdef __cplusplus
}
#endif
