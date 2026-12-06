#include "sn_frame.h"

#include <string.h>

static const uint32_t kCrcNibble[16] = {0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu, 0x76DC4190u, 0x6B6B51F4u,
                                        0x4DB26158u, 0x5005713Cu, 0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
                                        0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu};

uint32_t sn_crc32(const uint8_t* data, size_t n, uint32_t crc) {
  crc = ~crc;
  for (size_t i = 0; i < n; ++i) {
    crc ^= data[i];
    crc = (crc >> 4) ^ kCrcNibble[crc & 15u];
    crc = (crc >> 4) ^ kCrcNibble[crc & 15u];
  }
  return ~crc;
}

static void put16(uint8_t* p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void put32(uint8_t* p, uint32_t v) { put16(p, (uint16_t)v); put16(p + 2, (uint16_t)(v >> 16)); }
static void put64(uint8_t* p, uint64_t v) { put32(p, (uint32_t)v); put32(p + 4, (uint32_t)(v >> 32)); }

size_t sn_frame_encode(const sn_frame_hdr_t* h, const void* payload, size_t payload_len, uint8_t* out, size_t out_cap) {
  const size_t total = SN_FRAME_HDR_LEN + payload_len + SN_FRAME_TRL_LEN;
  if (payload_len > SN_FRAME_MAX_PAYLOAD || total > out_cap) return 0;
  memcpy(out, "SNR1", 4);
  out[4] = SN_FRAME_VERSION;
  out[5] = h->channel;
  out[6] = h->n_axes;
  out[7] = h->flags;
  put32(out + 8, h->boot_id);
  put32(out + 12, h->seq);
  put64(out + 16, h->t0_us);
  put32(out + 24, h->fs_mhz);
  put16(out + 28, h->n);
  put16(out + 30, (uint16_t)payload_len);
  if (payload_len) memcpy(out + SN_FRAME_HDR_LEN, payload, payload_len);  // int16 payloads: target is little-endian
  put32(out + SN_FRAME_HDR_LEN + payload_len, sn_crc32(out, SN_FRAME_HDR_LEN + payload_len, 0));
  return total;
}
