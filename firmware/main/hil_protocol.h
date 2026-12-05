// Mode A hardware-in-the-loop serial protocol. Host side: firmware/tools/hil_verify.py (keep in sync).
//
// Frame (both directions, little-endian):
//   magic A5 5A 56 32 | ver u8 (=1) | type u8 | len u16 | payload[len] | crc16 u16
//   crc16 = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over magic..payload.
// Requests:
//   0x01 INFER       payload = seq u16 | 4096 x f32 raw vibration          (len 16386)
//   0x02 INFER_DUMP  same as INFER; the response also carries S and the int8 input
//   0x03 INFER_Q     payload = seq u16 | 256 x i8 model input (NHWC)     (len 258)  model-only check
// Response type = request type | 0x80, payload:
//   seq u16 | status u8 | logits i8[3] | margin f32 | dsp_us u32 | cnn_us u32 |
//   free_internal u32 | min_free_internal u32                                    (26 bytes)
//   INFER_DUMP appends S f32[2][128] ([channel][bin]) | q i8[256]                (1306 bytes)
//   margin = (top1 - top2) of the dequantized logits.
// Error: type 0xFF, payload = seq u16 (0 if unknown) | status u8.
#pragma once
#include <cstddef>
#include <cstdint>

namespace hil {
constexpr uint8_t kMagic[4] = {0xA5, 0x5A, 0x56, 0x32};
constexpr uint8_t kVersion = 1;
constexpr uint8_t kInfer = 0x01, kInferDump = 0x02, kInferQ = 0x03, kError = 0xFF;
constexpr uint8_t kOk = 0, kBadCrc = 1, kBadFrame = 2, kInferFail = 3;
constexpr size_t kHeaderLen = 8;
constexpr size_t kRawLen = 2 + 4096 * 4;
constexpr size_t kQLen = 2 + 256;
constexpr size_t kRespLen = 26;
constexpr size_t kRespDumpLen = kRespLen + 256 * 4 + 256;
}  // namespace hil

uint16_t crc16_ccitt(const uint8_t* data, size_t n, uint16_t crc = 0xFFFF);

// Installs the console-port driver (UART0, or USB-Serial/JTAG when it is the console) and serves
// requests forever. Logging must already be muted by the caller.
void hil_serve_forever();
