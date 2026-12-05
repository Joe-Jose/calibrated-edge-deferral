#include "hil_protocol.h"

#include <cstring>

#include "dsp_cpw.h"
#include "edge_infer.h"
#include "edge_model_data.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "sdkconfig.h"

#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
#include "driver/usb_serial_jtag.h"
#else
#include "driver/uart.h"
#endif

uint16_t crc16_ccitt(const uint8_t* data, size_t n, uint16_t crc) {
  for (size_t i = 0; i < n; ++i) {
    crc ^= static_cast<uint16_t>(data[i]) << 8;
    for (int b = 0; b < 8; ++b) crc = (crc & 0x8000) ? static_cast<uint16_t>((crc << 1) ^ 0x1021) : (crc << 1);
  }
  return crc;
}

namespace {
// ---------------------------------------------------------------- transport (console port)
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
void tp_init() {
  usb_serial_jtag_driver_config_t c = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
  c.rx_buffer_size = 8192;
  c.tx_buffer_size = 2048;
  usb_serial_jtag_driver_install(&c);
}
int tp_read(uint8_t* b, size_t n, TickType_t to) { return usb_serial_jtag_read_bytes(b, n, to); }
void tp_write(const uint8_t* b, size_t n) {
  while (n) {
    const int w = usb_serial_jtag_write_bytes(b, n, portMAX_DELAY);
    if (w > 0) { b += w; n -= w; }
  }
}
#else
void tp_init() { uart_driver_install(UART_NUM_0, 8192, 4096, 0, nullptr, 0); }
int tp_read(uint8_t* b, size_t n, TickType_t to) { return uart_read_bytes(UART_NUM_0, b, n, to); }
void tp_write(const uint8_t* b, size_t n) {
  uart_write_bytes(UART_NUM_0, b, n);
  uart_wait_tx_done(UART_NUM_0, portMAX_DELAY);
}
#endif

bool read_exact(uint8_t* b, size_t n) {  // false on a 1 s stall mid-frame (host resends)
  while (n) {
    const int r = tp_read(b, n, pdMS_TO_TICKS(1000));
    if (r <= 0) return false;
    b += r;
    n -= r;
  }
  return true;
}

// ---------------------------------------------------------------- framing
uint8_t s_rx[hil::kHeaderLen + hil::kRawLen + 2];
uint8_t s_tx[hil::kHeaderLen + hil::kRespDumpLen + 2];
alignas(16) float s_x[kWinLen];

void send_frame(uint8_t type, const uint8_t* payload, size_t len) {
  memcpy(s_tx, hil::kMagic, 4);
  s_tx[4] = hil::kVersion;
  s_tx[5] = type;
  s_tx[6] = len & 0xFF;
  s_tx[7] = len >> 8;
  memcpy(s_tx + hil::kHeaderLen, payload, len);
  const uint16_t crc = crc16_ccitt(s_tx, hil::kHeaderLen + len);
  s_tx[hil::kHeaderLen + len] = crc & 0xFF;
  s_tx[hil::kHeaderLen + len + 1] = crc >> 8;
  tp_write(s_tx, hil::kHeaderLen + len + 2);
}

void send_error(uint16_t seq, uint8_t status) {
  const uint8_t p[3] = {static_cast<uint8_t>(seq & 0xFF), static_cast<uint8_t>(seq >> 8), status};
  send_frame(hil::kError, p, sizeof(p));
}

bool sync_magic() {  // slide over the stream until A5 5A 56 32
  size_t matched = 0;
  while (matched < 4) {
    uint8_t c;
    if (tp_read(&c, 1, portMAX_DELAY) != 1) continue;
    if (c == hil::kMagic[matched]) ++matched;
    else matched = (c == hil::kMagic[0]) ? 1 : 0;
  }
  return true;
}

template <typename T>
void put(uint8_t*& p, T v) {
  memcpy(p, &v, sizeof(T));
  p += sizeof(T);
}

void handle(uint8_t type, const uint8_t* payload) {
  uint16_t seq;
  memcpy(&seq, payload, 2);
  static float S[2][kSpecBins];
  static int8_t q[2 * kSpecBins];
  int8_t logits[kEdgeNumClasses];
  int64_t t0 = esp_timer_get_time(), t1 = t0;
  if (type == hil::kInferQ) {
    memcpy(q, payload + 2, sizeof(q));
  } else {
    memcpy(s_x, payload + 2, sizeof(s_x));
    dsp_cpw_compute(s_x, S, q);
    t1 = esp_timer_get_time();
  }
  if (!edge_infer_run(q, logits)) {
    send_error(seq, hil::kInferFail);
    return;
  }
  const int64_t t2 = esp_timer_get_time();

  float f[kEdgeNumClasses];
  for (int i = 0; i < kEdgeNumClasses; ++i) f[i] = (logits[i] - kEdgeOutputZeroPoint) * kEdgeOutputScale;
  float top1 = f[0], top2 = -1e30f;
  for (int i = 1; i < kEdgeNumClasses; ++i) {
    if (f[i] > top1) { top2 = top1; top1 = f[i]; }
    else if (f[i] > top2) top2 = f[i];
  }

  static uint8_t out[hil::kRespDumpLen];
  uint8_t* p = out;
  put(p, seq);
  put(p, hil::kOk);
  memcpy(p, logits, 3);
  p += 3;
  put(p, top1 - top2);
  put(p, static_cast<uint32_t>(t1 - t0));
  put(p, static_cast<uint32_t>(t2 - t1));
  put(p, static_cast<uint32_t>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
  put(p, static_cast<uint32_t>(heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL)));
  if (type == hil::kInferDump) {
    memcpy(p, S, sizeof(S));
    p += sizeof(S);
    memcpy(p, q, sizeof(q));
    p += sizeof(q);
  }
  send_frame(type | 0x80, out, p - out);
}
}  // namespace

void hil_serve_forever() {
  tp_init();
  for (;;) {
    sync_magic();
    memcpy(s_rx, hil::kMagic, 4);
    if (!read_exact(s_rx + 4, hil::kHeaderLen - 4)) continue;
    const uint8_t ver = s_rx[4], type = s_rx[5];
    const size_t len = s_rx[6] | (s_rx[7] << 8);
    const size_t want = type == hil::kInferQ ? hil::kQLen
                        : (type == hil::kInfer || type == hil::kInferDump) ? hil::kRawLen : 0;
    if (ver != hil::kVersion || want == 0 || len != want) {
      send_error(0, hil::kBadFrame);
      continue;
    }
    if (!read_exact(s_rx + hil::kHeaderLen, len + 2)) continue;
    const uint16_t crc = s_rx[hil::kHeaderLen + len] | (s_rx[hil::kHeaderLen + len + 1] << 8);
    if (crc != crc16_ccitt(s_rx, hil::kHeaderLen + len)) {
      send_error(0, hil::kBadCrc);
      continue;
    }
    handle(type, s_rx + hil::kHeaderLen);
  }
}
