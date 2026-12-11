// Recording mode (plan §8.1): ADXL345 3.2 kHz x3, ACS712 ADC1 DMA, INMP441 I2S -> SNR1 frames on USB-Serial/JTAG.
// Acquisition tasks run on core 1; each encodes its own frames and writes them atomically under one link mutex.
// A sensor that fails to initialise is reported in the 1 Hz STATUS frame and the others keep streaming.
#include "sn_rig.h"

#include <stdio.h>
#include <string.h>

#include "driver/usb_serial_jtag.h"
#include "drv_acs712.h"
#include "drv_adxl345.h"
#include "drv_inmp441.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "nvs.h"
#include "nvs_flash.h"
#include "sdkconfig.h"
#include "sn_frame.h"

#define ADXL_FRAME 32          // samples x 3 axes per frame (10 ms)
#define ADXL_POLL_US 5000      // drain at least every 5 ms (16 samples = half the 32-entry FIFO), with or without INT1
#define ADXL_SPI_HZ 2000000    // >= 2 MHz at 3.2 kHz ODR (datasheet); 2 MHz + weak pad drive = less coupling into ADC1
#define ADXL_NOTIFY_TIMER (1u << 1)                            // DRV_ADXL345_NOTIFY_INT1 is bit 0
#define INT1_EXPECT_HZ (ADXL345_FS_HZ / ADXL345_WATERMARK)     // 200 real watermark edges/s
#define INT1_WIN_TICKS (1000000 / ADXL_POLL_US)                // INT1 health window: 1 s of timer ticks
#define INT1_RETRY_WIN 10                                      // after a storm, re-try INT1 every 10 windows (10 s)
#define MIC_FRAME 256          // 16 ms at 16 kHz
#define MIC_WARMUP_MS 100      // plan §5.1 warm-up discard (dev)

typedef struct {
  uint32_t seq, frames, gaps, tx_drop;
  int init_err;  // esp_err_t of the driver start (0 = streaming)
} ch_stat_t;

static SemaphoreHandle_t s_link;
static uint32_t s_boot_id;
static ch_stat_t s_st[6];
static const char* volatile s_int1_mode = "none";  // STATUS: live | dead | storm | trial | none
static volatile uint32_t s_int1_storms;

static uint32_t next_boot_id(void) {
  uint32_t id = 0;
  nvs_handle_t h;
  esp_err_t e = nvs_flash_init();
  if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    nvs_flash_erase();
    e = nvs_flash_init();
  }
  if (e == ESP_OK && nvs_open("sentinel", NVS_READWRITE, &h) == ESP_OK) {
    nvs_get_u32(h, "boot_id", &id);
    ++id;
    nvs_set_u32(h, "boot_id", id);
    nvs_commit(h);
    nvs_close(h);
    return id;
  }
  return esp_random() | 0x80000000u;  // NVS unavailable: random, top bit marks it
}

// Encodes and writes one frame; never blocks (a slow or absent host costs frames, visible as seq gaps), so a full
// TX ring cannot hold the link mutex while the ADXL345 FIFO fills. The write is all-or-nothing (byte ringbuffer).
static void send(uint8_t ch, uint8_t n_axes, uint8_t flags, uint64_t t0_us, uint32_t fs_mhz, uint16_t n,
                 const void* payload, size_t len, uint8_t* buf) {
  ch_stat_t* s = &s_st[ch];
  const sn_frame_hdr_t h = {.channel = ch, .n_axes = n_axes, .flags = flags, .boot_id = s_boot_id, .seq = s->seq++,
                            .t0_us = t0_us, .fs_mhz = fs_mhz, .n = n};
  const size_t total = sn_frame_encode(&h, payload, len, buf, SN_FRAME_MAX_LEN);
  if (!total) return;
  xSemaphoreTake(s_link, portMAX_DELAY);
  const int w = usb_serial_jtag_write_bytes(buf, total, 0);
  xSemaphoreGive(s_link);
  if (w == (int)total) s->frames++;
  else s->tx_drop++;
  if (flags & SN_FLAG_GAP) s->gaps++;
}

static void adxl_poll_cb(void* task) { xTaskNotify((TaskHandle_t)task, ADXL_NOTIFY_TIMER, eSetBits); }

static void adxl_task(void* arg) {
  static int16_t xyz[ADXL_FRAME][3];
  static uint8_t buf[SN_FRAME_HDR_LEN + sizeof(xyz) + SN_FRAME_TRL_LEN];
  const drv_adxl345_cfg_t cfg = {.host = SPI3_HOST, .sclk = CONFIG_SN_PIN_ADXL_SCLK, .mosi = CONFIG_SN_PIN_ADXL_MOSI,
                                 .miso = CONFIG_SN_PIN_ADXL_MISO, .cs = CONFIG_SN_PIN_ADXL_CS,
                                 .int1 = CONFIG_SN_PIN_ADXL_INT1, .clk_hz = ADXL_SPI_HZ};
  // Wake sources: the INT1 watermark edge and a periodic esp_timer. The timer is independent of the FreeRTOS tick
  // (100 Hz: a tick-based timeout cannot poll faster than 10 ms, the time the FIFO takes to fill).
  // Every SPI transaction couples into ADC1, so a wake only touches SPI when there is data to drain:
  // - INT1 live (1 s window holds 100..400 edges): drain iff the INT1 line is high (FIFO >= watermark). An INT1 wake
  //   with the line low is a glitch; a timer wake with the line high is a missed edge.
  // - INT1 dead (< 100 edges/s; the pull-down holds a loose wire low) or in trial: drain on the timer only.
  // - INT1 storm (> 400 edges/s, 2x the watermark rate): interrupt off, timer only, re-try every INT1_RETRY_WIN s.
  const esp_timer_create_args_t ta = {.callback = adxl_poll_cb, .arg = xTaskGetCurrentTaskHandle(), .name = "sn_adxl"};
  esp_timer_handle_t poll = NULL;
  uint8_t devid = 0;
  esp_err_t e = drv_adxl345_init(&cfg, xTaskGetCurrentTaskHandle(), &devid);
  if (e == ESP_OK && (e = esp_timer_create(&ta, &poll)) == ESP_OK) e = esp_timer_start_periodic(poll, ADXL_POLL_US);
  s_st[SN_CH_ADXL345].init_err = e;
  if (e != ESP_OK) vTaskDelete(NULL);
  const int64_t dt_us = 1000000 / ADXL345_FS_HZ;
  int fill = 0;
  uint8_t flags = 0;
  int64_t t0 = 0;
  const bool has_int1 = drv_adxl345_int1_level() >= 0;
  bool int1_on = has_int1, int1_live = false;
  uint32_t ticks = 0, retry = 0, edges0 = drv_adxl345_int1_count();
  s_int1_mode = has_int1 ? "trial" : "none";
  for (;;) {
    uint32_t bits = 0;
    xTaskNotifyWait(0, UINT32_MAX, &bits, portMAX_DELAY);
    const bool timer = bits & ADXL_NOTIFY_TIMER;
    if (timer && has_int1 && ++ticks == INT1_WIN_TICKS) {  // 1 s INT1 health window
      ticks = 0;
      const uint32_t c = drv_adxl345_int1_count(), edges = c - edges0;
      edges0 = c;
      if (int1_on && edges > 2 * INT1_EXPECT_HZ) {
        drv_adxl345_int1_enable(false);
        int1_on = int1_live = false;
        retry = INT1_RETRY_WIN;
        s_int1_storms++;
        s_int1_mode = "storm";
      } else if (int1_on) {
        int1_live = edges >= INT1_EXPECT_HZ / 2;
        s_int1_mode = int1_live ? "live" : "dead";
      } else if (--retry == 0) {
        drv_adxl345_int1_enable(true);
        int1_on = true;
        s_int1_mode = "trial";
      }
    }
    if (!(int1_live ? drv_adxl345_int1_level() > 0 : timer)) continue;  // nothing to drain: no SPI
    if (drv_adxl345_overrun()) flags |= SN_FLAG_GAP;
    const int k = drv_adxl345_fifo_entries();
    if (k < 0) continue;
    const int64_t t = esp_timer_get_time();  // ~ time of the newest FIFO entry
    for (int j = 0; j < k; ++j) {
      if (fill == 0) t0 = t - (int64_t)(k - 1 - j) * dt_us;
      drv_adxl345_read_xyz(xyz[fill]);
      if (++fill == ADXL_FRAME) {
        send(SN_CH_ADXL345, 3, flags, (uint64_t)t0, ADXL345_FS_HZ * 1000u, ADXL_FRAME, xyz, sizeof(xyz), buf);
        fill = 0;
        flags = 0;
      }
    }
  }
}

static void acs_task(void* arg) {
  static int16_t mv[ACS712_FRAME_SAMPLES];
  static uint8_t buf[SN_FRAME_HDR_LEN + sizeof(mv) + SN_FRAME_TRL_LEN];
  const drv_acs712_cfg_t cfg = {.gpio = CONFIG_SN_PIN_ACS712, .fs_hz = CONFIG_SN_ACS712_FS_HZ};
  s_st[SN_CH_ACS712].init_err = drv_acs712_start(&cfg);
  if (s_st[SN_CH_ACS712].init_err != ESP_OK) vTaskDelete(NULL);
  for (;;) {
    bool gap = false, uncal = false;
    const int k = drv_acs712_read_mv(mv, ACS712_FRAME_SAMPLES, 100, &gap, &uncal);
    if (k <= 0) continue;
    const int64_t t0 = esp_timer_get_time() - (int64_t)k * 1000000 / CONFIG_SN_ACS712_FS_HZ;
    const uint8_t flags = (gap ? SN_FLAG_GAP : 0) | (uncal ? SN_FLAG_UNCAL : 0);
    send(SN_CH_ACS712, 1, flags, (uint64_t)t0, CONFIG_SN_ACS712_FS_HZ * 1000u, (uint16_t)k, mv, k * 2, buf);
  }
}

static void mic_task(void* arg) {
  static int16_t pcm[MIC_FRAME];
  static uint8_t buf[SN_FRAME_HDR_LEN + sizeof(pcm) + SN_FRAME_TRL_LEN];
  const drv_inmp441_cfg_t cfg = {.bclk = CONFIG_SN_PIN_I2S_BCLK, .ws = CONFIG_SN_PIN_I2S_WS,
                                 .din = CONFIG_SN_PIN_I2S_DIN, .fs_hz = CONFIG_SN_INMP441_FS_HZ};
  s_st[SN_CH_INMP441].init_err = drv_inmp441_start(&cfg);
  if (s_st[SN_CH_INMP441].init_err != ESP_OK) vTaskDelete(NULL);
  bool gap = false;
  for (int skip = CONFIG_SN_INMP441_FS_HZ * MIC_WARMUP_MS / 1000; skip > 0;) {
    const int k = drv_inmp441_read(pcm, skip < MIC_FRAME ? skip : MIC_FRAME, 100, &gap);
    if (k > 0) skip -= k;
  }
  for (;;) {
    const int k = drv_inmp441_read(pcm, MIC_FRAME, 100, &gap);
    if (k <= 0) continue;
    const int64_t t0 = esp_timer_get_time() - (int64_t)k * 1000000 / CONFIG_SN_INMP441_FS_HZ;
    send(SN_CH_INMP441, 1, gap ? SN_FLAG_GAP : 0, (uint64_t)t0, CONFIG_SN_INMP441_FS_HZ * 1000u, (uint16_t)k, pcm,
         k * 2, buf);
  }
}

static void status_task(void* arg) {
  static char js[640];
  static uint8_t buf[SN_FRAME_HDR_LEN + sizeof(js) + SN_FRAME_TRL_LEN];
  static const char* names[] = {"status", "adxl345", "acs712", "inmp441"};
  for (;;) {
    vTaskDelay(pdMS_TO_TICKS(1000));
    int n = snprintf(js, sizeof(js), "{\"fw\":\"sentinel-stream-0.2\",\"boot_id\":%lu,\"up_us\":%lld,"
                     "\"heap_int\":%u,\"adxl_int1\":%lu,\"adxl_int1_mode\":\"%s\",\"adxl_int1_storms\":%lu,"
                     "\"pins\":{\"adxl\":[%d,%d,%d,%d,%d],\"acs\":%d,\"i2s\":[%d,%d,%d]},\"ch\":{",
                     (unsigned long)s_boot_id, (long long)esp_timer_get_time(),
                     (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                     (unsigned long)drv_adxl345_int1_count(), s_int1_mode, (unsigned long)s_int1_storms,
                     CONFIG_SN_PIN_ADXL_CS,
                     CONFIG_SN_PIN_ADXL_SCLK, CONFIG_SN_PIN_ADXL_MOSI, CONFIG_SN_PIN_ADXL_MISO, CONFIG_SN_PIN_ADXL_INT1,
                     CONFIG_SN_PIN_ACS712, CONFIG_SN_PIN_I2S_BCLK, CONFIG_SN_PIN_I2S_WS, CONFIG_SN_PIN_I2S_DIN);
    for (int c = 1; c <= 3 && n < (int)sizeof(js); ++c)
      n += snprintf(js + n, sizeof(js) - n, "%s\"%s\":{\"init\":\"%s\",\"frames\":%lu,\"gaps\":%lu,\"tx_drop\":%lu}",
                    c > 1 ? "," : "", names[c], esp_err_to_name(s_st[c].init_err), (unsigned long)s_st[c].frames,
                    (unsigned long)s_st[c].gaps, (unsigned long)s_st[c].tx_drop);
    if (n < (int)sizeof(js)) n += snprintf(js + n, sizeof(js) - n, "}}");
    if (n >= (int)sizeof(js)) n = sizeof(js) - 1;
    send(SN_CH_STATUS, 0, 0, (uint64_t)esp_timer_get_time(), 0, (uint16_t)n, js, n, buf);
  }
}

void sn_rig_stream_forever(void) {
  s_boot_id = next_boot_id();
  printf("STREAM READY boot_id %lu (binary SNR1 frames follow; logs off)\n", (unsigned long)s_boot_id);
  fflush(stdout);
  vTaskDelay(pdMS_TO_TICKS(50));
  esp_log_level_set("*", ESP_LOG_NONE);
  usb_serial_jtag_driver_config_t uc = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
  uc.tx_buffer_size = 16384;
  uc.rx_buffer_size = 256;
  usb_serial_jtag_driver_install(&uc);
  s_link = xSemaphoreCreateMutex();
  xTaskCreatePinnedToCore(adxl_task, "sn_adxl", 4096, NULL, 12, NULL, 1);
  xTaskCreatePinnedToCore(acs_task, "sn_acs", 4096, NULL, 11, NULL, 1);
  xTaskCreatePinnedToCore(mic_task, "sn_mic", 4096, NULL, 10, NULL, 1);
  xTaskCreatePinnedToCore(status_task, "sn_status", 4096, NULL, 5, NULL, 0);
  for (;;) vTaskDelay(portMAX_DELAY);
}
