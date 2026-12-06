#include "esp_attr.h"
#include "drv_inmp441.h"

#include "driver/i2s_std.h"

#define CHUNK 256

static i2s_chan_handle_t s_rx;
static volatile bool s_ovf;
static int32_t s_buf[CHUNK];

static bool IRAM_ATTR on_ovf(i2s_chan_handle_t h, i2s_event_data_t* e, void* u) {
  s_ovf = true;
  return false;
}

esp_err_t drv_inmp441_start(const drv_inmp441_cfg_t* c) {
  i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  esp_err_t e = i2s_new_channel(&cc, NULL, &s_rx);
  if (e != ESP_OK) return e;
  i2s_std_config_t sc = {
      .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(c->fs_hz),
      .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
      .gpio_cfg = {.mclk = I2S_GPIO_UNUSED, .bclk = c->bclk, .ws = c->ws, .dout = I2S_GPIO_UNUSED, .din = c->din},
  };
  sc.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
  if ((e = i2s_channel_init_std_mode(s_rx, &sc)) != ESP_OK) return e;
  const i2s_event_callbacks_t cbs = {.on_recv_q_ovf = on_ovf};
  i2s_channel_register_event_callback(s_rx, &cbs, NULL);
  return i2s_channel_enable(s_rx);
}

int drv_inmp441_read(int16_t* out, int n, uint32_t timeout_ms, bool* gap) {
  if (n > CHUNK) n = CHUNK;
  size_t got = 0;
  const esp_err_t e = i2s_channel_read(s_rx, s_buf, n * sizeof(int32_t), &got, timeout_ms);
  if (e != ESP_OK && e != ESP_ERR_TIMEOUT) return -1;
  const int k = (int)(got / sizeof(int32_t));
  for (int i = 0; i < k; ++i) out[i] = (int16_t)(s_buf[i] >> 16);  // 24-bit MSB-aligned -> top 16 bits
  *gap = s_ovf;
  s_ovf = false;
  return k;
}
