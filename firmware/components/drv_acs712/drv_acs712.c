#include "esp_attr.h"
#include "drv_acs712.h"

#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_cali_scheme.h"
#include "esp_adc/adc_continuous.h"

#define BYTES_PER_SAMPLE SOC_ADC_DIGI_RESULT_BYTES

static adc_continuous_handle_t s_adc;
static adc_cali_handle_t s_cali;
static volatile bool s_ovf;
static uint8_t s_raw[ACS712_FRAME_SAMPLES * BYTES_PER_SAMPLE];
static adc_continuous_data_t s_parsed[ACS712_FRAME_SAMPLES];

static bool IRAM_ATTR on_ovf(adc_continuous_handle_t h, const adc_continuous_evt_data_t* e, void* u) {
  s_ovf = true;
  return false;
}

esp_err_t drv_acs712_start(const drv_acs712_cfg_t* c) {
  adc_unit_t unit;
  adc_channel_t ch;
  esp_err_t e = adc_continuous_io_to_channel(c->gpio, &unit, &ch);
  if (e != ESP_OK || unit != ADC_UNIT_1) return ESP_ERR_INVALID_ARG;  // ADC2 contends with Wi-Fi

  const adc_continuous_handle_cfg_t hc = {.max_store_buf_size = 8 * sizeof(s_raw), .conv_frame_size = sizeof(s_raw)};
  if ((e = adc_continuous_new_handle(&hc, &s_adc)) != ESP_OK) return e;
  adc_digi_pattern_config_t pat = {.atten = ADC_ATTEN_DB_12, .channel = ch, .unit = ADC_UNIT_1,
                                   .bit_width = SOC_ADC_DIGI_MAX_BITWIDTH};
  const adc_continuous_config_t cc = {.pattern_num = 1, .adc_pattern = &pat, .sample_freq_hz = c->fs_hz,
                                      .conv_mode = ADC_CONV_SINGLE_UNIT_1, .format = ADC_DIGI_OUTPUT_FORMAT_TYPE2};
  if ((e = adc_continuous_config(s_adc, &cc)) != ESP_OK) return e;
  const adc_continuous_evt_cbs_t cbs = {.on_pool_ovf = on_ovf};
  adc_continuous_register_event_callbacks(s_adc, &cbs, NULL);

  const adc_cali_curve_fitting_config_t cal = {.unit_id = ADC_UNIT_1, .chan = ch, .atten = ADC_ATTEN_DB_12,
                                               .bitwidth = ADC_BITWIDTH_12};
  if (adc_cali_create_scheme_curve_fitting(&cal, &s_cali) != ESP_OK) s_cali = NULL;
  return adc_continuous_start(s_adc);
}

int drv_acs712_read_mv(int16_t* mv, int max, uint32_t timeout_ms, bool* gap, bool* uncal) {
  uint32_t got = 0, n = 0;
  if (max > ACS712_FRAME_SAMPLES) max = ACS712_FRAME_SAMPLES;
  const esp_err_t e = adc_continuous_read(s_adc, s_raw, max * BYTES_PER_SAMPLE, &got, timeout_ms);
  if (e == ESP_ERR_TIMEOUT) return 0;
  if (e != ESP_OK || adc_continuous_parse_data(s_adc, s_raw, got, s_parsed, &n) != ESP_OK) return -1;
  int k = 0;
  for (uint32_t i = 0; i < n; ++i) {
    if (!s_parsed[i].valid) continue;
    int v;
    if (!s_cali || adc_cali_raw_to_voltage(s_cali, (int)s_parsed[i].raw_data, &v) != ESP_OK)
      v = (int)(s_parsed[i].raw_data * 3100u / 4095u);
    mv[k++] = (int16_t)v;
  }
  *gap = s_ovf;
  s_ovf = false;
  *uncal = s_cali == NULL;
  return k;
}
