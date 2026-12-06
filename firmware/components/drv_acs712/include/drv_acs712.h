// ACS712 phase current on ADC1 continuous (DMA). Outputs millivolts at the ADC pin (after the 10k/47k divider);
// conversion to amps and the motor-off zero offset are applied on the host / in sn_vtach (plan §4.1 step 7).
#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ACS712_FRAME_SAMPLES 256

typedef struct {
  int gpio;          // ADC1 pin, GPIO1..10
  uint32_t fs_hz;    // continuous sample rate
} drv_acs712_cfg_t;

esp_err_t drv_acs712_start(const drv_acs712_cfg_t* cfg);
// Blocks for up to timeout_ms; returns the number of samples written to mv (<= max), or -1 on error.
// *gap is set if the driver pool overflowed since the last call; *uncal if no ADC calibration scheme was available.
int drv_acs712_read_mv(int16_t* mv, int max, uint32_t timeout_ms, bool* gap, bool* uncal);

#ifdef __cplusplus
}
#endif
