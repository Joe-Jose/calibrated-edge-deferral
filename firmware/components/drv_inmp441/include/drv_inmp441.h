// INMP441 I2S MEMS microphone: I2S0 standard (Philips) RX, mono left (L/R pin to GND), 24-bit in 32-bit slots.
// Sensor channel only (plan §1 rule 2): no playback path exists or will be added.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int bclk, ws, din;
  uint32_t fs_hz;
} drv_inmp441_cfg_t;

esp_err_t drv_inmp441_start(const drv_inmp441_cfg_t* cfg);
// Reads n samples (top 16 of the 24 bits) into out; returns the count, or -1 on error. *gap: RX queue overflowed.
int drv_inmp441_read(int16_t* out, int n, uint32_t timeout_ms, bool* gap);

#ifdef __cplusplus
}
#endif
