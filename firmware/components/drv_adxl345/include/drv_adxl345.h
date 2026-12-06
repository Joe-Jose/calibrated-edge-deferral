// ADXL345 over SPI (4-wire, mode 3), FIFO stream mode at 3.2 kHz ODR, +-16 g full resolution (3.9 mg/LSB).
#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "driver/spi_master.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ADXL345_DEVID 0xE5
#define ADXL345_FS_HZ 3200
#define ADXL345_WATERMARK 16  // FIFO entries per INT1 watermark (of 32)

typedef struct {
  spi_host_device_t host;  // SPI3_HOST (SPI2 is kept for the IIS3DWB)
  int sclk, mosi, miso, cs, int1;
  int clk_hz;              // <= 5 MHz; >= 2 MHz recommended at 3.2 kHz ODR
} drv_adxl345_cfg_t;

// Probes DEVID, configures 3.2 kHz / FULL_RES +-16 g / FIFO stream + watermark on INT1, starts measuring.
// The INT1 edge notifies `notify_task` (task notification) if it is not NULL.
esp_err_t drv_adxl345_init(const drv_adxl345_cfg_t* cfg, TaskHandle_t notify_task, uint8_t* devid_out);
int drv_adxl345_fifo_entries(void);           // 0..32, or -1 on SPI error
esp_err_t drv_adxl345_read_xyz(int16_t xyz[3]);  // pops one FIFO entry
bool drv_adxl345_overrun(void);               // reads (and clears) INT_SOURCE; true if the FIFO overran

#ifdef __cplusplus
}
#endif
