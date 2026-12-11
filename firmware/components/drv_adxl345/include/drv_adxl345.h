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
#define DRV_ADXL345_NOTIFY_INT1 (1u << 0)  // task-notification bit set by the INT1 ISR (eSetBits)

typedef struct {
  spi_host_device_t host;  // SPI3_HOST (SPI2 is kept for the IIS3DWB)
  int sclk, mosi, miso, cs, int1;  // int1 < 0: no INT1 (poll only)
  int clk_hz;              // <= 5 MHz; >= 2 MHz recommended at 3.2 kHz ODR
} drv_adxl345_cfg_t;

// Probes DEVID, configures 3.2 kHz / FULL_RES +-16 g / FIFO stream + watermark on INT1, starts measuring.
// SCLK/MOSI/CS get the weakest pad drive; INT1 gets the internal pull-down.
// A rising INT1 edge sets DRV_ADXL345_NOTIFY_INT1 in `notify_task`'s notification value if it is not NULL.
esp_err_t drv_adxl345_init(const drv_adxl345_cfg_t* cfg, TaskHandle_t notify_task, uint8_t* devid_out);
int drv_adxl345_fifo_entries(void);           // 0..32, or -1 on SPI error
esp_err_t drv_adxl345_read_xyz(int16_t xyz[3]);  // pops one FIFO entry
bool drv_adxl345_overrun(void);               // reads (and clears) INT_SOURCE; true if the FIFO overran
uint32_t drv_adxl345_int1_count(void);        // INT1 rising edges seen since init (0 => INT1 not reaching the pin)
int drv_adxl345_int1_level(void);             // INT1 pin level now: 1 = FIFO >= watermark, 0, or -1 if no INT1
void drv_adxl345_int1_enable(bool en);        // gate the INT1 interrupt (edge-storm fallback); no-op without INT1

#ifdef __cplusplus
}
#endif
