#include "esp_attr.h"
#include "drv_adxl345.h"

#include <string.h>

#include "driver/gpio.h"
#include "esp_rom_sys.h"

// Registers (ADXL345 datasheet rev. G)
#define R_DEVID 0x00
#define R_BW_RATE 0x2C
#define R_POWER_CTL 0x2D
#define R_INT_ENABLE 0x2E
#define R_INT_MAP 0x2F
#define R_INT_SOURCE 0x30
#define R_DATA_FORMAT 0x31
#define R_DATAX0 0x32
#define R_FIFO_CTL 0x38
#define R_FIFO_STATUS 0x39
#define SPI_READ 0x80
#define SPI_MB 0x40

static spi_device_handle_t s_dev;
static TaskHandle_t s_notify;
static volatile uint32_t s_int1;
static int s_int1_pin = -1;

static void IRAM_ATTR int1_isr(void* arg) {
  BaseType_t hp = pdFALSE;
  s_int1++;
  if (s_notify) xTaskNotifyFromISR(s_notify, DRV_ADXL345_NOTIFY_INT1, eSetBits, &hp);
  if (hp) portYIELD_FROM_ISR();
}

static esp_err_t xfer(const uint8_t* tx, uint8_t* rx, size_t n) {
  spi_transaction_t t = {.length = n * 8, .tx_buffer = tx, .rx_buffer = rx};
  return spi_device_polling_transmit(s_dev, &t);
}

static esp_err_t wr(uint8_t reg, uint8_t val) {
  const uint8_t tx[2] = {reg, val};
  uint8_t rx[2];
  return xfer(tx, rx, 2);
}

static int rd(uint8_t reg) {
  const uint8_t tx[2] = {(uint8_t)(reg | SPI_READ), 0};
  uint8_t rx[2] = {0};
  return xfer(tx, rx, 2) == ESP_OK ? rx[1] : -1;
}

esp_err_t drv_adxl345_init(const drv_adxl345_cfg_t* c, TaskHandle_t notify_task, uint8_t* devid_out) {
  const spi_bus_config_t bus = {.mosi_io_num = c->mosi, .miso_io_num = c->miso, .sclk_io_num = c->sclk,
                                .quadwp_io_num = -1, .quadhd_io_num = -1, .max_transfer_sz = 16};
  esp_err_t e = spi_bus_initialize(c->host, &bus, SPI_DMA_DISABLED);
  if (e != ESP_OK) return e;
  const spi_device_interface_config_t dev = {.mode = 3, .clock_speed_hz = c->clk_hz, .spics_io_num = c->cs,
                                             .queue_size = 1, .cs_ena_posttrans = 1};
  if ((e = spi_bus_add_device(c->host, &dev, &s_dev)) != ESP_OK) return e;
  // Weakest pad drive (~5 mA) on the lines we drive: slower edges couple less into ADC1 (ACS712) and INT1.
  gpio_set_drive_capability(c->sclk, GPIO_DRIVE_CAP_0);
  gpio_set_drive_capability(c->mosi, GPIO_DRIVE_CAP_0);
  gpio_set_drive_capability(c->cs, GPIO_DRIVE_CAP_0);

  const int id = rd(R_DEVID);
  if (devid_out) *devid_out = (uint8_t)(id < 0 ? 0 : id);
  if (id != ADXL345_DEVID) return ESP_ERR_NOT_FOUND;

  e = wr(R_POWER_CTL, 0x00);                               // standby while configuring
  e |= wr(R_DATA_FORMAT, 0x0B);                            // 4-wire SPI, INT active high, FULL_RES, +-16 g
  e |= wr(R_BW_RATE, 0x0F);                                // 3200 Hz ODR, normal power
  e |= wr(R_FIFO_CTL, 0x00);                               // bypass: flush the FIFO
  e |= wr(R_FIFO_CTL, 0x80 | ADXL345_WATERMARK);           // stream mode, trigger -> INT1, watermark
  e |= wr(R_INT_MAP, 0x00);                                // all interrupts on INT1
  e |= wr(R_INT_ENABLE, 0x02);                             // watermark only
  if (e != ESP_OK) return ESP_FAIL;

  s_notify = notify_task;
  if (c->int1 >= 0) {
    // Pull-down: a loose INT1 wire reads 0 (no edges) instead of floating into an edge storm.
    const gpio_config_t io = {.pin_bit_mask = 1ULL << c->int1, .mode = GPIO_MODE_INPUT,
                              .pull_down_en = GPIO_PULLDOWN_ENABLE, .intr_type = GPIO_INTR_POSEDGE};
    gpio_config(&io);
    s_int1_pin = c->int1;
    gpio_install_isr_service(0);  // ESP_ERR_INVALID_STATE if already installed: fine
    gpio_isr_handler_add(c->int1, int1_isr, NULL);
  }
  (void)rd(R_INT_SOURCE);
  return wr(R_POWER_CTL, 0x08);  // measure
}

int drv_adxl345_fifo_entries(void) {
  const int s = rd(R_FIFO_STATUS);
  return s < 0 ? -1 : (s & 0x3F);
}

esp_err_t drv_adxl345_read_xyz(int16_t xyz[3]) {
  uint8_t tx[7] = {R_DATAX0 | SPI_READ | SPI_MB};
  uint8_t rx[7];
  const esp_err_t e = xfer(tx, rx, 7);
  for (int a = 0; a < 3; ++a) xyz[a] = (int16_t)(rx[1 + 2 * a] | (rx[2 + 2 * a] << 8));
  esp_rom_delay_us(5);  // datasheet: >= 5 us between FIFO pops
  return e;
}

uint32_t drv_adxl345_int1_count(void) { return s_int1; }

int drv_adxl345_int1_level(void) { return s_int1_pin < 0 ? -1 : gpio_get_level(s_int1_pin); }

void drv_adxl345_int1_enable(bool en) {
  if (s_int1_pin < 0) return;
  if (en) gpio_intr_enable(s_int1_pin);
  else gpio_intr_disable(s_int1_pin);
}

bool drv_adxl345_overrun(void) {
  const int s = rd(R_INT_SOURCE);
  return s >= 0 && (s & 0x01);
}
