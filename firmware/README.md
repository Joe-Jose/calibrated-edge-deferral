# V2 Edge firmware (ESP32-S3-DevKitC-1 v1.1, WROOM-1-N8R8, ESP-IDF v5.5)

V2 DSP (13.333 kHz CPW, `cfg_hash=bde0c8c792c9`) + fold-0 INT8 TFLite Micro model, boot self-test, Mode A HIL protocol.

| File | Role |
|---|---|
| `main/dsp_cpw.cc` | 4096 raw samples -> S (2x128) -> int8 input (port of `ml/src/dsp/features.py`, profile `v2`) |
| `main/edge_infer.cc` | TFLM runner, model copied to internal SRAM, `MicroMutableOpResolver<5>`, 64 KB arena |
| `main/hil_protocol.cc` | framed binary protocol (spec in `main/hil_protocol.h`) on the console port |
| `main/dsp_v2_config.h` | DSP constants generated from `experiment.yaml` (committed) |
| `main/golden_selftest_data.h` | 3 golden windows for the boot self-test (generated, gitignored; build skips the test without it) |
| `tests/v2_golden.npz` | 20 fold-0 OOF train windows (generated, gitignored) |
| `tools/hil_verify.py` | host side: streams the golden windows, checks parity |

Regenerate fixtures (train split, fold-0 OOF bearings K001/KA04/KI16 only): `python -m ml.tools.export_v2_golden`

## Build (PowerShell with the ESP-IDF v5.5.6 environment loaded)

```powershell
idf.py build                  # default = QEMU/offline config: UART0 console, no PSRAM
idf.py size
idf.py qemu monitor           # boot self-test prints SELFTEST ... PASS/FAIL, then HIL READY
```

Physical board (native USB-Serial/JTAG console + Octal PSRAM), separate build dir and sdkconfig:

```powershell
idf.py -B build_hw '-DSDKCONFIG=sdkconfig.hw' '-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.hw' build
idf.py -B build_hw '-DSDKCONFIG=sdkconfig.hw' -p COMx flash
```

## HIL parity

QEMU (UART0 on TCP; QEMU waits for the client before booting):

```powershell
qemu-system-xtensa -M esp32s3 -m 32M -drive file=build/qemu_flash.bin,if=mtd,format=raw `
  -drive file=build/qemu_efuse.bin,if=none,format=raw,id=efuse -global driver=nvram.esp32s3.efuse,property=drive,value=efuse `
  -global driver=timer.esp32s3.timg,property=wdt_disable,value=true -display none -monitor none `
  -serial tcp:127.0.0.1:5555,server=on,wait=on
python firmware/tools/hil_verify.py --port socket://127.0.0.1:5555 --wait-ready
```

(`build/qemu_flash.bin` / `qemu_efuse.bin` are created by `idf.py qemu`.) Real board: `--port COMx` (reset the board
after opening the port if you use `--wait-ready`). Host framing tests: `pytest firmware/tools`.

QEMU timings are not real 240 MHz latency; latency is TBD on real hardware.

## Sentinel recording mode (Phase A / M1)

New components in `components/` (plan §7): `sn_frame` (pure logic, all builds, `STREAM SELFTEST`), and the
hardware-only `drv_adxl345`, `drv_acs712`, `drv_inmp441`, `sn_rig` (compiled only with `CONFIG_SENTINEL_HW`, which
`sdkconfig.defaults.hw` sets). The QEMU build is unchanged apart from the extra `STREAM SELFTEST` line.

```powershell
idf.py -B build_stream '-DSDKCONFIG=sdkconfig.stream' '-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.hw;sdkconfig.defaults.stream' build
idf.py -B build_stream '-DSDKCONFIG=sdkconfig.stream' -p COMx flash
```

Boot runs the self-tests, prints `STREAM READY`, then sends SNR1 frames (layout: `sentinel/rig/frame.py`) on the
native USB port: ADXL345 3 x int16 @ 3.2 kHz (32/frame), ACS712 ADC-pin mV @ 10 kHz (256/frame), INMP441 top-16-bit
@ 16 kHz (256/frame), plus a 1 Hz JSON STATUS frame (per-sensor init result, frames, gaps, TX drops). A sensor that
fails to start is reported in STATUS and the others keep streaming. Host: `python -m sentinel.rig.record` /
`python -m sentinel.rig.viewer` (see `sentinel/README.md`). Pins are Kconfig options (`menuconfig` -> Sentinel).

### Board

ESP32-S3-DevKitC-1 **v1.1** with ESP32-S3-WROOM-1-**N8R8**: 8 MB quad flash (`CONFIG_ESPTOOLPY_FLASHSIZE_8MB`,
QIO), 8 MB octal PSRAM (`CONFIG_SPIRAM_MODE_OCT`, hardware builds only). Partition table: IDF
`partitions_singleapp_large.csv` (nvs 24 KB, phy 4 KB, factory 1.5 MB); no custom `partitions.csv` yet.
Two USB-C connectors: **"USB"** = native USB-Serial/JTAG (GPIO19/20): the SNR1 stream and HIL port, also flashes;
**"UART"** = USB-to-UART bridge on UART0 (GPIO43/44): boot ROM log / flashing.

### Pin map (M1, DevKitC-1 v1.1 / N8R8)

Rules (plan §3.5): analog only on ADC1 (GPIO1-10); GPIO26-32 are flash and GPIO33-37 octal PSRAM (35/36/37 are
on header J3 but unusable on N8R8); avoid strapping GPIO0/3/45/46;
GPIO19/20 are native USB (stream port); GPIO43/44 stay UART0 (COM port, flashing); GPIO38 is the v1.1 RGB LED
(GPIO48 on v1.0), both left free; GPIO15/16 (XTAL_32K) are free because the DevKitC-1 fits no 32 kHz crystal;
GPIO39-42 (JTAG pads) are free because JTAG runs over the native USB. Every pin below is on a header:
J1 = left row (3V3, 3V3, RST, 4, 5, 6, 7, **15, 16, 17, 18**, 8, 3, 46, 9, 10, 11, 12, 13, 14, 5V, GND),
J3 = right row (GND, 43, 44, **1**, 2, **42, 41, 40**, 39, 38, 37, 36, 35, 0, 45, 48, 47, **21**, 20, 19, GND, GND).
The ADXL345 SPI lines are four adjacent J1 pins, the INMP441 three adjacent J3 pins.

| Device | Device pin | ESP32-S3 | Peripheral | Notes |
|---|---|---|---|---|
| ADXL345 | VCC / GND | 3V3 / GND | | GY-291 style breakout |
| | CS | GPIO15 | SPI3 CS | CS low = SPI mode |
| | SCL (SCLK) | GPIO16 | SPI3 SCLK | 2 MHz, mode 3; SCLK/MOSI/CS at the weakest pad drive (ADC1 coupling) |
| | SDA (SDI) | GPIO17 | SPI3 MOSI | |
| | SDO | GPIO18 | SPI3 MISO | |
| | INT1 | GPIO21 | GPIO (FIFO watermark), internal pull-down | INT2 not connected. Optional: a 5 ms timer drains the FIFO when INT1 is dead or storming (STATUS `adxl_int1_mode`) |
| INMP441 | VDD / GND | 3V3 / GND | | |
| | L/R | GND | | left slot |
| | SCK | GPIO40 | I2S0 BCLK | 16 kHz x 64 = 1.024 MHz |
| | WS | GPIO41 | I2S0 WS | |
| | SD | GPIO42 | I2S0 DIN | |
| ACS712-5A | VCC / GND | 5V (VBUS) / GND | | ~10 mA; 185 mV/A, zero at VCC/2 |
| | OUT -> 10 k -> node -> 47 k -> GND | node = GPIO1 | ADC1_CH0, 12 dB atten | maps +-5 A to 1.30-2.82 V; 10 nF from GPIO1 to GND |
| | FILTER (C_F) | 47 nF to GND | | ~2 kHz pole; many breakouts ship 1 nF: replace or parallel |
| | IP+ / IP- | in series with one motor phase lead | | high-current side: isolated from the logic side |
| INA219 | VIN+ / VIN- | in series with the node's 5 V input | | measures the whole node (plan §8.5) |
| | SDA / SCL / VCC / GND | **independent logger** (2nd MCU or USB-I2C bridge) | | never read by the node (it would stop it sleeping) |
| Reserved: IIS3DWB (M3) | CS / SCLK / MOSI / MISO / INT1 | GPIO10 / 12 / 11 / 13 / 14 | SPI2 (IOMUX pins) | own SPI host, plan §3.5 |
| Reserved: IR tach | OUT | GPIO47 | MCPWM capture | ground truth only, never a runtime input |
| Reserved: bus voltage / INA180 | | GPIO2 / GPIO4 | ADC1_CH1 / ADC1_CH3 | optional, plan §3.5 |

Free after this map: GPIO5-9, 39, 48 (and 38 if the LED is not used).
