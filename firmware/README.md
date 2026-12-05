# V2 Edge firmware (ESP32-S3 N16R8, ESP-IDF v5.5)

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
