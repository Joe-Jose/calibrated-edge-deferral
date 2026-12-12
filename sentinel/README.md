# Sentinel base station (`sentinel/`)

Spec: `docs/SENTINEL_PLAN.md`. Phase A (M1) contents:

| Path | Role |
|---|---|
| `config/sentinel.yaml` | every (dev)/(fixed) constant used so far (frozen at M4, §8.8) |
| `rig/frame.py` | SNR1 frame format: encoder, resynchronising parser, `read_file()`; mirror of `firmware/components/sn_frame` |
| `rig/session.py` | creates `data/rig/<id>/session.json` (label `dev`/`report` required; `report` needs `FREEZE_M4.json`) |
| `rig/record.py` | recording mode: serial / MQTT / synth / replay -> `data/rig/<id>/stream.bin` + `record_summary.json` |
| `rig/viewer.py` | live matplotlib scope: waveforms, FFTs, virtual-tach RPM trace |
| `rig/synth.py` | synthetic node emitting the exact firmware frames (pipeline checks; never rig data) |
| `rig/sources.py` | byte sources (pyserial, paho-mqtt, synth, replay) |
| `dsp/vtach.py` | virtual tach float reference (§4.1): harmonic-sum search, parabolic refinement, confidence |
| `basestation/broker/mosquitto.conf` | local broker config (password file gitignored) |

## Before wiring: verify the pipeline

```powershell
python -m sentinel.rig.viewer --synth --ramp                 # live scope on the synthetic node
python -m sentinel.rig.session --new --label dev --id synth_check --notes "synthetic pipeline check"
python -m sentinel.rig.record --session synth_check --synth --ramp --seconds 30 --view
python -m sentinel.rig.viewer --replay data/rig/synth_check/stream.bin
pytest sentinel/tests
```

Synthetic sessions are `dev` only (the recorder refuses synth/replay into a `report` session). Delete
`data/rig/synth_check/` afterwards so it is never mistaken for rig data.

## Bench bring-up and calibration (`sentinel/calibrate.py`)

```powershell
python -m sentinel.calibrate --port COM7                # board still, motor OFF: ADXL345 check + ACS712 zero
python -m sentinel.calibrate --port COM7 --only adxl    # re-check the accelerometer only
```

Checks (limits in `config/sentinel.yaml` `bringup:`): sensor init + 0 seq gaps + 0 device overruns, fs within 5%,
ADXL345 |g| 0.85-1.15 g within 15 deg of Z, per-axis RMS noise; ACS712 pin mean in range and within 150 mV of
nominal, motor-off noise below 100 mA. The ACS712 zero is written to `data/rig/cal_acs712.json` only if every
ACS712 check passes (`--force` overrides). `record.py` and `viewer.py` load it automatically (`--cal` to choose another
file), and the recorder copies it into each session directory. Redo it after any change to the ACS712 supply,
divider or wiring. INMP441: the signal varies (an unwired I2S input streams zeros and fails) and at most 0.1% of
samples clip. Until the mic is wired, run `--only adxl` and `--only acs712`.

## With the node (recording-mode firmware, `firmware/README.md`)

```powershell
python -m sentinel.rig.session --new --label dev --notes "M1 bring-up, sensors on bench"
python -m sentinel.rig.record --session <id> --port COM7 --view     # native USB port of the S3
```

`record_summary.json` reports, per channel, frames, `seq_gaps` (frames lost in transit), `gap_flags` (device-side
FIFO/DMA overruns), `reboots` (node restarts; seq restarts too, so `seq_gaps` cannot show them) and `fs_measured`
from device timestamps. Gate G-M1 needs 0 / 0 / 0 over 30 min.

## MQTT (optional for M1; the node's Wi-Fi uplink is M3)

```powershell
pip install -r sentinel/requirements.txt          # paho-mqtt
winget install EclipseFoundation.Mosquitto        # or the installer from mosquitto.org
mosquitto_passwd -c sentinel/basestation/broker/passwd basestation
mosquitto -c sentinel/basestation/broker/mosquitto.conf -v
python -m sentinel.rig.synth --mqtt localhost --rpm 3000           # publishes sentinel/synth-01/raw
python -m sentinel.rig.viewer --mqtt localhost
```

Every MQTT `raw` message holds one SNR1 frame (the same bytes as on USB).

## Virtual tach

`RPM = 60 f_e / 7`, computed on 2048-sample frames at 10 kHz (Δf_e = 4.88 Hz); valid iff confidence ≥ 12 dB and
I_rms ≥ I_off. ACS712 samples arrive as ADC-pin mV; `mv_to_amps` undoes the 10k/47k divider and the 2.5 V zero
(replace `acs712.vcc_zero_mv` with the motor-off measurement at M1). The IR tach is ground truth only.
