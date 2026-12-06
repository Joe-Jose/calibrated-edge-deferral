# Phase 2: Plug-and-Learn Machine Stethoscope

Status: plan approved 2026-12-05 (Direction B+C). Supersedes PHASE1_SPEC §14.1 (Fault or Fixture?) and §14.3 (energy protocol); §14.2/§14.4/§14.5 and their results (§14.6) stand. Demo target: a 5–10 min live viva plus an expo table, late Jan 2027. Solo build, ~15–20 h/week.

## 0. The pitch
Clip the node onto any motor and press **COMMISSION**. It learns that machine's healthy signature on the ESP32-S3:
- in **60 s** (report mode, ~1% false-alarm budget), or
- in **15–20 s** (viva mode, ~3–5%).

After that the node:
- raises an alarm when something changes;
- shows *which frequencies* changed;
- asks **bearing physics** for a second opinion, and the physics says when it *cannot* tell;
- lets you **listen** to the machine.

**Why this design** (our own evidence):
1. **Models learn the machine.** Phase 1 confirmed G-M (bearing-ID probe 0.99) and gave a P1-C negative result. A pre-trained network is not enough on an unseen machine.
2. **A one-knob physics rule ties the CNN** (PHASE1_SPEC §14.6.2). The rule scores 0.666 vs the CNN's 0.679 at 13.3 kHz, and beats it at 3.2 kHz (0.631 vs 0.502) and 6.67 kHz. So physics is a fair second opinion, not a gimmick.
3. **Physics can be blind.** On PU's bearing the fault lines sit on shaft harmonics (§14.6.1), so the physics panel must know when it cannot answer.

## 1. What the examiners see
Demo script, 5–10 min:
1. **Rig running.** The laptop shows the live spectrum and envelope spectrum (the repetition pattern of impacts), with shaft and fault-line markers from the speed sensor. Laptop audio plays the machine.
2. **The "pre-trained network" panel.** It shows the deployed PU fold-0 INT8 CNN, as-is, guessing on a machine it has never seen. This is the motivation, not a claim.
3. **COMMISSION** (fast mode for the viva). A progress bar runs, then "Normal learned. False-alarm budget X%" (the achievable budget is shown).
4. **Imbalance.** Clip an M3 screw onto the disc. The deviation map lights up at 1×, physics says "imbalance", and the alarm fires. Remove the screw and everything returns to normal.
5. **Looseness.** Loosen one block bolt. Harmonics rise and physics says "looseness / misalignment".
6. **Damaged bearing.** Swap the sensor plate onto the pre-notched KP08 test block (or swap blocks).
   - Plug-and-learn alarms on *any* swap, because a remount changes the fixture.
   - Physics arbitrates: only a damaged bearing puts energy on its fault lines. You can also hear it click.
7. **Speed knob** *(only if the KP08 geometry check allows it, §5)*. Turn the speed and the physics panel greys out ("lines collide with shaft harmonics") and becomes confident again as they separate.
8. **One results slide:**
   - measured false-alarm rate in both modes;
   - detection per fault and severity;
   - IIS3DWB vs ADXL345;
   - real latency and INA219 energy;
   - 0-LSB silicon verification.

**Expo loop:** a "replay" mode streams recorded sessions through the ESP32 over the existing HIL serial link (Mode A). This is the demo backup if the table vibrates or the rig misbehaves.

## 2. What we claim and what we don't
**Claims, each backed by a measured number:**
1. On-device commissioning with a distribution-free false-alarm threshold. We report the *measured* false-alarm rate on separate healthy runs in both modes.
2. Detection of seeded faults (imbalance, looseness, outer-race notch) with latency.
3. A physics second opinion that abstains when lines are unresolvable.
4. Wideband vs cheap sensor on the same plate, same sessions.
5. A bit-exact edge pipeline: int16 → ÷2 → CPW → INT8.
6. Real latency and active-phase energy.

**Not claimed:**
- Accuracy on unseen bearings or machines without commissioning.
- Generalisation from 2–3 seeded bearings.
- Battery life, sleep current or Wi-Fi energy.
- "First" anything, until a literature check is done (on-device anomaly detection and wake-up sensing have prior work; the defensible claim is the combination plus evidence).

## 3. Architecture
```
IIS3DWB (26.667 kHz, SPI+FIFO) --> Decim2 ÷2 (bit-exact, done) --+
ADXL345 (3.2 kHz, SPI)  ---------------------------------------+--> CPW DSP (done) --> S (2x128) + log powers
Speed sensor (GPIO ISR) --> f_r                                 |       |-> Plug-and-Learn: score, deviation map, alarm
                                                                |       |-> Physics: imbalance / looseness / bearing lines + resolvability
                                                                |       '-> PU INT8 CNN panel (done, 0-LSB)
                                    ESP32-S3 N16R8 --USB serial--> Laptop app (pyqtgraph + sounddevice): panels, audio, recording
                                                                    RTX 3080: offline analysis, figures, stretch models
```
**Device side:**
- Two SPI hosts, one per sensor, both streaming continuously. INA219 on I²C.
- One window = 4096 samples at 13.333 kHz (307 ms; the V2 recipe) or 1024 at 3.2 kHz (320 ms; the `v2_3k2` recipe).

**Laptop side:**
- One Python app; no web stack.
- Audio: resample 13.333 kHz × 18/5 = exactly 48 kHz (3.2 kHz × 15).
- Records raw streams plus device outputs to `data/rig/<session>/` with metadata: speed, fault, severity, block ID, plate-mount count.
- First M1 task: add `data/rig/` to `.gitignore`.

## 4. Plug-and-Learn (v1; frozen at the end of M2, before any M4 report session)
**Features per window:**
- S (2×128) from the existing CPW DSP;
- plus log total raw power and log total envelope power.

S is z-scored per window, so absolute level would otherwise be invisible. On the same machine, level is informative.

**Fit:**
- Per-feature mean μ and spread σ (with a floor σ_min) over the fit windows.
- Fit windows may overlap by 50%.

**Score:**
- z = (x − μ) / max(σ, σ_min).
- score = mean of the **8 largest** z². Top-k, so a single narrowband change such as 1× is not diluted across 258 features.
- The z vector is the **deviation map** shown in the UI.

**Threshold (split conformal):**
- Calibration windows are non-overlapping and come after the fit windows.
- τ = the ⌈(n_cal + 1)(1 − α)⌉-th smallest calibration score.
- If that index exceeds n_cal, the requested α is unattainable and the UI shows the achievable 1/(n_cal + 1).

| Mode | Fit | Calibrate | n_cal (307 ms windows) | Achievable α |
|---|---|---|---|---|
| Report (60 s) | ~29 s | ~31 s | ≥ 99 | 1% |
| Viva, 20 s | 10 s | 10 s | ~32 | ~3% |
| Viva, 15 s | 7.5 s | 7.5 s | ~24 | ~4% |

**Caveat:** windows from one continuous run are time-correlated, so the guarantee is approximate. The **measured** false-alarm rate on separate healthy runs is the number we report.

**Alarm rule:** raise when ≥ 3 of the last 5 windows exceed τ; clear when ≤ 1 of the last 5 do.

**Speed:**
- The commissioned speed is stored. If the live speed is more than ±3% away, the UI shows "outside commissioned speed: recommission or pick a speed bank" instead of alarming.
- Speed banks: commission once per demo speed, up to 4 banks.

**Remount or maintenance:** an alarm after any swap is expected. Physics arbitrates, and the UI offers "recommission".

**Tuning:**
- Allowed only on healthy recordings and sessions labelled `dev`.
- Never on `report` sessions.
- k, the alarm rule, σ_min and the speed tolerance are frozen before M4.

## 5. Physics panel
**Inputs:**
- f_r from the speed sensor.
- KP08 insert geometry (ball count, ball diameter, pitch diameter), measured from the **sacrificed** block.
- `ml/src/dsp/bearing_physics.py` gets a `KP08` entry plus ball-spin and cage frequencies.

**Rules** (fixed at the end of M2 on `dev` sessions):

| Rule | Evidence | Threshold |
|---|---|---|
| Imbalance | 1× amplitude above the commissioned baseline | ratio, e.g. +6 dB |
| Looseness / misalignment | rise at 2×, 3× and higher shaft harmonics | per-harmonic ratio vs baseline |
| Bearing (outer / inner) | the §14.4 envelope rule, ported to C++, with KP08 orders and live f_r | from the commissioning calibration windows (e.g. 99th percentile of max(s_OR, s_IR)), not from PU |

**Abstention:** `bearing_physics.resolvability()` runs live at the current f_r. If a fault line is closer to a shaft harmonic than slip plus 2 bins, the bearing verdict is "can't separate at this speed".
- The physics panel may use a longer envelope FFT than the CNN window, e.g. 16,384 points = 1.23 s (PSRAM is available), to improve resolution.

**Speed-knob demo hook (conditional):** it goes in the demo **only if**, once the sacrificed KP08 has been measured, the rig's speed range has **both**:
- a band where the bearing lines are resolvable, **and**
- a band where they collide.

Otherwise the panel still abstains when needed, but the knob is not a highlight.

## 6. PU CNN panel
- The deployed fold-0 INT8 model, unchanged, with outputs shown as-is.
- It exists to show the machine-shift problem live, not to be graded.
- PU stays **closed**: P1-C terminal rule; no new PU scores, thresholds or tuning. Plug-and-learn and physics are developed on rig and synthetic data only.

## 7. Latency and energy (carries the §14.3 scope)
**Latency:** real latency per stage (decimation, CPW, plug-and-learn, physics, CNN, whole window) via `esp_timer`, median and p95 over ≥ 1000 windows on silicon.

**Energy (INA219):**
- Active-phase averages only.
- Placement: at the board's 5 V USB input. Disclosed: this includes the regulator and USB bridge. Incremental energy (loop − idle) cancels most of it.
- Method:
  - Repeat a stage N ≥ 1000 times with a GPIO marker.
  - Measure an idle baseline at the same clock.
  - E = (P_loop − P_idle) × t_stage.
  - At least 5 repeats.
- No sleep, Wi-Fi or battery-life claims. Any projection is labelled as one.

## 8. Hardware

**Status 2026-12-05:**
- In hand: ESP32-S3 N16R8, ADXL345, INA219.
- To buy: everything else.

**Buy list:**
- **IIS3DWB: 1× STEVAL-MKI208V1K.** Order first; it's the critical path. The chip is SPI-only.
- **KP08 pillow blocks: 5×.**
  - 1 support block;
  - 1 healthy test block;
  - 2 seeded test blocks (small and large outer-race notch, Dremel diamond burr through the removed seal);
  - 1 sacrificed for geometry.
- **Motor and drive:**
  - 12 V brushed DC motor (555/775 class) and mount, run at PWM 1200–3000 rpm. Avoid gearmotors (gear-mesh tones).
  - PWM driver (IBT-2/BTS7960 or a logic-level MOSFET module).
  - 12 V ≥ 5 A supply.
- **Shaft line:**
  - 8 mm steel rod, ~300 mm;
  - flexible coupling (motor shaft → 8 mm), jaw type preferred;
  - disc (aluminium or acrylic, 60–80 mm) with a set-screw hub and an M3 hole circle;
  - M3 screws, washers and nylock nuts (weigh each imbalance mass).
- **Speed sensor:** TCRT5000 IR module + reflective tape, or a Hall sensor + magnet (immune to room light).
- **Base:** 18 mm plywood or MDF with rubber feet (simplest), or 2040 extrusion / ≥ 6 mm aluminium plate (best). Plus a clear acrylic guard.
- **Sensor plate:** small aluminium plate, 3–5 mm thick; M3 drill and tap; 2-part epoxy.
- **Optional:**
  - MAX98357A + 4–8 Ω speaker (hardware audio polish; it drives a speaker, not headphones);
  - PCM5102A I2S DAC for headphones;
  - a 2nd INA219 or ACS712 for motor current.

**Sensor mounting: bolted M3 adapter plate, 10-second swap (never glue the sensor to a KP08):**
- **The plate:** IIS3DWB and ADXL345 are epoxied side by side on one small, stiff aluminium plate, on the same axis. Plate and sensors are a permanent unit.
- **The blocks:** every test KP08 gets the same two tapped M3 holes on top of its housing, in the radial load direction.
- **Fitting:** the plate bolts on with two M3 screws, the same screws and torque every time (paint-pen mark). A thin film of grease at the interface helps high-frequency transmission.
- **Wiring:** short, flexible leads to the ESP32, strain-relieved so the cable doesn't load the plate.
- **Log:** the plate-mount count is recorded per session. Swaps are expected to shift the baseline; that is what recommission and the physics panel are for.

**Rig layout:** motor → coupling → shaft → support KP08 … test KP08 (with the sensor plate) → overhung disc. The test block sits on a slotted rail with a hard stop or dowel pins, so swaps are repeatable.

**Safety:**
- guard over the shaft and disc;
- nylock nuts on imbalance masses;
- speed cap in firmware;
- eye protection while seeding.

## 9. Fault sessions (M4) and report metrics
**Per session:** commission, then healthy run, then fault, then remove, then healthy. Two speeds. Both sensors recording. Each session is labelled `dev` or `report` *before* recording.

| Fault | Severities |
|---|---|
| Imbalance | 3 masses |
| Looseness | 1 bolt at ¼ and ½ turn |
| Outer-race notch | small and large (2 blocks) |
| Healthy block swap | fixture check, plain and practical |
| Motor-only reference | coupling off, once per speed |

**Report:**
- measured false-alarm rate on healthy runs (report and viva modes);
- detection rate and latency per fault and severity;
- physics naming correctness when resolvable, and abstention rate;
- IIS3DWB vs ADXL345;
- what the PU CNN panel says on the rig;
- latency and energy;
- 0-LSB parity.

Everything is reported. Nothing is tuned on `report` sessions.

## 10. Milestones (exit criteria; rough hours)

| Milestone | Hours | Work | Exit criterion |
|---|---|---|---|
| **M1** | ≈30 | Rig built and spinning safely. ADXL345 SPI 3.2 kHz streaming firmware. Laptop app with live spectrum and envelope spectrum, speed markers, laptop audio via `sounddevice`, recording to `data/rig/`. | A recorded healthy session and a recorded imbalance session, viewed and heard on the laptop. |
| **M2** | ≈30 | On-device plug-and-learn (both commissioning modes) and physics panel on ADXL345 data. UI panels and alarm. KP08 geometry measured. Resolvability decision for the speed-knob hook. | Live commission → imbalance alarm → clear, on device. v1 constants frozen. |
| **M3** | ≈20 | IIS3DWB SPI+FIFO driver. `Decim2` in the live chain. CPW + INT8 CNN live. Self-test buffers shared with the live pipeline (frees ~33 KB of internal RAM). | Real-silicon latency per stage. Live chain equals the Python reference on recorded streams. |
| **M4** | ≈25 | Fault sessions (§9). INA219 energy. Numbers frozen. | Every §9 metric computed. |
| **M5** | ≈15 | Demo polish, replay mode, report figures. Optional MAX98357A speaker. | The full demo script runs end-to-end twice in a row. |

**Stretch goals (only after M5 is safe):**
- "teach it a fault": 20 s of enrollment, then nearest-prototype naming;
- speed-normalised (order) spectra, so one commissioning covers all speeds;
- RTX 3080: train a better INT8 feature extractor from rig recordings.

## 11. Risks

| Risk | Mitigation |
|---|---|
| IIS3DWB lead time | Order now; M1–M2 run entirely on the ADXL345 |
| KP08 geometry unknown | Sacrifice one block in M2; the speed-knob hook is conditional (§5) |
| IIS3DWB LPF1 shape: an assumed 2nd-order 6.3 kHz filter costs the PU CNN −0.049 MF1 (§14.6.3) | Commissioning absorbs it for plug-and-learn; the CNN panel is motivation only; measure the response if time allows |
| Remount and fixture changes trigger alarms | By design: physics arbitrates and the UI offers recommission; the swap check is measured in M4 |
| Brushed-motor commutation noise | Motor-only reference recording; physics excludes motor lines |
| Seeding a sealed KP08 insert | Outer race only; photograph and measure each notch |
| Time-correlated windows weaken the false-alarm guarantee | Report the measured rate, not just α |

## 12. Rules carried over
- **No PU test peeking:** never touch `test.npz`, `features_test.npz`, KB24 or KB27.
- **PU closed:** P1-C terminal rule.
- **Git:** no `git commit` or `git push`; the user commits.
- **Logs:** verbose logs go to `runs/`.
- **Verification:** quote real outputs before claiming done.
- **Light pre-registration:** constants, alarm rules and session labels are fixed before M4 report sessions; misses are reported, not tuned away.

## 13. Phase 1 assets reused
| Asset | Role in Phase 2 |
|---|---|
| CPW DSP + INT8 firmware (0-LSB, `firmware/main/`) | Feature extractor and PU CNN panel |
| `Decim2` (`firmware/main/dsp_decim.*`, `ml/src/dsp/decim.py`) | Live IIS3DWB chain |
| `ml/src/dsp/bearing_physics.py` | Physics panel: fault orders and live resolvability |
| `ml/src/models/eval_classical.py` | Reference for the on-device bearing rule |
| HIL serial protocol (Mode A) | Replay mode |
| Bandwidth curve (§13) + classical result (§14.6.2) | Motivation, and the hypothesis for the IIS3DWB vs ADXL345 comparison |
