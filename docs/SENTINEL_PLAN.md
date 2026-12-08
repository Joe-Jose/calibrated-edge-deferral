# Sentinel Plan: Physics-Gated, Risk-Adaptive Edge–Cloud Sentinel (Architecture A + B)

| | |
|---|---|
| **Status** | v1 spec, written 2026-12-06 on branch `phase2-sentinel` (base tag `phase0-freeze`) |
| **Revisions** | 2026-12-08 (user decision, before any rig data): node locked to ESP32-S3-DevKitC-1 v1.1 (WROOM-1-N8R8, 8 MB flash); LittleFS buffer ≈ 8 → ≈ 4.5 MB (§5.4, §7); C6 (ii) longest Wi-Fi drop 180 → 90 s (§8.7) |
| **Replaces** | the earlier Phase 2 "stethoscope" plan, now in `docs/archive/` and out of scope (§1) |
| **Source of truth** | this file |
| **Constant tags** | **(dev)** = a default chosen before any rig data; it may be tuned on healthy and `dev` sessions until the M4 freeze (§8.8). **(fixed)** = locked by this spec; it changes only with the user's approval. |
| **Demo target** | late January 2027: 5–10 min live viva plus an expo table |

---

## 0. Pitch, architecture and claims

**Pitch.** A retrofit ESP32-S3 sentinel that:
1. tracks motor speed from phase current (a **virtual tach**);
2. explains its alerts in physics **order-band** terms (`1X`, `2X`, `BPFO`, `BPFI`, `BSF`);
3. adapts its sampling and radio duty cycle to risk (**GREEN / AMBER / RED**);
4. learns new benign operating conditions from operator feedback, via a SHA-256-verified JSON **threshold OTA** pushed from the RTX 3080 base station.

**Architecture A: physics-gated edge.**
- The virtual tach gives the shaft speed. Spectra are normalised to orders, and order-band features are extracted from them.
- The features feed an anomaly score that is indexed by operating condition.
- A physics gate names the order family behind every alert, or marks the alert as unexplained.

**Architecture B: risk-adaptive edge–cloud loop.**
- A 3-state risk FSM spends sensing, CPU and radio energy in proportion to risk.
- AMBER uses calibrated deferral, built on the Phase 0 conformal machinery.
- The base station closes the loop: operator labels update the condition-indexed baselines, which ship back to the node as a threshold OTA with rollback.

A produces the risk signal and its explanation. B decides how much energy and radio bandwidth that risk is worth, and it learns from feedback.

**Claims tested (pre-registered in §8.7):**
- **C1:** virtual-tach accuracy.
- **C2:** false alarms per hour, including the benign supply-sag / load-shift test.
- **C3:** recall and detection delay.
- **C4:** energy per hour, per state and against always-on.
- **C5:** labels-to-recovery without masking faults.
- **C6:** engineering acceptance: OTA integrity and rollback, offline buffering, latency.

**Claims we will not make:**
- remaining useful life, or any prognostic horizon;
- fault severity;
- transfer to another machine without first learning its baselines;
- battery life (any projection is labelled as one, with its assumptions cited);
- anything about Paderborn (PU stays closed);
- "first ever" novelty. The contribution is the integrated, measured system.

---

## 1. Scope rules and repository boundaries

1. **`docs/archive/` is frozen history.** Do not read it for planning, cite it, port designs from it or edit it. The Phase 0 facts that carry forward are restated in §1.1.
2. **No stethoscope audio.** No audio playback, sonification, listen or headphone mode, I2S amplifier or laptop audio output. The INMP441 is a sensor channel that produces features (§4.3) and nothing else.
3. **No RUL.** No remaining-useful-life prediction, prognostic horizon or degradation-to-failure curve.
4. **Frozen Phase 0 code is reused by import or linking only, never edited.** That covers:
   - `ml/src/data/`, `ml/src/models/`, `ml/src/calibration/`, `ml/src/export/`, `ml/src/dsp/` and `ml/tools/`;
   - the `phase1:` block of `ml/configs/experiment.yaml`;
   - `firmware/main/dsp_decim.*`, `dsp_cpw.*`, `edge_infer.*`, `hil_protocol.*` and `dsp_*_config.h`;
   - `firmware/models/`, `firmware/src/` and `firmware/include/`.

   If a change looks unavoidable, stop and ask.
5. **Where new code goes.** New Python lives in `sentinel/` (reference DSP, rig tools, base station, evaluation). New firmware lives in new components under `firmware/components/`. `firmware/main/main.cc`, both `CMakeLists.txt` files and the sdkconfig defaults may be extended, but values the existing self-tests rely on must not change.
6. **Legacy placeholders.** The Sentinel does not use the legacy `cloud/` (FastAPI) and `dashboard/` (React) directories. Leave them in place unless the user decides otherwise.
7. **Green checks at every milestone.** Every milestone ends with:
   - `pytest ml/tests firmware/tools` passing (add `sentinel/tests` once it exists);
   - the QEMU boot self-tests passing (`SELFTEST PASS`, `DECIM SELFTEST PASS`, plus the Sentinel self-tests of §7 as they land).
8. **Observe only.** The node observes the motor and never commands its speed. Throttle comes from an independent servo tester.

### 1.1 Phase 0 carry-forward (the only Phase 0 facts this plan relies on)

| Phase 0 asset or result | Use in the Sentinel |
|---|---|
| `Decim2` Q15 half-band 26.667 → 13.333 kHz (`firmware/main/dsp_decim.*`, `ml/src/dsp/decim.py`). Bit-exact on host and QEMU (0/12,318 mismatches), 0 LSB end-to-end. | IIS3DWB front end, linked as-is |
| `ml/src/dsp/bearing_physics.py`: `Geometry`, `fault_orders`, `resolvability` | 608ZZ order map and line-resolvability gate (imported, §4.2) |
| Frozen classical rule (PHASE1_SPEC §14.4): peak height over a local median floor | Template for the line features; re-implemented in `sentinel/dsp/` because `eval_classical.py` is PU-bound |
| `conformal_qhat` (`ml/src/models/eval_machine_shift.py`); one-direction score convention and `budget_threshold` (`ml/src/calibration/risk.py`) | Conformal thresholds and the deferral band (§4.5, §5.3) |
| Lessons: models learn the machine (G-M CONFIRMED); Cloud G1 NO-GO on both arms; P1-C G2-A not met | Motivate per-machine baselines plus a physics gate. The value of the cloud resolver is measured (§8.6), not assumed. |
| INT8 V2 CNN (26,880 B, PU-trained) | Not in the Sentinel decision path |

---

## 2. System overview

```
                  ESP32-S3-DevKitC-1 v1.1 (N8R8) node (retrofit; observes only)
  motor phase lead --> ACS712 --> ADC1 DMA 10 kHz --> VIRTUAL TACH (RPM, confidence, I_rms) --+
  test housing ------> ADXL345 SPI 3.2 kHz FIFO -----------+                                 |
   (M3 sensor plate)-> IIS3DWB SPI 26.667 kHz -> Decim2 ---+--> ORDER-BAND FEATURES (ob-v1) <-+
  air, 50 mm --------> INMP441 I2S 16 kHz -----------------+        |  condition c = (speed bin, load bin)
                                                                    v
                         condition-indexed score s_G / s_W --> PHYSICS GATE + explanation
                                                                    v
                         RISK FSM  GREEN / AMBER / RED  --> sensor power, CPU and radio policy
                              ^                                     |
                 threshold store (A/B slots,                        | MQTT over Wi-Fi
                 SHA-256 check, rollback)                           | (PSRAM + flash buffer when offline)
  ============================|=====================================|==========================
                              |  RTX 3080 base station (sentinel/)  v
                 OTA builder <-- baseline service <-- SQLite (WAL) <-- ingest <-- Mosquitto broker
                 (version, SHA-256)  (conformal tau)        |
                                                            v
                                     Dash dashboard --> operator labels (benign / fault / unsure)
  IR tach --> MCPWM capture (ground truth, evaluation only; never a runtime input)
```

---

## 3. Hardware

### 3.1 In hand

| Item | Role | Interface | Notes |
|---|---|---|---|
| ESP32-S3-DevKitC-1 v1.1 (ESP32-S3-WROOM-1-N8R8) | Edge node | — | 8 MB quad flash, 8 MB octal PSRAM. Stream/console on the native "USB" connector (GPIO19/20). |
| ADXL345 | GREEN watchdog and low-band vibration | SPI (≤ 5 MHz); ODR 3.2 kHz; 32-sample FIFO; INT1 activity interrupt | ±16 g full resolution |
| INMP441 | Acoustic order-band features (AMBER only) | I2S standard RX at 16 kHz (dev) | Sensor only (§1 rule 2) |
| ACS712-5A | Phase current, for the virtual tach and as a load proxy | Analog to ADC1 continuous (DMA) | 185 mV/A; 5 V supply; ≈ 10 mA draw |
| INA219 | Node energy per state | I2C, read by an independent logger (§8.5) | 0.1 Ω shunt; 100 µA LSB |
| A2212 1000 kV BLDC | Drive motor | Via ESC | 14 poles, so p = 7 pole pairs (typically 12N14P); 3.17 mm shaft |
| RTX 3080 PC | Base station | Wi-Fi LAN, USB | Broker, store, dashboard, OTA, replay evaluation |

### 3.2 Ordered (not yet in hand)

| Item | Role | Notes |
|---|---|---|
| `STEVAL-MKI208V1K` (IIS3DWB) | Wideband vibration at 26.667 kHz ODR (analog band ≈ 6 kHz; exact response TBD) | **Critical path** for envelope orders. SPI (≤ 10 MHz), FIFO. |
| `608ZZ` bearings | Test element | Buy ≥ 20 (role plan in §8.2) |
| `KP08` pillow blocks | Drive-end shaft support | 2, plus a spare |
| `3.17×8 mm` flexible coupler | Motor to shaft | — |
| 8 mm shaft | — | ≈ 150–200 mm (dev) |
| IR tach | Ground truth for the virtual tach | Digital pulse into MCPWM capture. Evaluation only. |
| Optional `0.1 Ω` shunt + `INA180/181` | DC-bus current; fallback tach (§4.1) | At 3 A the 0.1 Ω shunt dissipates 0.9 W, so use a part rated ≥ 2 W |

### 3.3 Needed but in neither list (confirm before M1)

- An ESC for the A2212 (often bundled with it).
- An adjustable DC bench PSU (≥ 12 V, ≥ 3 A). The supply-sag test needs it.
- A servo tester (throttle knob). The node never commands the motor.
- A rig base plate and motor mount.
- A 22 mm-bore test-bearing housing (§3.4).
- A disc with tapped M3 holes for the unbalance masses, plus a felt brake pad on an M3 screw for the load levels.
- A polycarbonate guard and an inline power switch to act as an e-stop.
- The M3 sensor adapter plate.
- Reflective tape for the IR tach.
- An **independent INA219 logger**: a second MCU or a USB-I²C bridge. Without one, GREEN energy cannot be claimed (§8.5).

### 3.4 Rig topology

```
[A2212]==3.17x8 coupler==8 mm shaft==[KP08 drive end]====[disc + brake pad]====[608ZZ test housing]
   ^ ACS712 in one phase lead              IR tach -> tape on disc ^     M3 plate: ADXL345 + IIS3DWB ^
                                                    INMP441 on its own stand, 50 mm (dev) from the housing
```

- **Two support points only**, the KP08 and the 608ZZ test bearing. The test bearing therefore carries real radial load from the disc weight, the unbalance and the brake. A third support would over-constrain the shaft.
- **Test housing.** A split-clamp 22 mm bore, so a 608ZZ swaps with two M3 screws and no press. Aluminium is preferred. 3D-printed PETG is acceptable for M1, but it damps the band above 2 kHz; disclose it if it is used for report data.
- **Sensor mounting.** The sensors sit on the bolted M3 adapter plate on the test housing and are never glued. The ADXL345 and IIS3DWB axes are aligned, with Z radial (vertical).
- **Microphone.** The INMP441 stands on its own bracket so that it measures airborne sound, not plate vibration.
- **Operating envelope** ≤ 6,000 RPM (fixed).
  - Speed set S = {1800, 3000, 4500} RPM (dev). The final set is fixed at M1, after checking that the ESC runs stably at the lowest speed.
  - Supply: 12.0 V nominal, 10.5 V for the sag test (dev).
  - Loads L0 / L1 / L2, set by brake-screw turns (dev).
- **Safety.**
  - Guard on.
  - Disc retained by a set screw with thread locker.
  - E-stop within reach.
  - Eye protection.
  - No unattended runs.

### 3.5 Electrical interfaces and ESP32-S3 resource map

| Signal | Peripheral | Conditioning / notes |
|---|---|---|
| ACS712 OUT | ADC1 continuous (DMA), fs_i = 10 kHz (dev) | Divider 10 kΩ (top) / 47 kΩ (bottom) maps ±5 A to 1.30–2.82 V. 10 nF at the ADC pin (Thevenin 8.2 kΩ, pole ≈ 1.9 kHz). C_F = 47 nF on the ACS712 FILTER pin (≈ 2 kHz). That puts two poles near 2 kHz ahead of the 10 kHz sampler. These are starting values; verify them on a scope at M1. |
| Motor bus voltage (optional) | ADC1 | Divider to ≤ 2.5 V; logged for the supply-sag test |
| ADXL345 | SPI3; INT1 → GPIO (wake source) | — |
| IIS3DWB | SPI2; INT1 → GPIO (FIFO watermark) | On its own SPI host, so the bus is never contended at 26.667 kHz |
| INMP441 | I2S0, standard RX | I2S clock stopped when unused |
| IR tach | MCPWM capture (80 MHz timestamps) | Evaluation builds only |
| INA180 (optional) | ADC1 | Same RC anti-alias filter as the ACS712 |
| INA219 | I2C on the independent logger | Not read by the node (§8.5) |

**Pin constraints:**
- Analog inputs on ADC1 only (GPIO1–10); ADC2 contends with Wi-Fi.
- GPIO26–37 are reserved for flash and octal PSRAM.
- Avoid the strapping pins GPIO0, 3, 45 and 46.
- GPIO19/20 are native USB.

Exact pin numbers go into the M1 pin map (`firmware/README.md`).

---

## 4. Architecture A: the physics-gated edge

### 4.1 Virtual tach

**Source.** The ACS712 sits in one motor phase lead. A sensorless BLDC is synchronous, so the mechanical speed is the electrical frequency divided by the pole-pair count:

$$\text{RPM} = \frac{60\, f_{\text{phase}}}{p}, \qquad p = 7$$

A wrong p would show up as a constant ratio error against the IR tach (C1).

**Per frame** (2048 samples at fs_i = 10 kHz: 0.2048 s, Δf_e = 4.88 Hz, which is 41.9 RPM per bin):
1. Remove the frame mean, apply a Hann window and take a real FFT (esp-dsp).
2. **Harmonic-sum search.** Maximise $H(f) = \sum_{m \in \{1,5,7\}} |X(m f)|$, dropping terms above 0.9 × Nyquist. Search f over $[f_{\min}, f_{\max}] = 7 \times [1200, 7000]/60 = [140, 817]$ Hz (dev). Six-step phase current carries the harmonics 6k ± 1, so the harmonic sum stops the search locking onto the 5th or 7th harmonic, or onto a fixed PWM alias.
3. **Sub-bin refinement.** Parabolic interpolation on log |X| around the peak (typical bias < 0.05 bin at good SNR, ≈ 2 RPM).
4. **Confidence.** C = peak-to-median-floor ratio (dB) in the search band. The frame is valid iff C ≥ C_min = 12 dB (dev) and I_rms ≥ I_off (motor running; dev).
5. **Stationarity.** A vibration window spans current frames j…j+K. RPM_win is their mean. The window is stationary iff (max − min)/mean ≤ 1% (dev). Non-stationary windows contribute only broadband features and never an explanation.
6. **Sample-rate calibration.** The true fs_i is measured from DMA frame timestamps (`esp_timer`) over ≥ 60 s and stored. Any error in fs maps 1:1 into RPM error.
7. **Outputs per frame:** RPM, C, valid flag and I_rms. I_rms is the load proxy, computed after removing the zero offset measured with the motor off.

**Fallbacks.** The order is fixed now; each is tried once, and only if C1 is NOT MET (§8.7):
- (a) the INA180 DC-bus ripple at 6 f_e, if the shunt is fitted: $\text{RPM} = 60 f_{\text{rip}} / (6 \cdot 7) = 10 f_{\text{rip}} / 7$;
- (b) vibration 1X tracking: the largest low-band peak within ±3% of the last valid 1X.

**Validation against the IR tach.**
- IR pulse timestamps (1 pulse per revolution) share the same `esp_timer` base.
- The IR speed over exactly the frame interval is $60 (N_{\text{pulses}} - 1) / (t_{\text{last}} - t_{\text{first}})$.
- Error: $e = (\text{RPM}_{\text{vt}} - \text{RPM}_{\text{IR}}) / \text{RPM}_{\text{IR}}$.
- **The IR tach is never a runtime input.** The firmware logs it on a separate channel, and only evaluation code reads it.

### 4.2 608ZZ kinematics and the order map

**Nominal geometry (not verified):**
- Z = 7 balls, ball d = 3.969 mm (5/32"), pitch D = 15.0 mm, contact angle α = 0°.
- At M1, verify by opening one sacrificial bearing: count the balls and caliper one ball.
- Freeze the measured values in `sentinel/config/` before any fault session.

| Line | Formula (× f_r) | Order (nominal) | Gap to nearest integer order |
|---|---|---|---|
| FTF | ½ (1 − (d/D) cos α) | 0.368 | — |
| BSF (2×BSF) | (D / 2d) (1 − ((d/D) cos α)²) | 1.757 (3.515) | 0.243 (0.485) |
| BPFO | (Z/2) (1 − (d/D) cos α) | 2.574 | 0.426 |
| BPFI | (Z/2) (1 + (d/D) cos α) | 4.426 | 0.426 |
| 2×BPFO / 2×BPFI | — | 5.148 / 8.852 | 0.148 |
| 3×BPFO / 3×BPFI | — | 7.722 / 13.278 | 0.278 |
| Motor lines | electrical 7X; six-step torque ripple 42X; cogging 84X (12N14P: LCM(12,14)) | integer orders | — |

All motor lines are integer orders, so the shaft-harmonic interferer list in `resolvability()` already covers them.

**Paper check (computed 2026-12-06; reads no data).** Run with `resolvability()`, nominal geometry, 2% slip, a 2-bin Hann lobe and interferers up to 1.5 kHz:
- **Fundamentals:** BPFO and BPFI PASS at 1800, 3000 and 4500 RPM, for records of 0.3072 s, 1.2288 s and 4 s. The gaps are 12.8 / 21.3 / 32.0 Hz against needs of 2.0–13.1 Hz.
- **Second harmonics are marginal.** 2×BPFO passes only at ≥ 3000 RPM with 1.2288 s records, and 2×BPFI fails everywhere.
- **Consequence:**
  - The physics gate uses the fundamentals (m = 1) as primary evidence.
  - It counts m ≥ 2 as evidence only where an on-device resolvability table, precomputed per speed bin, says PASS.
  - Re-run the check with the measured geometry at M1 (gate G-M1, §10).

### 4.3 Order-band features (`ob-v1`)

**Spectra.** All use a Hann window. The order axis is o = f / f_r, with f_r = RPM_win / 60.

| Spectrum | Source and chain | Window | Δf | Captured in |
|---|---|---|---|---|
| **L** (low band, direct) | ADXL345 at 3.2 kHz | 4096 samples (1.28 s) | 0.78 Hz | every state |
| **E** (envelope) | IIS3DWB → `Decim2` → 13.333 kHz → band-pass 2–6 kHz (dev) → squared envelope → ↓4 → 3.333 kHz | 16384 input samples (1.2288 s) → 4096-point FFT | 0.81 Hz | AMBER, RED |
| **A** (acoustic, direct) | INMP441 at 16 kHz | 16384 samples (1.024 s) | 0.98 Hz | AMBER (corroboration only) |

**Line feature** (gain-invariant peak height over the local floor, in dB), for band b at order o_b:

$$h_b = \max_{|o - o_b| \le \delta_b} P_{\text{dB}}(o) \;-\; \operatorname{median}_{\pm 8\ \text{bins}} P_{\text{dB}}, \qquad \delta_b = \max(2\ \text{bins},\ \varepsilon\, o_b)$$

Here ε = 1% for shaft and electrical orders (tach uncertainty) and 2% for bearing orders (slip). Both are (dev).

**Feature list `ob-v1`.** The list is fixed; its constants are (dev).
- **L (12):** 0.5X, 1X, 2X, 3X, max(4X…6X), 7X, BPFO, BPFI, 2×BSF; plus log RMS (10–1500 Hz), kurtosis and crest factor.
- **E (11):** FTF, 2×BSF, BPFO m = 1–3, BPFI m = 1–3 and max(BPFI ± 1X sideband); plus envelope log RMS and envelope kurtosis.
  - The m ≥ 2 features always enter the score.
  - They count as explanation evidence only where they are resolvable.
- **A (6):** 1X, 2X, 7X, BPFO and BPFI (direct), plus log RMS.
  - These features never enter a score.
  - They only set `acoustic_corroborates: yes/no` on an alert, so room noise cannot escalate the state.

### 4.4 Condition index and baselines

**Condition index.** c = (speed bin, load bin), taken from the virtual tach and I_rms.

**Speed bins** are contiguous:
- Inner edges sit at the geometric midpoints of the speed set: 2324 and 3674 RPM.
- Outer edges are 0.8× the lowest and 1.25× the highest speed: 1440 and 5625 RPM (dev).
- A 12.0 → 10.5 V sag lowers the speed by ≈ 12% (3000 → ≈ 2640 RPM), which stays inside its bin. Inside a bin, order normalisation is what keeps the features stable.

**Load bins.** I_rms edges are set on dev data (dev).

**Baselines per (c, spectrum family):**
- per-feature median and scale (1.4826 × MAD), fitted on healthy windows;
- calibration scores taken from healthy windows of *other* sessions (session-split);
- status **provisional** when built from fewer than 2 sessions, in which case thresholds are multiplied by γ = 1.5 (dev); **full** otherwise.

**Unfamiliar condition.** This applies when c falls outside every bin, or in a bin with no baseline. The node then:
- scores with the nearest baselined bin, with thresholds × γ;
- flags the condition `novel`;
- enters AMBER and prompts the operator "learn this condition?" (§6.4).

**Calibration size.** A conformal threshold at level 1 − α is finite only if n_cal ≥ 1/α − 1. For example, α_R = 0.005 needs ≥ 199 windows, about 4 min of 1.2288 s windows.

### 4.5 Anomaly score and conformal thresholds

**Score.** For each feature, a robust one-sided z-score; then the sum of the k largest squares:

$$z_j = \frac{x_j - \operatorname{med}_{c,j}}{1.4826\,\operatorname{MAD}_{c,j} + \epsilon_j}, \qquad z_j^+ = \max(z_j, 0), \qquad s = \sum_{\text{top-}k} (z_j^+)^2,\ k = 4\ \text{(dev)}$$

- **Direction:** higher s = more anomalous. This is the only direction used anywhere.
- **Two scores:**
  - **s_G** over the L features, available in every state;
  - **s_W** over the L + E features, available in AMBER and RED.
- **Thresholds** per (c, score), with α_A = 0.02 and α_R = 0.005 (dev):
  - τ_A = `conformal_qhat(s_cal, α_A)`;
  - τ_R = `conformal_qhat(s_cal, α_R)`;
  - an extreme threshold τ_X = 3 τ_R (dev).
- **Guarantee and its limit.** If healthy windows within c are exchangeable, P(s ≥ τ) ≤ α per window (a marginal guarantee). Remounts, drift and new sessions break exchangeability, so the reported false-alarm rate is the leave-one-session-out number (§8.3), not the conformal bound.
- **Energy drops** (broadband z ≪ 0) raise a sensor-health flag, such as a detached or loose sensor. They never feed the fault score.

### 4.6 Physics gate and explanations

**When an alert counts as physics-explained.** All three must hold:
1. The tach is valid and the window is stationary (§4.1).
2. The top-contributing line feature is resolvable in the current speed bin (§4.2 table).
3. Its peak height is h_b ≥ h_min = 6 dB (dev).

**Explanation rules** (fixed mapping; first match wins):

| Dominant evidence | Explanation shown |
|---|---|
| BPFI family (E or L), with or without ±1X sidebands | inner-race family (BPFI 4.43X) |
| BPFO family | outer-race family (BPFO 2.57X) |
| 2×BSF or FTF | rolling-element / cage family |
| 2X, with or without 1X | 2X: consistent with misalignment |
| 0.5X, or ≥ 3 of 3X–6X | sub/harmonic family: consistent with looseness |
| 1X alone | 1X: consistent with unbalance |
| 7X | electrical-order family: drive/ESC related |
| none of the above (broadband or kurtosis only) | unexplained anomaly (no order structure) |

**What the gate does in the FSM:**
- RED requires either physics-explained evidence, or s_W ≥ τ_X (labelled `unexplained-extreme`).
- Other unexplained anomalies stay in AMBER and go to the deferral path.

**Physics hard floor** (compiled into the firmware; not OTA-able):
- **Trigger:** a bearing fundamental (BPFO or BPFI, m = 1, envelope) with h_b ≥ h_crit = 15 dB (dev) in k_R of n_R windows.
- **Effect:** the node goes RED, whatever the statistical thresholds say.
- **Why:** operator feedback cannot learn this away (§6.4).

---

## 5. Architecture B: the risk FSM and the edge–cloud loop

### 5.1 States

| | GREEN | AMBER | RED |
|---|---|---|---|
| **Sensing** | ADXL345 at 100 Hz low-power, activity interrupt armed. A snapshot every T_G = 30 s (dev): 1.28 s of ADXL345 at 3.2 kHz plus current over the same interval. | A snapshot every T_A = 5 s (dev): ADXL345, a 1.2288 s IIS3DWB burst, a 1.024 s INMP441 burst and current. | Continuous IIS3DWB, ADXL345 and current. INMP441 every 5 s. |
| **Idle sensors** | IIS3DWB in power-down; I2S clock stopped | — | — |
| **CPU** | Light sleep between snapshots (`esp_pm`, tickless idle); 240 MHz while processing | Same | 240 MHz |
| **Radio** | Wi-Fi off. A batched heartbeat and summary every T_HB = 10 min (dev; 0 = never). | Wi-Fi on, modem sleep | Wi-Fi on, power save off |
| **Uplink** | Heartbeat only | Features every snapshot, plus deferral snapshots (§5.3) | Features plus raw windows: decimated vibration (13.333 kHz, radial axis) and current, ≈ 47 kB/s |
| **Wi-Fi down** | Keep summaries | Queue features | Buffer (§5.4) |

**Warm-up discards:** IIS3DWB ≥ 50 ms and INMP441 ≥ 100 ms after start (dev; check the datasheets).

**Motor off** (I_rms < I_off): the node holds its current state and skips scoring, keeping the radio policy of the held state.

### 5.2 Transitions

Evaluated per snapshot or window; first match wins.

| From → To | Condition |
|---|---|
| GREEN → AMBER | Any of:<br>• s_G ≥ τ_A^G, 1 of 1 (escalating to AMBER is cheap and reversible);<br>• an ADXL345 activity interrupt, confirmed by an immediate snapshot with s_G ≥ τ_A^G;<br>• condition `novel`;<br>• tach invalid for more than 60 s while the motor runs (dev). |
| AMBER → RED | Any of:<br>• s_W ≥ τ_R^W in k_R = 3 of n_R = 5 consecutive snapshots (dev), with physics-explained evidence in ≥ 2 of them;<br>• s_W ≥ τ_X;<br>• the physics hard floor (§4.6);<br>• an operator "fault confirmed" command. |
| AMBER → GREEN | Either:<br>• s_G < 0.8 τ_A^G and s_W < τ_A^W for M_A = 6 consecutive snapshots (dev), with no open deferral;<br>• a base-station "benign" verdict, once the new threshold version is active. |
| RED → AMBER | RED is **latched**. It clears only after operator acknowledgement **and** s_W < 0.8 τ_R^W for M_R = 10 consecutive windows (dev). |
| any | A sensor-health fault (SPI or ID read failure, FIFO overrun, energy-drop flag) raises a status flag and an alert. It never lowers the risk state. |

**Delay budget.** Worst-case onset → RED is about T_G + k_R · T_A = 30 + 15 = 45 s with the (dev) values. The cheap GREEN gate keeps sensing sensitive, and the strict AMBER → RED confirmation keeps false alarms down.

### 5.3 Calibrated deferral (Phase 0 fold-in)

**Convention.** As in `ml/src/calibration/risk.py`: one score, higher = more anomalous, and thresholds are conformal quantiles of calibration scores.

**Conformal p-value:** p(s) = (1 + #{s_cal ≥ s}) / (n_cal + 1).

**Per AMBER snapshot:**

| p(s_W) | Equivalent | Decision | Uplink |
|---|---|---|---|
| p > α_A | s_W < τ_A | Local: normal | Features only |
| α_R < p ≤ α_A | τ_A ≤ s_W < τ_R | **Defer** to the base station | Features plus the compressed snapshot (1.2288 s of IIS3DWB at 13.333 kHz, int16, ≈ 33 kB) |
| p ≤ α_R | s_W ≥ τ_R | Local: anomalous (counts toward k_R of n_R) | Features plus the snapshot |

**Base-station resolver (v1)** for deferred snapshots:
- It recomputes the features with the extended set: 3 axes, sidebands, and every resolvable harmonic.
- It scores them against the pooled multi-session baseline of c.
- Verdict: `clear`, `escalate` or `unsure`. If `unsure` lasts more than T_prompt = 5 min (dev), the operator is prompted.
- Phase 0 found no cloud gain on PU (G1 NO-GO), so the resolver's value is reported as the cloud-resolved fraction (§8.6), not assumed.
- Stretch goal: a healthy-only autoencoder trained on the RTX 3080.

### 5.4 Offline buffering (RED)

- **Buffers.** A PSRAM ring (≈ 4 MB, dev) spills to a LittleFS partition (≈ 4.5 MB, dev; bounded by the 8 MB flash, §7) while Wi-Fi is down.
- **Record header:** (boot_id, seq, t_us, type, CRC32).
- **Eviction.** Oldest raw data first. Features and alerts are never evicted before raw.
- **Capacity.** At 46.7 kB/s, the PSRAM ring holds ≈ 90 s (≈ 86 s at 4 MB) and the flash ≈ 90 s (≈ 96 s at 4.5 MB). Beyond that the node keeps all features plus 1 raw window in 5 (dev).
- **Reconnect.** The backlog drains oldest-first with its original timestamps. The base station de-duplicates on (boot_id, seq) and reports any gaps.

### 5.5 Timebase

- **Device timestamps.** Every record carries `esp_timer` µs since boot plus boot_id. Window timestamps are derived from sample counts: DMA/FIFO completion time minus N/fs.
- **Wall-clock mapping.** On every MQTT (re)connect, a sync exchange (base-station time against t_us, using half the round trip) maps device time to wall clock.
- **No SNTP.** The lab LAN may be offline.

---

## 6. Base station (`sentinel/`, RTX 3080 PC)

### 6.1 Stack (decided)

| Component | Choice | Reason |
|---|---|---|
| Broker | Mosquitto (Windows service) with username/password and topic ACLs; TLS optional | Standard and light |
| Ingest | Python service on `paho-mqtt` | — |
| Time-series store | SQLite in WAL mode (`data/rig/sentinel.db`, gitignored), timestamp-indexed tables. Raw chunks are files under `data/rig/<session>/`. | No admin, one file, enough for a single rig. InfluxDB only if retention or roll-ups are ever needed. |
| Dashboard | Plotly Dash (`dcc.Interval`, 1–2 Hz) | Python-only, live plots plus label buttons |
| Baseline + OTA | Python modules (numpy, `jsonschema`) that import the Phase 0 conformal helpers | — |

### 6.2 MQTT topics

`<dev>` is the device id.

| Topic | Direction | QoS | Payload |
|---|---|---|---|
| `sentinel/<dev>/status` | ↑ retained; LWT `offline` | 1 | State, firmware version, threshold version, tach status, uptime, buffer fill |
| `sentinel/<dev>/telemetry` | ↑ | 0 | Per snapshot: RPM, C, I_rms, s_G, s_W, state |
| `sentinel/<dev>/features` | ↑ | 1 | Feature vector, condition c and scores |
| `sentinel/<dev>/alert` | ↑ | 1 | Alert JSON (example below) |
| `sentinel/<dev>/raw` | ↑ | 1 | Binary chunk: header (boot_id, seq, t0_us, fs, channel, n, CRC32) followed by int16 samples |
| `sentinel/<dev>/ota/manifest`, `…/ota/blob` | ↓ | 1 | §6.4 |
| `sentinel/<dev>/ota/ack` | ↑ | 1 | `{version, result, reason, active, previous}` |
| `sentinel/<dev>/cmd` | ↓ | 1 | `ack`, `escalate`, `learn`, `rollback`, `sync`, and `force_state` (evaluation only) |

Alert example:

```json
{"dev": "s3-node-01", "boot": 7, "seq": 1234, "t_us": 912345678,
 "state": "RED", "prev": "AMBER", "s_W": 93.1, "tau_A": 22.0, "tau_R": 41.7, "p": 0.004,
 "cond": {"id": "s3000_l1", "rpm": 3012, "tach_c_db": 24.5, "i_rms_a": 0.52, "stationary": true, "novel": false},
 "evidence": [{"band": "BPFO", "order": 2.574, "m": 1, "z": 7.9, "h_db": 11.2, "resolvable": true}],
 "explanation": "outer-race family (BPFO 2.57X)", "physics_gate": "PASS",
 "acoustic_corroborates": true, "thresh_ver": 8, "fw": "sentinel-0.1.0"}
```

### 6.3 Store tables

| Table | Holds |
|---|---|
| `sessions` | Mirror of `session.json` |
| `telemetry` | Per-snapshot telemetry |
| `features` | Feature vectors |
| `alerts` | Alerts |
| `deferrals` | Deferral requests and verdicts |
| `labels` | Operator actions with timestamps |
| `ota_log` | Version, hash, result, active/previous |
| `events` | Session markers |

### 6.4 The closed loop: labels → baselines → threshold OTA

**Operator actions on an alert:**

| Action | Effect |
|---|---|
| **Benign → learn this condition** | 1. The base station sends `cmd: learn`.<br>2. The node runs continuous feature extraction in c for T_learn = 60 s (dev), with no raw uplink.<br>3. The base station pools those features with the episode's, then recomputes the median/scale and τ for c. Thresholds are provisional (× γ) until a second session.<br>4. Safety checks run, and blob version v+1 is published. |
| **Fault confirmed** | `cmd: escalate` sends the node to RED. The episode is stored as labelled fault data and never added to a baseline. |
| **Unsure** | Logged. The state is unchanged. |

**Blob** (only baselines and thresholds; FSM timings and physics constants are compiled in and frozen at M4):

```json
{"schema": "sentinel.thresholds/1", "device_id": "s3-node-01",
 "version": 8, "parent_version": 7, "created_utc": "2027-01-08T14:02:11Z", "feature_set": "ob-v1",
 "conditions": [
   {"id": "s3000_l1", "rpm": [2324, 3674], "i_rms_a": [0.40, 0.75], "status": "provisional",
    "L": {"median": [], "scale": []}, "E": {"median": [], "scale": []},
    "tau": {"G_amber": 18.4, "W_amber": 22.0, "W_red": 41.7}}]}
```

**Delivery and verification:**
1. The base station publishes a manifest `{device_id, version, size, sha256}` on `ota/manifest`, then the exact blob bytes on `ota/blob`.
2. The device checks the size, computes SHA-256 over the exact received bytes (`mbedtls`, hardware-accelerated) and compares it with the manifest. Hashing raw bytes means no JSON canonicalisation is needed.
3. It parses the blob (cJSON) and validates it. The checks run on both the base station and the device:
   - schema;
   - `device_id`;
   - `feature_set` matches the firmware;
   - `version` > active (anti-replay);
   - size ≤ 16 KB;
   - every τ ≤ a compiled ceiling τ_max;
   - for an existing condition, τ_new ≤ 2 × τ_old (dev).
4. It writes the blob to the inactive NVS slot, activates it and acks.
5. Any failure leaves the active slot untouched and acks with the reason.

**Rollback:**
- There are two NVS slots, active and previous.
- **Automatic** (the node reverts to the previous slot and reports it):
  - the active slot fails validation at boot;
  - the node reboots ≥ 3 times within 2 min of an activation (a crash loop).
- **Manual:** `cmd: rollback` restores the previous slot. That is the only path that accepts a lower version.

**Never in the blob:** the physics gate constants (h_min, h_crit, k_R/n_R) and the hard floor. They are compiled in, so feedback cannot remove the physics floor.

**Integrity vs authenticity.**
- SHA-256 catches corruption and truncation. The manifest and blob travel on the same channel, so the hash does not prove where they came from.
- In v1, origin is controlled by the broker ACL: only the base-station account may publish to `ota/*` and `cmd`.
- Optional hardening (stretch): HMAC-SHA256 with a per-device key in NVS.
- Credentials live in NVS or a gitignored local file, never in git.

### 6.5 Planned layout (created during M1–M3)

```
sentinel/
├── README.md
├── requirements.txt            # paho-mqtt, dash, plotly, jsonschema (numpy/scipy already in the venv)
├── config/
│   ├── sentinel.yaml           # every (dev) constant; frozen copy + FREEZE_M4.json at M4
│   └── bearing_608zz.yaml      # measured geometry (M1)
├── schemas/                    # JSON Schemas: telemetry, features, alert, threshold blob, manifest, session.json
├── dsp/                        # float reference of the on-device chain (golden source for the C++)
│   ├── vtach.py  orders.py  envelope.py  features.py  score.py  fsm.py
├── rig/
│   ├── session.py              # creates session.json; enforces the dev|report label and the freeze check
│   └── record.py               # recording mode: USB stream -> data/rig/<session>/
├── basestation/
│   ├── broker/mosquitto.conf
│   ├── ingest.py  store.py  schema.sql
│   ├── baseline.py             # condition-indexed baselines + conformal thresholds
│   ├── resolver.py             # deferral second look (§5.3)
│   ├── ota.py                  # blob build, SHA-256 manifest, publish, rollback command
│   └── dashboard.py            # Dash UI (§6.6)
├── eval/
│   ├── replay.py  splits.py  metrics.py  report.py
├── tools/export_sentinel_golden.py   # golden vectors -> firmware headers (generated headers gitignored)
└── tests/
```

### 6.6 Dashboard panels

1. A state timeline per device, with the threshold version and buffer fill.
2. Virtual-tach RPM, overlaid with the IR tach when it is present.
3. **Hz spectrum and order spectrum side by side.** When speed changes, the Hz lines slide while the order bands stay put.
4. An alert list with each explanation and evidence, plus the buttons **Benign → learn** / **Fault confirmed** / **Unsure**.
5. An OTA panel: active and previous version, history, and a rollback button.
6. An energy panel: state mix, and INA219 power from the logger.

---

## 7. Firmware architecture

**Builds:**
- The existing default (QEMU/offline) build is unchanged.
- Hardware components compile only in the hardware build (Kconfig `CONFIG_SENTINEL_HW`, on top of `sdkconfig.defaults.hw`).
- Pure-logic components compile in both builds and get QEMU self-tests.

**Components** (`firmware/components/`):

| Group | Components |
|---|---|
| Pure logic (QEMU-tested) | `sn_vtach` · `sn_orderband` (L/E/A spectra + `ob-v1`) · `sn_score` · `sn_fsm` · `sn_thresh` (verify, parse, A/B slots) |
| Hardware | `drv_adxl345` · `drv_iis3dwb` · `drv_inmp441` · `drv_acs712` (ADC continuous) · `drv_irtach` (MCPWM capture; evaluation builds only) · `sn_buffer` (PSRAM ring + LittleFS) · `sn_net` (Wi-Fi + esp-mqtt) · `sn_power` (pm locks, per-state sensor modes) |

**Tasks:**
- Core 1: acquisition. Sensor FIFOs and DMA feed timestamped PSRAM rings.
- Core 0: DSP, scoring, FSM, network and OTA.

**Parity:**
- Every DSP block has a Python float reference in `sentinel/dsp/`.
- Golden vectors come from `sentinel/tools/export_sentinel_golden.py`.
- Integer stages must be bit-exact, as `Decim2` is.
- Float stages must match within a tolerance written down before the first parity run (Phase 0 D13 style).

**Boot self-tests (QEMU build):**
- `SELFTEST` and `DECIM SELFTEST` stay unchanged.
- New tests:
  - `VTACH SELFTEST`: synthetic six-step currents at known speeds.
  - `OB SELFTEST`: golden features.
  - `FSM SELFTEST`: scripted score sequences give the expected state sequences.
  - `THRESH SELFTEST`: a good blob is accepted. A corrupted byte, wrong device, stale version, oversize blob or bad schema is rejected. Rollback restores the previous slot.

**Phase 0 open item.** The decimator self-test's static buffers take ≈ 33 KB of internal RAM. Heap-allocate them and free them after the test: QEMU keeps passing and the hardware build gets the RAM back.

**Partitions** (custom, 8 MB flash):
- `nvs` (includes the threshold slots);
- a 3 MB factory app;
- an ≈ 4.5 MB LittleFS `buffer` (dev; at most ≈ 4.9 MB fits after nvs, phy and the 3 MB app).

App (firmware) OTA is out of scope; only threshold OTA is in.

---

## 8. Honest evaluation protocol

### 8.1 Sessions, labelling and modes

**Sessions.**
- A session is one sensor-plate mount plus one scripted schedule, with at most one fault onset.
- `sentinel/rig/session.py` writes `data/rig/<session_id>/session.json` **before** recording starts. It records:
  - the session id;
  - the label `dev` or `report` (required);
  - bearing id(s) and roles;
  - the seeded fault;
  - the schedule;
  - the mount id;
  - the firmware and config hashes;
  - operator notes.
- It refuses `report` unless the freeze manifest exists and matches (§8.8).

**Event markers.** Laptop keypresses log step changes, motor stop/start, fault onset and "Wi-Fi pulled", in base-station time.

**Mount variance.** Every session starts from a freshly re-bolted sensor plate, using the same procedure each time. Mount variance therefore sits inside the leave-one-session-out evaluation; there is no separate remount study.

**Two modes:**
- **Recording mode.** Continuous raw data from every channel streams over USB to `data/rig/`: IIS3DWB 3 axes at 26.667 kHz, ADXL345 3 axes at 3.2 kHz, current at 10 kHz, INMP441 at 16 kHz and the IR timestamps. That is ≈ 0.23 MB/s, ≈ 0.83 GB/h. Every offline replay, split and ablation runs on these identical recordings.
- **Live mode.** The FSM runs over Wi-Fi with the energy logger attached. It provides energy, latency, OTA, buffering and live labels-to-recovery.

**Live-vs-replay check.** In live sessions the node logs every feature vector and score it computes. Replaying the uplinked raw snapshots must reproduce them within the parity tolerance.

### 8.2 Bearings, faults and conditions

**Bearing registry** (`data/rig/bearings.csv`):
- Each 608ZZ is engraved B01…B20.
- Roles are assigned before first use:

| Role | Count |
|---|---|
| dev healthy | 2 |
| report healthy | 3 |
| dev faulty (one per bearing fault type) | 3 |
| report faulty (two per bearing fault type) | 6 |
| spares | 6 |

**Seeded faults:**

| ID | Fault | Method | Expected explanation family |
|---|---|---|---|
| BR | Raceway dents | Static overload through the balls (brinelling) in a vise; dents at ball pitch on both races | BPFO or BPFI family |
| CT | Contamination | Lift one shield, add fine abrasive (amount dev), re-seat the shield | Any bearing family, or unexplained |
| LB | Lubrication starvation | Lift the shield, degrease with IPA, dry | Any bearing family, or unexplained |
| UB | Unbalance | M3 screw and nut on the disc at a known radius (mass dev) | 1X |
| MA | Misalignment | Shim under the motor mount (thickness dev) | 2X (or 1X + 2X) |
| LO | Looseness | Test-housing bolts backed off one turn | Harmonic family or 1X |

The mechanical faults (UB, MA, LO) use healthy report bearings.

**Conditions.** The speed set S × loads L0–L2 × supply {12.0, 10.5 V}, run as scripted steps inside a session (3 min per step, dev).

**Fault onset:**
1. Every fault session starts with ≥ 5 min of healthy running.
2. Stop the motor.
3. Introduce the fault: swap the bearing through the split clamp, add the mass, insert the shim or loosen the bolts.
4. Restart the motor. **Onset = the restart marker.**

**Minimum report data:**
- ≥ 6 h of benign report time across ≥ 6 sessions, including 2 supply-sag and 2 load-shift sessions. With zero false alarms in 6 h, the 95% Poisson upper bound on the rate is 0.5/h.
- ≥ 12 fault onsets (6 bearing, 6 mechanical) over ≥ 6 bearing instances.

### 8.3 Splits

All splits are offline replays of the `report` recording-mode sessions.

| Split | Baselines fitted on | Tested on | Measures |
|---|---|---|---|
| **Leave-one-session-out** | Healthy windows of every other session | The held-out session | FA/h, recall, delay (the main headline) |
| **Leave-one-load-out** | All sessions except load L_j | Sessions at L_j | Unfamiliar-condition behaviour, then labels-to-recovery with replayed labels |
| **Bearing-wise** | Healthy bearings A | Unseen healthy bearings B (false alarms) and the faulty bearings (detection); leave-one-healthy-bearing-out | Bearing-to-bearing variation |
| **Benign shift** | The standard leave-one-session-out baselines | The supply-sag and load-shift sessions | FA/h, physics gate on vs off (§8.4) |

- `dev` data never appear in a report test fold, and the dev constants are frozen.
- Fitting baseline statistics inside a split is the system's own plug-and-learn step, not tuning.

### 8.4 Baselines and ablations (all on identical replays)

| Arm | Definition |
|---|---|
| **Sentinel (A + B)** | As specified |
| **A-off** (physics gate off) | No virtual tach. Bands are fixed in Hz at the step's *nominal* set speed: an oracle a real deployment would not have, so this ablation favours A-off. No tracking, no stationarity gate, condition index by load only. |
| **B0** always-on | Continuous capture, raw uplink, Wi-Fi always on. The upper bound on energy and the lower bound on delay. |
| **B1** fixed duty | GREEN-cadence snapshots, Wi-Fi up for each one, features uplinked, no escalation |
| **Feedback-off** | Baselines frozen after initial learning; no OTA |

### 8.5 Energy protocol (INA219)

- **Placement.** The INA219 (0.1 Ω, 12-bit, 100 µA LSB) sits in the node's 5 V input. The node total therefore includes the regulator, all sensors, the ACS712 (≈ 50 mW on its own, constant) and the dev board's LED and USB bridge; all of this is disclosed.
- **Logger.** An **independent logger** samples the INA219 continuously with averaging. The node never reads its own INA219, because that would stop it sleeping. **If no logger is available, GREEN energy is not claimed.**
- **Method.**
  - Each state is forced with `cmd: force_state` (evaluation only) for 10 min, three times.
  - The access point and its distance stay the same throughout.
  - Report the mean power (mW) ± SD and the energy per hour (J/h = 3.6 × mW).
- **Scenario energy per hour.** For a state mix of 95 / 4 / 1 % GREEN / AMBER / RED (fixed), compared with B0 and B1.
- **Cross-check.** Once, against a USB power meter.
- **Disclosed limit:** the INA219 *samples* the short Wi-Fi TX bursts rather than integrating them.
- **No battery-life claims** unless labelled as a projection with its assumptions cited.

### 8.6 Metric definitions

**Headline metrics:**

| Metric | Definition | Reporting |
|---|---|---|
| **False alarms per hour** | (RED entries + operator prompts) during benign report time in baselined conditions, ÷ hours | Count, rate and Poisson 95% CI, per split |
| **Detection delay** | Onset marker → first AMBER, and → first RED (s) | Median and max, per fault type |
| **Recall at fixed FA budget** | Fraction of fault onsets that reach RED within D_max = 300 s (fixed). Computed (i) at the deployed frozen thresholds, and (ii) at F* = 1 alert/h, by sweeping τ_R on replay. (ii) is an evaluation-only curve and is disclosed as such. | Wilson 95% CI |
| **Energy per hour, per state** | §8.5 | mW ± SD and J/h; scenario vs B0 and B1 |
| **Virtual-tach RPM error** | e (§4.1) on stationary frames | Median, p95 and max of \|e\| (%); availability = valid frames ÷ motor-on frames; broken down per speed, load and supply |
| **On-device latency** | `esp_timer` per stage on hardware: capture complete → features → score → FSM → MQTT enqueue. Also decision → broker receipt. | p50, p95 and max over ≥ 1000 snapshots |
| **Labels-to-recovery** | In the leave-one-load-out test and the live novel-load test: operator labels (and minutes) from the first false alert in the new condition until FA/h ≤ F* holds for 30 min | Labels, minutes |

**Secondary metrics** (reported, no pass/fail):
- AMBER entries per hour;
- explanation accuracy (alert family matches the expected family in §8.2);
- deferral rate and cloud-resolved fraction;
- uplink bytes per hour, per state;
- offline-buffer gaps and duplicates;
- OTA acceptance and rejection log.

### 8.7 Pre-registered claims and outcomes

- **How rows are read.** Rows are evaluated top to bottom and the first match wins, so outcomes are exhaustive and mutually exclusive.
- **Fixed constants:** F* = 1.0 alert/h and D_max = 300 s. This is a lab budget; a plant would need a far lower one, which is out of scope.
- **Routes.**
  - Every outcome is reported as measured.
  - A NOT MET on C1 triggers the §4.1 fallbacks, each tried once (terminal).
  - Every other NOT MET is reported as a negative result.
  - After the freeze, no new scores, thresholds or levers without the user's approval.

**C1: Virtual tach** (all stationary report frames, every speed, load and supply level)

| Outcome | Condition |
|---|---|
| PASS | p95 \|e\| ≤ 1.0% and availability ≥ 95% |
| PARTIAL | p95 \|e\| ≤ 2.0% and availability ≥ 80% |
| NOT MET | otherwise → fallback (a) if the shunt is fitted, else (b); tried once |

**C2a: False alarms per hour** (leave-one-session-out, Sentinel arm, all benign report time)

| Outcome | Condition |
|---|---|
| PASS | 95% upper bound ≤ F* |
| PARTIAL | point estimate ≤ F* |
| NOT MET | point estimate > F* |

**C2b: Physics gate under benign shift** (supply-sag and load-shift sessions, Sentinel vs A-off)

| Outcome | Condition |
|---|---|
| INCONCLUSIVE | both arms have 0 false alarms (the shifts did not stress A-off) |
| CONFIRMED | Sentinel count < A-off count, and the Sentinel rate ≤ F* |
| NOT CONFIRMED | otherwise |

**C3: Recall at the deployed thresholds** (all fault onsets; per-family recall also reported; delay descriptive)

| Outcome | Condition |
|---|---|
| PASS | recall ≥ 0.8 |
| PARTIAL | recall ≥ 0.5 |
| NOT MET | recall < 0.5 |

**C4: Risk-adaptive energy** (scenario mix of §8.5 vs B0)

| Outcome | Condition |
|---|---|
| PASS | scenario J/h ≤ 50% of B0 |
| PARTIAL | ≤ 80% of B0 |
| NOT MET | > 80% of B0, or GREEN not measurable |

**C5: Closed loop** (leave-one-load-out replay; masking check = replay the same fault recordings with the baselines from before and after learning)

| Outcome | Condition |
|---|---|
| PASS | ≤ 2 labels and ≤ 10 min to recovery, and 0 detections lost |
| PARTIAL | ≤ 5 labels and ≤ 1 detection lost |
| NOT MET | otherwise |

**C6: Engineering acceptance**

The checklist:
- (i) OTA fault injection: 1 good blob accepted; 5 bad blobs rejected (corrupt byte, wrong device, stale version, oversize, bad schema); rollback restores the previous slot; power cut during the write → the previous slot stays active.
- (ii) Wi-Fi drops of 60 s and 90 s while in RED: 0 gaps within buffer capacity and 0 duplicates.
- (iii) Snapshot → decision latency p95 ≤ 250 ms on hardware.

| Outcome | Condition |
|---|---|
| PASS | (i), (ii) and (iii) all pass |
| PARTIAL | exactly one fails |
| NOT MET | two or more fail |

### 8.8 Freeze procedure (before the first `report` session)

1. Every (dev) constant goes into `sentinel/config/sentinel.yaml`, together with:
   - the measured 608ZZ geometry;
   - the final speed set and the speed and load bin edges;
   - the feature-set id;
   - the parity tolerances;
   - the fallback order.
2. Write `sentinel/config/FREEZE_M4.json` containing:
   - the SHA-256 of `sentinel.yaml`;
   - the firmware `git describe` and build hash;
   - the golden-vector hashes;
   - the date.

   **The user commits it.**
3. `session.py` refuses `report` without a matching freeze.
4. After the freeze, misses are reported and never tuned away. A code bug found later is fixed, and both results are reported.

### 8.9 Already known / disclosed

- No rig data exists yet (2026-12-06), and every (dev) default in this document predates data.
- The 608ZZ paper check (nominal geometry) is done (§4.2): the fundamentals are resolvable, while m = 2 is marginal. It must be repeated with the measured geometry.
- The Phase 0 negative results (Cloud G1 NO-GO, P1-C G2-A not met) are on PU. No transfer is claimed in either direction.

---

## 9. Verification and commands

**Existing checks (must stay green):**
- `pytest ml/tests firmware/tools`: 143 passing at `phase0-freeze`. Add `sentinel/tests` when it exists.
- Firmware: run `idf.py build` and `idf.py qemu` through the PowerShell wrapper described in `CLAUDE.local.md`. Every `SELFTEST` line must read PASS.
- Hardware build:

  ```
  idf.py -B build_hw '-DSDKCONFIG=sdkconfig.hw' '-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.hw' build
  ```

**Planned entry points** (names proposed; none implemented yet):

| Command | Purpose |
|---|---|
| `python -m sentinel.rig.session --new --label dev` | Create a session (§8.1) |
| `python -m sentinel.rig.record --session <id>` | Recording mode |
| `python -m sentinel.basestation.ingest` | Broker → SQLite |
| `python -m sentinel.basestation.dashboard` | Dash UI |
| `python -m sentinel.eval.replay --split loso` | Offline replays and ablations |
| `python -m sentinel.tools.export_sentinel_golden` | Firmware golden vectors |

---

## 10. Milestones (2026-12-06 → late January 2027, ≈ 15–20 h/week)

| M | Window | Deliverables | Gate to proceed |
|---|---|---|---|
| **M0** | Dec 6–7 | This plan and `CLAUDE.local.md`; orders placed (IIS3DWB first); confirm the §3.3 items | — |
| **M1** | Dec 7–17 | • Rig built; pin map.<br>• Drivers: ADXL345 SPI FIFO, ACS712 ADC DMA, IR capture.<br>• Recording mode to `data/rig/`.<br>• 608ZZ geometry measured.<br>• ESC low-speed check; final speed set. | **G-M1:**<br>• a 30 min recording with 0 dropped frames;<br>• measured-geometry resolvability PASS at the final speed set;<br>• IR and current aligned on one timebase. |
| **M2** | Dec 14–24 | • `sentinel/dsp` references (vtach, `ob-v1`, score).<br>• C++ components, golden parity, QEMU self-tests.<br>• Virtual tach on dev sessions. | **G-M2:**<br>• parity within tolerance;<br>• all QEMU self-tests PASS;<br>• dev-session tach p95 reported. |
| **M3** | Dec 21 – Jan 6 | • IIS3DWB and INMP441 drivers.<br>• FSM and power policy.<br>• MQTT, ingest, SQLite, Dash.<br>• OTA with rollback.<br>• Offline buffer.<br>• Energy logger. | **G-M3:**<br>• the end-to-end loop works on dev (alert → label → OTA → recovery);<br>• `THRESH SELFTEST` and the OTA fault injection PASS;<br>• the Wi-Fi-drop test shows no gaps or duplicates. |
| **M4** | Jan 6–14 | Dev tuning closed → **FREEZE** → report sessions (recording and live) | `FREEZE_M4.json` committed before the first report session |
| **M5** | Jan 14 → demo | Replay evaluation, report write-up, three demo rehearsals | — |

**Cut list.** When behind schedule, cut from the top. Never cut the virtual tach, the FSM, the OTA loop, or the leave-one-session-out and benign-shift FA evaluation.
1. Cloud autoencoder (stretch).
2. HMAC hardening.
3. INMP441 acoustic corroboration.
4. INA180 fallback tach (C1 then falls back straight to (b)).
5. LittleFS spill: keep the PSRAM ring and disclose its capacity.
6. **IIS3DWB not in hand by Dec 28:** AMBER runs on the ADXL345 alone, and the E features and envelope claims are dropped and disclosed.

---

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| IIS3DWB arrives late | Order first; cut-list item 6 |
| ESC unstable at low speed, or during sensorless start-up | Raise the lowest speed at M1. Tach-invalid during start-up is expected (state hold, §5.1). |
| ACS712 SNR too low at light load | Filter capacitor tuning; 4096-sample frames; INA180 fallback |
| PWM spurs aliasing into the tach band | Two-pole anti-alias filter; harmonic-sum search; a spur exclusion list measured at M1 |
| PETG housing damps high frequencies | Aluminium housing, or disclose |
| 608ZZ geometry not as assumed | Measure a sacrificial bearing; re-run resolvability (G-M1) |
| Healthy bearings differ from each other more than faults do | Bearing-wise split; report as measured |
| Exchangeability broken (remounts, thermal drift) | The leave-one-session-out numbers are the claims; 10 min warm-up before report recording (dev) |
| Demo-venue Wi-Fi | Bring our own access point or laptop hotspot; the offline-buffer demo covers a drop |
| GREEN energy unmeasurable | Independent logger (§3.3); otherwise no GREEN claim |
| Scope creep | §1 scope rules; cut list |
| Safety (spinning disc) | Guard, e-stop, ≤ 6,000 RPM, no unattended runs |

---

## 12. Demo script (5–10 min)

1. **GREEN at rest.**
   - Radio asleep.
   - The dashboard shows the last heartbeat and the node's power from the INA219 panel.
2. **Speed knob.**
   - Turn the servo tester; the virtual-tach RPM tracks the IR tach live.
   - The Hz spectrum slides while the order spectrum stays locked.
3. **Supply sag** from 12.0 to 10.5 V.
   - The speed drops and no alarm fires: the physics gate at work.
4. **Unlearned load** (brake on).
   - AMBER, "unfamiliar condition".
   - Click **Benign → learn**: a 60 s learn, then OTA v+1 (SHA-256 OK), then back to GREEN.
   - Labels-to-recovery = 1, shown live.
5. **Fault.** Stop, fit the unbalance mass (or swap in a brinelled 608ZZ), restart.
   - GREEN → AMBER → RED, with the explanation "1X: consistent with unbalance" (or "outer-race family, BPFO 2.57X").
   - Raw uplink starts.
6. **Wi-Fi drop.** Kill the access point for 30 s while in RED.
   - The buffer fill climbs.
   - On reconnect the backlog drains with no gaps.
7. **Numbers.** The energy table per state, plus the measured headline metrics.

---

## 13. Open decisions for the user

1. Confirm the §3.3 items: ESC, PSU, servo tester, rig parts and the independent INA219 logger.
2. Test-housing material: aluminium or PETG.
3. F* = 1 alert/h, D_max = 300 s and the 95/4/1 state mix are marked (fixed). Change them now, before any data, or keep them.
4. The Wi-Fi network for the demo (own access point recommended) and the device naming.
