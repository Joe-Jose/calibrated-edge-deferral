# PROJECT MASTER CONTEXT: Calibrated Edge Bearing-Fault Diagnosis on ESP32-S3

**Snapshot:** 2026-12-05, at commit `a7dab29` ("ESP-IDF v5.5.6 V2 CPW + INT8 TFLM firmware and Mode A HIL (0-LSB QEMU parity)"). The working tree was clean before this file was added.
**Purpose:** a single document that serves as (1) the handoff / context transfer for the next AI session, (2) the slide blueprint, and (3) the draft of the capstone report and paper.
**Sources:** every number below was re-read from the repo on 2026-12-05. The sources were `docs/PHASE1_SPEC.md` (§12 results log, §13 Path B), `CLAUDE.local.md`, `ml/configs/experiment.yaml`, `runs/hp_ledger.csv`, `runs/bandwidth_curve.csv`, `runs/report_bandwidth.log`, `runs/eval_*_E1-noRMS.log`, `runs/eval_slice3_g1.log`, `runs/eval_slice3_3k2_g1.log`, `runs/eval_p1c.log`, `runs/export_tflite.log` / `.json`, `runs/fw_build.log`, `runs/fw_build_hw.log`, `runs/fw_size.log`, `runs/fw_qemu_selftest.log`, `runs/fw_hil_qemu_tcp.log`, `firmware/README.md`, `firmware/dependencies.lock`, the firmware sources, `docs/STEP3_HANDOFF.md` and `git log --oneline`. The test count comes from a fresh `pytest` run in this session.
**Convention:** an item marked **[PLAN]** is a design intention from the project brief that has not been built or measured. An item marked **[NOT IN REPO]** was supplied in the brief and has no record in the repository; verify it before citing.

---

## Contents
1. Executive summary, project identity and glossary
2. Project evolution and locked decisions
3. Dataset, evaluation protocol and anti-leakage hygiene
4. Verified experimental results (Tables 1–3)
5. Embedded deployment: TFLite INT8 export and ESP32-S3 firmware
6. Hardware architecture, BOM and the two-mode demo bench
7. Slide blueprint
8. Viva / reviewer Q&A cheat sheet
9. Repository map, reproducible commands and next milestones (handoff block)

---

## 1. Executive Summary & Project Identity

### 1.1 Title and pitch
**Working title (Path B, ECE capstone, IEEE Sensors / INDICON framing):**
> *"On unseen machines, sensor bandwidth and on-chip CPW DSP beat 37–40× larger Cloud models — deployed on an ESP32-S3 with an honest two-mode demo bench."*

**Wording check before using the pitch publicly** (the evidence supports a narrower claim than the pitch):
- **Size ratio, verified:** C-W has 671,923 params and C2 has 671,027, against 17,859 for the Edge model (E1-noRMS). That is **≈37.6×**. C1 (262,211) is ≈14.7×. "37–40×" overstates the upper end; **"~38× larger"** is exact.
- **"Beat":**
  - *Paired, same sensor (13.333 kHz):* the Edge V2 pooled MF1 is 0.6785 and C-W is 0.6651. The fold ΔMF1 (C-W − Edge) is +0.087 / −0.185 / +0.027, with a 95% CI of [−0.119, +0.067]. The CI includes 0, so the Cloud showed **no significant gain**; the data do not show the Edge significantly beats it. `PHASE1_SPEC.md` §13 already commits to that wording.
  - *Cross-arm (unpaired):* the 13.333 kHz Edge (0.6785) is well above the best 3.2 kHz Cloud (C2, 0.5518). Here "beats" holds as a point comparison: a better sensor plus DSP on a tiny model outperforms a 38× larger model on the cheap sensor.
- **Defensible pitch:** *"On unseen machines, a 13.3 kHz sensor plus on-chip CPW DSP on an 18K-parameter INT8 model matches ~38× larger Cloud models on the same sensor and clearly outperforms them on a cheap 3.2 kHz sensor — deployed bit-exactly on an ESP32-S3."*

### 1.2 Five headline achievements (verified)
1. **Leak-free, unseen-machine evaluation.** Folds are 3-fold and bearing-disjoint (9 training bearings, 1 per class per fold) with 3 seeds. Every gate was pre-registered and logged. Test and OOD-test bearings were never opened. **126/126 tests pass.**
2. **The sensor bandwidth curve.** All arms use the matched CPW recipe and the same tiny Edge CNN. Pooled Macro-F1 is 0.502 at 3.2 kHz, 0.514 at 6.667 kHz and **0.679 at 13.333 kHz**. The 6.667 → 13.333 kHz step is worth +0.151 on the pre-registered fold-mean statistic, with paired CI [+0.118, +0.254]. The pre-registered buy rule returned **Outcome C → IIS3DWB**.
3. **A bigger Cloud did not help.** C-W (672K), C1 (262K) and C2 (671K) all failed Gate G1 on both sensor arms, with fold-mean ΔMF1 of −0.024 (13.333 kHz) and −0.008 (3.2 kHz). The diagnosis is that larger models memorize the training bearings (bearing-ID probe 0.96–1.00, training accuracy 1.000) and trade accuracy between held-out bearings instead of adding information.
4. **Honest calibration results, including the negatives.**
   - Margin-based abstention beats random (error-AUROC 0.7235; Δ20 = +0.0416, CI [+0.0215, +0.0638]) but missed the pre-registered +0.05 bar.
   - The fixed non-softmax fallback (Mahalanobis) failed (AUROC 0.3519).
   - The terminal rule fired and the PU calibration line was closed.
   - Temperature scaling halves ECE (0.2247 → 0.1147).
   - INT8 PTQ-sim costs ΔMF1 −0.0027 and adds no threshold violations.
5. **A real INT8 model running bit-exactly on ESP32-S3 firmware under QEMU.**
   - The TFLite file is 26,880 B and uses 5 TFLM ops. It is within ≤ 1 LSB of the PyTorch PTQ reference on 100% of 3,126 windows.
   - The ESP-IDF v5.5.6 firmware (C++ CPW DSP + TFLM) shows **0-LSB logits, 5120/5120 identical INT8 inputs and 20/20 argmax** over the framed TCP HIL protocol.
   - Resources: app binary 394.9 KiB; tensor arena 15,148 B used of 64 KiB reserved.

### 1.3 Plain-English glossary
*Each term gets one line. Gate names (G-M, G0, G1, G2-A, G3) are defined in §3.4.*

**Signals & DSP**
| Term | Plain-English definition |
|---|---|
| ODR (output data rate) | How many samples per second a digital sensor delivers. |
| Nyquist frequency | Half the sample rate. Frequencies above it cannot be represented: 3.2 kHz → 1.6 kHz; 13.333 kHz → 6.667 kHz. |
| Bandwidth (sensor) | The highest vibration frequency the sensor actually passes. It can be lower than Nyquist. |
| Decimation / `resample_poly` | Lowering the sample rate (e.g., 64 kHz × 5 / 24 = 13.333 kHz) with an anti-alias filter, so high frequencies don't fold back. |
| Window | A fixed-length chunk of signal processed at once. V2 uses 4,096 samples ≈ 307 ms. |
| FFT / rFFT | The fast Fourier transform: converts a window into its frequency content. rFFT is the version for real-valued signals. |
| Hann window | A smooth taper applied before the FFT so the chunk edges don't create fake frequencies. |
| Power spectrum | Energy at each frequency bin. A bin is 3.255 Hz wide in V2. |
| Envelope analysis | Extracts the repetition rate of impacts. A bearing defect "rings" a high-frequency resonance once per ball pass, and the envelope reveals that pass rate. |
| BPFO / BPFI | Ball-pass frequency of the outer / inner race: the impact rate a defect on that race produces. It is set by shaft speed and bearing geometry. |
| CPW (cepstrum pre-whitening) | Flattens the spectrum's magnitude to 1 and keeps only the phase. Strong tones and resonances stop dominating, and impacts stand out in the envelope without choosing a filter band. |
| Kurtogram / spectral kurtosis | Ranks frequency bands by impulsiveness, to pick an envelope filter band automatically. |
| `log1p` vs gain-invariant log | `log(1+p)` depends on absolute signal level. `log(p + 1e-4·mean(p))` followed by a z-score gives the same output whatever the sensor gain. |
| z-score | Subtract the mean and divide by the standard deviation, so that only shape (not level) remains. |
| Gain invariance | The output doesn't change if the signal is scaled by any constant (mounting, sensitivity). |
| MCSA | Motor-current signature analysis: diagnosis from the motor's electrical current instead of vibration. |
| VFD / PMSM | Variable-frequency drive / permanent-magnet synchronous motor. Paderborn's motor has 4 pole pairs, so supply frequency = 4 × shaft frequency. |

**ML evaluation**
| Term | Plain-English definition |
|---|---|
| Macro-F1 (MF1) | The average F1 score over classes, with each class weighted equally. F1 balances precision and recall. 0.33 ≈ chance for 3 classes. |
| Worst-class recall | The recall of the class the model handles worst. It is a floor on how badly any fault type can be missed. |
| Window-level vs bearing-level MF1 | Scoring every 307 ms window, versus one majority-vote decision per bearing (n = 9). |
| OOF (out-of-fold) | Predictions on bearings the model never trained on. |
| Bearing-disjoint CV | Cross-validation where all windows of a physical bearing sit in the same fold, so the model is always tested on an unseen machine. |
| `StratifiedGroupKFold` | The scikit-learn splitter that builds such folds, balanced by class. |
| Bearing-bootstrap 95% CI | Resample whole bearings with replacement 2,000 times. The middle 95% of results is the uncertainty range. |
| Seed | A random initialization. Seeds measure optimization noise, not machine-to-machine variability. |
| AUROC | The probability that a randomly chosen positive gets a higher score than a randomly chosen negative. 0.5 = random, 1.0 = perfect. |
| Error-detection AUROC | AUROC of an uncertainty score at separating the model's wrong predictions from its right ones. |
| Selective prediction / abstention | Letting the model say "I don't know" (abstain) on uncertain windows. |
| Budget b | The fraction of windows the model may abstain on or defer. |
| Selective risk R(b) | The error rate over all windows when abstained windows count as no error. |
| AURC | Area under the risk–coverage curve. Lower is better. |
| Δ20 | Risk reduction at a 20% budget compared with abstaining at random. |
| Deferral | Sending a window to a bigger model (the Cloud) instead of answering locally. |
| CRR (conditional rescue rate) | Among deferred windows that the Edge got wrong, the share the Cloud gets right. |
| HR (harm rate) | Among deferred windows that the Edge got right, the share the Cloud gets wrong. |
| Oracle deferral | The best possible deferral, which sends exactly the Edge-wrong / Cloud-right windows. It is an upper bound. |
| KD (knowledge distillation) | Training a small model to mimic a big model's soft outputs. |
| Memorization / bearing-ID probe | A linear classifier on the model's internal features that predicts which training bearing a window came from. Near 1.0 means the model encodes machine identity. |
| Pre-registration | Writing the decision rule and thresholds down before seeing the result, so they can't be tuned afterwards. |
| Terminal rule | A pre-registered "stop here" condition. Once it fires, no new scores or levers are tried without explicit approval. |

**Calibration & OOD**
| Term | Plain-English definition |
|---|---|
| Logit / softmax / margin | Logits are raw class scores. Softmax turns them into probabilities. Margin is the gap between the top two logits; a small margin means uncertain. |
| MSP / entropy / energy | Three common confidence scores: max softmax probability, spread of the probabilities, and `−logsumexp(logits)`. |
| Calibration | Whether a stated "80% confident" is right 80% of the time. |
| ECE | Expected calibration error: the average gap between confidence and accuracy, over 15 bins. |
| NLL / Brier | Two further calibration-sensitive error scores. Lower is better. |
| Temperature scaling (T) | Divide the logits by one number T to fix over- or under-confidence. T > 1 means the model was over-confident. |
| Conformal prediction / LAC | Builds a prediction set that contains the true label with a chosen probability (e.g., 90%), assuming test data look like calibration data. |
| CRC (conformal risk control) | Picks a threshold so that the expected loss on a new unit stays ≤ α. Here the unit is a machine, so it bounds the average over new machines, not each machine. |
| CRC-CV (approximate) | Our cross-fitted CRC. The calibration bearings were scored by different fold models, so no finite-sample guarantee is claimed. |
| α (alpha) | The target risk level, e.g., 0.20. The floor is 1/(n+1) = 0.143 with n = 6 calibration machines. |
| OOD (out-of-distribution) | Data unlike anything trained on. Here that means the compound inner+outer fault bearings (KB*). |
| Silent Miss Rate | The share of faulty OOD windows predicted *Healthy* and not flagged. It is the dangerous failure. |
| `a(x) = p_OR · p_IR` | A fault-type ambiguity score. It is high when the model is torn between outer- and inner-race. |
| Mahalanobis distance / Ledoit-Wolf | Distance to each class centre in feature space, using a shrinkage-stabilized covariance. |

**Embedded**
| Term | Plain-English definition |
|---|---|
| INT8 | 8-bit integer arithmetic, which is much cheaper on an MCU than 32-bit float. |
| Scale / zero point | `real ≈ scale × (int8 − zero_point)`: the mapping between INT8 and real values. |
| LSB | Least significant bit: one INT8 step. "0 LSB difference" = bit-identical. |
| PTQ | Post-training quantization: convert a trained float model to INT8 without retraining. |
| PTQ-sim | A PyTorch simulation of that conversion. |
| QAT | Quantization-aware training. Not used. |
| BN folding | Merging BatchNorm into the preceding convolution's weights before export. |
| TFLite / FlatBuffer | TensorFlow Lite's compact model file format. |
| TFLM | TensorFlow Lite for Microcontrollers, the interpreter that runs that file on the ESP32-S3. |
| Tensor arena | One static RAM block that TFLM uses for all intermediate tensors. |
| MACs | Multiply-accumulate operations: the compute cost per inference. |
| esp-dsp / esp-nn | Espressif's optimized DSP (FFT) and neural-network kernel libraries, which use the ESP32-S3 SIMD instructions. |
| ESP-IDF | Espressif's official SDK and build system (`idf.py`). |
| sdkconfig | The ESP-IDF build configuration. |
| PSRAM | External pseudo-static RAM: large but slower. N16R8 = 16 MB flash + 8 MB octal PSRAM. |
| DIRAM / IRAM / .bss | Internal on-chip RAM regions. .bss holds zero-initialized static buffers. |
| QEMU | An emulator that runs the real ESP32-S3 firmware binary on a PC. It is functionally exact, but its timing is not real. |
| HIL (hardware-in-the-loop) | The host PC streams recorded sensor data into the device or emulator over a serial link and checks the outputs. |
| CRC-16/CCITT | A 16-bit checksum on each serial frame. **Not** the same as conformal risk control. |
| `cfg_hash` | A 12-hex-digit content hash of the DSP/data configuration, stamped on every artifact so mismatched data can't be mixed silently. |
| INA219 | An I²C current/power sensor, planned for measuring energy per inference. |
| SPI FIFO | A sensor-side buffer read over the SPI bus. It lets the MCU collect 26.7 kHz samples in bursts. |

---

## 2. Project Evolution & Key Strategic Decisions (Chronological Story)

### 2.1 Git history (`git log --oneline`, oldest → newest)
| Commit | Milestone |
|---|---|
| `39791fa` | Initial commit |
| `babeafb` | Monorepo skeleton |
| `33615fc` | Leak-free Paderborn 3,200 Hz anti-aliased dataset pipeline (Step 1) |
| `67985bb` | Step 2: locked 3-class + OOD DSP pipeline (2×128 spectra, 19 scalars, golden vectors), `cfg_hash=cdc1e23be589` |
| `ee53572` | Step 3 handoff summary (`docs/STEP3_HANDOFF.md`) |
| `51acb33` | Locked Phase 1 Edge–Cloud gap-check specification |
| `6c1cc50` | Updated machine-level CRC blueprint (Option B + C-lite) and citation fixes |
| `93d2e98` | Slice 1: EdgeSpecCNN, leak-free CV loader, Gate G-M stress test (3.2 kHz) |
| `1cb63f5` | Slice 2: 13.333 kHz wideband profile, kurtogram band selection, Gate G0 |
| `5f8c4ed` | Slice 2b: gain-invariant log, CPW variants V1–V3; G0 PASS; G-M CONFIRMED |
| `8cc8365` | Slice 3 + P1-C: Cloud G1 NO-GO on both arms; V2 abstention risk control (negative result) |
| `e446420` | Path B: 3.2k / 6.667k / 13.333k CPW bandwidth curve (IIS3DWB verdict) + INT8 TFLite export |
| `a7dab29` | ESP-IDF v5.5.6 V2 CPW + INT8 TFLM firmware and Mode A HIL (0-LSB QEMU parity) |

### 2.2 The story in seven acts
**Act 1: The original idea (Steps 1–2, `docs/STEP3_HANDOFF.md`).**
- **Design:** a hybrid Edge–Cloud predictive-maintenance system.
  - The ESP32-S3 + ADXL345 (3.2 kHz) runs float32 DSP and an INT8 classifier.
  - Ambiguous or novel windows go to an RTX 3080 Cloud model, through a temperature-calibrated Bayes-risk rule and an OOD gate.
- **Findings during Step 2:**
  - The Paderborn motor is a VFD-driven 4-pole-pair PMSM. Supply is 60/100 Hz, not 50 Hz mains, and the supply lock went from 70.95% to 99.91% once that was fixed.
  - A 4th "Combined" class was untrainable: one bearing gave 0.000 recall, so KB* became OOD.
  - The 19 hand-crafted scalars collapsed across bearings (CV MF1 0.189–0.330), because between-bearing drift on healthy bearings is 1.65–2.92× the within-bearing variance.
  - Raw-feature Mahalanobis OOD came out inverted (AUROC 0.16–0.21).
  - The compact `S (2×128)` = [log raw spectrum, log envelope spectrum] became the Edge input.

**Act 2: Reframing around machines (Phase 1 spec, Option B + C-lite).**
- **Thesis:** in predictive maintenance the unit of shift is the **machine**, and errors are machine-systematic. A window-level confidence rule can be calibrated on average and still silently exceed its risk target on a particular unseen machine.
- **Proposal:** machine-level Conformal Risk Control on the INT8 logits that are actually deployed.
- **Gates pre-registered:** G-M, G0, G1, G2 and G3 (§3.4).
- **Audit finding that killed the old "3.2 kHz > 16 kHz" Step-1 result:** that comparison was confounded (different window, band and bin width), and the Step-1 "0.712" SpecCNN was an optimistic best-epoch, single-seed, 25%-data number.

**Act 3: The 3.2 kHz arm fails; bandwidth fixes it (Slices 1, 2, 2b).**
- At 3.2 kHz (ADXL345-like) the best Edge reached only 0.551 MF1: **G0 FAIL**.
- Re-building Paderborn at 13.333 kHz (IIS3DWB-like) passed G0 (`13k3` 0.657).
- Fixing the scale-dependent `log1p` and replacing the kurtogram band filter with CPW gave **`V2` = 0.679**, which was locked.
- G-M was CONFIRMED on every arm: per-machine failure is real.

**Act 4: The Cloud doesn't help (Slices 3A and 3B).**
- A 672K-parameter Cloud on the same 13.333 kHz sensor (C-W), plus a 262K and a 671K Cloud on 3.2 kHz (C1, C2), all failed Gate G1.
- Deferral to the Cloud barely moved accuracy (hybrid 0.689 → 0.689 at 20% for C-W).
- Because the gap was < 0.04 on **both** arms, the pre-registered **P-1 pivot** fired: selective prediction with "defer = abstain / request inspection".

**Act 5: Abstain-and-inspect is real but small; the terminal rule fires (P1-C, P-2).**
- Margin abstention passed A, C and D of Gate G2-A but missed B by design: Δ20 = 0.0416 < 0.05, and that value was already visible before pre-registration.
- The single pre-registered fallback score (P-2 Mahalanobis) was **anti-informative** (AUROC 0.3519).
- Per the terminal rule, the PU calibration line was closed as a documented negative result.

**Act 6: The Path B pivot (user decision 2026-12-05; spec §13).**
- **Claim under test:** on unseen machines, sensor bandwidth and on-chip DSP matter more than a bigger Cloud model.
- **Evidence:** a pre-registered bandwidth curve (3.2 / 6.667 / 13.333 kHz, all with the CPW recipe) showed the gain lives in the 6.667 → 13.333 kHz step.
- **Buy decision:** **Outcome C → IIS3DWB**.
- The locked V2 model was exported to real full-integer INT8 TFLite.

**Act 7: Firmware (ESP-IDF v5.5.6, ESP32-S3 N16R8).**
- The V2 CPW DSP was ported to C++ (esp-dsp) and the INT8 model runs on TFLM (esp-tflite-micro + esp-nn).
- A boot self-test and a framed binary HIL protocol were added.
- Under QEMU, the end-to-end firmware output is **bit-identical** to the Python reference on 20 fold-0 OOF windows.
- **Not yet done:** real-silicon latency and energy measurement.

### 2.3 Locked decisions and their reasons
| # | Decision | Why (evidence) |
|---|---|---|
| D1 | **3 classes (Healthy, Outer_Race, Inner_Race); KB* compound faults = OOD** | With only one Combined bearing in train, 3-fold grouped CV left a fold with zero Combined training examples (0.000 recall). The 3-class setup gives 3 bearings per class. |
| D2 | **Spectral input `S (2×128)` instead of 19 scalars** | Between-bearing drift on the scalars was 1.65–2.92× within-bearing variance, and the scalars collapsed to MF1 0.189–0.330. Per-window-normalized spectra generalized. |
| D3 | **E1-noRMS (no `log vib_rms` scalar) as the Edge model** | `vib_rms` has 2.49× between-bearing drift. E1-noRMS ≥ E1 on 3.2 kHz (0.551 vs 0.531), and the deployed model needs only `S`. |
| D4 | **Bearing-disjoint 3-fold CV with fixed recipes, no early stopping; `val` = one-shot readout only** | 9 training bearings is the binding limit, so any tuning on val (3 bearings) would overfit. Independent units are folds/bearings, not seeds. |
| D5 | **13.333 kHz (IIS3DWB-class) as the primary arm; 3.2 kHz kept as the ADXL345 ablation** | 3.2 kHz failed G0 (0.551). 13.333 kHz passed (0.657 → 0.679). |
| D6 | **Lock `V2` (accelerometer-only CPW) over `V3` (order-axis, needs RPM)** | V3 is +0.008 MF1 (0.6869 vs 0.6785), within seed noise. V3 needs shaft speed at run time (in PU it was estimated from VFD phase current, `f_dom / pole_pairs`), which a standalone vibration node doesn't have. V2 has the cleanest Healthy recall (K002 0.945 median) and no kurtogram leak. V3 stays as the speed-aware ablation; `13k3` is the bandwidth-only control; `V1` is rejected. The selection was made on OOF and is logged as selection-biased in `runs/hp_ledger.csv`. |
| D7 | **Drop the Cloud / KD teacher as a headline** | G1 NO-GO on both arms. Teachers are no better than their students, and in-fold teacher outputs are memorized (train accuracy 1.000), so soft labels carry almost nothing. |
| D8 | **Close PU calibration after the P-2 terminal rule** | G2-A margin = Not met. The P-2 re-test = Failure (AUROC 0.3519). The pre-registered terminal rule says to stop, with no new scores, thresholds or levers without approval. |
| D9 | **Buy the IIS3DWB (not the ADXL345 or a 6.667 kHz IMU)** | The pre-registered buy rule (spec §13.2), evaluated once, gave **Outcome C**: `v2_6k67` fails G0 (MF1 0.5137 < 0.60; worst-class 0.1517 < 0.35). Δ = +0.1509 ≥ 0.04 also points to the IIS3DWB. Matched CPW at 3.2 kHz doesn't rescue the ADXL345 (0.502 vs the frozen 0.551). Cost per spec §13.2: 6.667 kHz SPI IMU ₹500–800 vs IIS3DWB ≈ ₹4k import. |
| D10 | **Native ESP-IDF v5.5.6 instead of PlatformIO** | The repo still has stale PlatformIO ignore lines, but the firmware is a native IDF project. The reasons are engineering ones, not a measured comparison: (a) `esp-tflite-micro` 1.4.4, `esp-nn` 1.6.0 and `esp-dsp` 1.8.2 come pinned from the IDF Component Registry (`dependencies.lock`); (b) `idf.py qemu` provides the QEMU flash/efuse images used for HIL; (c) `sdkconfig.defaults` + `sdkconfig.defaults.hw` overlays give one source tree for both QEMU and the board; (d) `idf.py size` gives the DIRAM/IRAM report quoted in §5. |
| D11 | **Deploy fold-0 / seed-0 V2 weights** | This is the checkpoint exported with parity evidence (`runs/v2/E1-noRMS_f0_s0.pt`). Its own OOF window set (K001, KA04, KI16) is available as leak-free golden data. No all-9-bearing final model has been trained (spec §5 step 6 is still open). |
| D12 | **UORED-VAFCLS deferred to an optional post-hardware bandwidth replication** | It was planned in spec §10 for a guaranteed machine-level CRC. The CRC line is closed (D8). UORED modeling has not started. Its best remaining value is to replicate the 3.2 / 6.667 / 13.333 kHz curve on a second dataset. |
| D13 | **Parity tolerances fixed before results** | Firmware: `kTolS = 1e-3`, ≥ 99% identical INT8 inputs, ≤ 1 LSB logits, 100% argmax (`firmware/main/main.cc`). Export: < 1e-5 FP32, ≤ 2 LSB on ≥ 99% of windows, |ΔMF1| ≤ 0.005 (spec §13.3). They were never widened. |

---

## 3. Dataset, Strict Evaluation Protocol & Anti-Leakage Hygiene

### 3.1 Paderborn University (PU) bearing dataset, as used here
- **Original recordings:** 64 kHz vibration + motor phase current. The test rig is a VFD-driven PMSM with 4 pole pairs. There are 4 operating regimes: `N09_M07_F10` (900 RPM) and `N15_M01_F10`, `N15_M07_F04`, `N15_M07_F10` (1500 RPM).
- **Only real-damage bearings are used.** Artificial-damage bearings are an unrun conditional ablation (P1-D).
- **Splits** (`ml/configs/experiment.yaml`):

| Split | Healthy (0) | Outer_Race (1) | Inner_Race (2) | Rule |
|---|---|---|---|---|
| `train` | K001, K002, K003 | KA04, KA15, KA16 | KI04, KI14, KI16 | 3-fold bearing-disjoint CV only |
| `val` | K004 | KA22 | KI17 | one-shot sanity readout; **not yet read** |
| `test` (locked) | K005, K006 | KA30 | KI18, KI21 | **never loaded or scored** |
| OOD-dev | – | – | – | **KB23** (compound inner+outer), used for score diagnostics only |
| OOD-test (locked) | – | – | – | **KB24, KB27**: same rules as `test` |

- **Frozen folds** (held-out bearings per fold, [H, OR, IR]). They come from `StratifiedGroupKFold(n_splits=3, shuffle=False)` and are asserted at every load:
  - fold 0: **K001, KA04, KI16**
  - fold 1: **K002, KA16, KI04**
  - fold 2: **K003, KA15, KI14**
- **Window counts:**
  - 3.2 kHz train: 17,305 windows (1024 samples, stride 512).
  - 13.333 kHz and 6.667 kHz train: 18,026 windows each (307.2 ms, 50% overlap).
  - OOF evaluation windows (every 2nd window per file → non-overlapping): 13.333 kHz 9,369 (3,126 / 3,122 / 3,121); 3.2 kHz 8,656 (2,889 / 2,884 / 2,883).
  - KB23: 1,042 windows.

### 3.2 Leak-prevention architecture
1. **Load-time guards** (`ml/src/models/data.py`):
   - `LOADABLE_SPLITS = ("train", "val", "ood_combined")`, so `load_split("test")` and `load_features("test")` raise `ValueError`.
   - `OOD_TEST_BEARINGS = ("KB24", "KB27")` are dropped by `meta` before any array is aligned, and an assert re-checks that none remain.
   - The OOD set must equal `{KB23}`.
2. **Bearing-disjoint folds:** the fold list is frozen in the config. An assert checks it equals the `StratifiedGroupKFold` output and has exactly 1 bearing per class per fold.
3. **Chronological / contiguity asserts:**
   - The `meta` format `"{bearing}:{file.mat}"` is regex-checked.
   - Each file's windows must be contiguous.
   - Train windows must overlap exactly (second half of `X[i]` == first half of `X[i+1]`).
   - Only after these asserts pass are OOF windows taken `[::2]` per file (non-overlapping).
   - Bursts are 5 consecutive windows inside one file, and never cross files.
4. **In-fold scaling only:** `log(vib_rms)` is recomputed from `F_raw` and z-scored on fold-training windows. `F_std` (z-scored on all of train) is never used inside CV.
5. **No early stopping:** fixed schedules (Edge 40 epochs, Cloud 30) and the last-epoch checkpoint. HP choices are logged as selection-biased in `runs/hp_ledger.csv`.
6. **Cross-fitted calibration:** for fold k, every threshold, temperature or quantile is fit on the OOF outputs of folds ≠ k from the same seed.
7. **`cfg_hash` artifact tracking:**
   - Every feature file carries the hash of its DSP/data config, and the loader asserts it matches the arm.
   - Hashes: `cdc1e23be589` (frozen 3.2k), `ea58f362469e` (V1), `331f6af89d9b` (13k3), `bde0c8c792c9` (V2), `92e4640166dc` (V3), `0cdc2495fb34` (v2_3k2), `33cc34c015fe` (v2_6k67).
   - The variant builds are train-only (`hash_splits: ["train"]`). The `midband_6k67` build read only the 9 train bearings' `.mat` files.
8. **Claude Code guardrails:** `.claude/settings.local.json` (local, not committed) denies `Read(./data/processed/*test*.npz)`, `Edit(./data/processed/**)`, `git commit`, `git push` and `rm -rf`. It only covers the frozen 3.2k folder; the code guards in item 1 are the primary protection for every arm.
9. **Firmware fixtures are leak-free too:** golden windows are fold-0 OOF **train-split** windows (K001 / KA04 / KI16). The deployed fold-0 model never trained on them.
10. **Tests: 126 passed** (`pytest ml/tests firmware/tools -q`, 25.39 s, run 2026-12-05):

| Test file | Tests | Covers |
|---|---|---|
| `ml/tests/test_edge_ops.py` | 50 | TFLM allow-list walk; params < 30K (E1 17,862 / E1-noRMS 17,859 / E0 10,035); shapes; test guard; ordering asserts; audit fixes (B1 gain-invariant log, CPW finiteness and impact-rate peak, order axis, B4 augmentation, frozen parity) |
| `ml/tests/test_cloud.py` | 29 | Edge↔Cloud OOF row alignment; in-file bursts; test/OOD-test guards; Cloud gain invariance (×0.05, ×37); param counts (C-W = CW-B5 = 671,923) |
| `ml/tests/test_calibration.py` | 24 | risk / CRC / LAC / G2-A logic; score direction; PTQ-sim |
| `ml/tests/test_midband.py` | 11 | 6.667 kHz profile; train-only build |
| `ml/tests/test_tflite_export.py` | 3 | Keras rebuild / export parity |
| `firmware/tools/test_hil_verify.py` | 9 | HIL frame encoding, CRC-16, parsing |

### 3.3 Audit findings and the caveats we refuse to overclaim
*The full text of the independent read-only audit is **[NOT IN REPO]**. Its traceable outputs are the B1/B4 fixes and the "audit 2026-12-04" representation variants. The caveats below are each backed by repo numbers.*

**Checked out clean**
- Fold assignment, test/OOD-test guards, contiguity asserts, in-fold scaling, Edge↔Cloud row alignment (9,369 and 8,656 windows), and cross-fit calibration.
- CPU re-inference vs saved GPU logits: max |Δ| 6.84e-03, argmax agreement ≥ 0.99968.
- The refactored CW re-inferred to max |Δlogit| = 0.0.

**Fixed after the audit**
- **B1:** `log1p` → gain-invariant `log(p + 1e-4·mean(p))`.
- **CPW** instead of the kurtogram band.
- **B4:** scale jitter is applied to the envelope channel only.
- **Kurtogram leak:** the `13k3` band was chosen on all 9 train bearings, including each fold's held-out bearings. V2 needs no band selection.

**Caveats (state these explicitly in the report)**
1. **CRC bounds the *expected* loss on a new machine, not every machine.** Even a valid machine-level CRC says E[L_new] ≤ α averaged over machine draws. On PU, the CRC-CV pass left KA15 (0.259) and KI14 (0.315) above α = 0.20. Also, CRC-CV is *approximate* (different fold models), so no finite-sample guarantee is claimed.
2. **Pooled AUROC flatters within-machine ranking.** Pooled error-AUROC is 0.7235, but within-bearing it is 0.414 (KI04), 0.521 (KI14) and 0.413 (KI16). Much of the pooled value comes from separating easy bearings from hard ones, not from ranking errors inside a machine.
3. **G-M has no null distribution.** "CONFIRMED" means the pre-registered threshold (≥ 2/9 bearings with LAC coverage < 0.80 or error-AUROC < 0.60) was crossed. No permutation or exchangeable-machine null was simulated, so it is not a p-value. With class nested in bearing, some per-bearing failure is expected regardless.
4. **n = 9 bearings means wide CIs.** Example: V2 ensMF1 0.6839 [0.4310, 0.8400]; bearing-level MF1 0.6571 [0.4286, 0.8857]. With n = 6 calibration machines, α < 0.143 is unattainable.
5. **KA15 is 0.000 on every arm** (all Edge and Cloud models, all bandwidths). That accounts for the whole fold-2 Outer deficit. KA15's damage is plastic deformation (indentations), while the other two training Outer-race bearings have fatigue pitting. This damage-mode explanation comes from the PU dataset documentation **[NOT IN REPO; verify against the PU bearing table before citing]**. The KA15 windows are predicted as Inner (90.5% IR / 9.5% H, spec §7).
6. **Cost matrix vs 0/1 loss mismatch:** OR↔IR confusion costs 2/10 = 0.2 normalized. So KA15 has Rcost 0.259 while R01 is 1.000, and cost-weighted CRC never abstains on it (abstention 0.000).
7. **The KB23 OOD result is a single-bearing observation** with the score chosen on KB23 itself. It is not a G3 pass (§4.3).
8. **The bandwidth simulation isolates bandwidth only.** It models no sensor noise floor, mechanical resonance or on-chip anti-alias chain. Check the purchased part's datasheet −3 dB bandwidth.

### 3.4 Pre-registered gates (spec §6–§7, `experiment.yaml: phase1`)
| Gate | Question | Criterion | Outcome |
|---|---|---|---|
| **G-M** | Does window-level deferral break per machine? | ≥ 2/9 bearings with LAC coverage (α = 0.10) < 0.80 or within-bearing error-AUROC < 0.60 | **CONFIRMED on every arm** (3–5/9 bearings) |
| **G0** | Is the Edge viable? | pooled OOF MF1 ≥ 0.60 **and** worst-class recall ≥ 0.35 | 3.2k FAIL; 13k3 / V2 / V3 PASS; v2_3k2 and v2_6k67 below |
| **G1** | Is the Cloud better? | mean fold ΔMF1 ≥ +0.08, Δ > 0 in 3/3 folds, CI lower bound > 0 | **NO-GO on both arms** |
| **G2-A** | Does abstention add value (P-1)? | A: AUROC ≥ 0.70; B: Δ20 ≥ 0.05 with CI > 0; C: AURC ≤ entropy; D: CRC α = 0.20 usable and ≥ 7/9 bearings; F: failure | margin: **Not met** (B fails); P-2: **Failure** → terminal |
| **G3 (soft)** | Do novel faults go silent? | KB23 AUROC ≥ 0.75 and SMR ≤ 5%, with CIs | Point criteria met by a(x), **but not a pass** (score chosen on KB23; no CI possible) |
| **Buy rule** (§13.2) | Which sensor? | A: 6.667k passes G0 and Δ < 0.04; B: passes G0 and Δ ≥ 0.04; C: 6.667k fails G0 | **C → IIS3DWB** |

---

## 4. Complete Verified Experimental Results

*Model = E1-noRMS (`EdgeSpecCNN`, 17,859 params) unless stated. 3 bearing-disjoint folds × 3 seeds.*
*"MF1" = pooled window Macro-F1, mean ± sd over seeds. "ensMF1" = MF1 of seed-mean logits, with a bearing-bootstrap 95% CI (2,000 resamples, stratified by class). "worst" = pooled worst-class recall (seed mean).*

### 4.1 Table 1: Sensor bandwidth & DSP ablation curve
Sources: `runs/hp_ledger.csv`, `runs/bandwidth_curve.csv`, `runs/report_bandwidth.log`, `runs/eval_*_E1-noRMS.log`.

| Arm | Rate | Recipe | `cfg_hash` | MF1 (± sd) | ensMF1 [95% CI] | worst | fold MF1 f0 / f1 / f2 | bearing MF1 [CI] | G0 | G-M (failing bearings) |
|---|---|---|---|---|---|---|---|---|---|---|
| 3.2k frozen | 3.2 kHz | bandpass 600–1400 Hz envelope, `log1p` | `cdc1e23be589` | 0.5509 ± 0.0135 | 0.5518 [0.2873, 0.7864] | 0.3409 | 0.8996 / 0.3293 / 0.2825 | 0.5476 [0.1786, 0.8857] | **FAIL** | CONFIRMED (4/9) |
| 3.2k V1 | 3.2 kHz | frozen + gain-invariant log only | `ea58f362469e` | 0.4908 ± 0.0189 | 0.4890 [0.2658, 0.6795] | 0.1969 | 0.7682 / 0.3002 / 0.2749 | 0.3889 [0.1333, 0.5556] | below | CONFIRMED (5/9) |
| 3.2k `v2_3k2` | 3.2 kHz | matched V2 recipe: raw ≤ 1.4 kHz, CPW 0.5–1.4 kHz | `0cdc2495fb34` | 0.5022 ± 0.0196 | 0.4963 [0.2679, 0.7048] | 0.1999 | 0.7861 / 0.3343 / 0.2580 | 0.3571 [0.1212, 0.5556] | below | CONFIRMED (5/9) |
| 6.667k `v2_6k67` | 6.667 kHz | matched V2 recipe: raw ≤ 3.0 kHz, CPW 0.5–3.0 kHz | `33cc34c015fe` | 0.5137 ± 0.0103 | 0.5012 [0.2614, 0.6253] | 0.1517 | 0.6379 / 0.5382 / 0.2764 | 0.4405 [0.2000, 0.5556] | below | CONFIRMED (4/9) |
| 13.333k `13k3` | 13.333 kHz | bandwidth-only control: raw ≤ 6 kHz, kurtogram envelope band [500, 1500] Hz | `331f6af89d9b` | 0.6569 ± 0.0185 | 0.6694 [0.4221, 0.8370] | 0.4610 | 0.7154 / 0.6518 / 0.4638 | 0.6571 [0.4286, 0.8857] | PASS | CONFIRMED (3/9) |
| **13.333k `V2` (LOCKED)** | 13.333 kHz | gain-invariant log, raw ≤ 6 kHz, CPW 0.5–6 kHz, accelerometer only | **`bde0c8c792c9`** | **0.6785 ± 0.0256** | **0.6839 [0.4310, 0.8400]** | **0.4499** | 0.7340 / 0.7246 / 0.4467 | 0.6571 [0.4286, 0.8857] | **PASS** | CONFIRMED (4/9) |
| 13.333k `V3` | 13.333 kHz | V2 + envelope on a shaft-order axis (needs RPM) | `92e4640166dc` | 0.6869 ± 0.0161 | 0.7019 [0.4515, 0.8688] | 0.5162 | 0.7353 / 0.7066 / 0.4837 | 0.6571 [0.4286, 0.8857] | PASS | CONFIRMED (3/9) |

**Per-bearing window accuracy on the diagnostic bearings.** The first five rows are seed means from `runs/bandwidth_curve.csv`. The `13k3`/`V3` rows are seed **medians** from the G-M tables, because seed-mean rows for those two arms aren't in the bandwidth CSV.
| Arm | K002 (H) | KA15 (OR) | KI04 (IR) | KI14 (IR) | KI16 (IR) |
|---|---|---|---|---|---|
| 3.2k frozen | 0.233 | 0.000 | 0.098 | 0.210 | 0.711 |
| 3.2k V1 | 0.257 | 0.000 | 0.017 | 0.186 | 0.387 |
| 3.2k `v2_3k2` | 0.299 | 0.000 | 0.022 | 0.145 | 0.430 |
| 6.667k `v2_6k67` | 0.694 | 0.000 | 0.136 | 0.192 | 0.127 |
| **13.333k V2** | **0.954** | 0.000 | **0.327** | **0.665** | 0.358 |
| 13.333k `13k3` (median) | 0.802 | 0.000 | 0.360 | 0.732 | 0.328 |
| 13.333k `V3` (median) | 0.797 | 0.000 | 0.366 | 0.785 | 0.378 |

The other four bearings are near-perfect on 13.333k V2 (seed means): K001 0.912, K003 1.000, KA04 0.997, KA16 0.993.

**Δ vs V2** (V2 − arm; per fold, seed means | fold mean | paired bearing-bootstrap 95% CI of pooled ensMF1; `runs/report_bandwidth.log`):
| Arm | per fold | mean | paired CI |
|---|---|---|---|
| 3.2k frozen | −0.1656 / +0.3953 / +0.1642 | +0.1313 | [−0.0570, +0.3347] |
| 3.2k V1 | −0.0342 / +0.4244 / +0.1717 | +0.1873 | [+0.0371, +0.3643] |
| 3.2k `v2_3k2` | −0.0521 / +0.3903 / +0.1887 | +0.1756 | [+0.0259, +0.3583] |
| **6.667k `v2_6k67`** | **+0.0961 / +0.1864 / +0.1703** | **+0.1509** | **[+0.1177, +0.2543]** |

**Buy rule:** `v2_6k67` G0 FAIL (MF1 0.5137 vs 0.6; worst 0.1517 vs 0.35), Δ = +0.1509 (threshold 0.04) → **OUTCOME C: buy IIS3DWB.**
*(The G0 printout says INCOMPLETE for V1 / v2_3k2 / v2_6k67 only because E1 was not trained on those arms; the rule is defined on E1-noRMS.)*

**Shortcut diagnostics (V2):**
- The amplitude-only LogReg reaches MF1 0.2224, with 0.4660 agreement with the Edge.
- The bearing-ID probe on input `S` is 0.9940, and on penultimate features 0.9886.
- For comparison, 3.2k-type arms have amplitude agreement of 0.71 (V1 0.7147, v2_3k2 0.7075).

### 4.2 Key DSP engineering lessons
1. **The `log1p` scale-dependence bug (B1).**
   - `log(1 + p)` behaves like `p` for small power and like `log p` for large power. The spectrum's *shape* therefore depended on absolute amplitude (sensor gain, mounting, load).
   - A unit test shows the frozen recipe changes by > 0.5 (z-units) under ×0.01 gain.
   - **Fix:** `log(p + 1e-4·mean(p))` followed by the per-window z-score. Scaling `p` by g scales the floor by g too, so the z-scored output is exactly gain-invariant (test tolerance 2e-4 at ×0.01 and ×100).
   - The fix alone did not help at 3.2 kHz (V1 0.491 < 0.551). The frozen 3.2k model was partly *using* amplitude, which is a shortcut that doesn't transfer across machines (amplitude-agreement 0.71 vs 0.47 for V2).
2. **Why the kurtogram failed.**
   - The spectral-kurtosis sweep (74 candidate bands, 500–6300 Hz) chose [500, 1500] Hz.
   - That choice was dominated by one bearing (per-bearing median SK at the chosen band: KI16 = 8.26, while K002 = 0.09 and KI14 = 0.21).
   - The band touched the edge of the search range.
   - It was unstable across folds: fold 0's own 6 training bearings would have picked [4250, 5250] Hz; folds 1–2 picked [500, 1500] Hz.
   - It was selected on all 9 training bearings, which **leaks** each fold's held-out bearing into the feature design.
   - CPW needs no band selection, so the leak is removed entirely.
3. **Unwindowed CPW whitening over 0.5–6 kHz.**
   - **Steps:** take the rFFT of the mean-removed window *without* a Hann taper. Set Z[k] = 2·V[k]/max(|V[k]|, floor) for bins 154–1843 (500–6000 Hz), and 0 elsewhere. Inverse FFT → analytic signal → squared magnitude e[n]. Then Hann-window e[n] and take its spectrum. Envelope bins are k = 2..129, i.e. ≈ 6.5–420 Hz at 3.255 Hz/bin.
   - **Why unwindowed:** whitening a Hann-tapered spectrum leaves the taper as a slow modulation that swamps the lowest envelope bins (seen on synthetic impact trains). The unit test asserts that the envelope peak sits on the impact rate or a harmonic.
   - **Gain-invariance:** the whitened spectrum has unit magnitude, so CPW is gain-invariant by construction.
4. **The augmentation physics fix (B4).**
   - Frequency-scale jitter (±3%) now applies to the **envelope channel only**. A speed change moves fault lines (BPFO/BPFI scale with RPM) but not structural resonances, which stay in the same place in the raw spectrum.
   - Other augmentations: one frequency mask per channel (≤ 8 bins, p = 0.5), additive N(0, 0.1), reclip to ±6.
5. **Why the 3–6 kHz band drove the jump.**
   - With the recipe held fixed (CPW), 3.2 → 6.667 kHz gives +0.012 pooled MF1 (0.5022 → 0.5137). 6.667 → 13.333 kHz gives +0.165 (0.5137 → 0.6785).
   - Every 6.667 kHz fold is below V2, and the paired CI excludes 0.
   - Physical reading: bearing defects excite structural resonances, and Step-1 analysis found 73–95% of PU vibration energy above 1.6 kHz, peaking at 3.2–6.4 kHz. Only the wideband arm sees the 3–6 kHz band where the impulsive fault signature lives.
   - The bandwidth-only control `13k3` (raw channel to 6 kHz, envelope band only 0.5–1.5 kHz) already reached 0.657.
   - 6.667 kHz recovers Healthy (K002 0.694 vs 0.299) but loses Inner recall (KI16 0.127).

### 4.3 Table 2: Edge vs Cloud ladder (Gate G1)
Sources: `runs/eval_slice3_g1.log` (13.333 kHz, V2 features, 9,369 OOF windows) and `runs/eval_slice3_3k2_g1.log` (3.2 kHz frozen, 8,656 windows).

**Model sizes.** All counts are verified by tests except Edge-burst5, which has no extra parameters.
| Model | Params | Inputs |
|---|---|---|
| Edge V2 E1-noRMS | 17,859 | V2 `S (2×128)` |
| C-W | 671,923 (~37.6× Edge) | V2 `S` + raw 4,096-sample window (WDCNN 1D-ResNet) + GPU log-STFT (257×65); gain-invariant |
| CW-B5 | 671,923 | C-W encoder, mean-pooled over a 5-window in-file burst (1.54 s) |
| C1 (3.2k) | 262,211 (~14.7×) | frozen `S` + z(log vib_rms) |
| C2 (3.2k) | 671,027 (~37.6×) | C1 + raw 1,024 + log-STFT (65×65) |

**Accuracy**
| Arm | f0 | f1 | f2 | MF1 | ensMF1 [CI] | bearing MF1 [CI] | worst |
|---|---|---|---|---|---|---|---|
| **13.333k Edge V2** | 0.7340 | 0.7246 | 0.4467 | 0.6785 ± 0.0256 | 0.6839 [0.431, 0.840] | 0.6571 [0.429, 0.886] | 0.4499 |
| C-W | 0.8210 | 0.5392 | 0.4740 | 0.6651 ± 0.0169 | 0.6641 [0.414, 0.854] | 0.7778 [0.500, 1.000] | 0.5129 |
| Edge-burst5 (logit avg, control) | 0.7396 | 0.6773 | 0.4724 | 0.6827 ± 0.0167 | 0.6800 [0.443, 0.859] | 0.6571 [0.429, 0.886] | 0.4234 |
| C-W burst5 logit avg (C4) | 0.8660 | 0.4618 | 0.4750 | 0.6634 ± 0.0175 | 0.6653 [0.404, 0.867] | 0.7778 [0.500, 1.000] | 0.4822 |
| CW-B5 (trained burst) | 0.8791 | 0.6739 | 0.4684 | 0.7238 ± 0.0233 | 0.7307 [0.446, 0.903] | 0.7778 [0.500, 1.000] | 0.5923 |
| **3.2k Edge E1-noRMS** | 0.8996 | 0.3293 | 0.2825 | 0.5509 ± 0.0135 | 0.5518 [0.287, 0.786] | 0.5476 [0.179, 0.886] | 0.3409 |
| 3.2k Edge E1 (matched input) | 0.8398 | 0.3336 | 0.2908 | 0.5312 ± 0.0139 | 0.5281 [0.295, 0.728] | 0.5476 | 0.3020 |
| C1 | 0.8274 | 0.3448 | 0.2721 | 0.5287 ± 0.0413 | 0.5198 [0.281, 0.728] | 0.5476 | 0.2821 |
| C2 | 0.9443 | 0.3095 | 0.2348 | 0.5518 ± 0.0359 | 0.5660 [0.263, 0.855] | 0.5476 | 0.3258 |

**Gate G1 deltas (Cloud − Edge, window MF1)**
| Comparison | per fold | mean | paired 95% CI | Verdict |
|---|---|---|---|---|
| **C-W − Edge V2** (G1 candidate, 13.333k) | +0.0870 / −0.1854 / +0.0273 | **−0.0237** | [−0.1187, +0.0667] | **NO-GO** (0/3 criteria) |
| C-W C4 − Edge-burst5 (fair burst) | +0.1264 / −0.2155 / +0.0026 | −0.0288 | [−0.1406, +0.0933] | secondary |
| CW-B5 − Edge-burst5 (fair burst) | +0.1395 / −0.0034 / −0.0039 | +0.0440 | [−0.0149, +0.1284] | secondary, not G1-eligible |
| C1 − Edge E1-noRMS (3.2k) | −0.0722 / +0.0155 / −0.0104 | −0.0223 | [−0.0648, +0.0008] | – |
| **C2 − Edge E1-noRMS** (best 3.2k, selection-biased) | +0.0446 / −0.0198 / −0.0476 | **−0.0076** | [−0.0570, +0.0675] | **NO-GO** (0/3) |
| C2 − Edge E1 (matched input) | +0.1045 / −0.0241 / −0.0560 | +0.0081 | [−0.0654, +0.1246] | secondary |
| C2 C4 − Edge-burst5 (3.2k) | +0.0064 / +0.0276 / −0.0545 | −0.0068 | [−0.0718, +0.0535] | secondary |

Cross-arm (unpaired): best 3.2k Cloud C2 0.5518 vs 13.333k Edge V2 0.6785.
**P-1 condition MET:** the gap is < 0.04 on both arms.

**Hybrid deferral.** The Edge defers its lowest-margin windows. Results are means over seeds; Edge seed s is paired with Cloud seed s.
| Arm → Cloud | Edge acc | hybrid acc @10 / 20 / 30% | hybrid MF1 @20% | CRR@20% | HR@20% | precision@20% | oracle acc |
|---|---|---|---|---|---|---|---|
| V2 → C-W | 0.6893 | 0.6898 / 0.6892 / 0.6831 | 0.6817 | 0.345 | 0.369 | 0.517 | 0.7518 |
| V2 → C-W C4 | 0.6893 | 0.6911 / 0.6899 / 0.6863 | 0.6801 | 0.357 | 0.373 | 0.517 | 0.7574 |
| V2 → CW-B5 | 0.6893 | 0.7018 / 0.7119 / 0.7183 | 0.7027 | 0.457 | 0.253 | 0.517 | 0.7822 |
| 3.2k → C1 | 0.5639 | 0.5618 / 0.5613 / 0.5578 | 0.5458 | 0.189 | 0.458 | 0.689 | 0.6009 |
| 3.2k → C2 | 0.5639 | 0.5647 / 0.5666 / 0.5676 | 0.5522 | 0.193 | 0.386 | 0.689 | 0.6020 |

**Per-bearing trades (seed-mean accuracy; spec §12 Slice 3B diagnosis 4):**
| Comparison | Gains | Losses |
|---|---|---|
| C-W vs V2 Edge | KI16 +0.235, KI14 +0.092 | **K002 −0.383** (0.954 → 0.571), KI04 −0.139 |
| CW-B5 vs V2 Edge | KI16 +0.388, KI14 +0.085 | K002 −0.086, KI04 −0.023 |
| 3.2k C2 vs E1-noRMS | KI16 +0.130, KA16 +0.078 | KI04 −0.058, KI14 −0.119 |
| **Sensor/DSP change on the Edge (3.2k → V2)** | **pooled MF1 +0.128; K002 +0.721, KI14 +0.455, KI04 +0.229, KA16 +0.160** | KI16 0.711 → 0.358 |

**Honest diagnosis**
1. **Memorization of the training bearings:**
   - training accuracy is 1.000 in every Cloud run, with a train-OOF gap of 0.10–0.42;
   - the within-class bearing-ID probe on penultimate features is 0.96–0.98 (C-W), 0.97–1.00 (CW-B5) and 0.970 / 0.971 (C1 / C2).
   - With 6 training bearings per fold, extra capacity memorizes machine identity.
2. **Trading bearings:**
   - Larger models moved individual held-out bearings in both directions, often in different folds.
   - The raw/STFT branches of C-W brought back the Healthy false alarms (K002) that CPW had removed.
3. **A shared blind spot:** KA15 = 0.000 for every Edge and Cloud arm.
4. **Amplitude:**
   - 13.333k C-W is gain-invariant by construction (amplitude agreement 0.29–0.58, comparable to the Edge's 0.42–0.54).
   - The 3.2k Clouds lean on amplitude (agreement 0.72 / 0.71).
5. **The only Cloud value is the burst:**
   - CW-B5 lifts hybrid accuracy +0.023 at 20% (HR 0.25).
   - Its oracle ceiling of 0.782 means only ≈ 9% of windows are Edge-wrong and Cloud-right.
   - CW-B5 fold-1 seed variance is large (MF1 0.688 / 0.792 / 0.542).

### 4.4 Table 3: Abstain-and-inspect, CRC, OOD and INT8 simulation (P1-C, P-2)
Source: `runs/eval_p1c.log`. The Edge is V2 E1-noRMS with 9 OOF runs; KB23 has 1,042 windows (OOD-dev only). No training was done, and test, `features_test`, KB24 and KB27 were never opened. Pre-registration: spec §4.4, the §4.6 amendment and §7 G2-A, all dated 2026-12-04 and written before the run.

**(a) Pooled selective-risk curves** (0/1 loss, abstained = 0, mean over seeds)
| Rule | 10% | 20% | 30% | 50% | AURC | error-AUROC |
|---|---|---|---|---|---|---|
| **margin** | 0.2563 | **0.2070** | 0.1634 | 0.0879 | **0.1567** | **0.7235** |
| entropy | 0.2595 | 0.2084 | 0.1660 | 0.0898 | 0.1589 | 0.7176 |
| TS-cost (Bayes) | 0.2657 | 0.2540 | 0.2493 | 0.1593 | 0.2795 | 0.5065 |
| random | 0.2796 | 0.2486 | 0.2175 | 0.1554 | – | – |
| P-2 Mahalanobis | 0.3033 | 0.2833 | 0.2552 | 0.1935 | 0.3990 | 0.3519 |

R(0) = 0.3107 (0/1) and 0.1079 (cost). TS-cost under-abstains at 30–50% (realized 0.264 / 0.469), consistent with ties in its score (not investigated).

**(b) Gate G2-A**
| Condition | Margin rule | P-2 Mahalanobis (one re-test) |
|---|---|---|
| A: pooled error-AUROC ≥ 0.70 | **0.7235** CI [0.6023, 0.8458]: pass | 0.3519 CI [0.2375, 0.5189]: fail |
| B: Δ20 ≥ 0.05 and CI lower bound > 0 | **+0.0416** CI [+0.0215, +0.0638] (abstention 0.2029): **fail** (known before running: ≈ 0.041) | −0.0348 CI [−0.0757, +0.0030]: fail |
| C: AURC ≤ entropy | 0.1567 ≤ 0.1589: pass (diff −0.0022 CI [−0.0046, +0.0001]) | 0.3990 vs 0.1589: fail |
| D: CRC-CV α = 0.20 (cost) usable, ≥ 7/9 bearings | abstention 0.1802, 7/9: pass | 0.2834, 7/9: pass |
| F: failure trigger | false | **true** |
| **Outcome** | **Not met → P-2** | **Failure → TERMINAL RULE: stop** |

P-2 is anti-informative. It abstains on bearings the Edge gets right (K001 0.759, K003 0.570) and barely on ones it gets wrong (KA15 0.022, KI04 0.004). Distance in penultimate space tracks bearing identity, not correctness.

**(c) CRC-CV** (approximate, n = 6 calibration bearings, margin rule)
| Setting | Result |
|---|---|
| α = 0.10 (cost and 0/1) | **INFEASIBLE** (floor 1/(n+1) = 0.143 > α) |
| α = 0.20, cost loss | held-out abstention **0.1802**; calibration abstention per fold [0.2758, 0.2357, 0.0]; R_b ≤ α on **7/9**, `usable`. Violations: **KA15 0.259, KI14 0.315** (both fold 2; calibrating on folds 0+1 needs no abstention, so θ̂ = +∞ for fold 2). α*(b) = 0.1984 / 0.1846 / 0.1625 at b = 20 / 30 / 50% |
| α = 0.20, 0/1 loss | held-out abstention **0.5452**; 8/9; `costly` (KA15 0.618). α*(b) = 0.3202 / 0.2824 / 0.2145 |
| Miss-cost sweep (cost CRC, α = 0.20) | miss cost 5 / 10 / 20 → abstention 0.3391 / 0.1802 / 0.1078; bearings 7 / 7 / 8 of 9 |

**KA15 cost vs 0/1 mismatch:** R01 = 1.000 but Rcost = 0.259, because 92.6% of its windows are OR→IR confusions at normalized cost 0.2. Cost-weighted CRC therefore assigns it abstention 0.000. The cost matrix encodes "a missed fault is 10× a false alarm; type confusion is 2×", so KA15 counts as *mostly cheap* errors even though every window is wrong.

**(d) Per held-out bearing** (margin, median over seeds; b = 20%)
| Bearing | R01 b=0 | Rcost b=0 | R01 @20 | Rcost @20 | abstain | miss | FA | OR↔IR | err-AUROC | LAC cov 0.05 / 0.10 / 0.20 |
|---|---|---|---|---|---|---|---|---|---|---|
| K001 | 0.095 | 0.010 | 0.035 | 0.003 | 0.153 | 0 | 0.095 | 0 | 0.890 | 1.000 / 1.000 / 0.993 |
| K002 | 0.055 | 0.005 | 0.004 | 0.000 | 0.164 | 0 | 0.055 | 0 | 0.938 | 1 / 1 / 1 |
| K003 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 1 / 1 / 1 |
| KA04 | 0 | 0 | 0 | 0 | 0.025 | 0 | 0 | 0 | 0.983 | 1 / 1 / 1 |
| **KA15** | **1.000** | 0.259 | 0.856 | 0.197 | 0.144 | 0.074 | 0 | 0.926 | NA | 0.018 / 0.000 / 0.000 |
| KA16 | 0.003 | 0.001 | 0 | 0 | 0.037 | 0 | 0 | 0.003 | 0.940 | 1 / 1 / 1 |
| KI04 | 0.629 | 0.227 | 0.298 | 0.111 | 0.569 | 0.092 | 0 | 0.502 | 0.414 | 0.997 / 0.992 / 0.866 |
| KI14 | 0.315 | 0.315 | 0.212 | 0.212 | 0.340 | 0.315 | 0 | 0 | 0.521 | 0.953 / 0.865 / 0.726 |
| KI16 | 0.626 | 0.125 | 0.459 | 0.092 | 0.359 | 0 | 0 | 0.626 | 0.413 | 0.989 / 0.967 / 0.793 |

**(e) Calibration (pooled OOF, FP32)**
- Cross-fit T per fold: 4.9799 / 5.0662 / 2.3698. The Edge is strongly over-confident.
- T = 1: ECE 0.2247, NLL 1.4693, Brier 0.5224.
- Cross-fit T: **ECE 0.1147**, NLL 0.9106, Brier 0.4777.

**(f) KB23 OOD observation** (mean over 9 runs; τ = ID 95% quantile from folds ≠ k)
| Score | AUROC | FPR@95TPR |
|---|---|---|
| MSP | 0.6661 | 0.9146 |
| entropy | 0.6568 | 0.9652 |
| energy | 0.5818 | 0.9696 |
| **a(x) = p_OR · p_IR** | **0.8193** (9-run range [0.6954, 0.9825]) | 0.7827 |
| Mahalanobis | 0.4115 | 0.9994 |

- KB23 predictions are H / OR / IR = 0.000 / 0.467 / 0.533. **Silent Miss Rate @20% = 0.0000.**
- **Not a G3 pass**, for three reasons:
  - a(x) was selected on KB23 itself;
  - a bearing-bootstrap CI cannot be computed with one OOD bearing;
  - SMR = 0 only because the Edge never predicts Healthy on KB23 (KB is a compound inner+outer fault, so OR/IR predictions are *partially correct*).
- Treat it as a single-bearing observation that motivates an "ambiguity → inspect" rule for future, pre-registered testing.

**(g) INT8 PTQ-sim** (amended §4.6: per-channel symmetric INT8 weights; per-tensor asymmetric activations with fold-training min/max ranges; INT32 bias; BN folded)
| Quantity | FP32 | INT8 |
|---|---|---|
| argmax agreement | – | **0.9935** |
| pooled MF1 | 0.6785 | **0.6758** (Δ −0.0027) |
| ECE (T = 1) | 0.2247 | 0.2261 (Δ +0.0014) |
| cross-fit T | 4.9799 / 5.0662 / 2.3698 | 4.9748 / 5.0642 / 2.3666 |
| ECE after T | 0.1147 | 0.1118 |
| KB23 AUROC a(x) | 0.8193 | 0.8197 (all scores Δ ≤ 0.0009) |
| LAC α = 0.10 under-covered bearings (FP32 thresholds) | 2/9 | **2/9** |
| CRC α = 0.20 (cost) bearings with R_b > α | 2/9 | **2/9** (KI14 0.315 → 0.330) |

**Conclusion:** quantization is not the binding issue. FP32-calibrated thresholds transfer to INT8 logits with zero extra violations.

---

## 5. Embedded AI Deployment: TFLite INT8 Export & ESP32-S3 Firmware

### 5.1 `EdgeSpecCNN` (E1-noRMS) architecture: 17,859 params, ≈ 0.49 M MACs (spec estimate)
```
input S (2, 128)                          [ch0 = log raw spectrum 0–6 kHz, ch1 = log CPW envelope spectrum]
Conv1d(2,16,k7,p3)  + BN + ReLU + MaxPool(2) -> (16, 64)
Conv1d(16,32,k5,p2) + BN + ReLU + MaxPool(2) -> (32, 32)
Conv1d(32,48,k3,p1) + BN + ReLU + MaxPool(2) -> (48, 16)
Conv1d(48,64,k3,p1) + BN + ReLU              -> (64, 16)
AvgPool1d(4) -> (64, 4) -> flatten 256 -> Dropout(0.3, train only) -> Linear(256, 3)
```
- The fixed `AvgPool1d(4)` (not adaptive pooling) keeps coarse absolute-frequency position and is TFLM-safe.
- **Allow-list** (a unit test walks the modules): `Conv1d`, `BatchNorm1d`, `ReLU`, `MaxPool1d`, `AvgPool1d`, `Linear`, `Dropout`. `AdaptiveAvgPool1d`, `LayerNorm`, `GELU`, `SiLU` and attention are forbidden.

### 5.2 PyTorch → Keras 2-D → full-integer INT8 TFLite
Script: `ml/src/export/tflite_export.py`. Log: `runs/export_tflite.log`. Details: `runs/export_tflite.json`. Toolchain: TF 2.22.0 and torch 2.14.1+cu126; TFLite reference kernels (`BUILTIN_REF`) for parity.
- **Route:**
  - The model is rebuilt natively in Keras in 2-D form: input (1, 1, 128, 2), i.e. H = 1, W = 128, C = 2.
  - Layers: `Conv2D(1×k, same)` with BN folded and ReLU fused, `MaxPool2D(1×2)`, `AvgPool2D(1×4)`, Flatten, Dense(3).
  - PyTorch weights are copied in. No ONNX and no new packages.
- **Quantization:** full-integer with int8 input and output. The representative dataset is the **12,011 fold-0 training windows**. Weights are per-channel.
- **Op sequence** (execution order): (CONV_2D → MAX_POOL_2D) ×3 → CONV_2D → AVERAGE_POOL_2D → RESHAPE → FULLY_CONNECTED.
  - **5 unique TFLM ops:** `CONV_2D`, `MAX_POOL_2D`, `AVERAGE_POOL_2D`, `RESHAPE`, `FULLY_CONNECTED`.
  - There are no QUANTIZE / DEQUANTIZE ops, because I/O is int8.
- **FlatBuffer: 26,880 bytes** (sha256 `33d404f5…125c`).
- **I/O quantization** (identical in TFLite and `ptq.py`):
  - input scale **0.0429176**, zero point **12**;
  - output scale **0.102191**, zero point **−19**.

**Parity results.** These use the 3,126 fold-0 OOF windows (K001, KA04, KI16). All acceptance limits were fixed in advance (spec §13.3).
| Check | Result | Limit | Verdict |
|---|---|---|---|
| FP32 Keras vs PyTorch, max |Δlogit| | 8.583e-06 (max |logit| 13.84); FP64 1.510e-14 | < 1e-5 | PASS (layout exact; residual = float32 round-off) |
| TFLite INT8 vs `ptq.py` argmax agreement | 0.9987 | ≥ 0.99 | PASS |
| |Δq| ≤ 2 LSB | 100% of windows; **max 1 LSB** (0 LSB on 1,845, 1 LSB on 1,281) | ≥ 99% | PASS |
| MF1 (fold-0 OOF) | FP32 0.7247 / ptq 0.7206 / TFLite 0.7224; ΔMF1 (TFLite − ptq) +0.0018 | |Δ| ≤ 0.005 | PASS |
| argmax vs FP32 | TFLite 0.9955; ptq 0.9949 | – | – |

Bit-exactness against `ptq.py` was not expected. TFLite fixed-point requantization rounds differently, and AVERAGE_POOL_2D keeps its input scale in TFLite while `ptq.py` requantizes after AvgPool.

**Outputs:**
- `firmware/models/edge_v2_f0s0.tflite` (gitignored);
- `firmware/include/edge_model_data.h` (scales, zero points, op list);
- `firmware/src/edge_model_data.cc` (`alignas(16)` byte array, round-trip checked).

**Important for the report:** the deployed model is the **fold-0 / seed-0** checkpoint. Its own OOF MF1 is 0.7247 (FP32) / 0.7224 (TFLite). The headline 0.6785 is the 3-fold, 3-seed pooled estimate of the *recipe*. Don't present 0.68 as the measured accuracy of the flashed binary.

### 5.3 ESP-IDF firmware architecture (ESP32-S3 N16R8)
**Toolchain and components** (`firmware/dependencies.lock`):
- ESP-IDF **v5.5.6**;
- `espressif/esp-dsp` **1.8.2**;
- `espressif/esp-tflite-micro` **1.4.4**;
- `espressif/esp-nn` **1.6.0** (pulled in by esp-tflite-micro);
- esptool v4.14.0; QEMU `esp_develop_9.2.2_20260417`.

**Configuration overlays**
| `sdkconfig.defaults` (QEMU / offline, default) | `sdkconfig.defaults.hw` (physical board, applied on top) |
|---|---|
| `CONFIG_IDF_TARGET="esp32s3"`, 16 MB flash, CPU 240 MHz | `CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y` (native USB console + HIL) |
| `PARTITION_TABLE_SINGLE_APP_LARGE`, `-O2` perf, main stack 8,192 | `CONFIG_ESPTOOLPY_FLASHMODE_QIO=y` |
| Console on UART0 (what `idf.py qemu monitor` expects) | `CONFIG_SPIRAM=y`, `SPIRAM_MODE_OCT`, 80 MHz (Octal PSRAM; **not** used by the hot path) |
| PSRAM off: model, arena and DSP buffers all in internal SRAM | |
| `CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=y`, `CONFIG_NN_OPTIMIZED=y`, `NN_SKIP_NUDGE` **not set** (bit-exact requantization) | |
| `CONFIG_DSP_OPTIMIZED=y`, `CONFIG_DSP_MAX_FFT_SIZE_4096=y` | |

**Source files** (`firmware/main/`)
| File | Role |
|---|---|
| `dsp_cpw.cc` / `.h` | 4,096 raw float samples → `S (2×128)` → int8 NHWC input. Port of `features.py` profile `v2`. |
| `dsp_v2_config.h` | Generated from `experiment.yaml` by `ml/tools/export_v2_golden.py`: `kFsHz` 13333.33, `kWinLen` 4096, `kRawMaxBin` 1843, `kEnvFirstBin` 2, CPW bins 154–1843, `kLogEps` 1e-4, `kCpwFloorRel` 1e-6, `kZClip` 6, 129 pooling edges. Stamped `bde0c8c792c9`. |
| `edge_infer.cc` / `.h` | TFLM runner. The model is copied to **internal SRAM** (`heap_caps_aligned_alloc`, `MALLOC_CAP_INTERNAL`). Uses `MicroMutableOpResolver<5>` and a 64 KiB static arena in .bss. Checks I/O types and sizes at init. |
| `hil_protocol.cc` / `.h` | Framed binary protocol on the console port (UART0 or USB-Serial/JTAG). |
| `main.cc` | Boot banner + CRC self-check, memory report, 3-window golden self-test with pre-registered tolerances, then `HIL READY` and serving. |
| `golden_selftest_data.h` | 3 golden windows (generated, gitignored). The build skips the self-test without it. |

**Static `dsp_cpw.cc` design (parity-first)**
- **No malloc:** all buffers are `static alignas(16)` arrays in internal RAM (`s_fft_table[4096]`, complex `s_buf[8192]`, `s_hann`, `s_v`), so nothing can land in PSRAM.
- **FFT:** every real FFT runs as a 4,096-point complex FFT with zero imaginary part (`dsps_fft2r_fc32` + `dsps_bit_rev_fc32`).
- **Hann window in double precision:** `0.5 − 0.5·cos(2πi/(N−1))` (scipy `hann(N, sym=True)`), stored as float32, so it matches scipy bit for bit.
- **Inverse FFT trick:** esp-dsp has no inverse FFT, so the code uses `|ifft(Z)|² = |fft(conj Z)|² / N²`. The whitened band is written with negated imaginary part (conjugate), forward-FFT'd, and scaled by 1/N per component before squaring.
- **Accumulators:** means and variances use `double` accumulators to match numpy's pairwise summation closely.
- **INT8 input:** `nearbyintf(S/scale) + zp` (round-half-even, matching TFLite), clamped to [−128, 127], interleaved NHWC.

**`hil_protocol.h` binary frame spec (Mode A HIL)**
```
Frame (both directions, little-endian):
  magic A5 5A 56 32 | ver u8 (=1) | type u8 | len u16 | payload[len] | crc16 u16
  crc16 = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over magic..payload   (self-check "123456789" -> 0x29B1)
Requests:
  0x01 INFER       seq u16 | 4096 x f32 raw vibration          (len 16,386)
  0x02 INFER_DUMP  as INFER; response also carries S and the int8 input
  0x03 INFER_Q     seq u16 | 256 x i8 model input (NHWC)       (len 258)  model-only check
Response type = request | 0x80; payload (26 B):
  seq u16 | status u8 | logits i8[3] | margin f32 | dsp_us u32 | cnn_us u32 | free_internal u32 | min_free_internal u32
  INFER_DUMP appends S f32[2][128] + q i8[256]                 (1,306 B total)
Error: type 0xFF, payload seq u16 | status u8   (status: 0 ok, 1 bad CRC, 2 bad frame, 3 infer fail)
```

### 5.4 Verified QEMU resource & parity table
Sources: `runs/fw_size.log`, `runs/fw_build.log`, `runs/fw_build_hw.log`, `runs/fw_qemu_selftest.log`, `runs/fw_hil_qemu_tcp.log`.
| Resource | Value |
|---|---|
| App binary (QEMU build) | `edge_v2.bin` 0x62ba0 = **404,384 B = 394.9 KiB**. Partition 0x177000 (1,536,000 B), **74% free** |
| App binary (HW build, `build_hw`) | 0x60960 = 395,616 B = 386.3 KiB; 74% free |
| Total image (`idf.py size`) | 404,263 B |
| Flash code `.text` / flash data `.rodata` | 178,900 B / 154,480 B (+ 256 B `.appdesc`) |
| **DIRAM** | **244,091 / 341,760 B (71.42%)**: `.bss` 189,880 (includes the 64 KiB arena and DSP buffers), `.text` 42,431, `.data` 11,780; 97,669 B remain |
| IRAM | 16,384 / 16,384 B (100%: `.text` 15,356 + `.vectors` 1,028) |
| Bootloader | 0x4ff0 B (QEMU build), 38% free |
| Model placement | `@0x3fcc8610` (**internal SRAM**), 26,880 B |
| **Tensor arena** | **15,148 B used of 65,536 B reserved** (23%) |
| Free internal heap | 161,512 B at boot (min 161,512; largest block 106,496); **147,516 B** while serving HIL |
| Clock (reported) | `cpu freq: 240000000 Hz` (QEMU) |

**Boot self-test** (3 golden windows, fold-0 OOF, labels 0/1/2):
| Check | Result | Tolerance |
|---|---|---|
| max |ΔS| (C++ vs Python float spectra) | 1.144e-05 | ≤ 1e-3: PASS |
| identical INT8 inputs | **768/768 = 1.0000**, max |Δq| 0 | ≥ 0.99, ≤ 1: PASS |
| model-only logits (golden INT8 input) | **0 LSB** | ≤ 1: PASS |
| end-to-end logits (raw → DSP → CNN) | **0 LSB**, argmax 3/3 | ≤ 1, 100%: PASS |

**20-window TCP HIL parity.** QEMU UART0 is on `tcp:127.0.0.1:5555` and `hil_verify.py` streams `firmware/tests/v2_golden.npz`. The 20 windows are fold-0 OOF: 7 K001, 7 KA04, 6 KI16.
| Check | Result | Tolerance |
|---|---|---|
| max |ΔS| | **2.623e-05** | ≤ 1e-3: PASS |
| identical INT8 inputs | **5120/5120 = 1.0000**, max |Δq| 0 | PASS |
| model-only | **0 LSB** | PASS |
| end-to-end | **0 LSB, argmax 20/20** | PASS |
| **Verdict** | **`HIL 20 windows PASS`** | |

QEMU timing counters printed per window were `dsp_us` 5,688–8,089 and `cnn_us` 969–1,320. **These are emulator timings, not real 240 MHz latency.** Do not quote them as latency.

### 5.5 Explicitly unverified until real silicon
| Item | Status |
|---|---|
| Real DSP latency (ms) and CNN latency (ms) at 240 MHz | **TBD**: needs `esp_timer` on the physical board |
| Optimized-kernel behavior on physical silicon (esp-nn / esp-dsp S3 SIMD) | QEMU emulates the S3 `ee.*` SIMD, so the 0-LSB result already ran the optimized code path in emulation. **Silicon confirmation is pending.** The specific concern tracked as **`esp-nn#34`** is **[NOT IN REPO]**: record the issue link and the exact symptom before citing it, then rerun the self-test + HIL on the board to confirm 0 LSB |
| Energy per inference (mJ) with the INA219 | **TBD**: no power measurement exists yet |
| Native USB-Serial/JTAG HIL throughput on the board | `build_hw` compiles; never flashed |
| Arena right-sizing | Measured need is 15,148 B. Shrinking 64 KiB → ~20 KiB is planned, not done |

---

## 6. Hardware Architecture, BOM & Two-Mode Demo Bench Plan
*Everything in this section is **[PLAN]** unless marked verified. No hardware has been bought, wired or measured yet.*

### 6.1 Bill of materials and sensor trade-off
| Item | Role | Rationale |
|---|---|---|
| **ESP32-S3 N16R8** dev board | Edge MCU (240 MHz dual-core Xtensa LX7, SIMD, native USB, 16 MB flash, 8 MB octal PSRAM) | The firmware is already built for it. Model, arena and DSP fit in internal SRAM (DIRAM 71.42% used), with PSRAM available for logging / dashboard buffers |
| **IIS3DWB** on the **STEVAL-MKI208V1K** adapter | Primary vibration sensor: 26.667 kHz ODR, ~6 kHz bandwidth, SPI + FIFO. The ESP32 decimates ÷2 → **13.333 kHz**, matching V2 | Pre-registered **Outcome C** (§4.1): only the 13.333 kHz arm passes G0. Cost ≈ ₹4k import (spec §13.2) |
| **ADXL345** | Cheap-sensor ablation arm (3.2 kHz ODR, Nyquist 1.6 kHz) | Shows the bandwidth story live. Its simulated arm fails G0 (0.551 frozen / 0.502 CPW) |
| *(not bought)* 6.667 kHz IMU (LSM6DSO / ISM330DHCX class, ₹500–800) | – | Rejected by the buy rule (`v2_6k67` MF1 0.5137, worst-class 0.1517) |
| **INA219** | Current/power monitor on the ESP32 supply rail | Gives mJ per inference (DSP + CNN) for the report |
| **IR tachometer (LM393 comparator module)** + reflective mark | Shaft RPM | Converts BPFO/BPFI multipliers into Hz for the live physics overlay (Mode B). Not a model input, because V2 is accelerometer-only (D6) |
| DC motor + 8 mm shaft + flexible coupling | Rotating rig | Low cost, variable speed via PWM |
| **KP08 pillow blocks** (8 mm bore), several identical units: healthy, plus deliberately damaged (scratched / indented) | Swappable test bearings | **Swap whole KP08 blocks rather than pressing bare 608 bearings in and out.** A whole-block swap keeps the housing, insert seating and bolt-down path consistent. A rig-calibrated detector should then respond to bearing condition, not to re-assembly variation (fit, preload, misalignment). Pressing 608s in and out risks damaging the housing and changing the transfer path each time |

**BPFO / BPFI physics lines (Mode B overlay):**
- BPFO = (n/2)·f_r·(1 − (d/D)·cos φ) and BPFI = (n/2)·f_r·(1 + (d/D)·cos φ).
- f_r = shaft rate from the tachometer; n, d, D and φ = the KP08 insert bearing's ball count, ball diameter, pitch diameter and contact angle.
- **The geometry values must be taken from the bearing datasheet or measured. They are not in the repo.**

### 6.2 Mode A: hardware-in-the-loop (works today in QEMU; board pending)
- **What it proves:** the exact V2 pipeline (CPW DSP + INT8 CNN) runs on the ESP32-S3 with bit-exact output. With the board, it will also give measured ms latency, SRAM use and mJ per inference.
- **How it works:** the PC streams 4,096-sample raw Paderborn windows over USB (`hil_protocol`, INFER frames). The device returns logits, margin, `dsp_us`, `cnn_us` and free heap. The host checks parity against the Python golden outputs.
- **Data rule (non-negotiable):** stream only windows the deployed model has not seen and the protocol allows:
  - the **fold-0 OOF train-split windows** (K001, KA04, KI16) for the fold-0 model, as `hil_verify.py` does now;
  - or `val` (K004, KA22, KI17) **only after** its one-shot readout is formally done.
  - **Never** stream `test`, KB24 or KB27.
- **Claim boundary:** Mode A proves *deployment fidelity and cost*. It doesn't add new accuracy evidence beyond the OOF numbers.

### 6.3 Mode B: live physical bearing rig (calibrated strictly on the rig)
- **What it shows:**
  - a live CPW envelope spectrum from the IIS3DWB on a KP08 block;
  - BPFO/BPFI marker lines computed from the tachometer RPM;
  - a real-time **healthy vs damaged KP08** anomaly / "inspect" alert.
- **Calibration rule:** thresholds and any rig classifier are fit **only on rig recordings** (healthy-block baselines; separate damaged blocks held out for the demo).
- **No cross-transfer claim:** there is no claim that the Paderborn-trained model transfers to the DC-motor rig. Different machine, bearing, speed and mounting is precisely the machine shift this project measured. If the PU model is shown on the rig at all, it is labeled "uncalibrated cross-machine behavior".
- **Why the CPW front-end still transfers:** CPW is gain-invariant and needs no band selection, so the same on-chip DSP produces interpretable envelope spectra on a new machine even when the classifier doesn't.

---

## 7. Presentation Slide Blueprint (12 slides)
*Figures can be built directly from the CSVs named. Use the colors consistently: 3.2 kHz grey, 6.667 kHz amber, 13.333 kHz blue, Cloud models purple.*

| # | Title | Bullets | Figure / table spec |
|---|---|---|---|
| 1 | **On Unseen Machines, Sensing Beats Size** | • Bearing-fault diagnosis on an ESP32-S3<br>• 13.3 kHz sensor + on-chip CPW DSP + 18K-param INT8 CNN<br>• Matches a ~38× larger Cloud on the same sensor; beats it on a cheap 3.2 kHz sensor<br>• Bit-exact firmware under QEMU HIL | Hero photo/render of ESP32-S3 + IIS3DWB + KP08 rig; a one-line result strip: "0.68 vs 0.55 MF1 · 26.9 KB model · 0-LSB parity" |
| 2 | **The Problem: Bearings Fail, Machines Differ** | • Bearing defects cause most rotating-machine downtime (cite a source; no number is in the repo)<br>• Models score well on windows of seen machines, then fail on a new machine<br>• Our unit of evaluation is the machine | Schematic: same model, three machines, per-machine accuracy bars. Use V2 per-bearing accuracy (K003 1.000 … KA15 0.000) from `runs/bandwidth_curve.csv` |
| 3 | **Honest Unseen-Machine Evaluation** | • Paderborn: 9 train bearings, 3 bearing-disjoint folds × 3 seeds<br>• `test`, KB24, KB27 locked and never opened<br>• Pre-registered gates, fixed recipes, no early stopping<br>• 126 automated tests guard leakage | Fold diagram: 3 columns (fold 0/1/2) × rows H/OR/IR with bearing IDs; lock icons on test/KB24/KB27 |
| 4 | **Bandwidth Curve: Where the Fault Information Lives** | • Same CNN, same CPW recipe, only the sample rate changes<br>• 3.2 kHz 0.502 → 6.667 kHz 0.514 → 13.333 kHz 0.679<br>• +0.151 for the last step (CI [+0.118, +0.254])<br>• Only 13.333 kHz passes G0 | **Figure 1:** x = sample rate (3.2, 6.667, 13.333 kHz, log-ish), y = pooled MF1 with ensMF1 CI whiskers (`bandwidth_curve.csv`: `rate_khz`, `mf1`, `ci_lo`, `ci_hi`); dashed G0 line at 0.60; a separate marker for 3.2k frozen (0.551) |
| 5 | **Per-Machine View of the Bandwidth Effect** | • Healthy K002: 0.30 → 0.69 → 0.95<br>• KI14: 0.15 → 0.19 → 0.67<br>• KA15 stays 0.00 on every arm (blind spot)<br>• The gain is per-machine, not just on average | **Figure 2:** grouped bars, bearings K002 / KA15 / KI04 / KI14 / KI16 × arms v2_3k2 / v2_6k67 / v2 (`acc_*` columns) |
| 6 | **On-Chip DSP: CPW Envelope** | • Gain-invariant log fixes a scale bug (`log1p`)<br>• Kurtogram band picking was unstable and leaked<br>• CPW whitens 0.5–6 kHz with no band choice<br>• Same math in Python and C++ | **Figure 3:** pipeline block diagram: 4096 samples → Hann rFFT → raw 128 bins ∥ unwindowed rFFT → whiten 0.5–6 kHz → IFFT (conj trick) → |·|² → Hann rFFT → env 128 bins → log/z/clip → INT8. Inset: example S (2×128) heatmap of one K001 and one KA04 window |
| 7 | **Why the Cloud Didn't Help** | • C-W (672K) vs Edge (18K): fold Δ +0.087 / −0.185 / +0.027, CI includes 0<br>• 3.2k C1 / C2: also NO-GO<br>• Bearing-ID probe 0.96–1.00: big models memorize machines<br>• They trade bearings (KI16 up, K002 down) | **Table 2 excerpt** (§4.3) + **Figure 4:** per-bearing Δ accuracy (C-W − Edge) diverging bars from `eval_slice3_g1.log` |
| 8 | **Abstain & Inspect, Honestly** | • Margin abstention beats random (AUROC 0.72; Δ20 +0.042, CI > 0)<br>• Missed the pre-registered +0.05 bar, so the line was closed<br>• Fallback Mahalanobis was worse than random (0.35)<br>• Calibration: T-scaling halves ECE (0.22 → 0.11) | **Figure 5:** risk–coverage curves (margin / entropy / random / P-2) at b = 0, 10, 20, 30, 50% from `eval_p1c.log` §(a); annotate Δ20 |
| 9 | **INT8 Export: 26.9 KB, 5 Ops** | • PyTorch → Keras 2-D → full-integer TFLite<br>• ≤ 1 LSB vs reference on 100% of 3,126 windows<br>• INT8 PTQ costs −0.003 MF1; thresholds transfer<br>• Ops: CONV_2D, MAX_POOL_2D, AVG_POOL_2D, RESHAPE, FC | **Table:** export parity (§5.2) + LSB histogram (0 LSB: 1,845; 1 LSB: 1,281) |
| 10 | **ESP32-S3 Firmware & 0-LSB Parity** | • ESP-IDF 5.5.6, esp-dsp + esp-tflite-micro + esp-nn<br>• 394.9 KiB app, 15.1 KB arena, model in internal SRAM<br>• Self-test 3/3 and TCP HIL 20/20: 0 LSB, 5120/5120 inputs<br>• Real-chip latency / energy: next milestone | **Table:** QEMU resource & parity (§5.4) + firmware architecture block diagram (UART/USB ↔ `hil_protocol` ↔ `dsp_cpw` ↔ `edge_infer` ↔ TFLM) |
| 11 | **Two-Mode Demo Bench** | • Mode A: stream unseen Paderborn windows → board → live logits, ms, mJ<br>• Mode B: IIS3DWB on swappable KP08 blocks, tachometer, BPFO/BPFI lines<br>• Mode B calibrated on the rig only (no transfer claim)<br>• ADXL345 alongside to show bandwidth live | **Figure 6:** bench diagram (PC dashboard ↔ USB ↔ ESP32-S3 ← SPI IIS3DWB / ADXL345; INA219 on the supply; IR tach; DC motor + KP08) |
| 12 | **Limitations & Future Work** | • n = 9 machines: wide CIs; KA15 unsolved<br>• Bandwidth simulated (no noise floor / resonance model)<br>• No real-silicon ms / mJ yet; val one-shot pending<br>• Next: board bring-up, sensor drivers, rig, optional UORED replication | Two-column "Verified ✓ / Not yet ✗" table taken from §5.5 and §3.3 |

*Optional backup slides:* G-M per-bearing table (V2), the CRC-CV cost vs 0/1 table, the KB23 OOD observation, the full Table 1.

---

## 8. Viva & Reviewer Q&A Cheat Sheet

**Q1. "Why the expensive IIS3DWB instead of a ₹100 ADXL345 or a ₹500 6.667 kHz IMU?"**
- The choice came from a rule written down before the 6.667 kHz and matched-3.2 kHz arms were trained, and it was evaluated once.
- At 6.667 kHz the Edge fails the viability gate (MF1 0.514 < 0.60; worst-class recall 0.152 < 0.35). It is +0.151 below 13.333 kHz on fold mean, and the paired CI [+0.118, +0.254] excludes 0.
- The ADXL345 arm fails with either DSP recipe (0.551 frozen, 0.502 CPW).
- The information is in the 3–6 kHz band, and only a sensor with ~6 kHz bandwidth sees it. A ~₹4k sensor is cheap compared with an undetected bearing failure.
- Caveat: the curve is a bandwidth-only simulation. The purchased part's real frequency response and noise floor still have to be checked.

**Q2. "Where did the Cloud deferral go? The original title promised it."**
- It was tested properly and failed its pre-registered gate on both sensors.
- C-W − Edge = −0.024 mean fold ΔMF1, CI [−0.119, +0.067]. 3.2k C2 − Edge = −0.008.
- Deferring 20% of windows to C-W left accuracy unchanged (0.689 → 0.689): the Cloud rescued only 34.5% of deferred Edge errors and broke 36.9% of deferred correct ones.
- Only the trained 5-window burst model helped (+0.023 at 20%), and its oracle ceiling is 0.782.
- With 6 training machines per fold, the bigger model memorizes machine identity (probe 0.96–1.00) instead of learning transferable fault physics. We report this as a finding.

**Q3. "Why 68% instead of the 99% in papers?"**
- Most 99% results split windows randomly, so the same bearing appears in train and test and the model recognizes the machine rather than the fault.
- We test only on unseen bearings. Window-level macro-F1 is the harshest unit, and with 9 machines one hard bearing moves the average a lot: KA15 is 0.000, which alone takes fold 2 to 0.447.
- External bearing-level LOBO results on PU are ≈ 78–80 bearing-level MF1 (Ammon, IJPHM 2026, 4-class, all 32 bearings). Our bearing-level MF1 is 0.657 [0.429, 0.886], on a different and not directly comparable protocol.
- We report CIs rather than a single headline.

**Q4. "Couldn't a bigger dataset, or MCSA on motor current, fix the ADXL345?"**
- A bigger *Paderborn* dataset doesn't exist: all 6 healthy real bearings are already assigned, and artificial damage adds no healthy diversity.
- More windows from the same machines don't add machines. The Clouds already had 100% training accuracy.
- A second dataset (UORED, 20 bearings) is on the roadmap to replicate the bandwidth curve. It doesn't change the physics: 3.2 kHz sampling cannot see 3–6 kHz content.
- MCSA was deliberately demoted (spec §1 Q1-c). If the drive already logs current, a reviewer could ask why a vibration node is needed at all. Current is also a weaker, indirect bearing signal. V2 stays accelerometer-only by design.

**Q5. "Why didn't you guarantee the risk on every machine?"**
- No method can guarantee it from 6 calibration machines. Conformal risk control bounds the **expected** loss on a new machine, averaged over machines, not each machine.
- With n = 6 the smallest certifiable α is 1/7 = 0.143, so α = 0.10 was INFEASIBLE.
- At α = 0.20 the approximate CRC-CV left KA15 (0.259) and KI14 (0.315) above target. This is the machine-level failure our G-M gate predicted.
- Abstention gave a real but small gain (+0.042 at 20%) below our pre-registered bar. Our fixed fallback score failed, so we stopped as pre-registered instead of searching for a score that happened to work.

**Q6. "What if the Paderborn model doesn't work on your DC-motor rig?"**
- We expect it not to work, and we don't claim it does. A new machine with different bearings, speed and mounting is exactly the shift this project quantifies.
- Mode B is calibrated on the rig itself (healthy-block baselines, separate damaged blocks). It demonstrates the transferable parts: the gain-invariant CPW front-end on real IIS3DWB data, physics lines from the tachometer, and the on-chip pipeline.
- Mode A separately shows the Paderborn-trained pipeline running bit-exactly on the chip.

**Q7. "What is genuinely novel here?"**
1. A **pre-registered, bearing-disjoint sensor-bandwidth curve** (3.2 / 6.667 / 13.333 kHz, matched DSP, same tiny CNN) that turns into a component purchase decision. It shows the gain sits in the 6.667 → 13.333 kHz step.
2. **Bandwidth + on-chip DSP vs model size, head-to-head under the same protocol:** an 18K-param Edge matches 0.26–0.67M-param Clouds on the same sensor and beats them across sensors, with memorization diagnostics explaining why.
3. **CPW envelope analysis on an MCU, bit-exact:** an unwindowed CPW with the conj-FFT inverse trick on esp-dsp, and 0-LSB end-to-end parity (raw samples → INT8 logits) between Python and ESP32-S3 firmware under QEMU HIL.
4. **Honest negative results with terminal rules:** the Cloud deferral and machine-level CRC lines are reported as negatives, with the exact statistical limits.
- **Not novel:** ESP32 edge PdM with cloud fallback in general (Kumar et al. 2026; full text not yet verified), and conformal methods themselves.

---

## 9. Repository Map, Reproducible Commands & Next Milestones (Handoff Block)

### 9.1 Directory tree
Legend: **[C]** committed; **[G]** gitignored / local-only; **[L]** local file, not in git.
```
calibrated-edge-deferral/
├── CLAUDE.local.md                      [L] private project rules (non-negotiable scientific rules)
├── .claude/settings.local.json          [L] deny reads of data/processed/*test*.npz, edits of data/processed, git commit/push, rm -rf
├── .gitignore  README.md  LICENSE       [C]
├── docs/
│   ├── PHASE1_SPEC.md                   [C] source of truth: protocol, gates, §12 results log, §13 Path B
│   ├── STEP3_HANDOFF.md                 [C] Step 1–2 history (partly superseded: KB24/KB27 now locked)
│   └── PROJECT_MASTER_CONTEXT.md        this file
├── ml/
│   ├── configs/experiment.yaml          [C] dataset/dsp (frozen hash), profiles (wideband, v1, v2, v3, midband_6k67, v2_6k67, v2_3k2), phase1 block
│   ├── requirements.txt                 [C]
│   ├── src/data/build_paderborn.py      [C] .mat -> windowed npz (--profile wideband | midband_6k67)
│   ├── src/dsp/features.py              [C] float32 DSP extractor (bandpass or CPW, log1p or rel_floor, hz or order axis); --profile, --extend
│   ├── src/dsp/check_*.py, diagnose_step2*.py, test_fs_feasibility.py  [C] Step 1–2 diagnostics
│   ├── src/models/data.py               [C] guarded loader, contiguity asserts, folds, in-fold scaling, augmentation (B4)
│   ├── src/models/edge.py               [C] EdgeSpecCNN E0/E1/E1-noRMS + allow-list inspector
│   ├── src/models/cloud.py              [C] C1, C2, C-W, CW-B5
│   ├── src/models/train_cv.py           [C] --model --arm --fold --seed [--smoke]
│   ├── src/models/eval_machine_shift.py [C] Gate G-M + G0 + hp_ledger row
│   ├── src/models/eval_phase1.py        [C] Gate G1 (--arm v2 | 3k2)
│   ├── src/models/eval_p1c.py           [C] P1-C / G2-A / CRC / OOD / PTQ-sim (--int8, --smoke)
│   ├── src/models/report_bandwidth.py   [C] Table 1 + buy rule
│   ├── src/calibration/risk.py, ptq.py  [C] selective risk, LAC, CRC-CV; INT8 PTQ-sim (Int8Edge)
│   ├── src/export/tflite_export.py      [C] PyTorch -> Keras 2-D -> INT8 TFLite + parity + C array
│   ├── tools/export_v2_golden.py        [C] generates dsp_v2_config.h, golden_selftest_data.h, tests/v2_golden.npz
│   └── tests/ test_edge_ops.py (50) test_cloud.py (29) test_calibration.py (24) test_midband.py (11) test_tflite_export.py (3)  [C]
├── firmware/
│   ├── CMakeLists.txt  README.md  dependencies.lock  sdkconfig.defaults  sdkconfig.defaults.hw   [C]
│   ├── main/ main.cc dsp_cpw.{cc,h} edge_infer.{cc,h} hil_protocol.{cc,h} dsp_v2_config.h idf_component.yml CMakeLists.txt  [C]
│   ├── main/golden_selftest_data.h      [G] generated
│   ├── include/edge_model_data.h        [C]   src/edge_model_data.cc [C]
│   ├── models/edge_v2_f0s0.tflite       [G]
│   ├── tests/v2_golden.npz              [G] 20 fold-0 OOF windows
│   ├── tools/hil_verify.py  test_hil_verify.py (9)   [C]
│   └── build/ build_hw/ managed_components/ sdkconfig sdkconfig.hw   [G]
├── data/                                [G] raw .mat + processed npz (README.md [C])
│   ├── processed/                       frozen 3.2k (cdc1e23be589) incl. locked test npz: never open
│   ├── processed_13k3/                  13.333 kHz raw windows (331f6af89d9b)
│   ├── processed_v2_13k3_cpw/           V2 features (bde0c8c792c9) + val/OOD-dev features (unread)
│   ├── processed_6k67/  processed_v2_6k67_cpw/  processed_v2_3k2_cpw/  processed_v1_3k2/  processed_v3_13k3_cpw_order/
├── runs/                                [G] all logs, OOF npz, checkpoints (*.pt), CSVs, hp_ledger.csv
└── cloud/  dashboard/  .github/          [C] placeholders (.gitkeep only)
```
`runs/` is **gitignored**, so the logs this report quotes exist only on the Windows PC. Back them up (zip `runs/*.log`, `runs/*.csv`, `runs/*.json`, `runs/p1c/`) before the final report.

### 9.2 Environment and toolchain quirks
- **Python:** `.venv\Scripts\Activate.ps1` (Windows, RTX 3080; torch 2.14.1+cu126, TF 2.22.0).
- **ESP-IDF v5.5.6** at `C:\esp\v5.5.6\esp-idf`, tools in `C:\Espressif\tools`. From Git Bash:
  - IDF refuses MSys ("MSys/Mingw is no longer supported"), and the `idf.py` on the Git Bash PATH is the wrong wrapper.
  - Run IDF through `powershell.exe -NoProfile -File <wrapper.ps1>`. The wrapper (a) removes `Env:MSYSTEM`, `MSYSTEM_PREFIX` and `MINGW_PREFIX`; (b) dot-sources `C:\Espressif\tools\Microsoft.v5.5.6.PowerShell_profile.ps1`; (c) `cd`s to `firmware/`.
- **QEMU:** `qemu-system-xtensa` lives in `C:\Espressif\tools\tools\qemu-xtensa\esp_develop_9.2.2_20260417\qemu\bin` (note the doubled `tools\`). It is **not on PATH**, so prepend it.
- **PowerShell `-D` quoting:** PowerShell splits unquoted `-DSDKCONFIG=...`. Quote every `-D` argument, e.g. `'-DSDKCONFIG=sdkconfig.hw'`.
- QEMU esp32s3 emulates the S3 SIMD (`ee.*`) instructions used by optimized esp-nn / esp-dsp.

### 9.3 Reproducible commands
```powershell
# --- tests (126 expected) ---
pytest ml/tests firmware/tools -q

# --- training / evaluation (Windows, RTX 3080; verbose logs go to runs/<name>.log) ---
python -m ml.src.models.train_cv --model E1-noRMS --arm v2          # Edge, 3 folds x 3 seeds
python -m ml.src.models.train_cv --model CW --arm v2                # Cloud (also CW-B5; C1/C2 with --arm 3k2)
python -m ml.src.models.eval_machine_shift --arm v2 --model E1-noRMS   # G-M + G0 + ledger row
python -m ml.src.models.eval_phase1 --arm v2                        # G1 (13.333k); --arm 3k2 for the 3.2k ladder
python -m ml.src.models.eval_p1c --int8                             # P1-C / G2-A / CRC / OOD / PTQ-sim (closed line; rerun only to reproduce)
python -m ml.src.models.report_bandwidth                            # Table 1 + buy rule

# --- INT8 export and firmware fixtures ---
python -m ml.src.export.tflite_export --arm v2 --ckpt runs/v2/E1-noRMS_f0_s0.pt
python -m ml.tools.export_v2_golden          # dsp_v2_config.h, golden_selftest_data.h, firmware/tests/v2_golden.npz (fold-0 OOF train windows only)

# --- firmware: QEMU build (inside the ESP-IDF v5.5.6 PowerShell environment, cwd = firmware/) ---
idf.py build
idf.py size
idf.py qemu monitor                          # boot self-test -> "SELFTEST PASS", then "HIL READY"

# --- firmware: physical board build ---
idf.py -B build_hw '-DSDKCONFIG=sdkconfig.hw' '-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.hw' build
idf.py -B build_hw '-DSDKCONFIG=sdkconfig.hw' -p COMx flash

# --- Mode A HIL over QEMU TCP (QEMU waits for the client before booting) ---
qemu-system-xtensa -M esp32s3 -m 32M -drive file=build/qemu_flash.bin,if=mtd,format=raw `
  -drive file=build/qemu_efuse.bin,if=none,format=raw,id=efuse -global driver=nvram.esp32s3.efuse,property=drive,value=efuse `
  -global driver=timer.esp32s3.timg,property=wdt_disable,value=true -display none -monitor none `
  -serial tcp:127.0.0.1:5555,server=on,wait=on
python firmware/tools/hil_verify.py --port socket://127.0.0.1:5555 --wait-ready
# real board: python firmware/tools/hil_verify.py --port COMx --wait-ready   (reset the board after opening the port)
```

### 9.4 Non-negotiable rules for any future session (from `CLAUDE.local.md`)
1. **Never** load, inspect or score `test.npz`, `features_test.npz`, or KB24 / KB27, in any tool call or script.
2. Bearing-disjoint 3-fold CV only. Never use `F_std` in CV.
3. `val` is a one-shot sanity readout. No early stopping; use last-epoch checkpoints.
4. Edge models stay < 30K params and use TFLM-safe ops only.
5. Quote real command outputs before claiming completion. Keep verbose logs in `runs/`.
6. Never run `git commit` or `git push`; the user commits manually.
7. **The P1-C terminal rule is in force:** no new abstention scores, thresholds or levers on PU without the user's approval.

### 9.5 Ordered next milestones
1. **Live demo dashboard.**
   - A host app that speaks the existing `hil_protocol` (it can reuse `hil_verify.py`'s framing).
   - Today it connects to QEMU at `socket://127.0.0.1:5555`; later it switches to the ESP32-S3 COM port with no protocol change.
   - Panels: incoming waveform, `S` raw/envelope spectra (via INFER_DUMP), class logits and margin, "inspect" flag, `dsp_us` / `cnn_us` (labeled "QEMU, not real" until on silicon), free heap.
   - Data source: fold-0 OOF golden windows only.
2. **ESP32-S3 real-silicon bring-up.**
   - Flash the `sdkconfig.defaults.hw` build. Rerun the boot self-test and the 20-window HIL over native USB. Pass = 0 LSB / 20/20, the same tolerances.
   - Confirm optimized esp-nn kernel behavior on silicon (the `esp-nn#34` concern; record the issue details first).
   - Measure real **ms latency** for DSP and CNN at 240 MHz with `esp_timer`, using many windows and reporting median / p95.
   - Measure **mJ per inference** with the INA219: idle baseline subtracted, integrated over the DSP + CNN interval.
   - Shrink the tensor arena from **64 KiB → ~20 KiB** (measured need 15,148 B) and report the DIRAM saved.
3. **Physical sensor drivers and Mode B rig.**
   - IIS3DWB: 26.667 kHz SPI FIFO reads, then ÷2 decimation with an anti-alias FIR → 13.333 kHz, 4,096-sample windows.
   - ADXL345: 3.2 kHz SPI FIFO, for the live bandwidth comparison.
   - INA219 (I²C) power logging and the LM393 IR tachometer (RPM).
   - Build the DC motor + 8 mm shaft + swappable KP08 rig.
   - Record healthy-block baselines, then calibrate the anomaly/inspect thresholds **on the rig only** and hold out separate damaged blocks.
   - Show the BPFO/BPFI overlays once the bearing geometry is known.
4. **Optional post-demo additions.**
   - UORED-VAFCLS replication of the 3.2 / 6.667 / 13.333 kHz bandwidth curve (resample from 42 kHz; run the spec §10 pre-modeling checks first).
   - The formal one-shot `val` readout (K004, KA22, KI17), logged in `runs/val_ledger.csv`, after the recipe is frozen.
   - Report and paper polish: verify the Kumar et al. 2026 full text and the CRC citation (spec §11 marks it "U"), add figures, and back up `runs/`.
