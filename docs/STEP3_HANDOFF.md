# Step 3 Handoff: Calibrated Hybrid Edge–Cloud Predictive Maintenance

**Repository:** `F:\project\calibrated-edge-deferral`  
**Current Milestone:** Step 2 Complete & Frozen (`cfg_hash=cdc1e23be589`) $\rightarrow$ Ready to Commit & Enter **Step 3 (Edge & Cloud Model Training)**  
**Target Architecture:** ESP32-S3 Edge Node (INT8 TFLite Micro + `esp-dsp`) + RTX 3080 Cloud Server (PyTorch CUDA)

---

## 1. Project Objective & Core Thesis

Build an efficiency-focused, formally calibrated **hybrid edge–cloud predictive maintenance (PdM)** system for rotary machinery:
* **Edge Tier (ESP32-S3 + ADXL345):** Runs a lightweight `float32` DSP pipeline (`esp-dsp`) and an **INT8 quantized** classifier. Uses **INT8 Temperature-Calibrated Bayes Risk** (with an asymmetric fault-cost matrix) plus an **Out-of-Distribution (OOD) Gate** to decide whether to classify locally or defer ambiguous/novel windows to the cloud.
* **Cloud Tier (RTX 3080):** Runs a high-capacity, bearing-invariant deep model on deferred windows to rescue edge mistakes and handle difficult operating regimes.
* **Scientific Rigor:** Strict bearing-ID-disjoint splits (zero window leakage), content-based SHA-256 artifact hashing, `float32`-emulated DSP with C++ golden-vector parity, and honest reporting of failure modes.

---

## 2. Locked Hardware, Dataset & Split Specifications

### 2.1 Hardware & Signal Parameters
* **Dataset:** Paderborn University (PU) Bearing Dataset (originally `$64\text{ kHz}$` vibration + motor phase current).
* **Locked Sampling Rate:** `fs_target = 3200` Hz (ADXL345 SPI max ODR; Nyquist `$= 1600\text{ Hz}$`, decimation factor `$= 20$`).
* **Windowing:** `win_len = 1024` samples (`$320\text{ ms}$` per window, FFT bin resolution `$\Delta f = 3.125\text{ Hz}$`).
  * `train_stride = 512` (`50%` overlap for training).
  * `eval_stride = 1024` (non-overlapping for `val`, `test`, and `ood_combined`).
* **Operating Regimes (4 PU Conditions):**
  * `N09_M07_F10` (`900 RPM`, `$15\text{ Hz}$` shaft $\rightarrow$ `$60\text{ Hz}$` VFD electrical supply).
  * `N15_M01_F10`, `N15_M07_F04`, `N15_M07_F10` (`1500 RPM`, `$25\text{ Hz}$` shaft $\rightarrow$ `$100\text{ Hz}$` VFD electrical supply).

### 2.2 Locked 3-Class + OOD Bearing Splits
Strict bearing-ID-disjoint splits (no bearing appears in more than one split):

| Split | Class 0: `Healthy` | Class 1: `Outer_Race` | Class 2: `Inner_Race` | Windows |
| :--- | :--- | :--- | :--- | :---: |
| **`train`** | `K001, K002, K003` | `KA04, KA15, KA16` | `KI04, KI14, KI16` | `17,305` |
| **`val`** | `K004` | `KA22` | `KI17` | `2,888` |
| **`test`** *(locked)* | `K005, K006` | `KA30` | `KI18, KI21` | `4,803` |
| **`ood_combined`** | — | — | — | `2,886` (`KB23, KB24, KB27`) |

---

## 3. Completed Work: Step 1 & Step 2 Artifacts

### 3.1 Key Files on Disk
* `ml/configs/experiment.yaml` — Locked 3-class + OOD config (`step1_verified: true`, `spec_bins: 128`, `cur_fund_search_hz: [40.0, 120.0]`).
* `ml/src/dsp/features.py` — Final `float32`-emulated DSP extractor matching `esp-dsp` C++ conventions.
* `data/processed/features_{train,val,test,ood_combined}.npz` — Contains:
  * `F_raw`, `F_std`: `(N, 19)` scalar DSP features (z-scored strictly on `train`, clipped to `$[-6, 6]$`).
  * `S`: `(N, 2, 128)` per-window normalized `[Log Raw Spectrum, Log Envelope Spectrum]` tensor.
  * `y`, `meta`, `f_dom`, `feature_names`, `cfg_hash`, `diagnostics_ok`.
* `data/processed/ood_combined.npz` — Raw `(2886, 2, 1024)` non-overlapping windows for `KB23, KB24, KB27`.
* `data/processed/golden_vectors.npz` — 20 `train` windows with `X`, `F_raw`, `F_std`, `S`, `mu`, `sigma`, `z_clip`, `sos_bp`, `sos_lp`, `raw_spec_edges`, `cfg_hash` for C++ parity testing.
* `data/processed/feature_stats.npz` — Standardization stats, SOS filter coefficients, and provisional OOD stats.

### 3.2 DSP Pipeline (`esp-dsp` Parity Design)
1. **Vibration Time-Domain (6 scalars):** DC removal, RMS, peak-to-peak, crest factor, non-excess kurtosis, skewness, shape factor.
2. **Vibration Raw Spectrum (4 scalars + Channel 0 of `S`):** Symmetric Hann window $\rightarrow$ 1024-pt RFFT (`$k = 1 \dots 511$`) $\rightarrow$ spectral centroid, spread, 32-band grouped Shannon entropy, HF ratio (`800–1400 Hz`). Channel 0 of `S` linearly pools `$P_v[0:448]$` (`3.125–1400 Hz`) into 128 bins, applies `log1p`, and per-window z-scores to `$[-6, 6]$`.
3. **Vibration Envelope Spectrum (5 scalars + Channel 1 of `S`):** 2nd-order Butterworth bandpass (`600–1400 Hz`, 2 biquad sections) $\rightarrow$ `abs()` rectification $\rightarrow$ 2nd-order Butterworth LPF (`450 Hz`, 1 biquad section, eliminates `$2f$` aliasing) $\rightarrow$ deterministic `64`-sample startup trim $\rightarrow$ Hann window + zero-pad to 1024 $\rightarrow$ 1024-pt RFFT. Channel 1 of `S` takes exact bins `$P_e[1:129]$` (`6.25–403.125 Hz`), applies `log1p`, and per-window z-scores to `$[-6, 6]$`. **Zero extra FFTs required.**
4. **Motor Current MCSA (4 scalars):** DC removal, RMS, crest factor, non-fundamental power ratio around `f_dom` (`$\pm 10\text{ Hz}$`), 32-band grouped entropy.

### 3.3 Verified Step 2 Diagnostic Numbers (`cfg_hash=cdc1e23be589`)
* **Scale check (train min):** `P_v_tot = 1.169e+02`, `P_e_tot = 8.977e+00`, `cur_rms = 1.107e-01` (all `$6$`–`$9$` orders of magnitude above `eps = 1e-7`).
* **PMSM Supply-Frequency Lock:** **`99.91%`** of training windows locked within `$1.0\text{ Hz}$` of `$60\text{ Hz}$` (`900 RPM`) or `$100\text{ Hz}$` (`1500 RPM`).
* **Trim Sensitivity (200 windows, `env_kurtosis`):** `trim=32 vs 64`: mean `$0.1750$`, p95 `$0.6134$`; `trim=128 vs 64`: mean `$0.2421$`, p95 `$1.1359$`.

---

## 4. Detailed Log of Problems Faced & Fixes Applied

### Problem 1: 50 Hz Mains Supply Assumption Failed (`70.95%` Lock)
* **Symptom:** Initial `cur_fund_search_hz: [45.0, 55.0]` tripped the `>= 95%` supply-lock gate (`70.95%` at `50.0 Hz`, `25.9%` pegged at the `53.125 Hz` upper bound).
* **Root Cause:** Paderborn uses an **8-pole (4-pole-pair) Permanent Magnet Synchronous Motor (PMSM)** driven by a VFD, not 50 Hz mains: `$f_{\text{elec}} = 4 \cdot \text{RPM} / 60$`, giving **`60 Hz`** (`bin 59.375 Hz`) at 900 RPM and **`100 Hz`** at 1500 RPM.
* **Fix:** Expanded `cur_fund_search_hz` to `[40.0, 120.0]` and updated the gate to verify regime-expected `$60/100\text{ Hz}$` (`99.91%` lock achieved).

### Problem 2: Class 3 (`Combined`) Structural Collapse (`0.000` Recall)
* **Symptom:** `Combined` (`KB23` in train, `KB27` in val) scored `0.000` recall in both CV and validation (`866` predicted as `Outer`, `97` as `Inner`).
* **Root Cause:** Only 1 `Combined` bearing (`KB23`) existed in `train`. In 3-fold bearing-grouped CV, when `KB23` was held out in Fold 2, zero training examples of Class 3 remained.
* **Fix:** Switched to the standard **3-class** PU benchmark (`Healthy`, `Outer_Race`, `Inner_Race`, balanced 3 bearings/class in `train`) and pooled `KB23, KB24, KB27` into **`ood_combined.npz`** (`2,886` non-overlapping windows) as a realistic unseen compound-fault OOD test set for Step 4.

### Problem 3: 19 Hand-Crafted Scalar Features Failed Cross-Bearing Generalization
* **Symptom:** 3-fold bearing-grouped CV Macro-F1 collapsed to **`0.249`** (Random Forest) and **`0.189–0.330`** (L2 Logistic Regression), with `K004` Healthy recall at **`0.2%`** (`817/960` predicted as `Outer`).
* **Root Cause:** Bearing-level diagnostics (`diagnose_step2b.py`) proved that **between-bearing drift on healthy bearings is `$1.65\times$` to `$2.92\times$` larger than within-bearing variance** (`vib_p2p: 2.92`, `vib_rms: 2.49`, `vib_spec_entropy: 2.23`). Tree and linear models memorized the exact coordinates of the 9 training bearings.
* **Fix:** Tested per-window-normalized deep representations on RTX 3080:
  * Raw waveform `SmallWDCNN` (`3.2 kHz`, 100% data): Val Macro-F1 jumped to **`0.672`** (Healthy `0.571`, Outer `0.512`, Inner `0.931`).
  * Spectral `SpecCNN` on `[Log Raw, Log Envelope]` (`3.2 kHz`, 25% data): Val Macro-F1 jumped to **`0.712`** (Healthy `0.597`, Outer `0.769`, Inner `0.769`).
  * **Decision:** Exported the compact `$2 \times 128$` spectral tensor `S` in Step 2 as the primary Edge input; retired the 19 scalars to a documented weak baseline.

### Problem 4: Raw-Feature Mahalanobis `$D^2$` OOD Gate Inverted (`AUROC = 0.16–0.21`)
* **Symptom:** On 19 features, `tau_ood_sq = 914.34` (CI `[64.98, 973.90]`), `val` OOD AUROC = `0.1619` (inverted). Even after pruning to 12 low-drift features, `tau_ood_sq = 129.05` (CI `[41.22, 188.61]`), `val` AUROC = `0.2113`.
* **Root Cause:** Bearing `K002` drifted far from `K001`/`K003` (`median D^2 = 630.7` on 19 features, `55.7` on 12 features), and Ledoit–Wolf shrinkage was tiny (`0.0006–0.0016`) due to `5,765` overlapping windows, leaving an ill-conditioned covariance (`cond = 3.49e3` $\rightarrow$ `5.5e2`).
* **Fix:** Hard gate triggered. **Dropped raw-feature Mahalanobis completely.** OOD detection moves to Step 3/4 using **Neural Energy Score** (`$E(x) = -T \log \sum_c e^{z_c / T}$`) or penultimate-layer Mahalanobis on the Edge `SpecCNN` (zero `$12 \times 12$` matrix multiply on ESP32-S3).

### Problem 5: Sampling-Rate Feasibility (`3.2 kHz` vs `16 kHz`)
* **Symptom:** Raw `64 kHz` band-energy analysis showed `$73\%$`–`$95\%$` of vibration energy lives above `$1.6\text{ kHz}$` (peaking in `$3.2$`–`$6.4\text{ kHz}$`).
* **Test Results (25% data, unseen `val` bearings):**
  * Scalar RF: `3.2 kHz` (`0.356`) > `12.8 kHz` (`0.310`) > `16 kHz` (`0.270`).
  * Raw 1D-CNN: `3.2 kHz` (`0.619`) vs `16 kHz` (`0.606`, though Healthy F1 jumped to `0.912`).
  * `SpecCNN`: **`3.2 kHz` (`0.712`)** > `16 kHz` (`0.663`, though Inner F1 jumped to `0.892`).
* **Decision:** Kept `3.2 kHz` (`win=1024`, ADXL345) for now because it won on `SpecCNN` and costs `$4\times$` less SRAM/FFT on ESP32-S3, **while flagging the Cloud ceiling at `3.2 kHz` as an open risk to verify in Step 3.**

---

## 5. Remaining Problems, Risks & Open Questions (Critical Audit)

1. **Unproven Edge-to-Cloud Accuracy Gap (Highest Priority):**
   * Hybrid deferral only has value if the RTX 3080 Cloud model significantly outperforms the ESP32-S3 Edge model (target gap: `$\ge 8$`–`$15\%$` Macro-F1).
   * Right now, a tiny Edge-sized `SpecCNN` already gets `0.712` at `3.2 kHz`. If the Cloud model stalls at `~0.75`, offloading barely helps.
2. **`3.2 kHz` Ceiling for the Cloud Model Is Still Uncertain:**
   * The `3.2 kHz` vs `16 kHz` check used only 1 tiny CNN, 1 seed, 25% of files, and 3 validation bearings. If the heavy Cloud model stalls below `~80%` Macro-F1 at `3.2 kHz`, we may need to bump the dataset to `12.8 kHz` or `16 kHz` (industrial SPI MEMS spec like `ICM-42688-P` or `IIS3DWB`).
3. **Healthy Recall Drop in Per-Window-Normalized `SpecCNN` (`47.5%`):**
   * Per-window z-scoring of `S` fixed `Outer` vs `Inner` (`0.769` F1 each) by removing mounting drift, *but* it erased overall vibration amplitude (`vib_rms` alone has `0.894` AUROC for Healthy vs Fault).
   * **Planned Fix:** Fuse `vib_rms` (1 standardized scalar) into the penultimate linear layer of `EdgeSpecCNN`.
4. **Small Validation Set (`K004, KA22, KI17` = 1 Bearing/Class):**
   * Using the same 3 bearings for early stopping, architecture selection, Temperature `$T$` fitting, and Bayes threshold `$\tau$` tuning risks severe overfitting.
   * **Planned Fix:** Use **out-of-fold (OOF) predictions** from the balanced 3-fold bearing-grouped CV across the 9 training bearings for calibration (`$T$`, `$\tau$`) and keep `val` strictly for model selection / sanity checks.
5. **Literature Positioning (2025–2026 Landscape):**
   * *Corrected 2026-12-04. The verified literature table now lives in `docs/PHASE1_SPEC.md` §11.*
   * *Direct overlap (abstract only, unverified):* Kumar et al., *Appl. Sci.* 16(11):5287 (2026), describe an edge-first ESP32-S3 PdM system with confidence-based cloud fallback. The abstract reports "97.3% of cloud accuracy gain at 92% of cloud latency budget." The full text hasn't been read (MDPI returned 403). Its datasets, latency figures, calibration and evaluation protocol are **unverified**, so make no claims about what it did or didn't do until it has been read.
   * *Benchmark reference (bearing-level, not comparable to our window-level Macro-F1):* Ammon, *IJPHM* 2026 (doi `10.36001/IJPHM.2026.v17i2.5264`) ran strict 32-fold LOBO on **all 32 PU bearings including artificial damage, 4 classes**. It reports **bearing-level** Macro-F1 after majority voting: classical ML `77.82%`, deep No-GRL `77.75%`, class-conditional GRL `79.85%`. Only one bearing changed prediction, and McNemar gave `p = 1.000`, so the GRL gain is **not significant**.
   * *Separate paper, previously conflated with the one above:* Vieira et al., `arXiv:2509.22267` (v3, Mar 2026), use bearing-wise splits on CWRU, PU (real damage only) and UORED. On PU they report multi-label **Macro-AUROC** (best ≈ 79.6 ± 13.1, WDCNN on envelope spectrum), not Macro-F1. No GRL result was found in the parts read; the results section was read only in summary form. They find that the number of unique training bearings is decisive.
   * *INT8 calibration:* `arXiv:2604.26857` was mis-cited here. It is a YOLOv8 knowledge-distillation paper on automotive pedestrian detection and does not study calibration under INT8. Correct sources: Kuang & Wong, `arXiv:2309.13866` (quantization degrades calibration, and temperature scaling partly helps), and Bouguerra et al., `arXiv:2509.21173` (ICML 2026). The latter found that quantization improves calibration for underconfident models and hurts it for overconfident ones, and that OOD detection can improve while calibration worsens.
6. **Zero C++ / ESP32-S3 Parity Tested Yet:**
   * `golden_vectors.npz` is ready, but no `firmware/` C++ code or cycle-count benchmarks exist yet. Must run an early host C++ parity check right after Step 3 Edge training.

---

## 6. Exact Next Actions (Step 3 Execution Plan)

### Step 3.0: Commit Step 2 to Git
```powershell
git checkout -b feat/step2-dsp-features
git add ml/configs/experiment.yaml ml/src/dsp/
git commit -m "Step 2: Lock 3-class + OOD DSP pipeline (2x128 spectra, 19 scalars, golden vectors)"
git checkout main; git merge feat/step2-dsp-features; git push origin main
```

### Step 3.1: "Gap-First" Edge vs. Cloud Training (`ml/src/models/train_models.py`)
Train and evaluate both candidates on **3-fold Bearing-Grouped CV (9 train bearings)** AND **unseen `val` (`K004, KA22, KI17`)**:
1. **Edge Candidate (`EdgeSpecCNN`, `~15K–25K` params, ESP32-S3 INT8-ready):**
   * Input: `S (2, 128)` + `vib_rms` scalar fused before the final linear head.
   * Architecture: 3 `Conv1d` blocks (`ReLU`, `BatchNorm1d`, `MaxPool1d`), `AdaptiveAvgPool1d`, `Dropout`, `Linear`.
2. **Cloud Candidate (`CloudHybridNet`, RTX 3080):**
   * Input: Full raw `(2, 1024)` waveform (multi-scale 1D-ResNet + 2D STFT spectrogram branch on Vibration + Motor Current) + `S (2, 128)`.
   * Regularization: **Gradient Reversal Layer (GRL) Bearing-Identity Adversary** (9-way bearing-ID head with reversed gradients) to force bearing-invariant fault representations.

### Step 3.2: Hard Step 3 Gates
* **Gate A (Edge-to-Cloud Gap):** Measure Cloud vs. Edge Macro-F1 on both 3-fold CV and `val`. Target: Cloud `>= 80–85%` Macro-F1 and a clear `>= 5–10%` gap over Edge. If Cloud stalls `< 78%` at `3.2 kHz`, test `16 kHz` for the Cloud tier.
* **Gate B (Neural OOD Gate):** Compute **Energy Score** (`$E(x) = -\log \sum_c e^{z_c}$`) on `EdgeSpecCNN` logits for `val` (ID) vs. `ood_combined` (`KB23, KB24, KB27`). Verify AUROC and false-alarm rate.

### Step 3.3: Distillation, INT8 QAT & Early C++ Parity
* Distill `CloudHybridNet` $\rightarrow$ `EdgeSpecCNN` (Knowledge Distillation + QAT) and export to **INT8 TFLite** (verifying FP32 vs. INT8 logit drift).
* Run a 1-hour host C++ parity check against `golden_vectors.npz` (`dsps_biquad_f32` + `2x128` `S` within `1e-4`) before entering **Step 4 (Calibration, Bayes Risk Deferral & Cost-Curve Evaluation)**.