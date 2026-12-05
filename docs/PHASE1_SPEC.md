# Phase 1 Spec: Machine-Shift Deferral Risk & Edge vs. Cloud Gap

**Status:** Revised design, 2026-12-04 (supersedes the "Edge vs. Cloud Gap Check" version from commit 51acb33).
**Paper direction (approved):** Option B + C-lite: *"Machines, Not Windows: Calibrated Edge–Cloud Deferral with Machine-Level Risk Guarantees for INT8 Predictive Maintenance."* It covers machine-level Conformal Risk Control on INT8 logits and a closed-loop ESP32-S3 HIL (hardware-in-the-loop) test with INA219 energy measurement and `tc netem` network impairment. The physical motor rig is out of scope for now.
**Frozen inputs:** Step 1/2 `cfg_hash=cdc1e23be589` (3.2 kHz, win 1024, `S (2,128)`, 19 scalars). These are kept unchanged as the **ADXL345 cheap-sensor ablation arm**.
**Scope:** This document only. Implementation happens in a separate session. Real runs happen on the Windows RTX 3080 PC. The Linux laptop runs synthetic smoke tests only, because `data/` isn't present there.
**Build order:** Implementation Slice 1 (§6) comes first and runs on the existing 3.2 kHz data. Nothing at 13.333 kHz or on UORED is built until Gate G-M has been read out.
**Progress (2026-12-04):** Slice 1 (3.2 kHz, G-M CONFIRMED, G0 FAIL), Slice 2 (13.333 kHz build, G0 PASS) and Slice 2b (V1–V3 representation variants) are done. **`V2` (13.333 kHz, CPW envelope, gain-invariant log, accelerometer only; `cfg_hash=bde0c8c792c9`) is locked as the primary Edge representation.** `V3` is the speed-aware ablation and `13k3` is the bandwidth-only control. Slice 3A (Cloud `C-W` + Gate G1) is next. All results are in §12.

---

## 0. Thesis and why Phase 1 exists

**Thesis.** Window-level confidence deferral includes MSP, entropy, temperature-scaled Bayes risk and split conformal prediction. All of them assume that the windows seen in deployment are exchangeable with the calibration windows. In predictive maintenance the unit of shift is the **machine (bearing)**, and errors are **machine-systematic**: in Step 2, K004 went almost entirely to Outer. So a window-level rule can be well calibrated on average and still **silently exceed its risk target on a particular unseen machine**. The paper makes two claims:
1. This failure is real and measurable on machine-disjoint public data.
2. Calibrating the deferral threshold with **machines as the exchangeable unit** (machine-level Conformal Risk Control, CRC) on the **INT8 logits that are actually deployed** bounds the expected hybrid cost on a new machine. The resulting rule costs µs on an ESP32-S3.

The Edge→Cloud accuracy gap is still needed, because deferral must rescue something. It is now a **secondary** question: G1/G2 must pass for the hybrid to have value, but the paper's headline does not rest on gap size.

Phase 1 settles four things with leak-free out-of-fold (OOF) evidence, before any distillation, QAT or firmware work:
1. **Gate G-M:** does window-level deferral break per machine?
2. **Gate G1:** is the Cloud better on the windows the Edge would defer?
3. **Gate G2:** does the Edge's uncertainty route its own mistakes?
4. **Gate G3:** do novel faults silently come out as `Healthy`?

**Facts from the repo that shape this spec**
- The Step-1 **0.712** SpecCNN number (`ml/src/dsp/check_spec_ceiling.py`) is biased upward:
  - it is the best val Macro-F1 **over 25 epochs**, from one seed (42), on 25% of the files;
  - it used a different spectrum from the frozen `S` (interpolated over 10–1440 Hz, envelope LPF at 500 Hz).
- The Step-1 "3.2 kHz > 16 kHz" comparison is confounded. The 16 kHz run used win=4096 (256 ms), a 3–7 kHz bandpass, and 128 bins over 10–7200 Hz (~56 Hz/bin, versus ~11 Hz/bin at 3.2 kHz). 73–95% of vibration energy lies above 1.6 kHz. The 3.2 kHz choice is therefore **not** a validated design decision. It stays as an ablation arm.
- `features_*.npz:F_std` was z-scored on **all of train**, so it leaks inside CV. Scalars must be rebuilt from `F_raw` within each fold.
- **Known Step-1/2 code issues.** The implementation session fixes both of these **when the 13.333 kHz build is reached (Slice 2), not before**:
  - `ml/src/data/build_paderborn.py:61` iterates `class_dict.items()` for every entry of `cfg["splits"]`. `splits.ood_combined` is now a **list** (`experiment.yaml:29`), so rebuilding with the current config raises `AttributeError`. The fix must handle list-valued splits; KB windows go to the OOD pool.
  - `ml/src/dsp/features.py:49` (`compute_artifact_hash`) hashes only `train/val/test.npz` and leaves out the OOD npz. The new build must include the OOD source in the hash. The frozen `cdc1e23be589` artifacts are **not** re-hashed.

---

## 1. Critical audit

### Q1. Where can a defensible Edge→Cloud gap come from?
- The true Edge OOF Macro-F1 is unknown; a realistic guess is ~0.60–0.70.
- **External references are bearing-level or AUROC numbers. They are not comparable to our window-level Macro-F1** (see §11):
  - Ammon (IJPHM 2026) reports 4-class *bearing-level* Macro-F1 of 77.75 (deep) / 79.85 (GRL) / 77.82 (classical). It uses all 32 PU bearings including artificial ones, and its GRL gain is **not significant (McNemar p = 1.000)**.
  - Vieira et al. (2509.22267) report multi-label **Macro-AUROC** with ±13–20 pt spread across bearing splits.
- Errors are **bearing-systematic**. A same-input Cloud trained on the same 9 bearings is likely to share the Edge's blind spots.

| Gap source | Physically defensible? | Verdict |
|---|---|---|
| **(a) Bandwidth + active sensing.** The IIS3DWB-class sensor gives ~6 kHz bandwidth. On deferral the Edge uploads a wideband multi-window raw burst (~1.5 s at 13.333 kHz). The Cloud runs a raw-waveform + STFT model the MCU can't hold. | Yes. The bearing-resonance band (2–6 kHz) carries the impulsive fault signature that envelope analysis targets. Uploading costs radio energy, so it should only happen when needed. | **Primary Cloud arm (C-W).** Built in Slice 2. |
| **(b) Capacity / representation** on the same inputs | Weak alone. Ammon: deep ≈ classical under LOBO. | Kept as C1/C2 to make the gap attributable. |
| **(c) Modality: VFD phase current** | It's physically real, but it invites the review objection: "if the drive logs current continuously, run motor-current analysis (MCSA) in the cloud all the time and the vibration node is redundant." | **Demoted to ablation C3.** |
| **(d) 5-window burst (1.6 s)** | Not an Edge-vs-Cloud gap: the Edge can average INT8 logits over a buffered burst. | **Control only.** Fair gap = C-burst − E-burst. |

What decides the hybrid's value is **hybrid cost at a fixed deferral budget**, the **Conditional Rescue Rate (CRR)**, and (for the thesis) **per-machine realized risk**. A raw Macro-F1 gap does not decide it.

### Q2. Data ceiling: training bearings, artificial damage, second dataset
- The binding limit is **Healthy diversity**: PU has only 6 healthy bearings and all are assigned. Artificial damage adds no healthy diversity, and the artificial→real shift is large (Vieira et al.).
- **Conditional ablation P1-D (artificial damage, low prior).**
  - Bearings: KA01, KA03, KA05–KA09, KI01, KI03, KI05, KI07, KI08.
  - They are added to fold-training portions only; OOF, val and test stay real-damage only.
  - Sampling is class-balanced, with artificial windows at most 50% of each fault class.
  - **Adopt only if** ΔMF1 ≥ +0.03 **and** Healthy recall doesn't drop.
- **The machine-count problem is solved with a second dataset (§10, UORED-VAFCLS), not with artificial damage.** UORED has 20 bearings, and each one is recorded healthy, developing and faulty. That makes it the dataset where machine-level CRC can use **dedicated calibration machines**.
- Merging val into CV (12 bearings, 4-fold) stays **Pivot P-3 only**.

### Q3. OOD and open-set
- **Prior:** closed-set models label unknown faults as known faults. Expected MSP/Energy AUROC is ~0.55–0.70.
- **Label-semantics caveat for KB (compound inner+outer).** KB → Outer/Inner is a *partially correct* label, so KB-as-OOD AUROC is a contestable metric. The primary safety metric is **Silent Miss Rate** = P(pred = Healthy ∧ not deferred/flagged | KB). The cleaner open-set and shift tests are planned for UORED (ball/cage = unseen fault types) and the **cross-dataset machine shift**: a PU-trained Edge run on UORED should defer or flag almost everything.
- **PU split (locked):** **KB23 = OOD-dev** (score selection in Phase 1). **KB24 + KB27 = OOD-test**, locked with the same rules as `test`. Thresholds are set only on ID OOF scores (95% ID-TPR), never on KB.
- **Scores** (on Edge logits/features; also computed for the Cloud for reference):
  - MSP;
  - normalized entropy;
  - Energy (`−logsumexp(z)`);
  - the fault-type ambiguity score `a(x) = p_OR · p_IR` (pre-registered);
  - class-conditional penultimate Mahalanobis: tied covariance, Ledoit–Wolf, fit on the fold's training-portion features.

### Q4. Leak-free protocol (locked)
1. **Folds:** run `StratifiedGroupKFold(n_splits=3, shuffle=False)` grouped by `meta.split(":")[0]` and assert exactly 1 bearing per class per fold. Write the fold→bearing assignment into a `phase1:` block in `experiment.yaml` (outside `dataset`/`dsp`, so `cfg_hash` is unaffected) and freeze it.
2. **No early stopping.** A fixed pre-registered schedule, and the **last-epoch** checkpoint is used. Any HP grid is ≤ 2 values, on OOF only, and logged in `runs/hp_ledger.csv` as selection-biased.
3. **Scalars:** `log(vib_rms)` comes from `F_raw` and is z-scored with fold-training statistics only. `F_std` is never used inside CV.
4. **OOF evaluation windows and bursts.** `data.py` first inspects the actual `meta` format. Per `build_paderborn.py:76` it is expected to be `"{bearing}:{file.mat}"` with no window index; the code must assert this rather than assume it. It then **asserts strict chronological ordering within each file**:
   - Windows are grouped by file key. Assert each file's windows are contiguous in the array.
   - For train (stride 512), assert that consecutive windows overlap exactly within a file: second half of `X[i]` == first half of `X[i+1]`.
   - Only after these asserts pass, take held-out bearings' train windows `[::2]` **per file** (non-overlapping, matching `eval_stride`).
   - Bursts = 5 consecutive non-overlapping windows **within one file**; never across files; the trailing remainder is dropped.
5. **Calibration is cross-fitted.** For fold k, any calibration quantity (T, conformal quantile, CRC threshold, deferral threshold) is fit on OOF outputs of folds ≠ k from the **same seed**. The final all-9-bearing model uses quantities fitted on pooled OOF (a documented approximation).
6. **`val`:** one sanity readout after the recipe is frozen. Every access is logged in `runs/val_ledger.csv`. No decision is made on val, except a flag if val and OOF disagree by > 0.15 Macro-F1 (investigate, don't tune).
7. **`test` and OOD-test (KB24, KB27):** never loaded or scored. `load_split()` raises on `"test"` and filters out OOD-test bearings by `meta` at load time. Only train/val/ood npz files are ever copied to the laptop.
8. Augmentation applies to training batches only.
9. **Independent units are folds/bearings, not seeds.** Seeds measure optimization variance only. Every gate counts **folds (3)** or **bearings (9)**, never fold×seed pairs. Every headline number carries a **bearing-bootstrap 95% CI** (§4.1).

---

## 2. Models

### Edge (< 30K params, TFLite-Micro-safe)
**Allow-list:** `Conv1d`, `BatchNorm1d` (folded at export), `ReLU`, `MaxPool1d`, `AvgPool1d`, `Linear`, `Dropout` (inactive at inference), plus TFLM plumbing (`RESHAPE`, `CONCATENATION`). `AdaptiveAvgPool1d` is replaced by a fixed `AvgPool1d`. A unit test walks `model.modules()` against the allow-list and asserts params < 30K.

**E1: `EdgeSpecCNN` (≈17.9K params, ≈0.49 M MACs)**
```
S (2,128)
Conv1d(2,16,k7,p3)  BN ReLU MaxPool(2) -> (16,64)
Conv1d(16,32,k5,p2) BN ReLU MaxPool(2) -> (32,32)
Conv1d(32,48,k3,p1) BN ReLU MaxPool(2) -> (48,16)
Conv1d(48,64,k3,p1) BN ReLU            -> (64,16)
AvgPool1d(4) -> (64,4) -> flatten 256 -> Dropout(0.3)
concat [256, z(log vib_rms)] -> Linear(257,3)
```
The coarse 4-position pooling keeps absolute frequency location.
- **E1-noRMS:** the same without the scalar (vib_rms has 2.49× between-bearing drift).
- **E0:** Step-1 `SpecCNN` replica (≈10.0K params, `AvgPool1d(8)`) on the frozen `S`, to restate 0.712 under OOF.
- **Arms:** E1 is trained on the frozen 3.2 kHz `S` (ADXL345 arm, Slice 1) and later on the 13.333 kHz `S` (IIS3DWB arm, Slice 2). The `S (2,128)` layout is identical, so the architecture doesn't change.

### Sensor arms
| Arm | Emulated sensor | Rate on device | Dataset build | Status |
|---|---|---|---|---|
| **ADXL345 (ablation)** | ADXL345, 3200 Hz ODR | 3.2 kHz, win 1024 (320 ms) | frozen `cdc1e23be589` | done: G0 FAIL (§12) |
| **IIS3DWB (primary)** | IIS3DWB, 26.667 kHz ODR, ~6 kHz BW (ST datasheet) | ESP32 decimates ×2 → **13.333 kHz**, win **4096** (~307 ms), train stride 2048 | PU: `resample_poly(up=5, down=24)` from 64 kHz → `13k3` build `331f6af89d9b`; locked Edge features **`V2` `bde0c8c792c9`** (`data/processed_v2_13k3_cpw/`) | done: G0 PASS; **V2 locked** (§12) |

- **Step 2b (IIS3DWB arm DSP), constraints for its own short spec:**
  - The envelope bandpass is chosen from a **kurtogram on fold-training bearings only**; the likely band is 2–6 kHz.
  - Raw channel: pool bins up to ~6 kHz into 128.
  - Envelope channel: the first 128 exact bins from k=2.
  - Same `log1p` + per-window z-score + clip ±6, and the same golden-vector export.
- **Sensor-noise injection** (datasheet noise density + ADC quantization) is **deferred**. It can only be done once PU's vibration units have been converted to g, and that conversion is unverified.

### Cloud ladder (one factor per step; raw channels per-window z-scored)
| ID | Arm | Inputs | Architecture | Isolates | Priority |
|---|---|---|---|---|---|
| C1 | 3.2k | `S` + log vib_rms | 1D-ResNet, stages [32,64,96,128] × 2 basic blocks, AvgPool→4 positions, MLP head (~250K) | capacity | core |
| C2 | 3.2k | + raw vib (1024) + GPU log-STFT vib | 3 branches: WDCNN-style 1D-ResNet (stem k=32, s=4); small 2D CNN [16,32,64,128]; C1 trunk on `S` → concat → MLP(→128→3). ≤ ~600K | representation | core |
| **C-W** | **13.333k** | `S` + raw vib (4096) + STFT; **burst variant** = 5 consecutive windows (~1.5 s) as the active-sensing payload | C2 rescaled (stem stride 16, STFT n_fft 512, hop 64); burst variant = shared per-window encoder + mean-pool over windows | **bandwidth + active sensing** | **primary** |
| C3 | either | + phase current (raw + STFT channel) | C2 / C-W with 2-channel raw and STFT branches | modality | **ablation** |
| C4 | each arm | C-best with 5-window logit averaging, no retraining; vs. **E1-burst** | — | temporal (control) | control |
| C-GRL / C-MixStyle / Gatekeeper | — | see §3 P1-E | — | invariance / deferral-awareness | conditional |

**GPU STFT:** computed inside `forward()` with `torch.stft(x, n_fft, hop_length, window=<registered hann buffer>, center=True, return_complex=True)` → `log(|·|² + 1e-7)`. Settings: 3.2 kHz uses n_fft 128, hop 16 → (C, 65, 65); 13.333 kHz uses n_fft 512, hop 64 → (C, 257, 65). The DataLoader ships only raw float32 windows. Raw augmentations also run on the GPU.

**C-W as implemented (Slice 3A, `ml/src/models/cloud.py`; 672K params).**
- **Inputs:** accelerometer only, the same sensor as the V2 Edge (phase current stays in C3). Per window there are three branches, so the Cloud sees a strict superset of the Edge input:
  - V2 `S` through a C1 trunk (1 block per stage, to stay near the C2 budget);
  - the raw 4096-sample window through a WDCNN-style 1D-ResNet (stem k=64, stride 16; mean + max over time);
  - a GPU log-STFT (n_fft 512, hop 64 → 257×65) through a 2D CNN [16,32,64,128].
- **Gain invariance:**
  - the raw window is z-scored inside `forward()`, and the STFT is taken from the z-scored window;
  - V2 `S` is gain-invariant by construction;
  - no log vib_rms scalar is used;
  - a unit test asserts identical logits under ×0.05 and ×37 gain.
- **Burst variant `CW-B5`:**
  - Shared per-window encoder, with embeddings mean-pooled over 5 consecutive non-overlapping windows of the **same file** (1.54 s).
  - The burst is a causal ring buffer ending at the deferred window. It is shifted forward only within the first 4 windows of a file, and it never crosses a file.
  - Training uses all in-file bursts. Each step takes 256 // 5 = 51 bursts, so windows per step and steps per epoch match C-W.
- **Alignment:** the OOF windows (`train_cv.oof_rows`) are shared with the Edge runs. Every Cloud OOF file stores `row_idx` and `burst_rows`, and `eval_phase1.py` asserts row-by-row equality with the Edge V2 runs before computing anything.
- **Recipe:** `phase1.cloud_recipe` in `experiment.yaml`, as §3: AdamW 3e-4, wd 5e-4, 30 epochs, bf16 autocast, last epoch.
- **Fair burst control:** `Edge-burst5` = V2 Edge logits averaged over the identical 5-window burst. The G1 verdict uses non-burst C-W only.

**C1 / C2 as implemented (Slice 3B; same `CloudNet` class and per-model table in `cloud.py`).** These decisions were recorded before any 3.2 kHz Cloud result.
- **Spec deviation, block count:** the S trunk is [32,64,96,128] × **1** block per stage, not × 2.
  - × 2 gives a 365K trunk, i.e. C1 ≈ 430K and C2 ≈ 860K, which contradicts the "~250K" and "≤ ~600K" estimates in the table.
  - × 1 gives C1 = 262,211 and C2 = 671,027 params, matching both estimates.
  - The ladder stays one factor per step: C1 → C2 adds raw + STFT, and C2 → C-W changes only the sensor arm.
- **C2 branches:** raw stem k=32 / s=4 on 1024 samples; STFT n_fft 128 / hop 16 → (65, 65); 4 frequency positions via adaptive average pooling (identical to C-W's pooling on 16 bins).
- **rms scalar:** C1 and C2 take z(log vib_rms) as specified. It is z-scored on fold-training windows only, jittered ±0.2 in training, and concatenated to the fused embedding.
- **Gain invariance:** only C2's raw and STFT branches are gain-invariant. The frozen 3.2 kHz `S` (`log1p`) and the rms scalar carry absolute level; the amplitude-agreement diagnostic is reported.
- **G1 on the 3.2 kHz arm:**
  - Edge comparator: E1-noRMS (the best 3.2 kHz Edge, so the gap is conservative). E1 is the secondary, matched-input comparator.
  - Best candidate = larger mean fold ΔMF1 of C1 / C2. This choice is selection-biased; both are reported.
  - Mean ≥ 0.08 with an inconsistent sign or a CI crossing 0 is routed as the partial band.
  - The 3.2 kHz Edge failed G0, so a 3.2 kHz gap only decides the P-1 routing and the cheap-sensor story. It does not make 3.2 kHz the primary arm.

---

## 3. Training recipe (pre-registered; identical across folds and seeds)
- Seeds {0, 1, 2} × folds {0, 1, 2} = 9 runs per model. Plain CE (no label smoothing). Uniform shuffle over training windows. Batch 256. Cosine LR schedule with a 2-epoch linear warm-up. Last checkpoint.
  - Edge: AdamW lr 1e-3, wd 1e-4, 40 epochs.
  - Cloud: AdamW lr 3e-4, **wd 5e-4**, head dropout 0.3, 30 epochs, AMP.
- **Augmentation (train only):**
  - `S` (Edge, C1, S-branch): frequency masking (1 band ≤ 8 bins, p=0.5); frequency-axis scale jitter ±3% (linear interpolation); additive N(0, 0.1); reclip to [−6, 6].
  - Raw/STFT (Cloud): polarity flip p=0.5; additive Gaussian noise at SNR U[15, 35] dB.
  - Scalar path: log(vib_rms) jitter ±0.2.
- **P1-E levers (conditional; applied to E1 and C-best):**
  - **Within-class MixStyle:** p=0.5, α=0.1, after conv blocks 1–2. It mixes feature statistics only between samples with the same class and a different bearing ID. Samples with no valid partner are left unchanged. The sampler guarantees ≥ 2 bearings per class per batch. It is identity at inference, so it's Edge-safe.
  - **Class-conditional GRL:** a per-class bearing discriminator (binary, since there are 2 training bearings per class per fold), with λ ramped 0 → 0.3. **Low prior:** Ammon (IJPHM 2026) found class-conditional GRL under 32-fold LOBO changed **one** bearing's prediction, with McNemar **p = 1.000**.
  - **Gatekeeper-style deferral-aware fine-tune (Edge only):** start from the trained E1 and fine-tune 10 epochs at lr 1e-4. Loss: `L = α·CE(correctly-classified samples) + (1−α)·KL(p ‖ uniform)(misclassified samples)`, with α ∈ {0.5, 0.8} (≤ 2 values, OOF only, logged in `hp_ledger.csv`). It is applied after any adopted invariance lever and before QAT.
    - **Verify the exact loss form against Rabanser et al. (arXiv 2502.19335) before implementing.**
    - **Adopt if** median per-bearing error-detection AUROC improves by ≥ 0.03, hybrid cost@20% doesn't get worse, and worst-class recall drops by no more than 0.02.
  - Adopt MixStyle/GRL only if ΔMF1 ≥ +0.02 **and** worst-class recall doesn't drop.
- **Memorization diagnostics (every run):**
  - train-vs-OOF accuracy gap;
  - a within-class bearing-ID linear probe on penultimate features (in-fold logistic regression).
- **Logging:** verbose output → `runs/<run_name>.log`. Per run: `runs/<run>/oof_logits.npz` (logits, penultimate features, y, meta, bearing, file key, fold, seed). stdout shows summary tables only.

---

## 4. Metrics (OOF unless marked)

### 4.1 Uncertainty reporting (applies to every headline metric)
- **Bearing-bootstrap 95% CI.** Resample held-out bearings **with replacement, stratified by class** (3 per class, from that class's 3 bearings), using 2000 resamples. Recompute the metric on the pooled windows of the resampled bearings, with seed-mean logits per window, and report percentile CIs.
- For paired differences (Cloud − Edge, method A − method B), resample bearings jointly for both arms.
- With only 3 bearings per class these CIs will be wide. Report them anyway.

### 4.2 Classification
- **Window-level** Macro-F1 (per fold and pooled), per-class recall, **worst-class recall**, **per-bearing recall** (all 9), mean ± std over seeds.
- **Bearing-level** Macro-F1: majority vote over each held-out bearing's windows, n = 9 decisions. It is reported **separately** and is the only figure comparable to Ammon (IJPHM 2026). Always label the unit.
- **Gap:** ΔMF1 = Cloud − Edge per fold (seed-mean), so **3 fold values**, plus a bearing-bootstrap CI.

### 4.3 Deferral (budgets b ∈ {0, 5, 10, 20, 30, 50, 100}%)
- **Ranking rules:**
  - Edge logit margin (primary score in Phase 1);
  - normalized entropy (ESP32 offloading baseline);
  - TS expected-cost (Bayes) score;
  - random deferral;
  - Gatekeeper-tuned margin (if P1-E runs).
- **Per rule:**
  - hybrid MF1(b) curve and its AUC;
  - hybrid expected cost(b) under the §4.5 cost matrix;
  - **Conditional Rescue Rate** CRR(b) = P(Cloud correct | Edge wrong ∧ deferred at b);
  - **Harm Rate** HR(b) = P(Cloud wrong | Edge correct ∧ deferred at b);
  - deferral precision P(Edge wrong | deferred);
  - global CRR and the oracle-deferral bound;
  - Edge error-detection AUROC, pooled **and per bearing**;
  - number of held-out bearings with recall < 0.5, Edge vs. hybrid@20%.

### 4.4 Per-machine risk (thesis metrics)
- **Per-bearing realized risk** at budget b: R_b = cost-weighted rate of (Edge wrong ∧ not deferred) on bearing b. The threshold is cross-fitted, i.e. it is the pooled b-quantile of the score on folds ≠ k. Report it next to the pooled target.
- **Window-level split-CP baseline (LAC):**
  - Nonconformity is `1 − p_y` (softmax, T = 1).
  - q̂ is the ⌈(n+1)(1−α)⌉/n empirical quantile over calibration windows from folds ≠ k, at α ∈ {0.05, 0.10, 0.20}.
  - Set = {y : p_y ≥ 1 − q̂}.
  - Report **per-bearing coverage** and set size. Deferral is triggered by |set| ≠ 1.
- **Machine-level CRC (cross-fit approximation in Phase 1):**
  - The units are calibration bearings c = 1..n, which are the OOF bearings of folds ≠ k (n = 6).
  - Score r(x) = the deferral score, and the Edge defers if r(x) ≥ θ.
  - Per-bearing loss L_c(θ) = (1/|W_c|) Σ_{x∈W_c} C[y, ŷ_edge]·1[r(x) < θ] / C_max ∈ [0, 1]. It is non-increasing as θ decreases (deferring more).
  - θ̂ = the largest θ such that (n/(n+1))·mean_c L_c(θ) + 1/(n+1) ≤ α, with α ∈ {0.10, 0.20}.
  - Report the realized L_b(θ̂) on each held-out bearing and the deferral rate at θ̂.
  - **Label it "CRC-CV (approximate)".** The calibration bearings were scored by different fold models, so no finite-sample guarantee is claimed on PU. The guaranteed version, with dedicated calibration machines and a fixed model, runs on UORED (§10).
  - Note the coarseness: 1/(n+1) = 0.14 when n = 6, so α < 0.15 is unattainable on PU. This is a reported finding, not something to hide.
- **CRC-CV reporting rules (P1-C, pre-registered 2026-12-04):**
  - **Score direction, one convention:** r is an uncertainty score, higher = more uncertain (margin rule: r = −(z₍₁₎ − z₍₂₎)). Abstain iff r ≥ θ (inclusive: a tie at θ abstains). Budget thresholds θ_b = the cross-fit (1 − b)-quantile of r. This is the same set as the G-M rule `m ≤ θ_m`.
  - θ̂ is searched over the observed calibration r values plus +∞ (abstain on none) and −∞ (abstain on all). It is the **largest** valid θ: no larger candidate satisfies the bound.
  - **α = 0.10:** printed as `INFEASIBLE (floor 1/(n+1)=0.143 > α)`. No θ̂, abstention or realized risk is reported, and it is never turned into "abstain on everything".
  - **α = 0.20** is always feasible (abstaining on all gives 1/7 ≤ 0.20). Flag `DEGENERATE` if pooled held-out abstention ≥ 80% or any calibration fold needs ≥ 80%; `usable` if pooled abstention ≤ 50%; otherwise `costly`. The actual abstention and realized R_b are always printed.
  - Readout: the certifiable α*(b) = (n/(n+1))·mean_c L_c(θ_b) + 1/(n+1), for b ∈ {20, 30, 50}%.
  - Both the cost loss and the 0/1 loss run through the same code. Per-bearing tables show R01_b and Rcost_b side by side with the error-type mix. The matrix is unchanged; only the miss-cost sweep {5, 10, 20} is reported.

### 4.5 Cost matrix (pre-registered, provisional)
- `C[true, pred]`, with all correct predictions = 0:
  - missed fault (OR/IR → H) = **10**;
  - false alarm (H → OR/IR) = **1**;
  - fault-type confusion (OR ↔ IR) = **2**.
- C_max = 10. A deferral's own cost is accounted for by the budget, not the matrix.
- Sensitivity analysis: miss cost ∈ {5, 10, 20}. Changing the matrix after seeing results is forbidden; only the sensitivity sweep is reported.

### 4.6 Calibration, OOD, INT8
- **Calibration (diagnostic):** ECE (15 bins), NLL and Brier, before and after cross-fitted T.
- **OOD (KB23 only):**
  - For each fold model, ID = that fold's held-out OOF windows.
  - Report AUROC and FPR@95%TPR for the 5 scores, the KB23 prediction distribution (H/OR/IR), and the **Silent Miss Rate** at the 20% budget.
- **INT8 PTQ-sim diagnostic (P1-C, CPU, E1):** simulated quantization matching TFLite Micro INT8.
  - Quantization scheme:
    - **weights** (Conv/Linear): per-channel symmetric INT8 (zero-point 0, range [−127, 127]), along the output channel;
    - **activations**, including inputs and post-ReLU outputs: per-tensor asymmetric INT8 in [−128, 127], with ranges calibrated on fold-training windows;
    - **bias:** INT32 with scale = s_in · s_w;
    - BN folded into the conv before quantization.
  - Report:
    - ΔMF1, ΔECE and Δ(KB23 AUROC);
    - the shift in fitted T;
    - **the per-bearing coverage and realized-risk violation when FP32-calibrated thresholds (CP q̂, CRC θ̂) are applied to INT8 logits.**
  - Step 4 calibrates on **INT8 logits**. Quantization can improve or degrade calibration depending on over- or under-confidence, and it can move calibration and OOD in opposite directions (Bouguerra et al. 2026; Kuang & Wong 2023).
- **Amendment (2026-12-04).** The INT8 PTQ-sim (P1-C) target changes from E1 (3.2 kHz) to the **locked V2 Edge, E1-noRMS on 13.333 kHz CPW `S`** (`cfg_hash=bde0c8c792c9`, `runs/v2/`).
  - **Reason:** Slice 2b locked V2 as the deployed Edge, and the 3.2 kHz arm failed G0. E1-noRMS has no scalar input, so the input tensor quantized is `S` only.
  - **Activation ranges:** per-tensor min/max over all fold-training windows (no augmentation), recorded before any INT8 result is seen.
  - **Ties:** INT8 logits are coarse, so ties in r are resolved by the inclusive rule of §4.4: r(x) ≥ θ abstains, with r = −margin for the margin rule.
  - **Unchanged:** everything else above (per-channel symmetric weights, per-tensor asymmetric activations, INT32 bias, BN folded, and the reported quantities).
  - **Simulation scope:** fake-quant in PyTorch float on CPU, at the TFLM requantization points: input, conv+BN+ReLU output, AvgPool output, flatten, Linear output (INT8 logits). MaxPool shares its input scale. This is a simulation, not TFLite parity; parity comes with the Step 4 export.
- **Val sanity readout (once):** MF1 (window and bearing level), per-bearing recall, CRR@20%, val-ID vs KB23 AUROC.

---

## 5. Experiment order & compute
0. **Slice 1, Gate G-M** (3.2 kHz, E1 only): 9 runs, ~20–40 GPU-min, plus CPU analysis. **Read G-M before anything else.**
1. **P1-A:** E0, E1-noRMS (18 more runs) at 3.2 kHz.
2. **Slice 2, IIS3DWB arm:**
   - fix the two Step-1/2 bugs (§0);
   - build PU at 13.333 kHz with Step 2b DSP;
   - E1 at 13.333 kHz (9 runs);
   - **re-run G-M on this arm**.
3. **P1-B:** C1, C2 (3.2k), **C-W** + C-W-burst (13.333k), C3 ablation; then C4 (inference only).
4. **P1-C:** OOD-dev, INT8 PTQ-sim, split-CP, CRC-CV, per-bearing risk (CPU, on saved logits/models).
5. **Gates.** If triggered: **P1-D** artificial damage; **P1-E** MixStyle / GRL / Gatekeeper.
6. **Val readout:** final E1 + C-best trained on all 9 bearings, 3 seeds.
7. **Phase 1b (UORED, §10)** starts after step 2's G-M re-run. It can run in parallel with steps 3–5.

Core estimate: ~90 runs, ~5–6 GPU-hours (excluding UORED).

## 6. Implementation Slice 1: Fast Sanity Check (build this first)

**Goal:** produce the Gate G-M verdict on the existing 3.2 kHz data with the smallest possible code surface. Do not build anything for 13.333 kHz, Cloud models or UORED in this slice.

**Files (exactly these, plus one config block):**
| File | Contents for Slice 1 |
|---|---|
| `ml/configs/experiment.yaml` | `phase1:` block only: frozen `folds` (fold → bearing list, filled after the first assert-passing run), `seeds: [0,1,2]`, the E1 recipe constants, `ood_dev: [KB23]`, `ood_test: [KB24, KB27]`, `cost_matrix`. No edits to `dataset`/`dsp`/`splits`. |
| `ml/src/models/data.py` | `load_split(name)` raises on `"test"` and drops OOD-test bearings. Meta-format inspection + per-file contiguity/overlap asserts (§1 Q4.4). Bearing/file-key parsing. Fold builder + assert (1 bearing/class/fold). In-fold z-scoring of `log(vib_rms)` from `F_raw`. Per-file `[::2]` OOF subsampling. `S` augmentations. `--smoke` synthetic generator with realistic `meta` strings. |
| `ml/src/models/edge.py` | `EdgeSpecCNN` (E1) only. E0 and noRMS come later as flags. |
| `ml/src/models/train_cv.py` | CLI: `--model E1 --fold {0,1,2} --seed {0,1,2} [--smoke] [--all]`. Fixed recipe from §3, last-epoch checkpoint. Writes `runs/E1_f{k}_s{s}/oof_logits.npz` (logits, penultimate, y, meta, bearing, file_key, fold, seed) and `runs/E1_f{k}_s{s}.log`. Prints a one-line summary per run. |
| `ml/src/models/eval_machine_shift.py` | Reads the 9 OOF files and computes the §4.4 / G-M statistics with cross-fitting by fold (same seed). Prints the per-bearing table and the pre-registered verdict. Writes `runs/gate_gm.csv`. |
| `ml/tests/test_edge_ops.py` | Allow-list walk; params < 30K; forward shape (B,2,128)+(B,1) → (B,3); `load_split("test")` raises. |

**Gate G-M statistics (per held-out bearing b; computed per seed, then median over seeds):**
1. Window accuracy acc_b.
2. Margin-based error-detection AUROC *within* b, err_AUROC_b. Report NA if b has fewer than 10 errors or fewer than 10 correct windows.
3. Confident-wrong share cw_b: the share of b's errors whose margin exceeds the 80th percentile of margins pooled over folds ≠ k.
4. LAC coverage cov_b at α = 0.10, with q̂ from folds ≠ k.
5. Realized non-deferred error R_b at a 20% budget (0/1 loss), with the margin threshold from folds ≠ k, shown next to the pooled cross-fit target.

**Pre-registered verdict:**
- **CONFIRMED:** ≥ 2 of 9 bearings have cov_b < 0.80 **or** err_AUROC_b < 0.60. → Proceed with the machine-level thesis as written.
- **NULL:** all 9 bearings have |cov_b − 0.90| ≤ 0.05 **and** err_AUROC_b ≥ 0.60 (or NA). → The machine-level failure isn't present at 3.2 kHz. Re-test G-M on the 13.333 kHz arm and on UORED before any reframing; if it's NULL there too, pivot to Option A+C (systems-first framing).
- **INCONCLUSIVE:** anything else. → Proceed, and treat the 13.333 kHz and UORED G-M re-runs as decisive.

**Slice 1 acceptance:**
- **Laptop:** `pytest ml/tests/test_edge_ops.py` passes. `python -m ml.src.models.train_cv --model E1 --fold 0 --seed 0 --smoke` runs end-to-end on synthetic data, including the ordering asserts and the test guard. `eval_machine_shift.py --smoke` prints a table.
- **Windows:** 9 real runs; `eval_machine_shift.py` prints the per-bearing table and the verdict. Quote the observed per-fold MF1, worst-class recall and the G-M table verbatim from the logs.

---

## 7. Go / Pivot gates (pre-registered; OOF only; independent units = folds/bearings)
Each gate also requires its bearing-bootstrap 95% CI to be reported. Where stated, it must also clear a threshold.

| Gate | Criterion | Pass → | Fail → |
|---|---|---|---|
| **G-M Machine shift** | §6 verdict | CONFIRMED → thesis as written | NULL → re-test at 13.333k + UORED, then A+C pivot |
| **G0 Edge viable** | E1 or E1-noRMS pooled OOF MF1 ≥ 0.60 and seed-mean worst-class recall ≥ 0.35; report the CI | continue | rework the Edge before Cloud conclusions |
| **G1 Gap** | Best non-burst Cloud: mean ΔMF1 over the **3 folds** ≥ **+0.08**, Δ > 0 in **3/3 folds**, **and** bearing-bootstrap CI lower bound > 0 | Go | 0.04–0.08 → P1-D/P1-E, then re-test; < 0.04 on both arms → P-1 |
| **G2 Deferral value** | hybrid MF1@20% ≥ E1 + 0.04 (CI lower bound > 0); CRR@20% ≥ 0.50; HR@20% ≤ 0.10; pooled Edge error-AUROC ≥ 0.70; margin rule ≥ entropy rule | Go to Step 3.3 (Gatekeeper/KD/QAT) | P-2 |
| **G2-A Abstention value (P-1; replaces G2, 2026-12-04)** | see "G2-A" below | Success → UORED guarantee; Partial → UORED decisive | Failure / Not met → P-2, tested once |
| **G3 OOD (soft)** | best Edge score KB23 AUROC ≥ 0.75 and Silent Miss Rate ≤ 5%, with CIs | OOD gate stays in scope | AUROC < 0.65 → report as a negative result; safety rests on Silent Miss Rate, the cost matrix and UORED open-set |

**G2-A (pre-registered 2026-12-04; replaces G2 under P-1, where no Cloud answers the deferred window).**
- An abstained window goes to inspection with loss 0; inspection cost is the budget b. Selective risk R(b) = loss averaged over **all** windows (abstained = 0). Random baseline R_rand(b) = (1 − b)·R(0); its CI includes one Monte Carlo random-abstention draw per bootstrap resample.
- Score and thresholds as in §4.4 (higher r = more uncertain; abstain iff r ≥ θ; cross-fit from folds ≠ k, same seed). Margin rule unless stated; bearing-bootstrap CIs (stratified by class, 2000 resamples, seeds averaged inside each resample).
- **Conditions:**
  - **A:** pooled error-detection AUROC of r ≥ 0.70.
  - **B:** Δ20 = R_rand − R_rule at b = 20% (0/1, pooled) ≥ 0.05, **and** CI lower bound > 0.
  - **C:** AURC(rule) ≤ AURC(entropy).
  - **D:** CRC-CV at α = 0.20 (cost loss) is `usable` (not DEGENERATE, pooled abstention ≤ 50%) and realized held-out R_b ≤ 0.20 on ≥ 7/9 bearings.
  - **F (failure trigger):** pooled AUROC < 0.60, or the Δ20 CI lower bound ≤ 0.
- **Outcomes** (exhaustive, mutually exclusive, evaluated top to bottom; no threshold relaxed):

| Outcome | Condition | Route |
|---|---|---|
| Failure | F | P-2 |
| Success | ¬F ∧ A ∧ B ∧ C ∧ D | P-1 thesis; UORED guarantee |
| Partial | ¬F ∧ A ∧ B ∧ C ∧ ¬D | "Routing works on average; a machine-level guarantee on 9 PU machines is too costly"; UORED decisive |
| Not met | ¬F ∧ ¬(A ∧ B ∧ C) | P-2 directly (as for a failed G2); no Gatekeeper step |

- **P-2 score, fixed before any OOD/KB23 result:** r_P2 = min over classes of the class-conditional Mahalanobis distance² of the penultimate features (256-d), with a tied Ledoit-Wolf covariance fit on fold-training windows only. It is the only §4.6 score that is not a function of the softmax. KB23 results never choose or change it.
- **Terminal rule:** P-2 is tested **once** (G2-A re-evaluated with r = r_P2, same conditions and table), and only if the primary outcome is Failure or Not met. If it is not Success or Partial, a negative result is written in §12 and the work stops. No further scores, thresholds or levers without the user's approval.
- **Already known before this pre-registration (B is not blind):**
  - `runs/slice3_cw/gate_g1_deferral.csv` (exact-count margin ranking, b = 0.20): Edge accuracy 0.6893, deferral precision 0.5173, so Δ20 = 0.20·(0.5173 − 0.3107) = **0.0413**; per seed from `runs/v2/` 0.0387 / 0.0399 / 0.0453. This is below 0.05, which is kept. **B was expected to fail, and the likely outcome (Not met or Failure) was known before running.** At b = 10 / 30%: Δ ≈ 0.022 / 0.054.
  - `runs/v2/gate_gm_E1-noRMS.csv`: per-bearing error-AUROC (K001 0.890, K002 0.938, KA04 0.983, KI04 0.414, KI14 0.521, KI16 0.413; others NA), per-bearing 0/1 R_b at 20% (KA15 0.856, KI16 0.459, KI04 0.298, KI14 0.213, others ≤ 0.035), abstention rates, LAC α = 0.10 coverage (KA15 0.000, KI14 0.865). The per-bearing prediction mix (KA15 90.5% IR / 9.5% H; KI14 33.5% H; KI04 10.3% H) was read during planning.
  - Not visible before running: pooled error-AUROC, AURC (C), CRC (D), cost-weighted R_b, calibration, OOD and PTQ numbers.
- **Pre-stated expectations:** KA15 and KI04/KI16 exceed any window-calibrated target; window-level LAC under-covers KA15; cost-weighted CRC under-prioritizes KA15 (90.5% of its windows are OR→IR at normalized cost 0.2, so Rcost ≈ 0.28 while R01 ≈ 1.00).

**Pivots**
- **P-1:** gap < 0.04 on both sensor arms. Reframe as calibrated selective prediction with machine-level risk control, with the Cloud as a KD teacher. The CRC thesis survives with "defer = abstain / request inspection".
- **P-2:** the gap exists but isn't routable. Use drift/OOD-based deferral, or Cloud-side per-bearing AdaBN (transductive; not on the Edge, where BN is folded into the INT8 graph).
- **P-3:** Healthy is the binding limit. Merge val into 4-fold CV.

## 8. Implementation file map (full Phase 1; Slice 1 subset in §6)
- `ml/configs/experiment.yaml`: `phase1:` block (folds, seeds, recipe, gates, cost matrix, OOD-dev/test lists, sensor arms).
- `ml/src/models/data.py`: as in §6, plus burst indexing, raw augmentations, class/bearing-aware sampler, and an arm switch (3.2k / 13.333k).
- `ml/src/models/edge.py`: E0/E1/E1-noRMS, within-class MixStyle, Gatekeeper loss.
- `ml/src/models/cloud.py`: C1, C2, C-W (+ burst), C3, class-conditional GRL head.
- `ml/src/models/train_cv.py` (`--model --fold --seed [--arm] [--smoke]`).
- `ml/src/models/eval_machine_shift.py` (G-M, per-bearing risk, split-CP, CRC-CV).
- `ml/src/models/eval_phase1.py` (gap, deferral curves, CRR/HR, OOD-dev, PTQ-sim, bootstrap CIs, gate table). Slice 3A implements the G1 part: Edge V2 vs C-W / C-W-B5 / burst controls, plus Edge-margin deferral at 10/20/30%. Outputs go to `runs/slice3_cw/gate_g1*.csv`.
- `ml/tests/test_cloud.py`: Edge↔Cloud OOF alignment, in-file bursts, test/OOD-test guards, Cloud gain invariance.
- Slice 2 only:
  - `ml/src/data/build_paderborn.py` (list-split fix, `--fs-target`);
  - `ml/src/dsp/features.py` (OOD-hash fix; `--profile v2 --extend val ood_combined` adds V2 val/OOD-dev features with the cfg_hash unchanged; KB24/KB27 rows are never extracted);
  - Step 2b DSP for the IIS3DWB arm (fresh `cfg_hash`; the frozen 3.2 kHz artifacts are never overwritten).
- `ml/tests/test_edge_ops.py`: allow-list, < 30K params, forward shapes, test guard.

## 9. Verification
- **Laptop:** `pytest ml/tests/test_edge_ops.py`; `train_cv.py --smoke` on synthetic tensors with synthetic meta covering fold, burst, ordering-assert and guard paths. Assert that `load_split("test")` raises.
- **Windows:**
  - Slice 1 → `eval_machine_shift.py` prints the G-M table and verdict.
  - P1-A/B → `eval_phase1.py` prints the gate table.
  - Report observed per-fold MF1, worst-class recall, CRR@20%, the 3 fold ΔMF1 values with their CI, per-bearing coverage and risk, and KB23 AUROC, all quoted from the logs.

---

## 10. Phase 1b: UORED-VAFCLS (second dataset)

**Source:** Sehri & Dumond, *Data in Brief* 2023 (PMC10331275); Mendeley `y2px5tg92h` v5.
- 20 bearings run from healthy to failure.
- Each bearing is recorded in **3 states**: healthy (0, files 1–5), developing (1, files 25–30) and faulty (2, files 45–50).
- Fault types: Inner I-1..5, Outer O-6..10, Ball B-11..15, Cage C-16..20.
- Sensors: PCB 623C01 accelerometer plus microphone, 42 kHz, 10 s per file, 1750 RPM.
- Naming: `{H|I|O|B|C}-{bearing}-{state}`.
- All facts above come from the paper and dataset page and are **re-verified against the downloaded files in step 1 below**.

**Why it matters for the thesis:**
- Healthy and faulty data come from the **same physical bearing**, which removes PU's class-nested-in-bearing confound.
- 20 healthy states vs PU's 6.
- Enough machines for **dedicated calibration bearings**, so CRC carries a real finite-sample guarantee.
- Ball/cage give a clean open set.
- The "developing" state is a natural incipient-fault regime.

**Pre-modeling checks (must pass and be logged before any model is trained on UORED):**
1. **Inventory:** list every file. Confirm 20 bearings × 3 states, the naming convention, sampling rate (42 kHz), length (420,000 samples) and column order (accelerometer, acoustic, speed, load, temperature).
2. **Bearing-model confound (NSK 6203ZZ vs FAFNIR 203KD):** the paper says the first 5 tests used NSK and the next 15 used FAFNIR. Determine which bearing IDs are NSK.
   - **If NSK = I-1..I-5, the inner-race class is perfectly confounded with bearing model.**
   - Mitigation: report Inner results with the confound stated. Add a "healthy-vs-fault within FAFNIR only" sub-analysis. Run a bearing-model linear probe on penultimate features. Never claim Inner-vs-Outer generalization on UORED without this caveat.
3. **No-load ball faults:** ball-fault data was recorded without the 400 N load. Check it from the load column. Ball is used only as **OOD**, and the OOD AUROC is also reported against load-matched ID windows where possible. State that load is a confound for ball OOD.
4. **Early/late file ordering (time confound):** healthy = early files and faulty = late files from the same run, so temperature and run-in drift co-vary with label. Check the temperature and speed columns per state.
   - Add a control: a classifier trained on **temperature/speed/load columns only** must score near chance on healthy-vs-fault (pre-registered: bearing-level AUROC ≤ 0.65).
   - If it scores higher, the state label is partly predictable from drift, which is reported as a limitation.
   - The vibration models never receive these columns.
5. **Locked machine roles (pre-registered before any modeling).**
   - **Definition:** a machine's **ID windows** are its state 0 (Healthy) plus, for I/O bearings only, its state 2 (fault). Ball/cage bearings contribute Healthy ID windows from state 0. Their states 1–2 are **OOD**.
   - **Roles:**
     - **Test (locked, read once at the end):** I-1, O-6, B-11, C-16. All states. B-11/C-16 states 1–2 = **OOD-test**.
     - **Calibration (dedicated CRC machines, n = 6):** I-2, O-7, B-12, B-13, C-17, C-18. Faulty states of B-12/B-13/C-17/C-18 = **OOD-dev**.
     - **Train:** I-3, I-4, I-5, O-8, O-9, O-10 (all ID windows), plus B-14, B-15, C-19, C-20 (state 0 only; their states 1–2 unused). That gives 10 healthy machines and 3 per fault class.
   - **Trade-off, stated:**
     - CRC slack is 1/(n+1) ≈ 0.14 with n = 6, so α ≥ 0.15 is the meaningful range.
     - Moving fault bearings from train to calibration would tighten the bound but starve training.
     - CRC's exchangeability assumption needs each role's machine-type mix to be representative. Calibration and test both mix I/O/B/C, so it is assumed approximately and stated as a limitation.
   - If check 2 changes the assignment rationale, re-assign **before** modeling and log the change with a reason. Test machines are never loaded until the final readout, with the same rules as PU `test`.
6. **Task mapping:**
   - ID classes = Healthy (state 0), Inner (state 2), Outer (state 2). The **developing** state (1) is a separate stress set, scored but not used for training in the base run.
   - Ball/Cage = OOD.
   - Resample with `resample_poly(up=20, down=63)` → 13.333 kHz, win 4096, Step 2b DSP. The 3.2 kHz arm (`up=8, down=105`) is optional.
7. **Cross-dataset machine shift:** run the PU-trained Edge on UORED calibration bearings only. Report the deferral/flag rate and the Silent Miss Rate. The expected correct behavior is near-total deferral. Not optimized.

---

## 11. Literature basis

Status column: **V** = verified this session from the paper text; **A** = abstract or search snippet only; **U** = unverified, re-check before citing.

| Source | Key result | Implication | Status |
|---|---|---|---|
| Ammon, *IJPHM* 2026, doi 10.36001/IJPHM.2026.v17i2.5264, "Generalizing Bearing Fault Diagnosis to Physically Unseen Bearings" | Strict 32-fold LOBO on **all 32 PU bearings (incl. artificial), 4-class**, bearing-level Macro-F1 after majority vote: classical ML 77.82, deep No-GRL 77.75, class-conditional GRL 79.85; one bearing flipped, McNemar p = 1.000; bearing-ID probe 99.22% → 86.27% | Source of the "77.75 / 79.85" numbers. Bearing-level metric, not comparable to window MF1. GRL prior is low. | V |
| Vieira et al., arXiv 2509.22267 (v3, Mar 2026) | CWRU, PU (real damage only), UORED. PU as **multi-label, Macro-AUROC**, 4:2 / 3:2 bearing-wise splits × 100; best ≈ 79.6 ± 13.1 (WDCNN on envelope spectrum); unique training bearings decisive; large artificial→real shift | Bearing-split variance is huge → bootstrap CIs. Supports envelope input and the low P1-D prior. | V (metric, protocol); A (exact numbers came from a summary of the results section) |
| Knap et al., PHME "Leakage-Safe, Reproducible Benchmarking for Vibration-Based Fault Diagnosis" | Recording-level leakage-safe cross-domain benchmark (CWRU, PU) | Related protocol work | A |
| Behera et al., arXiv 2407.11061 (Hierarchical Inference on MCUs) | ESP32 DevKit-C, Arduino Nano, Coral Micro; power-analyzer energy; LR decision module; images only | MCU offloading with measured energy is prior art. Our delta: machine shift, guarantees, PdM. | V (partly from a summary) |
| Chattopadhyay et al., arXiv 2508.08985 | Online HI learning, O(log T) regret | Related online-deferral theory | A |
| Rabanser et al., "Gatekeeper", arXiv 2502.19335 (NeurIPS 2025) | Deferral-aware small-model confidence tuning for cascades | Basis for the P1-E Gatekeeper lever. No guarantee, no shift. | A |
| Huang, Park, Paoletti, Simeone, arXiv 2510.17543 | Conformal Alignment for edge-cloud cascades; FDR guarantee under exchangeability; no MCU, no shift | Closest guarantee prior. Our delta: machine-exchangeable units, INT8, MCU. | V (partly from a summary) |
| TCUQ, arXiv 2508.12905 | Streaming conformal-style abstention on STM32 MCUs; no formal guarantee; no vibration data | Closest MCU-conformal prior | V (partly from a summary) |
| Dunn, Wasserman, Ramdas, *JASA* 118(544), 2023 (arXiv 1809.07441) | Conformal prediction with two-layer hierarchical (grouped) data | Theoretical basis for treating machines as exchangeable units | A |
| Angelopoulos et al., "Conformal Risk Control", ICLR 2024 | Bound on expected monotone loss | CRC threshold rule in §4.4 | U (from memory; re-check) |
| Bouguerra et al., arXiv 2509.21173 (ICML 2026, PMLR v306) | Quantization improves calibration for underconfident models and hurts it for overconfident ones; OOD can improve while calibration worsens | Calibrate on INT8 logits; report INT8 OOD separately | A |
| Kuang & Wong, arXiv 2309.13866 | Quantization degrades calibration; TS partly helps | Fit T / thresholds on INT8 logits | A |
| Kumar et al., *Appl. Sci.* 16(11):5287 (2026) | ESP32-S3 edge-first PdM with confidence-based cloud fallback; abstract: "97.3% of cloud accuracy gain at 92% of cloud latency budget" | Closest application prior. **Datasets, calibration and evaluation protocol not verified (full text not read). Don't claim deltas until it has been read.** | A |
| Research Square rs-8826286 (preprint) | ESP32 entropy-based offloading, 96.8% at 12% offload | Entropy deferral baseline | A |
| Sehri & Dumond, *Data in Brief* 2023 (UORED-VAFCLS) | 20 bearings × {healthy, developing, faulty}, 42 kHz | Phase 1b dataset | V (from the paper page) |
| Bearing open-set OSR (PMC12115238, *Sensors* 2025) | Open-set recognition on CWRU, XJTU-SY, PU | Q3 prior | A |
| arXiv 2508.01208 | Conformal prediction sets with significance tests for cross-domain fault diagnosis | Related CP-in-FD work | A |
| PoliTo thesis (PU) | Pooled CV 0.998 → LOBO 0.57 Macro-F1 | External floor, **unverified source** | U |
| FAR-Net, arXiv 2502.00545 | Fourier augmentation + metric learning for unseen conditions | Supports frequency-domain augmentation | U |
| arXiv 2602.01459 | Reported as "calibration and OOD can move oppositely after quantization" | **Unverified.** Use Bouguerra et al. instead until it has been read. | U |
| ~~arXiv 2604.26857~~ | Not a calibration-under-INT8 study. It is YOLOv8 knowledge distillation for automotive pedestrian detection (TensorRT PTQ). | **Do not cite** for INT8 calibration. | V |

---

## 12. Results log (OOF; 3 bearing-disjoint folds × 3 seeds; quoted from `runs/`)

MF1 = pooled window Macro-F1, mean ± std over seeds. "ens" = seed-mean logits, with a bearing-bootstrap 95% CI (§4.1). "worst" = pooled worst-class recall (seed mean). Fold order: f0 {K001, KA04, KI16}, f1 {K002, KA16, KI04}, f2 {K003, KA15, KI14}.

### Slice 1: 3.2 kHz ADXL345 arm (frozen `cdc1e23be589`, `runs/slice1/`)
| Model | MF1 | worst | fold MF1 f0/f1/f2 | ens [95% CI] |
|---|---|---|---|---|
| E1 | 0.531 ± 0.014 | 0.302 | 0.840 / 0.334 / 0.291 | 0.528 [0.295, 0.728] |
| E1-noRMS | 0.551 ± 0.014 | 0.341 | 0.900 / 0.329 / 0.282 | 0.552 [0.287, 0.786] |
| E0 (reference) | 0.570 ± 0.024 | 0.386 | 0.961 / 0.310 / 0.281 | 0.577 [0.286, 0.841] |

- **G-M: CONFIRMED. G0: FAIL.**
- Per-bearing accuracy (E1-noRMS): K002 0.24 (Healthy → fault false alarms), KA15 0.00, KI04 0.10, KI14 0.20.

### Slice 2 / 2b: 13.333 kHz IIS3DWB arm (E1-noRMS; `runs/slice2_13k3/`, `runs/v1..v3/`)
| Build | cfg_hash | MF1 | worst | fold MF1 f0/f1/f2 | ens [95% CI] | G0 | G-M |
|---|---|---|---|---|---|---|---|
| `13k3`: kurtogram band [500, 1500] Hz (bandwidth-only control) | `331f6af89d9b` | 0.657 ± 0.019 | 0.461 | 0.715 / 0.652 / 0.464 | 0.669 [0.422, 0.837] | meets | CONFIRMED |
| `V1`: 3.2 kHz + gain-invariant log only | `ea58f362469e` | 0.491 ± 0.019 | 0.197 | 0.768 / 0.300 / 0.275 | 0.489 [0.266, 0.680] | below | CONFIRMED |
| **`V2`: 13.333 kHz, CPW envelope, gain-invariant log (LOCKED)** | **`bde0c8c792c9`** | **0.679 ± 0.026** | **0.450** | 0.734 / 0.725 / 0.447 | 0.684 [0.431, 0.840] | meets | CONFIRMED |
| `V3`: V2 + shaft-order envelope axis (needs VFD RPM) | `92e4640166dc` | 0.687 ± 0.016 | 0.516 | 0.735 / 0.707 / 0.484 | 0.702 [0.452, 0.869] | meets | CONFIRMED |

Per-bearing window accuracy:
| Build | K001 | K002 | K003 | KA04 | KA15 | KA16 | KI04 | KI14 | KI16 |
|---|---|---|---|---|---|---|---|---|---|
| 3.2k E1-noRMS | 0.999 | 0.238 | 0.992 | 0.999 | 0.000 | 0.834 | 0.100 | 0.203 | 0.745 |
| `13k3` | 0.897 | 0.802 | 1.000 | 1.000 | 0.000 | 0.926 | 0.360 | 0.732 | 0.328 |
| **`V2`** | 0.905 | **0.945** | 1.000 | 1.000 | 0.000 | 0.997 | 0.371 | 0.685 | 0.374 |
| `V3` | 0.986 | 0.797 | 1.000 | 0.994 | 0.000 | 0.918 | 0.366 | 0.785 | 0.378 |

**Decision (2026-12-04): lock `V2` as the primary Edge representation.**
- It is accelerometer-only and needs no RPM input.
- There is no kurtogram leak. The `13k3` band was selected on all 9 training bearings, i.e. including each fold's held-out bearings; the fold-0 diagnostic would have picked [4250, 5250] Hz.
- It has the cleanest Healthy recall (K002 0.945).
- `V3` is within seed noise (+0.008 MF1) and is kept as the speed-aware ablation. `13k3` is kept as the bandwidth-only control. `V1` is rejected.
- **Selection among V1–V3 was made on OOF and is logged as selection-biased in `runs/hp_ledger.csv`.**
- **Persistent Edge blind spots on every arm:**
  - KA15 is at 0.000: fold 2 Outer recall is 0, which is the whole fold-2 deficit.
  - KI04 and KI16 are at about 0.37 (Inner recall).
- **Shortcut diagnostics (V2):** amplitude-only LogReg MF1 0.222, with 0.466 agreement.
- V2 val/OOD-dev features (`features_{val,ood_combined}.npz`) were added for later readouts without changing the cfg_hash. Nothing in them has been read.

### Slice 3A: Cloud `C-W` + Gate G1 (`runs/slice3_cw/`, `runs/eval_slice3_g1.log`)
- **Alignment:** Edge V2 and Cloud match row by row on 9369 OOF windows (fold sizes 3126 / 3122 / 3121), asserted for 2 Cloud models × 9 runs.
- **Burst windows:** CW-B5's saved `burst_rows` equal the causal in-file rule used for the burst controls.

| Arm | f0 | f1 | f2 | MF1 | ens [95% CI] | bearing MF1 [CI] | worst |
|---|---|---|---|---|---|---|---|
| Edge V2 (E1-noRMS) | 0.734 | 0.725 | 0.447 | 0.679 ± 0.026 | 0.684 [0.431, 0.840] | 0.657 [0.429, 0.886] | 0.450 |
| **C-W** (single window) | 0.821 | 0.539 | 0.474 | 0.665 ± 0.017 | 0.664 [0.414, 0.854] | 0.778 [0.500, 1.000] | 0.513 |
| Edge-burst5 (logit avg, control) | 0.740 | 0.677 | 0.472 | 0.683 ± 0.017 | 0.680 [0.443, 0.859] | 0.657 [0.429, 0.886] | 0.423 |
| C-W burst5 logit avg (C4) | 0.866 | 0.462 | 0.475 | 0.663 ± 0.018 | 0.665 [0.404, 0.867] | 0.778 [0.500, 1.000] | 0.482 |
| C-W-B5 (trained burst) | 0.879 | 0.674 | 0.468 | 0.724 ± 0.023 | 0.731 [0.446, 0.903] | 0.778 [0.500, 1.000] | 0.592 |

Per-bearing accuracy (mean over seeds):
| Arm | K001 | K002 | K003 | KA04 | KA15 | KA16 | KI04 | KI14 | KI16 |
|---|---|---|---|---|---|---|---|---|---|
| Edge V2 | 0.912 | 0.954 | 1.000 | 0.997 | 0.000 | 0.993 | 0.327 | 0.665 | 0.358 |
| C-W | 0.892 | 0.571 | 1.000 | 0.997 | 0.000 | 1.000 | 0.188 | 0.757 | 0.593 |
| C-W-B5 | 0.899 | 0.868 | 1.000 | 0.997 | 0.000 | 1.000 | 0.304 | 0.750 | 0.746 |

**Gate G1: NO-GO.**
- C-W − Edge V2, fold ΔMF1: +0.087 / −0.185 / +0.027. Mean −0.024. Paired bearing-bootstrap 95% CI [−0.119, +0.067]. None of the 3 criteria is met.
- Under the §7 routing, this is the < 0.04 band on the 13.333 kHz arm, which makes it a P-1 candidate. P-1 formally needs < 0.04 on both arms, and the 3.2 kHz C1/C2 have not been run.
- Secondary result, not eligible for G1 because it is a burst model: C-W-B5 − Edge-burst5 = +0.140 / −0.003 / −0.004, mean +0.044, CI [−0.015, +0.128].

Edge-margin deferral (pooled OOF windows, mean over seeds; Edge accuracy alone 0.689):
| Cloud on deferral | hybrid acc @10 / 20 / 30% | hybrid MF1 @20% | CRR@20% | HR@20% | oracle acc (budget ≥ 20%) |
|---|---|---|---|---|---|
| C-W | 0.690 / 0.689 / 0.683 | 0.682 | 0.345 | 0.369 | 0.752 |
| C-W-B5 | 0.702 / 0.712 / 0.718 | 0.703 | 0.457 | 0.253 | 0.782 |

Deferral precision P(Edge wrong | deferred) at 20% is 0.517.

**Diagnosis:**
1. **KA15 = 0.000 for every Edge and Cloud arm.** Fold 2's Outer recall is 0 everywhere. This is a shared blind spot that neither bandwidth nor capacity fixes.
2. **Single-window C-W trades bearings instead of adding information:**
   - gains: KI16 +0.24, KI14 +0.09;
   - losses: K002 Healthy 0.954 → 0.571 (the Healthy false alarms that V2's CPW had removed come back through the raw/STFT branches) and KI04 0.327 → 0.188.
3. **Memorization:**
   - train accuracy is 1.000 in every run, with a train-OOF gap of 0.10–0.42;
   - the within-class bearing-ID probe on penultimate features is 0.96–0.98 (C-W) and 0.97–1.00 (C-W-B5).
   - This is consistent with 6 training bearings per fold being the binding limit (§1 Q2).
4. **No amplitude shortcut:** the gain is removed by construction, and agreement with the amplitude-only baseline is 0.29–0.58, comparable to the Edge's 0.42–0.54.
5. **The burst is where the Cloud adds value:**
   - the trained-burst C-W-B5 is the best arm (KI16 0.746, K002 0.868);
   - it is the only Cloud that lifts the hybrid: +0.023 accuracy at 20%, HR 0.25;
   - its oracle ceiling is just 0.782, i.e. only about 9% of windows are Edge-wrong and Cloud-right.
- **Note:** CW-B5's seed variance on fold 1 is large (MF1 0.688 / 0.792 / 0.542).

### Slice 3B: Cloud C1 / C2 on the frozen 3.2 kHz arm + Gate G1 (`runs/slice3_3k2/`, `runs/eval_slice3_3k2_g1.log`)
- **Alignment:** row by row with the existing Slice 1 Edge runs (E1-noRMS and E1) on 8656 OOF windows (fold sizes 2889 / 2884 / 2883).
- **13k check:** the 13.333 kHz G1 readout re-run after the refactor (`runs/eval_slice3_g1_recheck.log`) is unchanged. A saved CW checkpoint re-inferred through the refactored model gives max |Δlogit| = 0.0.

| Arm | f0 | f1 | f2 | MF1 | ens [95% CI] | worst | amp agree | bearing probe |
|---|---|---|---|---|---|---|---|---|
| Edge 3.2k E1-noRMS (comparator) | 0.900 | 0.329 | 0.283 | 0.551 ± 0.014 | 0.552 [0.287, 0.786] | 0.341 | n/a | n/a |
| Edge 3.2k E1 (matched input) | 0.840 | 0.334 | 0.291 | 0.531 ± 0.014 | 0.528 [0.295, 0.728] | 0.302 | n/a | n/a |
| C1 (262K) | 0.827 | 0.345 | 0.272 | 0.529 ± 0.041 | 0.520 [0.281, 0.728] | 0.282 | 0.722 | 0.970 |
| C2 (671K) | 0.944 | 0.310 | 0.235 | 0.552 ± 0.036 | 0.566 [0.263, 0.855] | 0.326 | 0.712 | 0.971 |
| Edge-burst5 (control) | 0.956 | 0.277 | 0.281 | 0.557 ± 0.013 | 0.568 [0.282, 0.827] | 0.363 | – | – |
| C2 burst5 logit avg (C4) | 0.963 | 0.305 | 0.227 | 0.558 ± 0.033 | 0.571 [0.251, 0.877] | 0.327 | – | – |

Per-bearing accuracy:
| Arm | K001 | K002 | K003 | KA04 | KA15 | KA16 | KI04 | KI14 | KI16 |
|---|---|---|---|---|---|---|---|---|---|
| Edge 3.2k E1-noRMS | 0.999 | 0.233 | 0.992 | 0.999 | 0.000 | 0.833 | 0.098 | 0.210 | 0.711 |
| C1 | 0.998 | 0.227 | 0.999 | 0.996 | 0.002 | 0.876 | 0.120 | 0.173 | 0.551 |
| C2 | 1.000 | 0.225 | 1.000 | 0.998 | 0.000 | 0.911 | 0.040 | 0.091 | 0.841 |

All four bearing-level MF1 values are 0.548 [0.179, 0.886].

**Gate G1 (3.2 kHz): NO-GO.**
- C1 − E1-noRMS: −0.072 / +0.016 / −0.010, mean −0.022, CI [−0.065, +0.001].
- C2 − E1-noRMS (best, selection-biased): +0.045 / −0.020 / −0.048, mean −0.008, CI [−0.057, +0.068]. None of the 3 criteria is met.
- Matched input, C2 − E1: mean +0.008, CI [−0.065, +0.125].
- Fair burst gap, C2-C4 − Edge-burst5: mean −0.007.
- **Cross-arm, unpaired:** the best 3.2k Cloud (C2, 0.552) is well below the 13.333 kHz V2 Edge (0.679).
- **Deferral (Edge accuracy 0.564):** hybrid accuracy with C2 @10/20/30% is 0.565 / 0.567 / 0.568. CRR@20% 0.193, HR@20% 0.386, oracle 0.602.

**P-1 condition: MET.** The gap is < 0.04 on both arms: 13.333 kHz mean −0.024, 3.2 kHz mean −0.008. Per the pre-registered decision table (Slice 3B plan, row 1), the next phase is **P-1**: calibrated selective prediction with machine-level risk control (defer = abstain / request inspection) on V2 Edge logits, starting with P1-C (split-CP, CRC-CV, per-bearing risk, INT8 PTQ-sim, KB23 OOD).

**Diagnosis:**
1. Capacity (C1) and representation (C2) give **no consistent fold-level gain**: every G1 criterion fails on both arms. Some shared failures persist for Edge and Cloud: KA15 0.00 everywhere; K002 ≈ 0.23 and KI04 ≤ 0.12 on the 3.2 kHz arm.
2. The 3.2 kHz Clouds lean on amplitude: agreement with the amplitude-only LogReg is 0.71–0.72 (13.333 kHz CW: 0.45). The frozen `log1p` S and the rms scalar both carry level.
3. Bearing-ID probes are 0.97 and training accuracy is 1.000 everywhere: memorization of 6 training bearings per fold is the binding limit on both arms.
4. Larger models **did** move individual held-out bearings, in both directions. The gains on some bearings were offset by losses on others, often in a different fold (e.g. C-W: KI16 is fold 0, K002 and KI04 are fold 1):
   - C-W vs V2 Edge: KI16 +0.235, KI14 +0.092; K002 −0.383, KI04 −0.139.
   - CW-B5: KI16 +0.388, KI14 +0.085; K002 −0.086, KI04 −0.023.
   - 3.2k C2 vs E1-noRMS: KI16 +0.130, KA16 +0.078; KI04 −0.058, KI14 −0.119.

   The sensor/DSP change on the Edge (3.2k → V2) gave the largest net gain (pooled MF1 +0.128; K002 +0.721, KI14 +0.455, KI04 +0.229, KA16 +0.160). It was not free either: KI16 fell from 0.711 to 0.358. (Per-bearing seed means from `runs/eval_slice3_g1.log` and the table above.)

**KD teacher (P-1):** dropped as a headline component.
- C-W, C1 and C2 are not better than their students.
- In-fold teacher outputs are memorized (training accuracy 1.000), so soft labels would carry almost nothing.
- At most, one pre-registered burst-KD feasibility check (CW-B5 → V2 E1-noRMS, nested cross-fitted soft labels), adopted only if ΔMF1 ≥ +0.02 and worst-class recall does not drop.

### P1-C: abstain-and-inspect on the locked V2 Edge + Gate G2-A (`runs/p1c/`, `runs/eval_p1c.log`)
- **Setup:** E1-noRMS V2 OOF logits from `runs/v2/` (9 runs, cfg `bde0c8c792c9`), fold sizes 3126 / 3122 / 3121; KB23 1042 windows (OOD-dev only). CPU re-inference of the checkpoints vs saved GPU logits: max |Δ| 6.84e-03, argmax agreement ≥ 0.99968. Pre-registration: §4.4 CRC rules, §4.6 amendment, §7 G2-A (all dated 2026-12-04, written before this run). No training; test, `features_test`, KB24 and KB27 never opened.

Per held-out bearing (median over seeds; margin rule; b = 20%):
| Bearing | R01 b=0 | Rcost b=0 | R01 @20 | Rcost @20 | abst | miss | FA | OR↔IR | err-AUROC | LAC cov 0.05/0.10/0.20 |
|---|---|---|---|---|---|---|---|---|---|---|
| K001 | 0.095 | 0.010 | 0.035 | 0.003 | 0.153 | 0 | 0.095 | 0 | 0.890 | 1.000/1.000/0.993 |
| K002 | 0.055 | 0.005 | 0.004 | 0.000 | 0.164 | 0 | 0.055 | 0 | 0.938 | 1.000/1.000/1.000 |
| K003 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 1/1/1 |
| KA04 | 0 | 0 | 0 | 0 | 0.025 | 0 | 0 | 0 | 0.983 | 1/1/1 |
| KA15 | 1.000 | 0.259 | 0.856 | 0.197 | 0.144 | 0.074 | 0 | 0.926 | NA | 0.018/0.000/0.000 |
| KA16 | 0.003 | 0.001 | 0 | 0 | 0.037 | 0 | 0 | 0.003 | 0.940 | 1/1/1 |
| KI04 | 0.629 | 0.227 | 0.298 | 0.111 | 0.569 | 0.092 | 0 | 0.502 | 0.414 | 0.997/0.992/0.866 |
| KI14 | 0.315 | 0.315 | 0.212 | 0.212 | 0.340 | 0.315 | 0 | 0 | 0.521 | 0.953/0.865/0.726 |
| KI16 | 0.626 | 0.125 | 0.459 | 0.092 | 0.359 | 0 | 0 | 0.626 | 0.413 | 0.989/0.967/0.793 |

Pooled risk curves (selective 0/1 risk, abstained = 0; mean over seeds):
| Rule | 10% | 20% | 30% | 50% | AURC | error-AUROC |
|---|---|---|---|---|---|---|
| margin | 0.2563 | 0.2070 | 0.1634 | 0.0879 | 0.1567 | 0.7235 |
| entropy | 0.2595 | 0.2084 | 0.1660 | 0.0898 | 0.1589 | 0.7176 |
| TS-cost | 0.2657 | 0.2540 | 0.2493 | 0.1593 | 0.2795 | 0.5065 |
| random | 0.2796 | 0.2486 | 0.2175 | 0.1554 | – | – |
| P-2 Mahalanobis | 0.3033 | 0.2833 | 0.2552 | 0.1935 | 0.3990 | 0.3519 |

R(0) = 0.3107 (0/1), 0.1079 (cost). TS-cost under-abstains at 30–50% (realized 0.264 / 0.469), consistent with ties in its r (not investigated).

**CRC-CV (approximate, n = 6), margin rule:**
- α = 0.10: INFEASIBLE (floor 1/(n+1) = 0.143 > α), both losses.
- α = 0.20, cost loss: held-out abstention 0.1802, calibration abstention per fold [0.2758, 0.2357, 0.0], R_b ≤ α on 7/9, `usable`. Violations: **KA15 0.259, KI14 0.315** (both fold 2; calibrating on folds 0+1 needs no abstention, so θ̂ = +∞ for fold 2). α*(b): 0.1984 / 0.1846 / 0.1625 at b = 20 / 30 / 50%.
- α = 0.20, 0/1 loss: held-out abstention 0.5452, 8/9, `costly` (KA15 0.618). α*(b): 0.3202 / 0.2824 / 0.2145.
- Miss-cost sweep (cost CRC, α = 0.20): abstention 0.3391 / 0.1802 / 0.1078 and 7 / 7 / 8 bearings at miss cost 5 / 10 / 20.

**Gate G2-A (margin rule): Not met → P-2.**
- A: pooled error-AUROC 0.7235 CI [0.6023, 0.8458] ≥ 0.70: **pass**.
- B: Δ20 = +0.0416 CI [+0.0215, +0.0638] (realized abstention 0.2029): CI > 0 but **< 0.05: fail**. As recorded in §7 before running (≈ 0.041), it was expected to fail.
- C: AURC 0.1567 ≤ entropy 0.1589: pass (diff −0.0022 CI [−0.0046, +0.0001]).
- D: cost CRC α = 0.20 `usable` (0.1802), 7/9 bearings: pass.
- F: false.

**P-2 re-test (fixed score, run once): Failure.** A: AUROC 0.3519 CI [0.2375, 0.5189]; B: Δ20 −0.0348 CI [−0.0757, +0.0030]; C: AURC 0.3990 vs 0.1589; D: pass (0.2834, 7/9); F: true. The feature-space distance is anti-informative about Edge errors (it abstains on K001 0.759 and K003 0.570, which the Edge gets right, and on KA15 0.022 and KI04 0.004, which it gets wrong).

**Terminal rule fired: negative result. Work stops here; no further scores, thresholds or levers without approval.**

**Calibration (pooled OOF):** cross-fit T = 4.98 / 5.07 / 2.37 (the Edge is strongly over-confident). ECE 0.2247 → 0.1147, NLL 1.4693 → 0.9106, Brier 0.5224 → 0.4777.

**KB23 OOD (mean over 9 runs; τ = ID 95% quantile from folds ≠ k):** predictions H/OR/IR 0.000 / 0.467 / 0.533, Silent Miss Rate @20% 0.0000. AUROC / FPR@95TPR: MSP 0.6661 / 0.9146, entropy 0.6568 / 0.9652, energy 0.5818 / 0.9696, a(x) = p_OR·p_IR 0.8193 / 0.7827, Mahalanobis 0.4115 / 0.9994. G3 point criteria are met by a(x) (AUROC 0.8193, 9-run range [0.6954, 0.9825]; SMR 0). This is **not** a G3 pass: a(x) is selected on KB23 itself, and the required CI is not computable with one OOD bearing. SMR = 0 only because the Edge never predicts H on KB23.

**INT8 PTQ-sim (amended §4.6):** argmax agreement 0.9935; MF1 0.6785 → 0.6758 (Δ −0.0027); ECE(T=1) Δ +0.0014; T shift ≤ 0.005; KB23 AUROC Δ ≤ 0.0009 for every score. FP32-calibrated thresholds on INT8 logits: LAC α = 0.10 under-covered bearings 2/9 → 2/9; cost CRC α = 0.20 violations 2/9 → 2/9 (KI14 0.315 → 0.330). Quantization is not the binding issue.

**Reading:**
1. Margin abstention beats random (CI > 0) and passes A, C and D, but only by +0.042 at 20%, below the pre-registered +0.05. Without B, the outcome would have been Success; the threshold is not relaxed.
2. The CRC-CV pass on D is fragile: it hinges on fold 2 needing no abstention, which leaves KA15 and KI14 unprotected. This is the machine-level failure G-M predicted.
3. The cost matrix ranks KA15's OR→IR errors as cheap (Rcost 0.259 vs R01 1.000), so cost-weighted CRC never abstains on KA15 (abstention 0.000).
4. The non-softmax P-2 score is worse than random. On this Edge, distance in the penultimate space tracks bearing identity (memorized training bearings), not correctness.

## 13. Path B: sensor-bandwidth curve + real INT8 export (pre-registered 2026-12-05, before any build or training)
Pivot (user decision 2026-12-05): ECE capstone / IEEE Sensors-INDICON track. Claim under test: on unseen machines, sensor bandwidth and on-chip DSP matter more than a bigger Cloud model. G1 (§12) showed the Cloud gives **no significant gain** over the Edge on either arm (CIs include 0); it did not show the Edge beats the Cloud, and the write-up says so.

### 13.1 Arms (E1-noRMS, same §3 recipe, same frozen folds and seeds; train split only)
| Arm | Emulated sensor | Windows (build) | Edge features | Status before this run |
|---|---|---|---|---|
| `3k2` frozen | ADXL345, 3.2 kHz ODR | `data/processed` (`cdc1e23be589`), win 1024 | bandpass envelope, `log1p` | known: MF1 0.551 |
| `v1` | ADXL345 | same | bandpass envelope, gain-invariant log | known: MF1 0.491 |
| **`v2_3k2`** (matched control) | ADXL345 | same (read-only) | V2 recipe: raw 0–1.4 kHz (k ≤ 448), CPW 0.5–1.4 kHz | **blind** |
| **`v2_6k67`** | LSM6DSO / ISM330DHCX class, 6.667 kHz ODR | new `midband_6k67`: `resample_poly(up=5, down=48)` → 6666.67 Hz, win 2048 (307.2 ms, 3.255 Hz bins), train stride 1024, eval stride 2048, trim 128 (19.2 ms); **train bearings only** (no val/test/OOD `.mat` read) | V2 recipe: raw 0–3.0 kHz (k ≤ 921), CPW 0.5–3.0 kHz, `hf_band_hz` [1000, 3000] | **blind** |
| `v2` (locked) | IIS3DWB → 13.333 kHz | `data/processed_13k3`, win 4096 | V2 recipe: raw 0–6.0 kHz, CPW 0.5–6.0 kHz | known: MF1 0.679 |

V2 recipe = gain-invariant log (`rel_floor`, eps 1e-4), unwindowed CPW squared envelope, 450 Hz LPF, envelope bins k = 2..129, accelerometer only, no kurtogram. Every CPW arm differs from V2 only in rate and the two band edges. The simulation isolates **bandwidth only**; it models no sensor noise floor, mechanical resonance or on-chip anti-alias/LPF chain. Each arm is trained once; no band, recipe or hyper-parameter is changed after its results are seen.

### 13.2 Buy rule (approved 2026-12-05; evaluated once)
Δ = mean over the 3 folds of [seed-mean per-fold window MF1 of `v2`] − [same for `v2_6k67`] (the G1 statistic). The paired bearing-bootstrap 95% CI of the seed-mean-logit pooled MF1 difference is reported but is not a criterion. G0 as in §7 (pooled MF1 ≥ 0.60 and seed-mean worst-class recall ≥ 0.35).

| Outcome | Condition | Buy |
|---|---|---|
| A | `v2_6k67` passes G0 **and** Δ < 0.04 | 6.667 kHz SPI sensor (₹500–800) |
| B | `v2_6k67` passes G0 **and** Δ ≥ 0.04 | IIS3DWB (₹4k import) |
| C | `v2_6k67` fails G0 | IIS3DWB |

Exhaustive and mutually exclusive; Δ < 0 (6.667 kHz better) falls in A. `v2_3k2` is descriptive (it separates bandwidth from recipe) and does not enter the rule.
- **Already known (not blind):** `v2` per-fold MF1 0.7340 / 0.7246 / 0.4467 (mean 0.6351), so outcome B ⇔ `v2_6k67` fold mean ≤ 0.5951. `3k2`/`v1` rows are in §12. Nothing about `v2_6k67` or `v2_3k2` had been computed when this was written.
- **Caveat carried into any purchase:** check the chosen part's datasheet −3 dB accelerometer bandwidth at 6.66 kHz ODR (the simulation assumes a flat response to 3 kHz).

### 13.3 Real TFLite INT8 export (V2 fold 0, seed 0; `runs/v2/E1-noRMS_f0_s0.pt`)
Route: native Keras rebuild in 2-D form (input (1, 128, 2) as H=1, W=128, C=2; `Conv2D(1×k, same)` with BN folded and ReLU fused, `MaxPool2D(1×2)`, `AvgPool2D(1×4)`, Flatten, Dense(3)); PyTorch weights copied; no new packages (TF 2.22 in the venv). Full-integer INT8 (int8 in/out), representative dataset = the fold-0 training windows (the same windows `ptq.calibrate()` uses). Parity windows = fold-0 held-out OOF windows (train split).
Acceptance (fixed now): (1) FP32 Keras vs PyTorch max |Δlogit| < 1e-5, asserted before conversion; (2) TFLite INT8 vs `ptq.py` `Int8Edge`: argmax agreement ≥ 0.99, |Δ int8 logit| ≤ 2 LSB on ≥ 99% of windows, |ΔMF1| ≤ 0.005. A miss is reported, not tuned away. Bit-exactness is not expected (fixed-point requantization rounding; AVERAGE_POOL_2D keeps its input scale in TFLite, while `ptq.py` requantizes after AvgPool).

### 13.4 Results (2026-12-05; `runs/report_bandwidth.log`, `runs/bandwidth_curve.csv`, `runs/v2_3k2/`, `runs/v2_6k67/`)
Builds: `midband_6k67` read the 9 train bearings' `.mat` only → `data/processed_6k67/train.npz` (18026 windows); `v2_6k67` `33cc34c015fe` (supply lock 0.9990); `v2_3k2` `0cdc2495fb34` from the frozen `data/processed/train.npz` (sha256 unchanged; 17305 windows, supply lock 0.9991). Each arm trained once (9 runs). Test, `features_test`, KB24 and KB27 never opened; no val readout.

| Arm | cfg_hash | MF1 (seed mean ± sd) | ensMF1 [bearing-bootstrap 95% CI] | worst-class recall | fold MF1 f0/f1/f2 | G0 | G-M | K002 | KA15 | KI04 | KI14 | KI16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.2k frozen | `cdc1e23be589` | 0.5509 ± 0.0135 | 0.5518 [0.2873, 0.7864] | 0.3409 | 0.8996 / 0.3293 / 0.2825 | below | CONFIRMED | 0.233 | 0.000 | 0.098 | 0.210 | 0.711 |
| 3.2k V1 | `ea58f362469e` | 0.4908 ± 0.0189 | 0.4890 [0.2658, 0.6795] | 0.1969 | 0.7682 / 0.3002 / 0.2749 | below | CONFIRMED | 0.257 | 0.000 | 0.017 | 0.186 | 0.387 |
| **3.2k `v2_3k2`** | `0cdc2495fb34` | 0.5022 ± 0.0196 | 0.4963 [0.2679, 0.7048] | 0.1999 | 0.7861 / 0.3343 / 0.2580 | below | CONFIRMED | 0.299 | 0.000 | 0.022 | 0.145 | 0.430 |
| **6.667k `v2_6k67`** | `33cc34c015fe` | 0.5137 ± 0.0103 | 0.5012 [0.2614, 0.6253] | 0.1517 | 0.6379 / 0.5382 / 0.2764 | below | CONFIRMED | 0.694 | 0.000 | 0.136 | 0.192 | 0.127 |
| 13.333k V2 | `bde0c8c792c9` | 0.6785 ± 0.0256 | 0.6839 [0.4310, 0.8400] | 0.4499 | 0.7340 / 0.7246 / 0.4467 | meets | CONFIRMED | 0.954 | 0.000 | 0.327 | 0.665 | 0.358 |

Per-bearing = window accuracy, mean over seeds (the §12 table used the median, hence small differences). Δ vs V2 (V2 − arm; per fold | mean | paired CI of pooled ensMF1): `v2_3k2` −0.0521 / +0.3903 / +0.1887 | +0.1756 | [+0.0259, +0.3583]; `v2_6k67` +0.0961 / +0.1864 / +0.1703 | **+0.1509** | [+0.1177, +0.2543].

**Buy rule (§13.2): Outcome C → buy the IIS3DWB.** `v2_6k67` fails G0 (MF1 0.5137 < 0.60; worst-class recall 0.1517 < 0.35). Δ = +0.1509 ≥ 0.04 as well, so B's condition would also route to the IIS3DWB. (The G0 printout says INCOMPLETE only because E1 was not trained on these arms; the rule is defined on E1-noRMS.)

**Reading:**
1. With the recipe held fixed (CPW), 3.2 → 6.667 kHz gives no pooled gain (+0.012 MF1). Almost all of the gain comes from 6.667 → 13.333 kHz (+0.165). Every 6.667 kHz fold is below V2, and the paired CI excludes 0. The informative content sits in the 3–6 kHz band, which only the wideband arm sees. This agrees with `13k3` (raw channel to 6 kHz, envelope band 0.5–1.5 kHz) reaching 0.657.
2. 6.667 kHz recovers Healthy (K002 0.694 vs 0.299 at 3.2k) but loses Inner-race recall (KI16 0.127; worst-class 0.152).
3. At 3.2 kHz, CPW does not rescue the ADXL345 (0.502 vs the frozen bandpass 0.551). The ADXL345 conclusion does not depend on recipe.
4. KA15 is 0.000 on every arm (fold-2 Outer). Bandwidth does not fix it.

### 13.5 TFLite INT8 export (`ml/src/export/tflite_export.py`, `runs/export_tflite.log`, `runs/export_tflite.json`)
V2 fold 0 seed 0, 12011 fold-train representative windows, 3126 fold-0 OOF parity windows; TF 2.22.0; TFLite reference kernels (`BUILTIN_REF`).
- [1] FP32 Keras vs PyTorch max |Δlogit| 8.583e-06 (< 1e-5, PASS; max |logit| 13.84). FP64: 1.510e-14, so the residual is float32 round-off and the NCHW↔NHWC layout is exact.
- [2] FlatBuffer **26 880 bytes** (sha256 `33d404f5…125c`). Ops in order: (CONV_2D → MAX_POOL_2D) ×3, CONV_2D, AVERAGE_POOL_2D, RESHAPE, FULLY_CONNECTED. Unique ops: {CONV_2D, MAX_POOL_2D, AVERAGE_POOL_2D, RESHAPE, FULLY_CONNECTED}; no QUANTIZE/DEQUANTIZE (int8 I/O). Weights per-channel (conv and FC).
- I/O quantization is identical to `ptq.py`: input scale 0.0429176, zp 12; output scale 0.102191, zp −19.
- vs `ptq.py`: argmax agreement 0.9987 (PASS); |Δq| ≤ 1 LSB on 100% of windows (0 LSB on 1845, 1 LSB on 1281; PASS); MF1 FP32 0.7247 / ptq 0.7206 / TFLite 0.7224, ΔMF1 +0.0018 (PASS).
- Outputs: `firmware/models/edge_v2_f0s0.tflite` (gitignored), `firmware/include/edge_model_data.h` (scales, zero points, `MicroMutableOpResolver<5>` list), `firmware/src/edge_model_data.cc` (`alignas(16)` array, round-trip checked).
