# Phase 1 Spec: Machine-Shift Deferral Risk & Edge vs. Cloud Gap

**Status:** Revised design, 2026-12-04 (supersedes the "Edge vs. Cloud Gap Check" version from commit 51acb33).
**Paper direction (approved):** Option B + C-lite: *"Machines, Not Windows: Calibrated Edge–Cloud Deferral with Machine-Level Risk Guarantees for INT8 Predictive Maintenance."* It covers machine-level Conformal Risk Control on INT8 logits and a closed-loop ESP32-S3 HIL (hardware-in-the-loop) test with INA219 energy measurement and `tc netem` network impairment. The physical motor rig is out of scope for now.
**Frozen inputs:** Step 1/2 `cfg_hash=cdc1e23be589` (3.2 kHz, win 1024, `S (2,128)`, 19 scalars). These are kept unchanged as the **ADXL345 cheap-sensor ablation arm**.
**Scope:** This document only. Implementation happens in a separate session. Real runs happen on the Windows RTX 3080 PC. The Linux laptop runs synthetic smoke tests only, because `data/` isn't present there.
**Build order:** Implementation Slice 1 (§6) comes first and runs on the existing 3.2 kHz data. Nothing at 13.333 kHz or on UORED is built until Gate G-M has been read out.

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
| **ADXL345 (ablation)** | ADXL345, 3200 Hz ODR | 3.2 kHz, win 1024 (320 ms) | frozen `cdc1e23be589` | exists |
| **IIS3DWB (primary)** | IIS3DWB, 26.667 kHz ODR, ~6 kHz BW (ST datasheet) | ESP32 decimates ×2 → **13.333 kHz**, win **4096** (~307 ms), train stride 2048 | PU: `resample_poly(up=5, down=24)` from 64 kHz → new `cfg_hash` | Slice 2, after G-M |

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
| **G3 OOD (soft)** | best Edge score KB23 AUROC ≥ 0.75 and Silent Miss Rate ≤ 5%, with CIs | OOD gate stays in scope | AUROC < 0.65 → report as a negative result; safety rests on Silent Miss Rate, the cost matrix and UORED open-set |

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
- `ml/src/models/eval_phase1.py` (gap, deferral curves, CRR/HR, OOD-dev, PTQ-sim, bootstrap CIs, gate table).
- Slice 2 only:
  - `ml/src/data/build_paderborn.py` (list-split fix, `--fs-target`);
  - `ml/src/dsp/features.py` (OOD-hash fix);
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
