# Phase 1 Spec: Edge vs. Cloud Gap Check

**Status:** Approved design, 2026-12-04. Frozen inputs: Step 1/2 `cfg_hash=cdc1e23be589` (3.2 kHz, win 1024, `S (2,128)`, 19 scalars).
**Scope:** This document only. Implementation happens in a separate session. Real runs happen on the Windows RTX 3080 PC. The Linux laptop runs synthetic smoke tests only, because `data/` isn't present there.

---

## 0. Why Phase 1 exists

The hybrid-deferral thesis holds only if all three of these are true:
1. The Cloud model is clearly better than the Edge model **on the windows the Edge would defer**.
2. The Edge's uncertainty actually points at its own mistakes.
3. Novel faults don't silently come out as `Healthy`.

Phase 1 settles all three with leak-free out-of-fold (OOF) evidence, before any distillation, QAT or firmware work.

**Facts from the repo that shape this spec**
- The Step-1 **0.712** SpecCNN number (`ml/src/dsp/check_spec_ceiling.py`) is the best val Macro-F1 **over 25 epochs**, from one seed (42), on 25% of the files. It also used a different spectrum from the frozen `S`: interpolated over 10–1440 Hz, envelope LPF at 500 Hz. So it is selection-biased upward.
- The Step-1 "3.2 kHz > 16 kHz" comparison is confounded. The 16 kHz run used win=4096 (256 ms), a 3–7 kHz bandpass, and 128 bins over 10–7200 Hz (~56 Hz/bin, versus ~11 Hz/bin at 3.2 kHz).
- `features_*.npz:F_std` was z-scored on **all of train**, so it leaks inside CV. Scalars must be rebuilt from `F_raw` within each fold.

---

## 1. Critical audit

### Q1. Where can a defensible ≥8-pt Edge→Cloud gap come from?
- The true Edge OOF Macro-F1 is unknown. A realistic expectation is ~0.60–0.70, with 1 bearing per class in val. The external leave-one-bearing-out (LOBO) reference is a PoliTo thesis on Paderborn (PU): pooled-CV Macro-F1 0.998 → **LOBO 0.57**. The handoff's "77.75 / 79.85% Macro-F1" attributed to arXiv 2509.22267 has to be checked before citing, because that paper appears to report multi-label Macro-AUROC. **The gap is more likely to come from the Edge being weaker than assumed than from the Cloud being exceptional.**
- Errors are **bearing-systematic** (in Step 2, K004 went almost entirely to Outer). Averaging out window noise doesn't fix them. A Cloud model only helps if it fixes those errors **and** the Edge defers them.

| Gap source | Physically defensible? | Verdict |
|---|---|---|
| **(a) Modality**: Cloud adds raw vib + **phase current** + STFT | Yes. Current is **Cloud-only**, fetched from the VFD/drive log by timestamp on deferral, so the ESP32-S3 node stays **accelerometer-only**. Current doesn't depend on accelerometer mounting, which is the drift that broke Step 2. Bearing fault sidebands (BPFO ≈ 76 Hz, BPFI ≈ 124 Hz at 25 Hz shaft speed) sit far below 1.6 kHz. Assumption: the drive keeps ≥ 2 s of timestamped current. | **Primary hypothesis.** Measured as a separate step in the ladder. |
| **(b) 5-window burst (1.6 s)** | Not an Edge-vs-Cloud gap: the ESP32-S3 can buffer 5 windows (~20 KB) and average INT8 logits at almost no cost. | **Control only.** Fair gap = C-burst − E-burst. |
| **(c) 16 kHz Cloud** | Physically motivated: 73–95% of vibration energy is above 1.6 kHz, and the bearing resonance band (3–6 kHz) is out of reach at 3.2 kHz. The hardware reframe is accepted: a high-rate MEMS sensor (e.g. IIS3DWB), with the Edge decimating to 3.2 kHz for local inference and uploading the high-rate burst on deferral. | **Conditional fallback** (P1-F), triggered by G1. |

A **capacity-only** Cloud model (C1: same `S` + vib_rms inputs as the Edge) is included so the gap can be attributed: capacity vs. representation vs. modality vs. bandwidth.

What decides the thesis is not the raw Macro-F1 gap. It is **hybrid Macro-F1 at a fixed deferral budget**, together with the **Conditional Rescue Rate**.

### Q2. Data ceiling: 9 training bearings, and artificial damage
- The binding limit is **Healthy**: PU has only 6 healthy bearings and all are already assigned. Artificial damage adds no healthy diversity.
- arXiv 2509.22267 reports that the number of unique training bearings is decisive, and that the artificial→real shift is large. Adding artificial damage is therefore a **conditional ablation P1-D** with a low prior, and the data is downloaded on Windows only if P1-D is triggered.
  - The 12 artificial bearings are KA01, KA03, KA05–KA09, KI01, KI03, KI05, KI07 and KI08.
  - They are added to the **training portion of every fold only**. OOF, val and test stay real-damage only.
  - Sampling is class-balanced, with artificial windows at most 50% of each fault class.
  - **Adopt only if** ΔMF1 ≥ +0.03 **and** Healthy recall doesn't drop.
- Merging val into CV (12 bearings, 4-fold) stays **Pivot P-3 only**.

### Q3. OOD on combined faults (KB23/24/27)
- **Prior:** closed-set models label unknown faults as known faults (bearing open-set literature). Expected MSP/Energy AUROC is ~0.55–0.70. Penultimate Mahalanobis may do better, but it inherits bearing-drift covariance problems.
- **Safety reframe:** KB → Outer/Inner still triggers maintenance, so it's a low-cost error. The dangerous outcome is **KB → Healthy without deferral**. Primary safety metric: **Silent Miss Rate** = P(pred = Healthy ∧ not deferred/flagged | KB).
- **Split (locked):** **KB23 = OOD-dev** (score selection in Phase 1). **KB24 + KB27 = OOD-test**, locked with the same rules as `test` until Step 4. Thresholds are set only on ID OOF scores (95% ID-TPR), never on KB.
- **Scores** (on Edge logits/features; also computed for the Cloud model for reference):
  - MSP;
  - normalized entropy;
  - Energy (`−logsumexp(z)`);
  - the fault-type ambiguity score `a(x) = p_OR · p_IR`, pre-registered here;
  - class-conditional penultimate Mahalanobis: tied covariance, Ledoit–Wolf, fit on the fold's training-portion features.

### Q4. Leak-free protocol (locked)
1. **Folds:** run `StratifiedGroupKFold(n_splits=3, shuffle=False)` grouped by `meta.split(":")[0]` and assert exactly 1 bearing per class per fold. Write the fold→bearing assignment into a new `phase1:` block in `experiment.yaml` (outside `dataset`/`dsp`, so `cfg_hash` is unaffected) and freeze it.
2. **No early stopping.** A fixed pre-registered schedule, and the **last-epoch** checkpoint is used. Any HP grid is ≤ 2 values, on OOF only, and logged in `runs/hp_ledger.csv` as selection-biased.
3. **Scalars:** `log(vib_rms)` comes from `F_raw` and is z-scored with fold-training statistics only. `F_std` is never used inside CV.
4. **OOF evaluation windows and bursts:** `data.py` must first **inspect the actual `meta` string format**, i.e. confirm what follows `bearing:` (file name, any window index). It must then **assert strict chronological window ordering within each file** before any subsampling or grouping:
   - Group windows by file key (`meta` minus any window index). Assert each file's windows are contiguous in the array and, if a start index or window index is recoverable, strictly increasing with step 512 (train) or 1024 (eval).
   - If no index is encoded, assert contiguity and rely on the `segment_windows` creation order. Additionally assert that consecutive stride-512 windows overlap exactly: second half of `X[i]` == first half of `X[i+1]` within a file.
   - Only after these asserts pass: take held-out bearings' train windows `[::2]` **per file** (non-overlapping, matching `eval_stride`). Bursts = 5 consecutive non-overlapping windows **within one file**; never across files; trailing remainder dropped.
5. **Calibration:** T is **cross-fitted** (for fold k, T is fit on OOF logits of folds ≠ k). The final all-9-bearing model uses T fitted on pooled OOF (documented approximation). Phase 1 ranks deferral by the **top-1 − top-2 logit margin**, whose ordering doesn't depend on T, so the Phase 1 gates don't depend on calibration.
6. **`val`:** one sanity readout after the recipe is frozen. Every access is logged in `runs/val_ledger.csv`. No decision is made on val, except a flag if val and OOF disagree by > 0.15 Macro-F1 (investigate, don't tune).
7. **`test` and OOD-test (KB24, KB27):** never loaded or scored. `load_split()` raises on `"test"` and filters out OOD-test bearings by `meta` at load time. Only train/val/ood npz files are ever copied to the laptop.
8. Augmentation applies to training batches only.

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

### Cloud ladder (one factor added per step; raw channels per-window z-scored)
| ID | Inputs | Architecture | Isolates |
|---|---|---|---|
| C1 | `S` + log vib_rms | 1D-ResNet, stages [32,64,96,128] × 2 basic blocks, AvgPool→4 positions, MLP head (~250K) | capacity |
| C2 | + raw vib (1024) + GPU log-STFT vib | 3 branches: WDCNN-style 1D-ResNet (stem k=32, s=4); small 2D CNN [16,32,64,128]; C1 trunk on `S` → concat → MLP(→128→3). Total ≤ ~600K | representation |
| C3 | + phase current (raw + STFT channel) | C2 with 2-channel raw and STFT branches, ≤ ~600K | modality |
| C4 | C-best, 5-window burst | logit averaging, no retraining; vs. **E1-burst** | temporal (control) |
| C5 *(P1-F)* | 16 kHz vib (+cur), win 5120 | C3 rescaled (stem stride 20, STFT n_fft 512) | bandwidth |
| C-GRL / C-MixStyle *(P1-E)* | C-best (and E1) + invariance lever | see §3 | invariance |

**GPU STFT:** C2/C3/C5 compute the spectrogram inside `forward()`: `torch.stft(x, n_fft=128, hop_length=16, window=<registered hann buffer>, center=True, return_complex=True)` → `log(|·|² + 1e-7)` → (C, 65, 65) at 3.2 kHz; n_fft 512, hop 80 → (C, 257, 65) at 16 kHz. The DataLoader ships only raw (2, 1024) float32. Raw augmentations also run on the GPU.

---

## 3. Training recipe (pre-registered; identical across folds and seeds)
- Seeds {0, 1, 2} × folds {0, 1, 2} = 9 runs per model. Plain CE (no label smoothing). Uniform shuffle over training windows (stride 512). Batch 256. Cosine LR schedule with a 2-epoch linear warm-up. Last checkpoint.
  - Edge: AdamW lr 1e-3, wd 1e-4, 40 epochs.
  - Cloud: AdamW lr 3e-4, **wd 5e-4**, head dropout 0.3, 30 epochs, AMP.
- **Augmentation (train only):**
  - `S` (Edge, C1, S-branch): frequency masking (1 band ≤ 8 bins, p=0.5); frequency-axis scale jitter ±3% (linear interpolation); additive N(0, 0.1); reclip to [−6, 6].
  - Raw/STFT (Cloud): polarity flip p=0.5; additive Gaussian noise at SNR U[15, 35] dB.
  - Scalar path (Edge and Cloud): log(vib_rms) jitter ±0.2 (gain invariance; per-window z-scoring already removes gain from spectra and raw).
- **Invariance levers (P1-E; applied to E1 and C-best):**
  - **Within-class MixStyle:** p=0.5, α=0.1, after conv blocks 1–2. It mixes feature statistics **only between samples with the same class label and a different bearing ID** within the batch. Samples with no valid partner are left unchanged, so Healthy statistics are never mixed into fault classes. The sampler guarantees ≥ 2 bearings per class per batch. It is identity at inference, so it's Edge-safe.
  - **Class-conditional GRL:** a per-class bearing discriminator (2 bearings per class per fold, so binary), with the GRL λ ramped 0 → 0.3. Bearing ID is nested in class, so a plain bearing adversary would also strip class information.
  - Adopt a lever only if ΔMF1 ≥ +0.02 **and** worst-class recall doesn't drop.
- **Memorization diagnostics (every run):**
  - train-vs-OOF accuracy gap;
  - a within-class bearing-ID linear probe on penultimate features (in-fold logistic regression).
- **Logging:** verbose output → `runs/<run_name>.log`. Per run: `runs/<run>/oof_logits.npz` (logits, penultimate features, y, meta, fold, seed). stdout shows summary tables only.

---

## 4. Metrics (OOF unless marked)
- **Classification:** per-fold and pooled Macro-F1, per-class recall, **worst-class recall**, **per-bearing recall** (all 9), mean ± std over seeds.
- **Gap:** ΔMF1 = Cloud − Edge, paired per (fold, seed), so 9 pairs.
- **Deferral (budgets b ∈ {0, 5, 10, 20, 30, 50, 100}%):** three ranking rules (Edge logit margin as primary; normalized-entropy thresholding as the ESP32 offloading baseline; random deferral). Reported per rule:
  - hybrid MF1(b) curve and its AUC;
  - **Conditional Rescue Rate** CRR(b) = P(Cloud correct | Edge wrong ∧ deferred at b);
  - **Harm Rate** HR(b) = P(Cloud wrong | Edge correct ∧ deferred at b);
  - deferral precision P(Edge wrong | deferred);
  - global CRR and the oracle-deferral bound;
  - Edge error-detection AUROC;
  - number of held-out bearings with recall < 0.5, Edge vs. hybrid@20%.
- **Calibration (diagnostic):** ECE (15 bins), NLL, Brier, before and after cross-fitted T.
- **OOD (KB23 only):** per fold model with ID = that fold's held-out OOF windows. AUROC and FPR@95%TPR for the 5 scores, the KB23 prediction distribution (H/OR/IR), and the **Silent Miss Rate** at the 20% budget.
- **INT8 PTQ-sim diagnostic (P1-C, CPU, E1):** simulated quantization matching TFLite Micro INT8:
  - **weights** (Conv/Linear): **per-channel symmetric INT8** (zero-point 0, range [−127, 127]), along the output channel;
  - **activations**, including inputs and post-ReLU outputs: **per-tensor asymmetric (affine, with zero-point)** INT8 in [−128, 127], with ranges calibrated on fold-training windows;
  - **bias:** INT32 with scale = s_in · s_w;
  - BN folded into the conv before quantization.

  Report ΔMF1, ΔECE, Δ(KB23 AUROC) and the shift in fitted T versus FP32. Step 4 fits T on **INT8 logits**, because quantization degrades calibration and can move calibration and OOD in opposite directions.
- **Val sanity readout (once):** MF1, per-bearing recall, CRR@20%, val-ID vs KB23 AUROC.

---

## 5. Experiment order & compute
1. **P1-A:** E0, E1, E1-noRMS (27 runs).
2. **P1-B:** C1, C2, C3 (27 runs), then C4 (inference only).
3. **P1-C:** OOD-dev and INT8 PTQ-sim analysis on saved logits/models (CPU).
4. **Gates.** If triggered: **P1-D** artificial damage, **P1-E** within-class MixStyle / class-conditional GRL, **P1-F** 16 kHz rebuild + C5.
5. **Val readout:** final E1 + C-best trained on all 9 bearings, 3 seeds (6 runs).

Core estimate: ~60 runs, ~3–4 GPU-hours.

## 6. Go / Pivot gates (pre-registered; OOF only)
| Gate | Criterion | Pass → | Fail → |
|---|---|---|---|
| **G0 Edge viable** | E1 or E1-noRMS pooled OOF MF1 ≥ 0.60 and seed-mean worst-class recall ≥ 0.35 | continue | rework the Edge before Cloud conclusions |
| **G1 Gap** | best non-burst Cloud ΔMF1 ≥ **+0.08** (mean of 9 pairs) and Δ > 0 in ≥ 8/9 pairs | Go | 0.04–0.08 → P1-D/P1-E, then re-test; < 0.04 → P1-F (16 kHz) |
| **G2 Deferral value** | hybrid MF1@20% ≥ E1 + 0.04; CRR@20% ≥ 0.50; HR@20% ≤ 0.10; Edge error-AUROC ≥ 0.70; margin rule ≥ entropy rule | Go to Step 3.3 (KD/QAT) | P-2 |
| **G3 OOD (soft)** | best Edge score KB23 AUROC ≥ 0.75 and Silent Miss Rate ≤ 5% | OOD gate stays in scope | AUROC < 0.65 → report as a negative result; safety rests on Silent Miss Rate and the cost matrix |

**Pivots**
- **P-1:** gap < 0.04 even at 16 kHz. Reframe as calibrated selective prediction, with the Cloud as a KD teacher.
- **P-2:** the gap exists but isn't routable. Use drift/OOD-based deferral, or Cloud-side per-bearing AdaBN (transductive; not on the Edge, where BN is folded into the INT8 graph).
- **P-3:** Healthy is the binding limit. Merge val into 4-fold CV.

## 7. Implementation file map (for the implementation session)
- `ml/configs/experiment.yaml`: `phase1:` block (folds, seeds, recipe, gates, OOD-dev/OOD-test lists).
- `ml/src/models/data.py`: `load_split()` with test/OOD-test guards; meta-format inspection and per-file chronological asserts; in-fold scalar standardization; `[::2]` OOF subsampling; burst indexing; augmentations; class/bearing-aware sampler.
- `ml/src/models/edge.py`, `ml/src/models/cloud.py`: E0/E1, C1–C3/C5, within-class MixStyle, class-conditional GRL head.
- `ml/src/models/train_cv.py` (`--model --fold --seed [--fs] [--smoke]`) and `ml/src/models/eval_phase1.py` (gap, deferral curves, CRR/HR, OOD-dev, PTQ-sim, gate table).
- `ml/tests/test_edge_ops.py`: allow-list, < 30K params, forward shapes.

## 8. Verification
- **Laptop:** `pytest ml/tests/test_edge_ops.py`; `train_cv.py --smoke` on synthetic tensors with synthetic meta covering fold, burst, ordering-assert and guard paths. Assert that `load_split("test")` raises.
- **Windows:** P1-A/B → `eval_phase1.py` prints the gate table. Report observed per-fold MF1, worst-class recall, CRR@20%, ΔMF1 pairs and KB23 AUROC, quoted from the logs.

## 9. Literature basis (from search summaries; verify before citing in the paper)
| Source | Key result | Implication |
|---|---|---|
| arXiv 2509.22267 (2025) | Bearing-wise splits; unique training bearings decisive; large artificial→real shift; metric appears to be multi-label Macro-AUROC | Recheck the handoff's Macro-F1 claim; low prior for P1-D; supports P-3 |
| PoliTo thesis (PU) | Pooled CV 0.998 → LOBO 0.57 Macro-F1 | Realistic external floor |
| FAR-Net, arXiv 2502.00545 | Fourier augmentation + metric learning for unseen conditions | Supports frequency-domain augmentation |
| Domain Perturbation w/ Uncertainty (TCYB 2025) | Feature-style perturbation for unseen conditions | Supports MixStyle |
| Kumar et al., Appl. Sci. 16(11):5287 (2026) | ESP32-S3 edge-first PdM with cloud fallback | Closest prior work. Ours adds: bearing-disjoint public benchmark, Bayes risk, INT8 calibration, CRR |
| Research Square rs-8826286 (preprint) | ESP32 entropy-based offloading, 96.8% at 12% offload | Entropy deferral baseline |
| Kuang & Wong, arXiv 2309.13866 | Quantization degrades calibration; TS partly helps | Fit T on INT8 logits |
| arXiv 2509.21173 / 2602.01459 | Calibration and OOD can move oppositely after quantization | Report INT8 OOD separately from ECE |
| Bearing open-set (PMC12115238, 2025) | Closed-set models misclassify unknown faults as known faults | Q3 prior; Silent Miss Rate framing |
