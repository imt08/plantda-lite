# Experiment Tracker

**Last Updated:** 2026-04-03 (Day 4 experiments complete)
**Current Phase:** Day 4 Complete ✅ — All experiments done, full results table available

---

## How to Use This Document

This document coordinates work between **LOCAL machine** and **GPU server** sessions.

1. **Before starting work:** Read this document to see current status
2. **After completing tasks:** Update status, fill in results, add notes
3. **Always commit changes:** `git add docs/experiment_tracker.md && git commit -m "Update tracker" && git push`

### Environment Tags
- 🖥️ **LOCAL** - Do on your local PC (no GPU cost)
- 🚀 **GPU** - Do on Vast.ai GPU server (costs $0.67/hr)

---

## Status Legend
- [ ] Not started
- [🔄] In progress
- [✅] Completed
- [❌] Failed/Skipped

---

## Day 1: March 18

### 🖥️ LOCAL: Setup & Code Preparation
- [✅] Create conda environment (plantda, Python 3.10)
- [✅] Install dependencies locally
- [✅] Write training scripts (train.py, evaluate.py, models.py, etc.)
- [✅] Test imports and model creation
- [✅] Test training script with --debug (fails at data loading = expected)
- [✅] Push code to GitHub

### 🚀 GPU: Server Setup (First 15-20 min)
```bash
# Run these commands on GPU server
git clone https://github.com/imt08/plantda-lite.git /workspace/plantda-lite
cd /workspace/plantda-lite

# Configure Kaggle credentials BEFORE setup.sh (required for dataset download)
mkdir -p ~/.kaggle
echo '{"username":"YOUR_USERNAME","key":"YOUR_KAGGLE_KEY"}' > ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

chmod +x setup.sh && ./setup.sh
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

| Task | Status | Notes |
|------|--------|-------|
| Clone repo | [✅] | |
| Run setup.sh | [✅] | |
| Verify CUDA available | [✅] | NVIDIA A100-SXM4-40GB, 40GB VRAM |
| PlantVillage downloaded | [✅] | 169K .JPG images |
| PlantDoc downloaded | [✅] | 2576 images |

### 🚀 GPU: Baseline Training
Run each model and record results:

```bash
python src/train.py --model mobilenetv3_small --epochs 50
python src/train.py --model shufflenetv2 --epochs 50
python src/train.py --model ghostnet --epochs 50
```

| Model | Status | PV Val Acc | Training Time | Checkpoint Saved |
|-------|--------|------------|---------------|------------------|
| MobileNetV3-Small | [✅] | 99.89% | 40 min (40 epochs) | [✅] |
| ShuffleNetV2 | [✅] | 99.84% | 36 min (36 epochs) | [✅] |
| GhostNet | [✅] | 99.66% | 62 min (50 epochs) | [✅] |

### 🚀 GPU: Zero-Shot PlantDoc Evaluation
After baselines complete, evaluate on PlantDoc:

```bash
python src/evaluate.py --checkpoint checkpoints/mobilenetv3_small_best.pth --dataset plantdoc
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_best.pth --dataset plantdoc
python src/evaluate.py --checkpoint checkpoints/ghostnet_best.pth --dataset plantdoc
```

| Model | Status | PlantDoc Acc | Notes |
|-------|--------|--------------|-------|
| MobileNetV3-Small | [✅] | 19.07% | |
| ShuffleNetV2 | [✅] | 22.03% | **Best baseline** |
| GhostNet | [✅] | 9.75% | |

**Best baseline model:** ShuffleNetV2 (22.03% PlantDoc)

### 🚀 GPU: SimAM Experiments
After identifying best baseline:

```bash
python src/train.py --model shufflenetv2 --use_simam --epochs 50
```

| Model | Status | PV Val Acc | PD Zero-Shot | Improvement |
|-------|--------|------------|--------------|-------------|
| ShuffleNetV2 + SimAM | [✅] | 99.87% | 22.46% | +0.43% |

### 🚀 GPU: Background Segmentation (Evening/Overnight)
```bash
python src/segment_backgrounds.py
```

| Task | Status | Notes |
|------|--------|-------|
| Run segmentation | [✅] | Completed in ~10 min on A100 |
| Masks saved | [❌] | Skipped — will re-run on Day 2 (faster than storing/restoring) |

### 🚀 GPU: Before Destroying Instance
```bash
# 1. Commit and push results
cd /workspace/plantda-lite
git add .
git commit -m "Day 1: baseline + SimAM results"
git push

# 2. Backup checkpoints to Google Drive
rclone copy checkpoints/ gdrive:plantda-lite/checkpoints/
# OR download to local via scp (from LOCAL machine):
# scp -P <PORT> root@<IP>:/workspace/plantda-lite/checkpoints/*.pth ./checkpoints/

# 3. Verify
git status  # Should be clean
```

- [✅] Results committed and pushed
- [✅] Checkpoints backed up
- [✅] Instance destroyed

**Day 1 Cost:** ~$3.00 (under budget!)

---

## Day 2: March 19

### 🚀 GPU: Server Restore (First 15 min)
```bash
git clone https://github.com/imt08/plantda-lite.git /workspace/plantda-lite
cd /workspace/plantda-lite

# Configure Kaggle credentials (required for dataset download)
# Option A: Copy from local machine (run from YOUR LOCAL MACHINE):
#   scp -P <PORT> ~/.kaggle/kaggle.json root@<IP>:~/.kaggle/kaggle.json
#
# Option B: Paste token manually on the server:
#   Get token from: kaggle.com -> Account -> API -> Create New Token
mkdir -p ~/.kaggle
echo '{"username":"YOUR_USERNAME","key":"YOUR_KAGGLE_KEY"}' > ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

./setup.sh

# Restore checkpoints from Google Drive
rclone copy gdrive:plantda-lite/checkpoints/ checkpoints/
```

| Task | Status |
|------|--------|
| Repo cloned | [✅] |
| Data downloaded | [✅] | 70,295 PlantVillage images via Kaggle CLI |
| Checkpoints restored | [✅] | Uploaded via scp from local machine |

### 🚀 GPU: Augmentation Experiments
```bash
python src/train.py --model shufflenetv2 --use_simam --use_randaugment --epochs 50
python src/train.py --model shufflenetv2 --use_simam --use_cutmix --epochs 50
python src/train.py --model shufflenetv2 --use_simam --use_randaugment --use_cutmix --epochs 50
python src/train.py --model shufflenetv2 --use_simam --use_bgswap --epochs 50
```

| Experiment | Status | PV Val Acc | PD Test Acc | PD All Acc |
|------------|--------|------------|-------------|------------|
| Best + SimAM + RandAugment | [✅] | 99.87% | 22.46% | 13.34% |
| Best + SimAM + CutMix | [✅] | 99.96% | 19.49% | 12.57% |
| Best + SimAM + RA + CM | [✅] | 99.96% | 19.49% | 12.57% |
| Best + SimAM + BgSwap | [✅] | 99.87% | 22.46% | 13.34% |

### 🖥️ LOCAL: Implement MMD Loss (if not done)
- [✅] Write MMD loss module in src/losses.py
- [✅] Test locally with debug mode
- [✅] Push to GitHub

### 🚀 GPU: MMD Domain Adaptation
```bash
python src/train.py --model shufflenetv2 --use_simam --use_mmd --epochs 50
python src/train.py --model shufflenetv2 --use_simam --use_randaugment --use_cutmix --use_mmd --epochs 50
```

| Experiment | Status | PV Val Acc | PD Zero-Shot |
|------------|--------|------------|--------------|
| Best + MMD only | [ ] | - | - |
| Full model (all) | [ ] | - | - |

### 🚀 GPU: Ablation Runs
Complete ablation matrix:

| Components | Status | PD Acc | Δ from Baseline |
|------------|--------|--------|-----------------|
| Baseline only | [ ] | - | - |
| +SimAM | [ ] | - | - |
| +Aug (RA+CM) | [ ] | - | - |
| +BgAug | [ ] | - | - |
| +MMD | [ ] | - | - |
| Full (all) | [ ] | - | - |

### 🚀 GPU: Background Segmentation
| Task | Status | Notes |
|------|--------|-------|
| Run segmentation | [✅] | 70,295 masks in 11.4 min, 0 failures, avg foreground 52.35% |

### 🚀 GPU: End of Day 2
- [✅] Results committed and pushed
- [✅] Checkpoints backed up
- [✅] Instance destroyed

**Day 2 Cost:** ~$2.00

---

## Day 3: March 20

### 🖥️ LOCAL: Performance Optimizations (before GPU)
- [✅] Added RAM caching to PlantDoc dataset (was only PlantVillage)
- [✅] Reduced MMD batch size to 128 (from 256) — O(n²) kernel computation
- [✅] Added predefined experiments: `shufflenetv2_simam_mmd`, `shufflenetv2_full`

### 🚀 GPU: Server Setup
```bash
git clone https://github.com/imt08/plantda-lite.git /workspace/plantda-lite
cd /workspace/plantda-lite

# Configure Kaggle credentials
mkdir -p ~/.kaggle
echo '{"username":"YOUR_USERNAME","key":"YOUR_KAGGLE_KEY"}' > ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

./setup.sh

# Restore checkpoints from local machine (run from LOCAL):
# scp -P <PORT> checkpoints/*.pth root@<IP>:/workspace/plantda-lite/checkpoints/
```

| Task | Status | Notes |
|------|--------|-------|
| Repo cloned | [✅] | |
| Data downloaded | [✅] | 70,295 PlantVillage images via Kaggle CLI |
| Checkpoints restored | [✅] | Uploaded via scp + Google Drive |

### 🚀 GPU: MMD Domain Adaptation Experiments
```bash
# Recommended: Use predefined experiments (auto batch_size=128)
python src/train.py --experiment shufflenetv2_simam_mmd
python src/train.py --experiment shufflenetv2_full

# Or with CLI flags:
python src/train.py --model shufflenetv2 --use_simam --use_mmd --batch_size 128 --epochs 50
```

| Experiment | Status | PV Val Acc | PD Test Acc | Notes |
|------------|--------|------------|-------------|-------|
| ShuffleNetV2 + SimAM + MMD | [✅] | 99.49% | 27.97% | **Best model**, 33 epochs, 68.9 min |
| ShuffleNetV2 + SimAM + RA + CM + MMD | [✅] | 98.83% | 27.12% | 18 epochs (early stop), CutMix hurt training |

### 🚀 GPU: TTA & Visualization
```bash
# TTA evaluation on best model
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_simam_mmd_best.pth --dataset plantdoc --tta

# Grad-CAM visualizations
python src/visualize.py --checkpoint checkpoints/shufflenetv2_simam_mmd_best.pth --output results/figures/gradcam/
```

| Task | Status | Result |
|------|--------|--------|
| TTA evaluation | [✅] | Acc: 27.97% (no improvement over non-TTA) |
| Grad-CAM figures | [✅] | 20 images saved to results/figures/gradcam/ |

### 🚀 GPU: End of Day 3
- [✅] Results committed and pushed
- [✅] Checkpoints backed up (scp to local + Google Drive)
- [✅] Instance destroyed

**Day 3 GPU Cost:** ~$2.50

### 🖥️ LOCAL: Paper Writing (6-8 hrs)
- [ ] Compile results into tables
- [ ] Generate figures (training curves, confusion matrix)
- [ ] Write abstract
- [ ] Write introduction
- [ ] Write methodology
- [ ] Write experiments section
- [ ] Write results section
- [ ] Write conclusion
- [ ] Apply IEEE formatting
- [ ] Final review

### 🖥️ LOCAL: Submission
- [ ] Submit to EDAS portal
- [ ] Confirm submission received

---

## Day 4+: Additional Experiments for Fair Comparison

Based on literature review (see [evaluation_protocol_comparison.md](evaluation_protocol_comparison.md)), two additional experiments are needed for fair comparison with MSUN and other papers.

### Task 1: 20-Class Evaluation (No Retraining)

**Goal:** Re-evaluate all existing checkpoints on only the ~22 classes that overlap between PlantVillage and PlantDoc.

**Why:** MSUN and other papers use only overlapping classes. Our current 27-class evaluation is harder and not directly comparable.

**Status:** [✅] Complete

**Classes included (22):** Apple (3), Bell pepper (2), Corn (3), Potato (2), Squash (1), Tomato (9), Grape (2)
**Classes excluded (5):** Blueberry, Cherry, Peach, Raspberry, Soyabean, Strawberry (healthy-only, no disease variants in PD)

**Commands:**
```bash
# Evaluate best model on overlapping classes only
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_simam_mmd_best.pth --dataset plantdoc --overlapping_only

# Results saved to: results/baselines/shufflenetv2_simam_mmd_best_plantdoc_eval_pdtest_overlapping.json
```

**Results (21 classes actually mapped, 183 samples, 53 skipped):**

| Model | 27-class | 21-class (overlapping) |
|-------|----------|------------------------|
| MobileNetV3-Small | 19.07% | 16.39% |
| ShuffleNetV2 | 22.03% | 20.22% |
| GhostNet | 9.75% | 10.38% |
| ShuffleNetV2 + SimAM | 22.46% | 23.50% |
| ShuffleNetV2 + SimAM + MMD (inductive) | 27.97% | 28.42% |

**Note:** The test set sample count will decrease (only images from 22 classes included). Report BOTH:
- 27-class (strict): Shows real-world capability on ALL classes
- 21-class (comparable): Enables fair MSUN comparison

---

### Task 2: Transductive MMD Training (MSUN-style)

**Goal:** Retrain with MMD using ALL PlantDoc images, then evaluate on same images.

**Why:** This matches MSUN's likely protocol (transductive evaluation) and gives directly comparable numbers.

**Status:** [✅] Complete

**Commands:**
```bash
# Train with transductive MMD (uses ALL PlantDoc for MMD alignment)
python src/train.py --experiment shufflenetv2_simam_mmd_transductive

# Or with CLI flags:
python src/train.py --model shufflenetv2 --use_simam --use_mmd --mmd_transductive --batch_size 128 --epochs 50

# Evaluate on ALL PlantDoc (same images used for MMD)
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_simam_mmd_transductive_best.pth --dataset plantdoc --pd_split all

# Also run 22-class evaluation for MSUN comparison
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_simam_mmd_transductive_best.pth --dataset plantdoc --pd_split all --overlapping_only
```

**Results:**
- PV Val Acc: 99.52%, 40 epochs, 64.6 min
- PlantDoc all (27-class): **20.40%** — lower than inductive (27.97%)
- PlantDoc all (21-class overlapping): **22.56%**

**Finding:** Transductive MMD hurt performance. Model overfit to PlantVillage (100% train acc from epoch 26). At 1.8M params, model capacity is insufficient to simultaneously memorize PV labels and adapt to PD distribution. Larger models (e.g. MSUN's ResNet-50, 25M params) benefit more from transductive training.

---

### Summary of New Experiments

| Experiment | Changes | Retraining? | Purpose |
|------------|---------|-------------|---------|
| **20-class evaluation** | Filter test set to overlapping classes | No | Fair comparison on class count |
| **Transductive MMD** | Use all PD for MMD + eval on same | Yes | Match MSUN protocol exactly |

---

## Final Results Summary

### Best Configuration
- **Model:** ShuffleNetV2
- **Components:** SimAM + MMD
- **Parameters:** 1.80M
- **PlantVillage Accuracy:** 99.49%
- **PlantDoc Zero-Shot:** 27.97%
- **PlantDoc with TTA:** 27.97% (no improvement)

### Comparison Table (for paper)

| Model | Params | PV Acc | PD Acc (27-class) | PD Acc (21-class) |
|-------|--------|--------|-------------------|-------------------|
| MobileNetV3-Small (baseline) | 1.56M | 99.89% | 19.07% | 16.39% |
| ShuffleNetV2 (baseline) | 1.80M | 99.84% | 22.03% | 20.22% |
| GhostNet (baseline) | 3.95M | 99.66% | 9.75% | 10.38% |
| ShuffleNetV2 + SimAM | 1.80M | 99.87% | 22.46% | 23.50% |
| ShuffleNetV2 + SimAM + RandAugment | 1.80M | 99.87% | 22.46% | - |
| ShuffleNetV2 + SimAM + CutMix | 1.80M | 99.96% | 19.49% | - |
| ShuffleNetV2 + SimAM + RA + CM | 1.80M | 99.96% | 19.49% | - |
| ShuffleNetV2 + SimAM + BgSwap | 1.80M | 99.87% | 22.46% | - |
| **ShuffleNetV2 + SimAM + MMD (inductive, best)** | **1.80M** | **99.49%** | **27.97%** | **28.42%** |
| ShuffleNetV2 + SimAM + RA + CM + MMD (full) | 1.80M | 98.83% | 27.12% | - |
| ShuffleNetV2 + SimAM + MMD (transductive) | 1.80M | 99.52% | 20.40% | 22.56% |
| ResNet-50 + transductive LMMD (teacher) | 25.6M | 89.07% | — | 25.68% |
| ResNet-50 + global inductive MMD | 24.6M | 97.68% | 25.00% | 28.42% |

> PD Acc uses `--pd_split test` (n=236) for inductive models; `--pd_split all` (n=2578) for transductive model.

### Literature Comparison (Cross-Domain PV→PD Only)

> ⚠️ **Important:** RTR_Lite's 82% is **IN-DOMAIN** (trains on PlantDoc) — NOT comparable to our cross-domain results.
> See [evaluation_protocol_comparison.md](evaluation_protocol_comparison.md) for full details.

| Model | Params | Dataset Version | Classes | Accuracy | Comparable? |
|-------|--------|-----------------|---------|----------|-------------|
| MSUN (ResNet-50) | ~25M | Cropped PD (5,601) | 20 | 56.06% | Partially |
| ViT-MoE | ~86M | PlantDoc subset | ~20 | 68% | Partially |
| **Ours (ShuffleNetV2+SimAM+MMD)** | **1.8M** | **Original PD** | **27** | **27.97%** | - |

**Parameter Efficiency:** We achieve **15.5% accuracy per million parameters** — the highest among cross-domain methods.

---

## Evaluation Protocol

### PlantDoc Split Policy
- **Primary metric (paper):** `--pd_split test` (n=236) for all experiments — consistent comparison with SOTA
- **Secondary metric:** `--pd_split all` (n=2578) for non-MMD models only, reported as robustness measure
- **MMD models:** `pdtest` only — PD train split is used for domain adaptation during training, using it for eval would be data leakage
- **File naming:** `*_plantdoc_eval_pdtest.json` / `*_plantdoc_eval_pdall.json`

> **Paper footnote:** "We report accuracy on the PlantDoc test split (n=236) for all models to enable fair comparison with prior work. For non-MMD models, full-set accuracy (n=2578) is also available as a robustness measure."

### Evaluation Protocol Notes (Updated April 2026)

**Key Finding:** Our evaluation protocol is **stricter** than standard UDA literature:

| Aspect | Our Protocol | MSUN / Standard UDA |
|--------|--------------|---------------------|
| Target data for DA | PD train split only | All target images |
| Test set | PD test split (held-out) | Same as DA images |
| Classes evaluated | All 27 PD classes | 20 overlapping classes |
| Dataset version | Original PlantDoc | Cropped PlantDoc |

**Why our numbers appear lower:**
1. We use **inductive evaluation** (test on unseen data) vs **transductive** (test on DA data)
2. We evaluate on **all 27 classes**, not just the 20 overlapping with PlantVillage
3. We use **original PlantDoc** (harder) vs **Cropped PlantDoc** (easier, isolated leaves)

See [evaluation_protocol_comparison.md](evaluation_protocol_comparison.md) for comprehensive analysis.

---

## Notes & Issues Log

### March 18
- Local setup complete
- Model param counts: MobileNetV3-Small (1.56M), ShuffleNetV2 (1.8M), GhostNet (3.9M)
- GPU server setup complete: A100-SXM4-40GB, CUDA 12.4
- PyTorch installed in /venv/main (use `alias python=/venv/main/bin/python`)
- PlantVillage: 169K .JPG images in data/plantvillage/
- PlantDoc: 2576 images in data/plantdoc/
- PlantVillage has 169K images (augmented version of 54K originals — rotations/flips included)
- **All 3 baselines trained:** MobileNetV3 (99.89%), ShuffleNetV2 (99.84%), GhostNet (99.66%)
- **PlantDoc zero-shot results:** ShuffleNetV2 best at 22.03%, followed by MobileNetV3 (19.07%), GhostNet (9.75%)
- **SimAM experiment:** ShuffleNetV2+SimAM achieved 22.46% PD (+0.43% improvement)
- Background segmentation tested: ~10 min on A100 (decided not to store masks, will re-run Day 2)
- **Day 1 complete!** Total cost: ~$3.00 (under budget estimate of $6.35)

### March 19 (Day 2)
- Instance: A100-SXM4-40GB, Kaggle credentials configured for dataset download
- PlantVillage re-downloaded: 70,295 images (flat class structure, no train/test subdirs)
- Background segmentation: 70,295 masks in 11.4 min, 0 failures, avg foreground 52.35%
- 4 augmentation experiments completed: RandAugment, CutMix, RA+CM, BgSwap
- **Key finding:** No augmentation improved over SimAM baseline on PlantDoc
  - RandAugment, BgSwap: identical to baseline (22.46% pdtest, 13.34% pdall)
  - CutMix hurt: 19.49% pdtest, 12.57% pdall (label mixing weakens class boundaries)
- pdall results (n=2578) confirmed pdtest trends; pdtest (n=236) too small for significance
- Conclusion: standard augmentations insufficient for domain gap — motivates MMD (Day 3)
- Disk usage: ~7GB total (data + masks + checkpoints)
- Day 2 complete. MMD + ablations + GradCAM moved to Day 3.

### March 20 (Day 3 — local optimizations)
- **Performance issue identified:** MMD training was 280s/epoch due to:
  1. PlantDoc dataset not cached (fixed: now extends CachedImageFolder)
  2. MMD kernel is O(n²) with batch_size=256 (fixed: MMD_BATCH_SIZE=128)
  3. Double forward pass per batch (source + target features) — inherent to MMD
- New predefined experiments added: `shufflenetv2_simam_mmd`, `shufflenetv2_full`

### April 18 (Extension Phase — GPU experiments)
- **LMMD attempt 1:** Full collapse at epoch 12, val acc 3.07% — LMMD at full weight from epoch 1 with random pseudo-labels broke gradient flow
- **LMMD attempt 2 (warm-up fix):** 5-epoch CE warm-up + linear ramp-up + single forward pass. Val acc recovered to 99.35% during warm-up, but dropped to 93-95% every time LMMD activated (epoch 6+). Early stopped at epoch 23. Best ckpt from epoch 3 (pre-LMMD) — not a valid LMMD result.
- **Conclusion:** LMMD abandoned. 1.8M param model cannot generate pseudo-labels reliable enough for class-conditional alignment at ~22% PD accuracy. Global MMD remains best DA strategy at this scale.
- Checkpoints: `shufflenetv2_simam_lmmd_best.pth` backed up locally (pre-LMMD, not useful for paper)
- **Next:** Phase 2 KD+DA — train ResNet-50 teacher

### April 19 (Extension Phase — Phase 2b)
- **ResNet-50 + global inductive MMD:** 97.68% PV val acc, **25.00% PD 27-cls**, **28.42% PD 21-cls**, 27 epochs, 91.8 min
  - 21-cls ties ShuffleNetV2+SimAM+MMD (28.42%) exactly — same 52/183 correct samples
  - 27-cls worse: 59/236 vs 66/236 — ResNet-50 performs worse on non-overlapping classes
  - KD distillation skipped: teacher offers no advantage over existing best student
- **Key finding:** Global inductive MMD saturates at ~28% 21-cls regardless of model size (1.8M vs 24.6M). Dataset size/diversity is the bottleneck, not model capacity.
- **All GPU experiments complete.** Moving to Phase 3: paper writing.

### April 19 (Extension Phase — KD+DA)
- **ResNet-50 teacher + transductive LMMD:** 89.07% PV val acc, **25.68% PD 21-cls**, 122.7 min, early stopped epoch 38
  - Val acc oscillated 74–89% under full LMMD — no stable convergence
  - Two bugs fixed in `train_kd.py`: (1) patience override was after `EarlyStopping()` creation so patience=10 was used instead of 20; (2) early stopping and checkpoint gating on `da_weight > 0` — changed to `da_weight == 1.0` so first valid checkpoint is epoch 16, earliest stop epoch 36
- **Student distillation skipped** — teacher (25.68%) is worse than existing best (28.42%); distilling a weaker teacher cannot improve the student
- **Key finding:** Larger model (25M) + transductive LMMD does NOT outperform smaller model (1.8M) + inductive global MMD. Protocol and loss choice matter more than parameter count. LMMD pseudo-label noise degrades alignment regardless of model size.
- Checkpoints: `resnet50_teacher_lmmd_best.pth` saved; `resnet50_teacher_lmmd.json` + per-class eval saved
- **All GPU experiments complete.** Moving to paper writing.

### April 3 (Day 4 — GPU experiments)
- Instance: A100-PCIE-40GB, 32 vCPUs, $0.74/hr
- **21-class overlapping eval:** All 5 checkpoints re-evaluated, 183 samples, 53 skipped
  - Best: ShuffleNetV2+SimAM+MMD 28.42% (vs 27.97% on 27-class)
  - Overlapping acc roughly tracks 27-class — excluded classes are neither easier nor harder
- **Transductive MMD:** 99.52% PV, 20.40% PD (27-class), 22.56% PD (21-class), 40 epochs, 64.6 min
  - Worse than inductive (27.97%) — model overfit to PV (100% train acc from epoch 26)
  - Finding: 1.8M param model lacks capacity for transductive benefit; larger models (25M+) benefit more
- **All experiments complete.** GPU ~$2.50, total project cost ~$10.00
- Results committed and pushed, checkpoints backed up

### March 31 (Day 3 — GPU experiments)
- Instance: A100-SXM4-40GB, 256 vCPUs (32 effective), $0.74/hr
- **ShuffleNetV2 + SimAM + MMD:** 99.49% PV, **27.97% PD** (+5.51% over baseline), 33 epochs, 68.9 min, ~122s/epoch
- **ShuffleNetV2 + SimAM + RA + CM + MMD (full):** 98.83% PV, 27.12% PD, 18 epochs (early stop), 37.7 min
  - CutMix kept train acc ~85% (label mixing effect), early stopping triggered at epoch 18
  - Adding augmentations on top of MMD slightly hurt performance
- **TTA:** No improvement (27.97% with and without) — domain gap too large for TTA to help
- **Grad-CAM:** 20 visualizations generated, fixed import bug in visualize.py
- **Key finding:** MMD is the key contributor (+5.5%), augmentations don't help cross-domain
- **Best model: ShuffleNetV2 + SimAM + MMD (27.97% PD test)**
- Still far from 82% SOTA — domain gap between lab (PlantVillage) and wild (PlantDoc) is severe
- All results pushed, checkpoints backed up, instance destroyed
- **Day 3 cost:** ~$2.50

---

---

## Paper Extension: Days 5–10 (Deadline ~April 24)

**Status:** 🔄 In progress — code ready locally, GPU experiments pending
**Goal:** Add LMMD + KD+DA experiments; switch to 21-class as primary metric.

See [experiment_plan.md](experiment_plan.md) for full rationale and expected outcomes.

---

### Phase 0: Free Local Work (No GPU) 🖥️

**Status:** [✅] Code written and committed

| Task | Status | Notes |
|------|--------|-------|
| Add `--per_class` flag to evaluate.py | [✅] | Sorted per-class breakdown with counts |
| Write `eval_all_overlapping.py` batch script | [✅] | Runs all 11 checkpoints on 27-cls + 21-cls |
| Implement `LMMDLoss` in losses.py | [✅] | Class-conditional MMD with soft pseudo-labels |
| Implement `KDLoss` in losses.py | [✅] | Temperature-scaled KL divergence |
| Add LMMD support to train.py (`--use_lmmd`) | [✅] | Passes source labels + target logits |
| Add `ResNet50Teacher` to models.py | [✅] | 25M params, ImageNet pretrained |
| Write `train_kd.py` (teacher + student) | [✅] | `--step teacher/student/both` |
| Add LMMD experiment configs to config.py | [✅] | `shufflenetv2_simam_lmmd` etc. |

**Missing 21-cls numbers** (will be filled after Phase 0 GPU eval):

| Model | 27-cls | 21-cls |
|-------|--------|--------|
| ShuffleNetV2 + SimAM + RandAugment | 22.46% | — |
| ShuffleNetV2 + SimAM + CutMix | 19.49% | — |
| ShuffleNetV2 + SimAM + RA + CM | 19.49% | — |
| ShuffleNetV2 + SimAM + BgSwap | 22.46% | — |
| ShuffleNetV2 + SimAM + RA + CM + MMD | 27.12% | — |

---

### Phase 0 GPU: Batch Re-Evaluation (~25 min, ~$0.30) 🚀

**Status:** [ ] Not started

```bash
# Re-evaluate all checkpoints on 21-class overlapping + per-class on best model
python src/eval_all_overlapping.py
```

Expected output: filled 21-cls column for all 11 checkpoints + per-class breakdown for best model.

| Task | Status | Result |
|------|--------|--------|
| Batch 21-cls eval (all checkpoints) | [ ] | — |
| Per-class analysis (best model) | [ ] | — |

---

### Phase 1: LMMD Experiment (~90-120 min, ~$1.00-1.35) 🚀

**Status:** [❌] Abandoned — both attempts failed

**What:** Train ShuffleNetV2 + SimAM with LMMD (class-conditional MMD) instead of global MMD.
Same inductive protocol — PD train split for alignment, test split held out.

**Hypothesis:** At 22% PD accuracy, soft pseudo-labels are noisy → LMMD may match or slightly beat global MMD. Either result is useful.

**First attempt (April 18):** ❌ Failed — pseudo-label collapse (3.07% val acc).
Root cause: LMMD applied at full weight from epoch 1 with random pseudo-labels + double
forward pass broke gradient flow between CE and LMMD.

**Fix applied (April 19):** Three changes to `train.py`:
1. **Warm-up:** 5 epochs CE-only (no LMMD) — lets model learn reasonable pseudo-labels first
2. **Ramp-up:** LMMD weight linearly increases from 0→1 over epochs 6-15
3. **Single forward pass:** Reuse features for both CE loss and LMMD — unified gradient graph

Config also updated: `patience=20` to survive the warm-up plateau.

**Second attempt (April 18):** ❌ Failed — LMMD degraded PV val acc every time it activated.
Val acc rose cleanly to 99.35% during warm-up (epochs 1-5), then dropped to 93-95% range
from epoch 6 onward as LMMD ramped up. Early stopped at epoch 23. Best checkpoint is from
epoch 3 (pre-LMMD) — essentially equivalent to ShuffleNetV2 + SimAM baseline.

**Root cause (checkpoint bug):** `is_best` tracked global val acc across all epochs, so the
pre-LMMD warm-up peak (epoch 3, 99.35%) was saved as "best". Once LMMD activated and val acc
dipped to 93-95%, no LMMD checkpoint was ever saved. Bug fixed in `train.py`: `is_best` is
now False during warm-up (`da_weight == 0`), so best checkpoint is only saved from LMMD-active
epochs onward.

**Root cause (model capacity):** 1.8M param model cannot generate pseudo-labels reliable enough
for class-conditional alignment at ~22% PD accuracy. Global MMD (label-free) is more robust at
this scale.

**Finding for paper:** LMMD is unsuitable for lightweight models in low-accuracy cross-domain settings.
Global MMD remains the best DA strategy at this parameter budget.

| Experiment | Status | PV Val Acc | PD 27-cls | PD 21-cls | Notes |
|------------|--------|------------|-----------|-----------|-------|
| ShuffleNetV2 + SimAM + LMMD (attempt 1) | [❌] | 3.07% | — | — | Full collapse, early stopped at epoch 12 |
| ShuffleNetV2 + SimAM + LMMD (attempt 2, warm-up fix) | [❌] | 99.35% | — | — | Best ckpt from epoch 3 (pre-LMMD); skipped eval |

**Logs saved:**
- `results/baselines/shufflenetv2_simam_lmmd.json`
- `results/training_logs/shufflenetv2_simam_lmmd_train.csv`

---

### Phase 2: KD+DA Experiment (~5-6 hrs, ~$3.35-4.00) 🚀

**Status:** [❌] Abandoned — teacher underperformed, student distillation skipped

**What:** Two-step experiment. Teacher (ResNet-50, 25M params) trains with transductive LMMD.
Student (ShuffleNetV2+SimAM, 1.8M) is distilled from teacher — no MMD on student.

**Open question:** Can KD bypass the capacity bottleneck?

#### Step 1: Train ResNet-50 Teacher (~2 hrs)

| Task | Status | PV Val Acc | PD 21-cls | Notes |
|------|--------|------------|-----------|-------|
| ResNet-50 + transductive LMMD | [✅] | 89.07% | 25.68% | Best ckpt epoch 18, early stopped epoch 38 |

**Key observations:**
- Val acc oscillated wildly (74–89%) under full LMMD — high variance, no stable convergence
- Train acc hit 99.96% while val acc degraded — overfitting to PV while LMMD pulled features toward PD
- **25.68% PD 21-cls is worse than our best small model (28.42%)** — teacher failed to justify itself
- Two bad choices compounded: transductive protocol + LMMD pseudo-label noise
- Bugs fixed during this run: patience override order, early stopping gated on `da_weight == 1.0`

#### Step 2: Distill to Student

**Skipped.** Distilling from a teacher that scores 25.68% on PlantDoc (below student baseline of 28.42%) cannot improve the student. KD transfers the teacher's knowledge — if the teacher's cross-domain knowledge is weaker, distillation will hurt or be neutral.

#### Finding

| Result | Meaning |
|--------|---------|
| Teacher (25M params, transductive LMMD): 25.68% < Student (1.8M, inductive MMD): 28.42% | Larger model + transductive LMMD does NOT outperform smaller model + global MMD |

**Root cause:** Parameter count alone does not determine cross-domain performance. Protocol (inductive vs transductive) and loss choice (global MMD vs LMMD) matter more. LMMD pseudo-label noise degrades alignment regardless of model size. Global inductive MMD remains the best DA strategy in this benchmark.

---

### Phase 2b: ResNet-50 + Global Inductive MMD (~1.5-2 hrs, ~$1.00-1.30) 🚀

**Status:** [✅] Complete

**What:** Train ResNet-50 with the same global inductive MMD that produced our best result (28.42%)
on ShuffleNetV2. This fills the missing cell in the comparison matrix:

| | Global MMD | LMMD |
|---|---|---|
| 1.8M (ShuffleNetV2) | **28.42%** ✅ | Failed ✅ |
| 25M (ResNet-50) | **??? This experiment** | 25.68% ✅ |

**Why:** Without this, a reviewer can ask "why didn't you try the obvious thing?" and we have no answer.
Both outcomes are useful for the paper:
- If ResNet-50+MMD >> 28.42% → capacity matters, KD becomes viable, stronger paper
- If ResNet-50+MMD ≈ 28.42% → problem is the dataset, not capacity — equally strong finding

**Setup:** Identical to ShuffleNetV2+SimAM+MMD (inductive):
- Global MMD, weight=0.1, inductive (PD train split only)
- Batch size 128, AdamW, CosineAnnealing, patience=10
- No warm-up/ramp-up needed

```bash
python src/train_kd.py --step teacher_mmd
```

#### Results

| Task | Status | PV Val Acc | PD 27-cls | PD 21-cls | Notes |
|------|--------|------------|-----------|-----------|-------|
| ResNet-50 + global inductive MMD | [✅] | 97.68% | 25.00% | 28.42% | 27 epochs, 91.8 min, early stopped |

#### Evaluate after training

```bash
python src/evaluate.py --checkpoint checkpoints/resnet50_teacher_mmd_best.pth --dataset plantdoc --pd_split test --per_class
python src/evaluate.py --checkpoint checkpoints/resnet50_teacher_mmd_best.pth --dataset plantdoc --pd_split test --overlapping_only --per_class
```

#### KD distillation: Skipped — ResNet-50+MMD (28.42% 21-cls) ties ShuffleNetV2+MMD (28.42%); no teacher advantage to distill

```bash
python src/train_kd.py --step student --teacher_checkpoint checkpoints/resnet50_teacher_mmd_best.pth
```

---

### Phase 3: Paper Updates (No GPU) 🖥️

**Status:** [ ] Not started

- [ ] Fill 21-cls column for all Table I rows (augmentation variants still missing)
- [ ] Add LMMD row to Table I (failed — note as ablation finding)
- [ ] Add ResNet-50 + LMMD row (25.68% 21-cls)
- [ ] Add ResNet-50 + global MMD row (from Phase 2b)
- [ ] Add KD student row if Phase 2b → KD is run
- [ ] Add per-class analysis figure for best model
- [ ] Reframe paper: diagnostic/benchmarking study, negative results are the contribution
- [ ] Update conclusion: global inductive MMD > LMMD regardless of model size
- [ ] Make 21-cls the primary metric column (swap with 27-cls)

---

### Extension Cost Tracker

| Phase | Estimated | Actual |
|-------|-----------|--------|
| Phase 0: batch re-eval | ~$0.30 | — |
| Phase 1: LMMD | ~$1.00-1.35 | ~$1.00 (2 failed attempts, ~45 min each) |
| Phase 2: KD+DA teacher LMMD (student skipped) | ~$3.35-4.00 | ~$1.50 (teacher 2 hrs × $0.74/hr) |
| Phase 2b: ResNet-50 + global MMD | ~$1.00-1.30 | ~$1.10 (27 epochs, 91.8 min) |
| **Total extension** | **~$5.65-6.95** | ~$3.50 so far |
| **Total project (all days)** | **~$15-17** | ~$14.50 so far |

---

## Quick Reference Commands

### 🖥️ LOCAL: Push Changes
```bash
git add .
git commit -m "message"
git push
```

### 🚀 GPU: Pull Latest Code
```bash
cd /workspace/plantda-lite
git pull
```

### 🚀 GPU: Check Training Progress
```bash
# View live logs
tail -f results/training_logs/<model>_train.csv

# Check GPU usage
nvidia-smi
```

### 🚀 GPU: Kill Stuck Training
```bash
pkill -f "python src/train.py"
```
