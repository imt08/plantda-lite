# Experiment Tracker

**Last Updated:** 2026-03-18 (evening)
**Current Phase:** Day 1 - Baseline Training In Progress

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
| ShuffleNetV2 | [🔄] | - | - | [🔄] |
| GhostNet | [ ] | - | - | [ ] |

### 🚀 GPU: Zero-Shot PlantDoc Evaluation
After baselines complete, evaluate on PlantDoc:

```bash
python src/evaluate.py --checkpoint checkpoints/mobilenetv3_small_best.pth --dataset plantdoc
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_best.pth --dataset plantdoc
python src/evaluate.py --checkpoint checkpoints/ghostnet_best.pth --dataset plantdoc
```

| Model | Status | PlantDoc Acc | Notes |
|-------|--------|--------------|-------|
| MobileNetV3-Small | [ ] | - | |
| ShuffleNetV2 | [ ] | - | |
| GhostNet | [ ] | - | |

**Best baseline model:** _____________ (use this for SimAM experiments)

### 🚀 GPU: SimAM Experiments
After identifying best baseline:

```bash
python src/train.py --model mobilenetv3_small --use_simam --epochs 50
# Or whichever was the best baseline
```

| Model | Status | PV Val Acc | PD Zero-Shot | Improvement |
|-------|--------|------------|--------------|-------------|
| Best + SimAM | [ ] | - | - | - |

### 🚀 GPU: Background Segmentation (Evening/Overnight)
```bash
python src/segment_backgrounds.py
```

| Task | Status | Notes |
|------|--------|-------|
| Run segmentation | [ ] | Script ready: `python src/segment_backgrounds.py` |
| Masks saved | [ ] | Output: data/plantvillage_masks/ (~18 min on A100) |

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

- [ ] Results committed and pushed
- [ ] Checkpoints backed up
- [ ] Instance destroyed

---

## Day 2: March 19

### 🚀 GPU: Server Restore (First 15 min)
```bash
git clone https://github.com/imt08/plantda-lite.git /workspace/plantda-lite
cd /workspace/plantda-lite
./setup.sh

# Restore checkpoints from Google Drive
rclone copy gdrive:plantda-lite/checkpoints/ checkpoints/
```

| Task | Status |
|------|--------|
| Repo cloned | [ ] |
| Data downloaded | [ ] |
| Checkpoints restored | [ ] |

### 🚀 GPU: Augmentation Experiments
```bash
python src/train.py --model <BEST_MODEL> --use_simam --use_randaugment --epochs 50
python src/train.py --model <BEST_MODEL> --use_simam --use_cutmix --epochs 50
python src/train.py --model <BEST_MODEL> --use_simam --use_randaugment --use_cutmix --epochs 50
```

| Experiment | Status | PV Val Acc | PD Zero-Shot |
|------------|--------|------------|--------------|
| Best + SimAM + RandAugment | [ ] | - | - |
| Best + SimAM + CutMix | [ ] | - | - |
| Best + SimAM + RA + CM | [ ] | - | - |
| Best + SimAM + BgSwap | [ ] | - | - |

### 🖥️ LOCAL: Implement MMD Loss (if not done)
- [ ] Write MMD loss module in src/losses.py
- [ ] Test locally with debug mode
- [ ] Push to GitHub

### 🚀 GPU: MMD Domain Adaptation
```bash
python src/train.py --model <BEST_MODEL> --use_simam --use_mmd --epochs 50
python src/train.py --model <BEST_MODEL> --use_simam --use_randaugment --use_cutmix --use_mmd --epochs 50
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

### 🚀 GPU: End of Day 2
- [ ] Results committed and pushed
- [ ] Checkpoints backed up
- [ ] Instance destroyed

---

## Day 3: March 20

### 🚀 GPU: Final Experiments (2-3 hrs)
```bash
# TTA evaluation
python src/evaluate.py --checkpoint checkpoints/full_model_best.pth --dataset plantdoc --tta

# Grad-CAM visualizations
python src/visualize.py --checkpoint checkpoints/full_model_best.pth --output results/figures/gradcam/
```

| Task | Status | Result |
|------|--------|--------|
| TTA evaluation | [ ] | Acc: - |
| Grad-CAM figures | [ ] | Saved to results/figures/ |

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

## Final Results Summary

### Best Configuration
- **Model:**
- **Components:**
- **Parameters:**
- **PlantVillage Accuracy:**
- **PlantDoc Zero-Shot:**
- **PlantDoc with TTA:**

### Comparison Table (for paper)

| Model | Params | PV Acc | PD Acc | PD+TTA |
|-------|--------|--------|--------|--------|
| MobileNetV3-Small (baseline) | 1.5M | - | - | - |
| ShuffleNetV2 (baseline) | 1.8M | - | - | - |
| GhostNet (baseline) | 3.9M | - | - | - |
| Ours (full model) | - | - | - | - |
| RTR_Lite_MobileNetV2 (SOTA) | ~3.5M | - | 82% | - |

---

## Evaluation Protocol

### PlantDoc Split Policy
- **Primary metric (paper):** `--pd_split test` (n=236) for all experiments — consistent comparison with SOTA
- **Secondary metric:** `--pd_split all` (n=2578) for non-MMD models only, reported as robustness measure
- **MMD models:** `pdtest` only — PD train split is used for domain adaptation during training, using it for eval would be data leakage
- **File naming:** `*_plantdoc_eval_pdtest.json` / `*_plantdoc_eval_pdall.json`

> **Paper footnote:** "We report accuracy on the PlantDoc test split (n=236) for all models to enable fair comparison with prior work. For non-MMD models, full-set accuracy (n=2578) is also available as a robustness measure."

---

## Notes & Issues Log

### March 18
- Local setup complete
- Model param counts: MobileNetV3-Small (1.56M), ShuffleNetV2 (1.8M), GhostNet (3.9M)
- GPU server setup complete: A100-SXM4-40GB, CUDA 12.4
- PyTorch installed in /venv/main (use `alias python=/venv/main/bin/python`)
- PlantVillage: 169K .JPG images in data/plantvillage/
- PlantDoc: 2576 images in data/plantdoc/
- Baseline training started: MobileNetV3-Small showing 97.82% val acc at epoch 2 (~1 min/epoch)
- MobileNetV3-Small baseline DONE: 99.89% val acc, 40 epochs, 40 min
- PlantVillage has 169K images (augmented version of 54K originals — rotations/flips included)

### March 19
(Add notes here)

### March 20
(Add notes here)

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
