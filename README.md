# Lightweight Domain-Adaptive Plant Disease Detection

First systematic evaluation of lightweight models (<5M params) with domain adaptation on PlantVillage→PlantDoc benchmark.

## Paper

**Target:** ICETCI 2026 (IEEE)
**Deadline:** March 20, 2026

## Key Contributions

- Lightweight backbone (MobileNetV3-Small/GhostNet) + SimAM attention
- Domain adaptation via MMD loss for PlantVillage→PlantDoc transfer
- Aggressive augmentation: RandAugment + CutMix + Background swap
- Test-time augmentation for inference boost

## Project Structure

```
├── docs/                    # Documentation
│   ├── implementation_plan.md
│   ├── literature_review.md
│   └── conference_info.md
├── src/                     # Source code
├── data/                    # Datasets (gitignored)
├── checkpoints/             # Model checkpoints (gitignored)
├── results/                 # Experiment results
└── paper/                   # IEEE paper drafts
```

## Setup

```bash
# Install dependencies
pip install torch torchvision albumentations timm grad-cam wandb

# Download datasets via Kaggle
kaggle datasets download -d vipoooool/new-plant-diseases-dataset
```

## Datasets

- **PlantVillage:** 54K images, 38 classes (controlled lab conditions)
- **PlantDoc:** 2.6K images, 27 classes (real field conditions)
