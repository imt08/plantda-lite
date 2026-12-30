# PlantDA-Lite: Lightweight Domain Adaptation for Plant Disease Detection

Code and results for the paper **"Lightweight Domain Adaptation for Plant Disease Detection: A Systematic Study of Sub-5M Parameter Models on PlantVillage→PlantDoc Transfer"**, published at ICETCI 2026 (IEEE).

- Paper: [IEEE Xplore](https://ieeexplore.ieee.org/document/11710606) · DOI [10.1109/ICETCI71772.2026.11710606](https://doi.org/10.1109/ICETCI71772.2026.11710606)
- Author: Mahendra Garapati (independent research)

## The problem

Plant disease classifiers trained on lab photos (PlantVillage) reach 99%+ accuracy, but collapse on real field photos (PlantDoc). Models meant for cheap phones and edge devices in the field need to be small, yet unsupervised domain adaptation (UDA) had not been studied for models under 5M parameters. This project asks which techniques actually help small models transfer from lab to field, under a strict held-out **inductive** protocol (the PlantDoc test images are never seen during training).

## What was tested

Fourteen model variants in one pipeline:

- **Backbones:** MobileNetV3-Small (1.56M), ShuffleNetV2 (1.80M), GhostNet (3.95M), plus a ResNet-50 (25M) scale-up
- **Attention:** SimAM (parameter-free)
- **Augmentation:** RandAugment, CutMix, background swapping
- **Alignment:** global MMD and class-conditional LMMD
- **Protocols:** inductive and transductive

## Key results (PlantDoc test accuracy, from the paper)

| Model | 27 classes | 21 overlapping classes |
|---|---|---|
| Best lightweight baseline | 22.46% | |
| **ShuffleNetV2 + SimAM + global MMD (inductive), 1.8M params** | **27.97%** (+5.5 points) | **28.42%** |
| Same model, transductive MMD | 20.40% | |
| ResNet-50 + global MMD (inductive), 25M params | 25.00% | 28.42% |
| ResNet-50 + LMMD (transductive) | | 25.68% |

![Ablation study: PlantDoc accuracy on the 21 overlapping classes for all 14 configurations](results/figures/fig_ablation_bar.png)

*All 14 configurations on the 21 overlapping classes. Global inductive MMD (dark blue) lifts the 1.8M ShuffleNetV2 to 28.42%, which the 25M ResNet-50 matches but does not exceed.*

Findings:

- **Global inductive MMD gives a +5.5-point gain** over the best lightweight baseline (27 classes).
- **Standard augmentations don't help** cross-domain; CutMix makes it worse.
- **Transductive alignment hurts at small scale:** the 1.8M model saturates on PlantVillage and has no capacity left to align to the target.
- **A 14× larger ResNet-50 matches but does not exceed** the 1.8M model on the 21-class subset, which points to the target data, rather than model size, as the limit. This is an interpretation from single runs on one benchmark pair.
- Class-conditional alignment (LMMD) degraded classification at both scales.

See the paper for the full tables, the protocol and the discussion.

## Repository layout

```
src/        training, evaluation, models, losses, augmentations, figures
results/    metrics (JSON), training logs and Grad-CAM figures used in the paper
docs/       working notes from the project (plans, experiment tracker, literature notes)
setup.sh    environment and dataset setup
```

The `docs/` folder holds working notes written during the project, so some early numbers and plans there differ from the final paper. **The paper is the authoritative source for results.**

## Running it

```bash
pip install -r requirements.txt
bash setup.sh          # downloads PlantVillage (Kaggle API) and PlantDoc (GitHub), then checks the setup

# Best lightweight configuration (ShuffleNetV2 + SimAM + global inductive MMD)
python src/train.py --model shufflenetv2 --use_simam --use_mmd

# Evaluate on PlantDoc (all 27 classes, then the 21 overlapping classes)
python src/evaluate.py --checkpoint checkpoints/<checkpoint>.pth --dataset plantdoc
python src/evaluate.py --checkpoint checkpoints/<checkpoint>.pth --dataset plantdoc --overlapping_only
```

Predefined experiment configurations are listed in `src/config.py` and can be run with `python src/train.py --experiment <name>`. Datasets and checkpoints are not included in the repository. The experiments in the paper were run on an NVIDIA A100.

## Datasets

- PlantVillage (lab images), downloaded via Kaggle
- PlantDoc (field images; Singh et al., 2020): https://github.com/pratikkayal/PlantDoc-Dataset

The datasets are not redistributed here; please follow their own licences.

## Citation

```
M. Garapati, "Lightweight Domain Adaptation for Plant Disease Detection: A Systematic Study of
Sub-5M Parameter Models on PlantVillage–PlantDoc Transfer," ICETCI 2026 (IEEE),
doi: 10.1109/ICETCI71772.2026.11710606.
```

## Licence

The code is released under the [MIT License](LICENSE). The paper itself is published by IEEE and is not included in this repository.
