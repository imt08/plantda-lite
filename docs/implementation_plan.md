# Implementation Plan: Lightweight Domain-Adaptive Plant Disease Detection

**Target Conference:** ICETCI 2026
**Original Deadline:** March 20, 2026 → **Extended to ~April 24, 2026**
**Budget:** ~$50 USD

> ✅ **Status (April 2026):** Original 3-day experiments complete. Paper drafted.
> Now in **extension phase** — adding LMMD + KD+DA experiments.
> - New scripts: `src/eval_all_overlapping.py`, `src/train_kd.py`
> - New losses: `LMMDLoss`, `KDLoss` in `src/losses.py`
> - New model: `ResNet50Teacher` in `src/models.py`
> - Primary metric switched to **21-class overlapping (n=183)**
> - See [experiment_tracker.md](experiment_tracker.md) for GPU session plan and pending tasks.

---

## Core Research Contribution

**First systematic evaluation of a lightweight model (<5M params) with domain adaptation on PlantVillage→PlantDoc benchmark.**

Combining:
- Lightweight backbone (MobileNetV3-Small or GhostNet)
- Zero-parameter attention (SimAM)
- Aggressive augmentation (RandAugment + CutMix)
- Background segmentation augmentation
- MMD-based domain adaptation
- Test-time augmentation (TTA)

**Target:** ~~Beat or match the 82% PlantDoc barrier set by RTR_Lite_MobileNetV2~~

> ⚠️ **Updated (April 2026):** RTR_Lite's 82% is **IN-DOMAIN** (trains on PlantDoc) — not a valid comparison for cross-domain transfer. See [evaluation_protocol_comparison.md](evaluation_protocol_comparison.md) for details. Fair comparison targets are MSUN (56% on Cropped PD, 25M params) and ViT-MoE (68% on PD subset, 86M params).

---

## 3-Day Timeline

### Day 1: March 18 (Full Day)
**Goal: Baselines + Attention + Background Preprocessing**

| Task | Time | Details |
|------|------|---------|
| Dataset setup | 1-2 hrs | Download PlantVillage (54K), PlantDoc (2.6K), set up data loaders |
| Train 3 baselines on PlantVillage | 4-5 hrs | MobileNetV3-Small, GhostNet, ShuffleNetV2 (50 epochs, early stopping) |
| Evaluate zero-shot on PlantDoc | 30 min | Record baseline cross-domain accuracy |
| Add SimAM to best baseline | 1-2 hrs | Zero-parameter attention integration |
| Retrain with SimAM | 1-2 hrs | Compare against baseline |
| **Evening/Overnight:** Background segmentation | 2-3 hrs | Run U2Net/DeepLabV3 on PlantVillage, create augmented dataset |

**Day 1 Deliverables:**
- Baseline results table (3 models × PV accuracy × PD zero-shot accuracy)
- SimAM comparison
- Background-segmented dataset ready for Day 2

---

### Day 2: March 19 (Full Day)
**Goal: Domain Adaptation + Augmentation + Ablations**

| Task | Time | Details |
|------|------|---------|
| Implement RandAugment + CutMix | 1-2 hrs | Use torchvision/albumentations |
| Implement background swap augmentation | 1 hr | Use pre-computed masks from Day 1 |
| Retrain best model with full augmentation | 2-3 hrs | RandAugment + CutMix + Background swap |
| Implement MMD loss | 2-3 hrs | Feature alignment between PV and unlabeled PD |
| Train with MMD (unsupervised DA) | 2-3 hrs | Best model + augmentation + MMD |
| Ablation runs | 2 hrs | Each component individually + combinations |

**Day 2 Deliverables:**
- Full ablation table
- Best performing configuration identified
- Training curves and metrics logged

---

### Day 3: March 20 (Submission Day)
**Goal: Final Experiments + Paper Writing + Submission**

| Task | Time | Details |
|------|------|---------|
| Test-time augmentation (TTA) | 1 hr | Evaluate with 5-10 augmented inference passes |
| Grad-CAM visualizations | 1 hr | Generate explainability figures for paper |
| Paper writing | 6-8 hrs | All sections (use survey papers for related work) |
| IEEE formatting | 1 hr | Apply IEEE conference template |
| Final review + submission | 1 hr | EDAS portal upload |

**Day 3 Deliverables:**
- Submitted paper on EDAS
- All code and results saved

---

## Training Time & Cost Estimates

### Per-Model Training Time (PlantVillage, ~54K images, 50 epochs with early stopping)

**Training Strategy:** 50 epochs max with early stopping (patience=10). Models typically converge at 25-35 epochs with pretrained weights.

| Model | Params | Est. Time (V100/A100) |
|-------|--------|----------------------|
| MobileNetV3-Small | 2.5M | 40-60 min |
| GhostNet | 5.2M | 60-80 min |
| ShuffleNetV2 | 1.4M | 35-50 min |

### Total GPU Hours Breakdown

| Phase | # Runs | Est. Hours |
|-------|--------|------------|
| 3 baselines | 3 | 3 hrs |
| SimAM variants | 2 | 2 hrs |
| Augmentation experiments | 3 | 3 hrs |
| MMD training | 2 | 2.5 hrs |
| Ablations | 4 | 4 hrs |
| Background segmentation (preprocessing) | 1 | 1.5 hrs |
| **Total** | | **~16-18 GPU hours** |

---

## Cost-Optimized Workflow (Vast.ai A100 @ $0.67/hr)

### Key Principles
1. **Do coding/debugging locally** - no GPU cost
2. **Only rent A100 when actually training**
3. **Push to GitHub before destroying instance**
4. **Use Kaggle CLI for fast dataset re-download**
5. **Destroy instance overnight if no training running**

### Before You Start (Local - $0)
- Set up GitHub repo for code
- Write/debug training scripts locally
- Prepare Kaggle API credentials (`~/.kaggle/kaggle.json`)

### Daily Workflow

#### Day 1: March 18

| Task | Where | Duration | Cost |
|------|-------|----------|------|
| Final code prep, debugging | Local | 1-2 hrs | $0 |
| **Rent A100** | Vast.ai | - | - |
| Setup: clone repo, download datasets | A100 | 30 min | $0.35 |
| Train 3 baselines + SimAM | A100 | 5-6 hrs | $4.00 |
| Start background segmentation | A100 | 3 hrs | $2.00 |
| **Destroy after segmentation completes** | - | - | - |
| **Day 1 Total** | | ~9 hrs | **~$6.35** |

#### Day 2: March 19

| Task | Where | Duration | Cost |
|------|-------|----------|------|
| **Rent A100** | Vast.ai | - | - |
| Restore: clone repo, download data | A100 | 30 min | $0.35 |
| Augmentation + MMD experiments | A100 | 6-7 hrs | $4.70 |
| Ablation runs | A100 | 3 hrs | $2.00 |
| Push results to GitHub | A100 | 10 min | - |
| **Destroy instance** | - | - | - |
| **Day 2 Total** | | ~10 hrs | **~$7.05** |

#### Day 3: March 20

| Task | Where | Duration | Cost |
|------|-------|----------|------|
| **Rent A100** | Vast.ai | - | - |
| Restore + TTA evaluation | A100 | 1.5 hrs | $1.00 |
| Grad-CAM visualizations | A100 | 1 hr | $0.67 |
| Download all results locally | A100 | 15 min | - |
| **Destroy instance** | - | - | - |
| Paper writing | Local | 6-8 hrs | $0 |
| IEEE formatting + submission | Local | 2 hrs | $0 |
| **Day 3 Total** | | ~3 GPU hrs | **~$2.00** |

### Total Cost Summary

| Day | GPU Hours | Cost |
|-----|-----------|------|
| Day 1 | ~9 hrs | $6.35 |
| Day 2 | ~10 hrs | $7.05 |
| Day 3 | ~3 hrs | $2.00 |
| **Total** | **~22 hrs** | **~$15-18** |

**Savings vs running 24/7: ~$10-13**

---

### Instance Lifecycle Commands

**End of session (before destroying):**
```bash
# Push code and results to GitHub
cd /workspace
git add .
git commit -m "Day X progress - all results"
git push

# Download important files locally (run from YOUR machine)
scp -P PORT -r root@IP:/workspace/checkpoints ./local_backup/
scp -P PORT -r root@IP:/workspace/results ./local_backup/
```

**Start of new session (after re-renting):**
```bash
# Clone your repo
git clone https://github.com/YOUR_USERNAME/plant-disease-project /workspace

# Download datasets (fast via Kaggle)
pip install kaggle
kaggle datasets download -d vipoooool/new-plant-diseases-dataset -p /workspace/data
unzip /workspace/data/new-plant-diseases-dataset.zip -d /workspace/data/

# Restore checkpoints if needed
# (upload from local or use cloud storage)
```

---

### Old Cost Estimate (for reference)

| Platform | GPU | Price/hr | Total Cost |
|----------|-----|----------|------------|
| Google Colab Pro | A100 | ~$0.15/unit | ~$12-18 |
| Lambda Labs | A100 | $1.10/hr | ~$18-22 |
| Vast.ai (24/7) | A100 | $0.67/hr | ~$28 |
| **Vast.ai (optimized)** | A100 | $0.67/hr | **~$15-18** |

---

## Techniques We're Using

| Technique | Complexity | Expected Impact | Implementation |
|-----------|------------|-----------------|----------------|
| **SimAM** | Low | +1.7-2.5% | Zero parameters, simple module insertion |
| **RandAugment** | Low | +2-5% generalization | torchvision built-in |
| **CutMix** | Low | +1-3% | Standard implementation |
| **Background augmentation** | Medium | ~12% on cluttered images | Pre-computed masks + random swap |
| **MMD loss** | Low | +10-15% cross-domain | Add loss term to training |
| **Test-time augmentation** | Zero training cost | +1-3% | Inference-time only |

---

## Evaluation Protocol

### PlantDoc Split Policy
- **Primary metric (paper):** `--pd_split test` (n=236) for all experiments
  - Consistent comparison with SOTA (68% ViT-MoE benchmark uses test split)
  - Use this for all numbers in the ablation table and final results
- **Secondary metric:** `--pd_split all` (n=2578) for non-MMD models only
  - Reported as supplementary robustness measure, not for SOTA comparison
- **MMD models: `pdtest` only**
  - PD `train` split is used as unlabeled target domain during MMD training
  - Evaluating on PD `train` would be data leakage — never do this
  - `get_unlabeled_plantdoc_loader` is hardcoded to use `split="train"` ✓

> **Paper footnote:** "We report accuracy on the PlantDoc test split (n=236) for all models to enable fair comparison with prior work. For non-MMD models, full-set accuracy (n=2578) is also available as a robustness measure."

### Protocol Comparison with Literature (Updated April 2026)

Our protocol is **stricter** than standard UDA literature:

| Aspect | Our Protocol | MSUN / Standard UDA |
|--------|--------------|---------------------|
| Target data for DA | PD train split only | All target images |
| Test set | PD test split (held-out) | Same as DA images (transductive) |
| Classes evaluated | All 27 PD classes | 20 overlapping classes only |
| Dataset version | Original PlantDoc (2,598) | Cropped PlantDoc (5,601) |

**Additional experiments needed for fair comparison:**
1. **20-class evaluation:** Re-run eval on overlapping classes only (no retraining)
2. **Transductive MMD:** Retrain using all PD for MMD, eval on same (matches MSUN)

> ✅ **Updated April 2026:** Both experiments complete. 21-class is now the **primary metric**.
> New experiments (LMMD, KD+DA) are tracked in [experiment_tracker.md](experiment_tracker.md) Phase 0–2.
>
> ⚠️ **LMMD fix (April 19):** First LMMD run collapsed (3% val acc — pseudo-label collapse).
> Fixed with: (1) warm-up: 5 epochs CE-only before LMMD activates, (2) ramp-up: linear
> weight increase over next 10 epochs, (3) single forward pass to unify CE/LMMD gradient graphs.
> Patience bumped to 20 for LMMD experiments to survive the warm-up plateau.
> **Checkpoint bug fixed:** `is_best` previously tracked global best across all epochs, so the
> pre-LMMD warm-up peak (epoch 3) was saved as "best" and no LMMD checkpoint was ever written.
> Fixed: `is_best = False` during warm-up (`da_weight == 0`); checkpoints only saved once LMMD activates.

See [evaluation_protocol_comparison.md](evaluation_protocol_comparison.md) for comprehensive analysis.

---

## Ablation Study Design

| Experiment | Components | Purpose |
|------------|------------|---------|
| Baseline | MobileNetV3-Small only | Reference point |
| +SimAM | Baseline + SimAM | Attention impact |
| +Aug | Baseline + RandAugment + CutMix | Augmentation impact |
| +BgAug | Baseline + Background augmentation | Background robustness |
| +MMD | Baseline + MMD loss | Domain adaptation impact |
| Full | All components combined | Final model |

---

## Baselines to Compare Against

| Model | Type | Params | Why Include |
|-------|------|--------|-------------|
| MobileNetV3-Small | CNN | 2.5M | Most common lightweight baseline |
| GhostNet | CNN | 5.2M | Ghost convolution representative |
| ShuffleNetV2 | CNN | 1.4M | Channel-shuffle family |
| ~~RTR_Lite_MobileNetV2~~ | ~~CNN + Attention~~ | ~~~3.5M~~ | ~~Current SOTA on PlantDoc (82%)~~ |

> ⚠️ **Note:** RTR_Lite is **IN-DOMAIN** (trains on PlantDoc). For cross-domain comparison, use:
> - **MSUN** (ResNet-50, 25M params): 56.06% on Cropped PlantDoc (20 classes)
> - **ViT-MoE** (ViT-Base, 86M params): 68% on PlantDoc subset

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| Training takes longer than expected | Drop ShuffleNetV2, focus on MobileNetV3-Small + GhostNet |
| MMD doesn't improve results | TTA + augmentation alone can still show improvement |
| Background segmentation fails | Fall back to simple color-based thresholding |
| Paper writing time crunch | Start outline on Day 1 evening during training |

---

## Key Resources

### Datasets
- PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset
- PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset

### Code References
- LiteCShuffle: https://github.com/Dsangeeta97/Litechsuffle/
- HPDC-Net: https://github.com/ZahidFarooqKhan/HPDC-Net
- MSKD: https://github.com/QDH/MSKD

### Survey Papers for Related Work
1. Pacal et al. (2024) - "A Systematic Review of Deep Learning Techniques for Plant Diseases"
2. Shafay et al. (2025) - "Recent Advances in Plant Disease Detection"
3. Nyawose et al. (2025) - "A Review on Detection of Plant Disease Using ML and DL"

---

---

# Future/Optional Ideas to Explore

Ideas dropped from current plan due to time constraints, or interesting directions for future work.

## 1. Knowledge Distillation + Domain Adaptation (High Interest)

**Concept:** Train a large model (ResNet50, EfficientNet-B4) with domain adaptation first, then distill to a lightweight student model.

**Why interesting:**
- No paper combines KD + DA for plant disease (identified gap)
- Could get benefits of heavyweight DA without deployment cost
- Student model inherits domain-invariant features

**Implementation approach:**
1. Train teacher (ResNet50) with MMD/Wasserstein DA on PV→PD
2. Distill to MobileNetV3-Small using feature + logit distillation
3. Compare against direct lightweight DA training

**Time needed:** +2-3 days (not feasible for current deadline)

---

## 2. DANN (Domain-Adversarial Neural Networks)

**What:** Gradient reversal layer for learning domain-invariant features

**Why dropped:** More complex than MMD, similar expected results

**Future consideration:** Could provide stronger adaptation than MMD for harder domain shifts

---

## 3. ECA Attention (vs SimAM)

**What:** Efficient Channel Attention - lightweight alternative to SE blocks

**Why dropped:** SimAM is zero-parameter, simpler to integrate

**Future consideration:** Compare SimAM vs ECA vs SE in ablation study

---

## 4. Wasserstein Domain Adaptation

**What:** More stable distribution alignment than MMD

**Why dropped:** Slightly more complex implementation

**Future consideration:** If MMD results are underwhelming, Wasserstein could help

---

## 5. Enhanced-RICAP

**What:** CAM-guided patch selection for augmentation

**Why dropped:** Requires CAM computation during training, adds complexity

**Future consideration:** Could outperform CutMix according to literature

---

## 6. Domain-Specific Pretraining

**What:** Pretrain on Pl@ntNet-300K instead of ImageNet

**Why dropped:** Requires downloading large dataset + extra pretraining time

**Future consideration:** Literature shows consistent improvement over ImageNet pretraining

---

## 7. Contrastive Learning / Self-Supervised Pretraining

**What:** CLA-style contrastive pretraining before domain adaptation

**Why dropped:** Medium-high complexity, requires pretraining phase

**Future consideration:** CLA achieved 90.52% accuracy with this approach

---

## 8. Modern Edge Architectures (Unexplored Territory)

**What:** FastViT, EdgeNeXt, TinyViT, EfficientFormer, PoolFormer

**Why dropped:** Zero plant disease papers exist - higher risk

**Future consideration:** Benchmarking any of these would be completely novel

---

## 9. Frequency-Domain Augmentation

**What:** Fourier-based augmentation to simulate lab→field domain shift

**Why dropped:** Novel but unvalidated approach, risky for tight deadline

**Future consideration:** Could be a unique contribution if it works

---

## 10. GAN-Based Augmentation (LeafyGAN, CycleGAN)

**What:** Generate synthetic disease images for augmentation

**Why dropped:** High complexity (2+ days), modest cross-domain gain per literature

**Future consideration:** Useful for class imbalance, not primary DA strategy

---

## 11. MixUp (alongside CutMix)

**What:** Linear interpolation of samples

**Why dropped:** CutMix alone should suffice, reduces experiment count

**Future consideration:** Combining CutMix + MixUp showed best results on wild rice images

---

## Priority Ranking for Future Work

| Priority | Idea | Reason |
|----------|------|--------|
| 1 | Knowledge Distillation + DA | Novel gap, high potential |
| 2 | Modern Edge Architectures | Completely unexplored |
| 3 | Domain-Specific Pretraining | Validated improvement |
| 4 | Contrastive Learning | Strong results in literature |
| 5 | Frequency-Domain Augmentation | Unique angle if validated |
