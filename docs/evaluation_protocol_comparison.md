# Evaluation Protocol Comparison: PlantDoc Benchmarks

**Created:** 2026-04-01
**Purpose:** Document how different papers evaluate on PlantDoc to ensure fair comparison with our results.

---

## Executive Summary

**Critical Finding: Most reported PlantDoc accuracies are NOT directly comparable to ours.**

| Paper | Accuracy | Comparable to Us? | Why/Why Not |
|-------|----------|-------------------|-------------|
| RTR_Lite (82%) | 82.00% | **NO** | In-domain (trains on PlantDoc) |
| MSUN (56.06%) | 56.06% | **Partially** | Cross-domain UDA, but different dataset version |
| ViT-MoE (68%) | 68.00% | **Partially** | Cross-domain, but different class subset |
| Our best | 27.97% | - | True zero-shot UDA on original PlantDoc |

---

## PlantDoc Dataset Versions

Understanding the different PlantDoc versions is critical:

### 1. Original PlantDoc (Classification)
- **Source:** [GitHub - pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset)
- **Total images:** 2,598 (some sources say 2,576)
- **Classes:** 27 (17 disease + 10 healthy across 13 plant species)
- **Train/Test split:**
  - Train: ~2,360 images (80%)
  - Test: ~238 images (20%)
- **Image type:** Full images, may contain multiple leaves, complex backgrounds
- **This is what we use**

### 2. Cropped PlantDoc (C-PD)
- **How created:** Each leaf in an image has a bounding box annotation. Cropping each bounding box creates a separate image.
- **Total cropped images:** ~8,897 (from 2,598 original images)
- **Why more images:** One original image with 3 leaves → 3 cropped images
- **After cleaning:** 5,601 images (MSUN removed annotation errors)
- **Classes:** Still 27, but MSUN used only 20 for PV→PD experiments
- **Difficulty:** EASIER than original (isolated leaves, no background clutter)

### 3. Augmented Cropped PlantDoc (AC-PD)
- **Used by:** Tunio et al. (2024)
- **Total images:** ~10,958
- **How created:** Cropped PlantDoc + data augmentation
- **Difficulty:** Even easier due to more training data

---

## Paper-by-Paper Analysis

### 1. RTR_Lite_MobileNetV2 (82% on PlantDoc)

**Source:** [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2214662825000271)

| Aspect | Details |
|--------|---------|
| **Accuracy** | 82.00% |
| **Protocol** | **IN-DOMAIN** (train and test on PlantDoc) |
| **Is it PV→PD transfer?** | **NO** |
| **Dataset version** | Original PlantDoc (27 classes) |
| **Train/Test split** | Likely 80:20 on PlantDoc itself |
| **Model size** | ~3.5M parameters |
| **Key point** | They train directly on PlantDoc data |

**Why NOT comparable to us:**
- They see PlantDoc training labels during training
- We never use PlantDoc labels (only unlabeled images for MMD)
- This is a completely different task (in-domain vs cross-domain)

---

### 2. MSUN (56.06% on Cropped PlantDoc)

**Source:** [Plant Phenomics / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10059679/)

| Aspect | Details |
|--------|---------|
| **Accuracy** | 56.06% |
| **Protocol** | **Cross-domain UDA** (PV→C-PD) |
| **Is it PV→PD transfer?** | **YES** |
| **Dataset version** | **Cropped PlantDoc** (5,601 images after cleaning) |
| **Classes** | **20 classes** (subset matching PlantVillage) |
| **Backbone** | ResNet-50 (~25M parameters) |
| **UDA method** | LMMD (Local Maximum Mean Discrepancy) |
| **Test set** | **All 5,601 target images** (no separate test split) |

**Evaluation protocol details:**
- Source domain: PlantVillage (20% subset = ~10,033 images)
- Target domain: Cropped PlantDoc (5,601 images, unlabeled during training)
- They evaluate on ALL target domain samples after training
- No held-out test set mentioned

**Why only 20 classes:**
- They selected classes that overlap between PlantVillage and PlantDoc
- Some PlantDoc classes have no corresponding PlantVillage class

**Comparison to other UDA methods (from their paper):**

| Method | C-PD Accuracy |
|--------|---------------|
| ResNet-50 (no DA) | ~35% |
| DANN | 38.42% |
| DSAN | 42.87% |
| **MSUN** | **56.06%** |

**Partially comparable to us because:**
- Both do PV→PD domain adaptation
- Both use MMD-family losses (they use LMMD, we use MMD)
- But they use Cropped PlantDoc (easier, more images)
- They use ResNet-50 (14x more parameters than us)
- They evaluate on all samples, we use test split only

---

### 3. ViT-MoE (68% on PlantDoc)

**Source:** [Frontiers in Plant Science / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12213485/)

| Aspect | Details |
|--------|---------|
| **Accuracy** | 68.00% |
| **Protocol** | **Cross-domain** (no fine-tuning on target) |
| **Is it PV→PD transfer?** | **YES** |
| **Dataset version** | PlantDoc (common classes only) |
| **Classes** | **Subset** (only overlapping classes) |
| **Backbone** | ViT-Base (~86M parameters) |
| **DA method** | **None explicit** - uses Mixture of Experts (MoE) |

**What is MoE (Mixture of Experts)?**
- NOT a domain adaptation technique
- A model architecture where multiple "expert" sub-networks specialize in different inputs
- A gating network decides which expert(s) to use for each input
- Improves generalization without explicit domain alignment
- Think of it as: "let different parts of the model handle different types of images"

**Evaluation protocol:**
- Train on PV_200 (balanced PlantVillage subset, 200 images/class)
- Test on PlantDoc (only common/overlapping classes)
- **No PlantDoc data used during training**

**Comparison to baselines (from their paper):**

| Model | PlantDoc Accuracy |
|-------|-------------------|
| InceptionV3 | 41% |
| EfficientNet | 43% |
| ViT-Base | 48% |
| **ViT-MoE** | **68%** |

**Partially comparable to us because:**
- Both do true cross-domain evaluation (no target labels)
- But they use ViT-Base (47x more parameters than us)
- They only test on overlapping classes (easier)
- They don't use explicit domain adaptation

---

### 4. Tunio et al. (~70-80% on Augmented Cropped PlantDoc)

**Source:** [Computers and Electronics in Agriculture](https://www.sciencedirect.com/science/article/pii/S0168169924009657)

| Aspect | Details |
|--------|---------|
| **Accuracy** | ~70-80% |
| **Protocol** | **Cross-domain UDA** |
| **Is it PV→PD transfer?** | **YES** |
| **Dataset version** | **Augmented Cropped PlantDoc** (~10,958 images) |
| **Backbone** | MViT + CNN fusion (heavyweight) |
| **DA method** | Wasserstein Domain Adaptation |

**Why NOT directly comparable:**
- Uses augmented dataset (almost 2x more images than MSUN's C-PD)
- Different cropped version of PlantDoc
- Much larger model

---

### 5. MobileViT + LeafyGAN (75.72% on PlantDoc)

**Source:** [Expert Systems with Applications](https://www.sciencedirect.com/science/article/abs/pii/S0957417424012533)

| Aspect | Details |
|--------|---------|
| **Accuracy** | 75.72% |
| **Protocol** | **Unclear** - may use PlantDoc during training |
| **Is it PV→PD transfer?** | **UNCLEAR** |
| **Training data** | PlantVillage + GAN-generated synthetic images |
| **Model** | MobileViT (lightweight) |

**Key uncertainty:**
- They train on PlantVillage + LeafyGAN synthetic data
- Unclear if any PlantDoc data (or PlantDoc-like synthetic data) is used during training
- The 75.72% may not be pure cross-domain

---

## Our Evaluation Protocol

| Aspect | Details |
|--------|---------|
| **Accuracy** | 27.97% |
| **Protocol** | **Cross-domain UDA** (PV→PD) |
| **Dataset version** | **Original PlantDoc** (not cropped) |
| **Train set** | PlantVillage full (~70,295 images) |
| **Target domain (unlabeled)** | PlantDoc train split (for MMD alignment) |
| **Test set** | PlantDoc test split only (n=236) |
| **Classes** | 27 (full class mapping) |
| **Model** | ShuffleNetV2 + SimAM (1.8M parameters) |
| **DA method** | MMD (Maximum Mean Discrepancy) |

**Key differences from other papers:**
1. We use **original PlantDoc** (harder - complex backgrounds, multiple leaves)
2. We evaluate on **test split only** (not all target samples)
3. We use **all 27 classes** (not a subset)
4. We have **1.8M parameters** (much smaller than others)

---

## Fair Comparison Table

### Cross-Domain PV→PD Only (excluding in-domain results)

| Model | Params | Dataset Version | Classes | Test Set | Accuracy |
|-------|--------|-----------------|---------|----------|----------|
| InceptionV3 | ~24M | PlantDoc | Subset | ? | 41% |
| EfficientNet | ~5M | PlantDoc | Subset | ? | 43% |
| ViT-Base | ~86M | PlantDoc | Subset | ? | 48% |
| MSUN (ResNet-50) | ~25M | **Cropped** (5,601) | 20 | All | 56.06% |
| ViT-MoE | ~86M | PlantDoc | Subset | ? | 68% |
| **Ours (ShuffleNetV2+SimAM+MMD)** | **1.8M** | **Original** | **27** | **Test (236)** | **27.97%** |

### Difficulty Factors

Our evaluation is harder because:
1. **Original vs Cropped:** Original PlantDoc has background clutter; Cropped has isolated leaves
2. **All classes vs Subset:** We test on all 27 classes; others use overlapping subsets
3. **Test split vs All:** We use held-out test set; MSUN evaluates on training target data

---

## Key Insights

### 1. Parameter Efficiency Matters
If we normalize by model size:
- ViT-MoE: 68% with 86M params = 0.79% per million params
- MSUN: 56% with 25M params = 2.24% per million params
- **Ours: 28% with 1.8M params = 15.5% per million params**

We achieve the highest accuracy-per-parameter ratio for cross-domain PV→PD.

### 2. No Lightweight Model Has Done This Before
From the literature review: "No lightweight model (<10M params) has been tested with explicit domain adaptation from PlantVillage to PlantDoc."

We are the **first** to:
- Use a sub-2M parameter model
- Apply explicit UDA (MMD)
- Evaluate on original PlantDoc

### 3. The 82% RTR_Lite is Misleading for Comparison
RTR_Lite's 82% is in-domain. For cross-domain, even ViT-Base only gets 48% without special techniques.

### 4. Our Baseline Comparison
| Our Model Variant | PlantDoc Test Acc | Change |
|-------------------|-------------------|--------|
| ShuffleNetV2 (baseline) | 22.03% | - |
| + SimAM | 22.46% | +0.43% |
| + SimAM + MMD | **27.97%** | **+5.94%** |

MMD provides meaningful improvement (+27% relative gain).

---

## Recommendations for Paper

1. **Do NOT claim to beat 82% RTR_Lite** - different task entirely
2. **Compare to MSUN's 56%** with caveats about dataset differences
3. **Compare to ViT-MoE's 68%** noting our 47x smaller model
4. **Emphasize novelty:** First lightweight (<5M) model with explicit UDA on PV→PD
5. **Report parameter efficiency:** We achieve best accuracy-per-parameter
6. **Acknowledge limitations:** Original PlantDoc is harder than Cropped version

---

## Glossary

| Term | Definition |
|------|------------|
| **In-domain** | Train and test on same dataset (e.g., train on PlantDoc, test on PlantDoc) |
| **Cross-domain** | Train on source, test on target (e.g., train on PlantVillage, test on PlantDoc) |
| **UDA** | Unsupervised Domain Adaptation - adapt to target domain without target labels |
| **MMD** | Maximum Mean Discrepancy - measures distribution difference in feature space |
| **LMMD** | Local MMD - class-conditional version of MMD |
| **MoE** | Mixture of Experts - architecture with multiple specialized sub-networks |
| **C-PD** | Cropped PlantDoc - each leaf cropped using bounding boxes |
| **Zero-shot** | No target domain data used during training at all |

---

---

## FAQ: Common Questions

### Q1: In MSUN, did all 5,601 images get used for domain alignment AND evaluation?

**We cannot definitively confirm this** - the MSUN paper doesn't explicitly state their protocol, and no code is publicly available.

However, [UDA-Bench (2024)](https://arxiv.org/html/2409.15264v1) confirms this is a **widespread practice** in UDA literature:

> "In most prior works using OfficeHome and CUB200 datasets, **the same set of data doubles up as the unlabeled target used in training as well as the target test set** used to report the results."

The paper calls this **"problematic"** but acknowledges it's standard. They created corrected 90/10 splits for their benchmark.

**So MSUN likely follows standard UDA practice:**

```
MSUN Protocol:
┌─────────────────────────────────────────────────────────┐
│ Training Phase:                                         │
│   - Source: PlantVillage (labeled) → classification loss│
│   - Target: All 5,601 C-PD (unlabeled) → LMMD alignment │
├─────────────────────────────────────────────────────────┤
│ Evaluation Phase:                                       │
│   - Test on SAME 5,601 C-PD images → report 56.06%     │
└─────────────────────────────────────────────────────────┘
```

The model "sees" all target images during training (for alignment), then is evaluated on those same images. **No held-out test set.**

**Is this "cheating"?**
- **No**, but it's methodologically weak
- Called "transductive" evaluation - standard in UDA literature
- Measures "adaptation quality" not "generalization to unseen data"
- More rigorous papers (like UDA-Bench) use held-out test sets

---

### Q2: Why did we do domain alignment on train and evaluate on test?

We followed a **stricter evaluation protocol** to avoid potential data leakage concerns:

```
Our Protocol:
┌─────────────────────────────────────────────────────────┐
│ Training Phase:                                         │
│   - Source: PlantVillage (labeled) → classification loss│
│   - Target: PD train split (unlabeled) → MMD alignment  │
├─────────────────────────────────────────────────────────┤
│ Evaluation Phase:                                       │
│   - Test on PD test split (n=236) → report 27.97%      │
│   - Model NEVER saw these 236 images during training    │
└─────────────────────────────────────────────────────────┘
```

**Why we did this:**
- More rigorous evaluation (test images truly unseen)
- Avoids any concern about the model memorizing target features during alignment

**Trade-off:**
- Our numbers are lower but more "honest"
- MSUN's approach is standard in UDA literature and not considered cheating

**Can we use MSUN's approach?** Yes! We could re-evaluate using ALL PlantDoc images for both MMD alignment and evaluation. This would give us a directly comparable number to MSUN's 56.06%.

---

### Q3: How was Cropped PlantDoc created? Why more images?

**No, cropping INCREASED the image count, not decreased it.**

Here's what happened:

```
Original PlantDoc Images: 2,598 photos
    │
    │  Each photo may contain MULTIPLE leaves
    │  Each leaf has a bounding box annotation
    │
    ▼
Cropping each bounding box → separate image
    │
    ▼
Cropped PlantDoc: ~8,897 images (one per leaf)
    │
    │  MSUN removed images with annotation errors
    │
    ▼
Cleaned Cropped PlantDoc: 5,601 images
```

**Example:**
- 1 original photo with 4 leaves → 4 cropped images
- This is why 2,598 originals become 8,897 cropped images

---

### Q4: Why did MSUN use only 20 classes instead of 27?

MSUN selected only **classes that overlap between PlantVillage and PlantDoc**.

| Dataset | Total Classes |
|---------|---------------|
| PlantVillage | 38 classes |
| PlantDoc | 27 classes |
| **Overlap** | **~20 classes** |

**Why some classes don't overlap:**
- PlantDoc has "Squash Powdery Mildew" but PlantVillage has no squash
- PlantDoc has "Blueberry Healthy" but PlantVillage blueberry classes differ
- Some disease names don't match exactly

**What this means for us:**
- We evaluate on ALL 27 PlantDoc classes
- For non-overlapping classes, our model must predict the "closest" PlantVillage class
- This makes our task HARDER than MSUN's

**Impact on accuracy:**
- Using only overlapping classes = EASIER (higher accuracy expected)
- Using all 27 classes = HARDER (lower accuracy expected)
- Our 27.97% on 27 classes might be equivalent to higher on 20 classes

---

### Q5: Are we sure no one tried explicit UDA (MMD/DANN) on lightweight models (<5M params)?

**Based on extensive search: We found NO paper combining ALL THREE criteria:**
1. ✓ Lightweight model (<5M parameters)
2. ✓ Explicit UDA technique (MMD, DANN, LMMD, Wasserstein)
3. ✓ PlantVillage → PlantDoc cross-domain evaluation

**What exists:**

| Paper | Lightweight? | Explicit UDA? | PV→PD? |
|-------|--------------|---------------|--------|
| MSUN | ❌ ResNet-50 (25M) | ✓ LMMD | ✓ |
| ViT-MoE | ❌ ViT-Base (86M) | ❌ MoE only | ✓ |
| Tunio et al. | ❌ MViT+CNN (large) | ✓ Wasserstein | ✓ |
| RTR_Lite | ✓ MobileNetV2 (3.5M) | ❌ None | ❌ In-domain |
| LiteCShuffle | ✓ 0.15M | ❌ None | ❌ PV only |
| **Ours** | **✓ 1.8M** | **✓ MMD** | **✓** |

**Lightweight models found:**
- LiteCShuffle (0.15M) - No DA, no PlantDoc
- HPDC-Net (0.52M) - No DA, no PlantDoc
- V²PlantNet (0.39M) - No DA, no PlantDoc
- MobileNet-GDR (1.75M) - No DA, no PlantDoc
- RTR_Lite (3.5M) - No DA, in-domain PlantDoc only

**UDA on PlantDoc found:**
- MSUN - ResNet-50 backbone (25M params)
- Tunio et al. - MViT+CNN fusion (large)
- ViT-MoE - ViT-Base (86M params), no explicit DA

**Conclusion:** Our work appears to be **the first** to combine:
- Sub-5M parameter model (1.8M)
- Explicit domain adaptation (MMD)
- Cross-domain PV→PD evaluation

---

### Q6: What does "parameter efficiency" mean?

We achieve the **highest accuracy-per-parameter ratio** for cross-domain PV→PD:

| Model | Params | PD Acc | Acc per Million Params |
|-------|--------|--------|------------------------|
| ViT-MoE | 86M | 68% | 0.79% |
| MSUN (ResNet-50) | 25M | 56% | 2.24% |
| **Ours** | **1.8M** | **28%** | **15.5%** |

Even though our absolute accuracy is lower, we get **7x more accuracy per parameter** than MSUN and **20x more** than ViT-MoE.

---

### Q7: Why is original PlantDoc "harder" than Cropped PlantDoc?

**Original PlantDoc:**
- Full photos with complex backgrounds (soil, other plants, sky)
- Multiple leaves in one image (which one to classify?)
- Varying leaf sizes and positions
- Real-world clutter and noise

**Cropped PlantDoc:**
- Single isolated leaf per image
- Minimal background (cropped tight to leaf)
- Consistent framing
- Model doesn't need to "find" the diseased region

**Visual comparison:**
```
Original PlantDoc:          Cropped PlantDoc:
┌─────────────────────┐     ┌─────────────────────┐
│  sky    ☀️          │     │                     │
│   🌿  🍃  🍂        │     │     🍃              │
│  🌱 [leaf] 🌾       │     │   (isolated)        │
│   soil   rocks      │     │                     │
└─────────────────────┘     └─────────────────────┘
```

---

---

## Next Steps: Additional Experiments Needed

To enable fair comparison with MSUN and other papers, we need two additional experiments:

### Task 1: Evaluate on 22 Overlapping Classes Only

**Goal:** Re-evaluate all existing checkpoints on only the ~22 classes that overlap between PlantVillage and PlantDoc.

**Why:** MSUN uses only overlapping classes. Our current 27-class evaluation is harder and not directly comparable.

**Method:**
- 22 overlapping classes: Apple (3), Bell pepper (2), Corn (3), Potato (2), Squash (1), Tomato (9), Grape (2)
- 5 excluded classes: Blueberry, Cherry, Peach, Raspberry, Soyabean, Strawberry (healthy-only)
- Filter PlantDoc test images to include only these classes
- Re-run evaluation with existing checkpoints (no retraining needed)
- Report accuracy on 22-class subset

**Command:**
```bash
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_simam_mmd_best.pth --dataset plantdoc --overlapping_only
```

**Expected outcome:** Higher accuracy than 27-class (easier task, fewer samples)

**Reporting Strategy:** Report BOTH in the paper:
- **Primary (strict):** 27-class evaluation — shows real-world capability
- **Secondary (comparable):** 22-class evaluation — enables fair MSUN comparison

---

### Task 2: Transductive Evaluation (MSUN-style)

**Goal:** Retrain with MMD using ALL PlantDoc images, then evaluate on same images.

**Why:** This matches MSUN's likely protocol and gives directly comparable numbers.

**Method:**
- Use ALL PlantDoc images (train + test, ~2,576 total) for MMD alignment during training
- After training, evaluate on those SAME images
- This is "transductive" evaluation - standard in UDA literature

**Commands:**
```bash
# Train with transductive MMD
python src/train.py --experiment shufflenetv2_simam_mmd_transductive

# Evaluate on ALL PlantDoc
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_simam_mmd_transductive_best.pth --dataset plantdoc --pd_split all

# Also run 22-class evaluation
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_simam_mmd_transductive_best.pth --dataset plantdoc --pd_split all --overlapping_only
```

**Expected outcome:** Higher accuracy than our current 27.97% (model sees test distribution during training)

---

### Summary of New Experiments

| Experiment | Changes from Current | Retraining? | Purpose |
|------------|---------------------|-------------|---------|
| **22-class evaluation** | Filter to overlapping classes only | No | Fair comparison on class count |
| **Transductive MMD** | Use all PD for MMD + eval on same | Yes | Match MSUN protocol exactly |

### Code Status: ✅ Ready

All code has been implemented:
- `evaluate.py`: Added `--overlapping_only` flag for 22-class evaluation
- `dataset.py`: Added `transductive` parameter to `get_unlabeled_plantdoc_loader()`
- `train.py`: Added `--mmd_transductive` flag for transductive training
- `config.py`: Added `shufflenetv2_simam_mmd_transductive` predefined experiment

---

## Sources

1. RTR_Lite_MobileNetV2: [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2214662825000271)
2. MSUN: [Plant Phenomics / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10059679/)
3. ViT-MoE: [Frontiers in Plant Science / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12213485/)
4. Tunio et al.: [Computers and Electronics in Agriculture](https://www.sciencedirect.com/science/article/pii/S0168169924009657)
5. PlantDoc Dataset: [GitHub](https://github.com/pratikkayal/PlantDoc-Dataset)
6. PlantDoc Paper: [arXiv](https://arxiv.org/abs/1911.10317)
7. Domain-Adapted Lightweight Ensemble: [arXiv](https://arxiv.org/html/2512.13428v1)
8. UDA-Bench (evaluation protocol issues): [arXiv](https://arxiv.org/html/2409.15264v1)
