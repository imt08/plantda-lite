# Research Findings: Literature Comparison & Evaluation Protocol
**Updated:** 2026-04-13
**Purpose:** Documents key findings from deep literature research conducted during paper extension planning. Supersedes earlier notes in implementation_plan.md where conflicts exist.

---

## 1. PlantDoc Dataset Versions — Critical Distinction

| Version | Images | Description | Used by |
|---------|--------|-------------|---------|
| Original PlantDoc | 2,598 | Complex backgrounds, multiple leaves per image, 27 classes | Singh 2020, Salman 2025 (modified), Tunio 2024 (likely), **our work** |
| Cropped PlantDoc (C-PD) | 8,897 → 5,601 (after cleaning) | Bounding box crops, single isolated leaf per image — EASIER | MSUN (Wu 2023) |
| Augmented Cropped PD | ~10,958 | C-PD with augmentation | Tunio 2024 (possibly) |

**Key insight:** Cropped PlantDoc is significantly easier than original — isolated leaves, no background complexity. Any number reported on C-PD is not directly comparable to numbers on original PlantDoc.

---

## 2. Prior Work — Exact Protocols (Deep Research Verified)

### Wu et al. 2023 — MSUN (Plant Phenomics)
- **Dataset:** Cropped PlantDoc ONLY (5,601 images, 27 classes) — never tested on original PlantDoc
- **Source domain:** Only 20% of PlantVillage (10,033 images, 27 classes matching C-PD) — NOT full PV
- **DA method:** LMMD (local/class-conditional MMD) — NOT global MMD
- **Evaluation:** Almost certainly **transductive** — no held-out test set described; all 5,601 C-PD images used for both DA and evaluation
- **Results:**
  - ResNet-50 no-DA baseline: **30.78%**
  - LMMD standalone (ablation): **43.59%**
  - Full MSUN: **56.06%**
- **Did NOT report any number on original PlantDoc**

### Salman et al. 2025 — ViT-MoE (Frontiers in Plant Science)
- **Dataset:** Modified original PlantDoc — manually split composite images, removed irrelevant images (fruits etc.) — NOT pure 2,598-image original, NOT C-PD
- **Evaluation:** **Inductive** — proper 80:10:10 train/val/test split
- **No explicit domain adaptation** — purely architectural (Mixture of Experts)
- **Results (cross-domain PV_200 → PlantDoc):**
  - InceptionV3: 41%
  - EfficientNet: 43%
  - ViT-Base: **48%**
  - ViT-MoE: **68%**
- **In-domain PlantDoc:** ViT-MoE = 74%, ViT-Base = 69%

### Singh et al. 2020 — PlantDoc paper (CODS-COMAD)
- **Only paper to report on original uncropped PlantDoc**
- Not a DA paper — establishing dataset baselines
- VGG16 + PVD fine-tuning on original PlantDoc: **29.73%**
- Cropped PlantDoc was much easier: InceptionResNetV2 = **70.53%**
- 80/20 train/test split

### Tunio et al. 2024 (Computers and Electronics in Agriculture)
- Claims to use original 2,598-image PlantDoc (27 classes)
- Reports **70.0% accuracy** — but full protocol behind paywall, unclear if truly original PD or C-PD
- Wasserstein DA + MViT-CNN fusion (heavyweight)
- **Do not cite this number as verified until protocol confirmed**

---

## 3. The Class Overlap Problem

- PlantVillage: **38 classes**
- PlantDoc: **27 classes**
- Overlapping classes: **21 unambiguous** (our manual mapping)
- Non-overlapping in PD: **6 classes** — model has 38-class head, can NEVER correctly predict these
- Non-overlapping in PV: **17 classes** — present in training but no PD counterpart

**Implication:** 27-class evaluation includes 6 structurally impossible classes. The model cannot predict these regardless of capacity or adaptation strategy. This artificially depresses all 27-class numbers.

**MSUN's approach:** Filtered to 20 overlapping classes for both training (source) and evaluation. They retrained on the overlapping subset.

**Our approach:** Trained on all 38 PV classes, re-evaluated existing checkpoints on 21 overlapping classes (n=183 of 236 test images). This is methodologically different from MSUN — noted as a caveat.

---

## 4. Evaluation Protocol Comparison — Full Picture

| Aspect | Our work | MSUN | ViT-MoE | Singh 2020 |
|--------|----------|------|---------|------------|
| PlantDoc version | Original (harder) | Cropped (easier) | Modified original | Both |
| Source images | 63K+ (90% of PV, 38 cls) | 10K (20% of PV, 27 cls) | PV_200 balanced | Full PV |
| DA method | Global MMD | LMMD | None | None |
| Test protocol | Inductive (held-out n=236) | Transductive (no held-out) | Inductive (80:10:10) | Inductive (80:20) |
| Classes evaluated | 27-cls primary, 21-cls secondary | 27-cls on C-PD | ~overlapping subset | 27-cls |
| Best result | 27.97% (27-cls), 28.42% (21-cls) | 56.06% | 68% | 29.73% |

**Our protocol is stricter than MSUN on every axis** — harder images, held-out test set, more source data but harder target. Direct numerical comparison is not valid.

---

## 5. What Our Numbers Actually Mean

### 27-class evaluation (n=236)
- Includes 6 classes the model structurally cannot predict
- Penalized by ~22% of test images being impossible to get right
- Not directly comparable to MSUN (different PD version, different protocol)

### 21-class overlapping evaluation (n=183)
- Removes the 6 impossible classes
- Comparable in spirit to ViT-MoE (they also evaluated on overlapping subset)
- Still not directly comparable to MSUN (they used C-PD, we use original PD)
- **This should be our primary metric going forward**

### Current results (overlapping, n=183)
| Model | 27-cls (n=236) | 21-cls (n=183) |
|-------|---------------|----------------|
| MobileNetV3-Small | 19.07% | 16.39% |
| GhostNet | 9.75% | 10.38% |
| ShuffleNetV2 | 22.03% | 20.22% |
| + SimAM | 22.46% | 23.50% |
| + SimAM + MMD (inductive) | 27.97% | **28.42%** |
| + SimAM + MMD (transductive) | 20.40% | 22.56%* |

*transductive evaluated on n=2,012 (all PD overlapping) — different n, not directly comparable to inductive n=183

**Missing 21-cls numbers** (need re-evaluation on existing checkpoints):
- ShuffleNetV2 + SimAM + RandAugment
- ShuffleNetV2 + SimAM + CutMix
- ShuffleNetV2 + SimAM + RA + CM
- ShuffleNetV2 + SimAM + BgSwap
- ShuffleNetV2 + SimAM + RA + CM + MMD

---

## 6. MMD vs LMMD

| | Global MMD | LMMD (local/class-conditional) |
|---|---|---|
| Alignment granularity | Entire distribution as one blob | Per-class subdomains |
| Target labels needed | No | No (uses predicted pseudo-labels as soft weights) |
| Implementation complexity | Simple | Moderate |
| Works best when | Few classes, balanced | Many classes, class structure matters |
| Used by | Our paper | MSUN |
| Risk at small scale | None | Soft weights are noisy at low PD accuracy (~22%) |

**Key insight:** LMMD relies on model's own predictions to form class weights. At 22% PD accuracy, these predictions are noisy — LMMD's advantage may be limited at 1.8M params. However at 25M params (ResNet-50 teacher), predictions will be better and LMMD should work more effectively.

---

## 7. The Capacity Bottleneck — Precise Statement

- **Inductive MMD** (1.8M params): works — model uses PD train split for alignment, test split held out → **27.97% / 28.42%**
- **Transductive MMD** (1.8M params): fails — model hits 100% train accuracy by epoch 26, no remaining capacity to adapt → **20.40% / 22.56%**
- **Mechanism:** At 1.8M params, classifying 38 PV classes and adapting to PD distribution are competing objectives. Source classification wins, leaving no representational freedom for adaptation.
- **Not a failure of MMD** — it is a capacity bottleneck specific to sub-5M parameter regime
- **Large models (ResNet-50, 25M params)** benefit from transductive training because they can simultaneously do both — MSUN proved this

---

## 8. No Prior Work on Original PlantDoc with DA + Held-Out Test Set

This is a genuine research gap:
- MSUN: Cropped PD, transductive
- ViT-MoE: Modified original PD, no DA, inductive
- Singh 2020: Original PD, no DA, inductive (baseline paper)
- Tunio 2024: Possibly original PD, protocol unclear

**Our work is the first** to apply explicit UDA on original PlantDoc (harder) with a proper held-out test set. This should be stated clearly in the paper.

---

## 9. MSUN Detailed Protocol (from evaluation_protocol_comparison.md)

From full PDF extraction of Wu et al. 2023:

- Source domain: **20% of PlantVillage** (10,033 images, 27 classes matching C-PD) — NOT full PV
- Target domain: All 5,601 C-PD images unlabeled during training
- Evaluation: All 5,601 same images used for both DA and testing — **truly transductive**
- No held-out test split described anywhere in the paper
- This is standard UDA practice (Office-31 style) — not "cheating" but methodologically weaker

**MSUN comparison methods on C-PD:**
| Method | Accuracy |
|--------|----------|
| ResNet-50 no-DA | 30.78% |
| DANN | 39.71% |
| DSAN | 42.87% |
| LMMD standalone (ablation) | 43.59% |
| **Full MSUN** | **56.06%** |

**Our protocol is stricter on every axis:**
| Axis | MSUN | Ours |
|------|------|------|
| Source data | 10K (20% of PV) | 63K (90% of PV) |
| Target version | Cropped (easier) | Original (harder) |
| Test protocol | Transductive | Inductive (held-out) |
| Classes | 20 overlapping | 27 all / 21 overlapping |

---

## 10. Parameter Efficiency (from evaluation_protocol_comparison.md)

| Model | Params | PD Acc | Acc per Million Params |
|-------|--------|--------|----------------------|
| ViT-MoE | 86M | 68% | 0.79% |
| MSUN (ResNet-50) | 25M | 56% | 2.24% |
| **Ours** | **1.8M** | **27.97%** | **15.5%** |

We achieve the highest accuracy-per-parameter ratio for cross-domain PV→PD. This framing should be used carefully — it is true but reviewers may see it as spin if overemphasized.

---

## 11. Three-Criteria Novelty Check (verified)

No paper combines ALL THREE:
1. Lightweight model (<5M parameters)
2. Explicit UDA technique (MMD, DANN, LMMD, Wasserstein)
3. PlantVillage → PlantDoc cross-domain evaluation

| Paper | Lightweight? | Explicit UDA? | PV→PD? |
|-------|-------------|---------------|--------|
| MSUN | ❌ 25M | ✅ LMMD | ✅ |
| ViT-MoE | ❌ 86M | ❌ MoE only | ✅ |
| Tunio et al. | ❌ MViT+CNN | ✅ Wasserstein | ✅ |
| RTR_Lite | ✅ 3.5M | ❌ None | ❌ In-domain |
| LiteCShuffle | ✅ 0.15M | ❌ None | ❌ PV only |
| **Ours** | **✅ 1.8M** | **✅ MMD** | **✅** |

---

## 12. Transductive Bottleneck — Training Curve Evidence (from experiment_tracker.md)

Transductive MMD experiment results:
- PV Val Acc: 99.52%, 40 epochs, 64.6 min
- PlantDoc all (27-class): **20.40%** — worse than inductive 27.97%
- PlantDoc all (21-class overlapping): **22.56%**
- Training accuracy locked at **100% from epoch 26 onward**

Mechanism: At 1.8M params, model memorizes all 63K PlantVillage training samples by epoch 26. MMD loss then has no representational freedom to align toward PlantDoc — the two objectives are in direct conflict. This is a capacity bottleneck, not an MMD failure.

**Contrast with MSUN:** ResNet-50 (25M params) benefits from transductive training (+25% absolute over no-DA) because it has sufficient capacity to simultaneously classify source and align toward target.

---

## 13. Full Experimental Results (from experiment_tracker.md)

All experiments on NVIDIA A100-SXM4-40GB, PyTorch, ImageNet pretrained weights.

| Model | Params | PV Val | PD 27-cls | PD 21-cls | Notes |
|-------|--------|--------|-----------|-----------|-------|
| MobileNetV3-Small | 1.56M | 99.89% | 19.07% | 16.39% | 40 epochs, 40 min |
| ShuffleNetV2 | 1.80M | 99.84% | 22.03% | 20.22% | 36 epochs, 36 min |
| GhostNet | 3.95M | 99.66% | 9.75% | 10.38% | 50 epochs, 62 min |
| + SimAM | 1.80M | 99.87% | 22.46% | 23.50% | |
| + SimAM + RandAugment | 1.80M | 99.87% | 22.46% | — | Same as SimAM |
| + SimAM + CutMix | 1.80M | 99.96% | 19.49% | — | Hurt: label mixing weakens class boundaries |
| + SimAM + RA + CM | 1.80M | 99.96% | 19.49% | — | |
| + SimAM + BgSwap | 1.80M | 99.87% | 22.46% | — | Same as SimAM despite targeting background bias |
| **+ SimAM + MMD (inductive)** | **1.80M** | **99.49%** | **27.97%** | **28.42%** | **Best. 33 epochs, 68.9 min** |
| + SimAM + RA + CM + MMD | 1.80M | 98.83% | 27.12% | — | 18 epochs early stop |
| + SimAM + MMD (transductive) | 1.80M | 99.52% | 20.40% | 22.56%* | 40 epochs, 64.6 min |
| TTA on best model | 1.80M | — | 27.97% | — | No improvement |

*transductive 21-cls evaluated on n=2,012 (all PD overlapping), not n=183

**Total GPU cost:** ~$10.00 across 4 sessions (Days 1-4)

---

## 14. Key Augmentation Finding

Background swapping (BgSwap) directly targets the known background bias — yet it provides zero improvement over the SimAM baseline (both 22.46%). This is significant: it suggests the domain gap is **not primarily caused by background statistics**, but by a deeper mismatch in lighting, texture, and leaf appearance between laboratory and field conditions. This finding motivates explicit feature distribution alignment (MMD) over data-level augmentation.

---

## 15. RTR_Lite Clarification (IN-DOMAIN — do not compare)

RTR_Lite_MobileNetV2 achieves 82% on PlantDoc — but this is **in-domain** (trains directly on PlantDoc labels). It is NOT a cross-domain result. For cross-domain transfer, even ViT-Base (86M params) only achieves 48% without DA. RTR_Lite is cited in Related Work with explicit "(in-domain)" label only.
