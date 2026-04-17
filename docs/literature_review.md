# Lightweight Deep Learning for Plant Disease Detection: A 2023–2025 Research Landscape

**The lab-to-field generalization gap remains the defining unsolved problem in plant disease detection.** Models routinely achieve **95–99%** accuracy on controlled datasets like PlantVillage but collapse to **56–82%** on real-world benchmarks like PlantDoc—a drop that renders most published architectures impractical for field deployment. This report synthesizes 50+ papers from 2023–2025 to map the current state of lightweight architectures, attention mechanisms, domain adaptation techniques, and identify actionable research gaps for an IEEE conference submission targeting sub-10M-parameter models deployable on mobile and edge hardware.

---

## 1. Comprehensive paper summary table

The table below compiles the most relevant papers found, organized by architecture family. Each entry includes model specifications, dataset performance, and availability.

| # | Paper / Model | Year | Venue | Architecture | Params | PlantVillage Acc. | PlantDoc / Real-World Acc. | FLOPs | Inference | Key Innovation | Code |
|---|--------------|------|-------|-------------|--------|-------------------|---------------------------|-------|-----------|----------------|------|
| 1 | **RTR_Lite_MobileNetV2** | 2025 | Smart Agri. Tech. | MobileNetV2 + SE + ECA + Triplet Attention | — | 99.92% | **82.00% (PlantDoc)** | — | RPi 4/5 tested | Multi-attention fusion; 7-dataset eval; edge deployed | On request |
| 2 | **Mob-Res** | 2025 | Scientific Reports | MobileNetV2 + Residual blocks | 3.51M | 99.47% | 87.90% F1 (sugarcane field) | — | 5.98 ms | Grad-CAM/LIME explainability; cross-domain eval | Partial |
| 3 | **LiteCShuffle** | 2025 | Cogent Food & Agri. | ShuffleNetV2 + Channel Attention + Shuffle | **0.15M** | **99.86%** | N/A | — | 28 ms (Jetson Nano) | Ultra-lightweight (0.58 MB); best params-to-accuracy ratio | [GitHub](https://github.com/Dsangeeta97/Litechsuffle/) |
| 4 | **V²PlantNet** | 2025 | Scientific Reports | Modified MobileNet (DSConv) | **0.39M** | 98% | N/A | — | — | 1.46 MB total; ultra-compact | No |
| 5 | **HPDC-Net** | 2025 | Scientific Reports | DSConv + Dual-Path Pooling + Channel Attention | **0.52M** | >99% | — | **0.06 GFLOPs** | 19.82 FPS (CPU) | Ultra-lightweight custom architecture | [GitHub](https://github.com/ZahidFarooqKhan/HPDC-Net) |
| 6 | **FCA-EfficientNet** | 2023 | Frontiers Plant Sci. | EfficientNet-B0 + Coordinate Attention + Adaptive Fusion | 3.44M | N/A | 98.78% (corn field) | 339.74M | 92.88 ms (mobile) | Fully-conv coordinate attention; mobile deployed | No |
| 7 | **LDL-MobileNetV3S** | 2025 | Frontiers Plant Sci. | MobileNetV3-Small + LF + DDC + LA modules | 1.50M | N/A | 94.89% (potato field) | — | — | Multi-module fusion for potato diseases | On request |
| 8 | **MobileNet-GDR** | 2025 | Frontiers Plant Sci. | MobileNetV4-Small + DSConv + PReLU | 1.75M | 99.625% | — | 0.18 GFLOPs | 184.89 FPS | No attention; pure convolution efficiency | No |
| 9 | **Dual-Branch CNN-ViT** | 2025 | PLOS ONE | CNN + Transformer dual branch; linear attention | 4.9M | 99.71% | — | **0.62 GFLOPs** | — | 79% fewer params than TNT-S; learnable weighted fusion | No |
| 10 | **MobilePlantViT** | 2025 | arXiv | DepthConv + CBAM + Linear Self-Attention | **0.69M** | ~99%+ | 80–84% (CCMT variants) | — | — | O(n) linear attention; outperforms MobileViT-XXS | Promised |
| 11 | **ConViTX** | 2025 | IEEE TCBB | CNN-ViT fusion | **0.85M** | — | Outperforms 9 SOTA on 5 datasets | — | — | Grad-CAM + LIME; tested on in-field maize | No |
| 12 | **PMVT** | 2023 | Frontiers Plant Sci. | Modified MobileViT + CBAM + 7×7 conv | 0.98M (XXS) | N/A | Wheat 93.6%, Coffee 85.4% | — | — | CBAM in ViT encoder; mobile app | No |
| 13 | **SLViT** | 2023 | J. King Saud Univ. | Shuffle-HDC CNN + LViT plug-in | 2 MB | 98.84% | SLD10k (sugarcane) | ~50M MACCs | 1832 FPS | 66% size reduction vs MobileNetV3-Small | No |
| 14 | **ViT-MoE** | 2025 | Frontiers Plant Sci. | ViT-Base + Mixture of Experts | ~86M | — | **68% (PV_200→PlantDoc, overlapping classes, inductive 80:10:10 split)** | — | — | No explicit DA — MoE is purely architectural; trained on balanced PV (200 imgs/class); modified original PD (composite images split, irrelevant removed); in-domain PlantDoc = 74% | No |
| 15 | **MobileViT + LeafyGAN** | 2024 | Expert Syst. w/ Apps | MobileViT + GAN augmentation | — | 99.92% | **75.72% (PlantDoc)** | — | — | pix2pix + CycleGAN synthetic augmentation | Models available |
| 16 | **MSUN** | 2023 | Plant Phenomics | ResNet-50 + Multi-Representation UDA (LMMD) | ~25M | — | **56.06% (C-PD, 27-cls, transductive)** | — | — | Source: 20% of PV (10K imgs); target: Cropped PD (5,601 imgs); transductive eval (no held-out test set); LMMD not global MMD | No |
| 17 | **Tunio et al.** | 2024 | Comp. & Elec. in Agri. | CNN + MViT + Wasserstein DA | — | — | **70.0% (original PD, 27-cls — protocol unverified, behind paywall)** | — | — | Wasserstein DA; claims original PD (2,598 imgs) but full protocol unclear | No |
| 18 | **EfficientNet-B1 Benchmark** | 2025 | arXiv | EfficientNet-B1 | ~7.8M | 94.7% (merged lab+field) | Combined PV+PD+PlantWild | — | — | 6-model benchmark across 101 classes | No |
| 19 | **MSKD** | 2023 | Plant Phenomics | YOLOR → Mobile-YOLOR (distillation) | Drastically reduced | — | 60.4% mAP@0.5 (PlantDoc detection) | — | — | Multi-stage knowledge distillation | [GitHub](https://github.com/QDH/MSKD) |
| 20 | **WD-YOLO** | 2025 | Algorithms (MDPI) | YOLOv10n + DSConv + KD | 9.3× fewer than YOLOv10l | — | 65.4% mAP50 (PlantDoc detection) | — | — | Dynamic-scale conv + weighted concat + KD | No |
| 21 | **REM-ShuffleNetV2** | 2024 | Frontiers Plant Sci. | ShuffleNetV2 + EMA attention + Residual | Low | — | +0.72–11.52% over baselines (field) | — | — | Redesigned ShuffleNetV2 for field crops | On request |
| 22 | **SimAM-EfficientNet** | 2023 | Sustainability (MDPI) | EfficientNet-B0 + SimAM | ~5.3M | 99.31% | — | — | — | Zero-parameter attention; adversarial robustness | No |
| 23 | **MnasNet-SimAM** | 2024 | Plants (MDPI) | MnasNet + SimAM | — | 95.14% (wheat) | 91.20% (WFD public) | +0.01 MB only | — | Zero added parameters with SimAM | No |
| 24 | **DMEF** | 2025 | arXiv | MobileNetV2 + NASNetMobile + InceptionV3 ensemble | 0.99M trainable | — | Outperforms ViT-B16 by 9–11% | — | <75 ms | Dynamic meta-ensemble; 4.5% of MobileNetV2 params | No |
| 25 | **Eff. Swin Transformer** | 2025 | ScienceDirect | Optimized Swin-T + Token Reduction | ~20.89% less than Swin-T | — | PlantDoc: 80.14% precision | — | — | Selective token generator; feature fusion aggregator | No |
| 26 | **ST-CFI** | 2025 | Scientific Reports | Swin Transformer + CNN bidirectional fusion | — | — | Multi-dataset (PV, PD, PP2021) | — | — | Inception cross-channel feature learning | No |
| 27 | **EfficientNet-LITE + KE-SVM** | 2025 | Frontiers | EfficientNet-LITE + Channel Attention + SVM | — | High | High (controlled + uncontrolled) | — | — | 1-D LBP texture + Sobel augmentation | No |

---

## 2. The PlantDoc generalization challenge defines the field's frontier

The most critical benchmark for real-world viability is **cross-domain performance from PlantVillage to PlantDoc**. Current results reveal a stark hierarchy:

**Pure cross-domain transfer** (train on PlantVillage, test on PlantDoc, no target data access) peaks at just **68%** with ViT-MoE (Salman et al., 2025). The best in-domain PlantDoc accuracy (train and test on PlantDoc splits) is approximately **77.54%** (ICVT model), with ensembles of Swin + ViT + EfficientNetV2 reaching **76.19%**.

> ⚠️ **Citation audit (April 2026, deep research verified):** The previously listed numbers "~34% MobileNetV2 zero-shot" and "49.89% weighted F1 two-phase fine-tuning" could **not be verified** against any source paper. **Do not cite these numbers.** Verified cross-domain baselines are:
> - **Singh et al. (2020)** — PlantDoc paper. Original uncropped PD: VGG16+PVD 29.73%. Cropped PD: VGG16 60.41%, InceptionV3 62.06%, InceptionResNetV2 70.53%. Inductive 80/20 split. **Not a DA paper.**
> - **Wu et al. (2023) — MSUN** — Cropped PD only (5,601 imgs after cleaning from 8,897). Source: 20% of PV (10,033 imgs, 27 cls). ResNet-50 no-DA baseline: **30.78%**. LMMD standalone: 43.59%. Full MSUN: **56.06%**. Evaluation is transductive (no held-out test set — all 5,601 C-PD used for both DA and eval). **Never tested on original PlantDoc.**
> - **Salman et al. (2025) — ViT-MoE** — Modified original PD (composite images split, irrelevant removed). Inductive 80:10:10 split. PV_200→PD cross-domain: InceptionV3 41%, EfficientNet 43%, ViT-Base 48%, ViT-MoE **68%**. In-domain PD: ViT-MoE 74%. No explicit DA — MoE is architectural generalization only.
> - **Tunio et al. (2024)** — Claims original PD (2,598 imgs, 27 cls), Wasserstein DA, reports **70.0%**. Full protocol behind paywall — unverified whether truly original PD or cropped. **Do not cite as verified until confirmed.**

> ⚠️ **Critical Clarification (Updated April 2026):** RTR_Lite_MobileNetV2's **82%** is **IN-DOMAIN** (trains ON PlantDoc) — NOT cross-domain transfer. This result is not comparable to PV→PD domain adaptation methods. See [evaluation_protocol_comparison.md](evaluation_protocol_comparison.md) for detailed analysis.

**Unsupervised domain adaptation** methods improve cross-domain transfer substantially. MSUN (Wu et al., 2023) achieves **56.06%** on **Cropped PlantDoc** (5,601 images, **20 overlapping classes only**) using multi-representation subdomain alignment with LMMD. MSUN uses **transductive evaluation** (same images for DA and testing) which is standard in UDA literature but methodologically weaker than held-out test sets. Tunio et al. (2024) push this to approximately **80%** using Wasserstein distance-based domain adaptation combined with MViT-fused convolutions, though on an augmented/cropped version of PlantDoc (10,958 samples), complicating direct comparison.

**PlantDoc Dataset Versions:**
- **Original PlantDoc:** 2,598 images, 27 classes, complex backgrounds, multiple leaves per image
- **Cropped PlantDoc (C-PD):** ~8,897→5,601 images (after cleaning), created by cropping each bounding box, single isolated leaf per image — EASIER than original
- **Augmented Cropped PlantDoc:** ~10,958 images (used by Tunio et al.) — even easier due to more data

Several factors explain the persistent gap. PlantDoc suffers from **annotation quality issues** (non-expert labeling, misclassified images), **background complexity** (natural field conditions vs. PlantVillage's uniform backgrounds), **class distribution mismatch** (27 vs. 38 classes with partial overlap), and **extreme data scarcity** (2,598 images vs. 54,305). Background removal alone provides roughly a **12% accuracy boost** on cluttered field images, confirming that models often learn background texture rather than disease features.

---

## 3. Lightweight architectures achieve remarkable efficiency-accuracy tradeoffs

The sub-1M parameter regime has matured significantly in 2024–2025. **LiteCShuffle** (0.15M parameters, 0.58 MB) achieves **99.86%** on PlantVillage with 28 ms inference on Jetson Nano—the most extreme compression found. **V²PlantNet** (0.39M parameters, 1.46 MB) reaches 98%, while **HPDC-Net** (0.52M parameters, 0.06 GFLOPs) exceeds 99% with publicly available code. Among hybrid CNN-Transformer models, **MobilePlantViT** (0.69M parameters) achieves O(n) attention complexity with linear self-attention, and **ConViTX** (0.85M parameters) provides explainability via Grad-CAM across five datasets including in-field maize.

In the 1–5M parameter range, **MobileNet-GDR** (1.75M parameters, 0.18 GFLOPs) reaches 99.625% at 184.89 FPS using pure convolution efficiency without attention modules. **Mob-Res** (3.51M parameters) provides the strongest cross-dataset validation with 99.47% on PlantVillage and 87.90% F1 on sugarcane field data. The **Dual-Branch CNN-ViT** (4.9M parameters, 0.62 GFLOPs) achieves 99.71% on PlantVillage with learnable weighted fusion of local CNN and global Transformer features—79% fewer parameters than TNT-S with higher accuracy.

Edge deployment validation is increasingly common. RTR_Lite_MobileNetV2 runs on Raspberry Pi 4/5; LiteCShuffle deploys on Jetson Nano; several MobileNetV3 variants have been converted to TensorFlow Lite for Android; and one system (Gebremedhin et al., 2025) deploys a Flutter app with offline inference on ARM Cortex-A53 devices in post-conflict Ethiopia with local language support.

---

## 4. Attention mechanisms provide consistent but architecture-dependent gains

Across the literature, attention mechanisms follow a clear hierarchy for plant disease detection:

**CBAM** (channel + spatial attention) appears in the most papers and delivers the largest absolute gains, typically **+2–8%** accuracy improvement, but adds approximately 10,000 parameters per insertion. It excels in detection frameworks (YOLO variants) and multi-scale fusion architectures. On PlantDoc detection, CBAM-enhanced YOLOv6 improves mAP by **2.6–11.8%** over YOLOv5/v6/v7/v8 baselines.

**SE blocks** (squeeze-and-excitation) add minimal overhead—only **~162 extra parameters** when applied to MobileNetV2—and provide reliable **+0.18–3.6%** gains. They are the most parameter-efficient option. **ECA** (efficient channel attention) replaces SE's dimensionality reduction with 1D convolution, achieving similar or better results: **+3–9%** across tea, apple, and maize disease datasets when added to ResNet50.

**SimAM** stands alone as the only **zero-parameter** attention mechanism, adding no trainable weights while consistently improving accuracy by **1.7–2.5%**. It has been validated on EfficientNet-B0 (99.31% on PlantVillage), MnasNet (+1.7%), and YOLOv8n. For already-compressed models, SimAM offers "free" performance gains.

The most comprehensive multi-attention approach is **RTR_Lite_MobileNetV2**, which combines SE + ECA + Triplet Attention in a single MobileNetV2 framework and validates across seven datasets. **Coordinate Attention** shows strong results in GhostNet (M-GhostNet: 96.52% on Embrapa) by encoding spatial position information along height and width separately.

A critical finding from ablation studies: attention mechanism effectiveness is highly architecture-dependent. Adding CBAM to MobileNetV2 actually **decreased** accuracy by 0.86% in one study due to placement issues, while SE improved it by 0.18% with far fewer parameters. This underscores that **attention integration strategy matters as much as attention type selection**.

---

## 5. Domain adaptation and robustness techniques remain underexplored for lightweight models

The most promising approaches to bridging the lab-to-field gap fall into several categories:

**Unsupervised domain adaptation** (MSUN, Tunio et al.) aligns source and target feature distributions without requiring labeled field data. MSUN uses local maximum mean discrepancy for subdomain alignment, while Tunio et al. employ Wasserstein distance for more stable distribution matching. Neither has been applied to sub-10M-parameter architectures—a clear research opportunity.

**Contrastive and self-supervised learning** shows strong potential. CLA (Zhao et al., 2023) combines self-supervised contrastive pre-training with domain adaptation to reach **90.52%** accuracy. SC-FSL (Mu et al., 2024) achieves **79.51%** on natural potato disease images with only 30 training samples using supervised contrastive learning.

**Data augmentation** has been extensively studied. Enhanced-RICAP (2025) uses CAM-guided patch selection to outperform CutMix, MixUp, CutOut, and standard RICAP. Combining multiple mixing-based augmentations (CutMix + CutOut + MixUp + FMix) yields the best results for wild/field rice images. GAN-based augmentation (LeafyGAN, CycleGAN) helps with class imbalance but provides modest cross-domain improvements. **Diffusion model-based augmentation** is flagged as an emerging but largely unexplored technique.

**Domain-specific pretraining** on plant datasets (e.g., Pl@ntNet-300K or large plant disease collections like PDDD) outperforms ImageNet pretraining for downstream plant disease tasks, as demonstrated by PDDD-PreTrain (2023) and MS-Net (2023).

**Background-aware techniques** include Jeon et al. (2025) who propose field-adaptive background recomposition combined with UDA, achieving robust field performance across tomato, chili pepper, grape, and apple without labeled field data. Cropped PlantDoc (C-PD) approaches reduce background interference but require bounding box annotations.

---

## 6. Identified research gaps and unsolved problems

Based on thorough analysis of the 2023–2025 literature, these critical gaps emerge:

- **No lightweight model (<10M params) has been tested with explicit domain adaptation from PlantVillage to PlantDoc.** MSUN uses ResNet-50 (~25M params), Tunio uses heavyweight MViT-CNN, and ViT-MoE uses ViT-Base (~86M params). Combining lightweight architectures (MobileNetV3, ShuffleNetV2, GhostNet) with UDA techniques is essentially uncharted territory. **Our work (ShuffleNetV2 + SimAM + MMD, 1.8M params) fills this gap.**

- **Attention mechanism integration with domain adaptation is unexplored.** Papers either add attention for in-domain accuracy or apply domain adaptation without attention—no work combines both for the cross-domain plant disease problem.

- **Advanced augmentation strategies (CutMix, MixUp, RandAugment) have not been systematically evaluated on PlantVillage→PlantDoc cross-domain transfer.** Most augmentation papers evaluate within-domain performance only.

- **No paper combines knowledge distillation with domain adaptation for plant disease.** Knowledge distillation papers (MSKD, WD-YOLO) focus on model compression without addressing domain shift. Combining both could yield compact models that generalize.

- **Test-time augmentation (TTA) impact on cross-domain plant disease performance is unreported.** TTA is a free accuracy boost at inference that hasn't been benchmarked for PlantDoc.

- **FastViT, EdgeNeXt, TinyViT, EfficientFormer, and PoolFormer have zero dedicated plant disease papers.** These 2022–2023 architectures designed for mobile/edge deployment have not been evaluated on plant disease benchmarks, representing completely open experimental territory.

- **No work uses frequency-domain or Fourier-based augmentation** to simulate the domain shift between lab and field conditions for plant disease.

---

## 7. Feasible novel contributions for an 8-day implementation timeline

Given strong Python/PyTorch skills and access to PlantVillage and PlantDoc, these are ranked by novelty, feasibility, and publication impact:

**Recommended approach (highest novelty + feasibility):** A lightweight attention-enhanced architecture with explicit domain generalization for PlantVillage→PlantDoc transfer.

Specifically, the paper could propose a **MobileNetV3-Small or GhostNet backbone + SimAM/ECA attention + domain generalization augmentation pipeline (RandAugment + CutMix + frequency-domain jittering) + optional lightweight domain adaptation head**, evaluated systematically on both PlantVillage and PlantDoc. This fills the gap of no lightweight model with domain adaptation being evaluated on the PV→PD benchmark.

**Implementation plan for 8 days:**

- **Days 1–2:** Set up baseline models. Train MobileNetV3-Small, GhostNet, EfficientNet-B0, ShuffleNetV2 on PlantVillage; evaluate zero-shot on PlantDoc. This alone provides valuable benchmark data that doesn't exist.
- **Days 3–4:** Add attention mechanisms (SimAM for zero-param, ECA for lightweight) to the best-performing baseline. Implement augmentation pipeline: RandAugment + CutMix + background augmentation (random background replacement using simple segmentation).
- **Days 5–6:** Implement lightweight domain adaptation. Options: (a) Maximum Mean Discrepancy (MMD) loss between PlantVillage and unlabeled PlantDoc features—simple to implement; (b) domain-adversarial training with gradient reversal layer; (c) test-time augmentation protocol with systematic evaluation.
- **Days 7–8:** Ablation studies, comparison tables, paper writing. Include Grad-CAM visualizations for explainability.

**Baseline models to compare against (spanning architecture families):**

1. **MobileNetV3-Small** (CNN, ~2.5M params) — most common lightweight baseline
2. **EfficientNet-B0** (CNN, ~5.3M params) — strong efficiency-accuracy baseline
3. **ShuffleNetV2** (CNN, ~1.4M params) — channel-shuffle family representative
4. **GhostNet** (CNN, ~5.2M params) — ghost convolution family
5. **MobileViT-XXS** (Hybrid CNN-ViT, ~0.98M params) — lightweight transformer baseline
6. **ResNet-18** (CNN, ~11.7M params) — standard deep learning baseline (slightly above 10M but ubiquitous)

---

## 8. Key techniques for lab-to-field domain transfer

| Technique | Mechanism | Complexity | Expected Impact | Best Reference |
|-----------|-----------|------------|-----------------|----------------|
| **MMD/LMMD loss** | Aligns feature distributions between domains | Low (add loss term) | +10–15% cross-domain | MSUN (Wu et al., 2023) |
| **Wasserstein DA** | More stable distribution alignment than MMD | Medium | +13% over SOTA | Tunio et al. (2024) |
| **DANN (gradient reversal)** | Adversarial domain-invariant features | Medium | +5–10% | Standard baseline |
| **RandAugment** | Automated augmentation policy search | Low | +2–5% generalization | Widely validated |
| **CutMix + MixUp** | Region/linear interpolation of samples | Low | +1–3% | Li & Tanone (2023) |
| **Enhanced-RICAP** | CAM-guided patch selection | Medium | Outperforms all mixing methods | Frontiers (2025) |
| **Background augmentation** | Replace/blur backgrounds during training | Low-Medium | ~12% boost from bg removal | Kamal et al. (2021) |
| **GAN augmentation** | Synthetic disease image generation | High (2+ days) | Modest cross-domain gain | LeafyGAN (Singh, 2024) |
| **Domain-specific pretraining** | Pretrain on Pl@ntNet-300K instead of ImageNet | Medium | Better downstream transfer | PDDD-PreTrain (2023) |
| **Test-time augmentation** | Multiple augmented inference passes | Zero training cost | +1–3% (typically) | Unexplored for PV→PD |
| **Contrastive pretraining** | Self-supervised feature learning | Medium-High | +5–10% | CLA (Zhao, 2023) |

---

## 9. Survey papers and review articles for related work sections

These 2023–2025 surveys provide comprehensive related work and are ideal for citation:

1. **Pacal et al. (2024)** — "A Systematic Review of Deep Learning Techniques for Plant Diseases," *Artificial Intelligence Review*, 160 papers reviewed, 23K+ accesses, 140 citations. The most comprehensive and highly cited recent survey.

2. **Shafay et al. (2025)** — "Recent Advances in Plant Disease Detection: Challenges and Opportunities," *Plant Methods*. Covers RGB and hyperspectral; explicitly quantifies lab-to-field gap (95–99% → 70–85%).

3. **"Past, Present and Future of Deep Plant Leaf Disease Recognition"** (2025) — *Computers and Electronics in Agriculture*. Covers 18 datasets, preprocessing, IoT integration, XAI.

4. **Sunil et al. (2023)** — "Systematic Study on Deep Learning-Based Plant Disease Detection," *Artificial Intelligence Review*. 160 research works, 50 datasets.

5. **Nyawose et al. (2025)** — "A Review on Detection of Plant Disease Using ML and DL Approaches," *J Imaging (MDPI)*. Critical evaluation of lab vs. field performance; recommends lightweight CNNs/YOLO for field deployment.

6. **"Transfer Learning in Agriculture: A Review" (2024)** — *Artificial Intelligence Review*. Comprehensive TL review; demonstrates domain-specific pretraining superiority over ImageNet.

7. **Shoaib et al. (2023/2025)** — "An Advanced Deep Learning Models-Based Plant Disease Detection" and "Leveraging Deep Learning for Plant Disease and Pest Detection," *Frontiers in Plant Science*. Benchmark dataset comparisons.

---

## 10. Publicly available code repositories

| Repository | Description | URL |
|-----------|-------------|-----|
| **LiteCShuffle** | ShuffleNetV2 + attention, 0.15M params | https://github.com/Dsangeeta97/Litechsuffle/ |
| **HPDC-Net** | Lightweight hybrid, 0.52M params | https://github.com/ZahidFarooqKhan/HPDC-Net |
| **MSKD** | Multi-stage knowledge distillation for PlantDoc | https://github.com/QDH/MSKD |
| **PlantDoc Dataset** | Official PlantDoc benchmark (2,598 images) | https://github.com/pratikkayal/PlantDoc-Dataset |
| **PlantVillage Dataset** | Original dataset (54,309 images) | https://github.com/spMohanty/PlantVillage-Dataset |
| **Plant Disease Experiments** | AlexNet/Inception/ResNet/VGG benchmarks on PV | https://github.com/singnet/plant-disease-experiments |
| **DeepLearning_PlantDiseases** | PyTorch SOTA architectures for plant disease | https://github.com/MarkoArsenovic/DeepLearning_PlantDiseases |
| **GitHub Topic** | 100+ repositories | https://github.com/topics/plant-disease-detection |

---

## Conclusion: a clear path to a strong IEEE contribution

The research landscape reveals a paradox: lightweight models have achieved near-perfect PlantVillage accuracy with as few as **0.15M parameters**, yet cross-domain transfer to PlantDoc remains stuck at **56–82%**, and no lightweight model has been systematically evaluated with domain adaptation techniques. This gap defines the most impactful contribution available.

Three novel insights emerge from this synthesis. First, **attention mechanism effectiveness is architecture-dependent**—CBAM hurts MobileNetV2 while SE helps it—so careful ablation is essential, not just stacking attention modules. Second, **domain-specific pretraining** (on Pl@ntNet-300K or PDDD rather than ImageNet) consistently outperforms standard transfer learning but hasn't been combined with lightweight architectures for cross-domain evaluation. Third, the **newer efficient architectures** (FastViT, EdgeNeXt, TinyViT, EfficientFormer) represent completely unexplored territory for plant disease—benchmarking even one of these against established lightweight models on both PlantVillage and PlantDoc would be novel.

The strongest feasible contribution combines a lightweight backbone (MobileNetV3-Small or GhostNet), a parameter-efficient attention module (SimAM or ECA), an aggressive augmentation pipeline targeting domain shift (CutMix + RandAugment + background perturbation), and a simple domain alignment loss (MMD)—all evaluated on the PlantVillage→PlantDoc benchmark with explicit model size constraints (<5M parameters). No published paper occupies this specific intersection, and every component is implementable within the 8-day timeline.

> ⚠️ **Updated Target (April 2026, deep research verified):** The 82% RTR_Lite result is **IN-DOMAIN** and not comparable. Fair cross-domain comparison targets are:
> - **MSUN:** 56.06% on Cropped PlantDoc (27 classes, 25M params, transductive, source=20% of PV) — easier dataset, weaker protocol
> - **ViT-MoE:** 68% on modified original PD overlapping classes (~86M params, no explicit DA, inductive) — closest valid comparison
> - **Singh 2020:** 29.73% VGG16 on original uncropped PD — only prior number on original PD (not a DA paper)
> - **Tunio 2024:** 70.0% on claimed original PD — unverified protocol, do not cite without confirmation
>
> Our contribution: **First sub-5M parameter model with explicit UDA on original PlantDoc with a held-out test set.**
> Best result: **27.97% (27-cls) / 28.42% (21-cls overlapping)** with 1.8M params.
> Key finding: **Capacity bottleneck** — transductive MMD hurts at 1.8M params (20.40%) vs helps at 25M params (MSUN).
> See [research_findings.md](research_findings.md) for comprehensive protocol comparison and all verified numbers.