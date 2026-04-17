# Future Work Ideas
**Created:** 2026-04-05
**Purpose:** Paper ideas that emerged from PlantDA-Lite findings. These are separate papers, not extensions of the current submission.

---

## Idea 1: Knowledge Distillation + Domain Adaptation (KD+DA)

**Motivation:** Directly from our capacity bottleneck finding. At 1.8M params, the model cannot simultaneously memorize PlantVillage labels and adapt to PlantDoc distribution under transductive MMD. A large teacher trained with MMD could transfer the adaptation benefit to a lightweight student.

**Approach:**
- Train ResNet-50 (or ViT-Base) with MMD on PV→PD — this benefits from transductive training (MSUN showed +25% gain at 25M params)
- Distill to ShuffleNetV2 (1.8M) using knowledge distillation
- The student inherits the teacher's domain-adapted representations without needing to learn adaptation itself

**Why strong:** Directly answers the question our paper raises. Natural follow-up. The narrative writes itself: "our study identified the bottleneck; this paper solves it."

**Estimated GPU cost:** ~$5–8 on Vast.ai (~6–8 hrs)

**Expected outcome:** Student model should outperform our current 27.97% without hitting the capacity bottleneck.

---

## Idea 2: ViT-Base + Explicit UDA on PV→PlantDoc

**Motivation:** ViT-MoE (Salman et al., 2025) achieves 68% on PlantDoc using ViT-Base (~86M params) with **no explicit domain adaptation** — purely architectural generalization via Mixture of Experts. Applying explicit UDA (MMD, DANN, or LMMD) on top of ViT-Base is an untested combination that could push accuracy significantly higher.

**Evidence this could work:** MSUN showed ResNet-50 no-DA baseline is 30.78% → MSUN with LMMD is 56.06% (+25% absolute). If a similar gain applies to ViT-Base: 68% + ~20% = potentially 85–88%.

**Approach:**
- ViT-Base backbone pretrained on ImageNet
- Fine-tune on PlantVillage
- Add MMD or LMMD domain alignment loss using unlabeled PlantDoc
- Evaluate on PlantDoc test split (inductive protocol)

**Why strong:** ViT-Base + explicit UDA is an untested combination for plant disease. High potential accuracy. Clear comparison point against ViT-MoE (same backbone, adds DA).

**Estimated GPU cost:** ~$20–30 on Vast.ai (ViT-Base is expensive to train)

**Note:** This is a larger, separate paper — not a follow-up to PlantDA-Lite directly.

---

## Idea 3: Lightweight ViT + UDA (Middle Ground)

**Motivation:** There is a gap between our 1.8M params and ViT-Base's 86M. Lightweight ViT architectures (MobileViT, EfficientViT, TinyViT) sit in the 5–20M range. Our literature review found **zero dedicated plant disease papers** for FastViT, EdgeNeXt, TinyViT, EfficientFormer, or PoolFormer.

**Approach:**
- Benchmark MobileViT-S (~5.6M), EfficientViT-M4 (~8.8M), TinyViT-11M on PV→PD
- Add MMD domain adaptation to the best performer
- Compare against our PlantDA-Lite results (1.8M) and ViT-MoE (86M)

**Why strong:** Completely uncharted territory per our literature review. Even a pure benchmark paper (no DA) would be novel. Adding DA makes it stronger.

**Estimated GPU cost:** ~$8–12 on Vast.ai

---

## Priority Order

| Idea | Novelty | Effort | Follows from PlantDA-Lite? | Priority |
|------|---------|--------|---------------------------|----------|
| KD+DA | High | Low (~$8) | ✅ Directly | **1st** |
| Lightweight ViT + UDA | High | Medium (~$12) | Partially | **2nd** |
| ViT-Base + UDA | Medium | High (~$30) | No | **3rd** |

---

## Notes

- All three ideas require finishing and submitting the current PlantDA-Lite paper first
- Idea 1 (KD+DA) is the strongest follow-up — it uses the same codebase, same datasets, and directly addresses the limitation we identify in the current paper
- The capacity bottleneck finding is the key result that motivates Ideas 1 and 3
