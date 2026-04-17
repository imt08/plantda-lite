# Paper Writing Guide & Reference
**Last Updated:** 2026-04-04
**Purpose:** Complete reference for writing and submitting the ICETCI 2026 paper. Use this document at the start of every paper-writing session.

---

## 1. Submission Details

- **Conference:** ICETCI 2026 — International Conference on Emerging Techniques in Computational Intelligence
- **Venue:** Mahindra University, Hyderabad, India
- **Dates:** August 19–22, 2026
- **Submission Portal:** https://edas.info/N34670
- **Instructions Page:** https://ietcint.com/user/instructions
- **Page Limit:** 8 pages (including figures, tables, references). Extra pages allowed at $50/page (max 2 extra).
- **Format:** IEEE two-column, A4 paper
- **Review Process:** 4+ peer reviews per paper
- **Publisher:** IEEE Xplore

### ICETCI 2024 Stats (for reference)
- 450+ submissions → ~100 accepted → **~22% acceptance rate**
- Papers from IITs, NITs, ISRO, Bosch — not a trivial venue
- Agriculture AI is explicitly on ICETCI 2026's radar (track: "Quantum-Assisted Machine Learning for Agriculture")

---

## 2. IEEE Template

- **Template directory:** `d:\learning\research_papers\plantda-lite\IEEE-conference-template-062824\`
- **Main file:** `IEEE-conference-template-062824.tex`
- **Class file:** `IEEEtran.cls`
- **Output paper file to create:** `paper\plantda_lite_icetci2026.tex`
- Author has **no LaTeX experience** — prefer LaTeX over Word, so explain any LaTeX syntax used.

### Key LaTeX rules from template
- Do NOT alter margins, fonts, column widths — IEEEtran handles all formatting
- Figures and tables go at top/bottom of columns, not middle
- Figure captions go **below** figures; table captions go **above** tables
- Use `\cite{}` for references, `\eqref{}` for equations
- Use `{align}` not `{eqnarray}` for equations
- No symbols, special characters, footnotes, or math in title or abstract
- Remove ALL template guidance text before submission

---

## 3. IEEE AI Disclosure Policy

**Required:** Disclose AI use in the Acknowledgements section.
**Does it affect acceptance?** No — IEEE policy does not reject papers based on AI assistance alone.
**What to disclose:** The AI system used, which sections it assisted with.

**Acknowledgement line to include:**
> "The author used Claude (Anthropic) to assist with manuscript writing and editing."

---

## 4. Author Details

- **Name:** Mahendra Garapati
- **Affiliation:** Independent Researcher
- **Location:** Hyderabad, India
- **Email:** [author to fill in]
- Single author — remove extra author blocks from template

---

## 5. Paper Title (Final)

> **"Lightweight Domain Adaptation for Plant Disease Detection: A Systematic Study of Sub-5M Parameter Models on PlantVillage→PlantDoc Transfer"**

---

## 6. Abstract (Final — ~183 words)

Plant disease detection models trained on controlled laboratory datasets such as PlantVillage routinely achieve over 99% accuracy, yet suffer severe performance degradation when evaluated on real-world field images. This domain gap poses a critical barrier to practical deployment, particularly for lightweight models intended for mobile and edge devices. While unsupervised domain adaptation (UDA) methods have demonstrated promising results for large models, their effectiveness under strict parameter constraints remains unstudied. In this paper, we present a systematic study of sub-5M parameter architectures — MobileNetV3-Small, ShuffleNetV2, and GhostNet — augmented with SimAM attention and Maximum Mean Discrepancy (MMD)-based domain adaptation, evaluated on the PlantVillage→PlantDoc cross-domain benchmark. Through comprehensive ablation experiments, we find that MMD alignment yields a +5.51% accuracy improvement over the best lightweight baseline, while standard augmentation strategies provide no measurable cross-domain benefit. Furthermore, we identify a capacity bottleneck that prevents small models from benefiting from transductive domain adaptation. Our results demonstrate that below a capacity threshold, increased target domain exposure during training actively degrades performance — suggesting that lightweight UDA requires fundamentally different adaptation strategies than their heavyweight counterparts.

---

## 7. Paper Framing & Contribution

### What this paper IS
A **systematic study / diagnostic paper** — not a model proposal. The contribution is the study itself and its findings.

### Core contribution (state explicitly in intro)
> "First systematic study of sub-5M parameter models with unsupervised domain adaptation on the PlantVillage→PlantDoc benchmark."

This gap is **verified by the literature review** — MSUN uses ResNet-50 (25M), Tunio uses heavyweight MViT-CNN, ViT-MoE uses ViT-Base (86M). No paper has done this with <5M params.

### Key findings to highlight
1. **MMD works:** +5.51% over best lightweight baseline (ShuffleNetV2 + SimAM: 22.46% → 27.97%)
2. **Augmentations don't help cross-domain:** RandAugment, CutMix, BgSwap all failed to improve PlantDoc accuracy
3. **Capacity bottleneck (the most important finding):** At 1.8M params, transductive MMD *hurts* (-7.57%). Model hits 100% train acc from epoch 26 — cannot simultaneously memorize PV labels and adapt to PD distribution. Below a capacity threshold, increased target domain exposure actively degrades performance.
4. **TTA provides no benefit** — domain gap too large for inference-time augmentation to help

### What NOT to claim
- Do NOT claim competitive accuracy vs MSUN (27.97% vs 56% is not competitive even accounting for protocol)
- Do NOT use "parameter efficiency" framing to dress up the number — reviewers will see through it
- Do NOT say "we beat SOTA" — RTR_Lite's 82% is IN-DOMAIN, not comparable
- The paper is honest: numbers are lower, but the study fills a documented gap

### Framing for low numbers
Explain the protocol difference clearly — our evaluation is **stricter**:

| Aspect | Our Protocol | MSUN / Standard UDA |
|--------|-------------|---------------------|
| Target data for DA | PD train split only | All target images |
| Test set | PD test split (held-out, n=236) | Same as DA images (transductive) |
| Classes | All 27 PD classes | 20 overlapping classes only |
| Dataset | Original PlantDoc (harder) | Cropped PlantDoc (easier) |

---

## 8. Final Results (for paper tables)

### Best Configuration
- **Model:** ShuffleNetV2 + SimAM + MMD (inductive)
- **Parameters:** 1.80M
- **PlantVillage Val Acc:** 99.49%
- **PlantDoc Test Acc (27-class):** 27.97%
- **PlantDoc Test Acc (21-class overlapping):** 28.42%

### Full Results Table

| Model | Params | PV Acc | PD Acc (27-class) | PD Acc (21-class) |
|-------|--------|--------|-------------------|-------------------|
| MobileNetV3-Small | 1.56M | 99.89% | 19.07% | 16.39% |
| ShuffleNetV2 | 1.80M | 99.84% | 22.03% | 20.22% |
| GhostNet | 3.95M | 99.66% | 9.75% | 10.38% |
| ShuffleNetV2 + SimAM | 1.80M | 99.87% | 22.46% | 23.50% |
| ShuffleNetV2 + SimAM + RandAugment | 1.80M | 99.87% | 22.46% | — |
| ShuffleNetV2 + SimAM + CutMix | 1.80M | 99.96% | 19.49% | — |
| ShuffleNetV2 + SimAM + RA + CM | 1.80M | 99.96% | 19.49% | — |
| ShuffleNetV2 + SimAM + BgSwap | 1.80M | 99.87% | 22.46% | — |
| **ShuffleNetV2 + SimAM + MMD (inductive)** | **1.80M** | **99.49%** | **27.97%** | **28.42%** |
| ShuffleNetV2 + SimAM + RA + CM + MMD | 1.80M | 98.83% | 27.12% | — |
| ShuffleNetV2 + SimAM + MMD (transductive) | 1.80M | 99.52% | 20.40% | 22.56% |

> PD Acc uses `--pd_split test` (n=236) for inductive models; `--pd_split all` (n=2578) for transductive.

### Literature Comparison

| Model | Params | PD Acc | Protocol |
|-------|--------|--------|----------|
| MSUN (ResNet-50) | ~25M | 56.06% | Cropped PD, 20 classes, transductive |
| ViT-MoE | ~86M | 68% | PD subset, transductive |
| **Ours (best)** | **1.8M** | **27.97%** | Original PD, 27 classes, inductive |

---

## 9. Paper Structure & Status

| Section | Target Length | Status |
|---------|--------------|--------|
| Title | — | ✅ Done |
| Abstract | ~183 words | ✅ Done |
| I. Introduction | ~400 words | ⬜ Not started |
| II. Related Work | ~300 words | ⬜ Not started |
| III. Methodology | ~500 words | ⬜ Not started |
| IV. Experimental Setup | ~300 words | ⬜ Not started |
| V. Results & Discussion | ~400 words | ⬜ Not started |
| VI. Conclusion | ~150 words | ⬜ Not started |
| References | ~15–20 citations | ⬜ Not started |
| Acknowledgements | 1–2 lines | ⬜ Not started |

---

## 10. Figures Needed

| Figure | Status | Notes |
|--------|--------|-------|
| Training curves (PV acc + PD acc over epochs) | ⬜ Not generated | Need to run plotting script |
| Ablation bar chart | ⬜ Not generated | Visual version of results table |
| Grad-CAM (correct prediction) | ⬜ Select from saved | Model focusing on diseased leaf area, not background |
| Grad-CAM (incorrect prediction) | ⬜ Select from saved | Model focusing on background — shows why it fails |

**Grad-CAM images saved at:** `results/figures/gradcam/`
**What to look for in good Grad-CAM:**
- Correct: heat concentrated on leaf lesion/disease spot
- Incorrect: heat on background, soil, or non-diseased area

---

## 11. Key References to Cite

| Paper | Why Cite |
|-------|----------|
| MSUN (Wu et al., 2023) — Plant Phenomics | Primary DA comparison, documents the gap our paper fills |
| ViT-MoE (Salman et al., 2025) — Frontiers Plant Sci. | Best cross-domain result, our upper bound context |
| SimAM (Yang et al., 2021) | Attention module we use |
| MMD (Gretton et al., 2012) | MMD loss foundation |
| PlantDoc (Singh et al., 2020) | Target dataset |
| PlantVillage (Hughes & Salathé, 2015) | Source dataset |
| Pacal et al. (2024) — AI Review | Survey for related work |
| Shafay et al. (2025) — Plant Methods | Survey, quantifies lab-to-field gap |
| RTR_Lite (2025) — Smart Agri. Tech. | Note: IN-DOMAIN result, cite with clarification |
| LiteCShuffle (2025) | Lightweight baseline comparison |
| RandAugment (Cubuk et al., 2020) | Augmentation we tested |
| CutMix (Yun et al., 2019) | Augmentation we tested |

---

## 12. Writing Tone & Style Rules

- **Frame as a study, not a model proposal** — "we study", "we evaluate", "we find", not "we propose"
- **Be honest about numbers** — explain protocol differences, don't dress up 27.97%
- **Negative results are contributions** — augmentation failure and transductive MMD failure are findings, not failures to hide
- **End sections on insights, not scores** — the capacity bottleneck finding is more interesting than the number
- **No overselling** — reviewers will reject if they smell overselling
- Short, direct sentences. No filler.

---

## 13. Future Work (for conclusion)

Primary: **Knowledge Distillation + Domain Adaptation (KD+DA)**
- Train large teacher (ResNet-50) with MMD → distill to ShuffleNetV2
- Directly motivated by the capacity bottleneck finding
- Estimated cost: ~$5–8 GPU on Vast.ai (~6–8 hrs)
- This is a separate paper, not an extension of this one

Secondary ideas (from implementation_plan.md):
- Modern edge architectures (FastViT, EdgeNeXt, TinyViT) — zero plant disease papers exist
- Domain-specific pretraining on Pl@ntNet-300K
- Contrastive learning (CLA achieved 90.52%)

---

## 14. Workflow Notes

- **LaTeX compiler:** Use pdflatex or overleaf
- **Template path:** `IEEE-conference-template-062824\IEEE-conference-template-062824.tex`
- **Paper output path:** Create `paper\` directory, main file `plantda_lite_icetci2026.tex`
- **Figures path:** Place all figures in `paper\figures\`
- All experiment results in: `results/baselines/` and `results/training_logs/`
- Grad-CAM figures in: `results/figures/gradcam/`
- Full experiment tracker: `docs/experiment_tracker.md`
- Literature review: `docs/literature_review.md`
