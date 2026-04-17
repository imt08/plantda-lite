# Experiment Plan: Paper Extension (10 Extra Days)
**Created:** 2026-04-14
**Deadline:** ~2026-04-24 (10 days from today)
**Purpose:** Documents the planned experiments, rationale, and execution order for extending the PlantDA-Lite paper.

---

## Narrative Goal

The extended paper tells this story:

> "We found a capacity bottleneck in lightweight UDA. We characterized it at the class level (per-class analysis). We tried a finer-grained alignment strategy (LMMD) and knowledge distillation from a capacity-sufficient teacher (KD+DA) to overcome it. Here is what happened."

Both positive and negative outcomes are valid:
- If KD+DA beats 28.42% → "KD partially overcomes the bottleneck"
- If KD+DA fails → "The bottleneck is fundamental — even distillation from a strong teacher cannot bypass it at 1.8M params"

---

## Primary Metric Change

**Switch 21-class overlapping (n=183) to PRIMARY metric** across all experiments.

Reasons:
1. 6 non-overlapping PD classes are structurally impossible to predict with a 38-class PV-trained head
2. ViT-MoE (our main comparison) evaluated on overlapping classes
3. Removes artificially depressed numbers from impossible classes
4. More defensible to reviewers

Keep 27-class as secondary for completeness.

**Caveat to note in paper:** Our 21-class eval uses a 38-class trained model re-evaluated on overlapping subset. MSUN filtered training data to overlapping classes — a methodological difference that may depress our overlapping numbers slightly.

---

## Phase 0: Free Local Work (No GPU)

### 0a. Re-evaluate missing checkpoints on 21 overlapping classes
**Cost:** $0, ~30 min
**What:** Run overlapping-class eval (n=183) on 5 missing model variants using existing checkpoints

Missing variants:
- ShuffleNetV2 + SimAM + RandAugment
- ShuffleNetV2 + SimAM + CutMix
- ShuffleNetV2 + SimAM + RA + CM
- ShuffleNetV2 + SimAM + BgSwap
- ShuffleNetV2 + SimAM + RA + CM + MMD

**Command:**
```bash
python src/evaluate.py --checkpoint checkpoints/<name>_best.pth \
  --dataset plantdoc --pd_split test --overlapping_only
```

**First:** Verify these checkpoints exist locally.

### 0b. Per-class analysis on best model
**Cost:** $0, ~1-2 hrs
**What:** Run detailed per-class breakdown on ShuffleNetV2 + SimAM + MMD (inductive)
- Confusion matrix on PD test split (n=183 overlapping)
- Per-class accuracy: which of the 21 overlapping classes does model get right?
- Which classes are completely zero?
- Is there a pattern (leaf texture vs spot pattern classes)?

**Output:** Figure for paper + table showing per-class breakdown

**Command:**
```bash
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_simam_mmd_best.pth \
  --dataset plantdoc --pd_split test --overlapping_only --per_class
```

---

## Phase 1: LMMD Experiment

### What is LMMD
Local MMD (class-conditional MMD). Instead of aligning entire source and target distributions as one blob, align per-class subdomains. For each class c, align source features of class c against target features predicted (via soft weights) to be class c.

```
L_LMMD = Σ_c w_c || mean(φ_s, class=c) - mean(φ_t, class=c) ||²_H
```

Target class weights = model's softmax predictions (no target labels used).

### Implementation
- Modify `src/train.py` MMD loss function
- Add soft-weight computation from target predictions
- Same hyperparameters as global MMD (α=0.1, batch_size=128)
- Same inductive protocol (PD train split for alignment, test split held out)

### Expected outcome
- At 1.8M params with ~22% PD accuracy, soft weights are noisy
- LMMD may match global MMD, slightly beat it, or underperform
- **Either result is useful for the paper**

### GPU cost: ~$2-3 (1 training run, ~3 hrs)

### Adds to paper
- 1 new row in Table I: `+ SimAM + LMMD (inductive)`
- Comparison: LMMD vs global MMD at small scale
- Sets up rationale for using LMMD for teacher

---

## Phase 2: KD+DA Experiment

### Rationale
The open question from the paper: "Can a capacity-sufficient teacher trained with transductive MMD transfer domain-adapted representations to a lightweight student, bypassing the capacity bottleneck?"

### Architecture

**Teacher: ResNet-50**
- Pretrained: ImageNet
- Fine-tuned on: PlantVillage (38 classes, 63K+ images, 90% of PV)
- DA method: LMMD (class-conditional, use best method from Phase 1)
- Protocol: **Transductive** — all 2,578 PD images for alignment
  - Why transductive for teacher: This is exactly what the bottleneck finding says ResNet-50 can do but ShuffleNetV2 cannot. Teacher has capacity to simultaneously classify PV and adapt to PD transductively.
- Evaluation: PD test split, 21 overlapping classes (n=183)
- Expected accuracy: 35-50% on 21-cls (harder than MSUN's 56% because original PD, not cropped)

**Student: ShuffleNetV2 + SimAM**
- Pretrained: ImageNet (fresh, not from our existing checkpoint)
- Fine-tuned via knowledge distillation from teacher
- Loss: KL divergence between teacher and student soft logits (temperature T=4)
  - No MMD loss — student never runs domain adaptation itself
  - This is the key: student inherits domain-adapted features without competing objectives
- Protocol: Evaluated on PD test split, 21 overlapping classes (n=183)
- Compare against: 28.42% (our current best, inductive MMD)

### Training order
```
Step 1: Train ResNet-50 teacher
        - Fine-tune on PV (38 cls)
        - Add LMMD toward all 2,578 PD images (transductive)
        - Evaluate teacher on n=183 (21-cls overlapping)
        - Save teacher checkpoint

Step 2: Distill teacher → ShuffleNetV2 student
        - Student trained on PV with teacher soft labels
        - No MMD/LMMD loss on student
        - Temperature T=4 for soft label distillation
        - Evaluate student on n=183 (21-cls overlapping)
```

### What the results mean

| Outcome | Interpretation |
|---------|----------------|
| Student > 28.42% | KD partially overcomes bottleneck — teacher's transductive adaptation transfers |
| Student ≈ 28.42% | KD provides no benefit beyond direct inductive MMD |
| Student < 28.42% | Bottleneck is fundamental — even distillation cannot bypass it |
| Teacher > student transductive (22.56%) | Confirms capacity threshold — ResNet-50 clears it, ShuffleNetV2 doesn't |

### GPU cost: ~$8-10
- Teacher training: ~$4-5 (ResNet-50 is ~4x slower than ShuffleNetV2)
- Student distillation: ~$2-3 (same speed as current training)

### Adds to paper
- New section or extended results: "Addressing the Capacity Bottleneck via KD"
- Teacher result = first ResNet-50 + LMMD number on original PlantDoc (novel)
- Student result = tests whether KD bypasses the bottleneck

---

## Phase 3: Paper Updates

### Table I changes
- Add primary column: 21-cls (n=183)
- Make 27-cls secondary
- Add new rows: LMMD, KD teacher, KD student

### Table II (comparison with prior work) changes
- Primary comparison now 21-cls
- Add note clarifying MSUN used C-PD (easier) vs our original PD
- Add Tunio 2024 with caveat (protocol unverified)

### New figure: Per-class analysis
- Bar chart: per-class accuracy for best model on 21 overlapping classes
- Highlights which classes transfer and which don't

### Updated conclusion
- No longer ends on open question only
- Reports what LMMD and KD actually did
- Honest about whether bottleneck was overcome

### Updated limitations
- Note the 21-class vs 38-class head issue
- Note n=183 small test set
- Note original PD vs C-PD difference from MSUN

---

## Timeline

```
Day 1:   Phase 0 — check checkpoints, re-eval missing variants, per-class analysis
Day 2-3: Implement LMMD locally, debug on small batch
Day 3-4: Implement KD+DA locally (teacher script + distillation script), debug
Day 5:   GPU Session 1 — LMMD experiment (~$2-3)
Day 6:   GPU Session 2 — ResNet-50 teacher training (~$4-5)
Day 7:   GPU Session 3 — Student distillation (~$2-3)
Day 8-9: Integrate all results, update paper
Day 10:  Final review + submit
```

**Total estimated GPU cost:** ~$12-15

---

## Optional (only if time + budget remain)

### ResNet-18 teacher experiment
- Train ResNet-18 (11.7M params) with transductive LMMD
- Does it also clear the capacity threshold, or does it also bottleneck?
- Would establish approximate capacity threshold range (between 1.8M and 11.7M, or between 11.7M and 25M)
- Cost: ~$2-3 additional
- Only run if ResNet-50 KD works and results are interesting

---

## Key Decisions Made

1. **21-class overlapping = primary metric** (not 27-class)
2. **Teacher uses transductive LMMD** (not inductive, not global MMD) — this directly tests the open question
3. **Student uses no MMD** — pure KD, inherits teacher's adapted features
4. **ResNet-50 as teacher** (not ResNet-18) — maximizes chance of KD working; ResNet-18 optional later
5. **Inductive protocol for student evaluation** (n=183 held-out) — same as our current best model
6. **LMMD experiment first** — if LMMD works better than MMD, use it for teacher; either way teacher uses LMMD
7. **Original PlantDoc throughout** (not cropped) — harder, cleaner, novel benchmark

---

## Notes on Comparison with MSUN

Direct numerical comparison with MSUN (56.06%) is NOT valid because:
- MSUN: Cropped PD (easier), transductive, 20-class, 10K source images
- Ours: Original PD (harder), inductive, 21-class, 63K source images

The paper should present these as complementary, not competitive:
> "MSUN establishes what is achievable at 25M params on cropped PlantDoc. We establish what is achievable at 1.8M params on the harder original PlantDoc — a different and arguably more realistic deployment scenario."
