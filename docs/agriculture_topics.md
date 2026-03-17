# Agriculture + Deep Learning: Research Topics

## Context

- **Target Conference:** ICETCI 2026 (Hyderabad, Aug 19-22)
- **Submission Deadline:** March 20, 2026
- **Timeline:** 8 days
- **Compute Budget:** ~$50 USD
- **Researcher:** Solo, new to research
- **Goal:** Published IEEE paper for Masters application

---

## The Core Problem

Plant disease detection models show a significant **lab-to-field performance gap**:

| Setting | Typical Accuracy |
|---------|------------------|
| Lab images (PlantVillage) | 95-99% |
| Real-world images (PlantDoc) | 68-82% |

**Why this gap exists:**
- Variable lighting conditions in fields
- Different camera angles and distances
- Background clutter (soil, other plants)
- Mixed disease severity stages
- Different image resolutions

---

## Available Datasets

| Dataset | Images | Classes | Type | Source |
|---------|--------|---------|------|--------|
| **PlantVillage** | 54,306 | 38 (14 crops, 26 diseases) | Lab/controlled | [Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) |
| **PlantDoc** | 2,598 | 27 (13 crops, 17 diseases) | Real-world/field | [Kaggle](https://www.kaggle.com/datasets/pratikkayal/plantdoc-dataset) |

**Typical evaluation setup:**
- Train on PlantVillage
- Test on PlantDoc (cross-domain evaluation)

---

## Topic 1: Lightweight Robust Model for Real-World Plant Disease Detection

### Problem Statement
Existing plant disease models achieve 99%+ accuracy on lab datasets but drop to 70% in real-world conditions. Additionally, most high-performing models (ResNet, ViT) are too large for mobile deployment, which is critical for farmers in India who primarily use smartphones.

### Proposed Approach
Develop a lightweight model (MobileNetV3/EfficientNet-based) that:
1. Maintains accuracy on lab images
2. Shows improved robustness on real-world images
3. Is deployable on mobile devices (<10MB, <200ms inference)

### What You'll Learn
- CNN architectures (MobileNet, EfficientNet)
- Transfer learning and fine-tuning
- Model optimization for edge deployment
- Cross-domain evaluation

### Novelty Angles
- Combine robustness techniques with efficiency constraints
- Attention mechanisms in lightweight architectures
- India-specific crop focus

### Feasibility: ⭐⭐⭐⭐⭐
- Datasets ready on Kaggle
- Clear baselines exist
- Doable in 8 days

---

### Deep Research Prompt for Topic 1

```
I am researching lightweight and robust deep learning models for plant disease detection, targeting a conference paper submission.

## Context
- Problem: Plant disease models achieve 99% on lab datasets (PlantVillage) but drop to 70-80% on real-world field images (PlantDoc)
- Additional constraint: Model must be lightweight for mobile/edge deployment
- Datasets: PlantVillage (54K images, 38 classes), PlantDoc (2.6K images, 27 classes)
- Target: IEEE conference paper
- Timeline: 8 days to complete research and paper

## Research Questions
1. What lightweight architectures (MobileNetV3, EfficientNet, ShuffleNet, etc.) have been applied to plant disease detection in 2023-2025?
2. What techniques have been used to improve robustness/generalization from lab to field conditions?
3. What is the current state-of-the-art accuracy on PlantDoc when trained on PlantVillage?
4. What attention mechanisms or architectural modifications have been added to lightweight models for this task?
5. What are the reported model sizes, inference times, and accuracy trade-offs?

## For Each Relevant Paper, Extract:
- Title, authors, venue, year
- Architecture used
- Dataset(s) used
- Training methodology (augmentation, regularization, etc.)
- Results: Accuracy on PlantVillage, Accuracy on PlantDoc/real-world
- Model size and inference time (if reported)
- Key limitations mentioned

## Output Required:
1. Summary table of papers with above fields
2. Identified gaps in current research
3. Suggested novel contributions that would be feasible in 8 days
4. Recommended baseline models to compare against
5. Any publicly available code repositories for these papers
```

---

## Topic 2: Vision Transformer vs CNN Benchmark for Indian Crop Diseases

### Problem Statement
Vision Transformers (ViT, Swin, DeiT) have shown strong results in image classification, but their performance vs CNNs specifically for crops relevant to Indian agriculture (rice, wheat, cotton, tomato) is not well-studied. Additionally, the robustness of these architectures under real-world conditions varies significantly.

### Proposed Approach
Systematic benchmark comparing:
- CNNs: ResNet50, EfficientNet-B0, MobileNetV3
- Transformers: ViT-Small, Swin-Tiny, DeiT-Small

Evaluated on:
- In-domain accuracy (PlantVillage)
- Cross-domain accuracy (PlantDoc)
- Per-crop analysis for Indian crops

### What You'll Learn
- Vision Transformer architecture in depth
- Attention mechanisms
- Systematic benchmarking methodology
- Cross-domain evaluation

### Novelty Angles
- India-specific crop focus
- Robustness comparison (not just accuracy)
- Analysis of where each architecture fails

### Feasibility: ⭐⭐⭐⭐
- More experiments to run
- Needs careful experimental design
- Doable but tighter timeline

---

### Deep Research Prompt for Topic 2

```
I am researching a systematic comparison of Vision Transformers vs CNNs for plant disease classification, with a focus on Indian crops.

## Context
- Goal: Benchmark ViT-based models against CNNs for plant disease detection
- Focus: Crops relevant to Indian agriculture (rice, wheat, cotton, tomato, potato)
- Key question: Which architecture is more robust when tested on real-world field images?
- Datasets: PlantVillage, PlantDoc
- Target: IEEE conference paper

## Research Questions
1. What papers (2023-2025) compare Vision Transformers vs CNNs for plant disease detection?
2. What ViT variants have been applied? (ViT, Swin, DeiT, CvT, etc.)
3. How do these architectures perform on cross-domain evaluation (train on lab, test on field)?
4. Are there any India-specific plant disease studies using Transformers?
5. What are the computational requirements (params, FLOPs, training time) for each architecture?
6. What pre-training strategies work best (ImageNet, agricultural datasets)?

## For Each Relevant Paper, Extract:
- Title, authors, venue, year
- Architectures compared
- Dataset(s) used
- Pre-training approach
- Results: Accuracy, F1-score for each architecture
- Cross-domain results (if reported)
- Computational cost
- Key findings on architecture strengths/weaknesses

## Output Required:
1. Summary table comparing architectures across papers
2. Gap analysis: What comparisons have NOT been done?
3. Specific Indian crop diseases that are understudied
4. Recommended experimental setup for a fair benchmark
5. Available pre-trained models and code repositories
```

---

## Topic 3: Efficient Vision Transformers for Plant Disease Detection

### Problem Statement
Vision Transformers achieve superior robustness on real-world plant images (88% vs 53% for CNNs on one study), but they are computationally expensive. Can we create an efficient ViT variant that maintains robustness while being deployable on resource-constrained devices?

### Proposed Approach
Apply efficiency techniques to Vision Transformers:
- Knowledge distillation from large ViT to small ViT
- Pruning attention heads
- Quantization (INT8)
- Token pruning/merging

Evaluate trade-off between:
- Accuracy (in-domain and cross-domain)
- Model size
- Inference speed

### What You'll Learn
- Vision Transformer architecture deeply
- Attention mechanisms
- Model compression techniques
- Knowledge distillation

### Novelty Angles
- First study on efficient ViT specifically for plant disease
- Robustness-efficiency trade-off analysis
- Edge deployment focus

### Feasibility: ⭐⭐⭐
- More complex implementation
- May need more compute for distillation
- Ambitious for 8 days but possible with existing tools

---

### Deep Research Prompt for Topic 3

```
I am researching efficient Vision Transformer models for plant disease detection, focusing on maintaining robustness while reducing computational cost.

## Context
- Problem: Vision Transformers show better robustness than CNNs on real-world plant images, but are too large for edge deployment
- Goal: Apply efficiency techniques (distillation, pruning, quantization) to ViT for plant disease detection
- Constraint: Final model should be deployable on mobile/edge devices
- Datasets: PlantVillage, PlantDoc
- Target: IEEE conference paper

## Research Questions
1. What efficient Vision Transformer variants exist? (DeiT, MobileViT, EfficientViT, TinyViT, etc.)
2. Have any efficiency techniques been applied to ViT for agricultural/plant applications?
3. What knowledge distillation approaches work for ViT in image classification?
4. What is the accuracy-efficiency trade-off for plant disease detection?
5. What pruning or quantization methods have been applied to ViT?
6. Are there any studies on deploying ViT models on edge devices for agriculture?

## For Each Relevant Paper, Extract:
- Title, authors, venue, year
- Base architecture and efficiency technique used
- Dataset(s) used
- Results: Accuracy, model size, inference time
- Compression ratio achieved
- Deployment target (GPU, mobile, edge)
- Code availability

## Output Required:
1. Summary table of efficient ViT methods
2. Gap analysis: What hasn't been tried for plant disease?
3. Recommended efficiency techniques for 8-day timeline
4. Available pre-trained efficient ViT models
5. Tools/libraries for model compression (distillation, quantization)
6. Feasibility assessment for each approach
```

---

## Comparison Summary

| Aspect | Topic 1 (Lightweight CNN) | Topic 2 (ViT vs CNN Benchmark) | Topic 3 (Efficient ViT) |
|--------|---------------------------|--------------------------------|-------------------------|
| **Core focus** | Robustness + efficiency in CNNs | Architecture comparison | ViT compression |
| **Learning** | CNNs, transfer learning | ViT architecture, benchmarking | ViT deeply, compression |
| **Novelty** | Combined robustness+efficiency | India-specific + robustness focus | First efficient ViT for plants |
| **Complexity** | Low | Medium | High |
| **8-day feasibility** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| **Acceptance odds** | High | High | Medium-High |

---

## Topic 4: Few-Shot Learning for Rare/Emerging Plant Diseases

### Problem Statement
Deep learning models need thousands of labeled images per disease class. But rare diseases, new disease variants, and diseases in understudied crops have very few labeled samples. Few-shot learning (FSL) can detect diseases with only 1-5 examples, but current FSL methods fail when moving from lab images to field conditions.

### The Gap
- Current FSL methods achieve 80-90% on PlantVillage (same domain)
- Performance drops sharply (to 50-60%) when tested on field images
- Cross-domain few-shot learning for plant disease is largely unexplored

### Proposed Approach
- Use prototypical networks or siamese networks
- Train on PlantVillage with diverse augmentation
- Test on PlantDoc with only 1-5 examples per new disease
- Compare with fine-tuning baselines

### What You'll Learn
- Meta-learning fundamentals
- Metric learning (prototypical networks)
- Cross-domain generalization
- Few-shot evaluation protocols

### Novelty Angles
- Cross-domain few-shot plant disease detection
- Bridging lab-to-field gap with limited samples
- Practical scenario for new/emerging diseases

### Feasibility: ⭐⭐⭐⭐
- Requires understanding meta-learning
- Libraries exist (learn2learn, easyfsl)
- Novel angle with real-world relevance

---

### Deep Research Prompt for Topic 4

```
I am researching few-shot learning for plant disease detection, specifically focusing on cross-domain generalization (lab to field).

## Context
- Problem: Deep learning needs thousands of labeled images, but rare/emerging diseases have very few samples
- Additional challenge: Few-shot models trained on lab images fail on real-world field images
- Datasets: PlantVillage (lab), PlantDoc (field)
- Target: IEEE conference paper
- Timeline: 8 days

## Research Questions
1. What few-shot learning methods have been applied to plant disease detection (2023-2025)?
2. What architectures are used? (Siamese networks, Prototypical networks, MAML, etc.)
3. How do these methods perform on cross-domain evaluation (train on PlantVillage, test on PlantDoc)?
4. What is the accuracy for 1-shot, 5-shot, 10-shot scenarios?
5. What techniques improve cross-domain few-shot performance?
6. Are there any studies combining few-shot learning with domain adaptation for agriculture?

## For Each Relevant Paper, Extract:
- Title, authors, venue, year
- Few-shot method used
- Backbone architecture
- Dataset(s) used
- N-way K-shot setup
- Results: Accuracy for different shot scenarios
- Cross-domain results (if any)
- Code availability

## Output Required:
1. Summary table of few-shot plant disease papers
2. Gap analysis: What hasn't been studied?
3. Best performing methods and their limitations
4. Recommended approach for 8-day timeline
5. Available libraries and code (learn2learn, easyfsl, etc.)
```

---

## Topic 5: Weed vs Crop Classification with Lightweight Models

### Problem Statement
Precise weed detection is critical for targeted herbicide application, reducing chemical usage and costs. The challenge: weeds and crops look very similar, especially at early growth stages. Models need to be lightweight for real-time drone/robot deployment.

### The Gap
- High-accuracy models (YOLOv8, ViT) are too heavy for edge devices
- Lightweight models struggle with weed-crop similarity
- Performance drops significantly in varied field conditions

### Available Datasets
- CottonWeedID15: 15 weed species in cotton fields
- DeepWeeds: 9 weed species from Australia
- Plant Seedlings Dataset: Crop vs weed classification

### Proposed Approach
- Fine-tune MobileNetV3/EfficientNet for weed-crop classification
- Apply knowledge distillation from larger model
- Evaluate on multiple weed datasets
- Measure inference time on edge devices (simulated)

### What You'll Learn
- Object classification architectures
- Knowledge distillation
- Edge deployment considerations
- Multi-dataset evaluation

### Novelty Angles
- Lightweight model specifically optimized for weed detection
- Cross-dataset generalization study
- Efficiency-accuracy trade-off analysis

### Feasibility: ⭐⭐⭐⭐
- Multiple datasets available
- Clear baselines exist
- Doable in 8 days

---

### Deep Research Prompt for Topic 5

```
I am researching lightweight deep learning models for weed vs crop classification, targeting deployment on edge devices (drones, robots).

## Context
- Problem: Weeds and crops look similar, making classification challenging
- Constraint: Models must be lightweight for real-time edge deployment
- Datasets: CottonWeedID15, DeepWeeds, Plant Seedlings Dataset
- Target: IEEE conference paper
- Timeline: 8 days

## Research Questions
1. What lightweight architectures have been applied to weed detection (2023-2025)?
2. What accuracy vs inference time trade-offs have been reported?
3. How do models perform across different weed datasets (generalization)?
4. What attention mechanisms or architectural modifications improve weed-crop discrimination?
5. What knowledge distillation approaches have been used for weed detection?
6. What are the deployment targets and constraints in recent papers?

## For Each Relevant Paper, Extract:
- Title, authors, venue, year
- Architecture used
- Dataset(s) used
- Results: Accuracy, mAP, F1-score
- Model size (parameters, MB)
- Inference time
- Deployment target
- Key limitations

## Output Required:
1. Summary table of lightweight weed detection papers
2. Gap analysis: What hasn't been studied?
3. Best performing lightweight models
4. Recommended approach for 8-day timeline
5. Available datasets with download links
6. Code repositories
```

---

## Topic 6: Multi-Crop Disease Detection with Single Unified Model

### Problem Statement
Most plant disease models are trained for a single crop (e.g., tomato diseases only). In practice, farmers grow multiple crops and need a single app/model that works across all their crops. Training separate models per crop is inefficient and impractical.

### The Gap
- Most papers focus on single-crop disease detection
- Multi-crop models struggle with class imbalance (some crops have more disease data)
- Generalization across diverse crop types is understudied

### Proposed Approach
- Train a single model on PlantVillage (14 crops, 26 diseases)
- Analyze per-crop performance
- Apply class balancing techniques
- Test generalization to new crops not seen in training

### What You'll Learn
- Multi-class classification
- Class imbalance handling
- Transfer learning across crops
- Per-class performance analysis

### Novelty Angles
- Systematic analysis of multi-crop model performance
- Class balancing strategies for plant disease
- Zero-shot transfer to new crops

### Feasibility: ⭐⭐⭐⭐⭐
- Single dataset (PlantVillage)
- Clear experimental design
- Straightforward implementation

---

### Deep Research Prompt for Topic 6

```
I am researching unified multi-crop disease detection models that can identify diseases across multiple crop types with a single model.

## Context
- Problem: Farmers need a single model for multiple crops, not separate models per crop
- Challenge: Class imbalance across crops and diseases
- Dataset: PlantVillage (14 crops, 26 diseases, 38 classes total)
- Target: IEEE conference paper
- Timeline: 8 days

## Research Questions
1. What papers (2023-2025) address multi-crop disease detection with a single model?
2. How do models handle class imbalance across crops and diseases?
3. What is the per-crop accuracy breakdown in multi-crop models?
4. Can models generalize to new crops not seen during training (zero-shot)?
5. What architectures work best for multi-class plant disease classification?
6. How does performance compare to crop-specific models?

## For Each Relevant Paper, Extract:
- Title, authors, venue, year
- Number of crops and diseases covered
- Architecture used
- Class balancing technique (if any)
- Results: Overall accuracy, per-crop accuracy
- Generalization results (if any)
- Key findings and limitations

## Output Required:
1. Summary table of multi-crop disease papers
2. Gap analysis: What hasn't been studied?
3. Class imbalance in PlantVillage dataset
4. Recommended balancing techniques
5. Experimental design for multi-crop evaluation
6. Available code and baselines
```

---

## Topic 7: Small Object Detection for Agricultural Pests

### Problem Statement
Detecting small pests (aphids, whiteflies, mites) is critical for early intervention but extremely challenging. These insects are often <3mm and appear as tiny specks in images. Standard object detection models fail on such small objects.

### The Gap
- Standard YOLO/Faster R-CNN struggle with objects <32 pixels
- High-resolution processing is computationally expensive
- Limited labeled datasets for small agricultural pests

### Available Datasets
- IP102: 102 pest species, 75,000+ images
- Pest24: 24 common agricultural pests
- Yellow sticky trap datasets (whiteflies, aphids)

### Proposed Approach
- Use small object detection techniques (tiling, feature pyramid enhancement)
- Compare YOLO variants with attention mechanisms
- Evaluate on pest datasets with small objects
- Focus on precision for early pest detection

### What You'll Learn
- Object detection architectures (YOLO, Faster R-CNN)
- Small object detection techniques
- Feature pyramid networks
- Precision-recall trade-offs

### Novelty Angles
- Focused study on small pest detection
- Comparison of small object techniques for agriculture
- Attention mechanisms for tiny pest detection

### Feasibility: ⭐⭐⭐
- Object detection is more complex than classification
- Requires understanding detection architectures
- Ambitious for 8 days but achievable with YOLO

---

### Deep Research Prompt for Topic 7

```
I am researching small object detection methods for agricultural pest identification, focusing on detecting tiny insects in crop images.

## Context
- Problem: Small pests (<3mm) appear as tiny specks and are hard to detect
- Challenge: Standard detectors fail on objects <32 pixels
- Datasets: IP102 (102 species), Pest24, yellow sticky trap images
- Target: IEEE conference paper
- Timeline: 8 days

## Research Questions
1. What small object detection techniques have been applied to pest detection (2023-2025)?
2. Which YOLO variants perform best on small agricultural objects?
3. What attention mechanisms or feature enhancements improve small object detection?
4. What is the mAP for different pest sizes?
5. How do tiling/sliding window approaches compare to end-to-end methods?
6. What are the computational costs of high-resolution processing?

## For Each Relevant Paper, Extract:
- Title, authors, venue, year
- Detection architecture used
- Small object technique applied
- Dataset(s) used
- Results: mAP, precision, recall (by object size if available)
- Inference time
- Key limitations

## Output Required:
1. Summary table of small pest detection papers
2. Gap analysis: What techniques haven't been tried?
3. Best performing methods for tiny objects
4. Recommended approach for 8-day timeline
5. Available pest datasets with small objects
6. YOLO-based code repositories
```

---

## Updated Comparison Summary

| Topic | Core Problem | What You'll Learn | Feasibility | Novelty |
|-------|--------------|-------------------|-------------|---------|
| **1** | Lab-to-field gap + efficiency | CNNs, transfer learning | ⭐⭐⭐⭐⭐ | Medium |
| **2** | ViT vs CNN comparison | Transformers, benchmarking | ⭐⭐⭐⭐ | Medium |
| **3** | Efficient ViT | ViT compression | ⭐⭐⭐ | High |
| **4** | Few-shot for rare diseases | Meta-learning | ⭐⭐⭐⭐ | High |
| **5** | Weed detection lightweight | Distillation, edge deployment | ⭐⭐⭐⭐ | Medium |
| **6** | Multi-crop single model | Multi-class, class imbalance | ⭐⭐⭐⭐⭐ | Medium |
| **7** | Small pest detection | Object detection, YOLO | ⭐⭐⭐ | High |

---

## Recommendation by Goal

**Safest for publication (8 days):**
- Topic 1 (Lightweight robust model)
- Topic 6 (Multi-crop single model)

**Best for learning new architectures:**
- Topic 2 (ViT vs CNN)
- Topic 4 (Few-shot learning)

**Most impressive if successful:**
- Topic 3 (Efficient ViT)
- Topic 7 (Small pest detection)

---

## Next Steps

1. Review all 7 topics
2. Pick 1-2 that interest you most
3. Run deep research prompts
4. Finalize methodology based on findings
5. Execute and write paper
