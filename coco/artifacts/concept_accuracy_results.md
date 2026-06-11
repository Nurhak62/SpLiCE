# Concept Prediction Accuracy Report (CLIP vs. SigLIP)

This document presents the results of evaluating the concept prediction accuracy of **CLIP** and **SigLIP** features on the **CocoLogic Dataset** (using `clip_features` and `siglip_features_80`). 

The evaluation script is located at [accuracy_concepts.py](file:///workspaces/SpLiCE/coco/accuracy_concepts.py). Detailed per-concept thresholds and metrics are stored in the scratch directory at:
- [clip_detailed_concept_results.json](file:///root/.gemini/antigravity-cli/brain/21b5253e-50d0-41c3-9ff4-d87e1e2737d8/scratch/clip_detailed_concept_results.json)
- [siglip_detailed_concept_results.json](file:///root/.gemini/antigravity-cli/brain/21b5253e-50d0-41c3-9ff4-d87e1e2737d8/scratch/siglip_detailed_concept_results.json)

---

## 1. 80-Class to 91-Class Mapping Details

COCO originally has 91 categories, but only 80 are annotated/released. The JSON labels utilize the 91-index schema (length 91 list), whereas the CLIP/SigLIP feature vectors are of length 80. The 11 indices omitted/skipped from the 91-class schema are:
- `0` (Background)
- `12`, `26`, `29`, `30`, `45`, `66`, `68`, `69`, `71`, `83`

A sequential mapping was constructed by skipping these 11 indices to correctly align the 80 concept features with the corresponding indices in the `categories` array:

| 80-Concept Index | Class Name | 91-Category ID (Ground Truth) |
| :--- | :--- | :--- |
| **0** | `person` | **1** |
| **1** | `bicycle` | **2** |
| **2** | `car` | **3** |
| **3** | `motorcycle` | **4** |
| **4** | `airplane` | **5** |
| **5** | `bus` | **6** |
| **6** | `train` | **7** |
| **7** | `truck` | **8** |
| **8** | `boat` | **9** |
| **9** | `traffic light` | **10** |
| ... | ... | ... |
| **16** | `dog` | **18** |
| **18** | `sheep` | **20** |
| **19** | `cow` | **21** |
| **20** | `elephant` | **22** |
| ... | ... | ... |
| **37** | `surfboard` | **42** |
| **39** | `bottle` | **44** |
| **41** | `cup` | **47** |
| **45** | `bowl` | **51** |
| **53** | `pizza` | **59** |
| ... | ... | ... |
| **56** | `chair` | **62** |
| **57** | `couch` | **63** |
| ... | ... | ... |
| **79** | `toothbrush` | **90** |

---

## 2. Evaluation Results Summary

We optimized the decision threshold for each concept individually on the **train set** (25,000 images) and evaluated the performance on the **val/test set** (3,500 images). We compared three optimization targets:
1. **F1-Score**: Optimizes the harmonic mean of precision and recall.
2. **Balanced Accuracy**: Optimizes the average of sensitivity (true positive rate) and specificity (true negative rate).
3. **Standard Accuracy**: Optimizes the percentage of correct predictions.

The tables below show the **macro-average** of these metrics across all 80 concepts.

### CLIP (ViT-B/32)

| Optimization Target | Split | Accuracy | Balanced Accuracy | F1-Score | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **F1-Score** | Train | 94.89% | 73.22% | 49.45% | 52.36% | 50.67% |
| | Val | 94.29% | 73.97% | 50.67% | 52.79% | 52.88% |
| **Balanced Accuracy** | Train | 84.89% | 81.96% | 28.64% | 19.83% | 78.84% |
| | Val | 82.82% | 81.78% | 29.38% | 19.82% | 80.78% |
| **Standard Accuracy** | Train | 96.90% | 66.54% | 41.12% | 74.92% | 34.05% |
| | Val | 96.72% | 66.74% | 41.90% | 69.84% | 34.61% |

*Features directory: [clip_features](file:///workspaces/SpLiCE/coco/clip_features)*

### SigLIP (ViT-B/16-SigLIP2)

| Optimization Target | Split | Accuracy | Balanced Accuracy | F1-Score | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **F1-Score** | Train | 96.92% | 80.06% | 63.60% | 68.51% | 62.09% |
| | Val | 96.50% | 81.36% | 65.03% | 69.18% | 65.13% |
| **Balanced Accuracy** | Train | 89.58% | 88.43% | 40.13% | 29.84% | 87.21% |
| | Val | 88.35% | 88.53% | 41.82% | 31.16% | 88.72% |
| **Standard Accuracy** | Train | 97.65% | 74.29% | 57.45% | 83.34% | 49.03% |
| | Val | 97.54% | 75.85% | 60.50% | 82.37% | 52.21% |

*Features directory: [siglip_features_80](file:///workspaces/SpLiCE/coco/siglip_features_80)*
---

## 3. Key Findings and Recommendations

> [!IMPORTANT]
> **SigLIP is significantly superior to CLIP**
> Across all splits and optimization strategies, SigLIP outperforms CLIP by a large margin:
> - Under **F1-Score** optimization, SigLIP achieves **65.03% F1** on the validation split compared to CLIP's **50.67% F1** (+14.36% absolute improvement).
> - Under **Balanced Accuracy** optimization, SigLIP achieves **88.53% Balanced Accuracy** on the validation split compared to CLIP's **81.78% Balanced Accuracy** (+6.75% absolute improvement).

> [!WARNING]
> **Standard Accuracy is highly misleading due to class imbalance**
> Because COCO objects are sparse (most classes are not present in any given image), standard accuracy can easily be maximized by simply predicting `0` (absent) for almost everything.
> - Under standard accuracy optimization, the model achieves **97.54% accuracy** (SigLIP, Val) but only **52.21% Recall**. This means it misses nearly half of the objects that actually exist in the images.
> - Therefore, **Standard Accuracy should not be used** as the primary optimization target or evaluation metric for binary concept bottleneck thresholds.

> [!TIP]
> **F1-Score vs. Balanced Accuracy Selection**
> - If the downstream predictor/logic model is highly sensitive to false positives (wants to be sure a concept is indeed present when it says it is), **F1-Score** optimization is recommended, as it balances precision and recall (yielding ~69% precision and ~65% recall for SigLIP).
> - If the downstream predictor/logic model needs to detect as many true concepts as possible (maximizing coverage), **Balanced Accuracy** optimization is recommended, yielding **88.72% Recall** for SigLIP, at the cost of lower precision (yielding ~31% precision).
