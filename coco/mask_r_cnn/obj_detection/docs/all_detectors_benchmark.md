# 📊 All-Detector Benchmark Results (`all_detectors_benchmark.md`)
Comparative evaluation across **RF-DETR**, **Mask R-CNN**, **Grounding DINO**, and **OWLv2** on MS COCO test set (3,500 images across 80 active COCO categories).
## 🧮 1. Multi-Category Count Probing Models
| Detector | Formulation | Arch | Active Count Acc ($y \ge 1$) | Active Count MAE ($y \ge 1$) | Overall Count MAE | Exact Match % (80 Cats) | Derived Presence Macro F1 | Bal Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF_DETR** | `classification` | `mlp` | **60.96%** | 0.6264 | 0.0298 | 33.23% | **0.8571** | 91.88% |
| **RF_DETR** | `corn` | `mlp` | **64.71%** | 0.5814 | 0.0322 | 30.20% | **0.8559** | 93.57% |
| **MASKRCNN** | `classification` | `mlp` | **53.08%** | 0.8341 | 0.0398 | 26.20% | **0.8198** | 90.17% |
| **MASKRCNN** | `corn` | `mlp` | **55.83%** | 0.8434 | 0.0461 | 22.80% | **0.8147** | 92.17% |
| **MASKRCNN** | `classification` | `mlp` | **50.26%** | 0.8462 | 0.0417 | 21.37% | **0.7698** | 87.08% |
| **MASKRCNN** | `corn` | `mlp` | **52.74%** | 0.8268 | 0.0459 | 18.37% | **0.7603** | 88.78% |
| **MASKRCNN** | `classification` | `mlp` | **45.31%** | 1.0032 | 0.0457 | 24.86% | **0.7542** | 86.32% |
| **MASKRCNN** | `corn` | `mlp` | **52.98%** | 0.8808 | 0.0506 | 21.17% | **0.7525** | 88.96% |
| **RF_DETR** | `regression` | `parametric` | **61.21%** | 0.5691 | 0.0322 | 27.31% | **0.0737** | 50.00% |
| **RF_DETR** | `corn` | `parametric` | **17.79%** | 1.5514 | 0.0649 | 1.89% | **0.0550** | 52.60% |

## 🎯 2. Direct Binary Object Presence Models
| Detector | Loss Strategy | Arch | Macro F1 Score | Micro F1 Score | Object Balanced Accuracy | TPR (Recall) | TNR (Specificity) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF_DETR** | Checkpoint: `best_rf_detr_presence_mlp.pt` | `mlp` | **0.8507** | 0.8649 | **92.97%** | 86.75% | 99.18% | 0.9071 |
| **MASKRCNN** | Checkpoint: `best_owl_presence_mlp.pt` | `mlp` | **0.8148** | 0.8262 | **92.49%** | 86.17% | 98.81% | 0.8799 |
| **MASKRCNN** | Checkpoint: `best_maskrcnn_presence_mlp.pt` | `mlp` | **0.7615** | 0.7925 | **88.77%** | 78.76% | 98.78% | 0.8157 |
| **MASKRCNN** | Checkpoint: `best_dino_presence_mlp.pt` | `mlp` | **0.7492** | 0.7734 | **88.86%** | 79.25% | 98.47% | 0.8152 |
| **RF_DETR** | Checkpoint: `best_rf_detr_presence_parametric.pt` | `parametric` | **0.7088** | 0.8374 | **84.67%** | 69.86% | 99.48% | 0.7439 |
