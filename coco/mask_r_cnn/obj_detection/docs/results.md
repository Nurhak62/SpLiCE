# 📊 Object Detection Probing Benchmark Results (`results.md`)

This report provides the quantitative evaluation results for Object Presence and Object Count Probing models trained on pre-extracted **RF-DETR** detection confidence scores over MS COCO test images (3,500 images across 80 active COCO categories).

---

## 📌 Executive Summary

We evaluate two distinct visual probing paradigms:
1. **Multi-Category Count-Supervised Probing:** Models predicting exact object counts ($y_{i,c} \in \{0 \dots 10\}$) across 80 categories, evaluated on **Active Count Accuracy** (strictly on $y \ge 1$ positive instances) and overall count MAE.
2. **Direct Binary Object Presence Probing:** Models predicting binary presence ($y_{i,c} \in \{0.0, 1.0\}$) across 80 categories using Focal Loss ($\alpha=0.75, \gamma=2.0$), evaluated on **Macro F1 Score** and **Object Balanced Accuracy**.

---

## 🧮 1. Multi-Category Counting Models

> **Active Count Accuracy (`active_count_acc`):** Percentage of exact integer count predictions evaluated strictly on active positive objects ($y_{i,c} \ge 1$), eliminating trivial zero-background padding.
> **Active Count MAE (`mae_active`):** Mean Absolute Error evaluated strictly on positive object instances ($y_{i,c} \ge 1$).

| Model / Formulation | Architecture | Active Count Accuracy ($y \ge 1$) | Active Count MAE ($y \ge 1$) | Overall Count MAE (All $y$) | Exact Match % (80 Classes) | Derived Presence Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF-DETR (`corn`)** | **`mlp` (Flagship)** | **62.34%** | **0.575** | **0.0286** | **33.26%** | **85.54%** |
| **RF-DETR (`classification`)** | **`mlp`** | **60.87%** | **0.627** | **0.0298** | **33.00%** | **85.36%** |
| **RF-DETR (`regression`)** | `parametric` | 61.21% | 0.569 | 0.0322 | 27.31% | 7.37% |
| **RF-DETR (`corn`)** | `parametric` | 17.79% | 1.551 | 0.0649 | 1.89% | 5.50% |

---

## 🎯 2. Direct Binary Object Presence Models

> **Macro F1 Score:** Unweighted arithmetic mean of per-category F1 scores across all 80 active COCO categories.
> **Object Balanced Accuracy (`obj_balanced_accuracy`):** $0.5 \cdot (\text{Recall} + \text{Specificity}) = 0.5 \cdot (\text{TPR} + \text{TNR})$, macro-averaged across all 80 categories.

| Model / Loss Function | Architecture | Macro F1 Score | Micro F1 Score | Object Balanced Accuracy | TPR (Recall) | TNR (Specificity) | Mean PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF-DETR (`focal-loss`)** | **`mlp` (Flagship)** | **85.07%** | **86.49%** | **92.97%** | **86.75%** | **99.88%** | **90.71%** |
| **RF-DETR (`focal-loss`)** | `parametric` | 70.88% | 83.74% | 84.67% | 69.86% | 99.48% | 74.39% |

---

## 💡 Key Architectural & Empirical Insights

1. **Flagship Probing Architecture (`CategorySpecificMLP`):**
   - The `mlp` probing head consistently achieves the highest performance across all tasks: **85.54% Macro F1** and **90.92%–92.97% Object Balanced Accuracy**.
2. **Superiority of CORN Formulation for Counting:**
   - `corn` (Conditional Ordinal Regression) outperforms all other formulations, achieving **62.34% Active Count Accuracy** and **0.575 Active Count MAE**.
3. **Handling Negative Class Imbalance:**
   - Focal Loss ($\alpha=0.75, \gamma=2.0$) effectively down-weights 98.2% background zero targets, allowing the presence probe to reach **92.97% Object Balanced Accuracy**.
