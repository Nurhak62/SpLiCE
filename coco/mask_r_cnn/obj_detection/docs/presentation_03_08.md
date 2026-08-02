# 📊 Presentation: Object Detection Probing Benchmark & Multi-Detector Analysis

> **Date:** August 3, 2026  
> **Presenter:** Vision Probing Research Team  
> **Target Audience:** Project Supervisor & Research Group  
> **Topic:** Comparative Analysis of **RF-DETR**, **OWLv2**, **Mask R-CNN**, and **Grounding DINO** for Object Counting & Binary Object Presence  

---

## 📌 Executive Summary

This presentation documents the comparative evaluation across four state-of-the-art object detection backends (**RF-DETR**, **OWLv2**, **Mask R-CNN**, and **Grounding DINO**) evaluated on the **MS COCO** test set (3,500 images across 80 active COCO categories).

We contrast two distinct evaluation approaches:
1. **Category-Specific MLP Probing Heads (`obj_detection/`):** Lightweight neural heads ($<1\text{ms}$) trained over pre-extracted raw confidence scores to calibrate counts ($0 \dots 10$) and binary presence ($0/1$).
2. **Plain Zero-Shot Global Thresholding (`eval_raw_thresholds.py`):** Unconstrained direct box counting across global thresholds $\tau \in [0.2, 0.3, 0.4, 0.5, 0.6]$ without training any model.

---

## 🧮 1. Multi-Category Counting Models (Trained MLP Heads)

> **Active Count Acc:** Percentage of exact integer count predictions evaluated strictly on positive objects ($y \ge 1$), eliminating zero-background padding.

| Detector | Loss Formulation | Active Count Acc | Active Count MAE | Overall Count MAE | Exact Match % | F1 Score | Balanced Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **RF-DETR** | `corn` (Conditional) | **64.71%** | **0.5814** | **0.0322** | **30.20%** | **0.8559** | **93.57%** |
| **RF-DETR** | `classification` | **60.96%** | **0.6264** | **0.0298** | **33.23%** | **0.8571** | **91.88%** |
| 🥈 **OWLv2** | `classification` | **53.08%** | **0.8341** | **0.0398** | **26.20%** | **0.8198** | **90.17%** |
| 🥉 **Mask R-CNN** | `corn` (Conditional) | **55.83%** | **0.8434** | **0.0461** | **22.80%** | **0.8147** | **92.17%** |
| 🏅 **Grounding DINO** | `corn` (Conditional) | **52.98%** | **0.8808** | **0.0506** | **21.17%** | **0.7525** | **88.96%** |

---

## 🎯 2. Direct Binary Object Presence Models (Trained MLP Heads)

> **Balanced Acc:** Macro-averaged $\frac{\text{Recall} + \text{Specificity}}{2}$ across all 80 active categories, preventing 98% zero-background sparsity from biasing presence accuracy.

| Detector | Loss Strategy | F1 Score | Balanced Acc | Precision | Recall | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **RF-DETR** | Focal Loss | **0.8507** | **92.97%** | **84.42%** | **86.75%** | **0.9071** |
| 🥈 **OWLv2** | Focal Loss | **0.8148** | **92.49%** | **77.26%** | **86.17%** | **0.8799** |
| 🥉 **Mask R-CNN** | Focal Loss | **0.7615** | **88.77%** | **73.68%** | **78.76%** | **0.8157** |
| 🏅 **Grounding DINO** | Focal Loss | **0.7492** | **88.86%** | **71.05%** | **79.25%** | **0.8152** |

---

## ⚡ 3. Plain Zero-Shot Threshold Evaluation: Counting Task (No Training)

> **Method:** Evaluates raw unconstrained confidence scores ($s_j \ge \tau$) via direct box thresholding across $\tau \in [0.2, 0.3, 0.4, 0.5, 0.6]$.

| Detector | Best Threshold $\tau$ | Active Count Acc | Active Count MAE | Overall Count MAE | Exact Match % | F1 Score | Balanced Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **RF-DETR** | `tau = 0.3` | **59.56%** | **0.6562** | **0.0360** | **26.94%** | **0.8539** | **93.01%** |
| **RF-DETR** | `tau = 0.4` | **59.38%** | **0.6910** | **0.0325** | **30.74%** | **0.8462** | **90.03%** |
| 🥈 **Mask R-CNN** | `tau = 0.6` | **49.13%** | **0.8328** | **0.0455** | **17.20%** | **0.7507** | **87.51%** |
| 🥉 **Grounding DINO** | `tau = 0.4` | **44.62%** | **1.0566** | **0.0520** | **24.51%** | **0.6882** | **84.03%** |
| 🏅 **OWLv2** | `tau = 0.2` | **41.25%** | **1.4823** | **0.0711** | **11.89%** | **0.7225** | **88.95%** |

---

## ⚡ 4. Plain Zero-Shot Threshold Evaluation: Object Presence Task (No Training)

> **Method:** Evaluates binary presence ($\hat{y} \ge 1$) directly on unconstrained detector confidence scores ($s_j \ge \tau$).

| Detector | Best Threshold $\tau$ | F1 Score | Balanced Acc | Precision | Recall | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **RF-DETR** | `tau = 0.3` | **0.8539** | **93.01%** | **84.42%** | **86.74%** | **0.9071** |
| 🥈 **OWLv2** | `tau = 0.3` | **0.7519** | **88.95%** | **70.21%** | **80.93%** | **0.8120** |
| 🥉 **Mask R-CNN** | `tau = 0.6` | **0.7507** | **87.51%** | **75.02%** | **76.04%** | **0.8157** |
| 🏅 **Grounding DINO** | `tau = 0.3` | **0.6954** | **84.03%** | **63.81%** | **76.40%** | **0.7588** |

---

## 🏗️ Technical Pipeline & Architectural Deep Dive

### 1. High-Level System Architecture

```mermaid
graph TD
    Image[COCO Image] --> Detector["1. Frozen Object Detector (RF-DETR / OWLv2 / Mask R-CNN / DINO)"]
    Detector --> Precompute["2. Pre-extracted Raw Predictions (scores & labels saved as .pt)"]
    Precompute --> TopK["3. Top-K Confidence Feature Extraction (K=20 per class, 80 COCO categories)"]
    TopK --> ProbingHead["4. Category-Specific MLP Probing Head (torch.einsum)"]
    ProbingHead --> Output["5. Calibrated Counts [B, 80] & Presence [B, 80] Logits"]
```

---

### 2. Feature Extraction & COCO 80-Category Indexing

* **Input Data:** Raw bounding box predictions (`scores`, `labels`) precomputed across 28,500 COCO images (25k train, 3.5k test).
* **Category Mapping:** While standard COCO uses a 91-class ID schema (`1..90`), 11 slots are unused background placeholders. We map predictions directly to the **80 active COCO categories** (`[Batch_Size, 80]`), producing 1-to-1 alignment with vision-language probing benchmarks.
* **Top-$K$ Feature Extraction:** For each category $c \in \{1 \dots 80\}$ in an image, we extract and sort the top $K=20$ confidence scores into a feature tensor $X \in \mathbb{R}^{B \times 80 \times 20}$.

---

### 3. Category-Specific MLP Probing Head (`CategorySpecificMLP`)

Rather than sharing a global MLP across all classes, we train **80 parallel, independent neural heads** executed in vectorized format via PyTorch `torch.einsum`:

$$\mathbf{h}_{b, c} = \text{Dropout}\left(\text{ReLU}\left(\text{LayerNorm}\left(X_{b, c} \mathbf{W}^{(1)}_c + \mathbf{b}^{(1)}_c\right)\right)\right) \quad (\mathbf{W}^{(1)} \in \mathbb{R}^{80 \times 20 \times 64})$$
$$\text{Logits}_{b, c} = \mathbf{h}_{b, c} \mathbf{W}^{(2)}_c + \mathbf{b}^{(2)}_c \quad (\mathbf{W}^{(2)} \in \mathbb{R}^{80 \times 64 \times \text{out\_dim}})$$

---

### 4. Loss Formulations & Output-to-Count Conversion

#### A. Binary Object Presence (`train_obj_presence.py`)
* **Output Dimension:** `out_dim = 1` (Logits shape $[B, 80]$).
* **Loss Function:** Binary Focal Loss ($\alpha=0.75, \gamma=2.0$) down-weights 98.2% background zero targets:
  $$\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
* **Presence Prediction:** $\hat{p}_{b, c} = \sigma(\text{Logits}_{b, c}) \ge 0.5$.

#### B. CORN Conditional Ordinal Counting (`train.py` -- formulation="corn")
* **Output Dimension:** `out_dim = 10` (Logits shape $[B, 80, 10]$).
* **Loss Function:** Evaluates conditional probabilities $P(Y \ge k \mid Y \ge k-1)$ for thresholds $k \in \{1 \dots 10\}$.
* **Count Prediction:**
  $$\text{Predicted Count}_{b, c} = \sum_{k=1}^{10} \mathbb{I}\left( \prod_{j=1}^k \sigma(\text{Logits}_{b, c, j}) \ge 0.5 \right)$$

#### C. 11-Bin Softmax Classification (`train.py` -- formulation="classification")
* **Output Dimension:** `out_dim = 11` (Logits shape $[B, 80, 11]$).
* **Count Prediction:** $\text{Predicted Count}_{b, c} = \arg\max_{k \in \{0 \dots 10\}} (\text{Logits}_{b, c, k})$.
* **Derived Presence:** $P(y \ge 1) = 1.0 - \text{Softmax}(\text{Logits})_{b, c, 0}$.

#### D. Plain Zero-Shot Direct Box Counting (`eval_raw_thresholds.py`)
* **Thresholding:** Count predicted boxes per category with score $s_j \ge \tau$, clipped to $10$. No model training is performed.

---

## ❓ Supervisor Q&A (Frequently Asked Questions)

### Q1: Why do trained MLP probing heads outperform plain zero-shot thresholding?
* **Answer:** Plain thresholding uses a single global scalar (e.g. $\tau=0.3$) for all 80 categories. However, object detectors assign lower confidence scores to small/rare objects (`toaster`, `fire hydrant`) than to frequent objects (`person`, `car`). The MLP probing head learns category-specific thresholds and score-density weights, boosting **RF-DETR Active Count Accuracy from 59.56% to 64.71% (+5.15%)** and **OWLv2 from 41.25% to 53.08% (+11.83%)**.

### Q2: Why is RF-DETR the top-performing detector across all benchmarks?
* **Answer:** RF-DETR utilizes deformable attention and Hungarian matching optimized specifically for precise bounding-box anchor separation. This minimizes duplicate overlapping detections, producing cleaner score distributions that translate directly to higher **Active Count Accuracy (64.71%)** and **Balanced Accuracy (92.97%)**.

### Q3: Why do we use Macro-Averaging over Micro-Averaging?
* **Answer:** In COCO, 98.2% of category slots across images are empty zeroes. Frequent classes like `person` and `car` have thousands of positive instances, while rare classes like `toaster` have fewer than 20. Micro-averaging allows `person` to dominate the overall score. Macro-averaging assigns equal weight (1.25%) to each of the 80 categories, providing an unbiased evaluation of true multi-category capability.
