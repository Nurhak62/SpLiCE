# 🎯 Object Detection Probing Architecture & Training (`train.md`)

This guide explains how model training and evaluation work across [`train_obj_presence.py`](file:///workspaces/SpLiCE/coco/mask_r_cnn/obj_detection/train_obj_presence.py) and [`train.py`](file:///workspaces/SpLiCE/coco/mask_r_cnn/obj_detection/train.py) inside `coco/mask_r_cnn/obj_detection`.

---

## 📌 Executive Overview

We extract raw detection predictions (confidence scores & category labels) from pre-trained object detectors (**Mask R-CNN** and **RF-DETR**) across MS COCO images. We then train lightweight vision probing heads (<1ms execution time) to evaluate detector capabilities across two distinct probing paradigms:

1. **Direct Binary Object Presence Probing** ([`train_obj_presence.py`](file:///workspaces/SpLiCE/coco/mask_r_cnn/obj_detection/train_obj_presence.py))
2. **Multi-Category Count-Supervised Probing** ([`train.py`](file:///workspaces/SpLiCE/coco/mask_r_cnn/obj_detection/train.py))

---

## 🏷️ Category Indexing & Target Labels

### COCO Category Indexing Mapping (80 Active Categories)
While MS COCO utilizes a 91-class ID schema (`1..90`), 11 slots are unused background placeholders. Both training scripts automatically map ground-truth counts and detector predictions to the **80 active COCO categories** (`[Batch_Size, 80]`), providing 1-to-1 alignment with modern vision probing benchmarks.

### 1. Direct Binary Object Presence Labels (`train_obj_presence.py`)

* **Target Output Shape:** `[Batch_Size, 80]`
* **Target Label Values:** Binary float values $y_{i, c} \in \{0.0, 1.0\}$.
  $$y_{i, c} = \begin{cases} 1.0 & \text{if ground-truth count of category } c \ge 1 \text{ in image } i \\ 0.0 & \text{if ground-truth count of category } c = 0 \text{ in image } i \end{cases}$$

---

### 2. Count-Supervised Labels (`train.py`)

* **Raw Ground-Truth Targets:** Integer counts $y_{i, c} \in \{0, 1, 2, \dots, 10\}$ per category (counts $> 10$ are clipped to $10$).
* **Target Transformations by Loss Formulation:**

| Formulation | Output Tensor Shape | Target Representation & Meaning | How Binary Presence $P(y \ge 1)$ is Derived |
| :--- | :---: | :--- | :--- |
| **`classification`** | `[B, 80, 11]` | **11 Discrete Class Bins:** Target is class index $k \in \{0, 1, \dots, 10\}$. | $P(y \ge 1) = 1.0 - P(\text{class}=0)$ |
| **`corn`** (Conditional) | `[B, 80, 10]` | **Conditional Probabilities:** Predicts $P(Y \ge k \mid Y \ge k-1)$. | $P(y \ge 1) = \sigma(z_1)$ (1st threshold output) |
| **`regression`** | `[B, 80, 1]` | **Continuous Count:** Target is continuous float $y_c \in [0.0, 10.0]$. | $P(y \ge 1) = \sigma(\hat{y})$ |

---

## 🏗️ Probing Model Architectures

Both scripts support three customizable neural probing architectures:

1. **Category-Specific MLP (`--arch mlp`):**
   Independent per-category neural network (`Linear` $\rightarrow$ `LayerNorm` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout` $\rightarrow$ `Linear`) operating over top-$K$ confidence scores.
2. **Category-Specific Linear (`--arch linear`):**
   Lightweight independent linear projection per category.
3. **Parametric Soft Threshold Accumulator (`--arch parametric`):**
   Differentiable accumulator learning category-specific confidence thresholds ($\tau_c$) and scaling factors ($\beta_c$) to compute soft continuous counts $\sum_k \sigma(\beta_c (s_k - \tau_c))$.

---

## 🚀 Execution & Command Examples

### 1. Direct Binary Object Presence Probing

#### Train Mask R-CNN Presence Prober with Focal Loss:
```bash
python train_obj_presence.py \
  --detector maskrcnn \
  --arch mlp \
  --use-focal-loss \
  --top-k 20 \
  --epochs 50 \
  --lr 1e-3
```

#### Train RF-DETR Presence Prober with Dynamic Pos-Weight:
```bash
python train_obj_presence.py \
  --detector rf_detr \
  --arch mlp \
  --use-pos-weight \
  --top-k 20 \
  --epochs 50
```

---

### 2. Multi-Category Count-Supervised Probing

#### Classification Formulation (11-bin CrossEntropy):
```bash
python train.py \
  --detector maskrcnn \
  --loss-formulation classification \
  --arch mlp \
  --epochs 50
```

#### CORN Formulation (Conditional Ordinal Binary CrossEntropy):
```bash
python train.py \
  --detector rf_detr \
  --loss-formulation corn \
  --arch mlp \
  --epochs 50
```

#### Continuous Regression Formulation (MSE Loss):
```bash
python train.py \
  --detector maskrcnn \
  --loss-formulation regression \
  --regression-loss mse \
  --arch parametric \
  --epochs 50
```
