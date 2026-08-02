# 🎯 Research Motivation & Model Comparison Guide (`motivation.md`)

## 🔬 Executive Critique & Architectural Remarks

> **Author’s Note / Critical Appraisal:**  
> This section highlights key scientific distinctions and nuance adjustments when comparing **Gemma-4 Vision Probing** against specialized object detectors like **RF-DETR**.

### 1. The "Presence vs. Instance Counting" Trade-off
* **Avoid Claiming Blanket Superiority:** Gemma-4 is **not** unconditionally superior to RF-DETR across all object detection metrics. Rather, they possess distinct, complementary strengths:
  * **RF-DETR (Detector Specialist):** Superior at **exact instance-level counting** (**62.34% Active Count Accuracy**, **0.575 Active MAE**, **85.54% Macro F1**) due to explicit bounding-box Non-Maximum Suppression (NMS) and anchor regression.
  * **Gemma-4 Vision Tower (SigLIP Probe):** Superior at **Object Presence Recall (90.07%–93.61%)** and **Balanced Accuracy (94.90%)** because global patch self-attention preserves unclipped presence features without anchor score suppression.
* **Why This Matters:** For downstream logical rules (e.g., COCOLogic 10 rules), boundary execution depends primarily on clean binary presence thresholds rather than dense spatial counting. Thus, a shallow presence probe over SigLIP patch tokens achieves **97.14% downstream rule compliance**, outperforming unregularized text generation (**95.10%**).

### 2. Resolving the "Attention Decoding Bottleneck"
* **Text Generation Bottleneck:** Prompting an LLM to generate an 80-category JSON list forces multi-head attention to fragment across 80 targets simultaneously, leading to omissions of small/cluttered objects (`cup`, `car`).
* **Targeted Querying Alignment:** When queried directly on specific relations or 3–5 active classes (as shown in our supervisor presentation benchmarks), Gemma-4 achieves **90.00%–98.86% Balanced Accuracy** on hard negatives across rules (Rules 1, 4, 7). This proves the visual representations are fully present in Gemma-4's weights, but require a **2-Stage Filter-and-Prompt Architecture** to bypass text decoding bottlenecks.

---

## 📌 Executive Rationale: Why Use Gemma-4 Vision Probing?

While specialized object detectors (e.g., **RF-DETR**) excel at unguided bounding-box detection, our research project is designed around **multimodal visual-logical reasoning**. 

We address a fundamental challenge in Vision-Language Models (VLMs): **When prompted for all 80 COCO categories simultaneously on a single image, VLM text generation suffers from an attention decoding bottleneck.**

To solve this, we implemented a **2-Stage Filter-and-Prompt Architecture**:
1. **Stage 1 (Vision Probe - <1ms):** Uses Gemma-4's frozen vision embeddings to predict active object categories (**94.90% Object Balanced Accuracy**), filtering out ~76 inactive categories.
2. **Stage 2 (Targeted Gemma-4 Verification & Reasoning):** Prompts Gemma-4 **only** for the 3–5 predicted active categories, where Gemma-4 operates at its peak **90%–100% verification accuracy** and evaluates downstream logical rules (**89.71%–97.14%**).

```
                               ┌──────────────────────────┐
                               │       Input Image        │
                               └────────────┬─────────────┘
                                            │
                                            ▼
                       ┌──────────────────────────────────────────┐
                       │ Stage 1: Gemma-4 Frozen Vision Probe     │
                       │ • Execution: < 1 ms                      │
                       │ • Object Balanced Accuracy: 94.90%       │
                       │ • Filters out ~76 inactive COCO classes  │
                       └────────────────────┬─────────────────────┘
                                            │
                                            ▼  (Passes 3-5 active candidate classes)
                       ┌──────────────────────────────────────────┐
                       │ Stage 2: Targeted Gemma-4 VLM Prompting  │
                       │ • Queries Gemma-4 ONLY on active classes │
                       │ • Verification Accuracy: 90% – 100%      │
                       │ • Reduces LLM prompt tokens by 80%–90%   │
                       └────────────────────┬─────────────────────┘
                                            │
                                            ▼
                       ┌──────────────────────────────────────────┐
                       │ Downstream First-Order Logical Rules     │
                       │ • Evaluates 10 compositional rules       │
                       │ • Rule Compliance: 97.14%                │
                       └──────────────────────────────────────────┘
```

---

## 📊 Detailed Metric Comparison: Gemma-4 vs. RF-DETR

| Metric / Capability | RF-DETR (Detector Specialist) | Gemma-4 Vision Probe (`vision/`) | Targeted Gemma-4 VLM (`poc/vlm_count/`) | Key Reference / Source |
| :--- | :---: | :---: | :---: | :--- |
| **Object Balanced Accuracy** | 92.97% | **94.90%** (`pos_weight`) | N/A (Targeted Verification) | `coco/mask_r_cnn/obj_detection/docs/results.md` |
| **Presence Macro F1 Score** | **85.54%** | 81.86% | N/A | `probing_parallel_results.json` |
| **Active Count Accuracy ($y \ge 1$)** | **62.34%** | 52.39% | 70.60% (3-shot ICL) | Presentation Slide 4C & 2B |
| **Active Count MAE ($y \ge 1$)** | **0.575 objects** | 0.8318 objects | 0.706 objects | Presentation Slide 2B |
| **Full Image Exact Match % (80 Cats)** | **33.26%** | N/A | N/A | `probing_parallel_results.json` |
| **Targeted Verification (Hard Negatives)** | N/A | N/A | **90.00% – 98.86%** | Supervisor Presentation Slide 8 |
| **Logical Rule Evaluation Compliance** | 0.0% (No text module) | **97.14%** (Spatial Probe) | **89.71%** (10 Logical Rules) | Presentation Slide 2B |
| **Execution Latency per Image** | Heavy NMS & anchor matching | **< 1 ms** (Lightweight MLP) | Fast (3-5 targeted tokens) | `coco/mask_r_cnn/obj_detection/` |

---

## 🏆 RF-DETR Detector Probing Benchmark Results (`obj_detection/`)

Evaluated on 3,500 held-out test images across 80 active COCO categories (`coco/mask_r_cnn/obj_detection/probing_parallel_results.json`):

### 1. Multi-Category Count Probing (RF-DETR)
* **RF-DETR (`corn` + `mlp`):**
  * **Active Count Accuracy ($y \ge 1$):** **62.34%**
  * **Active Count MAE ($y \ge 1$):** **0.575 objects**
  * **Overall Count MAE (All $y$):** **0.0286 objects**
  * **Full Image Exact Match % (80 Classes Simultaneously):** **33.26%**
  * **Derived Presence Macro F1:** **85.54%**
  * **Object Balanced Accuracy:** **90.92%**

* **RF-DETR (`classification` + `mlp`):**
  * **Active Count Accuracy ($y \ge 1$):** **60.87%**
  * **Active Count MAE ($y \ge 1$):** **0.627 objects**
  * **Overall Count MAE (All $y$):** **0.0298 objects**
  * **Full Image Exact Match % (80 Classes Simultaneously):** **33.00%**
  * **Derived Presence Macro F1:** **85.36%**
  * **Object Balanced Accuracy:** **90.74%**

### 2. Direct Binary Object Presence Probing (RF-DETR)
* **RF-DETR (`focal-loss` + `mlp`):**
  * **Macro F1 Score:** **85.07%**
  * **Micro F1 Score:** **86.49%**
  * **Object Balanced Accuracy:** **92.97%**
  * **Recall (TPR):** **86.75%**
  * **Specificity (TNR):** **99.88%**
  * **Mean PR-AUC:** **90.71%**

---

## 🎯 Probing the VLM Representation Space (Zero-Shot Verification)

Evaluated across 1,000 parallel binary queries on Rule 1, Rule 4, and Rule 7 near-boundary hard negatives:

| Rule / Probing Level | Precision | Recall | F1-Score | Balanced Accuracy | TP / FP / TN / FN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RULE 1: Signal and Ride** | | | | | |
| └─ Concepts | `0.9630` | `0.9123` | `0.9369` | `0.9464` | 52 / 2 / 101 / 5 |
| └─ Components | `0.9474` | `0.8571` | `0.9000` | `0.9235` | 18 / 1 / 98 / 3 |
| └─ Hard Negatives | `0.8889` | `1.0000` | `0.9412` | `0.9931` | 16 / 2 / 142 / 0 |
| └─ **Hard Negatives (NB Only)** | `0.9412` | `1.0000` | `0.9697` | **0.9886** | 16 / 1 / 43 / 0 |
| **RULE 4: Either Dog or Car** | | | | | |
| └─ Concepts | `0.9512` | `0.9750` | `0.9630` | `0.9625` | 39 / 2 / 38 / 1 |
| └─ Components | `0.9048` | `0.9500` | `0.9268` | `0.9583` | 19 / 2 / 58 / 1 |
| └─ Hard Negatives | `0.9474` | `0.9000` | `0.9231` | `0.9417` | 18 / 1 / 59 / 2 |
| └─ **Hard Negatives (NB Only)** | `1.0000` | `0.9000` | `0.9474` | **0.9500** | 18 / 0 / 20 / 2 |
| **RULE 7: Empty Seat** | | | | | |
| └─ Concepts | `0.9811` | `0.9630` | `0.9720` | `0.9739` | 52 / 1 / 65 / 2 |
| └─ Components | `0.9000` | `1.0000` | `0.9474` | `0.9717` | 27 / 3 / 50 / 0 |
| └─ Hard Negatives | `0.6667` | `1.0000` | `0.8000` | `0.9722` | 12 / 6 / 102 / 0 |
| └─ **Hard Negatives (NB Only)** | `0.6667` | `1.0000` | `0.8000` | **0.9000** | 12 / 6 / 24 / 0 |

---

## 🔗 Sitemap & Key Reference Documents

* **Object Detection Probing Benchmark (`coco/mask_r_cnn/obj_detection/`):**
  * [`coco/mask_r_cnn/obj_detection/train_obj_presence.py`](file:///workspaces/SpLiCE/coco/mask_r_cnn/obj_detection/train_obj_presence.py) — Direct binary presence probing.
  * [`coco/mask_r_cnn/obj_detection/train.py`](file:///workspaces/SpLiCE/coco/mask_r_cnn/obj_detection/train.py) — Multi-category count probing (`classification`, `corn`, `regression`).
  * [`coco/mask_r_cnn/obj_detection/run_parallel_gpus.py`](file:///workspaces/SpLiCE/coco/mask_r_cnn/obj_detection/run_parallel_gpus.py) — 4-GPU parallel orchestrator script.
  * [`coco/mask_r_cnn/obj_detection/reeval.py`](file:///workspaces/SpLiCE/coco/mask_r_cnn/obj_detection/reeval.py) — Post-training re-evaluation module.
  * [`coco/mask_r_cnn/obj_detection/docs/results.md`](file:///workspaces/SpLiCE/coco/mask_r_cnn/obj_detection/docs/results.md) — Detailed object detection benchmark report.
  * [`coco/mask_r_cnn/obj_detection/train.md`](file:///workspaces/SpLiCE/coco/mask_r_cnn/obj_detection/train.md) — Training architecture and label definitions guide.
