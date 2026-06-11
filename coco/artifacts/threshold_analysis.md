# Concept Threshold Optimization Analysis for CocoLogic

This document analyzes different approaches for choosing or learning the activation thresholds ($\theta_j$) for concept bottleneck features ($c_j$) in a logic-augmented Concept Bottleneck Model (CBM) evaluated on **Rule 1 ("Signal and Ride")**: `traffic light` AND one of `{bicycle, bus, train}`.

---

## 1. Global vs. Concept-Specific Thresholds

### ⚠️ The Failure of Global Thresholds (e.g., Percentiles)
Using a global thresholding rule—such as setting the threshold for all concepts to their mean or a fixed percentile (e.g., 80th or 90th percentile) on the training set—is statistically suboptimal for two main reasons:
1. **Concept-Specific Feature Scales:** Vision-Language Model (VLM) cosine similarities (such as CLIP or SigLIP) have different baseline statistics (minimums, maximums, and variances) for different text prompts.
2. **Highly Imbalanced Priors:** Different object classes have vastly different frequencies in the dataset. In our training set:
   - `bicycle` has a ground-truth prevalence of **52.00%** (highly frequent).
   - `traffic light` has a ground-truth prevalence of **1.95%** (very rare).
   - `bus` has a ground-truth prevalence of **1.04%** (very rare).
   - `train` has a ground-truth prevalence of **7.84%** (moderately rare).

When we apply a global method like **Percentile-90** to all concepts:
- For `bicycle`, which is present in $52\%$ of images, the threshold is set so high that it only predicts bicycle in $6.77\%$ of validation images. This drops the recall to **$7.90\%$**.
- For `traffic light`, which is present in $1.86\%$ of validation images, the threshold is set so low that it predicts traffic light in $10.31\%$ of validation images, yielding a precision of only **$0.55\%$**.

> [!IMPORTANT]
> **Conclusion:** It is critical to use **concept-specific (custom) thresholds** rather than a single global relative threshold.

---

## 2. Experimental Comparison of Thresholding Methods

We trained the `LinearPredictor` on the Rule 1 dataset using various thresholding approaches and evaluated them on the validation split ($3,500$ samples). 

| Thresholding Method | Val Balanced Accuracy | Sensitivity (TPR) | Specificity (TNR) | Hard Negative Accuracy | Notes / Threshold Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Global Percentile 90** | 66.66% | 37.8% | 95.5% | **82.0%** | Very conservative. Low TPR, high TNR. |
| **Global Percentile 80** | 69.11% | 51.4% | 86.9% | 53.6% | Moderate trade-off. |
| **Global Mean** | 78.03% | 90.5% | 65.5% | 20.2% | Balanced but suffers from high false positives on rare classes. |
| **Optimized F1 (Concept-level)** | 73.51% | **95.9%** | 51.1% | 10.9% | F1 optimization pushes thresholds very low to boost recall. |
| **Optimized Bal.Acc (Concept-level)** | 71.06% | 90.5% | 51.6% | 13.4% | Similar to F1, suffers from low specificity. |
| **Differentiable (Learned End-to-End)** | **80.52%** | 87.8% | **73.2%** | 25.7% | **Best overall performance**. Direct optimization. |

---

## 3. Analysis of Optimization Metrics

### A. Concept-Level F1-Score Optimization (Supervised)
We can treat threshold selection as a binary classification problem for each concept independently, using the ground-truth COCO category labels:
- **Pros:** Directly optimizes the alignment of the concept activations with physical reality.
- **Cons:** For highly imbalanced concepts (e.g., `traffic light` at 1.95% prevalence), the maximum F1-score is often achieved by setting the threshold very low to maximize recall (since predicting all zeros yields an F1 of 0). This causes a flood of false positives that corrupts the logical AND rule components downstream.

### B. Concept-Level Balanced Accuracy Optimization (Supervised)
- **Pros:** Measures accuracy on positive and negative classes equally.
- **Cons:** Suffer from similar issues as F1 when the predictor is noisy; the optimizer may choose extreme thresholds to squeeze out minor gains, ignoring the cascading effects on downstream logic.

### C. Differentiable End-to-End Threshold Learning (Task-Supervised)
Instead of optimizing thresholds on concept labels, we make the thresholding operation differentiable using a scaled sigmoid:
$$active_j = \sigma(k \cdot (c_j - \theta_j))$$
where $\theta_j$ is a learnable parameter initialized to the concept mean and $k = 15.0$ controls the steepness.
- **Pros:** Directly optimizes the final rule prediction accuracy, resulting in the best overall predictive performance (80.52% Balanced Accuracy).
- **Cons:** Can lead to **shortcut learning** by bypassing the logical constraints.

---

## 4. The Shortcut Learning Revelation 🔍

The learned thresholds from the end-to-end differentiable training were:
$$\theta = [0.122, -0.827, 0.175, 0.217]$$

- For `traffic light` (index 0), `bus` (index 2), and `train` (index 3), the thresholds remained close to or slightly above their means.
- For `bicycle` (index 1), the threshold was driven down to **$-0.827$**. 

Because VLM cosine similarity scores for `bicycle` are always greater than $-0.827$, this threshold makes the `bicycle` concept **always active** ($active_{bicycle} \approx 1.0$). 

This mathematically simplifies the logic rule component:
$$r1\_p1 = active_{traffic\_light} \land active_{bicycle} \approx active_{traffic\_light} \land 1.0 = active_{traffic\_light}$$

> [!CAUTION]
> **Spurious Shortcut:** The model learned that it could maximize validation accuracy by ignoring the presence of the bicycle altogether and simply checking if a `traffic light` is present. This is a classic **shortcut learning** behavior enabled by optimizing the thresholds directly for the final prediction without strict constraint enforcement.

---

## 5. Architectural Recommendations

1. **For Strict Logical Consistency (No Shortcut Learning):**
   Optimize thresholds for each concept independently to maximize the concept-level **Matthews Correlation Coefficient (MCC)** or **F1-score** with a constraint on minimum precision (e.g., $\ge 70\%$). This ensures the logical concepts correspond to real-world objects and cannot be bypassed.
   
2. **For Maximum Prediction Performance:**
   Use **Differentiable End-to-End Threshold Learning** but introduce a **regularization penalty** (e.g., L2 distance to the training prior or mean) to prevent thresholds from drifting to extreme values (like $-0.82$) that bypass the logic gates.
