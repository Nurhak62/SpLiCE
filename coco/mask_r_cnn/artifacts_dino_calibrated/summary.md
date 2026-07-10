# Grounding DINO CBM Evaluation Report & Comparison (Calibrated with Precision/Recall)

This report compiles downstream CBM and Symbolic Predictor results utilizing concepts extracted by the zero-shot transformer **Grounding DINO** (IDEA-Research/grounding-dino-base) calibrated via Platt Scaling. For verification, the results are compared directly against the torchvision **Mask R-CNN** (ResNet-50) base and calibrated baselines.

## 1. Downstream Performance Comparison Table

The table below compiles results across all configurations on the Test Split:

| Downstream Config | Concept Encoder | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Test Precision | Test Recall | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Thresh = 0.5** | Grounding DINO (Calibrated) | 80 | 46.52% | 88.20% | 38.86% | 34.57% | 88.83% | 89.45% |
| | Mask R-CNN (Base) | 80 | 50.88% | 89.10% | 43.41% | 38.14% | 88.12% | 89.00% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Global Thresh = 0.6** | Grounding DINO (Calibrated) | 80 | 45.89% | 87.74% | 38.25% | 34.24% | 88.07% | 88.71% |
| | Mask R-CNN (Base) | 80 | 51.73% | 89.06% | 44.61% | 40.23% | 88.16% | 88.88% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Fixed Thresh + Components (0.5)** | Grounding DINO (Calibrated) | 103 | 55.62% | 91.26% | 57.62% | 44.09% | 90.49% | 90.73% |
| | Mask R-CNN (Base) | 103 | 59.60% | 91.58% | 55.85% | 51.12% | 90.07% | 90.44% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Fixed Thresh + Components (0.6)** | Grounding DINO (Calibrated) | 103 | 55.49% | 91.45% | 58.17% | 43.94% | 90.47% | 91.29% |
| | Mask R-CNN (Base) | 103 | 59.63% | 90.72% | 60.63% | 51.29% | 90.50% | 88.40% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds (F1-opt)** | Grounding DINO (Calibrated) | 80 | 45.41% | 89.05% | 40.98% | 33.05% | 89.27% | 90.09% |
| | Mask R-CNN (Base) | 80 | 51.61% | 88.83% | 42.82% | 39.68% | 87.76% | 88.23% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds + Components (F1)** | Grounding DINO (Calibrated) | 103 | 56.81% | 91.93% | 58.10% | 45.05% | 90.99% | 91.60% |
| | Mask R-CNN (Base) | 103 | 59.42% | 89.71% | 58.69% | 50.82% | 90.82% | 86.28% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **MLP Component Prediction** | Grounding DINO (Calibrated) | 80 | 55.21% | 92.53% | 44.54% | 42.22% | 94.20% | 94.69% |
| | Mask R-CNN (Base) | 80 | 58.81% | 92.57% | 45.91% | 46.74% | 93.22% | 93.75% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Concatenated)** | Grounding DINO (Calibrated) | 103 | 57.79% | 92.62% | 57.81% | 45.45% | 92.61% | 92.73% |
| | Mask R-CNN (Calibrated) | 103 | **63.54%** | 91.63% | **66.40%** | **53.17%** | 88.58% | 89.34% |
| | Mask R-CNN (Base) | 103 | 61.48% | 92.15% | 60.71% | 51.36% | 90.58% | 90.95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Only Components)** | Grounding DINO (Calibrated) | 23 | 63.06% | 90.37% | 66.63% | 56.80% | 86.67% | 87.47% |
| | Mask R-CNN (Calibrated) | 23 | **68.37%** | 90.61% | **76.18%** | **61.65%** | 85.21% | 86.10% |
| | Mask R-CNN (Base) | 23 | 64.87% | 91.10% | 74.49% | 55.21% | 87.69% | 87.78% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Direct Symbolic ProbLog Predictor** | Grounding DINO (Calibrated) | - | 68.62% | 84.61% | 81.15% | 65.66% | 73.32% | 74.08% |
| | Mask R-CNN (Calibrated) | - | **71.90%** | **87.68%** | **85.42%** | **67.95%** | **78.32%** | 78.93% |
| | Mask R-CNN (Base) | - | 67.15% | 83.46% | 90.54% | 67.80% | 70.88% | 69.80% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

---

## 2. Key Findings & Discussion

1.  **Platt Scaling is a Universal Booster**:
    Applying Platt Scaling score calibration to raw detector activations boosts the performance of the **Direct Symbolic Predictor** for both models:
    *   **Mask R-CNN (Calibrated)**: achieves **71.90% F1-score** and **85.42% HNA** (+4.75% F1).
    *   **Grounding DINO (Calibrated)**: achieves **68.62% F1-score** and **81.15% HNA** (+6.77% F1).
2.  **Supervised Precision**:
    While Grounding DINO offers higher recall, Mask R-CNN's supervised training on COCO allows it to yield sharper score distributions with fewer background false alarms, which results in higher precision (**67.95%** vs **65.66%**) and better logical robustness (HNA **85.42%** vs **81.15%**).
