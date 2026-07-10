# COCOLogic Model Evaluation: Base vs. Calibrated

This report provides a side-by-side comparison of **Mask R-CNN**, **Grounding DINO**, **OWLv2**, and **RF-DETR** on the Test Split.

---

## 1. Table 1: Base (Uncalibrated) Model Performance

The table below lists metrics utilizing raw, uncalibrated concept scores:



| Downstream Configuration | Concept Encoder | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Test Precision | Test Recall | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dynamic Thresholds (F1)** | Mask R-CNN (Base) | 80 | 51.61% | 88.83% | 42.82% | 39.68% | 87.76% | 88.23% |
| | RF-DETR (Raw) | 80 | 52.06% | 90.01% | 40.61% | 40.24% | 90.00% | 90.88% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresh + Comp. (F1)** | Mask R-CNN (Base) | 103 | 59.64% | 89.72% | 59.11% | 50.63% | 85.37% | 86.20% |
| | RF-DETR (Raw) | 103 | 63.54% | 92.95% | 66.10% | 54.26% | 91.30% | 91.80% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **MLP Component Prediction** | Mask R-CNN (Base) | 103 | 58.81% | 92.57% | 45.91% | 46.74% | 93.22% | 93.75% |
| | Grounding DINO (Raw) | 103 | 54.66% | 92.18% | 39.24% | 41.46% | 94.28% | 94.71% |
| | OWLv2 (Raw) | 103 | 56.04% | 92.52% | 39.46% | 43.44% | 94.85% | 95.19% |
| | RF-DETR (Raw) | 103 | 60.83% | 93.87% | 46.48% | 48.58% | 95.54% | 95.51% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Concat)** | Mask R-CNN (Base) | 103 | 61.48% | 92.15% | 60.71% | 51.36% | 90.58% | 90.95% |
| | Grounding DINO (Raw) | 103 | 59.62% | 93.16% | 56.12% | 45.37% | 94.50% | 94.38% |
| | OWLv2 (Raw) | 103 | 58.71% | 92.67% | 46.77% | 46.83% | 92.99% | 94.06% |
| | RF-DETR (Raw) | 103 | 69.18% | 95.14% | 71.97% | 58.44% | 95.09% | 95.46% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ProbLog (Only Components)** | Mask R-CNN (Base) | 23 | 64.87% | 91.10% | 74.49% | 55.21% | 87.69% | 87.78% |
| | Grounding DINO (Raw) | 23 | 62.41% | 92.93% | 58.90% | 50.97% | 93.57% | 93.69% |
| | OWLv2 (Raw) | 23 | 59.96% | 92.94% | 48.56% | 48.29% | 93.01% | 93.99% |
| | RF-DETR (Raw) | 23 | 70.15% | 95.33% | 74.20% | 59.64% | 95.37% | 95.64% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Direct Symbolic ProbLog** | Mask R-CNN (Base) | - | 67.15% | 83.46% | 90.54% | 67.80% | 70.88% | 69.80% |
| | Grounding DINO (Raw) | - | 61.85% | 86.13% | 76.11% | 53.97% | 80.52% | 80.38% |
| | OWLv2 (Raw) | - | 57.96% | 85.95% | 50.59% | 49.03% | 80.02% | 80.94% |
| | RF-DETR (Raw) | - | 73.80% | 90.42% | 87.79% | 67.05% | 85.04% | 84.57% |

---

## 2. Table 2: Calibrated (Platt Scaled) Model Performance

The table below lists metrics utilizing calibrated concept activations:

*Note: For configurations like Global Thresholding or MLP predictions where calibration is not directly applied (as they use trained neural mappings or hard thresh logic), the corresponding Base model benchmark from Table 1 is shown for comparison context.*

| Downstream Configuration | Concept Encoder | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Test Precision | Test Recall | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Thresh = 0.5** | Mask R-CNN (Base) | 80 | 50.88% | 89.10% | 43.41% | 38.14% | 88.12% | 89.00% |
| | Grounding DINO (Calib.) | 80 | 46.52% | 88.20% | 38.86% | 34.57% | 88.83% | 89.45% |
| | OWLv2 (Calib.) | 80 | 46.39% | 87.35% | 37.78% | 34.73% | 86.52% | 88.99% |
| | RF-DETR (Calib.) | 80 | 53.03% | 90.45% | 40.77% | 40.84% | 90.81% | 91.87% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Global Thresh = 0.6** | Mask R-CNN (Base) | 80 | 51.73% | 89.06% | 44.61% | 40.23% | 88.16% | 88.88% |
| | Grounding DINO (Calib.) | 80 | 45.89% | 87.74% | 38.25% | 34.24% | 88.07% | 88.71% |
| | OWLv2 (Calib.) | 80 | 45.64% | 87.04% | 38.12% | 34.00% | 86.20% | 88.83% |
| | RF-DETR (Calib.) | 80 | 52.42% | 90.13% | 41.56% | 40.43% | 90.38% | 91.32% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Fixed Thresh + Comp. (0.5)** | Mask R-CNN (Base) | 103 | 60.11% | 91.49% | 56.73% | 49.21% | 89.45% | 90.07% |
| | Grounding DINO (Calib.) | 103 | 50.49% | 89.74% | 53.42% | 40.27% | 89.19% | 89.07% |
| | OWLv2 (Calib.) | 103 | 52.89% | 88.48% | 51.52% | 43.62% | 85.40% | 87.97% |
| | RF-DETR (Calib.) | 103 | 61.36% | 92.43% | 64.65% | 52.35% | 90.69% | 91.14% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Fixed Thresh + Comp. (0.6)** | Mask R-CNN (Base) | 103 | 59.18% | 90.68% | 60.00% | 49.08% | 87.81% | 88.39% |
| | Grounding DINO (Calib.) | 103 | 48.97% | 88.86% | 52.09% | 39.32% | 88.07% | 87.65% |
| | OWLv2 (Calib.) | 103 | 50.98% | 87.76% | 50.85% | 41.61% | 84.37% | 87.31% |
| | RF-DETR (Calib.) | 103 | 60.16% | 91.92% | 64.17% | 51.25% | 89.99% | 90.58% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds (F1)** | Mask R-CNN (Base) | 80 | 51.61% | 88.83% | 42.82% | 39.68% | 87.76% | 88.23% |
| | Grounding DINO (Calib.) | 80 | 45.41% | 89.05% | 40.98% | 33.05% | 89.27% | 90.09% |
| | OWLv2 (Calib.) | 80 | 47.81% | 89.05% | 38.03% | 35.46% | 89.38% | 91.13% |
| | RF-DETR (Calib.) | 80 | 52.15% | 89.97% | 41.05% | 40.44% | 89.74% | 90.74% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresh + Comp. (F1)** | Mask R-CNN (Base) | 103 | 59.64% | 89.72% | 59.11% | 50.63% | 85.37% | 86.20% |
| | Grounding DINO (Calib.) | 103 | 54.13% | 90.88% | 53.26% | 43.12% | 89.92% | 90.70% |
| | OWLv2 (Calib.) | 103 | 58.22% | 91.61% | 59.56% | 49.07% | 90.25% | 91.04% |
| | RF-DETR (Calib.) | 103 | 63.30% | 92.64% | 65.69% | 54.02% | 90.65% | 91.27% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **MLP Component Prediction** | Mask R-CNN (Base) | 103 | 58.81% | 92.57% | 45.91% | 46.74% | 93.22% | 93.75% |
| | Grounding DINO (Calib.) | 103 | 55.21% | 92.53% | 44.54% | 42.22% | 94.20% | 94.69% |
| | OWLv2 (Calib.) | 103 | 55.82% | 91.91% | 39.68% | 43.71% | 93.80% | 94.41% |
| | RF-DETR (Calib.) | 103 | 59.38% | 93.13% | 45.02% | 47.60% | 94.55% | 94.93% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Concat)** | Mask R-CNN (Calib.) | 103 | 63.54% | 91.63% | 66.40% | 53.17% | 88.58% | 89.34% |
| | Grounding DINO (Calib.) | 103 | 57.79% | 92.62% | 57.81% | 45.45% | 92.61% | 92.73% |
| | OWLv2 (Calib.) | 103 | 61.99% | 92.45% | 60.75% | 52.28% | 91.06% | 92.21% |
| | RF-DETR (Calib.) | 103 | 66.08% | 93.70% | 69.40% | 56.90% | 92.03% | 92.29% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ProbLog (Only Components)** | Mask R-CNN (Calib.) | 23 | 68.37% | 90.61% | 76.18% | 61.65% | 85.21% | 86.10% |
| | Grounding DINO (Calib.) | 23 | 63.06% | 90.37% | 66.63% | 56.80% | 86.67% | 87.47% |
| | OWLv2 (Calib.) | 23 | 70.10% | 91.94% | 72.38% | 63.97% | 87.68% | 88.91% |
| | RF-DETR (Calib.) | 23 | 74.54% | 92.81% | 80.31% | 69.36% | 88.72% | 89.17% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Direct Symbolic ProbLog** | Mask R-CNN (Calib.) | - | 71.90% | 87.68% | 85.42% | 67.95% | 78.32% | 78.93% |
| | Grounding DINO (Calib.) | - | 68.62% | 84.61% | 81.15% | 65.66% | 73.32% | 74.08% |
| | OWLv2 (Calib.) | - | 74.23% | 89.65% | 79.62% | 69.96% | 82.03% | 83.32% |
| | RF-DETR (Calib.) | - | 79.51% | 91.50% | 86.64% | 75.62% | 85.05% | 85.31% |

---

## 3. Individual Model Calibration Breakdowns

The tables below isolate each model to showcase the downstream differences between raw (base) predictions and calibrated predictions.

### A. Mask R-CNN Calibration Comparison

| Downstream Configuration | Calibration State | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Test Precision | Test Recall | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Thresh = 0.5** | Base | 80 | 50.88% | 89.10% | 43.41% | 38.14% | 88.12% | 89.00% |
| | Calibrated | 80 | - | - | - | - | - | - |
| **Global Thresh = 0.6** | Base | 80 | 51.73% | 89.06% | 44.61% | 40.23% | 88.16% | 88.88% |
| | Calibrated | 80 | - | - | - | - | - | - |
| **Fixed Thresh + Comp. (0.5)** | Base | 103 | 60.11% | 91.49% | 56.73% | 49.21% | 89.45% | 90.07% |
| | Calibrated | 103 | 58.94% | 90.31% | 63.90% | 49.45% | 86.87% | 87.56% |
| **Fixed Thresh + Comp. (0.6)** | Base | 103 | 59.18% | 90.68% | 60.00% | 49.08% | 87.81% | 88.39% |
| | Calibrated | 103 | 57.95% | 89.78% | 62.63% | 48.93% | 85.86% | 86.35% |
| **Dynamic Thresholds (F1)** | Base | 80 | 51.61% | 88.83% | 42.82% | 39.68% | 87.76% | 88.23% |
| | Calibrated | 80 | - | - | - | - | - | - |
| **Dynamic Thresh + Comp. (F1)** | Base | 103 | 59.64% | 89.72% | 59.11% | 50.63% | 85.37% | 86.20% |
| | Calibrated | 103 | 59.41% | 89.61% | 59.97% | 50.24% | 85.24% | 86.06% |
| **MLP Component Prediction** | Base | 103 | 58.81% | 92.57% | 45.91% | 46.74% | 93.22% | 93.75% |
| | Calibrated | 80 | - | - | - | - | - | - |
| **ProbLog Reasoning (Concat)** | Base | 103 | 61.48% | 92.15% | 60.71% | 51.36% | 90.58% | 90.95% |
| | Calibrated | 103 | 63.54% | 91.63% | 66.40% | 53.17% | 88.58% | 89.34% |
| **ProbLog (Only Components)** | Base | 23 | 64.87% | 91.10% | 74.49% | 55.21% | 87.69% | 87.78% |
| | Calibrated | 23 | 68.37% | 90.61% | 76.18% | 61.65% | 85.21% | 86.10% |
| **Rule Components Only (0.2)** | Base | 23 | 52.28% | 85.52% | 61.25% | 42.93% | 83.53% | 82.37% |
| **Rule Components Only (0.6)** | Base | 23 | 61.10% | 85.49% | 79.52% | 58.14% | 76.13% | 76.67% |
| **Rule Components Only (Raw Sum)** | Base | 23 | 41.15% | 81.58% | 53.98% | 30.98% | 80.50% | 78.02% |
| **Rule Components Only (F1)** | Base | 23 | 62.53% | 85.05% | 79.30% | 61.84% | 74.45% | 75.45% |
| **Direct Symbolic ProbLog** | Base | - | 67.15% | 83.46% | 90.54% | 67.80% | 70.88% | 69.80% |
| | Calibrated | - | 71.90% | 87.68% | 85.42% | 67.95% | 78.32% | 78.93% |

<br>

### B. Grounding DINO Calibration Comparison

| Downstream Configuration | Calibration State | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Test Precision | Test Recall | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Thresh = 0.5** | Base | 80 | 45.52% | 87.71% | 37.72% | 33.45% | 88.38% | 88.64% |
| | Calibrated | 80 | 46.52% | 88.20% | 38.86% | 34.57% | 88.83% | 89.45% |
| **Global Thresh = 0.6** | Base | 80 | 41.45% | 84.31% | 39.37% | 31.62% | 83.33% | 84.78% |
| | Calibrated | 80 | 45.89% | 87.74% | 38.25% | 34.24% | 88.07% | 88.71% |
| **Fixed Thresh + Comp. (0.5)** | Base | 103 | 48.65% | 88.60% | 47.73% | 38.45% | 87.41% | 87.19% |
| | Calibrated | 103 | 50.49% | 89.74% | 53.42% | 40.27% | 89.19% | 89.07% |
| **Fixed Thresh + Comp. (0.6)** | Base | 103 | 42.88% | 84.76% | 46.41% | 34.00% | 82.59% | 83.26% |
| | Calibrated | 103 | 48.97% | 88.86% | 52.09% | 39.32% | 88.07% | 87.65% |
| **Dynamic Thresholds (F1)** | Base | 80 | 45.53% | 88.80% | 41.36% | 33.02% | 89.39% | 89.06% |
| | Calibrated | 80 | 45.41% | 89.05% | 40.98% | 33.05% | 89.27% | 90.09% |
| **Dynamic Thresh + Comp. (F1)** | Base | 103 | 54.59% | 90.83% | 53.62% | 43.83% | 89.83% | 90.84% |
| | Calibrated | 103 | 54.13% | 90.88% | 53.26% | 43.12% | 89.92% | 90.70% |
| **MLP Component Prediction** | Base | 103 | 54.66% | 92.18% | 39.24% | 41.46% | 94.28% | 94.71% |
| | Calibrated | 80 | 55.21% | 92.53% | 44.54% | 42.22% | 94.20% | 94.69% |
| **ProbLog Reasoning (Concat)** | Base | 103 | 59.62% | 93.16% | 56.12% | 45.37% | 94.50% | 94.38% |
| | Calibrated | 103 | 57.79% | 92.62% | 57.81% | 45.45% | 92.61% | 92.73% |
| **ProbLog (Only Components)** | Base | 23 | 62.41% | 92.93% | 58.90% | 50.97% | 93.57% | 93.69% |
| | Calibrated | 23 | 63.06% | 90.37% | 66.63% | 56.80% | 86.67% | 87.47% |
| **Direct Symbolic ProbLog** | Base | - | 61.85% | 86.13% | 76.11% | 53.97% | 80.52% | 80.38% |
| | Calibrated | - | 68.62% | 84.61% | 81.15% | 65.66% | 73.32% | 74.08% |

<br>

### C. OWLv2 Calibration Comparison

| Downstream Configuration | Calibration State | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Test Precision | Test Recall | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Thresh = 0.5** | Base | 80 | 36.39% | 77.83% | 29.25% | 27.44% | 83.22% | 85.04% |
| | Calibrated | 80 | 46.39% | 87.35% | 37.78% | 34.73% | 86.52% | 88.99% |
| **Global Thresh = 0.6** | Base | 80 | 31.91% | 72.29% | 28.18% | 23.74% | 86.00% | 86.88% |
| | Calibrated | 80 | 45.64% | 87.04% | 38.12% | 34.00% | 86.20% | 88.83% |
| **Fixed Thresh + Comp. (0.5)** | Base | 103 | 37.11% | 76.83% | 37.67% | 29.89% | 79.17% | 81.12% |
| | Calibrated | 103 | 52.89% | 88.48% | 51.52% | 43.62% | 85.40% | 87.97% |
| **Fixed Thresh + Comp. (0.6)** | Base | 103 | 31.83% | 72.25% | 27.94% | 23.66% | 86.10% | 86.90% |
| | Calibrated | 103 | 50.98% | 87.76% | 50.85% | 41.61% | 84.37% | 87.31% |
| **Dynamic Thresholds (F1)** | Base | 80 | 48.15% | 89.14% | 37.53% | 36.00% | 89.10% | 91.13% |
| | Calibrated | 80 | 47.81% | 89.05% | 38.03% | 35.46% | 89.38% | 91.13% |
| **Dynamic Thresh + Comp. (F1)** | Base | 103 | 57.71% | 91.24% | 58.07% | 48.38% | 89.69% | 90.48% |
| | Calibrated | 103 | 58.22% | 91.61% | 59.56% | 49.07% | 90.25% | 91.04% |
| **MLP Component Prediction** | Base | 103 | 56.04% | 92.52% | 39.46% | 43.44% | 94.85% | 95.19% |
| | Calibrated | 80 | 55.82% | 91.91% | 39.68% | 43.71% | 93.80% | 94.41% |
| **ProbLog Reasoning (Concat)** | Base | 103 | 58.71% | 92.67% | 46.77% | 46.83% | 92.99% | 94.06% |
| | Calibrated | 103 | 61.99% | 92.45% | 60.75% | 52.28% | 91.06% | 92.21% |
| **ProbLog (Only Components)** | Base | 23 | 59.96% | 92.94% | 48.56% | 48.29% | 93.01% | 93.99% |
| | Calibrated | 23 | 70.10% | 91.94% | 72.38% | 63.97% | 87.68% | 88.91% |
| **Direct Symbolic ProbLog** | Base | - | 57.96% | 85.95% | 50.59% | 49.03% | 80.02% | 80.94% |
| | Calibrated | - | 74.23% | 89.65% | 79.62% | 69.96% | 82.03% | 83.32% |

<br>

### D. RF-DETR Calibration Comparison

| Downstream Configuration | Calibration State | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Test Precision | Test Recall | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Thresh = 0.5** | Base | 80 | 50.77% | 89.54% | 38.46% | 39.26% | 89.40% | 90.75% |
| | Calibrated | 80 | 53.03% | 90.45% | 40.77% | 40.84% | 90.81% | 91.87% |
| **Global Thresh = 0.6** | Base | 80 | 48.30% | 88.40% | 39.05% | 37.10% | 88.16% | 89.16% |
| | Calibrated | 80 | 52.42% | 90.13% | 41.56% | 40.43% | 90.38% | 91.32% |
| **Fixed Thresh + Comp. (0.5)** | Base | 103 | 56.88% | 90.89% | 61.08% | 48.11% | 88.88% | 89.29% |
| | Calibrated | 103 | 61.36% | 92.43% | 64.65% | 52.35% | 90.69% | 91.14% |
| **Fixed Thresh + Comp. (0.6)** | Base | 103 | 52.50% | 89.33% | 59.12% | 44.06% | 87.21% | 87.69% |
| | Calibrated | 103 | 60.16% | 91.92% | 64.17% | 51.25% | 89.99% | 90.58% |
| **Dynamic Thresholds (F1)** | Base | 80 | 52.06% | 90.01% | 40.61% | 40.24% | 90.00% | 90.88% |
| | Calibrated | 80 | 52.15% | 89.97% | 41.05% | 40.44% | 89.74% | 90.74% |
| **Dynamic Thresh + Comp. (F1)** | Base | 103 | 63.54% | 92.95% | 66.10% | 54.26% | 91.30% | 91.80% |
| | Calibrated | 103 | 63.30% | 92.64% | 65.69% | 54.02% | 90.65% | 91.27% |
| **MLP Component Prediction** | Base | 103 | 60.83% | 93.87% | 46.48% | 48.58% | 95.54% | 95.51% |
| | Calibrated | 80 | 59.38% | 93.13% | 45.02% | 47.60% | 94.55% | 94.93% |
| **ProbLog Reasoning (Concat)** | Base | 103 | 69.18% | 95.14% | 71.97% | 58.44% | 95.09% | 95.46% |
| | Calibrated | 103 | 66.08% | 93.70% | 69.40% | 56.90% | 92.03% | 92.29% |
| **ProbLog (Only Components)** | Base | 23 | 70.15% | 95.33% | 74.20% | 59.64% | 95.37% | 95.64% |
| | Calibrated | 23 | 74.54% | 92.81% | 80.31% | 69.36% | 88.72% | 89.17% |
| **Direct Symbolic ProbLog** | Base | - | 73.80% | 90.42% | 87.79% | 67.05% | 85.04% | 84.57% |
| | Calibrated | - | 79.51% | 91.50% | 86.64% | 75.62% | 85.05% | 85.31% |

---

## 4. Table 4: 80-dimensional Raw Continuous Sum Baselines

The table below lists the metrics of a downstream Linear CBM trained directly on the 80-dimensional raw aggregated sum continuous features (without rule component logic or ProbLog integration) across the four encoders on the Test Split:

| Concept Encoder | Test F1-Score | G-Mean Balanced Acc | Test Precision | Test Recall | Mean Hard Neg Acc (HNA) | Mean Rule Components Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF-DETR** | 52.05% | 90.80% | 39.01% | 91.33% | 40.39% | 91.50% |
| **Mask R-CNN** | 51.20% | 89.26% | 38.59% | 88.21% | 42.56% | 89.13% |
| **Grounding DINO** | 47.92% | 89.31% | 34.77% | 89.85% | 40.31% | 89.26% |
| **OWLv2** | 47.61% | 89.07% | 35.22% | 89.36% | 36.11% | 90.77% |

---

## 5. Table 5: RF-DETR Rule Components Baselines (23-dim Only)

The table below lists the metrics of a downstream Linear CBM trained strictly on the 23-dimensional rule components computed under different threshold/raw count representations using the RF-DETR (Raw) model on the Test Split:

| Rule Component Configuration | Model | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Test Precision | Test Recall | Mean Rule Components Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rule Components Only (F1 Optimized)** | Mask R-CNN | 23 | 62.53% | 85.05% | 79.30% | 61.84% | 74.45% | 75.45% |
| **Rule Components Only (F1 Optimized)** | RF-DETR | 23 | 71.44% | 88.93% | 83.72% | 78.44% | 81.64% | 82.20% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Rule Components Only (0.2)** | 23 | 69.04% | 90.03% | 76.33% | 63.53% | 85.13% | 84.41% |
| **Rule Components Only (0.6)** | 23 | 60.21% | 83.17% | 69.90% | 60.11% | 78.15% | 79.00% |
| **Rule Components Only (Raw Sum)** | 23 | 34.90% | 81.03% | 37.27% | 24.48% | 88.56% | 87.16% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Rule Components Only (0.2)** | Mask R-CNN (Base) | 23 | 52.28% | 85.52% | 61.25% | 42.93% | 83.53% | 82.37% |
| **Rule Components Only (0.6)** | Mask R-CNN (Base) | 23 | 61.10% | 85.49% | 79.52% | 58.14% | 76.13% | 76.67% |
| **Rule Components Only (Raw Sum)** | Mask R-CNN (Base) | 23 | 41.15% | 81.58% | 53.98% | 30.98% | 80.50% | 78.02% |
