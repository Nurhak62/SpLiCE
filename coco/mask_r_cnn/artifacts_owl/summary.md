# OWLv2 CBM Evaluation Report & Comparison (Raw with Precision/Recall)

This report compiles downstream CBM and Symbolic Predictor results utilizing concepts extracted by the zero-shot transformer **OWLv2** (google/owlv2-base-patch16-ensemble) in its raw, uncalibrated state. For verification, the results are compared directly against the torchvision **Mask R-CNN** (ResNet-50) baseline.

## 1. Downstream Performance Comparison Table

The table below compiles results across all configurations on the Test Split:

| Downstream Config | Concept Encoder | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Test Precision | Test Recall | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Thresh = 0.5** | OWLv2 (Raw) | 80 | 36.39% | 77.83% | 29.25% | 27.44% | 83.22% | 85.04% |
| | Mask R-CNN (Base) | 80 | 50.88% | 89.10% | 43.41% | 38.14% | 88.12% | 89.00% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Global Thresh = 0.6** | OWLv2 (Raw) | 80 | 31.91% | 72.29% | 28.18% | 23.74% | 86.00% | 86.88% |
| | Mask R-CNN (Base) | 80 | 51.73% | 89.06% | 44.61% | 40.23% | 88.16% | 88.88% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Fixed Thresh + Components (0.5)** | OWLv2 (Raw) | 103 | 56.09% | 92.16% | 39.56% | 44.26% | 93.22% | 94.17% |
| | Mask R-CNN (Base) | 103 | 59.60% | 91.58% | 55.85% | 51.12% | 90.07% | 90.44% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Fixed Thresh + Components (0.6)** | OWLv2 (Raw) | 103 | 58.22% | 91.77% | 42.43% | 46.73% | 93.10% | 94.09% |
| | Mask R-CNN (Base) | 103 | 59.63% | 90.72% | 60.63% | 51.29% | 90.50% | 88.40% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds (F1-opt)** | OWLv2 (Raw) | 80 | 48.15% | 89.14% | 37.53% | 36.00% | 89.10% | 91.13% |
| | Mask R-CNN (Base) | 80 | 51.61% | 88.83% | 42.82% | 39.68% | 87.76% | 88.23% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds + Components (F1)** | OWLv2 (Raw) | 103 | 58.54% | 92.71% | 46.15% | 46.87% | 93.15% | 94.15% |
| | Mask R-CNN (Base) | 103 | 59.42% | 89.71% | 58.69% | 50.82% | 90.82% | 86.28% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **MLP Component Prediction** | OWLv2 (Raw) | 80 | 56.04% | 92.52% | 39.46% | 43.44% | 94.85% | 95.19% |
| | Mask R-CNN (Base) | 80 | 58.81% | 92.57% | 45.91% | 46.74% | 93.22% | 93.75% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Concatenated)** | OWLv2 (Raw) | 103 | 58.71% | 92.67% | 46.77% | 46.83% | 92.99% | 94.06% |
| | Mask R-CNN (Base) | 103 | 61.48% | 92.15% | 60.71% | 51.36% | 90.58% | 90.95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Only Components)** | OWLv2 (Raw) | 23 | 59.96% | 92.94% | 48.56% | 48.29% | 93.01% | 93.99% |
| | Mask R-CNN (Base) | 23 | 64.87% | 91.10% | 74.49% | 55.21% | 87.69% | 87.78% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Direct Symbolic ProbLog Predictor** | OWLv2 (Raw) | - | 57.96% | 85.95% | 50.59% | 49.03% | 80.02% | 80.94% |
| | Mask R-CNN (Base) | - | 67.15% | 83.46% | 90.54% | 67.80% | 70.88% | 69.80% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

---

## 2. Key Findings & Discussion

*   **Precision/Recall Deficit under Raw Predictions**:
    Uncalibrated zero-shot predictions result in a high rate of background false alarms, which severely lowers the precision of raw OWLv2 (e.g. **49.03%** in symbolic reasoning). This causes a low Hard Negatives Accuracy (HNA) of **50.59%** in the logic solver because the logic accumulates independent facts of false detections.
