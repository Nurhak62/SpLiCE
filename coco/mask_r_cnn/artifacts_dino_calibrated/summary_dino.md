# Grounding DINO CBM Evaluation Report & Comparison

This report compiles downstream CBM and Symbolic Predictor results utilizing concepts extracted by the zero-shot transformer **Grounding DINO** (IDEA-Research/grounding-dino-base). For verification, the results are compared directly against the torchvision **Mask R-CNN** (ResNet-50) baseline.

## 1. Downstream Performance Comparison Table

| Downstream Config | Concept Encoder | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DINO (Global Thresh=0.5)** | Grounding DINO (Calibrated) | 80 | 46.37% | 88.27% | 38.93% | 89.73% |
| | Mask R-CNN (Base) | 80 | 50.88% | 89.10% | 43.41% | 89.00% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO (Global Thresh=0.6)** | Grounding DINO (Calibrated) | 80 | 45.74% | 87.81% | 37.80% | 89.02% |
| | Mask R-CNN (Base) | 80 | 51.73% | 89.06% | 44.61% | 88.88% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO + Components (Thresh=0.5)** | Grounding DINO (Calibrated) | 103 | 50.68% | 89.92% | 50.68% | 89.11% |
| | Mask R-CNN (Base) | 103 | 59.60% | 91.58% | 55.85% | 90.44% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO + Components (Thresh=0.6)** | Grounding DINO (Calibrated) | 103 | 48.70% | 88.96% | 51.43% | 88.11% |
| | Mask R-CNN (Base) | 103 | 59.63% | 90.72% | 60.63% | 88.40% |
| --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds (F1-opt)** | Grounding DINO (Calibrated) | 80 | 45.84% | 89.01% | 40.95% | 89.48% |
| | Mask R-CNN (Base) | 80 | 51.61% | 88.83% | 42.82% | 88.23% |
| --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds + Components (F1)** | Grounding DINO (Calibrated) | 103 | 54.79% | 90.86% | 54.25% | 90.73% |
| | Mask R-CNN (Base) | 103 | 59.42% | 89.71% | 58.69% | 86.28% |
| --- | --- | --- | --- | --- | --- | --- |
| **MLP Component Prediction** | Grounding DINO (Calibrated) | 80 | 55.83% | 92.53% | 44.32% | 94.48% |
| | Mask R-CNN (Base) | 80 | 58.81% | 92.57% | 45.91% | 93.75% |
| --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Concatenated)** | Grounding DINO (Calibrated) | 103 | 57.33% | 92.64% | 56.91% | 92.87% |
| | Mask R-CNN (Base) | 103 | 61.48% | 92.15% | 60.71% | 90.95% |
| --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Only Components)** | Grounding DINO (Calibrated) | 103 | 63.14% | 90.43% | 66.84% | 87.59% |
| | Mask R-CNN (Base) | 103 | 64.87% | 91.10% | 74.49% | 87.78% |
| --- | --- | --- | --- | --- | --- | --- |
| **Direct Symbolic ProbLog Predictor** | Grounding DINO (Calibrated) | - | 68.62% | 84.61% | 81.15% | 74.08% |
| | Mask R-CNN (Base) | - | 67.15% | 83.46% | 90.54% | 69.80% |
| --- | --- | --- | --- | --- | --- | --- |


## 2. Key Findings & Discussion

### Impact of Open-Vocabulary Representation
Grounding DINO benefits from zero-shot open-vocabulary training, allowing it to leverage richer semantic representations. Evaluate the performance delta above to see if better concept calibration translates to improved downstream accuracies, especially under pure symbolic logic reasoning where concept noise is not masked by soft neural weight shortcuts.

