# Grounding DINO CBM Evaluation Report & Comparison

This report compiles downstream CBM and Symbolic Predictor results utilizing concepts extracted by the zero-shot transformer **Grounding DINO** (IDEA-Research/grounding-dino-base). For verification, the results are compared directly against the torchvision **Mask R-CNN** (ResNet-50) baseline.

## 1. Downstream Performance Comparison Table

| Downstream Config | Concept Encoder | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DINO (Global Thresh=0.5)** | Mask R-CNN (Calibrated) | 80 | 51.27% | 89.23% | 43.32% | 89.48% |
| | Mask R-CNN (Base) | 80 | 50.88% | 89.10% | 43.41% | 89.00% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO (Global Thresh=0.6)** | Mask R-CNN (Calibrated) | 80 | 50.60% | 88.67% | 43.01% | 88.58% |
| | Mask R-CNN (Base) | 80 | 51.73% | 89.06% | 44.61% | 88.88% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO + Components (Thresh=0.5)** | Mask R-CNN (Calibrated) | 103 | 59.14% | 90.24% | 65.38% | 87.15% |
| | Mask R-CNN (Base) | 103 | 59.60% | 91.58% | 55.85% | 90.44% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO + Components (Thresh=0.6)** | Mask R-CNN (Calibrated) | 103 | 57.37% | 89.82% | 61.07% | 86.72% |
| | Mask R-CNN (Base) | 103 | 59.63% | 90.72% | 60.63% | 88.40% |
| --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds (F1-opt)** | Mask R-CNN (Calibrated) | 80 | 51.38% | 88.65% | 44.40% | 88.23% |
| | Mask R-CNN (Base) | 80 | 51.61% | 88.83% | 42.82% | 88.23% |
| --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds + Components (F1)** | Mask R-CNN (Calibrated) | 103 | 59.25% | 89.62% | 58.69% | 86.23% |
| | Mask R-CNN (Base) | 103 | 59.42% | 89.71% | 58.69% | 86.28% |
| --- | --- | --- | --- | --- | --- | --- |
| **MLP Component Prediction** | Mask R-CNN (Calibrated) | 80 | 56.85% | 91.98% | 44.54% | 93.29% |
| | Mask R-CNN (Base) | 80 | 58.81% | 92.57% | 45.91% | 93.75% |
| --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Concatenated)** | Mask R-CNN (Calibrated) | 103 | 63.32% | 91.63% | 66.36% | 89.35% |
| | Mask R-CNN (Base) | 103 | 61.48% | 92.15% | 60.71% | 90.95% |
| --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Only Components)** | Mask R-CNN (Calibrated) | 103 | 68.34% | 90.57% | 76.09% | 86.04% |
| | Mask R-CNN (Base) | 103 | 64.87% | 91.10% | 74.49% | 87.78% |
| --- | --- | --- | --- | --- | --- | --- |
| **Direct Symbolic ProbLog Predictor** | Mask R-CNN (Calibrated) | - | 71.90% | 87.68% | 85.42% | 78.93% |
| | Mask R-CNN (Base) | - | 67.15% | 83.46% | 90.54% | 69.80% |
| --- | --- | --- | --- | --- | --- | --- |


## 2. Key Findings & Discussion

### Impact of Open-Vocabulary Representation
Grounding DINO benefits from zero-shot open-vocabulary training, allowing it to leverage richer semantic representations. Evaluate the performance delta above to see if better concept calibration translates to improved downstream accuracies, especially under pure symbolic logic reasoning where concept noise is not masked by soft neural weight shortcuts.

