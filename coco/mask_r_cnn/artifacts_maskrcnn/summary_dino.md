# Grounding DINO CBM Evaluation Report & Comparison

This report compiles downstream CBM and Symbolic Predictor results utilizing concepts extracted by the zero-shot transformer **Grounding DINO** (IDEA-Research/grounding-dino-base). For verification, the results are compared directly against the torchvision **Mask R-CNN** (ResNet-50) baseline.

## 1. Downstream Performance Comparison Table

| Downstream Config | Concept Encoder | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DINO (Global Thresh=0.5)** | Mask R-CNN (Base) | 80 | 51.22% | 89.24% | 43.09% | 89.23% |
| | Mask R-CNN (Base) | 80 | 50.88% | 89.10% | 43.41% | 89.00% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO (Global Thresh=0.6)** | Mask R-CNN (Base) | 80 | 51.73% | 89.10% | 44.13% | 89.12% |
| | Mask R-CNN (Base) | 80 | 51.73% | 89.06% | 44.61% | 88.88% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO + Components (Thresh=0.5)** | Mask R-CNN (Base) | 103 | 59.78% | 91.17% | 59.61% | 89.29% |
| | Mask R-CNN (Base) | 103 | 59.60% | 91.58% | 55.85% | 90.44% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO + Components (Thresh=0.6)** | Mask R-CNN (Base) | 103 | 59.27% | 90.72% | 62.21% | 88.16% |
| | Mask R-CNN (Base) | 103 | 59.63% | 90.72% | 60.63% | 88.40% |
| --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds (F1-opt)** | Mask R-CNN (Base) | 80 | 51.12% | 88.68% | 43.38% | 88.34% |
| | Mask R-CNN (Base) | 80 | 51.61% | 88.83% | 42.82% | 88.23% |
| --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds + Components (F1)** | Mask R-CNN (Base) | 103 | 59.70% | 89.71% | 61.18% | 86.07% |
| | Mask R-CNN (Base) | 103 | 59.42% | 89.71% | 58.69% | 86.28% |
| --- | --- | --- | --- | --- | --- | --- |
| **MLP Component Prediction** | Mask R-CNN (Base) | 80 | 58.64% | 92.29% | 46.25% | 93.49% |
| | Mask R-CNN (Base) | 80 | 58.81% | 92.57% | 45.91% | 93.75% |
| --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Concatenated)** | Mask R-CNN (Base) | 103 | 62.63% | 92.23% | 62.24% | 90.92% |
| | Mask R-CNN (Base) | 103 | 61.48% | 92.15% | 60.71% | 90.95% |
| --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Only Components)** | Mask R-CNN (Base) | 103 | 64.93% | 91.15% | 73.98% | 87.91% |
| | Mask R-CNN (Base) | 103 | 64.87% | 91.10% | 74.49% | 87.78% |
| --- | --- | --- | --- | --- | --- | --- |
| **Direct Symbolic ProbLog Predictor** | Mask R-CNN (Base) | - | 67.15% | 83.46% | 90.54% | 69.80% |
| | Mask R-CNN (Base) | - | 67.15% | 83.46% | 90.54% | 69.80% |
| --- | --- | --- | --- | --- | --- | --- |


## 2. Key Findings & Discussion

### Impact of Open-Vocabulary Representation
Grounding DINO benefits from zero-shot open-vocabulary training, allowing it to leverage richer semantic representations. Evaluate the performance delta above to see if better concept calibration translates to improved downstream accuracies, especially under pure symbolic logic reasoning where concept noise is not masked by soft neural weight shortcuts.

