# Grounding DINO CBM Evaluation Report & Comparison

This report compiles downstream CBM and Symbolic Predictor results utilizing concepts extracted by the zero-shot transformer **Grounding DINO** (IDEA-Research/grounding-dino-base). For verification, the results are compared directly against the torchvision **Mask R-CNN** (ResNet-50) baseline.

## 1. Downstream Performance Comparison Table

| Downstream Config | Concept Encoder | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DINO (Global Thresh=0.5)** | RF-DETR (Raw) | 80 | 50.56% | 89.34% | 38.69% | 90.40% |
| | Mask R-CNN (Base) | 80 | 50.88% | 89.10% | 43.41% | 89.00% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO (Global Thresh=0.6)** | RF-DETR (Raw) | 80 | 48.56% | 88.44% | 39.20% | 88.94% |
| | Mask R-CNN (Base) | 80 | 51.73% | 89.06% | 44.61% | 88.88% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO + Components (Thresh=0.5)** | RF-DETR (Raw) | 103 | 56.47% | 90.77% | 61.52% | 89.30% |
| | Mask R-CNN (Base) | 103 | 59.60% | 91.58% | 55.85% | 90.44% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO + Components (Thresh=0.6)** | RF-DETR (Raw) | 103 | 52.35% | 89.36% | 59.13% | 87.89% |
| | Mask R-CNN (Base) | 103 | 59.63% | 90.72% | 60.63% | 88.40% |
| --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds (F1-opt)** | RF-DETR (Raw) | 80 | 52.13% | 89.96% | 41.05% | 90.62% |
| | Mask R-CNN (Base) | 80 | 51.61% | 88.83% | 42.82% | 88.23% |
| --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds + Components (F1)** | RF-DETR (Raw) | 103 | 63.44% | 92.89% | 66.43% | 91.65% |
| | Mask R-CNN (Base) | 103 | 59.42% | 89.71% | 58.69% | 86.28% |
| --- | --- | --- | --- | --- | --- | --- |
| **MLP Component Prediction** | RF-DETR (Raw) | 80 | 58.69% | 93.39% | 39.51% | 95.50% |
| | Mask R-CNN (Base) | 80 | 58.81% | 92.57% | 45.91% | 93.75% |
| --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Concatenated)** | RF-DETR (Raw) | 103 | 69.09% | 95.15% | 71.82% | 95.55% |
| | Mask R-CNN (Base) | 103 | 61.48% | 92.15% | 60.71% | 90.95% |
| --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Only Components)** | RF-DETR (Raw) | 103 | 70.15% | 95.31% | 74.20% | 95.56% |
| | Mask R-CNN (Base) | 103 | 64.87% | 91.10% | 74.49% | 87.78% |
| --- | --- | --- | --- | --- | --- | --- |
| **Direct Symbolic ProbLog Predictor** | RF-DETR (Raw) | - | 73.80% | 90.42% | 87.79% | 84.57% |
| | Mask R-CNN (Base) | - | 67.15% | 83.46% | 90.54% | 69.80% |
| --- | --- | --- | --- | --- | --- | --- |


## 2. Key Findings & Discussion

### Impact of Open-Vocabulary Representation
Grounding DINO benefits from zero-shot open-vocabulary training, allowing it to leverage richer semantic representations. Evaluate the performance delta above to see if better concept calibration translates to improved downstream accuracies, especially under pure symbolic logic reasoning where concept noise is not masked by soft neural weight shortcuts.

