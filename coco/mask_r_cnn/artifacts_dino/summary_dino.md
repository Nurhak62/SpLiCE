# Grounding DINO CBM Evaluation Report & Comparison

This report compiles downstream CBM and Symbolic Predictor results utilizing concepts extracted by the zero-shot transformer **Grounding DINO** (IDEA-Research/grounding-dino-base). For verification, the results are compared directly against the torchvision **Mask R-CNN** (ResNet-50) baseline.

## 1. Downstream Performance Comparison Table

| Downstream Config | Concept Encoder | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Mean Rule Components Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DINO (Global Thresh=0.5)** | Grounding DINO (Raw) | 80 | 45.27% | 87.80% | 37.30% | 89.16% |
| | Mask R-CNN (Base) | 80 | 50.88% | 89.10% | 43.41% | 89.00% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO (Global Thresh=0.6)** | Grounding DINO (Raw) | 80 | 41.49% | 84.20% | 38.69% | 84.70% |
| | Mask R-CNN (Base) | 80 | 51.73% | 89.06% | 44.61% | 88.88% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO + Components (Thresh=0.5)** | Grounding DINO (Raw) | 103 | 48.52% | 88.76% | 43.96% | 87.53% |
| | Mask R-CNN (Base) | 103 | 59.60% | 91.58% | 55.85% | 90.44% |
| --- | --- | --- | --- | --- | --- | --- |
| **DINO + Components (Thresh=0.6)** | Grounding DINO (Raw) | 103 | 43.08% | 84.92% | 44.65% | 83.15% |
| | Mask R-CNN (Base) | 103 | 59.63% | 90.72% | 60.63% | 88.40% |
| --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds (F1-opt)** | Grounding DINO (Raw) | 80 | 45.56% | 89.16% | 40.62% | 90.37% |
| | Mask R-CNN (Base) | 80 | 51.61% | 88.83% | 42.82% | 88.23% |
| --- | --- | --- | --- | --- | --- | --- |
| **Dynamic Thresholds + Components (F1)** | Grounding DINO (Raw) | 103 | 54.52% | 90.72% | 54.34% | 90.42% |
| | Mask R-CNN (Base) | 103 | 59.42% | 89.71% | 58.69% | 86.28% |
| --- | --- | --- | --- | --- | --- | --- |
| **MLP Component Prediction** | Grounding DINO (Raw) | 80 | 54.37% | 92.08% | 38.92% | 94.64% |
| | Mask R-CNN (Base) | 80 | 58.81% | 92.57% | 45.91% | 93.75% |
| --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Concatenated)** | Grounding DINO (Raw) | 103 | 60.11% | 92.92% | 57.14% | 93.85% |
| | Mask R-CNN (Base) | 103 | 61.48% | 92.15% | 60.71% | 90.95% |
| --- | --- | --- | --- | --- | --- | --- |
| **ProbLog Reasoning (Only Components)** | Grounding DINO (Raw) | 103 | 62.35% | 92.95% | 58.49% | 93.72% |
| | Mask R-CNN (Base) | 103 | 64.87% | 91.10% | 74.49% | 87.78% |
| --- | --- | --- | --- | --- | --- | --- |
| **Direct Symbolic ProbLog Predictor** | Grounding DINO (Raw) | - | 61.85% | 86.13% | 76.11% | 80.38% |
| | Mask R-CNN (Base) | - | 67.15% | 83.46% | 90.54% | 69.80% |
| --- | --- | --- | --- | --- | --- | --- |


## 2. Key Findings & Discussion

### Impact of Open-Vocabulary Representation
Grounding DINO benefits from zero-shot open-vocabulary training, allowing it to leverage richer semantic representations. Evaluate the performance delta above to see if better concept calibration translates to improved downstream accuracies, especially under pure symbolic logic reasoning where concept noise is not masked by soft neural weight shortcuts.

