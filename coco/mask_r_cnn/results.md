# Mask-R-CNN CBM Predictor Results Across Thresholds

This file contains the detailed evaluation report for all configurations across thresholds 0.2 to 0.8 (100 epochs each).

## High-Level Sweep Summary

### 1. MLP Predictor Performance (Without Rule Components)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 58.60% | 90.46% | 56.27% | 88.54% |
| **0.3** | 59.65% | 90.80% | 61.75% | 89.61% |
| **0.4** | **59.73%** | 90.65% | 61.94% | 88.94% |
| **0.5** | 59.43% | **91.03%** | **62.13%** | 89.23% |
| **0.6** | 57.45% | 90.56% | 59.75% | 89.43% |
| **0.7** | 56.50% | 90.12% | 61.57% | 88.06% |
| **0.8** | 52.25% | 88.56% | 60.55% | 87.32% |

### 2. MLP Predictor Performance (With Rule Components)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 59.32% | 90.44% | 58.48% | 88.94% |
| **0.3** | 60.30% | 90.72% | 62.85% | 89.02% |
| **0.4** | 59.21% | **90.84%** | 61.66% | 89.52% |
| **0.5** | **60.73%** | 90.66% | 66.73% | 88.57% |
| **0.6** | 59.82% | 90.25% | **66.85%** | 87.66% |
| **0.7** | 56.49% | 89.85% | 63.80% | 87.69% |
| **0.8** | 54.21% | 88.67% | 64.66% | 85.90% |

---


## Threshold: 0.2 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: False
Final Test  F1-Score: 58.60%
Final Test Geometric Mean Balanced Accuracy: 90.46%
Final Test Mean Hard Negatives Accuracy: 56.27%
Final Test Mean Rule Components Accuracy: 88.54%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  96.17% |  92.09% |   34.21% |  87.84% |  49.24% |    79.50% |     86.74%
R2: DoubleSrv    |  89.57% |  89.25% |   30.52% |  88.89% |  45.44% |    46.14% |     90.49%
R3: HerdAlone    |  98.74% |  97.36% |   74.84% |  95.87% |  84.06% |    64.85% |     96.15%
R4: DogOrCar     |  91.17% |  89.79% |   72.39% |  87.54% |  79.25% |    72.47% |     86.37%
R5: ThreeKind    |  86.91% |  85.15% |    9.11% |  83.33% |  16.42% |    24.74% |     83.66%
R6: CarMajor     |  92.71% |  90.65% |   27.46% |  88.46% |  41.91% |    50.36% |     88.46%
R7: EmptySeat    |  91.34% |  88.16% |   42.33% |  84.48% |  56.40% |    75.00% |     87.39%
R8: SingleMode   |  87.54% |  88.24% |   58.46% |  89.29% |  70.66% |    20.61% |     90.43%
R9: PersTrans    |  90.20% |  87.55% |   53.93% |  84.14% |  65.73% |    62.48% |     79.83%
R10: SurfTrip    |  98.40% |  97.17% |   64.14% |  95.88% |  76.86% |    66.56% |     95.88%
--------------------------------------------------------------------------------
preprocessings/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.2 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: True
Final Test  F1-Score: 59.32%
Final Test Geometric Mean Balanced Accuracy: 90.44%
Final Test Mean Hard Negatives Accuracy: 58.48%
Final Test Mean Rule Components Accuracy: 88.94%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.86% |  92.60% |   32.51% |  89.19% |  47.65% |    76.61% |     88.13%
R2: DoubleSrv    |  92.20% |  89.80% |   37.25% |  87.13% |  52.19% |    50.80% |     90.41%
R3: HerdAlone    |  98.94% |  97.06% |   78.77% |  95.04% |  86.14% |    73.63% |     95.45%
R4: DogOrCar     |  90.23% |  90.45% |   68.61% |  90.80% |  78.16% |    66.26% |     89.60%
R5: ThreeKind    |  88.37% |  85.89% |   10.16% |  83.33% |  18.11% |    32.76% |     83.38%
R6: CarMajor     |  93.00% |  89.87% |   28.04% |  86.54% |  42.35% |    51.55% |     86.54%
R7: EmptySeat    |  91.26% |  87.91% |   42.03% |  84.05% |  56.03% |    76.70% |     88.18%
R8: SingleMode   |  87.89% |  87.70% |   59.49% |  87.41% |  70.80% |    28.82% |     89.66%
R9: PersTrans    |  90.17% |  86.75% |   53.94% |  82.35% |  65.18% |    67.74% |     82.15%
R10: SurfTrip    |  98.37% |  97.16% |   63.70% |  95.88% |  76.54% |    59.95% |     95.88%
--------------------------------------------------------------------------------
preprocessings/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.3 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: False
Final Test  F1-Score: 59.65%
Final Test Geometric Mean Balanced Accuracy: 90.80%
Final Test Mean Hard Negatives Accuracy: 61.75%
Final Test Mean Rule Components Accuracy: 89.61%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.11% |  93.54% |   29.18% |  91.89% |  44.30% |    70.55% |     90.59%
R2: DoubleSrv    |  91.63% |  90.05% |   35.61% |  88.30% |  50.76% |    50.31% |     92.93%
R3: HerdAlone    |  99.06% |  95.53% |   82.84% |  91.74% |  87.06% |    80.53% |     92.58%
R4: DogOrCar     |  91.66% |  92.07% |   72.00% |  92.73% |  81.06% |    74.76% |     91.96%
R5: ThreeKind    |  88.57% |  83.26% |    9.77% |  77.78% |  17.36% |    34.40% |     78.21%
R6: CarMajor     |  91.51% |  90.03% |   24.40% |  88.46% |  38.25% |    48.30% |     88.46%
R7: EmptySeat    |  91.80% |  88.80% |   43.90% |  85.34% |  57.98% |    79.80% |     89.59%
R8: SingleMode   |  89.20% |  88.49% |   62.84% |  87.41% |  73.12% |    41.93% |     88.94%
R9: PersTrans    |  91.37% |  89.78% |   57.45% |  87.72% |  69.43% |    68.57% |     86.97%
R10: SurfTrip    |  98.43% |  97.19% |   64.58% |  95.88% |  77.18% |    68.35% |     95.88%
--------------------------------------------------------------------------------
preprocessings_0.3/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.3 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: True
Final Test  F1-Score: 60.30%
Final Test Geometric Mean Balanced Accuracy: 90.72%
Final Test Mean Hard Negatives Accuracy: 62.85%
Final Test Mean Rule Components Accuracy: 89.02%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  96.20% |  92.11% |   34.39% |  87.84% |  49.43% |    78.27% |     86.74%
R2: DoubleSrv    |  92.46% |  89.38% |   37.98% |  85.96% |  52.69% |    52.08% |     90.37%
R3: HerdAlone    |  98.54% |  96.06% |   72.44% |  93.39% |  81.59% |    68.13% |     94.35%
R4: DogOrCar     |  91.40% |  91.17% |   71.92% |  90.80% |  80.26% |    77.45% |     89.82%
R5: ThreeKind    |  89.71% |  83.84% |   10.77% |  77.78% |  18.92% |    39.94% |     77.66%
R6: CarMajor     |  92.31% |  92.78% |   27.02% |  93.27% |  41.90% |    52.64% |     93.27%
R7: EmptySeat    |  91.63% |  86.91% |   43.05% |  81.47% |  56.33% |    74.55% |     85.54%
R8: SingleMode   |  88.94% |  88.74% |   61.98% |  88.44% |  72.88% |    46.57% |     90.35%
R9: PersTrans    |  91.06% |  90.16% |   56.31% |  89.00% |  68.98% |    68.72% |     87.27%
R10: SurfTrip    |  98.69% |  96.82% |   69.17% |  94.85% |  80.00% |    70.11% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.3/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.4 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: False
Final Test  F1-Score: 59.73%
Final Test Geometric Mean Balanced Accuracy: 90.65%
Final Test Mean Hard Negatives Accuracy: 61.94%
Final Test Mean Rule Components Accuracy: 88.94%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.57% |  93.11% |   31.16% |  90.54% |  46.37% |    74.48% |     89.02%
R2: DoubleSrv    |  91.77% |  89.02% |   35.77% |  85.96% |  50.52% |    50.14% |     90.63%
R3: HerdAlone    |  98.94% |  95.47% |   80.43% |  91.74% |  85.71% |    79.67% |     92.48%
R4: DogOrCar     |  92.60% |  91.92% |   75.65% |  90.80% |  82.54% |    86.04% |     90.48%
R5: ThreeKind    |  89.29% |  80.89% |    9.77% |  72.22% |  17.22% |    37.18% |     72.48%
R6: CarMajor     |  92.43% |  91.90% |   27.07% |  91.35% |  41.76% |    48.12% |     91.35%
R7: EmptySeat    |  90.29% |  88.39% |   39.37% |  86.21% |  54.05% |    78.44% |     90.21%
R8: SingleMode   |  89.11% |  89.59% |   62.11% |  90.31% |  73.60% |    35.55% |     90.85%
R9: PersTrans    |  91.37% |  90.56% |   57.28% |  89.51% |  69.86% |    69.76% |     87.10%
R10: SurfTrip    |  98.31% |  96.63% |   63.01% |  94.85% |  75.72% |    59.99% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.4/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.4 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: True
Final Test  F1-Score: 59.21%
Final Test Geometric Mean Balanced Accuracy: 90.84%
Final Test Mean Hard Negatives Accuracy: 61.66%
Final Test Mean Rule Components Accuracy: 89.52%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.03% |  90.85% |   28.07% |  86.49% |  42.38% |    72.20% |     85.73%
R2: DoubleSrv    |  90.77% |  88.77% |   33.04% |  86.55% |  47.82% |    47.09% |     90.93%
R3: HerdAlone    |  98.89% |  95.84% |   78.87% |  92.56% |  85.17% |    76.41% |     93.27%
R4: DogOrCar     |  92.57% |  92.07% |   75.37% |  91.25% |  82.55% |    78.12% |     90.33%
R5: ThreeKind    |  87.46% |  84.52% |    9.30% |  81.48% |  16.70% |    29.09% |     81.93%
R6: CarMajor     |  92.17% |  92.24% |   26.52% |  92.31% |  41.20% |    50.66% |     92.31%
R7: EmptySeat    |  90.60% |  88.56% |   40.24% |  86.21% |  54.87% |    78.59% |     90.12%
R8: SingleMode   |  89.69% |  89.53% |   63.79% |  89.29% |  74.42% |    46.46% |     89.44%
R9: PersTrans    |  92.37% |  90.56% |   60.95% |  88.24% |  72.10% |    69.08% |     87.28%
R10: SurfTrip    |  98.26% |  96.10% |   62.33% |  93.81% |  74.90% |    68.90% |     93.81%
--------------------------------------------------------------------------------
preprocessings_0.4/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.5 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: False
Final Test  F1-Score: 59.43%
Final Test Geometric Mean Balanced Accuracy: 91.03%
Final Test Mean Hard Negatives Accuracy: 62.13%
Final Test Mean Rule Components Accuracy: 89.23%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  94.23% |  93.75% |   25.94% |  93.24% |  40.59% |    64.02% |     92.86%
R2: DoubleSrv    |  92.86% |  88.20% |   39.12% |  83.04% |  53.18% |    51.45% |     87.21%
R3: HerdAlone    |  99.00% |  96.69% |   80.28% |  94.21% |  86.69% |    79.84% |     95.04%
R4: DogOrCar     |  92.11% |  91.44% |   74.27% |  90.36% |  81.53% |    72.72% |     89.97%
R5: ThreeKind    |  88.57% |  85.08% |   10.14% |  81.48% |  18.03% |    34.64% |     81.38%
R6: CarMajor     |  91.89% |  91.62% |   25.68% |  91.35% |  40.08% |    46.37% |     91.35%
R7: EmptySeat    |  92.69% |  89.28% |   47.14% |  85.34% |  60.74% |    88.61% |     87.39%
R8: SingleMode   |  90.94% |  89.13% |   68.19% |  86.39% |  76.22% |    46.29% |     87.03%
R9: PersTrans    |  92.69% |  89.29% |   62.76% |  84.91% |  72.17% |    77.03% |     84.23%
R10: SurfTrip    |  97.14% |  96.53% |   49.21% |  95.88% |  65.03% |    60.37% |     95.88%
--------------------------------------------------------------------------------
preprocessings_0.5/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.5 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: True
Final Test  F1-Score: 60.73%
Final Test Geometric Mean Balanced Accuracy: 90.66%
Final Test Mean Hard Negatives Accuracy: 66.73%
Final Test Mean Rule Components Accuracy: 88.57%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.34% |  93.65% |   30.22% |  91.89% |  45.48% |    70.91% |     91.90%
R2: DoubleSrv    |  92.37% |  88.50% |   37.50% |  84.21% |  51.89% |    51.32% |     89.18%
R3: HerdAlone    |  98.89% |  96.63% |   78.08% |  94.21% |  85.39% |    78.73% |     95.04%
R4: DogOrCar     |  92.94% |  91.73% |   77.27% |  89.76% |  83.05% |    83.76% |     89.58%
R5: ThreeKind    |  90.43% |  82.38% |   11.08% |  74.07% |  19.28% |    40.36% |     74.76%
R6: CarMajor     |  92.69% |  89.71% |   27.11% |  86.54% |  41.28% |    54.06% |     86.54%
R7: EmptySeat    |  91.77% |  89.39% |   43.89% |  86.64% |  58.26% |    82.81% |     89.07%
R8: SingleMode   |  90.20% |  89.02% |   65.69% |  87.24% |  74.95% |    52.72% |     88.80%
R9: PersTrans    |  92.74% |  89.88% |   62.76% |  86.19% |  72.63% |    74.80% |     86.01%
R10: SurfTrip    |  98.26% |  96.60% |   62.16% |  94.85% |  75.10% |    77.83% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.5/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.6 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: False
Final Test  F1-Score: 57.45%
Final Test Geometric Mean Balanced Accuracy: 90.56%
Final Test Mean Hard Negatives Accuracy: 59.75%
Final Test Mean Rule Components Accuracy: 89.43%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.91% |  94.40% |   22.47% |  95.95% |  36.41% |    55.94% |     94.76%
R2: DoubleSrv    |  91.06% |  87.25% |   33.33% |  83.04% |  47.57% |    46.80% |     88.33%
R3: HerdAlone    |  99.09% |  96.74% |   82.01% |  94.21% |  87.69% |    84.53% |     95.04%
R4: DogOrCar     |  92.54% |  91.26% |   76.17% |  89.17% |  82.16% |    73.13% |     88.75%
R5: ThreeKind    |  88.34% |  81.32% |    9.22% |  74.07% |  16.39% |    34.57% |     74.76%
R6: CarMajor     |  90.91% |  92.52% |   23.90% |  94.23% |  38.13% |    35.15% |     94.23%
R7: EmptySeat    |  90.43% |  89.07% |   39.88% |  87.50% |  54.79% |    79.77% |     90.65%
R8: SingleMode   |  89.74% |  88.75% |   64.37% |  87.24% |  74.08% |    44.44% |     87.59%
R9: PersTrans    |  91.80% |  89.24% |   59.15% |  85.93% |  70.07% |    75.47% |     85.36%
R10: SurfTrip    |  97.43% |  96.17% |   51.98% |  94.85% |  67.15% |    67.67% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.6/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.6 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: True
Final Test  F1-Score: 59.82%
Final Test Geometric Mean Balanced Accuracy: 90.25%
Final Test Mean Hard Negatives Accuracy: 66.85%
Final Test Mean Rule Components Accuracy: 87.66%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.06% |  92.85% |   28.76% |  90.54% |  43.65% |    71.45% |     89.52%
R2: DoubleSrv    |  92.20% |  84.80% |   35.99% |  76.61% |  48.97% |    51.02% |     82.57%
R3: HerdAlone    |  99.11% |  95.96% |   83.58% |  92.56% |  87.84% |    85.34% |     93.55%
R4: DogOrCar     |  92.29% |  90.31% |   76.23% |  87.09% |  81.30% |    78.44% |     86.96%
R5: ThreeKind    |  89.60% |  83.78% |   10.66% |  77.78% |  18.75% |    36.91% |     78.21%
R6: CarMajor     |  93.23% |  91.85% |   29.28% |  90.38% |  44.24% |    53.50% |     90.38%
R7: EmptySeat    |  91.49% |  90.23% |   43.10% |  88.79% |  58.03% |    85.69% |     91.45%
R8: SingleMode   |  90.46% |  88.77% |   66.71% |  86.22% |  75.22% |    48.58% |     86.39%
R9: PersTrans    |  92.89% |  89.06% |   63.76% |  84.14% |  72.55% |    78.04% |     83.76%
R10: SurfTrip    |  97.51% |  95.72% |   52.91% |  93.81% |  67.66% |    79.51% |     93.81%
--------------------------------------------------------------------------------
preprocessings_0.6/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.7 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: False
Final Test  F1-Score: 56.50%
Final Test Geometric Mean Balanced Accuracy: 90.12%
Final Test Mean Hard Negatives Accuracy: 61.57%
Final Test Mean Rule Components Accuracy: 88.06%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.89% |  93.06% |   22.04% |  93.24% |  35.66% |    55.90% |     92.36%
R2: DoubleSrv    |  90.23% |  87.10% |   31.29% |  83.63% |  45.54% |    42.60% |     87.26%
R3: HerdAlone    |  98.97% |  96.68% |   79.72% |  94.21% |  86.36% |    84.29% |     94.76%
R4: DogOrCar     |  92.71% |  90.18% |   78.27% |  86.05% |  81.98% |    78.84% |     85.62%
R5: ThreeKind    |  88.46% |  83.20% |    9.68% |  77.78% |  17.21% |    32.82% |     78.21%
R6: CarMajor     |  91.23% |  92.22% |   24.43% |  93.27% |  38.72% |    39.82% |     93.27%
R7: EmptySeat    |  88.74% |  88.37% |   35.79% |  87.93% |  50.87% |    87.17% |     90.92%
R8: SingleMode   |  90.40% |  87.65% |   67.26% |  83.50% |  74.51% |    48.40% |     83.20%
R9: PersTrans    |  92.37% |  87.66% |   62.06% |  81.59% |  70.50% |    77.71% |     80.20%
R10: SurfTrip    |  97.00% |  95.95% |   47.92% |  94.85% |  63.67% |    68.15% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.7/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.7 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: True
Final Test  F1-Score: 56.49%
Final Test Geometric Mean Balanced Accuracy: 89.85%
Final Test Mean Hard Negatives Accuracy: 63.80%
Final Test Mean Rule Components Accuracy: 87.69%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.31% |  92.92% |   18.92% |  94.59% |  31.53% |    46.92% |     94.30%
R2: DoubleSrv    |  91.37% |  86.87% |   34.06% |  81.87% |  48.11% |    47.78% |     85.25%
R3: HerdAlone    |  99.11% |  96.35% |   83.09% |  93.39% |  87.94% |    85.80% |     93.96%
R4: DogOrCar     |  92.60% |  90.11% |   77.85% |  86.05% |  81.75% |    78.76% |     85.40%
R5: ThreeKind    |  88.80% |  82.46% |    9.76% |  75.93% |  17.30% |    36.10% |     76.76%
R6: CarMajor     |  91.46% |  92.34% |   24.94% |  93.27% |  39.35% |    42.56% |     93.27%
R7: EmptySeat    |  90.63% |  87.97% |   40.20% |  84.91% |  54.57% |    88.65% |     89.68%
R8: SingleMode   |  89.91% |  87.70% |   65.52% |  84.35% |  73.75% |    57.99% |     84.55%
R9: PersTrans    |  91.66% |  87.37% |   59.15% |  81.84% |  68.67% |    75.86% |     79.87%
R10: SurfTrip    |  96.80% |  95.35% |   46.19% |  93.81% |  61.90% |    77.57% |     93.81%
--------------------------------------------------------------------------------
preprocessings_0.7/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.8 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: False
Final Test  F1-Score: 52.25%
Final Test Geometric Mean Balanced Accuracy: 88.56%
Final Test Mean Hard Negatives Accuracy: 60.55%
Final Test Mean Rule Components Accuracy: 87.32%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  90.74% |  92.63% |   17.95% |  94.59% |  30.17% |    46.78% |     93.31%
R2: DoubleSrv    |  90.06% |  85.62% |   30.46% |  80.70% |  44.23% |    43.22% |     86.58%
R3: HerdAlone    |  99.26% |  94.04% |   89.92% |  88.43% |  89.17% |    91.84% |     88.64%
R4: DogOrCar     |  90.09% |  88.27% |   69.87% |  85.31% |  76.82% |    72.06% |     84.26%
R5: ThreeKind    |  87.74% |  81.93% |    8.97% |  75.93% |  16.05% |    29.82% |     75.66%
R6: CarMajor     |  89.40% |  90.34% |   20.79% |  91.35% |  33.87% |    33.77% |     91.35%
R7: EmptySeat    |  87.37% |  85.43% |   32.38% |  83.19% |  46.62% |    88.50% |     87.39%
R8: SingleMode   |  86.66% |  86.28% |   56.82% |  85.71% |  68.34% |    56.72% |     86.46%
R9: PersTrans    |  88.03% |  86.67% |   47.98% |  84.91% |  61.31% |    73.33% |     84.72%
R10: SurfTrip    |  95.86% |  95.37% |   39.66% |  94.85% |  55.93% |    69.45% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.8/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.8 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: True
Final Test  F1-Score: 54.21%
Final Test Geometric Mean Balanced Accuracy: 88.67%
Final Test Mean Hard Negatives Accuracy: 64.66%
Final Test Mean Rule Components Accuracy: 85.90%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.20% |  91.54% |   18.38% |  91.89% |  30.63% |    46.98% |     90.02%
R2: DoubleSrv    |  89.97% |  85.30% |   30.18% |  80.12% |  43.84% |    49.37% |     83.80%
R3: HerdAlone    |  99.29% |  94.85% |   89.34% |  90.08% |  89.71% |    83.53% |     90.79%
R4: DogOrCar     |  92.34% |  89.16% |   77.96% |  83.98% |  80.86% |    78.85% |     82.95%
R5: ThreeKind    |  86.86% |  82.39% |    8.57% |  77.78% |  15.44% |    32.64% |     77.66%
R6: CarMajor     |  90.86% |  90.63% |   23.27% |  90.38% |  37.01% |    43.80% |     90.38%
R7: EmptySeat    |  87.23% |  85.95% |   32.29% |  84.48% |  46.72% |    91.79% |     88.80%
R8: SingleMode   |  89.17% |  86.30% |   63.84% |  81.97% |  71.78% |    60.53% |     82.07%
R9: PersTrans    |  92.14% |  86.07% |   61.69% |  78.26% |  69.00% |    81.24% |     77.64%
R10: SurfTrip    |  96.06% |  95.47% |   40.89% |  94.85% |  57.14% |    77.85% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.8/od_train_category_counts.pt
Used Rule Components: True
```

---

