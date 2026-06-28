# Mask-R-CNN CBM Predictor Results Across Thresholds

This file contains the detailed evaluation report for all configurations across thresholds 0.2 to 0.8 (100 epochs each).

## High-Level Sweep Summary

### 1. Downstream CBM Predictor Performance (Without Rule Components - Use Rule Components: False)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 46.90% | 88.68% | 41.79% | 89.90% |
| **0.3** | 47.71% | 88.50% | 42.53% | 89.18% |
| **0.4** | 49.22% | 88.89% | 44.05% | 89.39% |
| **0.5** | 49.34% | **89.13%** | 43.76% | 89.80% |
| **0.6** | **50.97%** | 88.82% | **45.47%** | 88.56% |
| **0.7** | 50.38% | 88.68% | 43.93% | 88.74% |
| **0.8** | 49.12% | 88.17% | 42.97% | 88.23% |

### 2. Downstream CBM Predictor Performance (With Rule Components - Use Rule Components: True)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 51.16% | 90.59% | 49.39% | 90.92% |
| **0.3** | 54.41% | 90.90% | 54.40% | 90.47% |
| **0.4** | 55.09% | 90.89% | 54.72% | 90.27% |
| **0.5** | 56.42% | **91.22%** | 57.97% | 89.99% |
| **0.6** | **56.74%** | 90.79% | **60.73%** | 88.87% |
| **0.7** | 55.37% | 89.86% | 60.22% | 87.13% |
| **0.8** | 53.36% | 89.18% | 59.84% | 86.47% |

---


## Threshold: 0.2 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: False
Final Test  F1-Score: 46.90%
Final Test Geometric Mean Balanced Accuracy: 88.68%
Final Test Mean Hard Negatives Accuracy: 41.79%
Final Test Mean Rule Components Accuracy: 89.90%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.91% |  93.89% |   20.23% |  95.95% |  33.41% |    53.71% |     94.32%
R2: DoubleSrv    |  88.09% |  86.53% |   27.05% |  84.80% |  41.02% |    35.45% |     89.22%
R3: HerdAlone    |  95.54% |  96.89% |   43.59% |  98.35% |  60.41% |    49.73% |     98.61%
R4: DogOrCar     |  90.89% |  88.59% |   72.50% |  84.87% |  78.20% |    46.47% |     85.94%
R5: ThreeKind    |  86.77% |  87.81% |    9.50% |  88.89% |  17.17% |    24.46% |     89.10%
R6: CarMajor     |  91.77% |  90.17% |   25.00% |  88.46% |  38.98% |    42.18% |     88.46%
R7: EmptySeat    |  86.34% |  87.28% |   31.25% |  88.36% |  46.17% |    61.83% |     91.45%
R8: SingleMode   |  76.83% |  79.56% |   40.76% |  83.67% |  54.82% |     1.64% |     86.92%
R9: PersTrans    |  84.69% |  82.88% |   40.65% |  80.56% |  54.03% |    41.53% |     79.08%
R10: SurfTrip    |  93.46% |  94.63% |   29.25% |  95.88% |  44.82% |    60.91% |     95.88%
--------------------------------------------------------------------------------
preprocessings/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.2 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: True
Final Test  F1-Score: 51.16%
Final Test Geometric Mean Balanced Accuracy: 90.59%
Final Test Mean Hard Negatives Accuracy: 49.39%
Final Test Mean Rule Components Accuracy: 90.92%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  96.09% |  93.37% |   34.01% |  90.54% |  49.45% |    78.42% |     89.52%
R2: DoubleSrv    |  90.31% |  87.70% |   31.66% |  84.80% |  46.10% |    44.26% |     83.70%
R3: HerdAlone    |  95.14% |  96.69% |   41.46% |  98.35% |  58.33% |    46.95% |     98.61%
R4: DogOrCar     |  89.71% |  90.81% |   66.81% |  92.58% |  77.61% |    76.18% |     90.98%
R5: ThreeKind    |  84.40% |  85.70% |    8.02% |  87.04% |  14.69% |    23.15% |     87.38%
R6: CarMajor     |  89.31% |  91.70% |   21.03% |  94.23% |  34.39% |    31.29% |     94.23%
R7: EmptySeat    |  90.43% |  88.27% |   39.72% |  85.78% |  54.30% |    68.03% |     88.89%
R8: SingleMode   |  86.34% |  88.33% |   55.71% |  91.33% |  69.20% |     7.76% |     91.61%
R9: PersTrans    |  89.26% |  89.59% |   51.09% |  90.03% |  65.19% |    56.97% |     88.40%
R10: SurfTrip    |  92.77% |  94.28% |   27.19% |  95.88% |  42.37% |    60.84% |     95.88%
--------------------------------------------------------------------------------
preprocessings/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.3 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: False
Final Test  F1-Score: 47.71%
Final Test Geometric Mean Balanced Accuracy: 88.50%
Final Test Mean Hard Negatives Accuracy: 42.53%
Final Test Mean Rule Components Accuracy: 89.18%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.20% |  94.03% |   20.82% |  95.95% |  34.22% |    55.23% |     94.32%
R2: DoubleSrv    |  88.63% |  86.26% |   27.88% |  83.63% |  41.81% |    36.12% |     87.26%
R3: HerdAlone    |  95.86% |  96.26% |   45.35% |  96.69% |  61.74% |    46.95% |     97.22%
R4: DogOrCar     |  91.71% |  89.50% |   74.81% |  85.91% |  79.97% |    46.86% |     87.72%
R5: ThreeKind    |  86.77% |  84.17% |    8.85% |  81.48% |  15.97% |    25.70% |     81.93%
R6: CarMajor     |  92.11% |  92.21% |   26.37% |  92.31% |  41.03% |    41.55% |     92.31%
R7: EmptySeat    |  87.97% |  87.75% |   34.12% |  87.50% |  49.09% |    66.67% |     90.56%
R8: SingleMode   |  78.34% |  80.61% |   42.66% |  84.01% |  56.59% |     0.97% |     87.79%
R9: PersTrans    |  85.11% |  82.68% |   41.36% |  79.54% |  54.42% |    44.46% |     79.91%
R10: SurfTrip    |  92.97% |  92.88% |   27.36% |  92.78% |  42.25% |    60.82% |     92.78%
--------------------------------------------------------------------------------
preprocessings_0.3/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.3 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: True
Final Test  F1-Score: 54.41%
Final Test Geometric Mean Balanced Accuracy: 90.90%
Final Test Mean Hard Negatives Accuracy: 54.40%
Final Test Mean Rule Components Accuracy: 90.47%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  97.14% |  93.91% |   41.88% |  90.54% |  57.26% |    82.97% |     89.52%
R2: DoubleSrv    |  92.17% |  87.84% |   36.69% |  83.04% |  50.90% |    49.06% |     86.91%
R3: HerdAlone    |  95.71% |  96.59% |   44.53% |  97.52% |  61.14% |    49.98% |     97.92%
R4: DogOrCar     |  91.69% |  92.14% |   72.04% |  92.88% |  81.14% |    79.99% |     91.62%
R5: ThreeKind    |  87.03% |  85.21% |    9.18% |  83.33% |  16.54% |    24.28% |     83.66%
R6: CarMajor     |  89.49% |  93.18% |   21.67% |  97.12% |  35.44% |    32.94% |     97.12%
R7: EmptySeat    |  91.23% |  87.69% |   41.90% |  83.62% |  55.83% |    71.55% |     86.16%
R8: SingleMode   |  89.23% |  89.73% |   62.37% |  90.48% |  73.84% |    26.05% |     91.71%
R9: PersTrans    |  91.80% |  90.58% |   58.78% |  89.00% |  70.80% |    67.17% |     87.27%
R10: SurfTrip    |  92.66% |  92.72% |   26.47% |  92.78% |  41.19% |    60.05% |     92.78%
--------------------------------------------------------------------------------
preprocessings_0.3/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.4 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: False
Final Test  F1-Score: 49.22%
Final Test Geometric Mean Balanced Accuracy: 88.89%
Final Test Mean Hard Negatives Accuracy: 44.05%
Final Test Mean Rule Components Accuracy: 89.39%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.00% |  92.46% |   22.15% |  91.89% |  35.70% |    58.97% |     89.58%
R2: DoubleSrv    |  88.83% |  87.19% |   28.52% |  85.38% |  42.75% |    35.14% |     89.52%
R3: HerdAlone    |  96.66% |  97.07% |   50.86% |  97.52% |  66.86% |    49.34% |     97.92%
R4: DogOrCar     |  92.54% |  90.13% |   77.57% |  86.20% |  81.66% |    47.35% |     87.70%
R5: ThreeKind    |  86.74% |  87.80% |    9.49% |  88.89% |  17.14% |    27.80% |     89.10%
R6: CarMajor     |  92.77% |  91.61% |   27.89% |  90.38% |  42.63% |    45.94% |     90.38%
R7: EmptySeat    |  88.29% |  87.72% |   34.71% |  87.07% |  49.63% |    69.78% |     90.30%
R8: SingleMode   |  77.54% |  80.33% |   41.69% |  84.52% |  55.84% |     0.51% |     88.29%
R9: PersTrans    |  85.60% |  82.17% |   42.16% |  77.75% |  54.68% |    44.18% |     77.32%
R10: SurfTrip    |  93.71% |  93.76% |   29.84% |  93.81% |  45.27% |    61.52% |     93.81%
--------------------------------------------------------------------------------
preprocessings_0.4/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.4 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: True
Final Test  F1-Score: 55.09%
Final Test Geometric Mean Balanced Accuracy: 90.89%
Final Test Mean Hard Negatives Accuracy: 54.72%
Final Test Mean Rule Components Accuracy: 90.27%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  96.09% |  92.05% |   33.68% |  87.84% |  48.69% |    77.62% |     86.62%
R2: DoubleSrv    |  92.51% |  86.36% |   37.47% |  79.53% |  50.94% |    50.92% |     85.13%
R3: HerdAlone    |  96.54% |  97.41% |   50.00% |  98.35% |  66.30% |    49.58% |     98.61%
R4: DogOrCar     |  92.71% |  92.49% |   75.46% |  92.14% |  82.97% |    85.95% |     91.35%
R5: ThreeKind    |  87.17% |  86.19% |    9.45% |  85.19% |  17.01% |    25.97% |     85.66%
R6: CarMajor     |  89.86% |  92.91% |   22.17% |  96.15% |  36.04% |    32.75% |     96.15%
R7: EmptySeat    |  91.17% |  87.66% |   41.72% |  83.62% |  55.67% |    74.77% |     87.83%
R8: SingleMode   |  90.31% |  89.84% |   65.58% |  89.12% |  75.56% |    29.05% |     90.12%
R9: PersTrans    |  92.77% |  90.90% |   62.45% |  88.49% |  73.23% |    68.10% |     87.44%
R10: SurfTrip    |  93.51% |  93.66% |   29.17% |  93.81% |  44.50% |    52.47% |     93.81%
--------------------------------------------------------------------------------
preprocessings_0.4/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.5 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: False
Final Test  F1-Score: 49.34%
Final Test Geometric Mean Balanced Accuracy: 89.13%
Final Test Mean Hard Negatives Accuracy: 43.76%
Final Test Mean Rule Components Accuracy: 89.80%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.11% |  93.33% |   20.47% |  94.59% |  33.65% |    54.68% |     92.87%
R2: DoubleSrv    |  89.26% |  88.81% |   29.78% |  88.30% |  44.54% |    35.59% |     91.82%
R3: HerdAlone    |  97.03% |  97.27% |   53.88% |  97.52% |  69.41% |    54.36% |     97.92%
R4: DogOrCar     |  92.66% |  89.30% |   79.24% |  83.83% |  81.47% |    50.32% |     85.93%
R5: ThreeKind    |  88.03% |  87.54% |   10.24% |  87.04% |  18.32% |    31.34% |     87.10%
R6: CarMajor     |  92.74% |  91.13% |   27.68% |  89.42% |  42.27% |    43.17% |     89.42%
R7: EmptySeat    |  88.54% |  89.46% |   35.65% |  90.52% |  51.16% |    69.78% |     93.47%
R8: SingleMode   |  76.80% |  80.22% |   40.88% |  85.37% |  55.29% |     1.18% |     89.16%
R9: PersTrans    |  85.40% |  82.17% |   41.78% |  78.01% |  54.42% |    44.53% |     76.50%
R10: SurfTrip    |  93.06% |  93.42% |   27.74% |  93.81% |  42.82% |    52.61% |     93.81%
--------------------------------------------------------------------------------
preprocessings_0.5/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.5 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: True
Final Test  F1-Score: 56.42%
Final Test Geometric Mean Balanced Accuracy: 91.22%
Final Test Mean Hard Negatives Accuracy: 57.97%
Final Test Mean Rule Components Accuracy: 89.99%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  96.23% |  92.12% |   34.57% |  87.84% |  49.62% |    77.68% |     87.12%
R2: DoubleSrv    |  93.83% |  87.88% |   43.03% |  81.29% |  56.28% |    55.55% |     85.21%
R3: HerdAlone    |  97.06% |  97.28% |   54.13% |  97.52% |  69.62% |    53.08% |     97.92%
R4: DogOrCar     |  93.31% |  92.36% |   78.06% |  90.80% |  83.95% |    86.48% |     90.26%
R5: ThreeKind    |  87.46% |  89.07% |   10.14% |  90.74% |  18.25% |    26.61% |     90.83%
R6: CarMajor     |  89.66% |  92.34% |   21.71% |  95.19% |  35.36% |    32.47% |     95.19%
R7: EmptySeat    |  91.40% |  89.19% |   42.68% |  86.64% |  57.18% |    77.99% |     89.33%
R8: SingleMode   |  91.26% |  88.77% |   69.64% |  85.03% |  76.57% |    44.37% |     84.92%
R9: PersTrans    |  93.34% |  90.10% |   65.37% |  85.93% |  74.25% |    73.56% |     85.36%
R10: SurfTrip    |  93.14% |  93.47% |   28.00% |  93.81% |  43.13% |    51.93% |     93.81%
--------------------------------------------------------------------------------
preprocessings_0.5/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.6 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: False
Final Test  F1-Score: 50.97%
Final Test Geometric Mean Balanced Accuracy: 88.82%
Final Test Mean Hard Negatives Accuracy: 45.47%
Final Test Mean Rule Components Accuracy: 88.56%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.43% |  94.15% |   21.32% |  95.95% |  34.89% |    54.21% |     94.32%
R2: DoubleSrv    |  90.43% |  88.03% |   32.02% |  85.38% |  46.57% |    39.08% |     88.96%
R3: HerdAlone    |  98.80% |  97.78% |   75.48% |  96.69% |  84.78% |    59.46% |     97.22%
R4: DogOrCar     |  92.49% |  88.57% |   79.48% |  82.20% |  80.82% |    50.41% |     83.98%
R5: ThreeKind    |  88.09% |  86.66% |   10.11% |  85.19% |  18.07% |    30.15% |     85.38%
R6: CarMajor     |  92.40% |  90.96% |   26.72% |  89.42% |  41.15% |    39.68% |     89.42%
R7: EmptySeat    |  88.31% |  88.14% |   34.87% |  87.93% |  49.94% |    73.29% |     91.18%
R8: SingleMode   |  78.26% |  80.21% |   42.48% |  83.16% |  56.24% |     1.40% |     86.71%
R9: PersTrans    |  86.63% |  81.52% |   44.19% |  74.94% |  55.60% |    47.92% |     73.61%
R10: SurfTrip    |  92.63% |  93.71% |   26.67% |  94.85% |  41.63% |    59.12% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.6/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.6 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: True
Final Test  F1-Score: 56.74%
Final Test Geometric Mean Balanced Accuracy: 90.79%
Final Test Mean Hard Negatives Accuracy: 60.73%
Final Test Mean Rule Components Accuracy: 88.87%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  94.57% |  91.28% |   26.42% |  87.84% |  40.62% |    70.63% |     86.62%
R2: DoubleSrv    |  93.94% |  85.44% |   43.19% |  76.02% |  55.08% |    57.39% |     80.60%
R3: HerdAlone    |  98.74% |  97.76% |   74.52% |  96.69% |  84.17% |    59.46% |     97.22%
R4: DogOrCar     |  93.54% |  91.60% |   80.11% |  88.43% |  84.06% |    84.29% |     87.83%
R5: ThreeKind    |  87.83% |  88.35% |   10.26% |  88.89% |  18.39% |    29.28% |     89.10%
R6: CarMajor     |  89.63% |  93.72% |   22.03% |  98.08% |  35.98% |    34.73% |     98.08%
R7: EmptySeat    |  90.71% |  89.02% |   40.64% |  87.07% |  55.42% |    79.02% |     90.30%
R8: SingleMode   |  92.37% |  88.76% |   74.36% |  83.33% |  78.59% |    58.96% |     82.90%
R9: PersTrans    |  93.54% |  88.99% |   67.01% |  83.12% |  74.20% |    75.27% |     81.16%
R10: SurfTrip    |  92.40% |  93.59% |   26.06% |  94.85% |  40.89% |    58.31% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.6/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.7 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: False
Final Test  F1-Score: 50.38%
Final Test Geometric Mean Balanced Accuracy: 88.68%
Final Test Mean Hard Negatives Accuracy: 43.93%
Final Test Mean Rule Components Accuracy: 88.74%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.37% |  92.95% |   19.02% |  94.59% |  31.67% |    46.75% |     92.48%
R2: DoubleSrv    |  90.00% |  87.25% |   30.84% |  84.21% |  45.14% |    38.00% |     88.37%
R3: HerdAlone    |  98.86% |  97.42% |   76.82% |  95.87% |  85.29% |    57.95% |     96.43%
R4: DogOrCar     |  92.91% |  90.25% |   79.10% |  85.91% |  82.36% |    50.23% |     85.74%
R5: ThreeKind    |  88.57% |  85.08% |   10.14% |  81.48% |  18.03% |    32.41% |     81.93%
R6: CarMajor     |  92.29% |  91.83% |   26.69% |  91.35% |  41.30% |    40.83% |     91.35%
R7: EmptySeat    |  87.66% |  87.18% |   33.39% |  86.64% |  48.20% |    75.59% |     90.39%
R8: SingleMode   |  79.51% |  80.43% |   44.09% |  81.80% |  57.30% |     2.58% |     86.10%
R9: PersTrans    |  85.40% |  82.39% |   41.83% |  78.52% |  54.58% |    44.44% |     79.76%
R10: SurfTrip    |  92.09% |  93.43% |   25.27% |  94.85% |  39.91% |    50.55% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.7/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.7 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: True
Final Test  F1-Score: 55.37%
Final Test Geometric Mean Balanced Accuracy: 89.86%
Final Test Mean Hard Negatives Accuracy: 60.22%
Final Test Mean Rule Components Accuracy: 87.13%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.49% |  90.72% |   22.89% |  87.84% |  36.31% |    64.02% |     87.12%
R2: DoubleSrv    |  93.14% |  85.02% |   39.51% |  76.02% |  52.00% |    54.49% |     80.05%
R3: HerdAlone    |  98.83% |  97.40% |   76.32% |  95.87% |  84.98% |    57.95% |     96.43%
R4: DogOrCar     |  93.51% |  90.90% |   81.00% |  86.65% |  83.73% |    84.49% |     86.01%
R5: ThreeKind    |  88.11% |  85.76% |    9.96% |  83.33% |  17.79% |    28.60% |     83.66%
R6: CarMajor     |  89.03% |  92.95% |   20.95% |  97.12% |  34.47% |    34.76% |     97.12%
R7: EmptySeat    |  90.46% |  87.68% |   39.68% |  84.48% |  53.99% |    84.68% |     88.80%
R8: SingleMode   |  92.03% |  87.81% |   73.81% |  81.46% |  77.45% |    56.76% |     80.31%
R9: PersTrans    |  93.31% |  87.63% |   66.67% |  80.31% |  72.85% |    77.76% |     76.96%
R10: SurfTrip    |  92.14% |  93.46% |   25.41% |  94.85% |  40.09% |    58.74% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.7/od_train_category_counts.pt
Used Rule Components: True
```

---

## Threshold: 0.8 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: False
Final Test  F1-Score: 49.12%
Final Test Geometric Mean Balanced Accuracy: 88.17%
Final Test Mean Hard Negatives Accuracy: 42.97%
Final Test Mean Rule Components Accuracy: 88.23%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.06% |  92.79% |   18.47% |  94.59% |  30.91% |    45.91% |     92.42%
R2: DoubleSrv    |  89.14% |  86.53% |   28.89% |  83.63% |  42.94% |    35.48% |     89.44%
R3: HerdAlone    |  98.91% |  97.45% |   77.85% |  95.87% |  85.93% |    60.57% |     96.43%
R4: DogOrCar     |  93.14% |  89.43% |   81.45% |  83.38% |  82.40% |    50.67% |     82.78%
R5: ThreeKind    |  87.26% |  85.33% |    9.34% |  83.33% |  16.79% |    30.44% |     83.66%
R6: CarMajor     |  91.46% |  89.07% |   24.00% |  86.54% |  37.58% |    41.79% |     86.54%
R7: EmptySeat    |  86.91% |  86.39% |   31.89% |  85.78% |  46.50% |    80.95% |     89.86%
R8: SingleMode   |  78.57% |  80.06% |   42.83% |  82.31% |  56.34% |     1.61% |     86.60%
R9: PersTrans    |  86.46% |  82.54% |   43.98% |  77.49% |  56.11% |    42.20% |     77.66%
R10: SurfTrip    |  90.31% |  93.52% |   21.86% |  96.91% |  35.67% |    40.07% |     96.91%
--------------------------------------------------------------------------------
preprocessings_0.8/od_train_category_counts.pt
Used Rule Components: False
```

---

## Threshold: 0.8 | Use Rule Components: True

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: True
Final Test  F1-Score: 53.36%
Final Test Geometric Mean Balanced Accuracy: 89.18%
Final Test Mean Hard Negatives Accuracy: 59.84%
Final Test Mean Rule Components Accuracy: 86.47%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.03% |  91.15% |   21.85% |  89.19% |  35.11% |    58.89% |     87.68%
R2: DoubleSrv    |  91.06% |  84.20% |   32.43% |  76.61% |  45.57% |    51.78% |     80.34%
R3: HerdAlone    |  98.89% |  97.43% |   77.33% |  95.87% |  85.61% |    59.29% |     96.43%
R4: DogOrCar     |  93.60% |  89.60% |   83.58% |  83.09% |  83.33% |    79.74% |     82.59%
R5: ThreeKind    |  86.54% |  84.96% |    8.88% |  83.33% |  16.04% |    30.27% |     83.66%
R6: CarMajor     |  88.80% |  91.90% |   20.37% |  95.19% |  33.56% |    34.15% |     95.19%
R7: EmptySeat    |  89.06% |  87.13% |   36.15% |  84.91% |  50.71% |    85.94% |     89.07%
R8: SingleMode   |  92.29% |  86.81% |   76.24% |  78.57% |  77.39% |    69.02% |     77.33%
R9: PersTrans    |  93.09% |  86.16% |   66.37% |  77.24% |  71.39% |    80.62% |     75.54%
R10: SurfTrip    |  89.97% |  93.34% |   21.27% |  96.91% |  34.88% |    48.68% |     96.91%
--------------------------------------------------------------------------------
preprocessings_0.8/od_train_category_counts.pt
Used Rule Components: True
```

---

