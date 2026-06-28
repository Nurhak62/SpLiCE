# Mask-R-CNN CBM Predictor Results Across Thresholds

This file contains the detailed evaluation report for all configurations across thresholds 0.2 to 0.8 (100 epochs each).

## High-Level Sweep Summary

### 1. Downstream CBM Predictor Performance (Without Rule Components - Use Rule Components: False)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 47.04% | 88.33% | 41.85% | 88.95% |
| **0.3** | 48.01% | 88.71% | 42.70% | 89.46% |
| **0.4** | 49.06% | 88.71% | 43.89% | 89.10% |
| **0.5** | 49.70% | 89.13% | 43.87% | 89.70% |
| **0.6** | **51.03%** | 88.79% | **45.82%** | 88.61% |
| **0.7** | 50.47% | 88.52% | 43.92% | 87.85% |
| **0.8** | 49.04% | 88.09% | 42.71% | 87.97% |

### 2. Downstream CBM Predictor Performance (With Rule Components - Use Rule Components: True)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 55.59% | 90.82% | 53.40% | 90.31% |
| **0.3** | 57.49% | 90.90% | 57.37% | 89.92% |
| **0.4** | 58.85% | 90.77% | 60.03% | 89.32% |
| **0.5** | **59.47%** | **91.02%** | 62.26% | 88.77% |
| **0.6** | 58.77% | 90.36% | 63.88% | 87.46% |
| **0.7** | 56.61% | 89.64% | **64.79%** | 86.49% |
| **0.8** | 54.22% | 89.02% | 62.41% | 85.81% |


### 2. Bottleneck Concept Accuracy (23 Rule Components)

| Threshold | Mean Component Balanced Accuracy (Test Split) | Mean Component F1-Score (Test Split) |
| :---: | :---: | :---: |
| **0.2** | 83.22% | 56.93% |
| **0.3** | 84.56% | 62.56% |
| **0.4** | 85.34% | 63.81% |
| **0.5** | **85.83%** | **63.95%** |
| **0.6** | 85.64% | 61.27% |
| **0.7** | 84.69% | 56.76% |
| **0.8** | 82.80% | 49.33% |

---


## Threshold: 0.2 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: False
Final Test  F1-Score: 47.04%
Final Test Geometric Mean Balanced Accuracy: 88.33%
Final Test Mean Hard Negatives Accuracy: 41.85%
Final Test Mean Rule Components Accuracy: 88.95%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.49% |  93.52% |   21.28% |  94.59% |  34.74% |    55.87% |     91.98%
R2: DoubleSrv    |  88.17% |  86.29% |   27.12% |  84.21% |  41.03% |    35.44% |     88.92%
R3: HerdAlone    |  95.51% |  96.88% |   43.43% |  98.35% |  60.25% |    49.73% |     98.61%
R4: DogOrCar     |  91.54% |  88.49% |   75.27% |  83.53% |  79.18% |    47.04% |     84.63%
R5: ThreeKind    |  85.69% |  87.26% |    8.84% |  88.89% |  16.08% |    23.85% |     89.10%
R6: CarMajor     |  92.66% |  89.23% |   26.89% |  85.58% |  40.92% |    48.73% |     85.58%
R7: EmptySeat    |  86.31% |  87.27% |   31.20% |  88.36% |  46.12% |    62.38% |     91.09%
R8: SingleMode   |  76.31% |  79.39% |   40.20% |  84.01% |  54.38% |     0.93% |     86.86%
R9: PersTrans    |  85.31% |  82.01% |   41.59% |  77.75% |  54.19% |    43.67% |     76.83%
R10: SurfTrip    |  93.11% |  94.46% |   28.18% |  95.88% |  43.56% |    60.82% |     95.88%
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
Final Test  F1-Score: 55.59%
Final Test Geometric Mean Balanced Accuracy: 90.82%
Final Test Mean Hard Negatives Accuracy: 53.40%
Final Test Mean Rule Components Accuracy: 90.31%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  96.34% |  93.50% |   35.64% |  90.54% |  51.15% |    79.82% |     89.52%
R2: DoubleSrv    |  90.26% |  88.50% |   31.76% |  86.55% |  46.47% |    44.04% |     85.15%
R3: HerdAlone    |  98.94% |  96.27% |   79.58% |  93.39% |  85.93% |    78.54% |     93.58%
R4: DogOrCar     |  89.66% |  90.49% |   66.85% |  91.84% |  77.38% |    73.62% |     90.28%
R5: ThreeKind    |  85.43% |  86.22% |    8.55% |  87.04% |  15.56% |    21.86% |     87.38%
R6: CarMajor     |  91.83% |  92.53% |   25.80% |  93.27% |  40.42% |    41.18% |     93.27%
R7: EmptySeat    |  89.97% |  88.22% |   38.54% |  86.21% |  53.26% |    63.89% |     89.15%
R8: SingleMode   |  86.97% |  88.17% |   57.13% |  89.97% |  69.88% |    14.94% |     90.52%
R9: PersTrans    |  89.06% |  89.48% |   50.57% |  90.03% |  64.77% |    55.80% |     88.40%
R10: SurfTrip    |  94.91% |  95.38% |   34.83% |  95.88% |  51.10% |    60.35% |     95.88%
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
Final Test  F1-Score: 48.01%
Final Test Geometric Mean Balanced Accuracy: 88.71%
Final Test Mean Hard Negatives Accuracy: 42.70%
Final Test Mean Rule Components Accuracy: 89.46%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.29% |  94.08% |   21.01% |  95.95% |  34.47% |    55.25% |     94.32%
R2: DoubleSrv    |  88.80% |  86.62% |   28.29% |  84.21% |  42.35% |    36.12% |     87.55%
R3: HerdAlone    |  96.17% |  96.42% |   47.37% |  96.69% |  63.59% |    48.23% |     97.22%
R4: DogOrCar     |  91.77% |  89.88% |   74.62% |  86.80% |  80.25% |    46.79% |     88.30%
R5: ThreeKind    |  86.31% |  85.76% |    8.90% |  85.19% |  16.11% |    25.85% |     85.38%
R6: CarMajor     |  92.09% |  92.19% |   26.30% |  92.31% |  40.94% |    40.81% |     92.31%
R7: EmptySeat    |  87.49% |  87.29% |   33.11% |  87.07% |  47.98% |    66.82% |     90.30%
R8: SingleMode   |  78.29% |  80.57% |   42.59% |  84.01% |  56.52% |     0.46% |     87.77%
R9: PersTrans    |  85.31% |  82.57% |   41.70% |  79.03% |  54.59% |    44.56% |     78.61%
R10: SurfTrip    |  93.26% |  93.03% |   28.21% |  92.78% |  43.27% |    62.07% |     92.78%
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
Final Test  F1-Score: 57.49%
Final Test Geometric Mean Balanced Accuracy: 90.90%
Final Test Mean Hard Negatives Accuracy: 57.37%
Final Test Mean Rule Components Accuracy: 89.92%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  96.14% |  93.40% |   34.36% |  90.54% |  49.81% |    78.27% |     89.52%
R2: DoubleSrv    |  92.14% |  88.10% |   36.67% |  83.63% |  50.98% |    48.85% |     87.21%
R3: HerdAlone    |  98.97% |  95.08% |   81.48% |  90.91% |  85.94% |    79.65% |     91.50%
R4: DogOrCar     |  91.77% |  92.36% |   72.13% |  93.32% |  81.37% |    77.38% |     91.91%
R5: ThreeKind    |  87.11% |  84.34% |    9.07% |  81.48% |  16.33% |    29.33% |     81.93%
R6: CarMajor     |  91.77% |  92.96% |   25.79% |  94.23% |  40.50% |    45.64% |     94.23%
R7: EmptySeat    |  91.11% |  87.63% |   41.54% |  83.62% |  55.51% |    71.84% |     86.16%
R8: SingleMode   |  88.97% |  90.05% |   61.53% |  91.67% |  73.63% |    23.29% |     92.98%
R9: PersTrans    |  90.51% |  90.64% |   54.53% |  90.79% |  68.14% |    59.08% |     88.88%
R10: SurfTrip    |  95.29% |  95.07% |   36.51% |  94.85% |  52.72% |    60.40% |     94.85%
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
Final Test  F1-Score: 49.06%
Final Test Geometric Mean Balanced Accuracy: 88.71%
Final Test Mean Hard Negatives Accuracy: 43.89%
Final Test Mean Rule Components Accuracy: 89.10%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.43% |  91.35% |   22.92% |  89.19% |  36.46% |    60.55% |     86.74%
R2: DoubleSrv    |  88.46% |  88.11% |   28.14% |  87.72% |  42.61% |    35.22% |     92.08%
R3: HerdAlone    |  96.66% |  97.07% |   50.86% |  97.52% |  66.86% |    49.34% |     97.92%
R4: DogOrCar     |  92.57% |  89.98% |   77.90% |  85.76% |  81.64% |    47.42% |     87.62%
R5: ThreeKind    |  87.71% |  86.47% |    9.83% |  85.19% |  17.62% |    29.25% |     85.66%
R6: CarMajor     |  92.14% |  92.22% |   26.45% |  92.31% |  41.11% |    41.64% |     92.31%
R7: EmptySeat    |  88.14% |  87.64% |   34.41% |  87.07% |  49.33% |    69.63% |     90.30%
R8: SingleMode   |  77.57% |  79.46% |   41.55% |  82.31% |  55.22% |     0.97% |     87.11%
R9: PersTrans    |  85.40% |  82.50% |   41.85% |  78.77% |  54.66% |    44.02% |     77.47%
R10: SurfTrip    |  93.66% |  93.73% |   29.64% |  93.81% |  45.05% |    60.91% |     93.81%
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
Final Test  F1-Score: 58.85%
Final Test Geometric Mean Balanced Accuracy: 90.77%
Final Test Mean Hard Negatives Accuracy: 60.03%
Final Test Mean Rule Components Accuracy: 89.32%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  96.23% |  92.12% |   34.57% |  87.84% |  49.62% |    78.51% |     87.12%
R2: DoubleSrv    |  92.89% |  85.72% |   38.66% |  77.78% |  51.65% |    52.23% |     83.68%
R3: HerdAlone    |  99.11% |  94.76% |   85.16% |  90.08% |  87.55% |    82.05% |     90.61%
R4: DogOrCar     |  92.69% |  92.42% |   75.43% |  91.99% |  82.89% |    85.95% |     91.25%
R5: ThreeKind    |  88.54% |  85.98% |   10.30% |  83.33% |  18.33% |    33.38% |     83.66%
R6: CarMajor     |  90.74% |  93.83% |   23.93% |  97.12% |  38.40% |    38.73% |     97.12%
R7: EmptySeat    |  91.09% |  87.62% |   41.45% |  83.62% |  55.43% |    73.95% |     87.83%
R8: SingleMode   |  90.20% |  89.97% |   65.14% |  89.63% |  75.45% |    26.68% |     90.57%
R9: PersTrans    |  92.60% |  90.92% |   61.74% |  88.75% |  72.82% |    67.72% |     87.60%
R10: SurfTrip    |  95.97% |  94.92% |   40.27% |  93.81% |  56.35% |    61.05% |     93.81%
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
Final Test  F1-Score: 49.70%
Final Test Geometric Mean Balanced Accuracy: 89.13%
Final Test Mean Hard Negatives Accuracy: 43.87%
Final Test Mean Rule Components Accuracy: 89.70%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.03% |  93.79% |   22.58% |  94.59% |  36.46% |    58.19% |     92.87%
R2: DoubleSrv    |  90.11% |  88.15% |   31.34% |  85.96% |  45.94% |    37.35% |     89.26%
R3: HerdAlone    |  97.11% |  97.31% |   54.63% |  97.52% |  70.03% |    54.36% |     97.92%
R4: DogOrCar     |  92.46% |  89.17% |   78.47% |  83.83% |  81.06% |    50.19% |     85.93%
R5: ThreeKind    |  87.00% |  87.93% |    9.66% |  88.89% |  17.42% |    27.99% |     88.83%
R6: CarMajor     |  92.71% |  91.12% |   27.60% |  89.42% |  42.18% |    42.86% |     89.42%
R7: EmptySeat    |  88.63% |  89.31% |   35.79% |  90.09% |  51.23% |    69.78% |     93.21%
R8: SingleMode   |  76.66% |  79.73% |   40.62% |  84.35% |  54.84% |     0.97% |     88.48%
R9: PersTrans    |  85.46% |  82.76% |   42.01% |  79.28% |  54.92% |    44.40% |     77.30%
R10: SurfTrip    |  93.09% |  93.44% |   27.83% |  93.81% |  42.92% |    52.61% |     93.81%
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
Final Test  F1-Score: 59.47%
Final Test Geometric Mean Balanced Accuracy: 91.02%
Final Test Mean Hard Negatives Accuracy: 62.26%
Final Test Mean Rule Components Accuracy: 88.77%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.74% |  93.20% |   32.06% |  90.54% |  47.35% |    74.94% |     89.02%
R2: DoubleSrv    |  93.46% |  87.68% |   41.37% |  81.29% |  54.83% |    52.89% |     84.65%
R3: HerdAlone    |  99.14% |  94.77% |   85.83% |  90.08% |  87.90% |    84.61% |     90.99%
R4: DogOrCar     |  93.34% |  92.32% |   78.23% |  90.65% |  83.99% |    86.52% |     90.16%
R5: ThreeKind    |  89.83% |  86.63% |   11.48% |  83.33% |  20.18% |    35.56% |     83.93%
R6: CarMajor     |  90.20% |  92.15% |   22.53% |  94.23% |  36.36% |    36.00% |     94.23%
R7: EmptySeat    |  91.29% |  89.53% |   42.38% |  87.50% |  57.10% |    76.99% |     89.86%
R8: SingleMode   |  91.46% |  88.69% |   70.50% |  84.52% |  76.88% |    47.76% |     84.44%
R9: PersTrans    |  93.54% |  90.33% |   66.21% |  86.19% |  74.89% |    74.61% |     85.52%
R10: SurfTrip    |  95.74% |  95.31% |   38.98% |  94.85% |  55.26% |    52.70% |     94.85%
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
Final Test  F1-Score: 51.03%
Final Test Geometric Mean Balanced Accuracy: 88.79%
Final Test Mean Hard Negatives Accuracy: 45.82%
Final Test Mean Rule Components Accuracy: 88.61%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.77% |  93.00% |   21.77% |  93.24% |  35.29% |    56.61% |     91.92%
R2: DoubleSrv    |  90.29% |  87.96% |   31.67% |  85.38% |  46.20% |    38.64% |     88.96%
R3: HerdAlone    |  98.80% |  97.78% |   75.48% |  96.69% |  84.78% |    59.46% |     97.22%
R4: DogOrCar     |  92.54% |  88.89% |   79.29% |  82.94% |  81.07% |    50.35% |     84.47%
R5: ThreeKind    |  88.06% |  86.64% |   10.09% |  85.19% |  18.04% |    30.24% |     85.38%
R6: CarMajor     |  92.51% |  90.08% |   26.76% |  87.50% |  40.99% |    42.64% |     87.50%
R7: EmptySeat    |  88.97% |  88.29% |   36.25% |  87.50% |  51.26% |    74.00% |     90.92%
R8: SingleMode   |  79.46% |  80.33% |   44.00% |  81.63% |  57.18% |     1.35% |     85.84%
R9: PersTrans    |  85.63% |  82.30% |   42.24% |  78.01% |  54.81% |    46.44% |     77.97%
R10: SurfTrip    |  92.26% |  94.02% |   25.83% |  95.88% |  40.70% |    58.44% |     95.88%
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
Final Test  F1-Score: 58.77%
Final Test Geometric Mean Balanced Accuracy: 90.36%
Final Test Mean Hard Negatives Accuracy: 63.88%
Final Test Mean Rule Components Accuracy: 87.46%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  94.51% |  90.59% |   26.02% |  86.49% |  40.00% |    70.25% |     85.17%
R2: DoubleSrv    |  94.09% |  86.07% |   44.00% |  77.19% |  56.05% |    55.83% |     81.20%
R3: HerdAlone    |  99.26% |  95.23% |   88.00% |  90.91% |  89.43% |    87.01% |     92.06%
R4: DogOrCar     |  93.54% |  91.60% |   80.11% |  88.43% |  84.06% |    84.29% |     87.83%
R5: ThreeKind    |  88.80% |  86.11% |   10.51% |  83.33% |  18.67% |    32.80% |     83.66%
R6: CarMajor     |  90.49% |  93.23% |   23.31% |  96.15% |  37.52% |    39.09% |     96.15%
R7: EmptySeat    |  91.00% |  89.17% |   41.48% |  87.07% |  56.19% |    80.28% |     90.30%
R8: SingleMode   |  92.03% |  88.42% |   73.16% |  82.99% |  77.77% |    55.39% |     82.76%
R9: PersTrans    |  93.46% |  88.94% |   66.60% |  83.12% |  73.95% |    74.05% |     81.65%
R10: SurfTrip    |  95.57% |  94.72% |   37.92% |  93.81% |  54.01% |    59.84% |     93.81%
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
Final Test  F1-Score: 50.47%
Final Test Geometric Mean Balanced Accuracy: 88.52%
Final Test Mean Hard Negatives Accuracy: 43.92%
Final Test Mean Rule Components Accuracy: 87.85%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.23% |  92.88% |   18.77% |  94.59% |  31.32% |    45.75% |     92.48%
R2: DoubleSrv    |  89.74% |  87.40% |   30.33% |  84.80% |  44.68% |    36.91% |     88.66%
R3: HerdAlone    |  98.83% |  97.40% |   76.32% |  95.87% |  84.98% |    57.95% |     96.43%
R4: DogOrCar     |  92.94% |  90.32% |   79.13% |  86.05% |  82.44% |    50.23% |     85.84%
R5: ThreeKind    |  88.14% |  84.86% |    9.80% |  81.48% |  17.50% |    32.39% |     81.93%
R6: CarMajor     |  92.29% |  91.83% |   26.69% |  91.35% |  41.30% |    40.52% |     91.35%
R7: EmptySeat    |  87.97% |  86.75% |   33.85% |  85.34% |  48.47% |    75.73% |     88.36%
R8: SingleMode   |  81.09% |  80.35% |   46.32% |  79.25% |  58.47% |     2.58% |     83.53%
R9: PersTrans    |  86.57% |  81.49% |   44.06% |  74.94% |  55.49% |    46.58% |     75.08%
R10: SurfTrip    |  92.11% |  93.44% |   25.34% |  94.85% |  40.00% |    50.57% |     94.85%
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
Final Test  F1-Score: 56.61%
Final Test Geometric Mean Balanced Accuracy: 89.64%
Final Test Mean Hard Negatives Accuracy: 64.79%
Final Test Mean Rule Components Accuracy: 86.49%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.23% |  90.59% |   22.18% |  87.84% |  35.42% |    62.44% |     87.12%
R2: DoubleSrv    |  93.37% |  85.42% |   40.56% |  76.61% |  53.04% |    54.83% |     80.34%
R3: HerdAlone    |  99.37% |  94.89% |   91.60% |  90.08% |  90.83% |    92.34% |     90.99%
R4: DogOrCar     |  93.51% |  90.90% |   81.00% |  86.65% |  83.73% |    84.49% |     86.01%
R5: ThreeKind    |  86.91% |  85.15% |    9.11% |  83.33% |  16.42% |    32.13% |     83.66%
R6: CarMajor     |  88.69% |  92.31% |   20.33% |  96.15% |  33.56% |    34.39% |     96.15%
R7: EmptySeat    |  90.00% |  87.44% |   38.43% |  84.48% |  52.83% |    84.94% |     88.80%
R8: SingleMode   |  92.57% |  88.07% |   76.11% |  81.29% |  78.62% |    64.55% |     80.24%
R9: PersTrans    |  93.71% |  87.74% |   68.79% |  80.05% |  74.00% |    78.42% |     76.80%
R10: SurfTrip    |  94.23% |  94.53% |   31.83% |  94.85% |  47.67% |    59.35% |     94.85%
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
Final Test  F1-Score: 49.04%
Final Test Geometric Mean Balanced Accuracy: 88.09%
Final Test Mean Hard Negatives Accuracy: 42.71%
Final Test Mean Rule Components Accuracy: 87.97%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  90.51% |  92.51% |   17.59% |  94.59% |  29.66% |    44.36% |     92.42%
R2: DoubleSrv    |  89.54% |  86.74% |   29.73% |  83.63% |  43.87% |    36.60% |     89.44%
R3: HerdAlone    |  98.91% |  97.45% |   77.85% |  95.87% |  85.93% |    60.57% |     96.43%
R4: DogOrCar     |  93.23% |  89.42% |   81.90% |  83.23% |  82.56% |    50.74% |     82.68%
R5: ThreeKind    |  86.77% |  85.08% |    9.02% |  83.33% |  16.27% |    29.70% |     83.66%
R6: CarMajor     |  91.29% |  88.98% |   23.62% |  86.54% |  37.11% |    39.66% |     86.54%
R7: EmptySeat    |  87.26% |  86.37% |   32.46% |  85.34% |  47.03% |    81.36% |     89.59%
R8: SingleMode   |  80.06% |  80.14% |   44.78% |  80.27% |  57.49% |     2.07% |     84.73%
R9: PersTrans    |  86.43% |  82.30% |   43.88% |  76.98% |  55.90% |    42.21% |     77.34%
R10: SurfTrip    |  89.86% |  93.28% |   21.08% |  96.91% |  34.62% |    39.86% |     96.91%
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
Final Test  F1-Score: 54.22%
Final Test Geometric Mean Balanced Accuracy: 89.02%
Final Test Mean Hard Negatives Accuracy: 62.41%
Final Test Mean Rule Components Accuracy: 85.81%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.00% |  92.10% |   18.21% |  93.24% |  30.46% |    47.35% |     91.47%
R2: DoubleSrv    |  92.11% |  84.20% |   35.54% |  75.44% |  48.31% |    53.31% |     79.75%
R3: HerdAlone    |  99.29% |  92.86% |   92.86% |  85.95% |  89.27% |    93.53% |     86.46%
R4: DogOrCar     |  93.69% |  89.65% |   83.96% |  83.09% |  83.52% |    82.41% |     82.59%
R5: ThreeKind    |  87.03% |  85.21% |    9.18% |  83.33% |  16.54% |    30.34% |     83.66%
R6: CarMajor     |  89.31% |  92.16% |   21.15% |  95.19% |  34.62% |    38.01% |     95.19%
R7: EmptySeat    |  88.86% |  87.23% |   35.74% |  85.34% |  50.38% |    85.79% |     89.33%
R8: SingleMode   |  92.60% |  87.07% |   77.55% |  78.74% |  78.14% |    63.97% |     77.39%
R9: PersTrans    |  93.11% |  86.06% |   66.59% |  76.98% |  71.41% |    80.34% |     75.38%
R10: SurfTrip    |  91.80% |  94.28% |   24.87% |  96.91% |  39.58% |    49.08% |     96.91%
--------------------------------------------------------------------------------
preprocessings_0.8/od_train_category_counts.pt
Used Rule Components: True
```

---

