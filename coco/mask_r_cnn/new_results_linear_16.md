# Mask-R-CNN CBM Predictor Results Across Thresholds (Early Stopping: Patience 10)

Model: LINEAR | Components: 16

## High-Level Sweep Summary

### 1. Downstream CBM Predictor Performance (Without Rule Components - Use Rule Components: False)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 47.77% | 88.71% | 42.37% | 89.74% |
| **0.3** | 48.70% | 88.62% | 43.10% | 89.04% |
| **0.4** | 50.45% | 88.90% | 44.53% | 88.80% |
| **0.5** | 50.62% | **89.20%** | 43.21% | 89.21% |
| **0.6** | **51.81%** | 88.96% | **44.75%** | 88.56% |
| **0.7** | 50.90% | 88.85% | 42.97% | 88.96% |
| **0.8** | 49.68% | 88.41% | 42.42% | 88.12% |

### 2. Downstream CBM Predictor Performance (With Rule Components - Use Rule Components: True)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 50.98% | 90.61% | 44.82% | 90.95% |
| **0.3** | 53.46% | 90.85% | 50.06% | 90.45% |
| **0.4** | 55.14% | 91.11% | 51.72% | 90.71% |
| **0.5** | 56.01% | **91.45%** | 53.90% | 90.54% |
| **0.6** | **56.36%** | 90.91% | 54.74% | 89.30% |
| **0.7** | 55.97% | 90.09% | 57.12% | 87.35% |
| **0.8** | 53.94% | 89.58% | **57.88%** | 86.99% |

---

## Threshold: 0.2 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: False
Final Test  F1-Score: 47.77%
Final Test Geometric Mean Balanced Accuracy: 88.71%
Final Test Mean Hard Negatives Accuracy: 42.37%
Final Test Mean Rule Components Accuracy: 89.74%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.86% |  93.71% |   22.15% |  94.59% |  35.90% |    57.83% |     91.98%
R2: DoubleSrv    |  88.83% |  86.08% |   28.17% |  83.04% |  42.07% |    37.44% |     88.33%
R3: HerdAlone    |  95.66% |  96.95% |   44.24% |  98.35% |  61.03% |    49.49% |     98.61%
R4: DogOrCar     |  91.09% |  88.83% |   73.03% |  85.16% |  78.63% |    46.56% |     86.36%
R5: ThreeKind    |  87.54% |  87.29% |    9.87% |  87.04% |  17.74% |    26.19% |     87.38%
R6: CarMajor     |  91.51% |  91.90% |   24.94% |  92.31% |  39.26% |    41.28% |     92.31%
R7: EmptySeat    |  86.57% |  86.80% |   31.46% |  87.07% |  46.22% |    61.27% |     90.65%
R8: SingleMode   |  76.57% |  79.47% |   40.48% |  83.84% |  54.60% |     0.93% |     87.51%
R9: PersTrans    |  85.03% |  82.63% |   41.19% |  79.54% |  54.28% |    42.93% |     78.44%
R10: SurfTrip    |  94.23% |  95.03% |   31.96% |  95.88% |  47.94% |    59.78% |     95.88%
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
Final Test  F1-Score: 50.98%
Final Test Geometric Mean Balanced Accuracy: 90.61%
Final Test Mean Hard Negatives Accuracy: 44.82%
Final Test Mean Rule Components Accuracy: 90.95%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.66% |  93.15% |   31.60% |  90.54% |  46.85% |    74.18% |     89.52%
R2: DoubleSrv    |  90.49% |  87.23% |   31.92% |  83.63% |  46.20% |    44.61% |     83.10%
R3: HerdAlone    |  95.03% |  97.03% |   40.96% |  99.17% |  57.97% |    35.28% |     99.31%
R4: DogOrCar     |  89.57% |  90.89% |   66.35% |  93.03% |  77.46% |    49.90% |     91.49%
R5: ThreeKind    |  85.40% |  86.21% |    8.53% |  87.04% |  15.54% |    24.96% |     87.10%
R6: CarMajor     |  88.91% |  91.96% |   20.54% |  95.19% |  33.79% |    28.99% |     95.19%
R7: EmptySeat    |  89.77% |  88.12% |   38.02% |  86.21% |  52.77% |    65.30% |     89.42%
R8: SingleMode   |  86.57% |  87.93% |   56.28% |  89.97% |  69.24% |    10.82% |     89.76%
R9: PersTrans    |  88.63% |  89.46% |   49.51% |  90.54% |  64.01% |    54.40% |     88.72%
R10: SurfTrip    |  93.74% |  94.78% |   30.19% |  95.88% |  45.93% |    59.76% |     95.88%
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
Final Test  F1-Score: 48.70%
Final Test Geometric Mean Balanced Accuracy: 88.62%
Final Test Mean Hard Negatives Accuracy: 43.10%
Final Test Mean Rule Components Accuracy: 89.04%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.66% |  94.27% |   21.85% |  95.95% |  35.59% |    56.81% |     94.26%
R2: DoubleSrv    |  88.31% |  86.65% |   27.46% |  84.80% |  41.49% |    35.24% |     87.85%
R3: HerdAlone    |  96.17% |  96.42% |   47.37% |  96.69% |  63.59% |    46.95% |     97.22%
R4: DogOrCar     |  92.06% |  89.55% |   76.19% |  85.46% |  80.56% |    47.13% |     87.21%
R5: ThreeKind    |  87.40% |  84.49% |    9.26% |  81.48% |  16.64% |    29.03% |     81.93%
R6: CarMajor     |  92.46% |  92.38% |   27.27% |  92.31% |  42.11% |    43.01% |     92.31%
R7: EmptySeat    |  87.74% |  87.43% |   33.61% |  87.07% |  48.50% |    66.26% |     90.30%
R8: SingleMode   |  77.63% |  80.18% |   41.76% |  84.01% |  55.79% |     0.51% |     88.03%
R9: PersTrans    |  85.97% |  82.82% |   43.02% |  78.77% |  55.65% |    44.95% |     78.45%
R10: SurfTrip    |  94.23% |  93.53% |   31.58% |  92.78% |  47.12% |    61.10% |     92.78%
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
Final Test  F1-Score: 53.46%
Final Test Geometric Mean Balanced Accuracy: 90.85%
Final Test Mean Hard Negatives Accuracy: 50.06%
Final Test Mean Rule Components Accuracy: 90.45%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.09% |  93.52% |   29.06% |  91.89% |  44.16% |    70.65% |     90.47%
R2: DoubleSrv    |  91.89% |  87.97% |   35.84% |  83.63% |  50.18% |    47.78% |     87.21%
R3: HerdAlone    |  96.20% |  97.24% |   47.60% |  98.35% |  64.15% |    48.46% |     98.61%
R4: DogOrCar     |  91.54% |  92.22% |   71.48% |  93.32% |  80.95% |    61.55% |     92.13%
R5: ThreeKind    |  87.11% |  85.25% |    9.24% |  83.33% |  16.64% |    29.77% |     83.66%
R6: CarMajor     |  89.57% |  91.36% |   21.32% |  93.27% |  34.70% |    33.59% |     93.27%
R7: EmptySeat    |  91.43% |  88.20% |   42.61% |  84.48% |  56.65% |    71.84% |     87.04%
R8: SingleMode   |  89.09% |  89.10% |   62.23% |  89.12% |  73.29% |    24.14% |     89.86%
R9: PersTrans    |  90.86% |  90.49% |   55.61% |  90.03% |  68.75% |    60.63% |     88.40%
R10: SurfTrip    |  93.69% |  93.75% |   29.74% |  93.81% |  45.16% |    52.15% |     93.81%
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
Final Test  F1-Score: 50.45%
Final Test Geometric Mean Balanced Accuracy: 88.90%
Final Test Mean Hard Negatives Accuracy: 44.53%
Final Test Mean Rule Components Accuracy: 88.80%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.34% |  93.29% |   23.23% |  93.24% |  37.20% |    59.95% |     90.97%
R2: DoubleSrv    |  89.49% |  87.82% |   29.94% |  85.96% |  44.41% |    38.16% |     89.82%
R3: HerdAlone    |  97.03% |  97.66% |   53.85% |  98.35% |  69.59% |    49.34% |     98.61%
R4: DogOrCar     |  92.51% |  90.00% |   77.61% |  85.91% |  81.55% |    47.36% |     87.50%
R5: ThreeKind    |  87.94% |  84.76% |    9.65% |  81.48% |  17.25% |    30.59% |     81.93%
R6: CarMajor     |  92.60% |  91.99% |   27.54% |  91.35% |  42.32% |    45.04% |     91.35%
R7: EmptySeat    |  88.66% |  87.92% |   35.50% |  87.07% |  50.44% |    69.22% |     90.30%
R8: SingleMode   |  79.66% |  80.99% |   44.36% |  82.99% |  57.82% |     1.18% |     87.39%
R9: PersTrans    |  85.80% |  82.28% |   42.58% |  77.75% |  55.02% |    43.91% |     77.32%
R10: SurfTrip    |  94.63% |  93.73% |   33.21% |  92.78% |  48.91% |    60.50% |     92.78%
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
Final Test  F1-Score: 55.14%
Final Test Geometric Mean Balanced Accuracy: 91.11%
Final Test Mean Hard Negatives Accuracy: 51.72%
Final Test Mean Rule Components Accuracy: 90.71%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.17% |  92.91% |   29.26% |  90.54% |  44.22% |    71.28% |     89.02%
R2: DoubleSrv    |  92.54% |  86.93% |   37.70% |  80.70% |  51.40% |    50.37% |     86.84%
R3: HerdAlone    |  96.83% |  97.56% |   52.19% |  98.35% |  68.19% |    50.86% |     98.61%
R4: DogOrCar     |  92.57% |  92.46% |   74.94% |  92.28% |  82.71% |    64.93% |     91.45%
R5: ThreeKind    |  87.74% |  86.48% |    9.85% |  85.19% |  17.66% |    28.69% |     85.66%
R6: CarMajor     |  89.69% |  93.29% |   22.00% |  97.12% |  35.88% |    32.17% |     97.12%
R7: EmptySeat    |  91.00% |  88.37% |   41.34% |  85.34% |  55.70% |    73.22% |     89.24%
R8: SingleMode   |  90.20% |  89.43% |   65.45% |  88.27% |  75.16% |    30.68% |     88.99%
R9: PersTrans    |  92.20% |  90.58% |   60.28% |  88.49% |  71.71% |    63.45% |     87.44%
R10: SurfTrip    |  94.60% |  93.72% |   33.09% |  92.78% |  48.78% |    51.55% |     92.78%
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
Final Test  F1-Score: 50.62%
Final Test Geometric Mean Balanced Accuracy: 89.20%
Final Test Mean Hard Negatives Accuracy: 43.21%
Final Test Mean Rule Components Accuracy: 89.21%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.91% |  94.40% |   22.47% |  95.95% |  36.41% |    57.44% |     94.26%
R2: DoubleSrv    |  90.11% |  87.87% |   31.26% |  85.38% |  45.77% |    37.56% |     89.77%
R3: HerdAlone    |  97.09% |  97.30% |   54.38% |  97.52% |  69.82% |    50.62% |     97.92%
R4: DogOrCar     |  92.49% |  89.08% |   78.74% |  83.53% |  81.07% |    50.24% |     85.73%
R5: ThreeKind    |  88.17% |  87.61% |   10.35% |  87.04% |  18.50% |    29.80% |     87.10%
R6: CarMajor     |  92.63% |  91.54% |   27.49% |  90.38% |  42.15% |    40.26% |     90.38%
R7: EmptySeat    |  88.34% |  88.55% |   35.03% |  88.79% |  50.24% |    68.63% |     91.36%
R8: SingleMode   |  80.71% |  80.81% |   45.81% |  80.95% |  58.51% |     1.40% |     85.05%
R9: PersTrans    |  85.57% |  82.04% |   42.08% |  77.49% |  54.55% |    45.11% |     76.68%
R10: SurfTrip    |  94.63% |  94.23% |   33.33% |  93.81% |  49.19% |    51.04% |     93.81%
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
Final Test  F1-Score: 56.01%
Final Test Geometric Mean Balanced Accuracy: 91.45%
Final Test Mean Hard Negatives Accuracy: 53.90%
Final Test Mean Rule Components Accuracy: 90.54%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  94.63% |  92.63% |   27.02% |  90.54% |  41.61% |    67.48% |     89.52%
R2: DoubleSrv    |  93.00% |  88.00% |   39.61% |  82.46% |  53.51% |    52.11% |     85.80%
R3: HerdAlone    |  97.09% |  97.30% |   54.38% |  97.52% |  69.82% |    52.14% |     97.92%
R4: DogOrCar     |  93.29% |  92.40% |   77.89% |  90.95% |  83.92% |    73.38% |     90.36%
R5: ThreeKind    |  87.91% |  89.31% |   10.49% |  90.74% |  18.81% |    27.42% |     90.83%
R6: CarMajor     |  89.94% |  92.95% |   22.32% |  96.15% |  36.23% |    33.75% |     96.15%
R7: EmptySeat    |  91.83% |  89.42% |   44.08% |  86.64% |  58.43% |    75.36% |     89.33%
R8: SingleMode   |  90.91% |  88.91% |   68.24% |  85.88% |  76.05% |    34.59% |     86.30%
R9: PersTrans    |  92.97% |  89.90% |   63.76% |  85.93% |  73.20% |    71.16% |     85.36%
R10: SurfTrip    |  94.49% |  94.16% |   32.73% |  93.81% |  48.53% |    51.64% |     93.81%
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
Final Test  F1-Score: 51.81%
Final Test Geometric Mean Balanced Accuracy: 88.96%
Final Test Mean Hard Negatives Accuracy: 44.75%
Final Test Mean Rule Components Accuracy: 88.56%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.69% |  94.28% |   21.91% |  95.95% |  35.68% |    55.66% |     94.26%
R2: DoubleSrv    |  90.74% |  87.09% |   32.49% |  83.04% |  46.71% |    39.86% |     87.77%
R3: HerdAlone    |  98.63% |  97.70% |   72.67% |  96.69% |  82.98% |    55.32% |     97.22%
R4: DogOrCar     |  92.51% |  88.87% |   79.18% |  82.94% |  81.01% |    50.33% |     84.47%
R5: ThreeKind    |  89.29% |  87.27% |   11.14% |  85.19% |  19.70% |    31.47% |     85.38%
R6: CarMajor     |  92.57% |  90.58% |   27.06% |  88.46% |  41.44% |    42.81% |     88.46%
R7: EmptySeat    |  88.51% |  88.44% |   35.34% |  88.36% |  50.49% |    72.70% |     91.80%
R8: SingleMode   |  79.83% |  80.68% |   44.55% |  81.97% |  57.72% |     1.86% |     86.20%
R9: PersTrans    |  86.23% |  81.74% |   43.36% |  75.96% |  55.20% |    47.06% |     75.23%
R10: SurfTrip    |  94.11% |  94.47% |   31.40% |  94.85% |  47.18% |    50.38% |     94.85%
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
Final Test  F1-Score: 56.36%
Final Test Geometric Mean Balanced Accuracy: 90.91%
Final Test Mean Hard Negatives Accuracy: 54.74%
Final Test Mean Rule Components Accuracy: 89.30%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  94.66% |  91.98% |   26.94% |  89.19% |  41.38% |    68.06% |     88.07%
R2: DoubleSrv    |  93.71% |  85.88% |   42.17% |  77.19% |  54.55% |    54.52% |     82.31%
R3: HerdAlone    |  97.80% |  97.27% |   61.58% |  96.69% |  75.24% |    51.56% |     97.22%
R4: DogOrCar     |  93.43% |  91.75% |   79.37% |  89.02% |  83.92% |    65.86% |     88.44%
R5: ThreeKind    |  88.09% |  88.48% |   10.46% |  88.89% |  18.71% |    29.60% |     89.10%
R6: CarMajor     |  90.20% |  93.09% |   22.78% |  96.15% |  36.83% |    34.34% |     96.15%
R7: EmptySeat    |  90.94% |  88.94% |   41.27% |  86.64% |  55.91% |    77.62% |     89.68%
R8: SingleMode   |  91.94% |  88.78% |   72.43% |  84.01% |  77.80% |    44.95% |     84.23%
R9: PersTrans    |  92.57% |  89.00% |   62.38% |  84.40% |  71.74% |    70.49% |     82.93%
R10: SurfTrip    |  94.20% |  94.51% |   31.72% |  94.85% |  47.55% |    50.40% |     94.85%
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
Final Test  F1-Score: 50.90%
Final Test Geometric Mean Balanced Accuracy: 88.85%
Final Test Mean Hard Negatives Accuracy: 42.97%
Final Test Mean Rule Components Accuracy: 88.96%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.54% |  93.70% |   19.51% |  95.95% |  32.42% |    46.37% |     93.87%
R2: DoubleSrv    |  90.06% |  87.28% |   30.97% |  84.21% |  45.28% |    37.67% |     88.37%
R3: HerdAlone    |  98.83% |  97.80% |   75.97% |  96.69% |  85.09% |    57.95% |     97.22%
R4: DogOrCar     |  92.86% |  90.27% |   78.80% |  86.05% |  82.27% |    50.17% |     85.84%
R5: ThreeKind    |  88.91% |  85.26% |   10.43% |  81.48% |  18.49% |    32.91% |     81.93%
R6: CarMajor     |  92.29% |  91.83% |   26.69% |  91.35% |  41.30% |    40.34% |     91.35%
R7: EmptySeat    |  88.09% |  87.61% |   34.30% |  87.07% |  49.21% |    75.59% |     90.65%
R8: SingleMode   |  77.94% |  79.96% |   42.07% |  82.99% |  55.84% |     2.07% |     86.86%
R9: PersTrans    |  86.17% |  82.38% |   43.35% |  77.49% |  55.60% |    44.68% |     78.64%
R10: SurfTrip    |  93.17% |  93.98% |   28.22% |  94.85% |  43.50% |    41.90% |     94.85%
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
Final Test  F1-Score: 55.97%
Final Test Geometric Mean Balanced Accuracy: 90.09%
Final Test Mean Hard Negatives Accuracy: 57.12%
Final Test Mean Rule Components Accuracy: 87.35%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  94.34% |  91.82% |   25.78% |  89.19% |  40.00% |    65.78% |     88.57%
R2: DoubleSrv    |  92.49% |  84.95% |   37.01% |  76.61% |  49.90% |    51.75% |     80.34%
R3: HerdAlone    |  98.66% |  97.71% |   73.12% |  96.69% |  83.27% |    51.42% |     97.22%
R4: DogOrCar     |  93.54% |  91.03% |   80.94% |  86.94% |  83.83% |    74.02% |     86.20%
R5: ThreeKind    |  88.20% |  85.80% |   10.02% |  83.33% |  17.89% |    30.70% |     83.66%
R6: CarMajor     |  88.97% |  92.45% |   20.75% |  96.15% |  34.13% |    32.70% |     96.15%
R7: EmptySeat    |  90.20% |  87.94% |   39.05% |  85.34% |  53.59% |    79.20% |     89.33%
R8: SingleMode   |  92.66% |  88.12% |   76.48% |  81.29% |  78.81% |    61.24% |     80.24%
R9: PersTrans    |  93.29% |  87.61% |   66.53% |  80.31% |  72.77% |    74.89% |     76.96%
R10: SurfTrip    |  93.71% |  94.26% |   29.97% |  94.85% |  45.54% |    49.53% |     94.85%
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
Final Test  F1-Score: 49.68%
Final Test Geometric Mean Balanced Accuracy: 88.41%
Final Test Mean Hard Negatives Accuracy: 42.42%
Final Test Mean Rule Components Accuracy: 88.12%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.06% |  92.79% |   18.47% |  94.59% |  30.91% |    46.10% |     92.42%
R2: DoubleSrv    |  89.17% |  87.10% |   29.12% |  84.80% |  43.35% |    35.37% |     90.03%
R3: HerdAlone    |  98.83% |  97.80% |   75.97% |  96.69% |  85.09% |    55.24% |     97.22%
R4: DogOrCar     |  93.23% |  89.48% |   81.80% |  83.38% |  82.59% |    50.73% |     82.78%
R5: ThreeKind    |  87.97% |  85.69% |    9.85% |  83.33% |  17.61% |    31.26% |     83.66%
R6: CarMajor     |  91.57% |  89.13% |   24.26% |  86.54% |  37.89% |    41.61% |     86.54%
R7: EmptySeat    |  86.80% |  86.72% |   31.80% |  86.64% |  46.53% |    78.40% |     90.39%
R8: SingleMode   |  80.80% |  80.11% |   45.86% |  79.08% |  58.05% |     2.62% |     82.99%
R9: PersTrans    |  86.29% |  82.55% |   43.62% |  77.75% |  55.88% |    41.70% |     78.30%
R10: SurfTrip    |  91.57% |  94.16% |   24.35% |  96.91% |  38.92% |    41.13% |     96.91%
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
Final Test  F1-Score: 53.94%
Final Test Geometric Mean Balanced Accuracy: 89.58%
Final Test Mean Hard Negatives Accuracy: 57.88%
Final Test Mean Rule Components Accuracy: 86.99%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.46% |  91.67% |   18.84% |  91.89% |  31.26% |    48.78% |     90.51%
R2: DoubleSrv    |  91.34% |  84.35% |   33.25% |  76.61% |  46.37% |    51.90% |     80.34%
R3: HerdAlone    |  98.83% |  97.80% |   75.97% |  96.69% |  85.09% |    55.24% |     97.22%
R4: DogOrCar     |  93.69% |  89.71% |   83.86% |  83.23% |  83.54% |    77.17% |     82.68%
R5: ThreeKind    |  88.14% |  85.78% |    9.98% |  83.33% |  17.82% |    31.63% |     83.66%
R6: CarMajor     |  89.14% |  92.07% |   20.89% |  95.19% |  34.26% |    35.99% |     95.19%
R7: EmptySeat    |  89.06% |  87.53% |   36.25% |  85.78% |  50.96% |    83.13% |     90.21%
R8: SingleMode   |  92.80% |  87.12% |   78.57% |  78.57% |  78.57% |    68.81% |     77.32%
R9: PersTrans    |  92.80% |  86.22% |   64.82% |  77.75% |  70.70% |    78.19% |     75.85%
R10: SurfTrip    |  92.23% |  94.50% |   25.90% |  96.91% |  40.87% |    47.96% |     96.91%
--------------------------------------------------------------------------------
preprocessings_0.8/od_train_category_counts.pt
Used Rule Components: True
```

---

