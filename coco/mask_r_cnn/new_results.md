# Mask-R-CNN CBM Predictor Results Across Thresholds (Early Stopping: Patience 10)

Model: MLP | Components: 23

## High-Level Sweep Summary

### 1. MLP Predictor Performance (Without Rule Components)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 56.63% | 91.85% | 47.71% | 93.19% |
| **0.3** | 57.93% | **92.32%** | 49.50% | 93.64% |
| **0.4** | 56.33% | 92.12% | 46.49% | 93.83% |
| **0.5** | **58.34%** | 92.20% | 52.60% | 92.33% |
| **0.6** | 57.94% | 91.35% | **53.95%** | 90.65% |
| **0.7** | 56.04% | 90.72% | 53.50% | 89.55% |
| **0.8** | 53.63% | 90.33% | 50.36% | 89.55% |

### 2. MLP Predictor Performance (With Rule Components)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 57.79% | 91.95% | 47.33% | 93.43% |
| **0.3** | 58.94% | **92.25%** | 52.70% | 92.70% |
| **0.4** | **60.05%** | 92.18% | 55.87% | 92.05% |
| **0.5** | 58.90% | 92.00% | 56.31% | 91.87% |
| **0.6** | 57.25% | 91.43% | **57.24%** | 90.74% |
| **0.7** | 56.61% | 90.68% | 55.97% | 89.14% |
| **0.8** | 53.77% | 89.97% | 55.88% | 88.80% |

---

## Threshold: 0.2 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: MLP | Use Rule Components: False
Final Test  F1-Score: 56.63%
Final Test Geometric Mean Balanced Accuracy: 91.85%
Final Test Mean Hard Negatives Accuracy: 47.71%
Final Test Mean Rule Components Accuracy: 93.19%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.49% |  92.71% |   23.45% |  91.89% |  37.36% |    64.87% |     90.47%
R2: DoubleSrv    |  87.60% |  89.04% |   27.05% |  90.64% |  41.67% |    37.91% |     92.75%
R3: HerdAlone    |  98.91% |  98.24% |   77.12% |  97.52% |  86.13% |    68.91% |     97.92%
R4: DogOrCar     |  90.91% |  91.72% |   69.82% |  93.03% |  79.77% |    48.12% |     91.71%
R5: ThreeKind    |  86.46% |  87.65% |    9.30% |  88.89% |  16.84% |    20.72% |     89.10%
R6: CarMajor     |  90.89% |  93.44% |   24.10% |  96.15% |  38.54% |    37.03% |     96.15%
R7: EmptySeat    |  88.14% |  88.24% |   34.57% |  88.36% |  49.70% |    67.01% |     91.09%
R8: SingleMode   |  88.17% |  89.97% |   59.50% |  92.69% |  72.47% |    19.39% |     93.40%
R9: PersTrans    |  88.91% |  90.85% |   50.21% |  93.35% |  65.30% |    53.77% |     93.41%
R10: SurfTrip    |  98.54% |  97.25% |   66.43% |  95.88% |  78.48% |    59.37% |     95.88%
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
Final Test  F1-Score: 57.79%
Final Test Geometric Mean Balanced Accuracy: 91.95%
Final Test Mean Hard Negatives Accuracy: 47.33%
Final Test Mean Rule Components Accuracy: 93.43%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.51% |  93.74% |   31.05% |  91.89% |  46.42% |    74.34% |     90.47%
R2: DoubleSrv    |  91.14% |  89.52% |   34.17% |  87.72% |  49.18% |    47.88% |     90.71%
R3: HerdAlone    |  98.80% |  98.18% |   75.16% |  97.52% |  84.89% |    65.10% |     97.92%
R4: DogOrCar     |  90.17% |  91.20% |   67.90% |  92.88% |  78.45% |    45.07% |     92.49%
R5: ThreeKind    |  83.74% |  89.01% |    8.27% |  94.44% |  15.20% |    16.74% |     94.55%
R6: CarMajor     |  89.97% |  93.43% |   22.49% |  97.12% |  36.53% |    33.14% |     97.12%
R7: EmptySeat    |  90.83% |  88.28% |   40.82% |  85.34% |  55.23% |    67.93% |     88.89%
R8: SingleMode   |  84.86% |  88.66% |   52.76% |  94.39% |  67.68% |     8.67% |     94.62%
R9: PersTrans    |  89.23% |  90.81% |   50.98% |  92.84% |  65.82% |    56.77% |     91.62%
R10: SurfTrip    |  98.54% |  97.25% |   66.43% |  95.88% |  78.48% |    57.63% |     95.88%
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
Final Test  F1-Score: 57.93%
Final Test Geometric Mean Balanced Accuracy: 92.32%
Final Test Mean Hard Negatives Accuracy: 49.50%
Final Test Mean Rule Components Accuracy: 93.64%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.77% |  93.51% |   24.47% |  93.24% |  38.76% |    63.35% |     91.86%
R2: DoubleSrv    |  89.63% |  90.39% |   30.95% |  91.23% |  46.22% |    42.24% |     94.42%
R3: HerdAlone    |  98.91% |  96.65% |   78.62% |  94.21% |  85.71% |    73.70% |     95.14%
R4: DogOrCar     |  91.74% |  92.34% |   72.05% |  93.32% |  81.32% |    51.22% |     93.22%
R5: ThreeKind    |  85.46% |  88.97% |    9.01% |  92.59% |  16.42% |    20.87% |     92.55%
R6: CarMajor     |  89.94% |  93.89% |   22.57% |  98.08% |  36.69% |    36.62% |     98.08%
R7: EmptySeat    |  88.09% |  89.01% |   34.66% |  90.09% |  50.06% |    69.71% |     92.86%
R8: SingleMode   |  89.06% |  89.96% |   61.80% |  91.33% |  73.71% |    19.29% |     91.28%
R9: PersTrans    |  91.54% |  92.11% |   57.53% |  92.84% |  71.04% |    57.97% |     92.11%
R10: SurfTrip    |  98.63% |  96.79% |   68.15% |  94.85% |  79.31% |    60.06% |     94.85%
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
Final Test  F1-Score: 58.94%
Final Test Geometric Mean Balanced Accuracy: 92.25%
Final Test Mean Hard Negatives Accuracy: 52.70%
Final Test Mean Rule Components Accuracy: 92.70%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  94.49% |  93.22% |   26.67% |  91.89% |  41.34% |    69.92% |     90.47%
R2: DoubleSrv    |  90.46% |  90.55% |   32.77% |  90.64% |  48.14% |    45.68% |     94.12%
R3: HerdAlone    |  99.03% |  96.31% |   81.29% |  93.39% |  86.92% |    79.65% |     94.06%
R4: DogOrCar     |  91.43% |  92.15% |   71.15% |  93.32% |  80.74% |    56.25% |     92.35%
R5: ThreeKind    |  88.77% |  89.74% |   11.21% |  90.74% |  19.96% |    26.67% |     90.83%
R6: CarMajor     |  90.60% |  93.76% |   23.65% |  97.12% |  38.04% |    40.35% |     97.12%
R7: EmptySeat    |  90.74% |  88.64% |   40.65% |  86.21% |  55.25% |    73.00% |     88.71%
R8: SingleMode   |  88.34% |  89.67% |   60.02% |  91.67% |  72.54% |    20.01% |     92.48%
R9: PersTrans    |  91.83% |  91.82% |   58.56% |  91.82% |  71.51% |    67.47% |     90.98%
R10: SurfTrip    |  98.23% |  97.09% |   61.59% |  95.88% |  75.00% |    48.00% |     95.88%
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
Final Test  F1-Score: 56.33%
Final Test Geometric Mean Balanced Accuracy: 92.12%
Final Test Mean Hard Negatives Accuracy: 46.49%
Final Test Mean Rule Components Accuracy: 93.83%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.14% |  93.34% |   20.53% |  94.59% |  33.73% |    51.52% |     94.30%
R2: DoubleSrv    |  88.11% |  90.42% |   28.24% |  92.98% |  43.32% |    34.62% |     95.31%
R3: HerdAlone    |  99.26% |  97.22% |   85.19% |  95.04% |  89.84% |    84.27% |     95.83%
R4: DogOrCar     |  92.26% |  92.66% |   73.57% |  93.32% |  82.28% |    46.31% |     92.79%
R5: ThreeKind    |  83.57% |  86.19% |    7.78% |  88.89% |  14.31% |    20.85% |     88.83%
R6: CarMajor     |  89.40% |  93.14% |   21.54% |  97.12% |  35.25% |    33.12% |     97.12%
R7: EmptySeat    |  87.83% |  89.28% |   34.25% |  90.95% |  49.76% |    65.67% |     93.39%
R8: SingleMode   |  87.83% |  89.97% |   58.67% |  93.20% |  72.01% |     9.97% |     92.56%
R9: PersTrans    |  91.66% |  92.62% |   57.80% |  93.86% |  71.54% |    59.86% |     92.26%
R10: SurfTrip    |  97.86% |  96.89% |   56.71% |  95.88% |  71.26% |    58.72% |     95.88%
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
Final Test  F1-Score: 60.05%
Final Test Geometric Mean Balanced Accuracy: 92.18%
Final Test Mean Hard Negatives Accuracy: 55.87%
Final Test Mean Rule Components Accuracy: 92.05%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.23% |  94.26% |   29.87% |  93.24% |  45.25% |    71.27% |     91.86%
R2: DoubleSrv    |  91.34% |  91.01% |   35.07% |  90.64% |  50.57% |    48.13% |     94.12%
R3: HerdAlone    |  99.17% |  96.78% |   83.82% |  94.21% |  88.72% |    83.16% |     95.14%
R4: DogOrCar     |  92.66% |  92.29% |   75.46% |  91.69% |  82.79% |    65.05% |     91.06%
R5: ThreeKind    |  87.11% |  87.99% |    9.74% |  88.89% |  17.55% |    24.52% |     89.10%
R6: CarMajor     |  91.37% |  91.83% |   24.62% |  92.31% |  38.87% |    45.83% |     92.31%
R7: EmptySeat    |  90.20% |  89.35% |   39.35% |  88.36% |  54.45% |    75.33% |     91.09%
R8: SingleMode   |  89.97% |  90.31% |   64.26% |  90.82% |  75.26% |    30.59% |     91.58%
R9: PersTrans    |  92.66% |  91.84% |   61.63% |  90.79% |  73.42% |    66.17% |     89.37%
R10: SurfTrip    |  98.11% |  96.53% |   60.13% |  94.85% |  73.60% |    48.64% |     94.85%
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
Final Test  F1-Score: 58.34%
Final Test Geometric Mean Balanced Accuracy: 92.20%
Final Test Mean Hard Negatives Accuracy: 52.60%
Final Test Mean Rule Components Accuracy: 92.33%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.74% |  94.31% |   22.05% |  95.95% |  35.86% |    57.09% |     94.26%
R2: DoubleSrv    |  89.20% |  90.72% |   30.21% |  92.40% |  45.53% |    39.49% |     95.02%
R3: HerdAlone    |  98.80% |  96.99% |   76.16% |  95.04% |  84.56% |    79.16% |     95.45%
R4: DogOrCar     |  92.86% |  92.19% |   76.37% |  91.10% |  83.09% |    54.80% |     90.45%
R5: ThreeKind    |  86.77% |  88.72% |    9.66% |  90.74% |  17.47% |    25.00% |     90.83%
R6: CarMajor     |  92.91% |  92.62% |   28.57% |  92.31% |  43.64% |    48.36% |     92.31%
R7: EmptySeat    |  90.71% |  88.62% |   40.57% |  86.21% |  55.17% |    77.89% |     87.74%
R8: SingleMode   |  88.29% |  89.91% |   59.80% |  92.35% |  72.59% |    17.16% |     93.26%
R9: PersTrans    |  93.06% |  91.51% |   63.41% |  89.51% |  74.23% |    67.10% |     88.08%
R10: SurfTrip    |  97.86% |  96.89% |   56.71% |  95.88% |  71.26% |    59.95% |     95.88%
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
Final Test  F1-Score: 58.90%
Final Test Geometric Mean Balanced Accuracy: 92.00%
Final Test Mean Hard Negatives Accuracy: 56.31%
Final Test Mean Rule Components Accuracy: 91.87%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  94.11% |  93.03% |   25.37% |  91.89% |  39.77% |    64.55% |     90.91%
R2: DoubleSrv    |  90.71% |  90.13% |   33.26% |  89.47% |  48.49% |    46.57% |     92.41%
R3: HerdAlone    |  98.74% |  97.36% |   74.84% |  95.87% |  84.06% |    75.53% |     96.53%
R4: DogOrCar     |  93.29% |  92.28% |   78.03% |  90.65% |  83.87% |    76.03% |     89.72%
R5: ThreeKind    |  86.91% |  88.80% |    9.76% |  90.74% |  17.63% |    25.88% |     90.83%
R6: CarMajor     |  90.60% |  93.29% |   23.53% |  96.15% |  37.81% |    35.50% |     96.15%
R7: EmptySeat    |  88.09% |  89.22% |   34.71% |  90.52% |  50.18% |    77.63% |     92.50%
R8: SingleMode   |  90.40% |  89.34% |   66.15% |  87.76% |  75.44% |    40.20% |     88.58%
R9: PersTrans    |  92.94% |  91.22% |   63.04% |  89.00% |  73.81% |    68.36% |     88.25%
R10: SurfTrip    |  98.54% |  95.75% |   67.16% |  92.78% |  77.92% |    52.89% |     92.78%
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
Final Test  F1-Score: 57.94%
Final Test Geometric Mean Balanced Accuracy: 91.35%
Final Test Mean Hard Negatives Accuracy: 53.95%
Final Test Mean Rule Components Accuracy: 90.65%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.94% |  91.62% |   24.44% |  89.19% |  38.37% |    64.15% |     88.01%
R2: DoubleSrv    |  88.51% |  89.80% |   28.73% |  91.23% |  43.70% |    37.62% |     93.86%
R3: HerdAlone    |  98.91% |  96.65% |   78.62% |  94.21% |  85.71% |    74.83% |     94.76%
R4: DogOrCar     |  93.00% |  91.77% |   77.46% |  89.76% |  83.16% |    62.89% |     89.14%
R5: ThreeKind    |  86.23% |  86.63% |    9.00% |  87.04% |  16.32% |    24.86% |     87.38%
R6: CarMajor     |  89.34% |  92.64% |   21.32% |  96.15% |  34.90% |    29.31% |     96.15%
R7: EmptySeat    |  91.49% |  88.63% |   42.86% |  85.34% |  57.06% |    79.29% |     88.54%
R8: SingleMode   |  90.29% |  89.48% |   65.70% |  88.27% |  75.33% |    27.06% |     88.02%
R9: PersTrans    |  93.31% |  90.42% |   65.07% |  86.70% |  74.34% |    71.83% |     85.84%
R10: SurfTrip    |  97.80% |  96.36% |   56.10% |  94.85% |  70.50% |    67.69% |     94.85%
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
Final Test  F1-Score: 57.25%
Final Test Geometric Mean Balanced Accuracy: 91.43%
Final Test Mean Hard Negatives Accuracy: 57.24%
Final Test Mean Rule Components Accuracy: 90.74%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.29% |  91.28% |   22.53% |  89.19% |  35.97% |    59.56% |     87.51%
R2: DoubleSrv    |  89.43% |  90.56% |   30.60% |  91.81% |  45.91% |    42.48% |     94.72%
R3: HerdAlone    |  98.97% |  97.08% |   79.31% |  95.04% |  86.47% |    84.85% |     95.83%
R4: DogOrCar     |  93.43% |  91.81% |   79.29% |  89.17% |  83.94% |    81.52% |     88.54%
R5: ThreeKind    |  85.86% |  86.44% |    8.79% |  87.04% |  15.96% |    24.15% |     87.38%
R6: CarMajor     |  90.31% |  93.14% |   22.99% |  96.15% |  37.11% |    34.22% |     96.15%
R7: EmptySeat    |  91.51% |  89.05% |   43.01% |  86.21% |  57.39% |    81.18% |     89.51%
R8: SingleMode   |  90.97% |  89.55% |   67.99% |  87.41% |  76.49% |    41.23% |     87.64%
R9: PersTrans    |  92.94% |  89.77% |   63.69% |  85.68% |  73.06% |    74.21% |     84.22%
R10: SurfTrip    |  96.49% |  96.19% |   43.87% |  95.88% |  60.19% |    49.00% |     95.88%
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
Final Test  F1-Score: 56.04%
Final Test Geometric Mean Balanced Accuracy: 90.72%
Final Test Mean Hard Negatives Accuracy: 53.50%
Final Test Mean Rule Components Accuracy: 89.55%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.26% |  92.89% |   18.82% |  94.59% |  31.39% |    49.47% |     93.31%
R2: DoubleSrv    |  87.63% |  89.34% |   27.18% |  91.23% |  41.88% |    35.43% |     93.86%
R3: HerdAlone    |  99.20% |  95.60% |   86.05% |  91.74% |  88.80% |    82.25% |     92.48%
R4: DogOrCar     |  92.89% |  91.08% |   77.85% |  88.13% |  82.67% |    57.78% |     87.20%
R5: ThreeKind    |  85.34% |  86.18% |    8.50% |  87.04% |  15.49% |    21.25% |     87.10%
R6: CarMajor     |  89.89% |  91.99% |   21.97% |  94.23% |  35.64% |    35.93% |     94.23%
R7: EmptySeat    |  89.51% |  87.98% |   37.38% |  86.21% |  52.15% |    85.25% |     89.51%
R8: SingleMode   |  90.83% |  88.04% |   68.57% |  83.84% |  75.44% |    32.27% |     82.76%
R9: PersTrans    |  92.83% |  88.58% |   63.73% |  83.12% |  72.14% |    69.58% |     80.18%
R10: SurfTrip    |  97.14% |  96.03% |   49.20% |  94.85% |  64.79% |    65.82% |     94.85%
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
Final Test  F1-Score: 56.61%
Final Test Geometric Mean Balanced Accuracy: 90.68%
Final Test Mean Hard Negatives Accuracy: 55.97%
Final Test Mean Rule Components Accuracy: 89.14%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.91% |  92.26% |   24.54% |  90.54% |  38.62% |    62.40% |     89.46%
R2: DoubleSrv    |  87.51% |  89.00% |   26.91% |  90.64% |  41.50% |    37.91% |     92.20%
R3: HerdAlone    |  99.29% |  95.65% |   88.10% |  91.74% |  89.88% |    91.23% |     92.48%
R4: DogOrCar     |  93.17% |  91.03% |   79.19% |  87.54% |  83.16% |    58.03% |     86.81%
R5: ThreeKind    |  86.37% |  86.70% |    9.09% |  87.04% |  16.46% |    25.39% |     87.38%
R6: CarMajor     |  88.09% |  92.46% |   19.61% |  97.12% |  32.63% |    29.05% |     97.12%
R7: EmptySeat    |  87.66% |  88.18% |   33.66% |  88.79% |  48.82% |    82.39% |     92.42%
R8: SingleMode   |  91.74% |  88.52% |   71.82% |  83.67% |  77.30% |    46.90% |     82.75%
R9: PersTrans    |  93.37% |  88.00% |   66.74% |  81.07% |  73.21% |    69.62% |     76.94%
R10: SurfTrip    |  97.14% |  95.53% |   49.19% |  93.81% |  64.54% |    56.78% |     93.81%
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
Final Test  F1-Score: 53.63%
Final Test Geometric Mean Balanced Accuracy: 90.33%
Final Test Mean Hard Negatives Accuracy: 50.36%
Final Test Mean Rule Components Accuracy: 89.55%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  89.74% |  92.78% |   16.63% |  95.95% |  28.34% |    38.83% |     94.76%
R2: DoubleSrv    |  87.77% |  89.69% |   27.50% |  91.81% |  42.32% |    35.89% |     93.35%
R3: HerdAlone    |  98.77% |  97.37% |   75.32% |  95.87% |  84.36% |    59.12% |     96.43%
R4: DogOrCar     |  92.74% |  89.35% |   79.58% |  83.83% |  81.65% |    63.44% |     83.07%
R5: ThreeKind    |  84.14% |  86.48% |    8.04% |  88.89% |  14.75% |    19.72% |     88.83%
R6: CarMajor     |  88.26% |  91.62% |   19.60% |  95.19% |  32.51% |    28.30% |     95.19%
R7: EmptySeat    |  90.17% |  87.53% |   38.89% |  84.48% |  53.26% |    86.87% |     89.07%
R8: SingleMode   |  90.37% |  86.68% |   67.85% |  81.12% |  73.90% |    34.68% |     81.20%
R9: PersTrans    |  92.06% |  87.14% |   60.89% |  80.82% |  69.45% |    71.23% |     78.75%
R10: SurfTrip    |  95.83% |  95.35% |   39.48% |  94.85% |  55.76% |    65.50% |     94.85%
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
Final Test  F1-Score: 53.77%
Final Test Geometric Mean Balanced Accuracy: 89.97%
Final Test Mean Hard Negatives Accuracy: 55.88%
Final Test Mean Rule Components Accuracy: 88.80%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  89.49% |  92.65% |   16.28% |  95.95% |  27.84% |    38.92% |     94.76%
R2: DoubleSrv    |  87.71% |  89.66% |   27.40% |  91.81% |  42.20% |    35.51% |     92.79%
R3: HerdAlone    |  99.00% |  95.50% |   81.62% |  91.74% |  86.38% |    71.76% |     92.18%
R4: DogOrCar     |  93.09% |  89.73% |   80.68% |  84.27% |  82.44% |    74.05% |     83.36%
R5: ThreeKind    |  85.86% |  83.70% |    8.32% |  81.48% |  15.09% |    22.58% |     81.10%
R6: CarMajor     |  87.86% |  92.34% |   19.31% |  97.12% |  32.22% |    26.34% |     97.12%
R7: EmptySeat    |  87.37% |  87.23% |   32.90% |  87.07% |  47.75% |    85.76% |     91.01%
R8: SingleMode   |  90.57% |  86.67% |   68.64% |  80.78% |  74.22% |    65.83% |     80.58%
R9: PersTrans    |  92.54% |  87.42% |   62.95% |  80.82% |  70.77% |    77.82% |     80.22%
R10: SurfTrip    |  96.31% |  95.60% |   42.59% |  94.85% |  58.79% |    60.20% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.8/od_train_category_counts.pt
Used Rule Components: True
```

---

