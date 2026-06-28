# Mask-R-CNN CBM Predictor Results Across Thresholds (Early Stopping: Patience 10)

Model: LINEAR | Components: 23

## High-Level Sweep Summary

### 1. Downstream CBM Predictor Performance (Without Rule Components - Use Rule Components: False)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 47.68% | 88.61% | 40.52% | 89.16% |
| **0.3** | 48.71% | 88.90% | 42.69% | 89.71% |
| **0.4** | 50.65% | 89.01% | 44.48% | 88.93% |
| **0.5** | 50.88% | **89.10%** | 43.41% | 89.00% |
| **0.6** | **51.73%** | 89.06% | **44.61%** | 88.88% |
| **0.7** | 50.58% | 88.89% | 41.90% | 88.78% |
| **0.8** | 49.80% | 88.45% | 42.21% | 88.05% |

### 2. Linear Predictor Performance (With Rule Components)

| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.2** | 55.36% | 90.58% | 50.53% | 89.84% |
| **0.3** | 58.40% | 91.28% | 55.65% | 90.34% |
| **0.4** | 59.16% | 91.13% | 55.79% | 90.09% |
| **0.5** | 59.60% | **91.58%** | 55.85% | 90.44% |
| **0.6** | **59.63%** | 90.72% | 60.63% | 88.40% |
| **0.7** | 57.34% | 89.76% | **61.42%** | 86.60% |
| **0.8** | 54.70% | 89.12% | 60.32% | 86.02% |

---

## Threshold: 0.2 | Use Rule Components: False

```
FINAL DETAILED EVALUATION REPORT
================================================================================
Model Type: LINEAR | Use Rule Components: False
Final Test  F1-Score: 47.68%
Final Test Geometric Mean Balanced Accuracy: 88.61%
Final Test Mean Hard Negatives Accuracy: 40.52%
Final Test Mean Rule Components Accuracy: 89.16%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.23% |  92.88% |   18.77% |  94.59% |  31.32% |    49.97% |     91.98%
R2: DoubleSrv    |  87.89% |  86.42% |   26.70% |  84.80% |  40.62% |    34.56% |     89.22%
R3: HerdAlone    |  96.11% |  97.19% |   47.04% |  98.35% |  63.64% |    40.81% |     98.61%
R4: DogOrCar     |  91.49% |  88.74% |   74.74% |  84.27% |  79.22% |    46.92% |     84.68%
R5: ThreeKind    |  86.00% |  86.51% |    8.87% |  87.04% |  16.10% |    25.78% |     87.38%
R6: CarMajor     |  91.43% |  91.39% |   24.61% |  91.35% |  38.78% |    40.67% |     91.35%
R7: EmptySeat    |  86.54% |  86.79% |   31.42% |  87.07% |  46.17% |    62.97% |     90.30%
R8: SingleMode   |  78.49% |  79.40% |   42.60% |  80.78% |  55.78% |     2.15% |     82.80%
R9: PersTrans    |  85.09% |  83.00% |   41.37% |  80.31% |  54.61% |    42.04% |     79.41%
R10: SurfTrip    |  94.80% |  95.32% |   34.32% |  95.88% |  50.54% |    59.31% |     95.88%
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
Final Test  F1-Score: 55.36%
Final Test Geometric Mean Balanced Accuracy: 90.58%
Final Test Mean Hard Negatives Accuracy: 50.53%
Final Test Mean Rule Components Accuracy: 89.84%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.31% |  92.98% |   29.91% |  90.54% |  44.97% |    72.99% |     89.52%
R2: DoubleSrv    |  90.20% |  87.36% |   31.30% |  84.21% |  45.64% |    44.05% |     83.40%
R3: HerdAlone    |  99.03% |  96.71% |   80.85% |  94.21% |  87.02% |    77.43% |     94.38%
R4: DogOrCar     |  89.60% |  90.90% |   66.42% |  93.03% |  77.50% |    49.92% |     91.49%
R5: ThreeKind    |  87.03% |  85.21% |    9.18% |  83.33% |  16.54% |    24.91% |     83.66%
R6: CarMajor     |  91.77% |  92.96% |   25.79% |  94.23% |  40.50% |    38.48% |     94.23%
R7: EmptySeat    |  90.09% |  87.88% |   38.75% |  85.34% |  53.30% |    66.15% |     88.27%
R8: SingleMode   |  87.06% |  87.74% |   57.43% |  88.78% |  69.74% |    16.43% |     89.51%
R9: PersTrans    |  88.77% |  89.10% |   49.86% |  89.51% |  64.04% |    55.15% |     88.08%
R10: SurfTrip    |  95.54% |  95.70% |   37.96% |  95.88% |  54.39% |    59.82% |     95.88%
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
Final Test  F1-Score: 48.71%
Final Test Geometric Mean Balanced Accuracy: 88.90%
Final Test Mean Hard Negatives Accuracy: 42.69%
Final Test Mean Rule Components Accuracy: 89.71%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.86% |  94.52% |   20.28% |  97.30% |  33.57% |    53.12% |     95.71%
R2: DoubleSrv    |  88.91% |  86.68% |   28.51% |  84.21% |  42.60% |    36.78% |     87.55%
R3: HerdAlone    |  96.26% |  96.87% |   47.97% |  97.52% |  64.31% |    48.23% |     97.92%
R4: DogOrCar     |  92.03% |  89.75% |   75.82% |  86.05% |  80.61% |    47.04% |     87.60%
R5: ThreeKind    |  88.00% |  84.79% |    9.69% |  81.48% |  17.32% |    29.66% |     81.93%
R6: CarMajor     |  91.63% |  92.42% |   25.33% |  93.27% |  39.84% |    39.70% |     93.27%
R7: EmptySeat    |  86.74% |  87.29% |   31.87% |  87.93% |  46.79% |    65.12% |     90.83%
R8: SingleMode   |  78.06% |  80.77% |   42.36% |  84.86% |  56.51% |     0.97% |     88.67%
R9: PersTrans    |  85.89% |  82.66% |   42.82% |  78.52% |  55.42% |    45.19% |     78.78%
R10: SurfTrip    |  94.77% |  94.81% |   34.07% |  94.85% |  50.14% |    61.14% |     94.85%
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
Final Test  F1-Score: 58.40%
Final Test Geometric Mean Balanced Accuracy: 91.28%
Final Test Mean Hard Negatives Accuracy: 55.65%
Final Test Mean Rule Components Accuracy: 90.34%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  96.17% |  94.08% |   34.69% |  91.89% |  50.37% |    76.39% |     90.47%
R2: DoubleSrv    |  92.03% |  88.04% |   36.29% |  83.63% |  50.62% |    48.85% |     87.21%
R3: HerdAlone    |  99.06% |  95.93% |   82.35% |  92.56% |  87.16% |    78.54% |     93.27%
R4: DogOrCar     |  91.71% |  92.44% |   71.87% |  93.62% |  81.31% |    69.46% |     92.54%
R5: ThreeKind    |  89.74% |  85.68% |   11.20% |  81.48% |  19.69% |    34.24% |     81.93%
R6: CarMajor     |  91.37% |  93.22% |   25.00% |  95.19% |  39.60% |    43.57% |     95.19%
R7: EmptySeat    |  90.46% |  88.08% |   39.76% |  85.34% |  54.25% |    67.33% |     87.57%
R8: SingleMode   |  89.03% |  89.74% |   61.81% |  90.82% |  73.55% |    24.18% |     91.85%
R9: PersTrans    |  90.80% |  90.57% |   55.42% |  90.28% |  68.68% |    61.71% |     88.56%
R10: SurfTrip    |  96.31% |  95.60% |   42.59% |  94.85% |  58.79% |    52.23% |     94.85%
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
Final Test  F1-Score: 50.65%
Final Test Geometric Mean Balanced Accuracy: 89.01%
Final Test Mean Hard Negatives Accuracy: 44.48%
Final Test Mean Rule Components Accuracy: 88.93%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.77% |  93.66% |   21.94% |  94.59% |  35.62% |    57.57% |     93.31%
R2: DoubleSrv    |  90.80% |  87.40% |   32.72% |  83.63% |  47.04% |    42.00% |     88.63%
R3: HerdAlone    |  97.03% |  97.66% |   53.85% |  98.35% |  69.59% |    49.34% |     98.61%
R4: DogOrCar     |  92.54% |  90.07% |   77.64% |  86.05% |  81.63% |    47.36% |     87.60%
R5: ThreeKind    |  88.89% |  85.24% |   10.40% |  81.48% |  18.45% |    31.84% |     81.93%
R6: CarMajor     |  92.14% |  92.22% |   26.45% |  92.31% |  41.11% |    42.03% |     92.31%
R7: EmptySeat    |  88.54% |  87.86% |   35.25% |  87.07% |  50.19% |    69.08% |     90.30%
R8: SingleMode   |  80.34% |  81.60% |   45.38% |  83.50% |  58.80% |     0.97% |     87.34%
R9: PersTrans    |  85.66% |  81.98% |   42.24% |  77.24% |  54.61% |    44.64% |     76.52%
R10: SurfTrip    |  94.74% |  93.79% |   33.71% |  92.78% |  49.45% |    59.95% |     92.78%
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
Final Test  F1-Score: 59.16%
Final Test Geometric Mean Balanced Accuracy: 91.13%
Final Test Mean Hard Negatives Accuracy: 55.79%
Final Test Mean Rule Components Accuracy: 90.09%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.34% |  92.33% |   29.86% |  89.19% |  44.75% |    72.03% |     88.07%
R2: DoubleSrv    |  92.91% |  86.84% |   39.03% |  80.12% |  52.49% |    51.14% |     85.98%
R3: HerdAlone    |  99.23% |  96.41% |   85.61% |  93.39% |  89.33% |    83.16% |     94.35%
R4: DogOrCar     |  92.49% |  92.47% |   74.61% |  92.43% |  82.57% |    59.63% |     91.55%
R5: ThreeKind    |  88.89% |  85.24% |   10.40% |  81.48% |  18.45% |    33.06% |     81.93%
R6: CarMajor     |  90.34% |  93.63% |   23.17% |  97.12% |  37.41% |    36.01% |     97.12%
R7: EmptySeat    |  90.69% |  88.81% |   40.52% |  86.64% |  55.22% |    72.36% |     90.04%
R8: SingleMode   |  90.17% |  89.89% |   65.10% |  89.46% |  75.36% |    27.21% |     90.26%
R9: PersTrans    |  92.23% |  90.82% |   60.31% |  89.00% |  71.90% |    63.21% |     87.76%
R10: SurfTrip    |  97.09% |  95.50% |   48.66% |  93.81% |  64.08% |    60.08% |     93.81%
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
Final Test  F1-Score: 50.88%
Final Test Geometric Mean Balanced Accuracy: 89.10%
Final Test Mean Hard Negatives Accuracy: 43.41%
Final Test Mean Rule Components Accuracy: 89.00%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.37% |  93.31% |   23.31% |  93.24% |  37.30% |    59.32% |     90.97%
R2: DoubleSrv    |  90.23% |  88.21% |   31.61% |  85.96% |  46.23% |    38.11% |     90.63%
R3: HerdAlone    |  97.11% |  97.31% |   54.63% |  97.52% |  70.03% |    51.74% |     97.92%
R4: DogOrCar     |  92.40% |  89.02% |   78.41% |  83.53% |  80.89% |    50.19% |     85.73%
R5: ThreeKind    |  88.23% |  87.64% |   10.40% |  87.04% |  18.58% |    27.87% |     87.10%
R6: CarMajor     |  92.46% |  91.45% |   27.01% |  90.38% |  41.59% |    38.79% |     90.38%
R7: EmptySeat    |  89.23% |  88.83% |   36.94% |  88.36% |  52.10% |    68.93% |     91.09%
R8: SingleMode   |  78.63% |  80.44% |   42.97% |  83.16% |  56.66% |     1.18% |     86.98%
R9: PersTrans    |  86.29% |  81.88% |   43.50% |  76.21% |  55.39% |    46.33% |     75.39%
R10: SurfTrip    |  94.80% |  94.32% |   34.08% |  93.81% |  50.00% |    51.66% |     93.81%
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
Final Test  F1-Score: 59.60%
Final Test Geometric Mean Balanced Accuracy: 91.58%
Final Test Mean Hard Negatives Accuracy: 55.85%
Final Test Mean Rule Components Accuracy: 90.44%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  94.69% |  92.66% |   27.24% |  90.54% |  41.88% |    67.21% |     89.52%
R2: DoubleSrv    |  93.34% |  89.01% |   41.14% |  84.21% |  55.28% |    51.58% |     87.81%
R3: HerdAlone    |  99.26% |  96.83% |   85.71% |  94.21% |  89.76% |    84.61% |     95.14%
R4: DogOrCar     |  93.23% |  92.59% |   77.42% |  91.54% |  83.89% |    57.59% |     91.18%
R5: ThreeKind    |  89.29% |  87.27% |   11.14% |  85.19% |  19.70% |    34.02% |     85.66%
R6: CarMajor     |  90.11% |  93.51% |   22.75% |  97.12% |  36.86% |    34.80% |     97.12%
R7: EmptySeat    |  90.89% |  89.11% |   41.14% |  87.07% |  55.88% |    73.18% |     89.59%
R8: SingleMode   |  91.06% |  89.06% |   68.66% |  86.05% |  76.38% |    34.53% |     87.34%
R9: PersTrans    |  92.77% |  90.34% |   62.68% |  87.21% |  72.94% |    68.63% |     86.16%
R10: SurfTrip    |  96.97% |  95.94% |   47.67% |  94.85% |  63.45% |    52.32% |     94.85%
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
Final Test  F1-Score: 51.73%
Final Test Geometric Mean Balanced Accuracy: 89.06%
Final Test Mean Hard Negatives Accuracy: 44.61%
Final Test Mean Rule Components Accuracy: 88.88%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  92.57% |  94.22% |   21.65% |  95.95% |  35.32% |    55.47% |     94.26%
R2: DoubleSrv    |  90.57% |  87.55% |   32.21% |  84.21% |  46.60% |    39.31% |     88.37%
R3: HerdAlone    |  98.71% |  97.74% |   74.05% |  96.69% |  83.87% |    57.95% |     97.22%
R4: DogOrCar     |  92.49% |  89.19% |   78.58% |  83.83% |  81.12% |    50.21% |     85.05%
R5: ThreeKind    |  89.00% |  87.12% |   10.87% |  85.19% |  19.29% |    31.41% |     85.38%
R6: CarMajor     |  92.20% |  91.32% |   26.33% |  90.38% |  40.78% |    39.21% |     90.38%
R7: EmptySeat    |  88.89% |  88.44% |   36.11% |  87.93% |  51.19% |    72.85% |     91.18%
R8: SingleMode   |  79.34% |  80.19% |   43.82% |  81.46% |  56.99% |     1.86% |     85.75%
R9: PersTrans    |  85.74% |  81.91% |   42.39% |  76.98% |  54.68% |    46.84% |     76.36%
R10: SurfTrip    |  94.17% |  94.50% |   31.62% |  94.85% |  47.42% |    51.00% |     94.85%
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
Final Test  F1-Score: 59.63%
Final Test Geometric Mean Balanced Accuracy: 90.72%
Final Test Mean Hard Negatives Accuracy: 60.63%
Final Test Mean Rule Components Accuracy: 88.40%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  95.06% |  92.19% |   28.57% |  89.19% |  43.28% |    69.70% |     88.07%
R2: DoubleSrv    |  93.86% |  86.79% |   42.99% |  78.95% |  55.67% |    54.74% |     83.76%
R3: HerdAlone    |  99.34% |  96.07% |   88.89% |  92.56% |  90.69% |    87.01% |     93.65%
R4: DogOrCar     |  93.46% |  91.66% |   79.63% |  88.72% |  83.93% |    71.14% |     88.02%
R5: ThreeKind    |  88.77% |  86.09% |   10.49% |  83.33% |  18.63% |    34.06% |     83.66%
R6: CarMajor     |  90.49% |  93.23% |   23.31% |  96.15% |  37.52% |    37.50% |     96.15%
R7: EmptySeat    |  90.71% |  88.82% |   40.61% |  86.64% |  55.30% |    78.32% |     89.68%
R8: SingleMode   |  91.57% |  88.76% |   70.90% |  84.52% |  77.11% |    41.90% |     85.19%
R9: PersTrans    |  92.89% |  88.84% |   63.87% |  83.63% |  72.43% |    71.90% |     81.97%
R10: SurfTrip    |  96.77% |  95.34% |   45.96% |  93.81% |  61.69% |    60.10% |     93.81%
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
Final Test  F1-Score: 50.58%
Final Test Geometric Mean Balanced Accuracy: 88.89%
Final Test Mean Hard Negatives Accuracy: 41.90%
Final Test Mean Rule Components Accuracy: 88.78%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.29% |  92.90% |   18.87% |  94.59% |  31.46% |    45.58% |     92.48%
R2: DoubleSrv    |  89.43% |  87.23% |   29.65% |  84.80% |  43.94% |    36.79% |     88.66%
R3: HerdAlone    |  98.66% |  97.71% |   73.12% |  96.69% |  83.27% |    51.42% |     97.22%
R4: DogOrCar     |  92.94% |  90.21% |   79.29% |  85.76% |  82.39% |    50.26% |     85.65%
R5: ThreeKind    |  88.94% |  85.27% |   10.45% |  81.48% |  18.53% |    32.80% |     81.93%
R6: CarMajor     |  92.34% |  92.79% |   27.09% |  93.27% |  41.99% |    41.52% |     93.27%
R7: EmptySeat    |  87.74% |  87.83% |   33.72% |  87.93% |  48.75% |    73.41% |     91.89%
R8: SingleMode   |  80.86% |  80.35% |   45.97% |  79.59% |  58.28% |     2.58% |     83.44%
R9: PersTrans    |  85.69% |  82.33% |   42.36% |  78.01% |  54.91% |    44.64% |     78.46%
R10: SurfTrip    |  92.83% |  93.81% |   27.22% |  94.85% |  42.30% |    39.97% |     94.85%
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
Final Test  F1-Score: 57.34%
Final Test Geometric Mean Balanced Accuracy: 89.76%
Final Test Mean Hard Negatives Accuracy: 61.42%
Final Test Mean Rule Components Accuracy: 86.60%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  93.23% |  91.25% |   22.37% |  89.19% |  35.77% |    61.51% |     88.57%
R2: DoubleSrv    |  92.94% |  85.20% |   38.76% |  76.61% |  51.47% |    52.64% |     80.90%
R3: HerdAlone    |  99.37% |  95.69% |   90.24% |  91.74% |  90.98% |    88.20% |     92.58%
R4: DogOrCar     |  93.49% |  90.99% |   80.72% |  86.94% |  83.71% |    68.75% |     86.20%
R5: ThreeKind    |  88.71% |  85.15% |   10.26% |  81.48% |  18.22% |    35.46% |     81.93%
R6: CarMajor     |  90.09% |  92.56% |   22.45% |  95.19% |  36.33% |    38.16% |     95.19%
R7: EmptySeat    |  89.60% |  87.22% |   37.40% |  84.48% |  51.85% |    79.61% |     88.80%
R8: SingleMode   |  92.11% |  87.93% |   74.07% |  81.63% |  77.67% |    56.03% |     80.89%
R9: PersTrans    |  92.80% |  87.45% |   64.15% |  80.56% |  71.43% |    74.54% |     77.12%
R10: SurfTrip    |  95.91% |  94.89% |   39.91% |  93.81% |  56.00% |    59.31% |     93.81%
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
Final Test  F1-Score: 49.80%
Final Test Geometric Mean Balanced Accuracy: 88.45%
Final Test Mean Hard Negatives Accuracy: 42.21%
Final Test Mean Rule Components Accuracy: 88.05%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.74% |  93.14% |   19.72% |  94.59% |  32.63% |    48.26% |     92.42%
R2: DoubleSrv    |  88.89% |  87.50% |   28.71% |  85.96% |  43.05% |    34.93% |     90.63%
R3: HerdAlone    |  98.83% |  97.80% |   75.97% |  96.69% |  85.09% |    55.24% |     97.22%
R4: DogOrCar     |  93.14% |  89.43% |   81.45% |  83.38% |  82.40% |    50.67% |     82.78%
R5: ThreeKind    |  88.11% |  84.85% |    9.78% |  81.48% |  17.46% |    31.89% |     81.93%
R6: CarMajor     |  91.26% |  88.97% |   23.56% |  86.54% |  37.04% |    38.87% |     86.54%
R7: EmptySeat    |  87.26% |  87.17% |   32.69% |  87.07% |  47.53% |    77.69% |     90.65%
R8: SingleMode   |  80.91% |  80.45% |   46.07% |  79.76% |  58.41% |     2.07% |     83.78%
R9: PersTrans    |  86.46% |  82.54% |   43.98% |  77.49% |  56.11% |    42.07% |     77.66%
R10: SurfTrip    |  91.34% |  94.05% |   23.86% |  96.91% |  38.29% |    40.43% |     96.91%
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
Final Test  F1-Score: 54.70%
Final Test Geometric Mean Balanced Accuracy: 89.12%
Final Test Mean Hard Negatives Accuracy: 60.32%
Final Test Mean Rule Components Accuracy: 86.02%
--------------------------------------------------------------------------------
Rule             | Accuracy | BalAcc   | Precision | Recall   | F1-Score | HardNegAcc | RuleCompAcc
--------------------------------------------------------------------------------
R1: SignalRide   |  91.31% |  91.60% |   18.58% |  91.89% |  30.91% |    48.37% |     90.51%
R2: DoubleSrv    |  92.00% |  84.14% |   35.15% |  75.44% |  47.96% |    52.77% |     79.75%
R3: HerdAlone    |  99.34% |  94.08% |   92.24% |  88.43% |  90.30% |    89.71% |     89.12%
R4: DogOrCar     |  93.57% |  89.64% |   83.36% |  83.23% |  83.30% |    71.87% |     82.68%
R5: ThreeKind    |  86.83% |  86.02% |    9.22% |  85.19% |  16.64% |    30.38% |     85.66%
R6: CarMajor     |  89.20% |  91.64% |   20.85% |  94.23% |  34.15% |    35.09% |     94.23%
R7: EmptySeat    |  89.17% |  87.39% |   36.46% |  85.34% |  51.10% |    84.24% |     89.95%
R8: SingleMode   |  92.37% |  86.93% |   76.53% |  78.74% |  77.62% |    63.55% |     77.39%
R9: PersTrans    |  92.63% |  86.24% |   63.94% |  78.01% |  70.28% |    78.00% |     76.01%
R10: SurfTrip    |  93.51% |  94.16% |   29.30% |  94.85% |  44.77% |    49.23% |     94.85%
--------------------------------------------------------------------------------
preprocessings_0.8/od_train_category_counts.pt
Used Rule Components: True
```

---

