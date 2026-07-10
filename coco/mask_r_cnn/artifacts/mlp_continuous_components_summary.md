# MLP Rule Components Predictor (Continuous Features) Summary

- **Input**: 80 Continuous Concept features (sum of detector scores)
- **Output**: 23 Rule Components
- **Model Save Path**: `preprocessings_rf_detr_calibrated/mlp_components.pth`
- **Best Epoch**: 13
- **Mean Balanced Accuracy (Test)**: 95.22%

## Per-Component Final Test Metrics

| Component Name | Accuracy | Balanced Accuracy | Precision | Recall | F1-Score |
| --- | --- | --- | --- | --- | --- |
| **Rule 1 – Signal and Ride / P1** | 94.43% | 95.13% | 10.60% | 95.83% | 19.09% |
| **Rule 1 – Signal and Ride / P2** | 95.54% | 94.92% | 17.65% | 94.29% | 29.73% |
| **Rule 1 – Signal and Ride / P3** | 96.57% | 93.96% | 15.11% | 91.30% | 25.93% |
| **Rule 2 – Double Serving / P1** | 88.54% | 93.65% | 21.72% | 99.11% | 35.63% |
| **Rule 2 – Double Serving / P2** | 96.97% | 95.99% | 15.32% | 95.00% | 26.39% |
| **Rule 2 – Double Serving / P3** | 98.14% | 93.99% | 36.46% | 89.74% | 51.85% |
| **Rule 3 – Herd Alone / P1** | 98.97% | 98.45% | 57.32% | 97.92% | 72.31% |
| **Rule 3 – Herd Alone / P2** | 99.49% | 99.74% | 70.00% | 100.00% | 82.35% |
| **Rule 3 – Herd Alone / P3** | 99.69% | 99.84% | 73.81% | 100.00% | 84.93% |
| **Rule 4 – Dog or Car / P1** | 98.34% | 96.12% | 75.51% | 93.67% | 83.62% |
| **Rule 4 – Dog or Car / P2** | 96.00% | 95.25% | 81.54% | 94.19% | 87.41% |
| **Rule 5 – Three of a Kind / P1** | 92.17% | 92.09% | 7.80% | 92.00% | 14.38% |
| **Rule 5 – Three of a Kind / P2** | 88.29% | 92.38% | 6.41% | 96.55% | 12.02% |
| **Rule 6 – Car Majority / P1** | 90.91% | 93.45% | 24.15% | 96.15% | 38.61% |
| **Rule 7 – Empty Seat / P1** | 96.71% | 95.30% | 40.86% | 93.83% | 56.93% |
| **Rule 7 – Empty Seat / P2** | 93.91% | 93.29% | 46.79% | 92.59% | 62.17% |
| **Rule 8 – Single Mode Traffic / P1** | 95.14% | 93.61% | 29.61% | 92.00% | 44.81% |
| **Rule 8 – Single Mode Traffic / P2** | 98.51% | 96.83% | 61.60% | 95.06% | 74.76% |
| **Rule 8 – Single Mode Traffic / P3** | 95.40% | 94.20% | 70.97% | 92.70% | 80.39% |
| **Rule 8 – Single Mode Traffic / P4** | 94.17% | 95.73% | 26.81% | 97.37% | 42.05% |
| **Rule 9 – Personal Transport / P1** | 94.54% | 94.67% | 28.08% | 94.81% | 43.32% |
| **Rule 9 – Personal Transport / P2** | 94.11% | 92.46% | 61.74% | 90.45% | 73.39% |
| **Rule 10 – Surf Trip / P1** | 99.09% | 99.03% | 75.59% | 98.97% | 85.71% |
