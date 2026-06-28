# MLP Rule Components Predictor (Continuous Features) Summary

- **Input**: 80 Continuous Concept features (sum of detector scores)
- **Output**: 23 Rule Components
- **Model Save Path**: `preprocessings_raw/mlp_components.pth`
- **Best Epoch**: 16
- **Mean Balanced Accuracy (Test)**: 94.03%

## Per-Component Final Test Metrics

| Component Name | Accuracy | Balanced Accuracy | Precision | Recall | F1-Score |
| --- | --- | --- | --- | --- | --- |
| **Rule 1 – Signal and Ride / P1** | 97.06% | 96.45% | 18.40% | 95.83% | 30.87% |
| **Rule 1 – Signal and Ride / P2** | 96.57% | 95.44% | 21.85% | 94.29% | 35.48% |
| **Rule 1 – Signal and Ride / P3** | 96.23% | 98.10% | 14.84% | 100.00% | 25.84% |
| **Rule 2 – Double Serving / P1** | 92.80% | 90.67% | 29.29% | 88.39% | 44.00% |
| **Rule 2 – Double Serving / P2** | 98.49% | 94.27% | 26.09% | 90.00% | 40.45% |
| **Rule 2 – Double Serving / P3** | 97.34% | 92.32% | 27.87% | 87.18% | 42.24% |
| **Rule 3 – Herd Alone / P1** | 99.49% | 95.63% | 75.86% | 91.67% | 83.02% |
| **Rule 3 – Herd Alone / P2** | 99.63% | 98.64% | 77.36% | 97.62% | 86.32% |
| **Rule 3 – Herd Alone / P3** | 99.29% | 99.64% | 55.36% | 100.00% | 71.26% |
| **Rule 4 – Dog or Car / P1** | 97.17% | 94.90% | 62.66% | 92.41% | 74.68% |
| **Rule 4 – Dog or Car / P2** | 94.31% | 94.02% | 74.42% | 93.60% | 82.92% |
| **Rule 5 – Three of a Kind / P1** | 92.86% | 90.45% | 8.18% | 88.00% | 14.97% |
| **Rule 5 – Three of a Kind / P2** | 90.94% | 90.30% | 7.65% | 89.66% | 14.09% |
| **Rule 6 – Car Majority / P1** | 89.54% | 93.68% | 21.89% | 98.08% | 35.79% |
| **Rule 7 – Empty Seat / P1** | 94.89% | 92.56% | 29.92% | 90.12% | 44.92% |
| **Rule 7 – Empty Seat / P2** | 92.23% | 87.66% | 39.49% | 82.54% | 53.42% |
| **Rule 8 – Single Mode Traffic / P1** | 96.69% | 91.79% | 38.01% | 86.67% | 52.85% |
| **Rule 8 – Single Mode Traffic / P2** | 97.80% | 95.26% | 51.37% | 92.59% | 66.08% |
| **Rule 8 – Single Mode Traffic / P3** | 92.31% | 91.86% | 57.73% | 91.29% | 70.73% |
| **Rule 8 – Single Mode Traffic / P4** | 95.60% | 95.82% | 32.59% | 96.05% | 48.67% |
| **Rule 9 – Personal Transport / P1** | 96.49% | 92.49% | 37.36% | 88.31% | 52.51% |
| **Rule 9 – Personal Transport / P2** | 92.57% | 92.47% | 55.13% | 92.36% | 69.05% |
| **Rule 10 – Surf Trip / P1** | 98.69% | 98.32% | 68.35% | 97.94% | 80.51% |
