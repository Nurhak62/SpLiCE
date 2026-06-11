# COCOLogic End-to-End Joint MLP & Linear Predictor Summary

This artifact describes the design, implementation pipeline, and validation performance of the **Jointly Trained MLP & Linear Rules Predictor (End-to-End)** on CocoLogic dataset splits using CLIP and SigLIP features.

---

## 1. Joint Training Pipeline

To overcome the performance limit of using a frozen pre-trained MLP, we train both the MLP and the Linear Layer jointly (end-to-end) using a multi-task loss. The pipeline works as follows:

```mermaid
graph TD
    A[Dataloader] -->|Split| B[80-dim Concepts]
    A -->|Split| C[23-dim GT Components]
    B --> D[Trainable MLP]
    D -->|Logits| E[MLP Loss L_comp]
    D -->|Logits| F[Sigmoid Activation]
    F -->|Probabilities| G[23-dim Predicted Components]
    B -->|Concat| H[103-dim Augmented Vector]
    G -->|Concat| H
    H --> I[Trainable Linear Layer]
    I -->|Logits| J[Rules Loss L_rules]
    J --> K[Total Joint Loss: L_rules + lambda * L_comp]
```

1. **Feature Splitting**: The dataloader loads the 80 precomputed concepts and the 23-dimensional ground truth rule components from [cocologic_train_final.json](file:///workspaces/SpLiCE/coco/cocologic_train_final.json) and [cocologic_test_final.json](file:///workspaces/SpLiCE/coco/cocologic_test_final.json).
2. **MLP Prediction**: The 80 concepts are fed into a trainable MLP. The MLP outputs logits for the 23 components.
3. **Soft Activation**: The predicted logits are converted to probabilities using a Sigmoid function, keeping the pipeline fully differentiable for joint backpropagation.
4. **Augmentation**: The predicted probabilities are concatenated with the 80 concepts to form a 103-dimensional augmented concept representation.
5. **Linear Prediction**: The trainable Linear Layer maps the 103-dimensional vector to the 10 logic rules.
6. **Multi-Task Optimization**: We calculate a combined loss:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rules}} + \lambda \mathcal{L}_{\text{components}}$$
   - $\mathcal{L}_{\text{rules}}$: BCE loss with logits for the 10 final rules.
   - $\mathcal{L}_{\text{components}}$: BCE loss with logits for the 23 intermediate components.
   - $\lambda$ (`lambda_weight`): Controls how strictly the MLP must align with the ground truth rule components (default: `0.5`).

---

## 2. Supervisor Q&A / Design Decisions

### Q1: Why does joint training perform better than the frozen MLP baseline?
* **Answer**: In the frozen baseline, the MLP is trained completely in isolation to predict rule components, ignoring the final rule prediction task. By training jointly, the MLP is able to adjust its feature representations to directly help the linear layer minimize final rule errors, while the auxiliary loss ($\lambda = 0.5$) keeps the concept bottleneck semantically grounded.
* **Result**: SigLIP's Geometric Mean Balanced Accuracy improved to **88.41%** (from 88.06% in the frozen MLP baseline) and CLIP improved to **88.19%** (from 86.89% in the frozen MLP baseline).

### Q2: What happens if we set $\lambda = 0.0$?
* **Answer**: If $\lambda = 0.0$, the MLP acts as an unconstrained hidden layer (standard deep network). While this might yield slightly higher accuracy, it completely breaks the Concept Bottleneck Model (CBM) framework, as the 23 intermediate outputs will no longer represent the actual logical rule components (e.g. *traffic light + bus*).

### Q3: How are class imbalances handled in the loss?
* **Answer**: Because both rule components (23 channels) and rule labels (10 channels) are highly sparse, we compute separate positive weight vectors (`pos_weight`) for both loss terms based on the training split distribution. This prevents the gradients from being dominated by negative predictions (0s).

---

## 3. Final Joint Training Logs

### SigLIP Features Model

* **Geometric Mean Balanced Accuracy**: **`88.41%`** (Improved from `88.06%`)
* **Macro Mean Precision**: `35.89%`
* **Macro Mean Recall**: `91.61%`
* **Macro Mean F1-Score**: `47.76%`
* **Macro Mean Hard Negatives Accuracy**: `50.61%`


*Auxiliary weight $\lambda = 0.5$, Early stopped at epoch 17 (Val Geom. BalAcc: 88.41%)*


| Rule | BalAcc | Prec | Rec | F1 | HardNegAcc | TP | FP | FN | TN | GT_Pos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R1: SignalRide** | 91.83% | 13.36% | 97.30% | 23.49% | 34.19% | 72 | 467 | 2 | 2959 | 74 |
| **R2: DoubleSrv** | 85.60% | 17.99% | 92.98% | 30.14% | 27.55% | 159 | 725 | 12 | 2604 | 171 |
| **R3: HerdAlone** | 97.03% | 65.54% | 95.87% | 77.85% | 54.17% | 116 | 61 | 5 | 3318 | 121 |
| **R4: DogOrCar** | 86.00% | 60.46% | 85.31% | 70.77% | 86.69% | 575 | 376 | 99 | 2450 | 674 |
| **R5: ThreeKind** | 83.41% | 5.61% | 90.74% | 10.57% | 16.54% | 49 | 824 | 5 | 2622 | 54 |
| **R6: CarMajor** | 83.52% | 13.36% | 83.65% | 23.05% | 22.17% | 87 | 564 | 17 | 2832 | 104 |
| **R7: EmptySeat** | 90.09% | 34.51% | 92.67% | 50.29% | 87.88% | 215 | 408 | 17 | 2860 | 232 |
| **R8: SingleMode** | 84.72% | 47.77% | 89.12% | 62.20% | 10.00% | 524 | 573 | 64 | 2339 | 588 |
| **R9: PersTrans** | 84.69% | 35.86% | 89.51% | 51.21% | 70.50% | 350 | 626 | 41 | 2483 | 391 |
| **R10: SurfTrip** | 98.71% | 64.43% | 98.97% | 78.05% | 96.40% | 96 | 53 | 1 | 3350 | 97 |

---

### CLIP Features Model 

* **Geometric Mean Balanced Accuracy**: **`88.19%`** (Improved from `86.98%`)
* **Macro Mean Precision**: `34.26%`
* **Macro Mean Recall**: `91.24%`
* **Macro Mean F1-Score**: `46.48%`
* **Macro Mean Hard Negatives Accuracy**: `47.95%`


*Auxiliary weight $\lambda = 0.5$, Early stopped at epoch 10 (Val Geom. BalAcc: 88.19%)*

| Rule | BalAcc | Prec | Rec | F1 | HardNegAcc | TP | FP | FN | TN | GT_Pos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R1: SignalRide** | 91.62% | 14.03% | 95.95% | 24.48% | 37.55% | 71 | 435 | 3 | 2991 | 74 |
| **R2: DoubleSrv** | 85.99% | 17.91% | 94.15% | 30.09% | 27.01% | 161 | 738 | 10 | 2591 | 171 |
| **R3: HerdAlone** | 97.13% | 51.75% | 97.52% | 67.62% | 38.89% | 118 | 110 | 3 | 3269 | 121 |
| **R4: DogOrCar** | 85.44% | 59.36% | 84.72% | 69.80% | 86.16% | 571 | 391 | 103 | 2435 | 674 |
| **R5: ThreeKind** | 81.98% | 5.29% | 88.89% | 9.99% | 15.98% | 48 | 859 | 6 | 2587 | 54 |
| **R6: CarMajor** | 84.70% | 14.55% | 84.62% | 24.82% | 22.91% | 88 | 517 | 16 | 2879 | 104 |
| **R7: EmptySeat** | 88.49% | 30.01% | 92.24% | 45.29% | 81.35% | 214 | 499 | 18 | 2769 | 232 |
| **R8: SingleMode** | 84.45% | 49.18% | 87.07% | 62.86% | 0.59% | 512 | 529 | 76 | 2383 | 588 |
| **R9: PersTrans** | 84.63% | 37.93% | 87.21% | 52.87% | 72.76% | 341 | 558 | 50 | 2551 | 391 |
| **R10: SurfTrip** | 99.15% | 62.58% | 100.00% | 76.98% | 96.32% | 97 | 58 | 0 | 3345 | 97 |
