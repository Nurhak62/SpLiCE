# COCOLogic Augmented Linear Rules Predictor Summary

This artifact describes the design, implementation pipeline, and validation performance of the **Augmented Linear Rules Predictor** trained for **100 epochs** on CocoLogic dataset splits using precomputed CLIP and SigLIP concept bottleneck features.

---

## 1. Pipeline Architecture

To allow a standard linear layer to solve non-linear logical rule prediction, we augment the input representation using intermediate predicted rule components. The pipeline operates as follows:

```mermaid
graph TD
    A[Image & Text concept similarities] --> B[80-dim Bottleneck Features]
    B --> C[Frozen Pre-Trained MLP]
    C -->|Logits| D[Sigmoid Activation]
    D -->|Rule Component Probs| E[23-dim Pred Components]
    B -->|Concat| F[103-dim Augmented Vector]
    E -->|Concat| F
    F --> G[Trainable Linear Layer]
    G -->|Outputs| H[10 Logic Rules Predictions]
```

1. **Feature Loading**: The dataloader reads the 80 precomputed concept features (similarities) representing standard COCO object classes.
2. **MLP Inference**: These 80 features are passed through a frozen, pre-trained MLP model ([mlp_components.py](file:///workspaces/SpLiCE/coco/mlp_components.py)) to predict the 23 logical rule components.
3. **Feature Augmentation**: The 23 predicted component probabilities (after sigmoid activation) are concatenated with the original 80 concept features, forming a **103-dimensional** augmented input vector.
4. **Linear Prediction**: The 103-dimensional vector is fed into a single trainable Linear Layer model that outputs predictions for the **10 logic rules**.

---

## 2. Supervisor Q&A / Design Decisions

Here are explanations for key design decisions to assist in discussions with your supervisor:

### Q1: Why is the MLP frozen during linear layer training?
* **Answer**: Freezing the MLP preserves the **interpretability and semantic alignment** of the intermediate rule components. If we trained the network end-to-end, the MLP weights would drift to minimize the final rules loss. Consequently, the 23 intermediate outputs would lose their definitions as logical components (e.g., *traffic light + bicycle*) and become arbitrary hidden features, defeating the purpose of Concept Bottleneck Models (CBMs).

### Q2: Why use continuous Sigmoid probabilities rather than thresholded binary values (0 or 1)?
* **Answer**: Continuous activations (values in `[0, 1]`) preserve **confidence and uncertainty information** about concept presence. Thresholding to hard binary values destroys this signal and makes it harder for the linear layer to balance weak activations.

### Q3: How do we handle class imbalance?
* **Answer**: Many rules are active in less than 5% of the samples. We compute **positive class weights** ($pos\_weight = \frac{negatives}{positives}$) on the training set. This is passed to PyTorch's `BCEWithLogitsLoss` to penalize false negatives more heavily, ensuring the linear model learns to predict positive cases.

---

## 3. Final Logs (100 Epochs Training)

### Scenario A: SigLIP Features Model (Val Split - 3500 samples)

* **Macro Mean Accuracy**: `85.99%`
* **Macro Mean Balanced Accuracy**: `88.51%`
* **Macro Mean Precision**: `34.53%`
* **Macro Mean Recall**: `91.43%`
* **Macro Mean F1-Score**: `46.94%`
* **Macro Mean Hard Negatives Accuracy**: `48.56%`
* **Geometric Mean Balanced Accuracy**: `88.33%`

| Rule | BalAcc | Prec | Rec | F1 | HardNegAcc | TP | FP | FN | TN | GT_Pos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R1: SignalRide** | 92.40% | 14.40% | 97.30% | 25.09% | 33.20% | 72 | 428 | 2 | 2998 | 74 |
| **R2: DoubleSrv** | 86.11% | 19.04% | 92.40% | 31.57% | 30.11% | 158 | 672 | 13 | 2657 | 171 |
| **R3: HerdAlone** | 97.55% | 51.97% | 98.35% | 68.00% | 37.50% | 119 | 110 | 2 | 3269 | 121 |
| **R4: DogOrCar** | 85.23% | 59.70% | 83.98% | 69.79% | 86.48% | 566 | 382 | 108 | 2444 | 674 |
| **R5: ThreeKind** | 81.33% | 5.60% | 85.19% | 10.50% | 18.80% | 46 | 776 | 8 | 2670 | 54 |
| **R6: CarMajor** | 84.70% | 13.39% | 86.54% | 23.20% | 22.41% | 90 | 582 | 14 | 2814 | 104 |
| **R7: EmptySeat** | 89.89% | 35.87% | 91.38% | 51.52% | 88.81% | 212 | 379 | 20 | 2889 | 232 |
| **R8: SingleMode** | 83.86% | 44.80% | 90.14% | 59.85% | 1.76% | 530 | 653 | 58 | 2259 | 588 |
| **R9: PersTrans** | 84.87% | 36.75% | 89.00% | 52.02% | 70.27% | 348 | 599 | 43 | 2510 | 391 |
| **R10: SurfTrip** | 99.19% | 63.82% | 100.00% | 77.91% | 96.24% | 97 | 55 | 0 | 3348 | 97 |

---

### Scenario B: CLIP Features Model (Val Split - 3500 samples)

* **Macro Mean Balanced Accuracy**: `87.18%`
* **Macro Mean Precision**: `31.62%`
* **Macro Mean Recall**: `90.85%`
* **Macro Mean F1-Score**: `44.00%`
* **Macro Mean Hard Negatives Accuracy**: `44.90%`
* **Geometric Mean Balanced Accuracy**: `86.98%`

| Rule | Acc | BalAcc | Prec | Rec | F1 | HardNegAcc | TP | FP | FN | TN | GT_Pos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R1: SignalRide** | 84.29% | 89.99% | 11.49% | 95.95% | 20.52% | 26.68% | 71 | 547 | 3 | 2879 | 74 |
| **R2: DoubleSrv** | 80.60% | 85.92% | 19.10% | 91.81% | 31.62% | 31.57% | 157 | 665 | 14 | 2664 | 171 |
| **R3: HerdAlone** | 96.29% | 97.28% | 48.18% | 98.35% | 64.67% | 29.17% | 119 | 128 | 2 | 3251 | 121 |
| **R4: DogOrCar** | 83.09% | 83.82% | 53.85% | 85.01% | 65.94% | 82.63% | 573 | 491 | 101 | 2335 | 674 |
| **R5: ThreeKind** | 77.74% | 80.49% | 5.52% | 83.33% | 10.36% | 20.86% | 45 | 770 | 9 | 2676 | 54 |
| **R6: CarMajor** | 78.11% | 82.20% | 10.69% | 86.54% | 19.03% | 15.52% | 90 | 752 | 14 | 2644 | 104 |
| **R7: EmptySeat** | 87.91% | 88.12% | 34.11% | 88.36% | 49.22% | 81.35% | 205 | 396 | 27 | 2872 | 232 |
| **R8: SingleMode** | 77.66% | 82.03% | 42.15% | 88.61% | 57.13% | 0.00% | 521 | 715 | 67 | 2197 | 588 |
| **R9: PersTrans** | 77.09% | 82.97% | 31.64% | 90.54% | 46.89% | 65.68% | 354 | 766 | 37 | 2344 | 391 |
| **R10: SurfTrip** | 98.11% | 99.03% | 59.51% | 100.00% | 74.62% | 95.50% | 97 | 66 | 0 | 3337 | 97 |
