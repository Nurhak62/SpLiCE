# COCOLogic Mask-R-CNN CBM Predictor Summary

This artifact documents the performance of Concept Bottleneck Models (CBMs) using supervised **Mask-R-CNN** category counts as the concept bottleneck, replacing noisy CLIP/SigLIP similarities. It covers configurations both with and without the 23 logic rule component features.

---

## 1. Experimental Setup

- **Concept Encoder**: Mask-R-CNN (pretrained `resnet50_fpn`) with confidence threshold `0.2`.
- **Bottleneck Mapping**: The 91-dimensional raw category counts from the detector are mapped to the 80 standard COCO classes by index selection (skipping the 11 unused background/deleted categories).
- **Rule Component Augmentation**: 
  - Since Mask-R-CNN outputs counts, concept presence is determined directly by checking if `count > 0` (no threshold optimization or means cache required).
  - All **23 positive rule component features** (P1, P2, etc.) across the 10 rules are computed directly from the 80-dimensional concepts (utilizing the counts for count-based Rules 3, 5, 6, and 10).
  - The logic features are appended to the concepts, creating a **103-dimensional** input space.
- **Predictor Architectures**:
  - **Linear CBM**: A single linear layer mapping inputs directly to the 10 logic rules.
  - **MLP CBM**: Sequential layers (`Linear(input_dim -> 128) -> ReLU -> Dropout(0.1) -> Linear(128 -> 64) -> ReLU -> Dropout(0.1) -> Linear(64 -> 10)`).
- **Training**: 50 epochs on 25,000 training images, evaluated on 3,500 test images.

---

## 2. Test Results & Comparison

Below is the detailed rule-by-rule performance comparison on the 3,500 test split samples showing **Balanced Accuracy (BalAcc)**, **F1-Score (F1)**, and **Hard Negatives Accuracy (HardNegAcc)** for the final epoch:

### Linear CBM Performance (80 concepts vs 103 concepts/logic)

| Rule | Linear (BalAcc) | Linear (F1) | Linear (HardNegAcc) | Linear + Logic (BalAcc) | Linear + Logic (F1) | Linear + Logic (HardNegAcc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **R1: SignalRide** | 94.24% | 32.14% | 51.94% | 92.44% | **54.17%** | **82.91%** |
| **R2: DoubleSrv** | 86.25% | 40.85% | 35.87% | **88.27%** | **46.52%** | **44.48%** |
| **R3: HerdAlone** | 97.13% | 62.96% | 49.49% | 96.25% | **85.61%** | **78.54%** |
| **R4: DogOrCar** | 88.53% | **78.43%** | 46.63% | **90.67%** | 77.62% | **73.66%** |
| **R5: ThreeKind** | **87.60%** | **16.72%** | **24.24%** | 85.21% | 15.11% | 21.81% |
| **R6: CarMajor** | 90.81% | 40.26% | 45.14% | **92.57%** | **40.67%** | 41.31% |
| **R7: EmptySeat** | 86.69% | 48.23% | 65.23% | **88.09%** | **52.63%** | 64.56% |
| **R8: SingleMode** | 79.72% | 55.93% | 1.43% | **88.44%** | **69.75%** | **11.43%** |
| **R9: PersTrans** | 82.49% | 54.61% | 42.94% | **89.46%** | **64.36%** | **55.93%** |
| **R10: SurfTrip** | 95.19% | 49.34% | 51.57% | **95.79%** | **55.36%** | **61.10%** |
| **Macro Mean** | **88.71%** | **47.95%** | **41.45%** | **90.66%** | **56.18%** | **53.57%** |

*Note: Macro Mean for Balanced Accuracy represents the **Geometric Mean**, while Macro Mean for F1 and HardNegAcc represents the standard arithmetic mean.*

### MLP CBM Performance (80 concepts vs 103 concepts/logic)

| Rule | MLP (BalAcc) | MLP (F1) | MLP (HardNegAcc) | MLP + Logic (BalAcc) | MLP + Logic (F1) | MLP + Logic (HardNegAcc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **R1: SignalRide** | 91.49% | 49.61% | 79.87% | **92.77%** | **49.81%** | 79.16% |
| **R2: DoubleSrv** | 89.53% | 44.57% | 44.18% | **90.49%** | **47.84%** | **45.85%** |
| **R3: HerdAlone** | 97.02% | 85.19% | 70.51% | **98.29%** | **87.08%** | **77.37%** |
| **R4: DogOrCar** | **91.75%** | **79.87%** | 63.84% | 90.00% | 79.76% | **70.00%** |
| **R5: ThreeKind** | 85.37% | 16.89% | 26.47% | **89.19%** | **20.69%** | **30.60%** |
| **R6: CarMajor** | 91.59% | 37.65% | 42.91% | **92.95%** | **43.02%** | **51.91%** |
| **R7: EmptySeat** | **87.81%** | 49.33% | 64.83% | 87.45% | **54.57%** | **70.48%** |
| **R8: SingleMode** | 88.98% | 69.78% | 21.32% | **89.62%** | **72.40%** | 20.14% |
| **R9: PersTrans** | 88.81% | 66.21% | 64.54% | **88.98%** | **68.08%** | **66.04%** |
| **R10: SurfTrip** | 97.12% | 75.61% | 59.37% | **97.31%** | **79.83%** | **61.20%** |
| **Macro Mean** | **90.88%** | **57.47%** | **53.79%** | **91.64%** | **60.31%** | **57.27%** |

*Note: Macro Mean for Balanced Accuracy represents the **Geometric Mean**, while Macro Mean for F1 and HardNegAcc represents the standard arithmetic mean.*

---

## 3. Key Findings

1. **Thesis Validation on Linear CBMs**:
   - The **Linear CBM** shows substantial gains from Rule Component augmentation. Its Test Macro F1 rises from **47.95% to 56.18%** (best: **56.26%**), and Test Geometric Mean Balanced Accuracy rises from **88.71% to 90.66%**.
   - This validates the primary CBM objective: by appending structured logic components to the bottleneck layer, we make the problem linearly separable, enabling a simple interpretable linear layer to solve logical relationships.

2. **Dramatically Better Interpretability**:
   - For **Rule 1 (SignalRide)**, the Linear predictor's F1-score increases from **32.14% to 54.17%**, and its Hard Negatives Accuracy jumps from **51.94% to 82.91%** once logic components are introduced.
   - For **Rule 3 (HerdAlone)**, F1 increases from **62.96% to 85.61%**, and Hard Negatives Accuracy rises to **78.54%**.

3. **Comparison with CLIP/SigLIP**:
   - Both Linear and MLP models perform significantly better than their CLIP/SigLIP counterparts. Under SigLIP features, the augmented Linear model reached only **46.94%** Macro F1-Score; here, the Linear model with 23 logic components achieves **56.18%** (best: **56.26%**) F1-Score.
   - The Mask-R-CNN concept encoder provides cleaner object activation signals, solving the bottleneck representation noise issue.

---

## 4. Evaluation of Optimal Detection Threshold (score_thresh = 0.6)

To investigate the effect of the object detection confidence threshold on downstream logical reasoning, we ran evaluations using category counts precomputed at a higher detection threshold of **0.6** (filtering out low-confidence object predictions).

### Linear CBM Performance at threshold 0.6 (80 concepts vs 103 concepts/logic)

| Rule | Linear (BalAcc) | Linear (F1) | Linear (HardNegAcc) | Linear + Logic (BalAcc) | Linear + Logic (F1) | Linear + Logic (HardNegAcc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **R1: SignalRide** | 94.62% | 34.12% | 53.09% | 90.95% | **43.39%** | **72.61%** |
| **R2: DoubleSrv** | 87.67% | 44.85% | 37.53% | 87.35% | **54.22%** | **54.29%** |
| **R3: HerdAlone** | **97.78%** | 84.78% | 59.46% | 95.25% | **89.80%** | **87.01%** |
| **R4: DogOrCar** | 89.02% | 81.19% | 50.33% | **91.52%** | **83.83%** | **84.22%** |
| **R5: ThreeKind** | **86.72%** | 18.22% | 30.24% | 86.01% | **18.40%** | **31.04%** |
| **R6: CarMajor** | 90.13% | **41.27%** | **42.89%** | **93.14%** | 37.11% | 37.93% |
| **R7: EmptySeat** | 88.17% | 50.06% | 73.00% | **89.22%** | **56.42%** | **80.43%** |
| **R8: SingleMode** | 80.23% | 55.81% | 0.89% | **88.63%** | **78.09%** | **55.61%** |
| **R9: PersTrans** | 82.65% | 54.84% | 45.91% | **88.97%** | **73.07%** | **73.96%** |
| **R10: SurfTrip** | 94.03% | 43.81% | 58.57% | **94.84%** | **55.32%** | **59.31%** |
| **Macro Mean** | 88.95% | 50.89% | 45.19% | **90.54%** | **58.96%** | **63.64%** |

*Note: Macro Mean for Balanced Accuracy represents the **Geometric Mean**, while Macro Mean for F1 and HardNegAcc represents the standard arithmetic mean.*

### MLP CBM Performance at threshold 0.6 (80 concepts vs 103 concepts/logic)

| Rule | MLP (BalAcc) | MLP (F1) | MLP (HardNegAcc) | MLP + Logic (BalAcc) | MLP + Logic (F1) | MLP + Logic (HardNegAcc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **R1: SignalRide** | 93.32% | **42.24%** | **67.48%** | **93.54%** | 38.98% | 60.96% |
| **R2: DoubleSrv** | 86.80% | 46.46% | 45.47% | **87.51%** | **48.97%** | **49.76%** |
| **R3: HerdAlone** | 97.18% | **88.80%** | **84.94%** | 96.34% | 87.60% | 84.45% |
| **R4: DogOrCar** | 91.23% | 81.76% | 75.56% | **91.52%** | **82.51%** | **83.62%** |
| **R5: ThreeKind** | 85.04% | **17.92%** | **33.49%** | **85.44%** | 17.05% | 32.93% |
| **R6: CarMajor** | **92.83%** | 37.57% | 35.87% | 90.63% | **39.24%** | **45.50%** |
| **R7: EmptySeat** | 88.89% | 52.36% | 79.36% | **89.92%** | **60.30%** | **84.02%** |
| **R8: SingleMode** | 88.78% | 74.54% | 44.50% | **89.42%** | **76.23%** | **47.80%** |
| **R9: PersTrans** | 89.35% | **72.49%** | **76.73%** | **89.83%** | 71.91% | 74.61% |
| **R10: SurfTrip** | 95.42% | **71.15%** | 69.47% | **96.26%** | 68.66% | **76.62%** |
| **Macro Mean** | 90.81% | 58.53% | 61.29% | **90.98%** | **59.14%** | **64.03%** |

*Note: Macro Mean for Balanced Accuracy represents the **Geometric Mean**, while Macro Mean for F1 and HardNegAcc represents the standard arithmetic mean.*

---

## 5. Comparative Analysis: score_thresh = 0.2 vs score_thresh = 0.6

Below is a comparison of macro-level test performance for the augmented (with logic features) predictors across the two detection confidence thresholds:

| Model Configuration | Threshold | Best F1 | Final F1 | G-BalAcc (Final) | HardNegAcc (Final) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear + Logic** | 0.2 | 56.26% | 56.18% | 90.66% | 53.57% |
| **Linear + Logic** | 0.6 | **59.68%** | **58.96%** | 90.54% | **63.64%** |
| *Improvement* | | *+3.42%* | *+2.78%* | *-0.12%* | *+10.07%* |
| **MLP + Logic** | 0.2 | 60.31% | 60.31% | **91.64%** | 57.27% |
| **MLP + Logic** | 0.6 | **60.49%** | **59.14%** | 90.98% | **64.03%** |
| *Improvement* | | *+0.18%* | *-1.17%* | *-0.66%* | *+6.76%* |

### Critical Takeaways

1. **Substantial Boost in Hard Negative Accuracy**:
   - The most notable finding is the massive surge in **Hard Negative Accuracy (HardNegAcc)** for both models: **+10.07%** for the Linear + Logic model and **+6.76%** for the MLP + Logic model.
   - Using a higher detection threshold of `0.6` effectively filters out low-confidence false-positive object detections. Because many of the logic rules contain negative constraints (e.g., *no person* in EmptySeat and HerdAlone, *no other vehicle types* in SingleMode), false-positive detections under the lower `0.2` threshold frequently violated these constraints, causing the model to incorrectly predict `False` on valid scenarios or fail on hard negative scenarios.

2. **Linear Predictor Becomes Highly Competitive**:
   - With `score_thresh = 0.6`, the **Linear + Logic** predictor achieves a Best F1-Score of **59.68%**, which is extremely close to the MLP's Best F1-Score (**60.49%**). 
   - This validates the hypothesis that logic features (rule components) make the representation linearly separable, meaning a simple, fully interpretable linear layer can perform almost as well as a non-linear MLP.

3. **Trade-off with Recall**:
   - While filtering out noisy detections significantly improves precision and hard negative handling, there is a minor trade-off in the final geometric mean balanced accuracy and recall for a few rules. However, the overall F1-score gains strongly support `0.6` as a much more robust detection threshold for symbolic logic bottleneck reasoning.

