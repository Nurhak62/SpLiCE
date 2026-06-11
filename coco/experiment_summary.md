# COCOLogic Experiment Summary and Report

This report summarizes the experimental findings, performance metrics, architectures, and evaluations of Concept Bottleneck Models (CBMs) combined with logic rules on the COCOLogic dataset.

---

## 1. Rule 1 Threshold Optimization (7D Model)
**Rule 1 ("Signal and Ride")** is defined as: `traffic light` AND one of `{bicycle, bus, train}`. 
We evaluated a linear predictor trained on the **7-dimensional augmented vector** consisting of the 4 raw continuous concept similarities and the 3 binarized logic components:
$$\mathbf{x}_{\text{7D}} = [c_{\text{traffic light}}, c_{\text{bicycle}}, c_{\text{bus}}, c_{\text{train}}, r1\_p1, r1\_p2, r1\_p3]$$

### Key Results
* **Best Global Percentile Threshold**: Optimized at the **90.0% percentile** of training activations, achieving **81.11% Balanced Accuracy** on the validation set.
* **Global Percentile 90 (Fixed Baseline)**: Achieved **81.08% Balanced Accuracy** (Sensitivity/TPR: 79.7%, Specificity/TNR: 82.4%, Hard Negative Accuracy: 35.2%).
* **Best Global Scalar Threshold**: Optimized at a threshold value of **0.080**, achieving **81.03% Balanced Accuracy** (Sensitivity/TPR: 86.5%, Specificity/TNR: 75.6%, Hard Negative Accuracy: 26.5%).

### Determination and Optimization Metric
* **How it was determined**: We performed a grid search over global percentiles (from 50% to 95%) and global scalar thresholds (from 0.05 to 0.25) using the training split features. For each candidate threshold, we trained a linear model on the resulting 7D features and evaluated its performance on the validation split (3,500 samples).
* **Metric optimized**: The grid search directly optimized **Balanced Accuracy** (the average of Sensitivity/True Positive Rate and Specificity/True Negative Rate). F1-Score was not directly optimized in this grid search.

---

## 2. 80-Class Concept Prediction Accuracy (CLIP vs. SigLIP)
We evaluated the baseline accuracy of predicting the 80 standard COCO object classes (concepts) using CLIP and SigLIP features. 

### Determination and Optimization
To determine the best concept thresholds, decision boundaries were optimized for each of the 80 concepts individually on the train set (25,000 images) using grid search. Macro-averaged performance was then evaluated on the validation split (3,500 images) across three optimization targets.

### Evaluation Results (Macro-Average over 80 Concepts)

#### CLIP (ViT-B/32)
| Optimization Target | Split | Accuracy | Balanced Accuracy | F1-Score | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **F1-Score** | Train | 94.89% | 73.22% | 49.45% | 52.36% | 50.67% |
| | Val | 94.29% | 73.97% | **50.67%** | 52.79% | 52.88% |
| **Balanced Accuracy** | Train | 84.89% | 81.96% | 28.64% | 19.83% | 78.84% |
| | Val | 82.82% | **81.78%** | 29.38% | 19.82% | 80.78% |
| **Standard Accuracy** | Train | 96.90% | 66.54% | 41.12% | 74.92% | 34.05% |
| | Val | 96.72% | 66.74% | 41.90% | 69.84% | 34.61% |

#### SigLIP (ViT-B/16-SigLIP2)
| Optimization Target | Split | Accuracy | Balanced Accuracy | F1-Score | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **F1-Score** | Train | 96.92% | 80.06% | 63.60% | 68.51% | 62.09% |
| | Val | 96.50% | 81.36% | **65.03%** | 69.18% | 65.13% |
| **Balanced Accuracy** | Train | 89.58% | 88.43% | 40.13% | 29.84% | 87.21% |
| | Val | 88.35% | **88.53%** | 41.82% | 31.16% | 88.72% |
| **Standard Accuracy** | Train | 97.65% | 74.29% | 57.45% | 83.34% | 49.03% |
| | Val | 97.54% | 75.85% | 60.50% | 82.37% | 52.21% |

* **Insight**: **SigLIP is significantly superior to CLIP**, outperforming CLIP by **+14.36% absolute F1-Score** (65.03% vs. 50.67%) and **+6.75% absolute Balanced Accuracy** (88.53% vs. 81.78%) on the validation set. Standard Accuracy is highly misleading due to class sparsity (object absence) and should not be used as the primary metric.

---

## 3. MLP and Augmented Linear Predictor Experiments

### MLP Training for Rule Components (23 Components)
An MLP was trained to predict the 23 intermediate logical rule components from the 80-dimensional CLIP/SigLIP concept similarities. 

* **MLP Architecture**:
  * **Input Layer**: 80-dimensional concept bottleneck vector.
  * **Hidden Layer 1**: Fully connected (size 256) $\rightarrow$ Batch Normalization $\rightarrow$ ReLU activation $\rightarrow$ Dropout (0.1).
  * **Hidden Layer 2**: Fully connected (size 128) $\rightarrow$ Batch Normalization $\rightarrow$ ReLU activation $\rightarrow$ Dropout (0.1).
  * **Output Layer**: Fully connected (size 23) outputting logits, trained using `nn.BCEWithLogitsLoss` with positive class weights (`pos_weight`) to handle sparsity.
* **Component Prediction Results (Test Split)**:
  * **SigLIP Features**:
    * **Default Threshold (0.5)**: Accuracy = 91.15%, Balanced Accuracy = **91.16%**, Precision = 28.25%, Recall = **91.11%**, F1 Score = 39.58%, Geometric Mean BalAcc = 91.14%.
    * **Train-Optimized (No Leakage)**: Accuracy = **96.54%**, Balanced Accuracy = 82.75%, Precision = **47.95%**, Recall = 68.00%, F1 Score = **53.64%**, Geometric Mean BalAcc = 82.34%.
    * **Test-Optimized (Upper Bound)**: Accuracy = 97.31%, Balanced Accuracy = 80.39%, Precision = 56.03%, Recall = 62.57%, F1 Score = 57.72%, Geometric Mean BalAcc = 79.60%.
  * **CLIP Features**:
    * **Default Threshold (0.5)**: Accuracy = 87.42%, Balanced Accuracy = **88.40%**, Precision = 22.68%, Recall = **89.64%**, F1 Score = 33.12%, Geometric Mean BalAcc = 88.19%.
    * **Train-Optimized (No Leakage)**: Accuracy = **95.62%**, Balanced Accuracy = 80.56% , Precision = **40.86%**, Recall = 64.55%, F1 Score = **47.97%**, Geometric Mean BalAcc = 80.09%.
    * **Test-Optimized (Upper Bound)**: Accuracy = 96.38%, Balanced Accuracy = 77.90%, Precision = 48.78%, Recall = 58.51%, F1 Score = 51.32%, Geometric Mean BalAcc = 77.27%.

### Augmented Linear Predictor Results (103D Input)
We concatenated the 80 raw concepts and the 23 predicted component probabilities (from the frozen MLP) to form a **103-dimensional** augmented input vector, which was fed to a trainable Linear Layer to predict the 10 final rules.

* **SigLIP Features Model (Val Split)**:
  * Macro Mean Accuracy: **85.99%**
  * Macro Mean Balanced Accuracy: **88.51%**
  * Macro Mean Precision: **34.53%**
  * Macro Mean Recall: **91.43%**
  * Macro Mean F1-Score: **46.94%**
  * Macro Mean Hard Negatives Accuracy: **48.56%**
  * Geometric Mean Balanced Accuracy: **88.33%**
* **CLIP Features Model (Val Split)**:
  * Macro Mean Accuracy: **84.09%**
  * Macro Mean Balanced Accuracy: **87.18%**
  * Macro Mean Precision: **31.62%**
  * Macro Mean Recall: **90.85%**
  * Macro Mean F1-Score: **44.00%**
  * Macro Mean Hard Negatives Accuracy: **44.90%**
  * Geometric Mean Balanced Accuracy: **86.98%**

### End-to-End Joint Training vs. Frozen MLP
* **How it differs**: In the frozen baseline, the MLP is pre-trained in isolation, meaning it only learns to fit the component labels. In the end-to-end (joint) pipeline, the MLP and the final Linear Layer are trained together using a multi-task loss:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rules}} + \lambda \mathcal{L}_{\text{components}}$$
  where $\lambda = 0.5$ acts as an auxiliary regularization weight. This allows the MLP's hidden features to adapt to the downstream rule classification while keeping the bottleneck grounded in the logical concepts.
* **Results of Joint Training (Val Split)**:
  * **SigLIP features**: Geometric Mean Balanced Accuracy improved to **88.41%** (from 88.33% in frozen baseline / 88.06% standard baseline) and F1-score rose to **47.76%** (from 46.94%).
  * **CLIP features**: Geometric Mean Balanced Accuracy improved to **88.19%** (from 86.98%) and F1-score rose to **46.48%** (from 44.00%).

---

## 4. SpLiCE Sparse Bottlenecks Experiments
SpLiCE sparse concept bottleneck features (15,001-dimensional sparse dictionary representations) were evaluated under two $L_1$ penalty settings: $L_1 = 0.15$ and $L_1 = 0.25$.

### Joint End-to-End Predictor Performance (Val Split)
| Rule | SpLiCE $L_1 = 0.15$ | SpLiCE $L_1 = 0.25$ |
| :--- | :---: | :---: |
| **R1: SignalRide** | 91.01% | 90.07% |
| **R2: DoubleSrv** | 81.98% | 81.07% |
| **R3: HerdAlone** | 97.78% | 96.35% |
| **R4: DogOrCar** | 78.93% | 77.63% |
| **R5: ThreeKind** | 81.45% | 78.27% |
| **R6: CarMajor** | 80.32% | 78.74% |
| **R7: EmptySeat** | 84.11% | 82.92% |
| **R8: SingleMode** | 78.13% | 77.98% |
| **R9: PersTrans** | 76.81% | 76.36% |
| **R10: SurfTrip** | 98.98% | 98.84% |
| **Geometric Mean Balanced Accuracy** | **84.62%** | **83.47%** |
| **Macro Mean F1-Score** | **44.93%** | **43.52%** |
| **Macro Mean Hard Negatives Acc** | **52.71%** | **54.04%** |

### Limitations of SpLiCE
1. **Sparsity vs. Information capacity**: The strict $L_1$ penalty zeros out weak similarities to improve interpretability, but this acts as an information bottleneck that discards weak but useful concept signals. This is evidenced by the drop in Geometric Mean Balanced Accuracy from **84.62%** ($L_1=0.15$) to **83.47%** ($L_1=0.25$) as sparsity increases.
2. **Cascading Failures on Logic Rules**: Complex multi-concept rules (like Rule 1: Signal and Ride) fail when any of their constituent concepts are zeroed out. If the weak presence of `bicycle` or `bus` is thresholded to 0 by SpLiCE, the logical AND gate cannot activate.
3. **Contextual Signal Loss**: Dense similarity models (SigLIP/CLIP) still achieve superior accuracy (approx. **+3.5%** Geometric Mean Balanced Accuracy improvement) because they preserve low-level contextual signals that assist intermediate MLP training.

---

## 5. Answers to Open Questions

### Question 1: Were the Best Thresholds for Concept Prediction and Rule 1 Prediction Similar?
**No, they were not similar.**
* **Concept-Level F1-Optimized Thresholds**: Optimized individually on concepts, they yielded:
  $$\theta_{\text{concepts}} = [0.063, 0.091, 0.165, 0.195] \quad \text{for [traffic light, bicycle, bus, train]}$$
* **Rule 1 (7D Model) Best Thresholds**: Optimized at the **90.0% percentile**, yielding:
  $$\theta_{\text{R1}} = [0.121, 0.229, 0.223, 0.252] \quad \text{for [traffic light, bicycle, bus, train]}$$

#### Why they differ:
1. **Cascading Noise (AND Gates)**: Downstream logic rules (specifically AND gates) are highly sensitive to false positives. If any of the concepts falsely activates, the entire logical component fires falsely. To prevent this noise from corrupting downstream logic, Rule 1 optimization chooses much higher thresholds (90th percentile), filtering out the noise at the cost of recall. Concept-level F1 optimization only balances precision and recall for individual classes without considering downstream logic.
2. **Shortcut Learning**: In task-supervised differentiable models, the thresholds will drift to extreme values (like `bicycle` threshold at $-0.827$) to make concepts always active, simplifying the rule and exploiting shortcuts (e.g. predicting Rule 1 based only on `traffic light` presence). High thresholds are required to maintain strict logical boundaries.

### Question 2: Main Problems and Next Steps
The concept-based logical reasoning framework is **not** a dead end, but we face several challenges.

#### Main Problems:
1. **VLM Concept Noise**: Raw cosine similarities from CLIP/SigLIP have high variance and different baseline scales.
2. **Cascading False Positives**: Logical AND gates amplify false positive concept predictions.
3. **Shortcut Learning**: Joint training allows models to find shortcuts (e.g., setting a threshold to $-0.82$ to bypass a logic gate) to exploit dataset correlations.
4. **Sparsity Bottleneck**: Sparse models (SpLiCE) zero out weaker but essential concept cues.

#### Short Next Steps:
1. **Concept Score Calibration**: Apply temperature scaling or Platt scaling to raw cosine similarities on a validation set to transform them into well-calibrated probabilities before thresholding.
2. **Threshold Regularization**: In differentiable models, apply an L2 regularization penalty to prevent threshold parameters from drifting too far from their class means/priors, blocking shortcut learning.
3. **Fuzzy Logic (Soft t-norms)**: Implement soft probabilistic logic gates (e.g. Product t-norms) that propagate continuous uncertainties rather than hard binarized steps.
4. **MCC or Precision-Constrained Optimization**: Optimize concept thresholds for Matthews Correlation Coefficient (MCC) or F1 with a strict minimum precision constraint (e.g., $\ge 70\%$).
