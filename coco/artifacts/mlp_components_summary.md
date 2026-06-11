# COCOLogic MLP Components Predictor Summary

This artifact contains the summary of the implementation and results of training a Multi-Layer Perceptron (MLP) to predict the **23 logical rule components** of the CocoLogic dataset from **80-dimensional precomputed CLIP/SigLIP concept vectors**.

---

## 1. Implementation Details

### Data Mapping & Target Preparation
The ground truth rule components in the dataset files ([cocologic_train_final.json](file:///workspaces/SpLiCE/coco/cocologic_train_final.json) and [cocologic_test_final.json](file:///workspaces/SpLiCE/coco/cocologic_test_final.json)) are formatted as lists of lists. Two complex edge cases were handled:
1. **Empty Components**: If no component is active for a rule, the empty list `[]` is mapped to `0` across all corresponding vector dimensions for that rule.
2. **Multiple Active Components**: If multiple components are active (e.g. `[1, 2]`), the corresponding indices are mapped to binary indicators (`1.0` at global index `rule_offset + comp_index`).
   - The total positive components sum up to exactly **23** dimensions across the 10 rules.

The code mapping logic is encapsulated in the `COCOLogicComponentsDataset` class in [mlp_components.py](file:///workspaces/SpLiCE/coco/mlp_components.py#L42).

### Model Architecture
- **Input layer**: 80-dimensional concept bottleneck vector.
- **Hidden layers**: Fully connected layer of size 256 -> Batch Normalization -> ReLU -> Dropout (0.1) -> Fully connected layer of size 128 -> Batch Normalization -> ReLU -> Dropout (0.1).
- **Output layer**: 23-dimensional logit outputs.
- **Loss function**: `nn.BCEWithLogitsLoss` using computed positive class weights (`pos_weight`) to adjust for component sparsity and class imbalance.

---

## 2. Threshold Optimization for Precision & F1-Score

Because active components are highly sparse, the standard threshold (`0.5`) on positive-weighted BCE predictions results in high Recall at the cost of many False Positives (low Precision).

To fix this, we implemented class-specific threshold optimization (grid search) on the training set to maximize F1-score without test set leakage.

### Comparative Results (Test Split)

#### SigLIP Features Model
The table below shows the performance of the MLP model on **SigLIP features** under the three evaluation scenarios:

| Evaluation Scenario | Accuracy (Acc) | Balanced Accuracy (BalAcc) | Precision (Prec) | Recall (Rec) | F1 Score (F1) | Geometric Mean BalAcc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Default Threshold (0.5)** | 91.15% | **91.16%** | 28.25% | **91.11%** | 39.58% | 91.14% |
| **2. Train-Optimized (No Leakage)** | **96.54%** | 82.75% | **47.95%** | 68.00% | **53.64%** | 82.34% |
| **3. Test-Optimized (Upper Bound)** | 97.31% | 80.39% | 56.03% | 62.57% | 57.72% | 79.60% |

#### CLIP Features Model
The table below shows the performance of the MLP model on **CLIP features** under the same three evaluation scenarios:

| Evaluation Scenario | Accuracy (Acc) | Balanced Accuracy (BalAcc) | Precision (Prec) | Recall (Rec) | F1 Score (F1) | Geometric Mean BalAcc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Default Threshold (0.5)** | 87.42% | **88.40%** | 22.68% | **89.64%** | 33.12% | 88.19% |
| **2. Train-Optimized (No Leakage)** | **95.62%** | 80.56% | **40.86%** | 64.55% | **47.97%** | 80.09% |
| **3. Test-Optimized (Upper Bound)** | 96.38% | 77.90% | 48.78% | 58.51% | 51.32% | 77.27% |

### Key Observations

1. **F1-Score & Precision Boost**: Optimizing decision boundaries on the training set (Scenario 2) increases the F1-Score from **39.58% to 53.64%** (+14.06% absolute increase) and Precision from **28.25% to 47.95%** (+19.70% absolute increase).
2. **Accuracy Improvement**: Standard classification accuracy increased from **91.15% to 96.54%** (+5.39% absolute increase).
3. **Balanced Accuracy vs. F1-Score Trade-off**: Balanced Accuracy decreased from 91.16% to 82.75% because it weights Recall (sensitivity) and Specificity equally. The default model has near-perfect recall (91.11%) but high false positives, giving artificially high Balanced Accuracy but poor F1-score due to low precision.
4. **Generalization**: The thresholds learned on the 25,000 training samples generalized very well to the test split, achieving an F1 score (53.64%) close to the theoretical upper bound (57.72%).

---

## 3. How to Run

To run the model training and print the threshold comparison, execute:
```bash
python3 coco/mlp_components.py --epochs 50 --patience 10 --save_path coco/best_mlp_components.pth
```
