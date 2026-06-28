# Mask-R-CNN Concept Encoder and CBM Predictor

This directory contains scripts and datasets for using a supervised **Mask-R-CNN** model as a Concept Encoder (bottleneck) for the COCOLogic task, replacing noisy CLIP/SigLIP similarity vectors.

## Directory Structure

- **[generate_detector_counts.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/generate_detector_counts.py)**: A script that runs the pre-trained Mask-R-CNN model over COCO images to count instances of the 91 COCO categories. Outputs are saved as `(N, 91)` tensor files in `preprocessings/`.
- **[generate_detector_raw.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/generate_detector_raw.py)**: A script that runs the pre-trained Mask-R-CNN model and saves the continuous raw scores and labels for all detections before thresholding. Outputs are saved as list of dictionaries in `preprocessings_raw/`.
- **[determine_dynamic_thresholds.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/determine_dynamic_thresholds.py)**: Searches the optimal confidence threshold for each COCO category across 5 different metrics (MAE, MSE, Exact Match, F1, Balanced Acc). Saves optimized configs and reconstructed count tensors.
- **[compare_all_metrics.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/compare_all_metrics.py)**: Optimizes thresholds under all 5 metrics simultaneously and writes a comparative analysis markdown report.
- **[aggregate_continuous.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/aggregate_continuous.py)**: Aggregates continuous raw outputs for each category using 'sum' or 'max' score aggregation instead of binarizing.
- **[validate_detector_raw.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/validate_detector_raw.py)**: A testing script that validates that reconstructed counts from raw outputs match direct count outputs exactly.
- **[dataset.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/dataset.py)**: Defines two PyTorch datasets:
  - `COCOLogicDataset`: Used for loading raw images from MSCOCO directories during concept extraction.
  - `COCOLogicDetectorCountsDataset`: A lightweight dataset that loads precomputed count tensors and target rule labels for fast training.
- **[simple_cbm.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/simple_cbm.py)**: Trains a Concept Bottleneck Model (CBM) using either a Linear or MLP layer to predict the 10 COCOLogic rules from the Mask-R-CNN concept counts. Supports loading precomputed ProbLog components.
- **[accuracy_component.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/accuracy_component.py)**: Measures the accuracy, balanced accuracy, F1-score, TPR, TNR, and confusion matrix counts for all 23 logic rule components directly from the Mask-R-CNN concept counts against ground-truth JSON labels.
- **[problog/generate_problog_components.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/problog/generate_problog_components.py)**: Evaluates the 23 logic rule components using exact probabilistic logic over raw Mask R-CNN detections via ProbLog. Outputs continuous `(N, 23)` probability tensors saved in `preprocessings_raw/`.

---

## How to Run

### Step 1a: Precompute Category Counts (Fixed Threshold)
To run the pre-trained Mask-R-CNN detector over all images and save the category counts using a fixed score threshold (e.g. 0.2), run:
```bash
python generate_detector_counts.py \
  --train_json ../cocologic_train_final.json \
  --test_json ../cocologic_test_final.json \
  --base_path /datasets/coco/images \
  --batch_size 16
```
This saves:
- `preprocessings/od_train_category_counts.pt`
- `preprocessings/od_test_category_counts.pt`

### Step 1b: Precompute Raw Continuous Outputs (Dynamic/Per-Concept Thresholds)
If you want to dynamically compute or search for the optimal threshold for each concept individually, you can precompute and save the continuous raw predictions (scores and labels) instead:
```bash
python generate_detector_raw.py \
  --train_json ../cocologic_train_final.json \
  --test_json ../cocologic_test_final.json \
  --base_path /datasets/coco/images \
  --batch_size 16
```
This saves the raw prediction dictionaries (`[{"scores": Tensor, "labels": Tensor}, ...]`) to:
- `preprocessings_raw/od_train_raw.pt`
- `preprocessings_raw/od_test_raw.pt`

#### Reconstructing counts dynamically:
You can use the `reconstruct_counts` helper function in `generate_detector_raw.py` to reconstruct `(N, 91)` count tensors from these raw files under different threshold configurations at runtime:
```python
import torch
from generate_detector_raw import reconstruct_counts

# Load raw outputs
raw_outputs = torch.load("preprocessings_raw/od_test_raw.pt")

# Example A: Reconstruct with a global scalar threshold of 0.6
counts_global = reconstruct_counts(raw_outputs, threshold=0.6)

# Example B: Reconstruct with per-concept thresholds
# threshold_tensor shape must be (91,) containing threshold for each of the 91 categories
thresholds = torch.full((91,), 0.5)
thresholds[0] = 0.2  # Use a lower threshold for person
thresholds[1] = 0.8  # Use a higher threshold for bicycle
counts_per_class = reconstruct_counts(raw_outputs, threshold=thresholds)
```

#### Optimizing thresholds and saving count tensors:
You can run the optimization script to automatically find the best threshold for each concept and save the reconstructed `(N, 91)` count tensors directly to `preprocessings_raw/`:
```bash
python determine_dynamic_thresholds.py --metric mae
```
This saves:
- `preprocessings_raw/optimized_thresholds.pt`: Optimal thresholds as a PyTorch tensor.
- `preprocessings_raw/optimized_thresholds.json`: Optimal thresholds as a JSON mapping.
- `preprocessings_raw/od_train_optimized_mae_category_counts.pt`: Reconstructed train count tensor.
- `preprocessings_raw/od_test_optimized_mae_category_counts.pt`: Reconstructed test count tensor.
- `artifacts/optimization_report.md`: A markdown report detailing performance metrics.


### Step 1c: Precompute ProbLog Rule Components
To evaluate the 23 logical components probabilistically using ProbLog over raw detector outputs, run:
```bash
python problog/generate_problog_components.py --min_score 0.05 --max_per_class 5
```
This filters raw detections at a minimum score of `0.05`, limits counts to a maximum of `5` detections per class (to prevent combinatorial explosion in knowledge compilation), and saves the resulting probability tensors to:
- `preprocessings_raw/od_train_problog_components.pt`
- `preprocessings_raw/od_test_problog_components.pt`

### Step 2: Train the CBM Predictor
Once the counts are precomputed, you can train a predictor.

#### Train a Linear CBM Predictor:
```bash
python simple_cbm.py \
  --model_type linear \
  --epochs 50
```

#### Train a ProbLog-integrated Linear CBM Predictor:
Pass the precomputed ProbLog components to train the Linear CBM with the concepts vector concatenated with the probabilistic rule components:
```bash
python simple_cbm.py \
  --train_counts preprocessings_raw/od_train_continuous_sum.pt \
  --test_counts preprocessings_raw/od_test_continuous_sum.pt \
  --train_problog_components preprocessings_raw/od_train_problog_components.pt \
  --test_problog_components preprocessings_raw/od_test_problog_components.pt \
  --model_type linear \
  --epochs 100 \
  --patience 10
```

```

To train using **only** the precomputed ProbLog components (bypassing raw concept counts and preventing spurious shortcut learning):
```bash
python simple_cbm.py \
  --train_counts preprocessings_raw/od_train_continuous_sum.pt \
  --test_counts preprocessings_raw/od_test_continuous_sum.pt \
  --train_problog_components preprocessings_raw/od_train_problog_components.pt \
  --test_problog_components preprocessings_raw/od_test_problog_components.pt \
  --model_type linear \
  --epochs 100 \
  --patience 10 \
  --only_components
```

#### Train an MLP CBM Predictor:
```bash
python simple_cbm.py \
  --model_type mlp \
  --epochs 50
```

### Step 3: Evaluate Component Accuracy
To measure how accurately the 23 logic rule components computed from detector counts align with ground truth labels:
```bash
python accuracy_component.py --preprocessing_dir preprocessings_0.6
```
You can choose which split to evaluate (`train`, `test`, or `both`) and toggle the `--subsampled` flag if you computed counts on the subsampled split.

### Step 4: Evaluate Direct Symbolic Predictor
To evaluate rule predictions directly computed by ProbLog without training any downstream model (by checking rule-level joint probabilities and searching for the best macro F1-score threshold):
```bash
python problog/evaluate_problog_rules.py --find_best_threshold
```

### Options
- `--binary`: Pass this flag to `simple_cbm.py` to convert multi-instance object counts into binary presence indicators (0 or 1) before feeding them into the predictor.
- `--only_components`: Forces the downstream CBM model to be trained strictly on the 23-dimensional rule components, bypassing the 80 concepts to improve reasoning on hard negatives.
- `--query_type`: Choices are `components` (23 dimensions) or `rules` (10 dimensions). Used in `problog/generate_problog_components.py` to decide which facts to query.
- `--lr`: Set the learning rate (default is `0.005`).
- `--batch_size`: Set batch size (default is `256`).

---

## Metric Notice: Hard Negative Accuracy

> [!IMPORTANT]
> **Hard Negative Accuracy Formula Updates**:
> In [simple_cbm.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/simple_cbm.py), the Hard Negative Accuracy calculation has been updated to use the correct **type-averaged formula** (matching the update in the main `train_gemini.py` script).
>
> **What Changed**:
> * **Previous Approach**: Grouped all samples of a rule together where `negative_type != 0`, computing a single accuracy. This allowed easy, highly frequent hard negative samples to dominate the metric, masking failures on rare/difficult hard negative types.
> * **Type-Averaged Approach**: Calculates accuracy separately for each unique, non-zero `negative_type` value for a given rule (e.g. type `1`, `2`, `3`), averages those type-level accuracies to obtain the rule's hard negative accuracy, and then takes the macro-average of those rule-level scores across all rules.
>
> Please ensure any new evaluation scripts added to this directory follow this correct type-averaged metric structure.
