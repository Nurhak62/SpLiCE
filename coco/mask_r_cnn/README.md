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
- **[problog/generate_problog_components.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/problog/generate_problog_components.py)**: Evaluates the 23 logic rule components or 10 rule probabilities using exact probabilistic logic over raw Mask R-CNN detections via ProbLog. Outputs continuous probability tensors saved in `preprocessings_raw/`.
- **[problog/evaluate_problog_rules.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/problog/evaluate_problog_rules.py)**: Evaluates direct ProbLog rule predictions (without training a downstream model) against ground truth rules and hard negative splits.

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

---

## Zero-Shot & Transformer-based Concept Encoders

To overcome the recall limits of supervised Mask R-CNN, we integrated modern zero-shot and transformer-based object detection models (**Grounding DINO**, **OWLv2**, and **RF-DETR**) as the concept representation layers. We also implemented **Platt Scaling** score calibration to align confidence values with empirical probabilities.

### 1. File Descriptions

#### Grounding DINO
*   **[generate_detector_raw_dino.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/generate_detector_raw_dino.py)**: Performs zero-shot object detection using `IDEA-Research/grounding-dino-base`, prompting with COCO classes separated by periods. Mapped detections are saved to `preprocessings_dino_raw/`.
*   **[run_dino_extraction_parallel.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/run_dino_extraction_parallel.py)**: Multi-process process-launcher that parallelizes Grounding DINO extraction across the 4 active GPUs.
*   **[merge_dino_chunks.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/merge_dino_chunks.py)**: Merges train/test chunks produced by the parallel processes.
*   **[run_all_dino_downstream.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/run_all_dino_downstream.py)**: Automates the entire downstream evaluation sweeps (F1 optimization, MLP prediction, Linear CBMs, ProbLog, and Direct Symbolic prediction) and generates a comparative report.

#### OWLv2
*   **[generate_detector_raw_owl.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/generate_detector_raw_owl.py)**: Runs zero-shot detection using `google/owlv2-base-patch16-ensemble` with standard prompt lists. Detections are saved to `preprocessings_owl_raw/`.
*   **[run_owl_extraction_parallel.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/run_owl_extraction_parallel.py)**: Parallel process loader that extracts OWLv2 features across GPUs.
*   **[merge_owl_chunks.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/merge_owl_chunks.py)**: Merges OWLv2 prediction chunks.
*   **[run_all_owl_evals.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/run_all_owl_evals.py)**: Runs score calibration, downstream sweeps, and parses stdout to extract complete Precision and Recall tables.

#### RF-DETR
*   **[generate_detector_raw_rf_detr.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/generate_detector_raw_rf_detr.py)**: Runs real-time transformer detection using `Roboflow/rf-detr-medium` (DINOv2 backbone). Bypasses local PyTorch version check issues with importlib metadata spoofing. Saves outputs to `preprocessings_rf_detr_raw/`.
*   **[run_rf_detr_extraction_parallel.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/run_rf_detr_extraction_parallel.py)**: Parallel process launcher that extracts RF-DETR features across GPUs.
*   **[merge_rf_detr_chunks.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/merge_rf_detr_chunks.py)**: Merges RF-DETR prediction chunks.
*   **[run_all_rf_detr_evals.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/run_all_rf_detr_evals.py)**: Runs calibration, downstream sweeps, and parses stdout to extract complete Precision and Recall tables.

#### Calibration & Baselines
*   **[calibrate_dino_scores.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/calibrate_dino_scores.py)**: Calibrates raw detector confidence scores using Platt Scaling (class-specific Logistic Regression) fitted on the training split via a count-budget surrogate strategy.
*   **[run_calibrated_mask_rcnn_evals.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/run_calibrated_mask_rcnn_evals.py)**: Calibrates Mask R-CNN scores and evaluates them on ProbLog configs.
*   **[run_continuous_sum_baselines.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/run_continuous_sum_baselines.py)**: Trains downstream Linear CBMs directly on the 80-dimensional raw continuous sum features across all 4 encoders.

---

### 2. Execution Guide

#### Step A: Parallel Feature Extraction
To run parallel extraction across GPUs (e.g. for RF-DETR):
```bash
python run_rf_detr_extraction_parallel.py --num_gpus 4 --batch_size 16
```
This automatically runs the extraction processes, saves logs, and merges the chunks into `preprocessings_rf_detr_raw/od_train_raw.pt` and `preprocessings_rf_detr_raw/od_test_raw.pt`.

#### Step B: Calibration and Downstream Sweeps
To calibrate the raw scores and run all downstream configurations:
```bash
python run_all_rf_detr_evals.py
```
This fits Platt Scaling parameters on the train split, outputs calibrated features, trains CBMs, runs the Symbolic Predictor, and writes summary reports with full Precision and Recall tables.

