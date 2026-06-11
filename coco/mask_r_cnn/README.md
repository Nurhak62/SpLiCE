# Mask-R-CNN Concept Encoder and CBM Predictor

This directory contains scripts and datasets for using a supervised **Mask-R-CNN** model as a Concept Encoder (bottleneck) for the COCOLogic task, replacing noisy CLIP/SigLIP similarity vectors.

## Directory Structure

- **[generate_detector_counts.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/generate_detector_counts.py)**: A script that runs the pre-trained Mask-R-CNN model over COCO images to count instances of the 91 COCO categories. Outputs are saved as `(N, 91)` tensor files in `preprocessings/`.
- **[dataset.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/dataset.py)**: Defines two PyTorch datasets:
  - `COCOLogicDataset`: Used for loading raw images from MSCOCO directories during concept extraction.
  - `COCOLogicDetectorCountsDataset`: A lightweight dataset that loads precomputed count tensors and target rule labels for fast training.
- **[simple_cbm.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/simple_cbm.py)**: Trains a Concept Bottleneck Model (CBM) using either a Linear or MLP layer to predict the 10 COCOLogic rules from the Mask-R-CNN concept counts.

---

## How to Run

### Step 1: Precompute Category Counts
To run the pre-trained Mask-R-CNN detector over all images and save the category counts, run:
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

### Step 2: Train the CBM Predictor
Once the counts are precomputed, you can train a predictor.

#### Train a Linear CBM Predictor:
```bash
python simple_cbm.py \
  --model_type linear \
  --epochs 50
```

#### Train an MLP CBM Predictor:
```bash
python simple_cbm.py \
  --model_type mlp \
  --epochs 50
```

### Options
- `--binary`: Pass this flag to `simple_cbm.py` to convert multi-instance object counts into binary presence indicators (0 or 1) before feeding them into the predictor.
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
