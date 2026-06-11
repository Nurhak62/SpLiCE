# COCOLogic Project Documentation

This directory contains the code, data, and configuration for experiments combining **Concept Bottleneck Models (CBMs)** with **Logic Rules** on the **CocoLogic Dataset**. 

---

## Part 1: Project Goals & Architecture (Unbiased Specification)

### 🎯 High-Level Objective
The primary goal is to combine **Logic Rules** with **Concept Bottleneck Models (CBMs)**. 
A standard linear predictor in a CBM struggles to solve non-linear logical tasks (e.g., XOR rules). To overcome this without resorting to uninterpretable deep neural networks, we compute logical intermediate features (the **Rule Components**) from the concept bottleneck, append them to the concept vectors, and feed the augmented vectors into a linear predictor.

For example, for **Rule 4: Dog XOR Car**, we precompute the logical activations for rule components (e.g., Component 1: Dog present/Car absent; Component 2: Car present/Dog absent) and add them to the input. This transforms a non-linear problem into a linearly separable one.

### 📊 Dataset: CocoLogic
The **CocoLogic Dataset** was created for testing logic rules.
- **Rule Specification**: Detailed rules, rule components, and negative types are listed in [COCOLogic v2 Rules.md](file:///workspaces/SpLiCE/coco/COCOLogic%20v2%20Rules.md).
- **Dataset Files**:
  - Training set: [cocologic_train_final.json](file:///workspaces/SpLiCE/coco/cocologic_train_final.json)
  - Test set: [cocologic_test_final.json](file:///workspaces/SpLiCE/coco/cocologic_test_final.json)
- **Sample Structure**:
  Each image entry in the JSON files uses the following format (image ID as key):
  ```json
  "397133": {
    "labels": [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    "rule_components": [[], [1], [], [], [], [], [], [], [], []],
    "negative_type": [0, 0, 0, 2, 1, 0, 0, 0, 2, 2],
    "file_name": "val2017/000000397133.jpg",
    "categories": [0, 2, 0, 0, 0, 0, 0, ...]
  }
  ```
  - `labels`: Ground-truth activations for the 10 logic rules.
  - `rule_components`: List of positive component indices matched for each of the 10 rules.
  - `negative_type`: Hard negative labels used to test model robustness.
  - `file_name`: File path for loading MSCOCO images from an external repository.
  - `categories`: Presence/count indicators for the 80 standard COCO object classes.

### ⚙️ Pipeline Components
1. **Concept Bottleneck Extraction**:
   - Images are encoded using a pre-trained vision model (such as CLIP, SigLIP, or SpLiCE).
   - COCO object concepts (classes) are encoded using the same model's text encoder.
   - Concept vectors are computed via the cosine similarity between image and text embeddings.
   - **Code**:
     - [clip_coco.py](file:///workspaces/SpLiCE/coco/clip_coco.py): Encodes concepts and images.
     - [coco_concepts.py](file:///workspaces/SpLiCE/coco/coco_concepts.py): Similarity computations and saving.
   - **Storage**: Precomputed concept vectors are saved in subdirectories under `coco/` (e.g., `clip_features`, `siglip_features_80`, `splice_features`, etc.), many of which are ignored by git via `.gitignore`.

2. **Dataloader & Model Predictor**:
   - **Dataloader**: [cocologic_dataset_old.py](file:///workspaces/SpLiCE/coco/cocologic_dataset_old.py) builds the PyTorch dataloader.
   - **Predictors**: A linear model serves as the predictor, receiving concept vectors (optionally augmented with logic components) as input.
     - [train_gemini.py](file:///workspaces/SpLiCE/coco/train_gemini.py): Trains a predictor targeting all 10 rules simultaneously (output dimension = 10).
     - [train_shortcut_rule1.py](file:///workspaces/SpLiCE/coco/train_shortcut_rule1.py): Trains a predictor targeting only Rule 1 (output dimension = 1) to investigate learning shortcut behaviors.

---

## Part 2: Current Experimental Findings & Open Challenges

### ⚠️ Performance Bottleneck with Logic Components
- **Issue**: Appending precomputed rule components to the concept vector has not resulted in any accuracy or performance improvements for the predictor.
- **Root Cause**: The prediction accuracy for the logical rule components themselves is lower than the direct rule prediction accuracy. By appending these predicted rule components to the input, we are injecting noisy, lower-quality information.
- **Evaluation Script**: [accuracy_component.py](file:///workspaces/SpLiCE/coco/accuracy_component.py) is used to track and measure the accuracy of these intermediate rule components.

### 🔍 Shortcut Learning (Rule 1 Investigation)
- **Rule 1 Definition ("Signal and Ride")**: `traffic light` AND one of: `{bicycle, bus, train}`.
- **Experiment**:
  - We trained the predictor using **only the 4 concepts** relevant to Rule 1 (`traffic light`, `bicycle`, `bus`, `train`) using [train_shortcut_rule1.py](file:///workspaces/SpLiCE/coco/train_shortcut_rule1.py).
  - Precomputed 4-dimensional concept vectors are stored in subdirectories like `clip_features_rule1_4`.
- **Result**: Accuracy was significantly *worse* when using only these 4 key concepts compared to using all 80 COCO features.
- **Interpretation**: This strongly suggests that the CBM predictor is relying on **shortcut learning** (learning spurious correlations from unrelated classes among the 80 COCO classes) rather than reasoning logically with the actual rule-defining concepts.

### 💨 Concept Vector Noise
- A major underlying issue is that concept vectors generated by CLIP, SigLIP, or SpLiCE are too noisy. Because the basic concept representations are noisy, applying logical rules on top of them does not translate to robust performance improvements.

### 📋 Summary of Evaluated Approaches
A detailed breakdown of the experiments and architectures we evaluated can be found in the [artifacts/](file:///workspaces/SpLiCE/coco/artifacts/) folder:
- **Concept Thresholding & F1 Optimization**: Evaluated methods to map continuous similarities to boolean concepts using global/percentile thresholds (see [threshold_analysis.md](file:///workspaces/SpLiCE/coco/artifacts/threshold_analysis.md), [threshold_analysis_7d.md](file:///workspaces/SpLiCE/coco/artifacts/threshold_analysis_7d.md)).
- **MLP Rule Component Predictor**: Trained an MLP to predict 23 individual logical components (P1, P2, etc.) from 80 concepts (see [mlp_components_summary.md](file:///workspaces/SpLiCE/coco/artifacts/mlp_components_summary.md)).
- **Augmented Linear Predictor**: Appended the predicted rule components to concept vectors to allow a linear layer to learn logical rule mapping (see [linear_augmented_summary.md](file:///workspaces/SpLiCE/coco/artifacts/linear_augmented_summary.md)).
- **End-to-End MLP**: Trained an MLP mapping 80 concepts directly to the 10 rules as a baseline (see [mlp_end2end_summary.md](file:///workspaces/SpLiCE/coco/artifacts/mlp_end2end_summary.md)).

---

## Part 3: Transition to Mask-R-CNN Concept Encoder

We have concluded that continuing with CLIP/SigLIP concept vectors for this logical reasoning task is not viable because the zero-shot similarities are too noisy. This noise propagates into the logic features, rendering subsequent logical rules ineffective.

To address this, we are transitioning to **Mask-R-CNN** (a supervised object detector) as our concept encoder/extractor. Instead of soft similarity scores, we run Mask-R-CNN and compute the count of detected objects for each category above a confidence threshold (using the precomputed count generation pipeline in [generate_detector_counts.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/generate_detector_counts.py)). 

This is expected to provide significantly cleaner, less noisy concept activations. Importantly, the core **approach of adding Logic Features / Rule Components to augment the input space remains unchanged**; only the concept encoder itself is being replaced.

---

## Part 4: Hard Negative Accuracy Metric Notes

> [!IMPORTANT]
> **Hard Negative Accuracy Formula Warning**:
> In older baseline scripts, the hard negative accuracy was computed by grouping all hard negative samples of a rule together (checking `negative_type != 0`). This is mathematically suboptimal because easy, high-frequency hard negative types dominate the metric and hide specific failure modes on rare/difficult hard negative types.
>
> The **correct, type-averaged formula** is now implemented in [train_gemini.py](file:///workspaces/SpLiCE/coco/train_gemini.py) and [simple_cbm.py](file:///workspaces/SpLiCE/coco/mask_r_cnn/simple_cbm.py). 
> This correct approach:
> 1. Calculates accuracy separately for each unique, non-zero `negative_type` value for a given rule.
> 2. Averages those type-level accuracies to obtain the rule's hard negative accuracy.
> 3. Takes the macro-average of those rule-level scores across all rules.
>
> **Important**: When writing new evaluation or training scripts, make sure to follow this type-averaged formula. Be aware that older baseline or analysis scripts in this directory may still contain the old wrong formula.
