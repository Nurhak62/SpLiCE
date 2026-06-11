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
