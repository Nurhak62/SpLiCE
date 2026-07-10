"""
Calibrate Grounding DINO raw detection scores using Platt Scaling (Logistic Regression).
Saves calibrated outputs to preprocessings_dino_calibrated/.
"""

import argparse
import os
import json
import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm


def load_gt_categories(json_path):
    """Load ground-truth category counts from JSON file."""
    with open(json_path, "r") as f:
        data = json.load(f)
    image_ids = list(data["images"].keys())
    samples = data["images"]
    
    N = len(image_ids)
    gt_categories = torch.zeros(N, 91)
    for idx, img_id in enumerate(image_ids):
        sample = samples[img_id]
        gt_categories[idx] = torch.tensor(sample.get("categories", [0]*91), dtype=torch.float32)
    return gt_categories


def main():
    parser = argparse.ArgumentParser(description="Calibrate Grounding DINO scores")
    parser.add_argument("--train_raw", type=str, default="preprocessings_dino_raw/od_train_raw.pt")
    parser.add_argument("--test_raw", type=str, default="preprocessings_dino_raw/od_test_raw.pt")
    parser.add_argument("--train_json", type=str, default="../cocologic_train_final.json")
    parser.add_argument("--output_dir", type=str, default="preprocessings_dino_calibrated/")
    args = parser.parse_args()

    # Resolve paths if parent is needed
    if not os.path.exists(args.train_json):
        parent_json = os.path.join("..", args.train_json)
        if os.path.exists(parent_json):
            args.train_json = parent_json

    print(f"Loading raw train detections from {args.train_raw}...")
    raw_train = torch.load(args.train_raw, map_location="cpu")
    print(f"Loading raw test detections from {args.test_raw}...")
    raw_test = torch.load(args.test_raw, map_location="cpu")

    print(f"Loading ground truth category counts from {args.train_json}...")
    gt_categories = load_gt_categories(args.train_json)

    assert len(raw_train) == len(gt_categories), \
        f"Length mismatch: train raw has {len(raw_train)} items, but GT JSON has {len(gt_categories)} items."

    print("\nExtracting detection scores and labeling using count-budget surrogate...")
    # Gather detection data for each category
    # category index -> list of scores, list of target binary labels (1=TP, 0=FP)
    category_data = {c: {"X": [], "y": []} for c in range(1, 91)}
    
    # Also gather global data across all categories combined
    global_X = []
    global_y = []

    for idx, img_data in enumerate(tqdm(raw_train, desc="Labeling train detections")):
        scores = img_data["scores"]
        labels = img_data["labels"]
        
        # Process each category detected in this image
        unique_labels = torch.unique(labels)
        for label_tensor in unique_labels:
            c = label_tensor.item()
            if c not in category_data:
                continue
                
            gt_count = int(gt_categories[idx, c].item())
            
            c_mask = labels == c
            c_scores = scores[c_mask]
            
            # Sort scores descending
            c_scores_sorted, _ = torch.sort(c_scores, descending=True)
            
            for rank, score_val in enumerate(c_scores_sorted):
                score = score_val.item()
                # If rank < gt_count, we label it as a True Positive (1)
                # Otherwise, it's a False Positive (0)
                target = 1 if rank < gt_count else 0
                
                category_data[c]["X"].append([score])
                category_data[c]["y"].append(target)
                
                global_X.append([score])
                global_y.append(target)

    # 1. Fit the global calibration model first
    print("\nFitting global calibration model...")
    global_model = LogisticRegression(penalty=None)
    global_model.fit(np.array(global_X), np.array(global_y))
    a_global = global_model.coef_[0][0]
    b_global = global_model.intercept_[0]
    print(f"Global Platt parameters: slope a = {a_global:.4f}, intercept b = {b_global:.4f}")

    # 2. Fit class-specific models where data is sufficient
    class_params = {}  # category ID -> (a, b)
    
    print("\nFitting class-specific calibration models...")
    for c in range(1, 91):
        X = category_data[c]["X"]
        y = category_data[c]["y"]
        
        num_pos = sum(y)
        num_neg = len(y) - num_pos
        
        # We require at least 10 positive and 10 negative samples for stable fitting
        if num_pos >= 10 and num_neg >= 10:
            try:
                model = LogisticRegression(penalty=None)
                model.fit(np.array(X), np.array(y))
                a = model.coef_[0][0]
                b = model.intercept_[0]
                
                # Check that slope is positive (higher score -> higher prob)
                if a > 0.0:
                    class_params[c] = (a, b)
                else:
                    # Fallback to global if slope is non-positive
                    class_params[c] = (a_global, b_global)
            except Exception as e:
                class_params[c] = (a_global, b_global)
        else:
            # Fallback to global if data is sparse
            class_params[c] = (a_global, b_global)

    print(f"Trained class-specific calibrations for {len([k for k, v in class_params.items() if v[0] != a_global])}/90 classes.")

    # 3. Apply calibration and save
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save calibration parameters as a JSON report
    params_json = {
        "global": {"a": float(a_global), "b": float(b_global)},
        "classes": {int(k): {"a": float(v[0]), "b": float(v[1]), "custom": bool(v[0] != a_global)} for k, v in class_params.items()}
    }
    with open(os.path.join(args.output_dir, "calibration_params.json"), "w") as f:
        json.dump(params_json, f, indent=2)

    def calibrate_scores(raw_data, desc):
        calibrated_data = []
        for sample in tqdm(raw_data, desc=desc):
            scores = sample["scores"]
            labels = sample["labels"]
            
            cal_scores = torch.zeros_like(scores)
            for i, (score, label) in enumerate(zip(scores, labels)):
                c = label.item()
                a, b = class_params.get(c, (a_global, b_global))
                # Sigmoid function
                p = 1.0 / (1.0 + np.exp(-(a * score.item() + b)))
                cal_scores[i] = p
                
            calibrated_data.append({
                "scores": cal_scores,
                "labels": labels
            })
        return calibrated_data

    print("\nCalibrating train split...")
    calibrated_train = calibrate_scores(raw_train, "Calibrating train")
    train_out_path = os.path.join(args.output_dir, "od_train_raw.pt")
    torch.save(calibrated_train, train_out_path)
    print(f"Saved calibrated train raw detections to {train_out_path}")

    print("\nCalibrating test split...")
    calibrated_test = calibrate_scores(raw_test, "Calibrating test")
    test_out_path = os.path.join(args.output_dir, "od_test_raw.pt")
    torch.save(calibrated_test, test_out_path)
    print(f"Saved calibrated test raw detections to {test_out_path}")

    print("\nScore calibration completed successfully!")


if __name__ == "__main__":
    main()
