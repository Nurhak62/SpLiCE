import os
import json
import numpy as np
import argparse
from tqdm import tqdm
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

# Standard 80 COCO classes in order
COCO_CLASS_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]

# Standard COCO category IDs that are skipped (due to the 11 missing categories in the 91-class schema)
# 0 is background (skipped), and others are deleted categories
skipped_ids = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}

# Compute standard 80 to 91 mapping: mapping_80_to_91[80_idx] = 91_idx
mapping_80_to_91 = []
current_id = 1
for name in COCO_CLASS_NAMES:
    while current_id in skipped_ids:
        current_id += 1
    mapping_80_to_91.append(current_id)
    current_id += 1

def load_data(json_path, features_dir, split, model_name, cache_dir):
    """Loads and aligns features and ground-truth categories, utilizing caching for performance."""
    os.makedirs(cache_dir, exist_ok=True)
    
    cache_feat_path = os.path.join(cache_dir, f"{model_name}_{split}_features.npy")
    cache_gt_path = os.path.join(cache_dir, f"{model_name}_{split}_gts.npy")
    
    if os.path.exists(cache_feat_path) and os.path.exists(cache_gt_path):
        print(f"Loading cached {model_name} {split} data...")
        return np.load(cache_feat_path), np.load(cache_gt_path)
    
    print(f"Loading original JSON dataset from {json_path}...")
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    image_ids = sorted(list(data['images'].keys()))
    print(f"Aligning {len(image_ids)} images with features in {features_dir}...")
    
    features_list = []
    gts_list = []
    
    for img_id in tqdm(image_ids, desc=f"Loading {split} features"):
        feat_file = os.path.join(features_dir, split, f"{img_id}.npy")
        if not os.path.exists(feat_file):
            continue
            
        feat = np.load(feat_file)
        features_list.append(feat)
        
        # Ground truth categories
        categories = data['images'][img_id]['categories']
        # Convert categories to numpy
        categories_np = np.array(categories)
        gts_list.append(categories_np)
        
    features = np.array(features_list)
    gts = np.array(gts_list)
    
    print(f"Saving cached data to {cache_feat_path} and {cache_gt_path}...")
    np.save(cache_feat_path, features)
    np.save(cache_gt_path, gts)
    
    return features, gts

def evaluate_metrics(gts, preds):
    """Computes standard classification metrics."""
    return {
        "accuracy": accuracy_score(gts, preds),
        "balanced_accuracy": balanced_accuracy_score(gts, preds),
        "f1": f1_score(gts, preds, zero_division=0),
        "precision": precision_score(gts, preds, zero_division=0),
        "recall": recall_score(gts, preds, zero_division=0)
    }

def run_evaluation(model_name, train_feats, train_gts, val_feats, val_gts, num_candidates):
    print(f"\nEvaluating {model_name.upper()} concepts...")
    
    # Store results for each optimization target
    optimization_targets = ["F1-Score", "Balanced Accuracy", "Standard Accuracy"]
    
    # Results dictionary
    results = {target: {"train": [], "val": [], "thresholds": []} for target in optimization_targets}
    per_concept_details = {target: [] for target in optimization_targets}
    
    for concept_idx, name in enumerate(tqdm(COCO_CLASS_NAMES, desc="Optimizing concepts")):
        # Map 80-class concept index to the corresponding 91-class category ID
        category_id = mapping_80_to_91[concept_idx]
        
        # Extract training features and ground truth labels (binary: presence > 0)
        vals_train = train_feats[:, concept_idx]
        gts_train = (train_gts[:, category_id] > 0).astype(float)
        
        # Extract validation features and ground truth labels
        vals_val = val_feats[:, concept_idx]
        gts_val = (val_gts[:, category_id] > 0).astype(float)
        
        # Find best thresholds using fast vectorized metrics
        if np.max(vals_train) == np.min(vals_train):
            candidates = np.array([vals_train[0]])
        else:
            candidates = np.linspace(np.min(vals_train), np.max(vals_train), num_candidates)
            
        preds_all = (vals_train[:, None] > candidates[None, :])
        gts_bool = (gts_train > 0.5)
        
        tp = np.sum(preds_all & gts_bool[:, None], axis=0)
        tn = np.sum(~preds_all & ~gts_bool[:, None], axis=0)
        fp = np.sum(preds_all & ~gts_bool[:, None], axis=0)
        fn = np.sum(~preds_all & gts_bool[:, None], axis=0)
        
        # Fast vectorized metric arrays
        accuracy_vec = (tp + tn) / len(vals_train)
        precision_vec = tp / (tp + fp + 1e-8)
        recall_vec = tp / (tp + fn + 1e-8)
        f1_vec = 2 * tp / (2 * tp + fp + fn + 1e-8)
        tpr = tp / (tp + fn + 1e-8)
        tnr = tn / (tn + fp + 1e-8)
        bal_acc_vec = 0.5 * (tpr + tnr)
        
        # Best thresholds
        best_indices = {
            "F1-Score": np.argmax(f1_vec),
            "Balanced Accuracy": np.argmax(bal_acc_vec),
            "Standard Accuracy": np.argmax(accuracy_vec)
        }
        
        for target in optimization_targets:
            best_idx = best_indices[target]
            thresh = candidates[best_idx]
            
            # Predict
            preds_train = (vals_train > thresh).astype(float)
            preds_val = (vals_val > thresh).astype(float)
            
            # Evaluate
            train_metrics = evaluate_metrics(gts_train, preds_train)
            val_metrics = evaluate_metrics(gts_val, preds_val)
            
            results[target]["train"].append(train_metrics)
            results[target]["val"].append(val_metrics)
            results[target]["thresholds"].append(float(thresh))
            
            per_concept_details[target].append({
                "concept_name": name,
                "concept_index_80": concept_idx,
                "category_index_91": category_id,
                "threshold": float(thresh),
                "train_metrics": train_metrics,
                "val_metrics": val_metrics
            })
            
    # Calculate macro-average metrics across all 80 concepts
    summary = {}
    for target in optimization_targets:
        summary[target] = {}
        for split in ["train", "val"]:
            metrics_list = results[target][split]
            summary[target][split] = {
                "accuracy": np.mean([m["accuracy"] for m in metrics_list]),
                "balanced_accuracy": np.mean([m["balanced_accuracy"] for m in metrics_list]),
                "f1": np.mean([m["f1"] for m in metrics_list]),
                "precision": np.mean([m["precision"] for m in metrics_list]),
                "recall": np.mean([m["recall"] for m in metrics_list])
            }
            
    return summary, per_concept_details

def main():
    parser = argparse.ArgumentParser(description="Evaluate concept prediction accuracy for CLIP and SigLIP on COCOLogic.")
    parser.add_argument("--clip_features_dir", type=str, default="/workspaces/SpLiCE/coco/clip_features")
    parser.add_argument("--siglip_features_dir", type=str, default="/workspaces/SpLiCE/coco/siglip_features_80")
    parser.add_argument("--train_json", type=str, default="/workspaces/SpLiCE/coco/cocologic_train_final.json")
    parser.add_argument("--test_json", type=str, default="/workspaces/SpLiCE/coco/cocologic_test_final.json")
    parser.add_argument("--cache_dir", type=str, default="/root/.gemini/antigravity-cli/brain/21b5253e-50d0-41c3-9ff4-d87e1e2737d8/scratch")
    parser.add_argument("--num_candidates", type=int, default=500)
    args = parser.parse_args()
    
    # Load CLIP features
    print("Loading CLIP features and ground truth labels...")
    clip_train_feats, clip_train_gts = load_data(args.train_json, args.clip_features_dir, "train", "clip", args.cache_dir)
    clip_val_feats, clip_val_gts = load_data(args.test_json, args.clip_features_dir, "val", "clip", args.cache_dir)
    
    # Run evaluation for CLIP
    clip_summary, clip_details = run_evaluation(
        "clip", clip_train_feats, clip_train_gts, clip_val_feats, clip_val_gts, args.num_candidates
    )
    
    # Load SigLIP features
    print("\nLoading SigLIP features and ground truth labels...")
    siglip_train_feats, siglip_train_gts = load_data(args.train_json, args.siglip_features_dir, "train", "siglip", args.cache_dir)
    siglip_val_feats, siglip_val_gts = load_data(args.test_json, args.siglip_features_dir, "val", "siglip", args.cache_dir)
    
    # Run evaluation for SigLIP
    siglip_summary, siglip_details = run_evaluation(
        "siglip", siglip_train_feats, siglip_train_gts, siglip_val_feats, siglip_val_gts, args.num_candidates
    )
    
    # Output the results
    print("\n" + "="*80)
    print("                      CONCEPT PREDICTION EVALUATION RESULTS")
    print("="*80)
    
    for model_name, summary in [("CLIP", clip_summary), ("SigLIP", siglip_summary)]:
        print(f"\n{model_name} Model:")
        print(f"{'-'*40}")
        for target, splits in summary.items():
            print(f" Optimization Target: {target}")
            print(f" {'Split':<10} | {'Acc':<6} | {'Bal Acc':<8} | {'F1':<6} | {'Prec':<6} | {'Recall':<6}")
            print(f" {'-'*55}")
            for split_name, metrics in splits.items():
                print(f" {split_name:<10} | {metrics['accuracy']*100:5.2f}% | {metrics['balanced_accuracy']*100:7.2f}% | {metrics['f1']*100:5.2f}% | {metrics['precision']*100:5.2f}% | {metrics['recall']*100:5.2f}%")
            print()
            
    # Save detailed per-concept results to JSON files
    clip_output_path = os.path.join(args.cache_dir, "clip_detailed_concept_results.json")
    siglip_output_path = os.path.join(args.cache_dir, "siglip_detailed_concept_results.json")
    
    with open(clip_output_path, 'w') as f:
        json.dump(clip_details, f, indent=2)
    with open(siglip_output_path, 'w') as f:
        json.dump(siglip_details, f, indent=2)
        
    print(f"Saved detailed CLIP concept results to: {clip_output_path}")
    print(f"Saved detailed SigLIP concept results to: {siglip_output_path}")

if __name__ == "__main__":
    main()
