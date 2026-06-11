import os
import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, balanced_accuracy_score

# Paths
BASE_DIR = "/workspaces/SpLiCE"
TRAIN_JSON = os.path.join(BASE_DIR, "coco/cocologic_train_final.json")
CLIP_TRAIN_DIR = os.path.join(BASE_DIR, "coco/clip_features_rule1_4/train")

# Relevant COCO category indices (91-class COCO IDs)
# traffic light: 10, bicycle: 2, bus: 6, train: 7
CONCEPT_GT_INDICES = [10, 2, 6, 7]
CONCEPT_NAMES = ["traffic light", "bicycle", "bus", "train"]

def load_train_data():
    cache_features_path = "/root/.gemini/antigravity-cli/brain/1130f8aa-e7b1-4f28-9fad-cdb8725e4c64/scratch/features_train.npy"
    cache_labels_path = "/root/.gemini/antigravity-cli/brain/1130f8aa-e7b1-4f28-9fad-cdb8725e4c64/scratch/labels_train_correct.npy"
    
    if os.path.exists(cache_features_path) and os.path.exists(cache_labels_path):
        print("Loading training data from cache...")
        features = np.load(cache_features_path)
        gt_labels = np.load(cache_labels_path)
        return features, gt_labels

    if os.path.exists(cache_features_path):
        print("Loading features from cache and labels from JSON...")
        features = np.load(cache_features_path)
        with open(TRAIN_JSON, "r") as f:
            data = json.load(f)
        image_ids = sorted([img_id for img_id, sample in data["images"].items() if "labels" in sample])
        gt_labels_list = []
        for img_id in image_ids:
            categories = data["images"][img_id]["categories"]
            gt = [1.0 if categories[idx] > 0 else 0.0 for idx in CONCEPT_GT_INDICES]
            gt_labels_list.append(gt)
        gt_labels = np.array(gt_labels_list)
        np.save(cache_labels_path, gt_labels)
        print("Saved correct labels cache.")
        return features, gt_labels

    print("Loading training data from original dataset files...")
    with open(TRAIN_JSON, "r") as f:
        data = json.load(f)

    features_list = []
    gt_labels_list = []
    
    image_ids = sorted([img_id for img_id, sample in data["images"].items() if "labels" in sample])
    print(f"Found {len(image_ids)} images with labels in training split.")

    for i, img_id in enumerate(image_ids):
        # Load CLIP features (shape: 4)
        feat_path = os.path.join(CLIP_TRAIN_DIR, f"{img_id}.npy")
        if not os.path.exists(feat_path):
            continue
        feat = np.load(feat_path)
        features_list.append(feat)
        
        # Get category ground truth
        categories = data["images"][img_id]["categories"]
        # Map to our 4 concepts (binary presence: > 0)
        gt = [1.0 if categories[idx] > 0 else 0.0 for idx in CONCEPT_GT_INDICES]
        gt_labels_list.append(gt)
        
        if (i + 1) % 5000 == 0:
            print(f"Loaded {i + 1}/{len(image_ids)} images...")

    features = np.array(features_list)
    gt_labels = np.array(gt_labels_list)
    
    print(f"Loaded feature shape: {features.shape}, GT label shape: {gt_labels.shape}")
    np.save(cache_features_path, features)
    np.save(cache_labels_path, gt_labels)
    return features, gt_labels

def optimize_thresholds_f1(features, gt_labels):
    print("\n" + "="*70)
    print("  Optimizing Thresholds per Concept to Maximize F1-Score")
    print("="*70)
    
    best_thresholds = []
    
    for idx, name in enumerate(CONCEPT_NAMES):
        vals = features[:, idx]
        gts = gt_labels[:, idx]
        
        # Generate 500 candidate thresholds between the min and max similarity values for this concept
        candidates = np.linspace(np.min(vals), np.max(vals), 500)
        best_f1 = -1.0
        best_thresh = 0.0
        
        for thresh in candidates:
            preds = (vals > thresh).astype(float)
            score = f1_score(gts, preds, zero_division=0)
            
            if score > best_f1:
                best_f1 = score
                best_thresh = thresh
                
        best_thresholds.append(best_thresh)
        
        # Evaluate metrics at the best threshold
        best_preds = (vals > best_thresh).astype(float)
        prec = precision_score(gts, best_preds, zero_division=0)
        rec = recall_score(gts, best_preds, zero_division=0)
        acc = np.mean(gts == best_preds)
        bal_acc = balanced_accuracy_score(gts, best_preds)
        
        gt_prevalence = np.mean(gts)
        pred_prevalence = np.mean(best_preds)
        
        print(f"\nConcept '{name}':")
        print(f"  Optimized F1 Threshold : {best_thresh:.6f}")
        print(f"  Best F1-Score          : {best_f1:.4f}")
        print(f"  Precision              : {prec:.4f}")
        print(f"  Recall (Sensitivity)   : {rec:.4f}")
        print(f"  Accuracy               : {acc:.4f}")
        print(f"  Balanced Accuracy      : {bal_acc:.4f}")
        print(f"  GT Prevalence          : {gt_prevalence*100:.2f}%")
        print(f"  Predicted Prevalence   : {pred_prevalence*100:.2f}%")
        
    print("\n" + "="*70)
    print(f"Optimized Thresholds: {best_thresholds}")
    print("="*70)
    
    return best_thresholds

def main():
    features, gt_labels = load_train_data()
    optimize_thresholds_f1(features, gt_labels)

if __name__ == "__main__":
    main()
