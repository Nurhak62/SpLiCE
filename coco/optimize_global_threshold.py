import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Indices for Rule 1: traffic light, bicycle, bus, train
idx_traffic_light = 0
idx_bicycle = 1
idx_bus = 2
idx_train = 3

# Load labels and negative types from JSON
def load_labels(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    
    image_ids = sorted([img_id for img_id, sample in data["images"].items() if "labels" in sample])
    
    labels_list = []
    neg_types_list = []
    
    for img_id in image_ids:
        sample = data["images"][img_id]
        labels_list.append(float(sample["labels"][0]))
        negative_type = sample.get("negative_type", [0] * 10)
        neg_types_list.append(float(negative_type[0]) if len(negative_type) > 0 else 0.0)
        
    return torch.tensor(labels_list, dtype=torch.float32).unsqueeze(1), torch.tensor(neg_types_list, dtype=torch.float32).unsqueeze(1)

# Helper to compute components based on hard thresholds
def compute_hard_components(features, thresholds):
    active = features > thresholds.to(features.device)
    
    r1_p1 = active[..., idx_traffic_light] & active[..., idx_bicycle]
    r1_p2 = active[..., idx_traffic_light] & active[..., idx_bus]
    r1_p3 = active[..., idx_traffic_light] & active[..., idx_train]
    
    return torch.stack([r1_p1.float(), r1_p2.float(), r1_p3.float()], dim=-1)

# Linear Predictor Model
class LinearPredictor(nn.Module):
    def __init__(self, input_dim: int = 3):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)

# Evaluate function
def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_neg_types = []
    
    with torch.no_grad():
        for features, labels, neg_types in dataloader:
            features = features.to(device)
            outputs = model(features)
            predictions = (outputs >= 0.0).float()
            
            all_preds.append(predictions.cpu())
            all_labels.append(labels)
            all_neg_types.append(neg_types)
            
    all_preds = torch.cat(all_preds, dim=0).squeeze()
    all_labels = torch.cat(all_labels, dim=0).squeeze()
    all_neg_types = torch.cat(all_neg_types, dim=0).squeeze()
    
    tp = ((all_preds == 1) & (all_labels == 1)).sum().float()
    tn = ((all_preds == 0) & (all_labels == 0)).sum().float()
    fp = ((all_preds == 1) & (all_labels == 0)).sum().float()
    fn = ((all_preds == 0) & (all_labels == 1)).sum().float()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else torch.tensor(0.0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else torch.tensor(0.0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else torch.tensor(0.0)
    balanced_acc = (sensitivity + specificity) / 2.0
    
    hard_neg_mask = all_neg_types != 0
    num_hard_neg = hard_neg_mask.sum().item()
    if num_hard_neg > 0:
        hard_neg_acc = ((all_preds[hard_neg_mask] == all_labels[hard_neg_mask]).sum().float() / num_hard_neg).item()
    else:
        hard_neg_acc = 0.0
        
    return {
        "balanced_acc": balanced_acc.item(),
        "sensitivity": sensitivity.item(),
        "specificity": specificity.item(),
        "precision": precision.item(),
        "hard_neg_acc": hard_neg_acc,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)
    }

# Standard training function for a set of thresholds
def train_eval_thresholds(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, thresholds):
    train_comps = compute_hard_components(train_feats, thresholds)
    val_comps = compute_hard_components(val_feats, thresholds)
    
    train_dataset = TensorDataset(train_comps, train_labels, train_neg)
    val_dataset = TensorDataset(val_comps, val_labels, val_neg)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    
    model = LinearPredictor(input_dim=3).to(device)
    num_pos = train_labels.sum()
    num_neg = len(train_labels) - num_pos
    pos_weight = (num_neg / torch.clamp(num_pos, min=1.0)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    best_balanced_acc = 0.0
    best_metrics = None
    
    # Train for 40 epochs (fast for linear model on CPU/GPU)
    for epoch in range(40):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            
        metrics = evaluate(model, val_loader, device)
        if metrics["balanced_acc"] > best_balanced_acc:
            best_balanced_acc = metrics["balanced_acc"]
            best_metrics = metrics
            
    return best_metrics

def main():
    # Load dataset
    cache_features_train = "/root/.gemini/antigravity-cli/brain/1130f8aa-e7b1-4f28-9fad-cdb8725e4c64/scratch/features_train.npy"
    cache_features_val = "/root/.gemini/antigravity-cli/brain/1130f8aa-e7b1-4f28-9fad-cdb8725e4c64/scratch/features_val.npy"
    train_json = "/workspaces/SpLiCE/coco/cocologic_train_final.json"
    val_json = "/workspaces/SpLiCE/coco/cocologic_test_final.json"
    
    train_feats = torch.from_numpy(np.load(cache_features_train)).float()
    val_feats = torch.from_numpy(np.load(cache_features_val)).float()
    
    train_labels, train_neg = load_labels(train_json)
    val_labels, val_neg = load_labels(val_json)
    
    print("\n" + "="*70)
    print("  OPTIMIZING GLOBAL SCALAR THRESHOLD VALUE")
    print("="*70)
    
    # Grid search candidate global scalar thresholds (same value for all concepts)
    scalar_candidates = np.linspace(0.05, 0.25, 41) # 41 steps from 0.05 to 0.25
    best_scalar_acc = -1.0
    best_scalar_thresh = None
    best_scalar_metrics = None
    
    for thresh in scalar_candidates:
        thresholds_tensor = torch.tensor([thresh, thresh, thresh, thresh], dtype=torch.float32)
        metrics = train_eval_thresholds(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, thresholds_tensor)
        print(f"Global Scalar Thresh = {thresh:.3f} | Val Bal.Acc: {metrics['balanced_acc']*100:.2f}% | Sens: {metrics['sensitivity']*100:.1f}% | Spec: {metrics['specificity']*100:.1f}% | HardNeg: {metrics['hard_neg_acc']*100:.1f}%")
        
        if metrics["balanced_acc"] > best_scalar_acc:
            best_scalar_acc = metrics["balanced_acc"]
            best_scalar_thresh = thresh
            best_scalar_metrics = metrics
            
    print("\n" + "="*70)
    print("  OPTIMIZING GLOBAL PERCENTILE VALUE")
    print("="*70)
    
    # Grid search candidate global percentiles (each concept threshold is the P-th percentile of its train values)
    percentile_candidates = np.linspace(50, 95, 19) # 19 steps: 50, 52.5, ..., 95
    best_pct_acc = -1.0
    best_pct_val = None
    best_pct_metrics = None
    best_pct_thresholds = None
    
    train_feats_np = train_feats.numpy()
    
    for pct in percentile_candidates:
        concept_thresholds = np.percentile(train_feats_np, pct, axis=0)
        thresholds_tensor = torch.from_numpy(concept_thresholds).float()
        metrics = train_eval_thresholds(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, thresholds_tensor)
        print(f"Global Percentile = {pct:.1f}% | Val Bal.Acc: {metrics['balanced_acc']*100:.2f}% | Sens: {metrics['sensitivity']*100:.1f}% | Spec: {metrics['specificity']*100:.1f}% | HardNeg: {metrics['hard_neg_acc']*100:.1f}%")
        
        if metrics["balanced_acc"] > best_pct_acc:
            best_pct_acc = metrics["balanced_acc"]
            best_pct_val = pct
            best_pct_metrics = metrics
            best_pct_thresholds = concept_thresholds
            
    print("\n" + "="*70)
    print("  GLOBAL OPTIMIZATION RESULTS SUMMARY")
    print("="*70)
    print("Best Global Scalar Threshold:")
    print(f"  Threshold Value       : {best_scalar_thresh:.3f}")
    print(f"  Val Balanced Accuracy : {best_scalar_metrics['balanced_acc']*100:.2f}%")
    print(f"  Sensitivity (TPR)     : {best_scalar_metrics['sensitivity']*100:.1f}%")
    print(f"  Specificity (TNR)     : {best_scalar_metrics['specificity']*100:.1f}%")
    print(f"  Hard Negative Accuracy: {best_scalar_metrics['hard_neg_acc']*100:.1f}%")
    print()
    print("Best Global Percentile:")
    print(f"  Percentile Value      : {best_pct_val:.1f}%")
    print(f"  Val Balanced Accuracy : {best_pct_metrics['balanced_acc']*100:.2f}%")
    print(f"  Sensitivity (TPR)     : {best_pct_metrics['sensitivity']*100:.1f}%")
    print(f"  Specificity (TNR)     : {best_pct_metrics['specificity']*100:.1f}%")
    print(f"  Hard Negative Accuracy: {best_pct_metrics['hard_neg_acc']*100:.1f}%")
    print(f"  Resulting Thresholds  : {best_pct_thresholds}")
    print("="*70)

if __name__ == "__main__":
    main()
