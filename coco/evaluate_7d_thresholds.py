import os
import argparse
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

# Helper to compute 7D features based on hard thresholds
def compute_hard_components_7d(features, thresholds):
    # features: (B, 4)
    active = features > thresholds.to(features.device)
    
    r1_p1 = active[..., idx_traffic_light] & active[..., idx_bicycle]
    r1_p2 = active[..., idx_traffic_light] & active[..., idx_bus]
    r1_p3 = active[..., idx_traffic_light] & active[..., idx_train]
    
    comps = torch.stack([r1_p1.float(), r1_p2.float(), r1_p3.float()], dim=-1)
    # Concatenate the 4 raw continuous concept features and the 3 logic features -> 7D
    return torch.cat([features, comps], dim=-1)

# Linear Predictor Model (7D input)
class LinearPredictor7D(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(7, 1)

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

# Standard training function for 7D features
def train_fixed_thresholds_7d(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, thresholds, method_name, print_results=True):
    train_comps = compute_hard_components_7d(train_feats, thresholds)
    val_comps = compute_hard_components_7d(val_feats, thresholds)
    
    train_dataset = TensorDataset(train_comps, train_labels, train_neg)
    val_dataset = TensorDataset(val_comps, val_labels, val_neg)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    model = LinearPredictor7D().to(device)
    num_pos = train_labels.sum()
    num_neg = len(train_labels) - num_pos
    pos_weight = (num_neg / torch.clamp(num_pos, min=1.0)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    best_balanced_acc = 0.0
    best_metrics = None
    
    for epoch in range(100):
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
            
    if print_results:
        print(f"{method_name:<25} | Best Bal.Acc: {best_metrics['balanced_acc']*100:.2f}% | Sens: {best_metrics['sensitivity']*100:.1f}% | Spec: {best_metrics['specificity']*100:.1f}% | HardNeg: {best_metrics['hard_neg_acc']*100:.1f}%")
    return best_metrics

# Differentiable 7D Model
class DifferentiableThresholdModel7D(nn.Module):
    def __init__(self, init_thresholds, k=15.0):
        super().__init__()
        self.thresholds = nn.Parameter(torch.tensor(init_thresholds, dtype=torch.float32))
        self.k = k
        self.linear = nn.Linear(7, 1)
        
    def forward(self, features):
        active = torch.sigmoid(self.k * (features - self.thresholds))
        
        # Soft logic AND
        r1_p1 = active[..., idx_traffic_light] * active[..., idx_bicycle]
        r1_p2 = active[..., idx_traffic_light] * active[..., idx_bus]
        r1_p3 = active[..., idx_traffic_light] * active[..., idx_train]
        
        soft_comps = torch.stack([r1_p1, r1_p2, r1_p3], dim=-1)
        x_7d = torch.cat([features, soft_comps], dim=-1)
        return self.linear(x_7d)

# Train differentiable 7D thresholds
def train_differentiable_7d(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, init_thresholds, reg_lambda=0.0):
    train_dataset = TensorDataset(train_feats, train_labels, train_neg)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    model = DifferentiableThresholdModel7D(init_thresholds.numpy(), k=15.0).to(device)
    num_pos = train_labels.sum()
    num_neg = len(train_labels) - num_pos
    pos_weight = (num_neg / torch.clamp(num_pos, min=1.0)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    best_balanced_acc = 0.0
    best_thresholds = None
    best_metrics = None
    ref_means = init_thresholds.to(device)
    
    for epoch in range(150):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            
            if reg_lambda > 0:
                reg_penalty = torch.sum((model.thresholds - ref_means) ** 2)
                loss = loss + reg_lambda * reg_penalty
                
            loss.backward()
            optimizer.step()
            
        current_thresholds = model.thresholds.detach().cpu()
        val_comps = compute_hard_components_7d(val_feats, current_thresholds)
        val_dataset_hard = TensorDataset(val_comps, val_labels, val_neg)
        val_loader_hard = DataLoader(val_dataset_hard, batch_size=64, shuffle=False)
        
        temp_predictor = LinearPredictor7D().to(device)
        temp_predictor.linear.weight.data = model.linear.weight.data.clone()
        temp_predictor.linear.bias.data = model.linear.bias.data.clone()
        
        metrics = evaluate(temp_predictor, val_loader_hard, device)
        if metrics["balanced_acc"] > best_balanced_acc:
            best_balanced_acc = metrics["balanced_acc"]
            best_thresholds = current_thresholds.clone()
            best_metrics = metrics
            
    method_name = f"Differentiable (lambda={reg_lambda})"
    print(f"{method_name:<25} | Best Bal.Acc: {best_metrics['balanced_acc']*100:.2f}% | Sens: {best_metrics['sensitivity']*100:.1f}% | Spec: {best_metrics['specificity']*100:.1f}% | HardNeg: {best_metrics['hard_neg_acc']*100:.1f}%")
    print(f"  Learned Thresholds: {best_thresholds.numpy()}")
    return best_metrics, best_thresholds

def run_global_grid_searches(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg):
    print("\n" + "="*80)
    print("  OPTIMIZING GLOBAL SCALAR THRESHOLD VALUE (7D)")
    print("="*80)
    
    scalar_candidates = np.linspace(0.05, 0.25, 21) # 21 steps
    best_scalar_acc = -1.0
    best_scalar_thresh = None
    best_scalar_metrics = None
    
    for thresh in scalar_candidates:
        thresholds_tensor = torch.tensor([thresh, thresh, thresh, thresh], dtype=torch.float32)
        metrics = train_fixed_thresholds_7d(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, thresholds_tensor, "", print_results=False)
        print(f"Global Scalar Thresh = {thresh:.3f} | Val Bal.Acc: {metrics['balanced_acc']*100:.2f}% | Sens: {metrics['sensitivity']*100:.1f}% | Spec: {metrics['specificity']*100:.1f}% | HardNeg: {metrics['hard_neg_acc']*100:.1f}%")
        
        if metrics["balanced_acc"] > best_scalar_acc:
            best_scalar_acc = metrics["balanced_acc"]
            best_scalar_thresh = thresh
            best_scalar_metrics = metrics
            
    print("\n" + "="*80)
    print("  OPTIMIZING GLOBAL PERCENTILE VALUE (7D)")
    print("="*80)
    
    percentile_candidates = np.linspace(50, 95, 10) # 10 steps
    best_pct_acc = -1.0
    best_pct_val = None
    best_pct_metrics = None
    best_pct_thresholds = None
    
    train_feats_np = train_feats.numpy()
    
    for pct in percentile_candidates:
        concept_thresholds = np.percentile(train_feats_np, pct, axis=0)
        thresholds_tensor = torch.from_numpy(concept_thresholds).float()
        metrics = train_fixed_thresholds_7d(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, thresholds_tensor, "", print_results=False)
        print(f"Global Percentile = {pct:.1f}% | Val Bal.Acc: {metrics['balanced_acc']*100:.2f}% | Sens: {metrics['sensitivity']*100:.1f}% | Spec: {metrics['specificity']*100:.1f}% | HardNeg: {metrics['hard_neg_acc']*100:.1f}%")
        
        if metrics["balanced_acc"] > best_pct_acc:
            best_pct_acc = metrics["balanced_acc"]
            best_pct_val = pct
            best_pct_metrics = metrics
            best_pct_thresholds = concept_thresholds
            
    print("\n" + "="*80)
    print("  GLOBAL OPTIMIZATION RESULTS SUMMARY (7D)")
    print("="*80)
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
    print("="*80)

def main():
    cache_features_train = "/root/.gemini/antigravity-cli/brain/1130f8aa-e7b1-4f28-9fad-cdb8725e4c64/scratch/features_train.npy"
    cache_features_val = "/root/.gemini/antigravity-cli/brain/1130f8aa-e7b1-4f28-9fad-cdb8725e4c64/scratch/features_val.npy"
    train_json = "/workspaces/SpLiCE/coco/cocologic_train_final.json"
    val_json = "/workspaces/SpLiCE/coco/cocologic_test_final.json"
    
    train_feats = torch.from_numpy(np.load(cache_features_train)).float()
    val_feats = torch.from_numpy(np.load(cache_features_val)).float()
    
    train_labels, train_neg = load_labels(train_json)
    val_labels, val_neg = load_labels(val_json)
    
    print("Starting evaluation of different thresholding methods on 7D features (Concepts + Logic components)...\n")
    print(f"{'Method':<25} | {'Val Bal.Acc':<12} | {'Sens':<6} | {'Spec':<6} | {'HardNeg':<8}")
    print("-" * 70)
    
    # 1. Global Mean
    mean_thresholds = torch.mean(train_feats, dim=0)
    train_fixed_thresholds_7d(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, mean_thresholds, "Global Mean")
    
    # 2. Global Percentile 80
    p80_thresholds = torch.from_numpy(np.percentile(train_feats.numpy(), 80, axis=0)).float()
    train_fixed_thresholds_7d(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, p80_thresholds, "Global Percentile 80")
    
    # 3. Global Percentile 90
    p90_thresholds = torch.from_numpy(np.percentile(train_feats.numpy(), 90, axis=0)).float()
    train_fixed_thresholds_7d(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, p90_thresholds, "Global Percentile 90")
    
    # 4. F1 Concept-level thresholds
    opt_f1_thresholds = torch.tensor([0.06297467, 0.09070083, 0.1650937, 0.19457937], dtype=torch.float32)
    train_fixed_thresholds_7d(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, opt_f1_thresholds, "Optimized F1 (Concepts)")
    
    # 5. Differentiable threshold learning on 7D (lambda = 0.0)
    train_differentiable_7d(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, mean_thresholds, reg_lambda=0.0)
    
    # 6. Differentiable threshold learning on 7D (lambda = 5.0)
    train_differentiable_7d(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg, mean_thresholds, reg_lambda=5.0)
    
    # 7. Run global scalar and percentile searches
    run_global_grid_searches(train_feats, train_labels, train_neg, val_feats, val_labels, val_neg)

if __name__ == "__main__":
    main()
