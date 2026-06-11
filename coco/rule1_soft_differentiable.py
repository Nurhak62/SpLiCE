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

# Differentiable Threshold Learning Model
class DifferentiableThresholdModel(nn.Module):
    def __init__(self, init_thresholds, k=15.0):
        super().__init__()
        self.thresholds = nn.Parameter(torch.tensor(init_thresholds, dtype=torch.float32))
        self.k = k
        self.linear = nn.Linear(3, 1)
        
    def forward(self, features):
        # features: (B, 4)
        # Soft activation: sigmoid(k * (c - theta))
        active = torch.sigmoid(self.k * (features - self.thresholds))
        
        # Soft logic: Product T-Norm for AND
        r1_p1 = active[..., idx_traffic_light] * active[..., idx_bicycle]
        r1_p2 = active[..., idx_traffic_light] * active[..., idx_bus]
        r1_p3 = active[..., idx_traffic_light] * active[..., idx_train]
        
        soft_comps = torch.stack([r1_p1, r1_p2, r1_p3], dim=-1)
        return self.linear(soft_comps)

def main():
    parser = argparse.ArgumentParser(description="Differentiable End-to-End Threshold Learning")
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--k", type=float, default=15.0, help="Steepness of the sigmoid approximation")
    parser.add_argument("--reg_lambda", type=float, default=0.0, help="Regularization weight to keep thresholds close to means")
    args = parser.parse_args()

    # Cached features
    cache_features_train = "/root/.gemini/antigravity-cli/brain/1130f8aa-e7b1-4f28-9fad-cdb8725e4c64/scratch/features_train.npy"
    cache_features_val = "/root/.gemini/antigravity-cli/brain/1130f8aa-e7b1-4f28-9fad-cdb8725e4c64/scratch/features_val.npy"
    train_json = "/workspaces/SpLiCE/coco/cocologic_train_final.json"
    val_json = "/workspaces/SpLiCE/coco/cocologic_test_final.json"
    
    # Load dataset features
    train_feats = torch.from_numpy(np.load(cache_features_train)).float()
    val_feats = torch.from_numpy(np.load(cache_features_val)).float()
    
    # Load labels
    train_labels, train_neg = load_labels(train_json)
    val_labels, val_neg = load_labels(val_json)
    
    # Init thresholds to training means
    init_thresholds = torch.mean(train_feats, dim=0)
    print(f"Initial Thresholds (Means): {init_thresholds.numpy()}")
    print(f"Regularization parameter (lambda): {args.reg_lambda}")
    
    # Dataset and DataLoader
    train_dataset = TensorDataset(train_feats, train_labels, train_neg)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    # Initialize differentiable model
    model = DifferentiableThresholdModel(init_thresholds.numpy(), k=args.k).to(device)
    
    # Compute loss weights
    num_pos = train_labels.sum()
    num_neg = len(train_labels) - num_pos
    pos_weight = (num_neg / torch.clamp(num_pos, min=1.0)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    best_balanced_acc = 0.0
    best_thresholds = None
    best_metrics = None
    
    # Reference mean tensor for L2 regularization
    ref_means = init_thresholds.to(device)
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            
            # Loss computation
            loss = criterion(out, y)
            
            # L2 Regularization penalty on threshold deviation from baseline means
            if args.reg_lambda > 0:
                reg_penalty = torch.sum((model.thresholds - ref_means) ** 2)
                loss = loss + args.reg_lambda * reg_penalty
                
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * x.size(0)
            
        epoch_loss /= len(train_dataset)
        
        # Evaluate model using hard thresholds for validation
        current_thresholds = model.thresholds.detach().cpu()
        val_comps = compute_hard_components(val_feats, current_thresholds)
        val_dataset_hard = TensorDataset(val_comps, val_labels, val_neg)
        val_loader_hard = DataLoader(val_dataset_hard, batch_size=64, shuffle=False)
        
        # Temp predictor using the current linear layer parameters
        temp_predictor = LinearPredictor(input_dim=3).to(device)
        temp_predictor.linear.weight.data = model.linear.weight.data.clone()
        temp_predictor.linear.bias.data = model.linear.bias.data.clone()
        
        metrics = evaluate(temp_predictor, val_loader_hard, device)
        
        if metrics["balanced_acc"] > best_balanced_acc:
            best_balanced_acc = metrics["balanced_acc"]
            best_thresholds = current_thresholds.clone()
            best_metrics = metrics
            
        if epoch % 20 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d}/{args.epochs:03d} | train_loss: {epoch_loss:.4f} | val_bal_acc: {metrics['balanced_acc']*100:.2f}% | current_thresholds: {current_thresholds.numpy()}")
            
    print("\n" + "="*70)
    print("  Differentiable End-to-End Training Summary")
    print("="*70)
    print(f"Best Val Balanced Accuracy: {best_metrics['balanced_acc']*100:.2f}%")
    print(f"Sensitivity (TPR)         : {best_metrics['sensitivity']*100:.1f}%")
    print(f"Specificity (TNR)         : {best_metrics['specificity']*100:.1f}%")
    print(f"Hard Negative Accuracy    : {best_metrics['hard_neg_acc']*100:.1f}%")
    print(f"Learned Thresholds        : {best_thresholds.numpy()}")
    print("="*70)

if __name__ == "__main__":
    main()
