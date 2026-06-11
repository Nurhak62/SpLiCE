#!/usr/bin/env python3
"""
test_mlp_end2end.py

Trains both the MLP (predicting 23 rule components) and the Linear Layer (predicting 10 rules)
end-to-end using a joint multi-task loss:
  L_total = L_rules + lambda * L_components

This allows the MLP features to adapt to help rule prediction, while the auxiliary loss (lambda > 0)
forces them to retain their semantic alignment with the rule components.
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Insert coco directory to import cocologic_dataset_old
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cocologic_dataset_old import CocoLogicDataset, collate_cocologic

# ──────────────────────────────────────────────────────────────────────
# Model Definitions
# ──────────────────────────────────────────────────────────────────────

class MLPComponentsPredictor(nn.Module):
    """
    MLP architecture matching the one trained in mlp_components.py
    """
    def __init__(self, input_dim: int = 80, output_dim: int = 23, 
                 hidden_dims: tuple = (256, 128), dropout: float = 0.1, 
                 use_batchnorm: bool = True):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class End2EndAugmentedPredictor(nn.Module):
    """
    Combined model where both MLP and Linear Layer are trained jointly.
    """
    def __init__(self, mlp_model: nn.Module):
        super().__init__()
        self.mlp = mlp_model
        self.linear = nn.Linear(80 + 23, 10)
        print("End2End Model: Jointly training MLP (80 -> 23 components) and Linear (103 -> 10 rules)")

    def forward(self, x_80):
        # Pass through MLP to get predicted rule component logits
        mlp_logits = self.mlp(x_80)
        # Use soft sigmoid probabilities for continuous differentiability during training
        mlp_probs = torch.sigmoid(mlp_logits)
        
        # Concatenate raw concepts and predicted component probabilities
        x_103 = torch.cat([x_80, mlp_probs], dim=-1)
        rules_logits = self.linear(x_103)
        
        return rules_logits, mlp_logits


# ──────────────────────────────────────────────────────────────────────
# Helper Functions & Class Weights
# ──────────────────────────────────────────────────────────────────────

def compute_class_weights(targets: torch.Tensor, device):
    """
    Compute positive weights for BCEWithLogitsLoss to handle class imbalance.
    """
    num_positives = targets.sum(dim=0)
    num_negatives = targets.shape[0] - num_positives
    pos_weight = num_negatives / torch.clamp(num_positives, min=1.0)
    return pos_weight.to(device)


# Rule Names
RULE_NAMES = [
    "R1:SignalRide", 
    "R2:DoubleSrv", 
    "R3:HerdAlone", 
    "R4:DogOrCar",
    "R5:ThreeKind", 
    "R6:CarMajor", 
    "R7:EmptySeat", 
    "R8:SingleMode",
    "R9:PersTrans", 
    "R10:SurfTrip"
]


# ──────────────────────────────────────────────────────────────────────
# Metrics & Logging
# ──────────────────────────────────────────────────────────────────────

def evaluate_rule_metrics(preds: np.ndarray, gts: np.ndarray, neg_types: np.ndarray):
    """
    Calculate Balanced Acc, F1, Recall, Precision, and Hard Negatives Acc per rule.
    """
    results = []
    num_samples = preds.shape[0]
    
    for c in range(10):
        p_c = preds[:, c]
        g_c = gts[:, c]
        neg_c = neg_types[:, c]
        
        tp = int(((p_c == 1) & (g_c == 1)).sum())
        tn = int(((p_c == 0) & (g_c == 0)).sum())
        fp = int(((p_c == 1) & (g_c == 0)).sum())
        fn = int(((p_c == 0) & (g_c == 1)).sum())
        
        accuracy = (tp + tn) / num_samples if num_samples > 0 else 0.0
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        balanced_acc = (sensitivity + specificity) / 2.0
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = sensitivity
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Hard Negatives Accuracy
        hard_neg_mask = neg_c != 0
        num_hard = int(hard_neg_mask.sum())
        if num_hard > 0:
            hard_neg_preds = p_c[hard_neg_mask]
            hard_neg_gts = g_c[hard_neg_mask]
            hard_neg_correct = int((hard_neg_preds == hard_neg_gts).sum())
            hard_neg_acc = hard_neg_correct / num_hard
        else:
            hard_neg_acc = 0.0
            
        results.append({
            "name": RULE_NAMES[c],
            "accuracy": accuracy,
            "balanced_acc": balanced_acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "hard_neg_acc": hard_neg_acc,
            "num_hard": num_hard,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "gt_pos": tp + fn
        })
        
    return results


def print_evaluation_summary(results: list, num_samples: int, split_name: str):
    """
    Pretty-print a tabular summary of final rule-level metrics.
    """
    print(f"\n{'='*130}")
    print(f"  CocoLogic Joint Predictor (End-to-End) — {split_name} Split ({num_samples} samples)")
    print(f"{'='*130}")
    print(
        f"{'Rule':<20} "
        f"{'Acc':>7} {'BalAcc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'HardNegAcc':>11}  "
        f"{'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5} {'GT_Pos':>7}"
    )
    print("-" * 130)
    
    accs, bal_accs, precs, recs, f1s, hard_negs = [], [], [], [], [], []
    
    for r in results:
        hard_neg_str = f"{r['hard_neg_acc']*100:6.2f}%" if r['num_hard'] > 0 else "  N/A  "
        print(
            f"  {r['name']:<18} "
            f"{r['accuracy']*100:6.2f}% "
            f"{r['balanced_acc']*100:6.2f}% "
            f"{r['precision']*100:6.2f}% "
            f"{r['recall']*100:6.2f}% "
            f"{r['f1']*100:6.2f}% "
            f"{hard_neg_str:>11}  "
            f"{r['tp']:5d} {r['fp']:5d} {r['fn']:5d} {r['tn']:5d} {r['gt_pos']:7d}"
        )
        accs.append(r["accuracy"])
        bal_accs.append(r["balanced_acc"])
        precs.append(r["precision"])
        recs.append(r["recall"])
        f1s.append(r["f1"])
        if r['num_hard'] > 0:
            hard_negs.append(r["hard_neg_acc"])
            
    mean_acc = np.mean(accs) * 100
    mean_bal = np.mean(bal_accs) * 100
    geom_bal = np.exp(np.mean(np.log(np.clip(bal_accs, 1e-8, 1.0)))) * 100
    mean_prec = np.mean(precs) * 100
    mean_rec = np.mean(recs) * 100
    mean_f1 = np.mean(f1s) * 100
    mean_hard_neg = np.mean(hard_negs) * 100 if hard_negs else 0.0
    
    print("-" * 130)
    print(f"  {'Macro Mean':<18} {mean_acc:6.2f}% {mean_bal:6.2f}% {mean_prec:6.2f}% {mean_rec:6.2f}% {mean_f1:6.2f}% {mean_hard_neg:10.2f}%")
    print(f"  {'Geometric Mean Bal. Acc':<18}         {geom_bal:6.2f}%")
    print(f"{'='*130}\n")
    
    return geom_bal


# ──────────────────────────────────────────────────────────────────────
# Main Joint Training Loop
# ──────────────────────────────────────────────────────────────────────

def train_end2end(args):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    
    # Paths resolve
    base_dir = "/workspaces/SpLiCE/coco"
    train_json_path = os.path.join(base_dir, args.train_json)
    val_json_path = os.path.join(base_dir, args.val_json)
    
    # Datasets with use_rule_components=True (so we load both the 80 concept features AND the 23 components)
    train_dataset = CocoLogicDataset(
        json_path=train_json_path,
        use_clip_features=True,
        use_rule_components=True
    )
    
    val_dataset = CocoLogicDataset(
        json_path=val_json_path,
        use_clip_features=True,
        use_rule_components=True
    )
    
    # Loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_cocologic
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_cocologic
    )
    
    # Instantiate or Load Pre-trained MLP Model
    mlp_model = MLPComponentsPredictor(
        input_dim=80,
        output_dim=23,
        hidden_dims=(256, 128),
        dropout=0.1,
        use_batchnorm=True
    )
    
    if args.mlp_weights:
        print(f"Initializing MLP weights from: {args.mlp_weights}")
        mlp_model.load_state_dict(torch.load(args.mlp_weights, map_location="cpu"))
    else:
        print("Initializing MLP weights from scratch.")
        
    # Instantiate Joint Model
    model = End2EndAugmentedPredictor(mlp_model=mlp_model).to(device)
    
    # Loss functions & positive weights calculation
    # Compute class weights for components loss (23 targets)
    train_components_gt = train_dataset.items[0]["categories"] # Dummy item initialization
    all_train_components = []
    all_train_labels = []
    
    # Collect all targets from dataset items to calculate loss weights accurately
    for item in train_dataset.items:
        all_train_labels.append(item["labels"])
        
        # Load rule components
        rc = train_dataset.encode_rule_components(item["rule_components"])
        all_train_components.append(rc)
        
    all_train_components = torch.stack(all_train_components, dim=0)
    all_train_labels = torch.stack(all_train_labels, dim=0)
    
    if args.use_class_weights:
        pos_weights_components = compute_class_weights(all_train_components, device)
        pos_weights_rules = compute_class_weights(all_train_labels, device)
        print(f"Components Class Weights: {pos_weights_components.cpu().numpy().round(1)}")
        print(f"Rules Class Weights:      {pos_weights_rules.cpu().numpy().round(1)}")
        criterion_rules = nn.BCEWithLogitsLoss(pos_weight=pos_weights_rules)
        criterion_components = nn.BCEWithLogitsLoss(pos_weight=pos_weights_components)
    else:
        print("Class positive weighting is disabled.")
        criterion_rules = nn.BCEWithLogitsLoss()
        criterion_components = nn.BCEWithLogitsLoss()
        
    # Optimize both MLP and Linear Layer parameters
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    best_geom_mean = 0.0
    patience_counter = 0
    best_epoch = 1
    
    print(f"\nStarting End-to-End Joint Training (Lambda = {args.lambda_weight})...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_loss_rules = 0.0
        running_loss_comp = 0.0
        
        for categories_augmented, labels, _ in train_loader:
            # categories_augmented has shape (B, 103)
            x_80 = categories_augmented[:, :80].to(device)
            components_gt = categories_augmented[:, 80:].to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            rules_logits, mlp_logits = model(x_80)
            
            # Compute multi-task loss
            loss_rules = criterion_rules(rules_logits, labels)
            loss_comp = criterion_components(mlp_logits, components_gt)
            loss = loss_rules + args.lambda_weight * loss_comp
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * x_80.size(0)
            running_loss_rules += loss_rules.item() * x_80.size(0)
            running_loss_comp += loss_comp.item() * x_80.size(0)
            
        avg_train_loss = running_loss / len(train_dataset)
        avg_rules_loss = running_loss_rules / len(train_dataset)
        avg_comp_loss = running_loss_comp / len(train_dataset)
        
        # Validation evaluation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        all_neg_types = []
        
        with torch.no_grad():
            for categories_augmented, labels, neg_types in val_loader:
                x_80 = categories_augmented[:, :80].to(device)
                components_gt = categories_augmented[:, 80:].to(device)
                labels = labels.to(device)
                
                rules_logits, mlp_logits = model(x_80)
                loss_rules = criterion_rules(rules_logits, labels)
                loss_comp = criterion_components(mlp_logits, components_gt)
                loss = loss_rules + args.lambda_weight * loss_comp
                val_loss += loss.item() * x_80.size(0)
                
                preds = (rules_logits >= 0.0).float()
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())
                all_neg_types.append(neg_types.cpu())
                
        avg_val_loss = val_loss / len(val_dataset)
        all_preds = torch.cat(all_preds, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()
        all_neg_types = torch.cat(all_neg_types, dim=0).numpy()
        
        # Calculate validation metrics
        eval_res = evaluate_rule_metrics(all_preds, all_labels, all_neg_types)
        bal_accs = [r["balanced_acc"] for r in eval_res]
        geom_mean = np.exp(np.mean(np.log(np.clip(bal_accs, 1e-8, 1.0)))) * 100.0
        
        print(f"Epoch {epoch:03d}/{args.epochs:03d}: "
              f"train_loss={avg_train_loss:.4f} (rules={avg_rules_loss:.3f}, comp={avg_comp_loss:.3f}) | "
              f"val_loss={avg_val_loss:.4f} | Val Geom. Mean Bal. Acc={geom_mean:.2f}%")
              
        # Early Stopping Logic based on Validation Geometric Mean Balanced Accuracy
        if geom_mean > best_geom_mean:
            best_geom_mean = geom_mean
            patience_counter = 0
            torch.save(model.state_dict(), args.save_path)
            best_epoch = epoch
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}! Best Geom. Mean: {best_geom_mean:.2f}%")
                break
                
    print(f"\nTraining finished! Loading best joint model from epoch {best_epoch} (Val Geom. BalAcc: {best_geom_mean:.2f}%)...")
    model.load_state_dict(torch.load(args.save_path))
    model.eval()
    
    # Final Evaluation Report
    for split_name, loader in [("Train", train_loader), ("Val", val_loader)]:
        all_preds = []
        all_labels = []
        all_neg_types = []
        with torch.no_grad():
            for categories_augmented, labels, neg_types in loader:
                x_80 = categories_augmented[:, :80].to(device)
                rules_logits, _ = model(x_80)
                preds = (rules_logits >= 0.0).float()
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())
                all_neg_types.append(neg_types.cpu())
                
        all_preds = torch.cat(all_preds, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()
        all_neg_types = torch.cat(all_neg_types, dim=0).numpy()
        
        final_results = evaluate_rule_metrics(all_preds, all_labels, all_neg_types)
        print_evaluation_summary(final_results, len(all_labels), split_name)


# ──────────────────────────────────────────────────────────────────────
# Main CLI Entry Point
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MLP + Linear Rule Predictor jointly end-to-end.")
    parser.add_argument("--train_json", type=str, default="cocologic_train_final.json",
                        help="Train JSON name relative to coco/")
    parser.add_argument("--val_json", type=str, default="cocologic_test_final.json",
                        help="Val JSON name relative to coco/")
    parser.add_argument("--feature_type", type=str, choices=["siglip", "clip"], default="siglip",
                        help="Precomputed feature representation (siglip or clip)")
    parser.add_argument("--mlp_weights", type=str, default=None,
                        help="Optional pre-trained MLP weights checkpoint to initialize training. Defaults to None.")
    parser.add_argument("--lambda_weight", type=float, default=0.5,
                        help="Auxiliary loss weight for component predictions (L_total = L_rules + lambda * L_comp)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--use_class_weights", type=lambda x: (str(x).lower() == 'true'), default=True)
    parser.add_argument("--save_path", type=str, default="/workspaces/SpLiCE/coco/best_mlp_end2end.pth")
    parser.add_argument("--device", type=str, default=None)
    
    args = parser.parse_args()
    
    # Resolve default mlp_weights if not specified
    if args.mlp_weights is None:
        if args.feature_type == "siglip":
            args.mlp_weights = "/workspaces/SpLiCE/coco/best_mlp_components.pth"
        else:
            args.mlp_weights = "/workspaces/SpLiCE/coco/best_mlp_components_clip.pth"
            
    train_end2end(args)
