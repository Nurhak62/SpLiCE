#!/usr/bin/env python3
"""
train_linear_augmented.py

Trains a Linear Layer predicting the 10 CocoLogic rules from an augmented input space of 103 dimensions:
- 80 precomputed CLIP/SigLIP concept features.
- 23 predicted rule component activations from a pre-trained frozen MLP.

Logs Balanced Accuracy, F1-Score, Recall, Precision, and Hard Negatives Accuracy per rule.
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
                 hidden_dims: tuple = (256, 128), dropout: float = 0.0, 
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


class AugmentedLinearPredictor(nn.Module):
    """
    Model combining a frozen pre-trained MLP and a trainable Linear Layer.
    Appends 23 predicted rule components to 80 concept features -> 103 input features.
    """
    def __init__(self, mlp_model: nn.Module, mlp_activation: str = "sigmoid"):
        super().__init__()
        self.mlp = mlp_model
        # Freeze MLP parameters
        for p in self.mlp.parameters():
            p.requires_grad = False
        self.mlp.eval()
        
        self.mlp_activation = mlp_activation
        self.linear = nn.Linear(80 + 23, 10)
        print(f"Augmented Model: Linear(80 + 23 predicted rule components -> 10 rules)")

    def forward(self, x_80):
        # x_80 has shape (B, 80)
        with torch.no_grad():
            mlp_logits = self.mlp(x_80)
            if self.mlp_activation == "sigmoid":
                mlp_features = torch.sigmoid(mlp_logits)
            elif self.mlp_activation == "threshold":
                # Convert to binary predictions using 0.5 threshold on sigmoid
                mlp_features = (mlp_logits >= 0.0).float()
            else:
                raise ValueError(f"Unknown mlp_activation: {self.mlp_activation}")
        
        # Concatenate along feature dimension
        x_103 = torch.cat([x_80, mlp_features], dim=-1)
        return self.linear(x_103)


# ──────────────────────────────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────────────────────────────

def compute_class_weights(dataloader, device):
    """
    Compute positive weights for BCEWithLogitsLoss to handle class imbalance.
    """
    all_labels = []
    for _, labels, _ in dataloader:
        all_labels.append(labels)
    all_labels = torch.cat(all_labels, dim=0)
    num_positives = all_labels.sum(dim=0)
    num_negatives = all_labels.shape[0] - num_positives
    pos_weight = num_negatives / torch.clamp(num_positives, min=1.0)
    return pos_weight.to(device)


# Rule Names for logging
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

def evaluate_metrics(preds: np.ndarray, gts: np.ndarray, neg_types: np.ndarray):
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
    print(f"  CocoLogic Rules Predictor — {split_name} Split ({num_samples} samples)")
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
# Main Training Logic
# ──────────────────────────────────────────────────────────────────────

def train_augmented_linear(args):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    
    # Paths resolve
    base_dir = "/workspaces/SpLiCE/coco"
    train_json_path = os.path.join(base_dir, args.train_json)
    val_json_path = os.path.join(base_dir, args.val_json)
    
    # Datasets
    train_dataset = CocoLogicDataset(
        json_path=train_json_path,
        use_clip_features=True
    )
    
    val_dataset = CocoLogicDataset(
        json_path=val_json_path,
        use_clip_features=True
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
    
    # Load Pre-trained Frozen MLP Model
    print(f"Loading pre-trained MLP weights from: {args.mlp_weights}")
    mlp_model = MLPComponentsPredictor(
        input_dim=80,
        output_dim=23,
        hidden_dims=(256, 128),
        dropout=0.1,
        use_batchnorm=True
    )
    mlp_model.load_state_dict(torch.load(args.mlp_weights, map_location="cpu"))
    mlp_model.to(device)
    
    # Instantiate Augmented Linear Predictor
    model = AugmentedLinearPredictor(
        mlp_model=mlp_model,
        mlp_activation=args.mlp_activation
    ).to(device)
    
    # Loss & Weights
    if args.use_class_weights:
        pos_weights = compute_class_weights(train_loader, device)
        print(f"Class positive weights computed: {pos_weights.cpu().numpy().round(2)}")
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    else:
        print("Class positive weighting is disabled.")
        criterion = nn.BCEWithLogitsLoss()
        
    optimizer = optim.Adam(model.linear.parameters(), lr=args.lr)
    
    best_geom_mean = 0.0
    patience_counter = 0
    best_epoch = 1
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for categories, labels, _ in train_loader:
            categories = categories.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(categories)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * categories.size(0)
            
        avg_train_loss = running_loss / len(train_dataset)
        
        # Validation evaluation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        all_neg_types = []
        
        with torch.no_grad():
            for categories, labels, neg_types in val_loader:
                categories = categories.to(device)
                labels = labels.to(device)
                
                outputs = model(categories)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * categories.size(0)
                
                preds = (outputs >= 0.0).float()
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())
                all_neg_types.append(neg_types.cpu())
                
        avg_val_loss = val_loss / len(val_dataset)
        all_preds = torch.cat(all_preds, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()
        all_neg_types = torch.cat(all_neg_types, dim=0).numpy()
        
        # Metrics & Geom Mean
        eval_res = evaluate_metrics(all_preds, all_labels, all_neg_types)
        bal_accs = [r["balanced_acc"] for r in eval_res]
        geom_mean = np.exp(np.mean(np.log(np.clip(bal_accs, 1e-8, 1.0)))) * 100.0
        
        print(f"Epoch {epoch:03d}/{args.epochs:03d}: train_loss={avg_train_loss:.4f}, "
              f"val_loss={avg_val_loss:.4f}, Geom. Mean Bal. Acc={geom_mean:.2f}%")
              
        # Early Stopping Logic (Monitors validation Geometric Mean Balanced Accuracy)
        if geom_mean > best_geom_mean:
            best_geom_mean = geom_mean
            patience_counter = 0
            torch.save(model.linear.state_dict(), args.save_path)
            best_epoch = epoch
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}! Best Geom. Mean: {best_geom_mean:.2f}%")
                break
                
    print(f"\nTraining finished! Loading best linear layer weights from epoch {best_epoch}...")
    model.linear.load_state_dict(torch.load(args.save_path))
    model.eval()
    
    # Final Evaluation Report
    for split_name, loader in [("Train", train_loader), ("Val", val_loader)]:
        all_preds = []
        all_labels = []
        all_neg_types = []
        with torch.no_grad():
            for categories, labels, neg_types in loader:
                categories = categories.to(device)
                outputs = model(categories)
                preds = (outputs >= 0.0).float()
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())
                all_neg_types.append(neg_types.cpu())
                
        all_preds = torch.cat(all_preds, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()
        all_neg_types = torch.cat(all_neg_types, dim=0).numpy()
        
        final_results = evaluate_metrics(all_preds, all_labels, all_neg_types)
        print_evaluation_summary(final_results, len(all_labels), split_name)


# ──────────────────────────────────────────────────────────────────────
# Main Entry Point
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Linear Rule Predictor with Augmented MLP component features.")
    parser.add_argument("--train_json", type=str, default="cocologic_train_final.json",
                        help="Train JSON name relative to coco/")
    parser.add_argument("--val_json", type=str, default="cocologic_test_final.json",
                        help="Val JSON name relative to coco/")
    parser.add_argument("--feature_type", type=str, choices=["siglip", "clip"], default="siglip",
                        help="Precomputed feature representation (siglip or clip)")
    parser.add_argument("--mlp_weights", type=str, default=None,
                        help="Path to pre-trained MLP weight file. Auto-selects based on feature_type if None.")
    parser.add_argument("--mlp_activation", type=str, choices=["sigmoid", "threshold"], default="sigmoid",
                        help="Activation/features to extract from the MLP (sigmoid/probabilities or threshold/binary)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--use_class_weights", type=lambda x: (str(x).lower() == 'true'), default=True)
    parser.add_argument("--save_path", type=str, default="/workspaces/SpLiCE/coco/best_linear_augmented.pth")
    parser.add_argument("--device", type=str, default=None)
    
    args = parser.parse_args()
    
    # Auto-resolve weight path if not specified
    if args.mlp_weights is None:
        if args.feature_type == "siglip":
            args.mlp_weights = "/workspaces/SpLiCE/coco/best_mlp_components.pth"
        else:
            args.mlp_weights = "/workspaces/SpLiCE/coco/best_mlp_components_clip.pth"
            
    train_augmented_linear(args)
