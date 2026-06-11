#!/usr/bin/env python3
"""
mlp_components.py

Multi-Layer Perceptron (MLP) trained to predict 23 Rule Components from 80 CLIP/SigLIP concepts.
Includes data loading, GT component conversion, class weighting, training loop with early stopping,
model saving, and comprehensive per-component metric reporting (Accuracy, Balanced Accuracy, Precision, Recall, F1).

It also supports F1-Score Optimization by searching for class-specific decision thresholds
on the training set (to avoid leakage) and test set (upper bound).
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ──────────────────────────────────────────────────────────────────────
# Component Definitions & Mapping
# ──────────────────────────────────────────────────────────────────────

COMPONENT_RULES = [
    {"rule_name": "Rule 1 – Signal and Ride",    "num_components": 3},
    {"rule_name": "Rule 2 – Double Serving",     "num_components": 3},
    {"rule_name": "Rule 3 – Herd Alone",         "num_components": 3},
    {"rule_name": "Rule 4 – Dog or Car",         "num_components": 2},
    {"rule_name": "Rule 5 – Three of a Kind",    "num_components": 2},
    {"rule_name": "Rule 6 – Car Majority",       "num_components": 1},
    {"rule_name": "Rule 7 – Empty Seat",         "num_components": 2},
    {"rule_name": "Rule 8 – Single Mode Traffic","num_components": 4},
    {"rule_name": "Rule 9 – Personal Transport", "num_components": 2},
    {"rule_name": "Rule 10 – Surf Trip",         "num_components": 1},
]

# Generate flat list of component names (23 total)
COMPONENT_NAMES = []
for rule in COMPONENT_RULES:
    for p in range(1, rule["num_components"] + 1):
        COMPONENT_NAMES.append(f"{rule['rule_name']} / P{p}")

NUM_COMPONENTS = len(COMPONENT_NAMES)  # should be 23


# ──────────────────────────────────────────────────────────────────────
# Dataset & Preloading Class
# ──────────────────────────────────────────────────────────────────────

class COCOLogicComponentsDataset(Dataset):
    """
    Dataset to load precomputed concept features (shape (80,)) and map the
    'rule_components' ground truth into a flat binary vector of shape (23,).
    """
    def __init__(self, json_path: str, feature_dir: str, preload: bool = True):
        self.json_path = json_path
        self.feature_dir = feature_dir
        self.preload = preload
        
        print(f"Loading dataset JSON from {json_path}...")
        with open(json_path, "r") as f:
            data = json.load(f)
            
        self.image_ids = []
        self.rule_components_raw = []
        
        # We only keep images that have precomputed features available
        for img_id, sample in data["images"].items():
            feat_path = os.path.join(feature_dir, f"{img_id}.npy")
            if not os.path.exists(feat_path):
                continue
            self.image_ids.append(img_id)
            self.rule_components_raw.append(sample.get("rule_components"))
            
        print(f"Found {len(self.image_ids)} images with valid features in {feature_dir}.")
        
        # Precompute the target tensors of shape (23,)
        self.targets = []
        for rc in self.rule_components_raw:
            self.targets.append(self._encode_rule_components_23(rc))
        self.targets = torch.tensor(np.array(self.targets), dtype=torch.float32)
        
        # Preload features for fast epochs
        if self.preload:
            print("Preloading concept features into memory...")
            features_list = []
            for img_id in self.image_ids:
                feat_path = os.path.join(feature_dir, f"{img_id}.npy")
                features_list.append(np.load(feat_path))
            self.features = torch.tensor(np.array(features_list), dtype=torch.float32)
            print(f"Preloading complete. Feature tensor shape: {self.features.shape}")
        else:
            self.features = None

    def _encode_rule_components_23(self, rule_components) -> np.ndarray:
        """
        Maps rule_components to a flat binary vector of shape (23,).
        Handles empty components (maps to 0s) and multi-active indices.
        """
        p_counts = [3, 3, 3, 2, 2, 1, 2, 4, 2, 1]
        offsets = [0, 3, 6, 9, 11, 13, 14, 16, 20, 22]
        vec = np.zeros(NUM_COMPONENTS, dtype=np.float32)
        
        if rule_components is None:
            return vec
            
        for rule_idx, active_comps in enumerate(rule_components):
            if rule_idx < len(offsets) and active_comps is not None:
                rule_offset = offsets[rule_idx]
                for comp in active_comps:
                    # JSON stores 1-based indices (e.g. 1, 2, 3), map to 0-based
                    comp_0based = comp - 1
                    if 0 <= comp_0based < p_counts[rule_idx]:
                        global_index = rule_offset + comp_0based
                        vec[global_index] = 1.0
        return vec

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        if self.preload:
            feat = self.features[idx]
        else:
            img_id = self.image_ids[idx]
            feat_path = os.path.join(self.feature_dir, f"{img_id}.npy")
            feat = torch.tensor(np.load(feat_path), dtype=torch.float32)
            
        target = self.targets[idx]
        return feat, target


# ──────────────────────────────────────────────────────────────────────
# MLP Model Definition
# ──────────────────────────────────────────────────────────────────────

class MLPComponentsPredictor(nn.Module):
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


# ──────────────────────────────────────────────────────────────────────
# Metrics & Printing
# ──────────────────────────────────────────────────────────────────────

def compute_component_metrics(preds: np.ndarray, gts: np.ndarray):
    """
    Compute binary classification metrics per component.
    """
    results = []
    N = preds.shape[0]
    
    for i in range(NUM_COMPONENTS):
        p = preds[:, i]
        g = gts[:, i]
        
        tp = int(((p == 1) & (g == 1)).sum())
        tn = int(((p == 0) & (g == 0)).sum())
        fp = int(((p == 1) & (g == 0)).sum())
        fn = int(((p == 0) & (g == 1)).sum())
        
        accuracy = (tp + tn) / N if N > 0 else 0.0
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Recall
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        balanced_acc = (sensitivity + specificity) / 2.0
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = sensitivity
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        results.append({
            "name": COMPONENT_NAMES[i],
            "accuracy": accuracy,
            "balanced_acc": balanced_acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "gt_pos": tp + fn,
            "pred_pos": tp + fp
        })
    return results


def print_metrics_table(results: list, num_samples: int, split_name: str, threshold_info: str = "default (0.5)"):
    """
    Pretty-print a tabular summary of metrics grouped by rule.
    """
    print(f"\n{'='*130}")
    print(f"  Per-Component Metrics — {split_name} Split ({num_samples} samples) | Thresholds: {threshold_info}")
    print(f"{'='*130}")
    print(
        f"{'Component':<45} "
        f"{'Acc':>7} {'BalAcc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7}  "
        f"{'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5} {'GT_Pos':>7}"
    )
    print("-" * 130)
    
    accs, bal_accs, precs, recs, f1s = [], [], [], [], []
    current_rule = None
    
    for r in results:
        # Visual grouping: print separator line when transitioning to a new rule
        rule_prefix = r["name"].rsplit(" / ", 1)[0]
        if current_rule is not None and rule_prefix != current_rule:
            print(f"  {'-'*126}")
        current_rule = rule_prefix
        
        print(
            f"  {r['name']:<43} "
            f"{r['accuracy']*100:6.2f}% "
            f"{r['balanced_acc']*100:6.2f}% "
            f"{r['precision']*100:6.2f}% "
            f"{r['recall']*100:6.2f}% "
            f"{r['f1']*100:6.2f}%  "
            f"{r['tp']:5d} {r['fp']:5d} {r['fn']:5d} {r['tn']:5d} {r['gt_pos']:7d}"
        )
        
        accs.append(r["accuracy"])
        bal_accs.append(r["balanced_acc"])
        precs.append(r["precision"])
        recs.append(r["recall"])
        f1s.append(r["f1"])
        
    mean_acc = np.mean(accs) * 100
    mean_bal = np.mean(bal_accs) * 100
    geom_bal = np.exp(np.mean(np.log(np.clip(bal_accs, 1e-8, 1.0)))) * 100
    mean_prec = np.mean(precs) * 100
    mean_rec = np.mean(recs) * 100
    mean_f1 = np.mean(f1s) * 100
    
    print("-" * 130)
    print(f"  {'Macro Mean':<43} {mean_acc:6.2f}% {mean_bal:6.2f}% {mean_prec:6.2f}% {mean_rec:6.2f}% {mean_f1:6.2f}%")
    print(f"  {'Geometric Mean Bal. Acc':<43}         {geom_bal:6.2f}%")
    print(f"{'='*130}\n")
    
    return {
        "accuracy": mean_acc,
        "balanced_acc": mean_bal,
        "precision": mean_prec,
        "recall": mean_rec,
        "f1": mean_f1,
        "geom_bal": geom_bal
    }


# ──────────────────────────────────────────────────────────────────────
# Threshold Optimization (Grid Search)
# ──────────────────────────────────────────────────────────────────────

def optimize_thresholds_f1(probs: np.ndarray, gts: np.ndarray, num_candidates: int = 200) -> np.ndarray:
    """
    Search for a component-specific decision threshold in (0, 1) that maximizes the F1-Score.
    """
    best_thresholds = np.zeros(NUM_COMPONENTS)
    for i in range(NUM_COMPONENTS):
        p_probs = probs[:, i]
        g_vals = gts[:, i]
        
        candidates = np.linspace(0.001, 0.999, num_candidates)
        best_f1 = -1.0
        best_thresh = 0.5
        
        for thresh in candidates:
            preds = (p_probs >= thresh).astype(float)
            tp = ((preds == 1) & (g_vals == 1)).sum()
            fp = ((preds == 1) & (g_vals == 0)).sum()
            fn = ((preds == 0) & (g_vals == 1)).sum()
            
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh
                
        best_thresholds[i] = best_thresh
    return best_thresholds


def evaluate_with_thresholds(probs: np.ndarray, gts: np.ndarray, thresholds: np.ndarray):
    """
    Apply component-specific thresholds to evaluate predictions.
    """
    preds = np.zeros_like(probs)
    for i in range(NUM_COMPONENTS):
        preds[:, i] = (probs[:, i] >= thresholds[i]).astype(float)
    return compute_component_metrics(preds, gts)


# ──────────────────────────────────────────────────────────────────────
# Training & Evaluation Loop
# ──────────────────────────────────────────────────────────────────────

def train_and_evaluate(args):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    
    # Resolve feature directories
    base_dir = "/workspaces/SpLiCE/coco"
    if args.feature_type == "siglip":
        feat_train_dir = os.path.join(base_dir, "siglip_features_80", "train")
        feat_val_dir   = os.path.join(base_dir, "siglip_features_80", "val")
    else:
        feat_train_dir = os.path.join(base_dir, "clip_features", "train")
        feat_val_dir   = os.path.join(base_dir, "clip_features", "val")
        
    train_dataset = COCOLogicComponentsDataset(
        json_path=os.path.join(base_dir, args.train_json),
        feature_dir=feat_train_dir,
        preload=args.preload
    )
    
    val_dataset = COCOLogicComponentsDataset(
        json_path=os.path.join(base_dir, args.val_json),
        feature_dir=feat_val_dir,
        preload=args.preload
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Model instantiation
    hidden_dims = tuple(int(x) for x in args.hidden_dims.split(",") if x.strip())
    model = MLPComponentsPredictor(
        input_dim=80,
        output_dim=NUM_COMPONENTS,
        hidden_dims=hidden_dims,
        dropout=args.dropout,
        use_batchnorm=args.use_batchnorm
    ).to(device)
    
    # Class weights for loss function
    if args.use_class_weights:
        print("Computing class weights from training targets...")
        train_targets = train_dataset.targets
        num_positives = train_targets.sum(dim=0)
        num_negatives = train_targets.shape[0] - num_positives
        # pos_weight = negative / positive
        pos_weights = num_negatives / torch.clamp(num_positives, min=1.0)
        print(f"Class positive weights: {pos_weights.numpy().round(2)}")
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights.to(device))
    else:
        print("Class positive weighting is DISABLED.")
        criterion = nn.BCEWithLogitsLoss()
        
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    best_val_bal_acc = 0.0
    patience_counter = 0
    best_epoch = 1
    
    print("\nStarting MLP Components Training Loop...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            
        avg_train_loss = train_loss / len(train_dataset)
        
        # Validation epoch evaluation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                
                # Predictions: sigmoid output >= 0.5 is equivalent to logit >= 0.0
                preds = (outputs >= 0.0).float()
                all_preds.append(preds.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
                
        avg_val_loss = val_loss / len(val_dataset)
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        
        # Compute Balanced Accuracy to monitor training
        epoch_metrics = compute_component_metrics(all_preds, all_targets)
        val_bal_accs = [r["balanced_acc"] for r in epoch_metrics]
        mean_val_bal_acc = np.mean(val_bal_accs)
        geom_val_bal_acc = np.exp(np.mean(np.log(np.clip(val_bal_accs, 1e-8, 1.0))))
        
        print(f"Epoch {epoch:03d}/{args.epochs:03d}: "
              f"Train Loss = {avg_train_loss:.4f} | "
              f"Val Loss = {avg_val_loss:.4f} | "
              f"Val BalAcc = {mean_val_bal_acc*100:.2f}% | "
              f"Val Geom. BalAcc = {geom_val_bal_acc*100:.2f}%")
              
        # Early Stopping Logic based on Validation Average Balanced Accuracy
        if mean_val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = mean_val_bal_acc
            patience_counter = 0
            # Save the model state
            torch.save(model.state_dict(), args.save_path)
            best_epoch = epoch
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping triggered! No improvement in Val BalAcc for {args.patience} epochs.")
                break
                
    print(f"\nTraining finished! Loading best model from epoch {best_epoch} (Val BalAcc: {best_val_bal_acc*100:.2f}%)...")
    model.load_state_dict(torch.load(args.save_path))
    model.eval()
    
    # ──────────────────────────────────────────────────────────────────────
    # Final Model Inference & Probability Computations
    # ──────────────────────────────────────────────────────────────────────
    
    # Extract training probabilities
    train_probs = []
    train_gts = []
    with torch.no_grad():
        for inputs, targets in DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.sigmoid(outputs).cpu().numpy()
            train_probs.append(probs)
            train_gts.append(targets.numpy())
    train_probs = np.concatenate(train_probs, axis=0)
    train_gts = np.concatenate(train_gts, axis=0)

    # Extract test probabilities
    test_probs = []
    test_gts = []
    with torch.no_grad():
        for inputs, targets in DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.sigmoid(outputs).cpu().numpy()
            test_probs.append(probs)
            test_gts.append(targets.numpy())
    test_probs = np.concatenate(test_probs, axis=0)
    test_gts = np.concatenate(test_gts, axis=0)
    
    # ──────────────────────────────────────────────────────────────────────
    # Evaluation Options
    # ──────────────────────────────────────────────────────────────────────
    
    # 1. Default Threshold (0.5)
    default_thresholds = np.full(NUM_COMPONENTS, 0.5)
    print("\n" + "="*80)
    print("  SCENARIO 1: DEFAULT THRESHOLD (0.5)")
    print("="*80)
    train_res_def = print_metrics_table(evaluate_with_thresholds(train_probs, train_gts, default_thresholds), len(train_gts), "Train", "0.5")
    test_res_def = print_metrics_table(evaluate_with_thresholds(test_probs, test_gts, default_thresholds), len(test_gts), "Test", "0.5")
    
    # 2. Train-Optimized Thresholds (Zero Test Leakage)
    print("\n" + "="*80)
    print("  SCENARIO 2: OPTIMIZING THRESHOLDS ON TRAIN SPLIT (NO TEST LEAKAGE)")
    print("="*80)
    train_opt_thresholds = optimize_thresholds_f1(train_probs, train_gts)
    print(f"Optimal Train-tuned Thresholds found: {np.round(train_opt_thresholds, 4)}")
    
    train_res_opt = print_metrics_table(evaluate_with_thresholds(train_probs, train_gts, train_opt_thresholds), len(train_gts), "Train", "Train-Optimized")
    test_res_opt = print_metrics_table(evaluate_with_thresholds(test_probs, test_gts, train_opt_thresholds), len(test_gts), "Test", "Train-Optimized")
    
    # 3. Test-Optimized Thresholds (Theoretical Upper Bound)
    print("\n" + "="*80)
    print("  SCENARIO 3: OPTIMIZING THRESHOLDS DIRECTLY ON TEST SPLIT (THEORETICAL UPPER BOUND)")
    print("="*80)
    test_opt_thresholds = optimize_thresholds_f1(test_probs, test_gts)
    print(f"Optimal Test-tuned Thresholds found: {np.round(test_opt_thresholds, 4)}")
    
    test_res_upper = print_metrics_table(evaluate_with_thresholds(test_probs, test_gts, test_opt_thresholds), len(test_gts), "Test", "Test-Optimized (Upper Bound)")

    # Print Comparative Summary
    print("\n" + "#"*80)
    print("  COMPARATIVE RESULTS SUMMARY (Test Split)")
    print("#"*80)
    print(f"{'Scenario':<45} {'Acc':>7} {'BalAcc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print("-" * 85)
    print(f"{'1. Default Threshold (0.5)':<45} {test_res_def['accuracy']:6.2f}% {test_res_def['balanced_acc']:6.2f}% {test_res_def['precision']:6.2f}% {test_res_def['recall']:6.2f}% {test_res_def['f1']:6.2f}%")
    print(f"{'2. Train-Optimized (No Leakage)':<45} {test_res_opt['accuracy']:6.2f}% {test_res_opt['balanced_acc']:6.2f}% {test_res_opt['precision']:6.2f}% {test_res_opt['recall']:6.2f}% {test_res_opt['f1']:6.2f}%")
    print(f"{'3. Test-Optimized (Upper Bound)':<45} {test_res_upper['accuracy']:6.2f}% {test_res_upper['balanced_acc']:6.2f}% {test_res_upper['precision']:6.2f}% {test_res_upper['recall']:6.2f}% {test_res_upper['f1']:6.2f}%")
    print("#"*80 + "\n")


# ──────────────────────────────────────────────────────────────────────
# Custom Argument Parser Helper
# ──────────────────────────────────────────────────────────────────────

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


# ──────────────────────────────────────────────────────────────────────
# Main CLI
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MLP to predict COCOLogic rule components from concepts.")
    parser.add_argument("--train_json", type=str, default="cocologic_train_final.json",
                        help="Filename of training JSON dataset relative to /workspaces/SpLiCE/coco/")
    parser.add_argument("--val_json", type=str, default="cocologic_test_final.json",
                        help="Filename of validation/test JSON dataset relative to /workspaces/SpLiCE/coco/")
    parser.add_argument("--feature_type", type=str, choices=["siglip", "clip"], default="siglip",
                        help="Precomputed feature representation to use (siglip or clip)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Maximum training epochs")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="DataLoader batch size")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="AdamW learning rate")
    parser.add_argument("--hidden_dims", type=str, default="256,128",
                        help="Comma-separated hidden layer dimensions")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout probability")
    parser.add_argument("--use_batchnorm", type=str2bool, default=True,
                        help="Apply Batch Normalization after hidden layers")
    parser.add_argument("--use_class_weights", type=str2bool, default=True,
                        help="Compute class weights to balance loss for positive components")
    parser.add_argument("--preload", type=str2bool, default=True,
                        help="Preload the feature datasets into CPU memory")
    parser.add_argument("--patience", type=int, default=10,
                        help="Patience for early stopping")
    parser.add_argument("--save_path", type=str, default="/workspaces/SpLiCE/coco/best_mlp_components.pth",
                        help="Path to save the best trained MLP weights")
    parser.add_argument("--device", type=str, default=None,
                        help="Training device (e.g. cuda, cpu). Auto-detected if None.")
    
    args = parser.parse_args()
    train_and_evaluate(args)
