#!/usr/bin/env python3
"""
simple_cbm.py

Trains a simple CBM using precomputed Mask-R-CNN category counts (91 dimensions)
to predict the 10 COCOLogic rules. Supports both Linear and MLP predictors.
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Insert directory path for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import COCOLogicDetectorCountsDataset

# ──────────────────────────────────────────────────────────────────────
# Model Definitions
# ──────────────────────────────────────────────────────────────────────

class LinearCBM(nn.Module):
    def __init__(self, input_dim: int = 91, output_dim: int = 10):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)


class MLPCBM(nn.Module):
    def __init__(self, input_dim: int = 91, output_dim: int = 10, 
                 hidden_dims: tuple = (128, 64), dropout: float = 0.1):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ──────────────────────────────────────────────────────────────────────
# Helper Functions & Metrics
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


RULE_NAMES = [
    "R1: SignalRide", 
    "R2: DoubleSrv", 
    "R3: HerdAlone", 
    "R4: DogOrCar",
    "R5: ThreeKind", 
    "R6: CarMajor", 
    "R7: EmptySeat", 
    "R8: SingleMode",
    "R9: PersTrans", 
    "R10: SurfTrip"
]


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
        
        # Balanced Accuracy metrics
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        balanced_acc = (sensitivity + specificity) / 2.0
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = sensitivity
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Hard Negatives Accuracy (Acc on samples with negative_type != 0 when ground truth is 0)
        # --- OLD CODE (grouped hard negative accuracy) ---
        # hard_neg_mask = (g_c == 0) & (neg_c != 0)
        # num_hard_neg = int(hard_neg_mask.sum())
        # if num_hard_neg > 0:
        #     hard_neg_correct = int(((p_c == 0) & hard_neg_mask).sum())
        #     hard_neg_acc = hard_neg_correct / num_hard_neg
        # else:
        #     hard_neg_acc = 1.0  # vacuously correct

        # --- NEW CODE (accuracy per type, averaged over types) ---
        unique_types = np.unique(neg_c)
        unique_types = unique_types[unique_types != 0]
        
        type_accs = []
        total_hard_samples = 0
        for t in unique_types:
            mask_t = (g_c == 0) & (neg_c == t)
            num_t = int(mask_t.sum())
            if num_t > 0:
                total_hard_samples += num_t
                correct_t = int(((p_c == 0) & mask_t).sum())
                type_accs.append(correct_t / num_t)
        
        num_hard_neg = total_hard_samples
        if len(type_accs) > 0:
            hard_neg_acc = np.mean(type_accs)
        else:
            hard_neg_acc = 1.0  # vacuously correct
            
        results.append({
            "rule": RULE_NAMES[c],
            "acc": accuracy,
            "bal_acc": balanced_acc,
            "prec": precision,
            "rec": recall,
            "f1": f1,
            "hard_neg_acc": hard_neg_acc,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "gt_pos": int(g_c.sum()),
            "hard_neg_count": num_hard_neg
        })
        
    return results


# ──────────────────────────────────────────────────────────────────────
# COCO Index Mapping and Logic Feature Preprocessor
# ──────────────────────────────────────────────────────────────────────

# Standard COCO category IDs that are skipped (due to the 11 missing categories in the 91-class schema)
skipped_ids = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}

# Compute standard 80 to 91 mapping: mapping_80_to_91[80_idx] = 91_idx
mapping_80_to_91 = []
current_id = 1
for _ in range(80):
    while current_id in skipped_ids:
        current_id += 1
    mapping_80_to_91.append(current_id)
    current_id += 1


def preprocess_counts(counts, binary=False, use_rule_components=False):
    """
    Map 91-dimensional raw counts to 80-dimensional concepts,
    optionally convert to binary presence and append 23 logic rule component features.
    """
    # 1. Map 91-dim counts to 80-dim concepts
    device = counts.device
    mapping_tensor = torch.tensor(mapping_80_to_91, dtype=torch.long, device=device)
    concepts_80 = counts.index_select(-1, mapping_tensor)
    
    # 2. Compute rule components if needed
    if use_rule_components:
        # active is boolean: presence > 0
        active = concepts_80 > 0
        
        # Rule 1: Signal and Ride (3 components)
        r1_p1 = active[..., 9] & active[..., 1] # idx_traffic_light=9, idx_bicycle=1
        r1_p2 = active[..., 9] & active[..., 5] # idx_bus=5
        r1_p3 = active[..., 9] & active[..., 6] # idx_train=6
        
        # Rule 2: Double Serving (3 components)
        r2_p1 = active[..., 39] & active[..., 41] & ~active[..., 53] # idx_bottle=39, idx_cup=41, idx_pizza=53
        r2_p2 = active[..., 39] & ~active[..., 41] & active[..., 53]
        r2_p3 = ~active[..., 39] & active[..., 41] & active[..., 53]
        
        # Rule 3: Herd Alone (3 components)
        r3_p1 = (concepts_80[..., 19] >= 2) & ~active[..., 0] # cow=19, person=0
        r3_p2 = (concepts_80[..., 20] >= 2) & ~active[..., 0] # elephant=20, person=0
        r3_p3 = (concepts_80[..., 18] >= 2) & ~active[..., 0] # sheep=18, person=0
        
        # Rule 4: Dog or Car (2 components, XOR)
        r4_p1 = active[..., 16] & ~active[..., 2] # idx_dog=16, idx_car=2
        r4_p2 = ~active[..., 16] & active[..., 2]
        
        # Rule 5: Three of a Kind (2 components)
        r5_p1 = concepts_80[..., 45] == 3 # bowl=45
        r5_p2 = concepts_80[..., 41] == 3 # cup=41
        
        # Rule 6: Car Majority (1 component)
        r6_p1 = (concepts_80[..., 2] > concepts_80[..., 7]) & active[..., 2] & active[..., 7] # car=2, truck=7
        
        # Rule 7: Empty Seat (2 components)
        r7_p1 = active[..., 57] & ~active[..., 0] # idx_couch=57, idx_person=0
        r7_p2 = active[..., 56] & ~active[..., 0] # idx_chair=56
        
        # Rule 8: Single Mode Traffic (4 components)
        no_motor_car_bus = ~active[..., 3] & ~active[..., 2] & ~active[..., 5] # idx_motorcycle=3, idx_car=2, idx_bus=5
        no_bike_car_bus = ~active[..., 1] & ~active[..., 2] & ~active[..., 5] # idx_bicycle=1
        no_bike_motor_bus = ~active[..., 1] & ~active[..., 3] & ~active[..., 5]
        no_bike_motor_car = ~active[..., 1] & ~active[..., 3] & ~active[..., 2]
        
        r8_p1 = active[..., 1] & no_motor_car_bus
        r8_p2 = active[..., 3] & no_bike_car_bus
        r8_p3 = active[..., 2] & no_bike_motor_bus
        r8_p4 = active[..., 5] & no_bike_motor_car
        
        # Rule 9: Personal Transport (2 components)
        r9_p1 = active[..., 0] & active[..., 1] & ~active[..., 2] # idx_person=0, idx_bicycle=1, idx_car=2
        r9_p2 = active[..., 0] & ~active[..., 1] & active[..., 2]
        
        # Rule 10: Surf Trip (1 component)
        r10_p1 = (concepts_80[..., 0] == concepts_80[..., 37]) & active[..., 0] & active[..., 37] # person=0, surfboard=37
        
        logic_features = torch.stack([
            r1_p1.float(), r1_p2.float(), r1_p3.float(),
            r2_p1.float(), r2_p2.float(), r2_p3.float(),
            r3_p1.float(), r3_p2.float(), r3_p3.float(),
            r4_p1.float(), r4_p2.float(),
            r5_p1.float(), r5_p2.float(),
            r6_p1.float(),
            r7_p1.float(), r7_p2.float(),
            r8_p1.float(), r8_p2.float(), r8_p3.float(), r8_p4.float(),
            r9_p1.float(), r9_p2.float(),
            r10_p1.float()
        ], dim=-1)
        
        if binary:
            concepts = (concepts_80 > 0).float()
        else:
            concepts = concepts_80.float()
            
        return torch.cat([concepts, logic_features], dim=-1)
    else:
        if binary:
            return (concepts_80 > 0).float()
        else:
            return concepts_80.float()


# ──────────────────────────────────────────────────────────────────────
# Main Runner
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train a simple CBM on Mask-R-CNN counts")
    parser.add_argument("--train_json", type=str, default="../cocologic_train_final.json")
    parser.add_argument("--test_json", type=str, default="../cocologic_test_final.json")
    parser.add_argument("--train_counts", type=str, default="preprocessings/od_train_category_counts.pt")
    parser.add_argument("--test_counts", type=str, default="preprocessings/od_test_category_counts.pt")
    parser.add_argument("--model_type", type=str, choices=["linear", "mlp"], default="linear")
    parser.add_argument("--binary", action="store_true", help="Convert category count vectors to binary presence (0 or 1)")
    parser.add_argument("--use_rule_components", action="store_true", help="Append 23 logic rule component features to the 80 concepts")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--device", type=str, default=None)
    
    args = parser.parse_args()
    
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load Datasets
    print(f"Loading datasets...")
    try:
        train_dataset = COCOLogicDetectorCountsDataset(args.train_json, args.train_counts)
        test_dataset = COCOLogicDetectorCountsDataset(args.test_json, args.test_counts)
    except FileNotFoundError as e:
        print(f"\nError loading precomputed counts: {e}")
        print("Please ensure you have run generate_detector_counts.py first or specify the paths correctly.")
        sys.exit(1)
        
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 2. Compute Class Weights
    print("Computing positive class weights to handle imbalance...")
    pos_weight = compute_class_weights(train_loader, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # 3. Initialize Model
    input_dim = 80 + 23 if args.use_rule_components else 80
    output_dim = 10
    if args.model_type == "linear":
        model = LinearCBM(input_dim, output_dim).to(device)
    else:
        model = MLPCBM(input_dim, output_dim).to(device)
        
    print(f"Model architecture:\n{model}")
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 4. Training Loop
    best_test_f1 = -1.0
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for counts, labels, _ in train_loader:
            counts = counts.to(device)
            labels = labels.to(device)
            
            # Preprocess concept counts (map to 80-dim + logic components if requested)
            counts = preprocess_counts(counts, binary=args.binary, use_rule_components=args.use_rule_components)
                
            optimizer.zero_grad()
            logits = model(counts)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * counts.size(0)
            
        train_loss /= len(train_dataset)
        
        # Test evaluation
        model.eval()
        test_loss = 0.0
        all_preds = []
        all_labels = []
        all_neg_types = []
        
        with torch.no_grad():
            for counts, labels, neg_types in test_loader:
                counts = counts.to(device)
                labels = labels.to(device)
                
                # Preprocess concept counts
                counts = preprocess_counts(counts, binary=args.binary, use_rule_components=args.use_rule_components)
                    
                logits = model(counts)
                loss = criterion(logits, labels)
                test_loss += loss.item() * counts.size(0)
                
                # Apply sigmoid threshold
                preds = (logits >= 0.0).float()
                
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
                all_neg_types.append(neg_types.numpy())
                
        test_loss /= len(test_dataset)
        all_preds = np.concatenate(all_preds, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        all_neg_types = np.concatenate(all_neg_types, axis=0)
        
        metrics = evaluate_metrics(all_preds, all_labels, all_neg_types)
        macro_f1 = np.mean([m["f1"] for m in metrics])
        
        # Calculate Geometric Mean for Balanced Accuracy
        bal_accs = [m["bal_acc"] for m in metrics]
        macro_gmean_bal_acc = np.exp(np.mean(np.log(np.clip(bal_accs, 1e-8, 1.0))))
        
        # Calculate mean of Hard Negatives Accuracy over all rules
        macro_hard_neg_acc = np.mean([m["hard_neg_acc"] for m in metrics])
        
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f} | Test F1: {macro_f1*100:.2f}% | Test G-BalAcc: {macro_gmean_bal_acc*100:.2f}% | Test HardNegAcc: {macro_hard_neg_acc*100:.2f}%")
            
        # Check if best model
        if macro_f1 > best_test_f1:
            best_test_f1 = macro_f1
                
    # 5. Final Evaluation & Detailed Report
    print("\n" + "="*80)
    print("FINAL DETAILED EVALUATION REPORT")
    print("="*80)
    print(f"Model Type: {args.model_type.upper()} | Binary Inputs: {args.binary} | Use Rule Components: {args.use_rule_components}")
    print(f"Best Test Macro F1-Score: {best_test_f1*100:.2f}%")
    print(f"Final Test Macro F1-Score: {macro_f1*100:.2f}%")
    print(f"Final Test Geometric Mean Balanced Accuracy: {macro_gmean_bal_acc*100:.2f}%")
    print(f"Final Test Mean Hard Negatives Accuracy: {macro_hard_neg_acc*100:.2f}%")
    print("-"*80)
    print(f"{'Rule':<16} | {'Accuracy':<8} | {'BalAcc':<8} | {'Precision':<9} | {'Recall':<8} | {'F1-Score':<8} | {'HardNegAcc':<10}")
    print("-"*80)
    for m in metrics:
        print(f"{m['rule']:<16} | {m['acc']*100:6.2f}% | {m['bal_acc']*100:6.2f}% | {m['prec']*100:7.2f}% | {m['rec']*100:6.2f}% | {m['f1']*100:6.2f}% | {m['hard_neg_acc']*100:8.2f}%")
    print("-"*80)


if __name__ == "__main__":
    main()
