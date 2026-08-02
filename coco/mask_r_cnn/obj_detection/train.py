"""
Multi-Category Count-Supervised Probing Training & Evaluation Script.

Trains lightweight probing heads (MLP, Linear, or Parametric Soft Thresholding)
to predict multi-category object counts [B, 80] and derived binary presence
using three loss formulations:
- 'classification': 11 discrete class bins (0..10) with CrossEntropy
- 'corn': Conditional ordinal classification (10 conditional thresholds)
- 'regression': Continuous count prediction (MSE/L1/Huber)
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, mean_absolute_error, mean_squared_error
from tqdm import tqdm

from dataset import ObjDetectionProbingDataset, COCO_80_NAMES
from models import CountProbingModel
from losses import compute_count_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Category Count-Supervised Probing")
    parser.add_argument("--detector", type=str, choices=["maskrcnn", "rf_detr", "dino", "owl"], default="rf_detr",
                        help="Detector backend to probe ('maskrcnn', 'rf_detr', 'dino', 'owl')")
    parser.add_argument("--loss-formulation", type=str, choices=["classification", "corn", "regression"], default="classification",
                        help="Loss formulation for count prediction")
    parser.add_argument("--regression-loss", type=str, choices=["mse", "l1", "huber"], default="mse",
                        help="Loss criterion for regression formulation")
    parser.add_argument("--train-json", type=str, default="../../cocologic_train_final.json",
                        help="Path to training COCOLogic JSON file")
    parser.add_argument("--test-json", type=str, default="../../cocologic_test_final.json",
                        help="Path to testing COCOLogic JSON file")
    parser.add_argument("--raw-train-path", type=str, default=None,
                        help="Explicit path to train raw .pt file")
    parser.add_argument("--raw-test-path", type=str, default=None,
                        help="Explicit path to test raw .pt file")
    parser.add_argument("--arch", type=str, choices=["mlp", "linear", "parametric"], default="mlp",
                        help="Probing model architecture")
    parser.add_argument("--top-k", type=int, default=20,
                        help="Number of top detection scores per category to retain")
    parser.add_argument("--hidden-dim", type=int, default=64,
                        help="Hidden dimension for MLP architecture")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout rate")
    parser.add_argument("--use-focal-loss", action="store_true",
                        help="Apply focal loss weighting to classification or corn formulation")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Maximum training epochs")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4,
                        help="Optimizer weight decay")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience")
    parser.add_argument("--val-split", type=float, default=0.15,
                        help="Validation split ratio from training set")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--save-dir", type=str, default="checkpoints_count",
                        help="Directory to save model checkpoints and results")
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def derive_predictions(outputs, formulation):
    """
    Derive predicted integer counts and binary presence probabilities from model outputs.
    
    Returns:
        pred_counts: (B, 80) integer numpy array
        presence_probs: (B, 80) float numpy array P(presence >= 1)
    """
    if formulation == "classification":
        # outputs: (B, 80, 11)
        probs = F.softmax(outputs, dim=-1)  # (B, 80, 11)
        pred_counts = torch.argmax(probs, dim=-1).cpu().numpy()  # (B, 80)
        presence_probs = (1.0 - probs[:, :, 0]).cpu().numpy()     # 1 - P(class=0)
        
    elif formulation == "corn":
        # outputs: (B, 80, 10)
        cond_probs = torch.sigmoid(outputs)  # (B, 80, 10)
        cum_probs = torch.cumprod(cond_probs, dim=-1)  # P(Y >= k)
        pred_counts = (cum_probs >= 0.5).sum(dim=-1).cpu().numpy()  # (B, 80)
        presence_probs = cond_probs[:, :, 0].cpu().numpy()           # P(Y >= 1) = sig(z_1)
        
    elif formulation == "regression":
        # outputs: (B, 80, 1)
        pred_continuous = outputs.squeeze(-1)  # (B, 80)
        clamped = torch.clamp(pred_continuous, min=0.0, max=10.0)
        pred_counts = torch.round(clamped).long().cpu().numpy()
        presence_probs = torch.sigmoid(clamped).cpu().numpy()
        
    return pred_counts, presence_probs


def evaluate_count(model, dataloader, formulation, device):
    model.eval()
    all_pred_counts = []
    all_presence_probs = []
    all_target_counts = []
    all_target_presence = []
    
    with torch.no_grad():
        for batch in dataloader:
            feats = batch["features"].to(device)                 # [B, 80, top_k]
            targets_count = batch["target_counts"].to(device)    # [B, 80]
            targets_pres = batch["target_presence"].to(device)   # [B, 80]
            
            outputs = model(feats)
            pred_counts, presence_probs = derive_predictions(outputs, formulation)
            
            all_pred_counts.append(pred_counts)
            all_presence_probs.append(presence_probs)
            all_target_counts.append(targets_count.cpu().numpy())
            all_target_presence.append(targets_pres.cpu().numpy())
            
    all_pred_counts = np.concatenate(all_pred_counts, axis=0)       # (N, 80)
    all_presence_probs = np.concatenate(all_presence_probs, axis=0) # (N, 80)
    all_target_counts = np.concatenate(all_target_counts, axis=0)   # (N, 80)
    all_target_presence = np.concatenate(all_target_presence, axis=0) # (N, 80)
    
    # Count metrics
    mae = mean_absolute_error(all_target_counts.ravel(), all_pred_counts.ravel())
    mse = mean_squared_error(all_target_counts.ravel(), all_pred_counts.ravel())
    exact_match = (all_target_counts == all_pred_counts).all(axis=1).mean() * 100.0
    
    # Derived presence metrics (threshold at 0.5)
    pred_presence_binary = (all_presence_probs >= 0.5).astype(np.float32)
    macro_f1 = f1_score(all_target_presence, pred_presence_binary, average="macro", zero_division=0)
    micro_f1 = f1_score(all_target_presence, pred_presence_binary, average="micro", zero_division=0)
    macro_prec = precision_score(all_target_presence, pred_presence_binary, average="macro", zero_division=0)
    macro_rec = recall_score(all_target_presence, pred_presence_binary, average="macro", zero_division=0)
    macro_acc = accuracy_score(all_target_presence.ravel(), pred_presence_binary.ravel())
    
    return {
        "mae": mae,
        "mse": mse,
        "exact_match_pct": exact_match,
        "derived_macro_f1": macro_f1,
        "derived_micro_f1": micro_f1,
        "derived_macro_precision": macro_prec,
        "derived_macro_recall": macro_rec,
        "derived_macro_accuracy": macro_acc,
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Resolve raw prediction file paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(base_dir)
    
    if args.raw_train_path is None:
        raw_folder = {
            "maskrcnn": "preprocessings_raw",
            "rf_detr": "preprocessings_rf_detr_raw",
            "dino": "preprocessings_dino_raw",
            "owl": "preprocessings_owl_raw",
        }.get(args.detector, "preprocessings_rf_detr_raw")
        raw_train_path = os.path.join(parent_dir, raw_folder, "od_train_raw.pt")
    else:
        raw_train_path = args.raw_train_path

    if args.raw_test_path is None:
        raw_folder = {
            "maskrcnn": "preprocessings_raw",
            "rf_detr": "preprocessings_rf_detr_raw",
            "dino": "preprocessings_dino_raw",
            "owl": "preprocessings_owl_raw",
        }.get(args.detector, "preprocessings_rf_detr_raw")
        raw_test_path = os.path.join(parent_dir, raw_folder, "od_test_raw.pt")
    else:
        raw_test_path = args.raw_test_path

    train_json_path = os.path.join(base_dir, args.train_json) if not os.path.isabs(args.train_json) else args.train_json
    test_json_path = os.path.join(base_dir, args.test_json) if not os.path.isabs(args.test_json) else args.test_json

    print(f"Loading full train dataset from JSON: {train_json_path} and raw predictions: {raw_train_path}")
    full_train_dataset = ObjDetectionProbingDataset(train_json_path, raw_train_path, top_k=args.top_k, num_categories=80)
    
    print(f"Loading test dataset from JSON: {test_json_path} and raw predictions: {raw_test_path}")
    test_dataset = ObjDetectionProbingDataset(test_json_path, raw_test_path, top_k=args.top_k, num_categories=80)

    # Train / Val Split
    val_size = int(len(full_train_dataset) * args.val_split)
    train_size = len(full_train_dataset) - val_size
    train_subset, val_subset = random_split(
        full_train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Model
    model = CountProbingModel(num_categories=80, top_k=args.top_k, formulation=args.loss_formulation,
                              arch=args.arch, hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_mae = float("inf")
    patience_counter = 0
    best_model_path = os.path.join(args.save_dir, f"best_{args.detector}_count_{args.loss_formulation}_{args.arch}.pt")

    print(f"\n--- Starting Training ({args.detector.upper()} Count Probing - {args.loss_formulation} - {args.arch}) ---")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            feats = batch["features"].to(device)
            targets_count = batch["target_counts"].to(device)
            
            optimizer.zero_grad()
            outputs = model(feats)
            loss = compute_count_loss(outputs, targets_count, formulation=args.loss_formulation,
                                       regression_loss_type=args.regression_loss,
                                       use_focal_loss=args.use_focal_loss)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * feats.size(0)
            
        train_loss /= len(train_subset)
        
        val_metrics = evaluate_count(model, val_loader, args.loss_formulation, device)
        val_mae = val_metrics["mae"]
        scheduler.step(val_mae)

        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | Val Count MAE: {val_mae:.4f} | Val Derived F1: {val_metrics['derived_macro_f1']:.4f}")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    # Load best checkpoint and evaluate on test split
    print("\n--- Evaluating Best Model on Test Set ---")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_metrics = evaluate_count(model, test_loader, args.loss_formulation, device)

    print(f"\n=== Test Results ({args.detector.upper()} Count Probing - {args.loss_formulation.upper()}) ===")
    print(f"Count MAE:            {test_metrics['mae']:.4f}")
    print(f"Count MSE:            {test_metrics['mse']:.4f}")
    print(f"Exact Match %:        {test_metrics['exact_match_pct']:.2f}%")
    print(f"Derived Macro F1:     {test_metrics['derived_macro_f1']:.4f}")
    print(f"Derived Micro F1:     {test_metrics['derived_micro_f1']:.4f}")
    print(f"Derived Precision:    {test_metrics['derived_macro_precision']:.4f}")
    print(f"Derived Recall:       {test_metrics['derived_macro_recall']:.4f}")
    print(f"Derived Accuracy:     {test_metrics['derived_macro_accuracy']:.4f}")

    # Save summary report
    results_path = os.path.join(args.save_dir, f"test_results_{args.detector}_count_{args.loss_formulation}_{args.arch}.json")
    save_data = {
        "detector": args.detector,
        "formulation": args.loss_formulation,
        "arch": args.arch,
        "top_k": args.top_k,
        "test_metrics": {
            "mae": float(test_metrics['mae']),
            "mse": float(test_metrics['mse']),
            "exact_match_pct": float(test_metrics['exact_match_pct']),
            "derived_macro_f1": float(test_metrics['derived_macro_f1']),
            "derived_micro_f1": float(test_metrics['derived_micro_f1']),
            "derived_macro_precision": float(test_metrics['derived_macro_precision']),
            "derived_macro_recall": float(test_metrics['derived_macro_recall']),
            "derived_macro_accuracy": float(test_metrics['derived_macro_accuracy']),
        }
    }
    with open(results_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"Saved evaluation results to {results_path}")


if __name__ == "__main__":
    main()
