"""
Direct Binary Object Presence Probing Training & Evaluation Script.

Trains lightweight probing heads (MLP, Linear, or Parametric Soft Thresholding)
to predict binary object presence [B, 80] across 80 active COCO categories
from pre-extracted Mask R-CNN or RF-DETR detection confidence scores.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, average_precision_score
from tqdm import tqdm

from dataset import ObjDetectionProbingDataset, COCO_80_NAMES
from models import ObjPresenceModel
from losses import BinaryFocalLoss


def parse_args():
    parser = argparse.ArgumentParser(description="Direct Binary Object Presence Probing")
    parser.add_argument("--detector", type=str, choices=["maskrcnn", "rf_detr", "dino", "owl"], default="rf_detr",
                        help="Detector backend to probe ('maskrcnn', 'rf_detr', 'dino', 'owl')")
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
                        help="Use Focal Loss (alpha=0.75, gamma=2.0) instead of BCE")
    parser.add_argument("--use-pos-weight", action="store_true",
                        help="Use dynamic positive class weighting in BCE loss")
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
    parser.add_argument("--save-dir", type=str, default="checkpoints_presence",
                        help="Directory to save model checkpoints and results")
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_presence(model, dataloader, device):
    model.eval()
    all_preds_prob = []
    all_targets = []
    
    with torch.no_grad():
        for batch in dataloader:
            feats = batch["features"].to(device)       # [B, 80, top_k]
            targets = batch["target_presence"].to(device)  # [B, 80]
            
            logits = model(feats)
            probs = torch.sigmoid(logits)
            
            all_preds_prob.append(probs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            
    all_preds_prob = np.concatenate(all_preds_prob, axis=0)  # (N, 80)
    all_targets = np.concatenate(all_targets, axis=0)        # (N, 80)
    all_preds_binary = (all_preds_prob >= 0.5).astype(np.float32)
    
    # Compute overall metrics
    macro_f1 = f1_score(all_targets, all_preds_binary, average="macro", zero_division=0)
    micro_f1 = f1_score(all_targets, all_preds_binary, average="micro", zero_division=0)
    macro_prec = precision_score(all_targets, all_preds_binary, average="macro", zero_division=0)
    macro_rec = recall_score(all_targets, all_preds_binary, average="macro", zero_division=0)
    macro_acc = accuracy_score(all_targets.ravel(), all_preds_binary.ravel())
    
    try:
        mAP = average_precision_score(all_targets, all_preds_prob, average="macro")
    except Exception:
        mAP = 0.0
        
    per_class_f1 = f1_score(all_targets, all_preds_binary, average=None, zero_division=0)
    
    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "mAP": mAP,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_accuracy": macro_acc,
        "per_class_f1": per_class_f1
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
    model = ObjPresenceModel(num_categories=80, top_k=args.top_k, arch=args.arch,
                             hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)

    # Loss criterion
    if args.use_focal_loss:
        criterion = BinaryFocalLoss(alpha=0.75, gamma=2.0)
        print("Using BinaryFocalLoss (alpha=0.75, gamma=2.0)")
    elif args.use_pos_weight:
        # Calculate dynamic positive weight N_neg / N_pos across training presence targets
        train_targets = full_train_dataset.target_presence[train_subset.indices]
        n_pos = train_targets.sum(dim=0)
        n_neg = train_targets.shape[0] - n_pos
        pos_weight = torch.clamp(n_neg / torch.clamp(n_pos, min=1.0), max=50.0).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        print("Using BCEWithLogitsLoss with dynamic pos_weight")
    else:
        criterion = nn.BCEWithLogitsLoss()
        print("Using standard BCEWithLogitsLoss")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_f1 = 0.0
    patience_counter = 0
    best_model_path = os.path.join(args.save_dir, f"best_{args.detector}_presence_{args.arch}.pt")

    print(f"\n--- Starting Training ({args.detector.upper()} - {args.arch}) ---")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            feats = batch["features"].to(device)
            targets = batch["target_presence"].to(device)
            
            optimizer.zero_grad()
            logits = model(feats)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * feats.size(0)
            
        train_loss /= len(train_subset)
        
        val_metrics = evaluate_presence(model, val_loader, device)
        val_f1 = val_metrics["macro_f1"]
        scheduler.step(val_f1)

        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | Val Macro F1: {val_f1:.4f} | Val mAP: {val_metrics['mAP']:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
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
    test_metrics = evaluate_presence(model, test_loader, device)

    print(f"\n=== Test Results ({args.detector.upper()} Object Presence Probing) ===")
    print(f"Macro F1:         {test_metrics['macro_f1']:.4f}")
    print(f"Micro F1:         {test_metrics['micro_f1']:.4f}")
    print(f"Mean AP (mAP):    {test_metrics['mAP']:.4f}")
    print(f"Macro Precision:  {test_metrics['macro_precision']:.4f}")
    print(f"Macro Recall:     {test_metrics['macro_recall']:.4f}")
    print(f"Macro Accuracy:   {test_metrics['macro_accuracy']:.4f}")

    # Save summary report
    results_path = os.path.join(args.save_dir, f"test_results_{args.detector}_presence_{args.arch}.json")
    save_data = {
        "detector": args.detector,
        "arch": args.arch,
        "top_k": args.top_k,
        "use_focal_loss": args.use_focal_loss,
        "use_pos_weight": args.use_pos_weight,
        "test_metrics": {
            "macro_f1": float(test_metrics['macro_f1']),
            "micro_f1": float(test_metrics['micro_f1']),
            "mAP": float(test_metrics['mAP']),
            "macro_precision": float(test_metrics['macro_precision']),
            "macro_recall": float(test_metrics['macro_recall']),
            "macro_accuracy": float(test_metrics['macro_accuracy']),
        },
        "per_class_f1": {name: float(f1) for name, f1 in zip(COCO_80_NAMES, test_metrics['per_class_f1'])}
    }
    with open(results_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"Saved evaluation results to {results_path}")


if __name__ == "__main__":
    main()
