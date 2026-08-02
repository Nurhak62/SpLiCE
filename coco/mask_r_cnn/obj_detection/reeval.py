"""
Re-evaluation module for Object Detection Presence & Count Probing Checkpoints.
Calculates key quantitative metrics across 80 COCO categories:
- Object Balanced Accuracy (TPR + TNR) / 2
- Active Count MAE (evaluated only on y >= 1 positive object instances)
- Active Count Accuracy (% exact match on active objects y >= 1)
- Overall Count MAE
- Macro F1 & PR-AUC
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, average_precision_score

from dataset import ObjDetectionProbingDataset, COCO_80_NAMES
from models import ObjPresenceModel, CountProbingModel
from train import derive_predictions


def calculate_balanced_accuracy(y_true, y_pred):
    """
    Compute Macro-averaged Object Balanced Accuracy across 80 categories:
    Balanced Acc = 0.5 * (TPR + TNR) per category.
    """
    # y_true, y_pred: (N, 80) binary numpy arrays
    tpr_list = []
    tnr_list = []
    
    for c in range(y_true.shape[1]):
        pos_mask = (y_true[:, c] == 1.0)
        neg_mask = (y_true[:, c] == 0.0)
        
        tpr = (y_pred[pos_mask, c] == 1.0).mean() if pos_mask.sum() > 0 else 1.0
        tnr = (y_pred[neg_mask, c] == 0.0).mean() if neg_mask.sum() > 0 else 1.0
        
        tpr_list.append(tpr)
        tnr_list.append(tnr)
        
    macro_tpr = np.mean(tpr_list)
    macro_tnr = np.mean(tnr_list)
    macro_balanced_acc = 0.5 * (macro_tpr + macro_tnr)
    return float(macro_balanced_acc), float(macro_tpr), float(macro_tnr)


def evaluate_checkpoint(model_path, test_dataset, device="cuda:0"):
    """Re-evaluates a single model checkpoint on test_dataset."""
    checkpoint = torch.load(model_path, map_location=device)
    
    # Infer model type from checkpoint / filename
    filename = os.path.basename(model_path)
    is_presence = "presence" in filename
    
    # Determine detector
    detector = "rf_detr" if "rf_detr" in filename else "maskrcnn"
    
    # Determine architecture
    if "parametric" in filename:
        arch = "parametric"
    elif "linear" in filename:
        arch = "linear"
    else:
        arch = "mlp"
        
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)
    
    if is_presence:
        model = ObjPresenceModel(num_categories=80, top_k=test_dataset.top_k, arch=arch).to(device)
        model.load_state_dict(checkpoint)
        model.eval()
        
        all_probs = []
        all_targets_pres = []
        
        with torch.no_grad():
            for batch in test_loader:
                feats = batch["features"].to(device)
                targets = batch["target_presence"].to(device)
                logits = model(feats)
                probs = torch.sigmoid(logits)
                all_probs.append(probs.cpu().numpy())
                all_targets_pres.append(targets.cpu().numpy())
                
        all_probs = np.concatenate(all_probs, axis=0)           # (N, 80)
        all_targets_pres = np.concatenate(all_targets_pres, axis=0) # (N, 80)
        all_preds_binary = (all_probs >= 0.5).astype(np.float32)
        
        macro_f1 = f1_score(all_targets_pres, all_preds_binary, average="macro", zero_division=0)
        micro_f1 = f1_score(all_targets_pres, all_preds_binary, average="micro", zero_division=0)
        balanced_acc, tpr, tnr = calculate_balanced_accuracy(all_targets_pres, all_preds_binary)
        
        try:
            macro_pr_auc = average_precision_score(all_targets_pres, all_probs, average="macro")
        except Exception:
            macro_pr_auc = 0.0
            
        return {
            "checkpoint": filename,
            "task": "presence",
            "detector": detector,
            "arch": arch,
            "macro_f1": float(macro_f1),
            "micro_f1": float(micro_f1),
            "obj_balanced_accuracy": balanced_acc,
            "tpr": tpr,
            "tnr": tnr,
            "macro_pr_auc": float(macro_pr_auc),
        }
        
    else:
        # Count Probing Model
        if "corn" in filename:
            formulation = "corn"
        elif "regression" in filename:
            formulation = "regression"
        else:
            formulation = "classification"
            
        model = CountProbingModel(num_categories=80, top_k=test_dataset.top_k, formulation=formulation, arch=arch).to(device)
        model.load_state_dict(checkpoint)
        model.eval()
        
        all_pred_counts = []
        all_presence_probs = []
        all_target_counts = []
        all_target_presence = []
        
        with torch.no_grad():
            for batch in test_loader:
                feats = batch["features"].to(device)
                targets_count = batch["target_counts"].to(device)
                targets_pres = batch["target_presence"].to(device)
                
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
        
        # Overall Count MAE
        mae_all = float(np.abs(all_target_counts - all_pred_counts).mean())
        
        # Active Count MAE & Accuracy (evaluated ONLY on y >= 1)
        active_mask = (all_target_counts >= 1)
        if active_mask.sum() > 0:
            mae_active = float(np.abs(all_target_counts[active_mask] - all_pred_counts[active_mask]).mean())
            active_count_acc = float((all_target_counts[active_mask] == all_pred_counts[active_mask]).mean() * 100.0)
        else:
            mae_active = 0.0
            active_count_acc = 0.0
            
        exact_match_pct = float((all_target_counts == all_pred_counts).all(axis=1).mean() * 100.0)
        
        # Derived presence metrics
        pred_presence_binary = (all_presence_probs >= 0.5).astype(np.float32)
        macro_f1 = f1_score(all_target_presence, pred_presence_binary, average="macro", zero_division=0)
        micro_f1 = f1_score(all_target_presence, pred_presence_binary, average="micro", zero_division=0)
        balanced_acc, tpr, tnr = calculate_balanced_accuracy(all_target_presence, pred_presence_binary)
        
        try:
            macro_pr_auc = average_precision_score(all_target_presence, all_presence_probs, average="macro")
        except Exception:
            macro_pr_auc = 0.0
            
        return {
            "checkpoint": filename,
            "task": "count",
            "detector": detector,
            "formulation": formulation,
            "arch": arch,
            "mae_all": mae_all,
            "mae_active": mae_active,
            "active_count_acc": active_count_acc,
            "exact_match_pct": exact_match_pct,
            "derived_macro_f1": float(macro_f1),
            "derived_micro_f1": float(micro_f1),
            "obj_balanced_accuracy": balanced_acc,
            "tpr": tpr,
            "tnr": tnr,
            "macro_pr_auc": float(macro_pr_auc),
        }


def main():
    parser = argparse.ArgumentParser(description="Re-evaluate Saved Checkpoints")
    parser.add_argument("--models-dir", type=str, required=True, help="Directory containing saved model checkpoints")
    parser.add_argument("--detector", type=str, choices=["maskrcnn", "rf_detr"], default="rf_detr")
    parser.add_argument("--test-json", type=str, default="../../cocologic_test_final.json")
    parser.add_argument("--raw-test-path", type=str, default=None)
    parser.add_argument("--summary-path", type=str, default="probing_summary_results.json")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(base_dir)
    test_json_path = os.path.join(base_dir, args.test_json) if not os.path.isabs(args.test_json) else args.test_json
    
    # Pre-load test datasets for all 4 detectors
    raw_folders = {
        "rf_detr": "preprocessings_rf_detr_raw",
        "maskrcnn": "preprocessings_raw",
        "dino": "preprocessings_dino_raw",
        "owl": "preprocessings_owl_raw",
    }
    
    test_datasets = {}
    for det, folder in raw_folders.items():
        raw_test_path = os.path.join(parent_dir, folder, "od_test_raw.pt")
        if os.path.exists(raw_test_path):
            test_datasets[det] = ObjDetectionProbingDataset(test_json_path, raw_test_path, top_k=20, num_categories=80)
            
    checkpoints = [f for f in os.listdir(args.models_dir) if f.endswith(".pt")]
    print(f"Found {len(checkpoints)} checkpoints in {args.models_dir}")
    results = []
    for ckpt in checkpoints:
        ckpt_path = os.path.join(args.models_dir, ckpt)
        det = "rf_detr"
        for d_key in ["dino", "owl", "maskrcnn", "rf_detr"]:
            if d_key in ckpt:
                det = d_key
                break
                
        target_dataset = test_datasets.get(det, list(test_datasets.values())[0])
        res = evaluate_checkpoint(ckpt_path, target_dataset, device=args.device)
        results.append(res)
        print(f"Evaluated {ckpt} ({det}): Macro F1={res.get('macro_f1', res.get('derived_macro_f1')):.4f}, BalAcc={res['obj_balanced_accuracy']:.4f}")

    # Sort results by Task and primary performance metric
    results_sorted = sorted(results, key=lambda x: x.get("derived_macro_f1", x.get("macro_f1", 0.0)), reverse=True)
    
    with open(args.summary_path, "w") as f:
        json.dump(results_sorted, f, indent=2)
    print(f"Saved evaluation summary JSON to {args.summary_path}")
    
    # Generate Markdown Report in docs/all_detectors_benchmark.md
    docs_dir = os.path.join(base_dir, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    md_path = os.path.join(docs_dir, "all_detectors_benchmark.md")
    
    md_lines = [
        "# 📊 All-Detector Benchmark Results (`all_detectors_benchmark.md`)\n",
        "Comparative evaluation across **RF-DETR**, **Mask R-CNN**, **Grounding DINO**, and **OWLv2** on MS COCO test set (3,500 images across 80 active COCO categories).\n",
        "## 🧮 1. Multi-Category Count Probing Models\n",
        "| Detector | Formulation | Arch | Active Count Acc ($y \\ge 1$) | Active Count MAE ($y \\ge 1$) | Overall Count MAE | Exact Match % (80 Cats) | Derived Presence Macro F1 | Bal Acc |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n",
    ]
    
    count_runs = [r for r in results_sorted if r.get("task") == "count"]
    for r in count_runs:
        md_lines.append(
            f"| **{r['detector'].upper()}** | `{r['formulation']}` | `{r['arch']}` | **{r.get('active_count_acc', 0.0):.2f}%** | {r.get('mae_active', 0.0):.4f} | {r.get('mae_all', 0.0):.4f} | {r.get('exact_match_pct', 0.0):.2f}% | **{r.get('derived_macro_f1', 0.0):.4f}** | {r.get('obj_balanced_accuracy', 0.0)*100:.2f}% |\n"
        )
        
    md_lines.extend([
        "\n## 🎯 2. Direct Binary Object Presence Models\n",
        "| Detector | Loss Strategy | Arch | Macro F1 Score | Micro F1 Score | Object Balanced Accuracy | TPR (Recall) | TNR (Specificity) | PR-AUC |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n",
    ])
    
    pres_runs = [r for r in results_sorted if r.get("task") == "presence"]
    for r in pres_runs:
        md_lines.append(
            f"| **{r['detector'].upper()}** | Checkpoint: `{r['checkpoint']}` | `{r['arch']}` | **{r.get('macro_f1', 0.0):.4f}** | {r.get('micro_f1', 0.0):.4f} | **{r.get('obj_balanced_accuracy', 0.0)*100:.2f}%** | {r.get('tpr', 0.0)*100:.2f}% | {r.get('tnr', 0.0)*100:.2f}% | {r.get('macro_pr_auc', 0.0):.4f} |\n"
        )
        
    with open(md_path, "w") as f:
        f.writelines(md_lines)
    print(f"Saved benchmark markdown report to {md_path}")


if __name__ == "__main__":
    main()
