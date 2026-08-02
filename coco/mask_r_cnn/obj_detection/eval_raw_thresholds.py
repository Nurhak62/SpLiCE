"""
Plain Zero-Shot Raw Threshold Evaluator for Object Detectors.

Evaluates raw predictions from RF-DETR, Mask R-CNN, Grounding DINO, and OWLv2
without training any probing head. Sweeps global confidence thresholds
ranging from 0.2 to 0.6 in 0.1 steps and evaluates both Counting and
Object Presence performance on the MS COCO test set.

Exports:
- raw_thresholds_results.json
- docs/raw_thresholds_benchmark.md
"""

import os
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, average_precision_score

from dataset import ObjDetectionProbingDataset, COCO_80_IDS, COCO_80_NAMES
from reeval import calculate_balanced_accuracy


def reconstruct_counts_from_raw(raw_outputs, threshold, num_categories=80, max_count=10):
    """
    Reconstruct (N, 80) category count tensor from raw detection outputs via direct box counting.
    
    Args:
        raw_outputs: List of dicts, each with "scores" and "labels".
        threshold: Confidence threshold float (e.g. 0.2, 0.3, ...).
        num_categories: 80 active COCO categories.
        max_count: Maximum integer count threshold (default 10).
    """
    N = len(raw_outputs)
    counts = torch.zeros(N, num_categories, dtype=torch.long)
    
    for i, item in enumerate(raw_outputs):
        if item is None or "scores" not in item or "labels" not in item:
            continue
            
        scores = item["scores"]
        labels = item["labels"]
        if len(scores) == 0:
            continue
            
        if isinstance(scores, (np.ndarray, list)):
            scores = torch.tensor(scores, dtype=torch.float32)
        if isinstance(labels, (np.ndarray, list)):
            labels = torch.tensor(labels, dtype=torch.long)
            
        scores = scores.cpu().float()
        labels = labels.cpu().long()
        
        # Filter detections above threshold
        mask = (scores >= threshold)
        if mask.sum() == 0:
            continue
            
        valid_labels = labels[mask]
        
        # Count occurrences per active 80 COCO category
        for c_idx, cid in enumerate(COCO_80_IDS[:num_categories]):
            cnt = (valid_labels == cid).sum().item()
            counts[i, c_idx] = min(cnt, max_count)
            
    return counts


def evaluate_raw_detector(json_path, raw_pt_path, detector_name, threshold=0.2):
    """Evaluates raw zero-shot detector counts at a specific threshold."""
    with open(json_path, "r") as f:
        data = json.load(f)
        
    image_ids = list(data["images"].keys())
    samples = data["images"]
    
    raw_outputs = torch.load(raw_pt_path, map_location="cpu")
    assert len(raw_outputs) == len(image_ids)
    
    # Ground truth targets
    target_counts_list = []
    target_presence_list = []
    for img_id in image_ids:
        sample = samples[img_id]
        cats_91 = sample.get("categories", [0] * 91)
        cats_80 = [cats_91[cid] if cid < len(cats_91) else 0 for cid in COCO_80_IDS[:80]]
        counts = [min(c, 10) for c in cats_80]
        presence = [1.0 if c >= 1 else 0.0 for c in counts]
        target_counts_list.append(counts)
        target_presence_list.append(presence)
        
    target_counts = np.array(target_counts_list)      # (N, 80)
    target_presence = np.array(target_presence_list)  # (N, 80)
    
    # Predict counts via direct box thresholding
    pred_counts_tensor = reconstruct_counts_from_raw(raw_outputs, threshold=threshold, num_categories=80, max_count=10)
    pred_counts = pred_counts_tensor.numpy()          # (N, 80)
    pred_presence = (pred_counts >= 1).astype(np.float32) # (N, 80)
    
    # Count metrics
    mae_all = float(np.abs(target_counts - pred_counts).mean())
    active_mask = (target_counts >= 1)
    if active_mask.sum() > 0:
        mae_active = float(np.abs(target_counts[active_mask] - pred_counts[active_mask]).mean())
        active_count_acc = float((target_counts[active_mask] == pred_counts[active_mask]).mean() * 100.0)
    else:
        mae_active = 0.0
        active_count_acc = 0.0
        
    exact_match_pct = float((target_counts == pred_counts).all(axis=1).mean() * 100.0)
    
    # Presence metrics
    macro_f1 = f1_score(target_presence, pred_presence, average="macro", zero_division=0)
    micro_f1 = f1_score(target_presence, pred_presence, average="micro", zero_division=0)
    macro_prec = precision_score(target_presence, pred_presence, average="macro", zero_division=0)
    macro_rec = recall_score(target_presence, pred_presence, average="macro", zero_division=0)
    balanced_acc, tpr, tnr = calculate_balanced_accuracy(target_presence, pred_presence)
    
    return {
        "detector": detector_name,
        "threshold": threshold,
        "active_count_acc": active_count_acc,
        "mae_active": mae_active,
        "mae_all": mae_all,
        "exact_match_pct": exact_match_pct,
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "obj_balanced_accuracy": balanced_acc,
        "tpr": tpr,
        "tnr": tnr,
    }


import sys

class TeeLogger:
    """Tee logger to write output simultaneously to stdout and a log file."""
    def __init__(self, log_filepath):
        os.makedirs(os.path.dirname(log_filepath), exist_ok=True)
        self.file = open(log_filepath, "w")
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.stdout.flush()
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def main():
    parser = argparse.ArgumentParser(description="Plain Zero-Shot Raw Threshold Evaluator")
    parser.add_argument("--test-json", type=str, default="../../cocologic_test_final.json")
    parser.add_argument("--summary-path", type=str, default="raw_thresholds_results.json")
    parser.add_argument("--log-dir", type=str, default="logs_parallel", help="Directory for log file")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.2, 0.3, 0.4, 0.5, 0.6],
                        help="Global confidence thresholds to sweep")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    log_file = os.path.join(base_dir, args.log_dir, "raw_eval.log")
    sys.stdout = TeeLogger(log_file)
    sys.stderr = sys.stdout
    parent_dir = os.path.dirname(base_dir)
    test_json_path = os.path.join(base_dir, args.test_json) if not os.path.isabs(args.test_json) else args.test_json
    
    detector_paths = {
        "rf_detr": os.path.join(parent_dir, "preprocessings_rf_detr_raw", "od_test_raw.pt"),
        "maskrcnn": os.path.join(parent_dir, "preprocessings_raw", "od_test_raw.pt"),
        "dino": os.path.join(parent_dir, "preprocessings_dino_raw", "od_test_raw.pt"),
        "owl": os.path.join(parent_dir, "preprocessings_owl_raw", "od_test_raw.pt"),
    }
    
    all_results = []
    print("\n==================================================================")
    print("🎯 Plain Zero-Shot Detector Threshold Evaluation (No Training)")
    print("==================================================================\n")
    
    for det_name, raw_pt_path in detector_paths.items():
        if not os.path.exists(raw_pt_path):
            print(f"Skipping {det_name}: {raw_pt_path} not found.")
            continue
            
        print(f"Evaluating {det_name.upper()} across thresholds {args.thresholds}...")
        for tau in args.thresholds:
            res = evaluate_raw_detector(test_json_path, raw_pt_path, det_name, threshold=tau)
            all_results.append(res)
            print(f"  [{det_name.upper()} @ tau={tau:.1f}] Active Count Acc: {res['active_count_acc']:.2f}% | Active MAE: {res['mae_active']:.4f} | Macro F1: {res['macro_f1']:.4f} | BalAcc: {res['obj_balanced_accuracy']*100:.2f}%")

    # Sort results by active_count_acc descending
    results_sorted = sorted(all_results, key=lambda x: x["active_count_acc"], reverse=True)
    
    summary_path = os.path.join(base_dir, args.summary_path)
    with open(summary_path, "w") as f:
        json.dump(results_sorted, f, indent=2)
    print(f"\nSaved summary JSON to {summary_path}")
    
    # Generate Markdown Report
    docs_dir = os.path.join(base_dir, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    md_path = os.path.join(docs_dir, "raw_thresholds_benchmark.md")
    
    md_lines = [
        "# 📊 Plain Zero-Shot Detector Threshold Benchmark (`raw_thresholds_benchmark.md`)\n",
        "Direct thresholding evaluation of unconstrained detector confidence scores ($s_j \\ge \\tau$) without training any probing heads.\n",
        "Evaluated on MS COCO test set (3,500 images across 80 active COCO categories) for thresholds $\\tau \\in [0.2, 0.3, 0.4, 0.5, 0.6]$.\n\n",
        "## 🧮 1. Multi-Category Count Threshold Performance\n",
        "| Detector | Threshold $\\tau$ | Active Count Acc ($y \\ge 1$) | Active Count MAE ($y \\ge 1$) | Overall Count MAE | Exact Match % (80 Cats) | Presence Macro F1 | Object Bal Acc |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n",
    ]
    
    for r in results_sorted:
        md_lines.append(
            f"| **{r['detector'].upper()}** | `{r['threshold']:.1f}` | **{r['active_count_acc']:.2f}%** | {r['mae_active']:.4f} | {r['mae_all']:.4f} | {r['exact_match_pct']:.2f}% | **{r['macro_f1']:.4f}** | {r['obj_balanced_accuracy']*100:.2f}% |\n"
        )
        
    # Group optimal threshold per detector
    md_lines.extend([
        "\n## 🏆 2. Optimal Zero-Shot Threshold Summary per Detector\n",
        "| Detector | Optimal Threshold $\\tau$ | Best Active Count Acc ($y \\ge 1$) | Best Presence Macro F1 | Object Balanced Accuracy |\n",
        "| :--- | :---: | :---: | :---: | :---: |\n",
    ])
    
    for det_name in detector_paths.keys():
        det_runs = [r for r in all_results if r["detector"] == det_name]
        if not det_runs:
            continue
        best_run = max(det_runs, key=lambda x: x["active_count_acc"])
        md_lines.append(
            f"| **{det_name.upper()}** | `{best_run['threshold']:.1f}` | **{best_run['active_count_acc']:.2f}%** | **{best_run['macro_f1']:.4f}** | **{best_run['obj_balanced_accuracy']*100:.2f}%** |\n"
        )
        
    with open(md_path, "w") as f:
        f.writelines(md_lines)
    print(f"Saved markdown report to {md_path}")


if __name__ == "__main__":
    main()
