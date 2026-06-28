"""
Run threshold optimization for all supported metrics and compare how the thresholds differ.
Saves a markdown comparison table to artifacts/metrics_threshold_comparison.md.
"""

import os
import torch
import json
import numpy as np

from determine_dynamic_thresholds import (
    load_gt_categories, 
    compute_counts_for_class_thresholds, 
    compute_metric, 
    COCO_CATEGORIES
)

def main():
    train_raw_path = "preprocessings_raw/od_train_raw.pt"
    train_json_path = "../cocologic_train_final.json"
    if not os.path.exists(train_json_path):
        train_json_path = "cocologic_train_final.json"

    print("Loading raw train data and ground-truth counts...")
    train_raw = torch.load(train_raw_path, map_location="cpu")
    train_gt = load_gt_categories(train_json_path)

    metrics = ["mae", "mse", "exact_match", "f1_binary", "bal_acc_binary"]
    thresholds = torch.arange(0.01, 0.99 + 0.01, 0.01)
    
    # Store optimized thresholds for each class for each metric
    # shape: (91, len(metrics))
    results = np.zeros((91, len(metrics)))

    print("Optimizing thresholds for all metrics...")
    for c in range(91):
        train_gt_c = train_gt[:, c]
        train_gt_count = int(train_gt_c.sum().item())
        
        if train_gt_count == 0:
            results[c, :] = 1.0
            continue
            
        train_counts_c = compute_counts_for_class_thresholds(train_raw, c, thresholds)
        
        for m_idx, metric in enumerate(metrics):
            train_metrics, direction = compute_metric(train_counts_c, train_gt_c, metric)
            if direction == "minimize":
                opt_idx = torch.argmin(train_metrics)
            else:
                opt_idx = torch.argmax(train_metrics)
            results[c, m_idx] = thresholds[opt_idx].item()

    # Generate comparison report
    os.makedirs("artifacts", exist_ok=True)
    report_path = "artifacts/metrics_threshold_comparison.md"
    
    with open(report_path, "w") as f:
        f.write("# Comparison of Optimal Thresholds Across Metrics\n\n")
        f.write("This report compares the optimal confidence thresholds determined using different optimization objectives on the training split.\n\n")
        f.write("## Summary of Metrics\n\n")
        f.write("- **MAE** (Mean Absolute Error): Measures absolute count differences. Sensitive to small count errors.\n")
        f.write("- **MSE** (Mean Squared Error): Measures squared count differences. Heavily penalizes large count errors.\n")
        f.write("- **Exact Match**: Percentage of images with the exact correct count predicted.\n")
        f.write("- **F1 Binary**: Binary classification F1-score (presence > 0 vs presence = 0).\n")
        f.write("- **Balanced Acc Binary**: Binary classification Balanced Accuracy (presence > 0 vs presence = 0).\n\n")
        
        f.write("## Threshold Comparison Table\n\n")
        f.write("| ID | Category Name | GT Count (Train) | MAE Thresh | MSE Thresh | Exact Match Thresh | F1 Binary Thresh | Bal Acc Binary Thresh |\n")
        f.write("| -- | ------------- | ---------------- | ---------- | ---------- | ------------------ | ---------------- | --------------------- |\n")
        
        for c in range(91):
            class_name = COCO_CATEGORIES.get(c, f"Class {c}")
            if train_gt[:, c].sum().item() == 0:
                f.write(f"| {c} | *{class_name}* | 0 (Skipped) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |\n")
            else:
                f.write(
                    f"| {c} | **{class_name}** | {int(train_gt[:, c].sum().item())} | "
                    f"{results[c, 0]:.2f} | {results[c, 1]:.2f} | {results[c, 2]:.2f} | {results[c, 3]:.2f} | {results[c, 4]:.2f} |\n"
                )
                
    print(f"Saved threshold comparison report to {report_path}")

if __name__ == "__main__":
    main()
