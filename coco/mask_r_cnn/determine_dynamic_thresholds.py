"""
Determine dynamic/optimal threshold for each COCO category using precomputed raw outputs.
Optimizes thresholds on the train split, evaluates on the test split, and generates comparison tables.
"""

import argparse
import os
import json
import torch
import numpy as np

# Dictionary mapping standard COCO category IDs to class names (91-class schema)
COCO_CATEGORIES = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
    27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase",
    34: "frisbee", 35: "skis", 36: "snowboard", 37: "sports ball", 38: "kite",
    39: "baseball bat", 40: "baseball glove", 41: "skateboard", 42: "surfboard",
    43: "tennis racket", 44: "bottle", 46: "wine glass", 47: "cup", 48: "fork",
    49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple",
    54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog",
    59: "pizza", 60: "donut", 61: "cake", 62: "chair", 63: "couch",
    64: "potted plant", 65: "bed", 67: "dining table", 70: "toilet", 72: "tv",
    73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone",
    78: "microwave", 79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator",
    84: "book", 85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush"
}


def load_gt_categories(json_path):
    """Load ground-truth category counts from JSON file."""
    with open(json_path, "r") as f:
        data = json.load(f)
    image_ids = list(data["images"].keys())
    samples = data["images"]
    
    N = len(image_ids)
    gt_categories = torch.zeros(N, 91)
    for idx, img_id in enumerate(image_ids):
        sample = samples[img_id]
        gt_categories[idx] = torch.tensor(sample.get("categories", [0]*91), dtype=torch.float32)
    return gt_categories


def compute_counts_for_class_thresholds(raw_outputs, c, thresholds):
    """
    Computes count predictions for category c across all images for all candidate thresholds.
    Returns:
        Tensor of shape (N, K) where K is number of thresholds.
    """
    N = len(raw_outputs)
    K = len(thresholds)
    
    # 1. Collect all detections of category c
    all_scores_list = []
    all_img_indices_list = []
    for idx, img_output in enumerate(raw_outputs):
        scores = img_output["scores"]
        labels = img_output["labels"]
        mask = labels == c
        scores_c = scores[mask]
        if len(scores_c) > 0:
            all_scores_list.append(scores_c)
            all_img_indices_list.append(torch.full((len(scores_c),), idx, dtype=torch.long))

    if len(all_scores_list) == 0:
        return torch.zeros(N, K)
        
    all_scores_c = torch.cat(all_scores_list)
    all_img_indices_c = torch.cat(all_img_indices_list)

    # 2. Compute counts using bincount for each threshold candidate
    counts_c = torch.zeros(N, K)
    for k, t in enumerate(thresholds):
        mask = all_scores_c >= t
        active_indices = all_img_indices_c[mask]
        if len(active_indices) > 0:
            counts_c[:, k] = torch.bincount(active_indices, minlength=N).float()
            
    return counts_c


def compute_metric(counts_c, gt_c, metric):
    """
    Computes the metric scores for each threshold candidate.
    Returns:
        metric_scores: Tensor of shape (K,)
        direction: 'minimize' or 'maximize'
    """
    # counts_c: (N, K)
    # gt_c: (N,)
    K = counts_c.shape[1]
    
    if metric == "mae":
        return torch.mean(torch.abs(counts_c - gt_c.unsqueeze(1)), dim=0), "minimize"
        
    elif metric == "mse":
        return torch.mean((counts_c - gt_c.unsqueeze(1))**2, dim=0), "minimize"
        
    elif metric == "exact_match":
        return torch.mean((counts_c == gt_c.unsqueeze(1)).float(), dim=0), "maximize"
        
    elif metric == "f1_binary":
        gt_bin = (gt_c > 0).float().unsqueeze(1)  # (N, 1)
        counts_bin = (counts_c > 0).float()  # (N, K)
        
        tps = ((counts_bin == 1) & (gt_bin == 1)).sum(dim=0).float()
        fps = ((counts_bin == 1) & (gt_bin == 0)).sum(dim=0).float()
        fns = ((counts_bin == 0) & (gt_bin == 1)).sum(dim=0).float()
        
        precisions = tps / torch.clamp(tps + fps, min=1.0)
        recalls = tps / torch.clamp(tps + fns, min=1.0)
        f1s = 2 * precisions * recalls / torch.clamp(precisions + recalls, min=1e-8)
        f1s[(tps == 0) & (fps == 0) & (fns == 0)] = 0.0
        return f1s, "maximize"
        
    elif metric == "bal_acc_binary":
        gt_bin = (gt_c > 0).float().unsqueeze(1)  # (N, 1)
        counts_bin = (counts_c > 0).float()  # (N, K)
        
        tps = ((counts_bin == 1) & (gt_bin == 1)).sum(dim=0).float()
        tns = ((counts_bin == 0) & (gt_bin == 0)).sum(dim=0).float()
        fps = ((counts_bin == 1) & (gt_bin == 0)).sum(dim=0).float()
        fns = ((counts_bin == 0) & (gt_bin == 1)).sum(dim=0).float()
        
        tpr = tps / torch.clamp(tps + fns, min=1.0)
        tnr = tns / torch.clamp(tns + fps, min=1.0)
        return (tpr + tnr) / 2.0, "maximize"
        
    else:
        raise ValueError(f"Unknown metric: {metric}")


def main():
    parser = argparse.ArgumentParser(description="Determine optimal category thresholds dynamically")
    parser.add_argument("--train_raw", type=str, default="preprocessings_raw/od_train_raw.pt")
    parser.add_argument("--test_raw", type=str, default="preprocessings_raw/od_test_raw.pt")
    parser.add_argument("--train_json", type=str, default="cocologic_train_final.json")
    parser.add_argument("--test_json", type=str, default="cocologic_test_final.json")
    parser.add_argument("--metric", type=str, default="mae", 
                        choices=["mae", "mse", "exact_match", "f1_binary", "bal_acc_binary"],
                        help="Optimization objective metric")
    parser.add_argument("--min_thresh", type=float, default=0.01)
    parser.add_argument("--max_thresh", type=float, default=0.99)
    parser.add_argument("--step_size", type=float, default=0.01)
    parser.add_argument("--baseline", type=float, default=0.2, help="Baseline threshold score to compare against")
    parser.add_argument("--output_dir", type=str, default="preprocessings_raw/")
    parser.add_argument("--artifacts_dir", type=str, default="artifacts/")
    args = parser.parse_args()

    # Resolve paths relative to parent directory if necessary
    for path_attr in ["train_json", "test_json"]:
        val = getattr(args, path_attr)
        if not os.path.exists(val):
            parent_val = os.path.join("..", val)
            if os.path.exists(parent_val):
                setattr(args, path_attr, parent_val)

    print(f"Loading train/test raw detector files...")
    train_raw = torch.load(args.train_raw, map_location="cpu")
    test_raw = torch.load(args.test_raw, map_location="cpu")
    
    print(f"Loading train/test ground-truth counts...")
    train_gt = load_gt_categories(args.train_json)
    test_gt = load_gt_categories(args.test_json)
    
    assert len(train_raw) == len(train_gt), f"Train dataset lengths mismatch: {len(train_raw)} vs {len(train_gt)}"
    assert len(test_raw) == len(test_gt), f"Test dataset lengths mismatch: {len(test_raw)} vs {len(test_gt)}"

    # Generate candidate thresholds
    thresholds = torch.arange(args.min_thresh, args.max_thresh + args.step_size, args.step_size)
    print(f"Searching threshold space {len(thresholds)} candidates in [{args.min_thresh:.3f}, {args.max_thresh:.3f}] with step {args.step_size:.3f}...")

    # Dictionary and tensor to store optimized threshold values
    opt_thresholds_dict = {}
    opt_thresholds_tensor = torch.zeros(91)

    # Dictionary to collect results for reporting
    results_list = []

    # Get sample sizes
    num_train = len(train_gt)
    num_test = len(test_gt)

    # Optimize each category individually
    for c in range(91):
        class_name = COCO_CATEGORIES.get(c, f"Class {c}")
        train_gt_c = train_gt[:, c]
        test_gt_c = test_gt[:, c]
        train_gt_count = int(train_gt_c.sum().item())
        
        # If class has zero occurrences in train split, set optimal threshold to 0.0 to filter all out
        if train_gt_count == 0:
            opt_thresh = 0.0
            opt_thresholds_dict[c] = opt_thresh
            opt_thresholds_tensor[c] = opt_thresh
            results_list.append({
                "id": c,
                "name": class_name,
                "gt_train_count": 0,
                "opt_thresh": opt_thresh,
                "baseline_train": 0.0,
                "opt_train": 0.0,
                "baseline_test": 0.0,
                "opt_test": 0.0,
                "improvement": 0.0,
                "direction": "maximize"
            })
            continue

        # 1. Compute predicted counts for c in train and test splits for all candidates
        train_counts_c = compute_counts_for_class_thresholds(train_raw, c, thresholds)
        test_counts_c = compute_counts_for_class_thresholds(test_raw, c, thresholds)

        # 2. Compute train metrics across candidate thresholds
        train_metrics, direction = compute_metric(train_counts_c, train_gt_c, args.metric)

        # 3. Get optimal threshold based on train performance
        if direction == "minimize":
            opt_idx = torch.argmin(train_metrics)
        else:
            opt_idx = torch.argmax(train_metrics)
        opt_thresh = thresholds[opt_idx].item()
        
        opt_thresholds_dict[c] = opt_thresh
        opt_thresholds_tensor[c] = opt_thresh

        # 4. Evaluate baseline threshold performance (e.g. 0.2)
        baseline_tensor = torch.tensor([args.baseline])
        baseline_counts_train = compute_counts_for_class_thresholds(train_raw, c, baseline_tensor)
        baseline_counts_test = compute_counts_for_class_thresholds(test_raw, c, baseline_tensor)
        
        baseline_metrics_train, _ = compute_metric(baseline_counts_train, train_gt_c, args.metric)
        baseline_metrics_test, _ = compute_metric(baseline_counts_test, test_gt_c, args.metric)
        baseline_train_val = baseline_metrics_train[0].item()
        baseline_test_val = baseline_metrics_test[0].item()

        # 5. Evaluate optimal threshold performance on train and test
        opt_counts_train = compute_counts_for_class_thresholds(train_raw, c, torch.tensor([opt_thresh]))
        opt_counts_test = compute_counts_for_class_thresholds(test_raw, c, torch.tensor([opt_thresh]))
        
        opt_metrics_train, _ = compute_metric(opt_counts_train, train_gt_c, args.metric)
        opt_metrics_test, _ = compute_metric(opt_counts_test, test_gt_c, args.metric)
        opt_train_val = opt_metrics_train[0].item()
        opt_test_val = opt_metrics_test[0].item()

        # 6. Calculate test improvement (positive value indicates error reduction or score increase)
        improvement = (baseline_test_val - opt_test_val) if direction == "minimize" else (opt_test_val - baseline_test_val)

        results_list.append({
            "id": c,
            "name": class_name,
            "gt_train_count": train_gt_count,
            "opt_thresh": opt_thresh,
            "baseline_train": baseline_train_val,
            "opt_train": opt_train_val,
            "baseline_test": baseline_test_val,
            "opt_test": opt_test_val,
            "improvement": improvement,
            "direction": direction
        })

    # Save threshold files
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.artifacts_dir, exist_ok=True)

    pt_path = os.path.join(args.output_dir, "optimized_thresholds.pt")
    torch.save(opt_thresholds_tensor, pt_path)
    print(f"Saved optimized threshold tensor to {pt_path}")

    json_raw_path = os.path.join(args.output_dir, "optimized_thresholds.json")
    with open(json_raw_path, "w") as f:
        json.dump(opt_thresholds_dict, f, indent=2)
    print(f"Saved optimized threshold JSON to {json_raw_path}")

    json_art_path = os.path.join(args.artifacts_dir, "optimized_thresholds.json")
    with open(json_art_path, "w") as f:
        json.dump({
            "metric": args.metric,
            "range": [args.min_thresh, args.max_thresh],
            "step_size": args.step_size,
            "thresholds": opt_thresholds_dict
        }, f, indent=2)
    print(f"Saved optimal thresholds config to {json_art_path}")

    # Reconstruct and save optimized category counts for downstream scripts
    print("Reconstructing optimized category count tensors for downstream evaluation...")
    from generate_detector_raw import reconstruct_counts
    train_opt_counts = reconstruct_counts(train_raw, threshold=opt_thresholds_tensor)
    test_opt_counts = reconstruct_counts(test_raw, threshold=opt_thresholds_tensor)

    train_counts_out = os.path.join(args.output_dir, f"od_train_optimized_{args.metric}_category_counts.pt")
    test_counts_out = os.path.join(args.output_dir, f"od_test_optimized_{args.metric}_category_counts.pt")
    torch.save(train_opt_counts, train_counts_out)
    torch.save(test_opt_counts, test_counts_out)
    print(f"Saved optimized train counts to {train_counts_out} (shape {train_opt_counts.shape})")
    print(f"Saved optimized test counts to {test_counts_out} (shape {test_opt_counts.shape})")

    # Generate MD report
    report_path = os.path.join(args.artifacts_dir, "optimization_report.md")
    with open(report_path, "w") as f:
        f.write("# Optimal Concept Thresholds Report\n\n")
        f.write(f"- **Optimized Metric**: `{args.metric.upper()}` (Direction: `{direction}`)\n")
        f.write(f"- **Grid Search Bounds**: `[{args.min_thresh}, {args.max_thresh}]` with step `{args.step_size}`\n")
        f.write(f"- **Baseline Compare Threshold**: `{args.baseline}`\n")
        f.write(f"- **Train Samples**: {num_train}\n")
        f.write(f"- **Test Samples**: {num_test}\n\n")

        # Top summary stats
        active_results = [r for r in results_list if r["gt_train_count"] > 0]
        mean_baseline_train = np.mean([r["baseline_train"] for r in active_results])
        mean_opt_train = np.mean([r["opt_train"] for r in active_results])
        mean_baseline_test = np.mean([r["baseline_test"] for r in active_results])
        mean_opt_test = np.mean([r["opt_test"] for r in active_results])
        mean_improvement = np.mean([r["improvement"] for r in active_results])

        f.write("## Overall Optimization Summary (Averaged over Active Classes)\n\n")
        f.write("| Split | Baseline Mean | Optimized Mean | Average Improvement |\n")
        f.write("| --- | --- | --- | --- |\n")
        if direction == "minimize":
            f.write(f"| **Train** | {mean_baseline_train:.4f} | {mean_opt_train:.4f} | {mean_baseline_train - mean_opt_train:+.4f} |\n")
            f.write(f"| **Test**  | {mean_baseline_test:.4f} | {mean_opt_test:.4f} | {mean_improvement:+.4f} |\n\n")
        else:
            f.write(f"| **Train** | {mean_baseline_train:.4f} | {mean_opt_train:.4f} | {mean_opt_train - mean_baseline_train:+.4f} |\n")
            f.write(f"| **Test**  | {mean_baseline_test:.4f} | {mean_opt_test:.4f} | {mean_improvement:+.4f} |\n\n")

        f.write("## Detailed Class-level Optimization Table\n\n")
        f.write("| Class ID | Class Name | Train GT Positives | Baseline Thresh | Optimal Thresh | Train Baseline | Train Optimal | Test Baseline | Test Optimal | Test Improvement |\n")
        f.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for r in results_list:
            if r["gt_train_count"] == 0:
                # Class skipped
                f.write(f"| {r['id']} | *{r['name']}* | 0 (Skipped) | {args.baseline} | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 |\n")
            else:
                f.write(
                    f"| {r['id']} | **{r['name']}** | {r['gt_train_count']} | "
                    f"{args.baseline:.2f} | {r['opt_thresh']:.3f} | "
                    f"{r['baseline_train']:.4f} | {r['opt_train']:.4f} | "
                    f"{r['baseline_test']:.4f} | {r['opt_test']:.4f} | "
                    f"{r['improvement']:+.4f} |\n"
                )
                
    print(f"Saved Markdown report to {report_path}")


if __name__ == "__main__":
    main()
