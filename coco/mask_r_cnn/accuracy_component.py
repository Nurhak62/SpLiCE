"""
Accuracy measurement for individual rule COMPONENTS computed from Mask-R-CNN features
vs. ground truth rule_components from COCOLogic JSON files.

Usage:
    python mask_r_cnn/accuracy_component.py --preprocessing_dir mask_r_cnn/preprocessings_0.6
    python mask_r_cnn/accuracy_component.py --preprocessing_dir mask_r_cnn/preprocessings_0.6 --split test
"""

import argparse
import json
import os
import sys
import numpy as np
import torch

# ──────────────────────────────────────────────────────────────────────
# Path configurations
# ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Add script directory to sys.path to resolve local imports (simple_cbm.py)
sys.path.insert(0, SCRIPT_DIR)

try:
    from simple_cbm import preprocess_counts
except ImportError as e:
    print(f"Error importing preprocess_counts from simple_cbm: {e}")
    sys.exit(1)

# ──────────────────────────────────────────────────────────────────────
# Component definitions
# ──────────────────────────────────────────────────────────────────────
# The 10 rules with their GT rule index and number of positive components.
# Total of 23 components.
COMPONENT_RULES = [
    {"rule_name": "Rule 1 – Signal and Ride",    "gt_rule_idx": 0, "num_components": 3},
    {"rule_name": "Rule 2 – Double Serving",     "gt_rule_idx": 1, "num_components": 3},
    {"rule_name": "Rule 3 – Herd Alone",         "gt_rule_idx": 2, "num_components": 3},
    {"rule_name": "Rule 4 – Dog or Car",         "gt_rule_idx": 3, "num_components": 2},
    {"rule_name": "Rule 5 – Three of a Kind",    "gt_rule_idx": 4, "num_components": 2},
    {"rule_name": "Rule 6 – Car Majority",       "gt_rule_idx": 5, "num_components": 1},
    {"rule_name": "Rule 7 – Empty Seat",         "gt_rule_idx": 6, "num_components": 2},
    {"rule_name": "Rule 8 – Single Mode Traffic","gt_rule_idx": 7, "num_components": 4},
    {"rule_name": "Rule 9 – Personal Transport", "gt_rule_idx": 8, "num_components": 2},
    {"rule_name": "Rule 10 – Surf Trip",         "gt_rule_idx": 9, "num_components": 1},
]

# Build flat component names for pretty printing (23 total)
COMPONENT_NAMES = []
for rule in COMPONENT_RULES:
    for p in range(1, rule["num_components"] + 1):
        COMPONENT_NAMES.append(f"{rule['rule_name']} / P{p}")

NUM_COMPONENTS = len(COMPONENT_NAMES)  # 23


# ──────────────────────────────────────────────────────────────────────
# Ground truth conversion
# ──────────────────────────────────────────────────────────────────────
def rule_components_to_flat_vector(rule_components: list) -> torch.Tensor:
    """Convert a single sample's rule_components (list of 10 lists) into a
    flat binary vector of shape (23,) matching the 23 computed components.

    The GT rule_components uses 1-based indexing:
        rule_components[rule_idx] = [1, 3]  →  P1 and P3 are active
        rule_components[rule_idx] = []       →  no component active (all zeros)

    Returns:
        Tensor of shape (23,) with 0/1 values.
    """
    vec = torch.zeros(NUM_COMPONENTS, dtype=torch.float32)
    offset = 0

    for rule_info in COMPONENT_RULES:
        gt_idx = rule_info["gt_rule_idx"]
        n_comps = rule_info["num_components"]

        if gt_idx < len(rule_components):
            active_comps = rule_components[gt_idx]  # e.g. [1], [2, 3], or []
            for comp in active_comps:
                comp_0based = comp - 1  # convert 1-based → 0-based
                if 0 <= comp_0based < n_comps:
                    vec[offset + comp_0based] = 1.0

        offset += n_comps

    return vec


def load_gt_components(json_path: str):
    """Load ground truth rule_components from a COCOLogic JSON file.

    Returns:
        image_ids:     list[str]
        gt_components: Tensor of shape (N, 23) – flat binary component vector.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    image_ids = []
    components_list = []
    for image_id, sample in data["images"].items():
        image_ids.append(image_id)
        rc = sample.get("rule_components", [[]]*10)
        components_list.append(rule_components_to_flat_vector(rc))

    gt_components = torch.stack(components_list, dim=0)  # (N, 23)
    return image_ids, gt_components


# ──────────────────────────────────────────────────────────────────────
# Accuracy metrics
# ──────────────────────────────────────────────────────────────────────
def compute_per_component_accuracy(pred: torch.Tensor, gt: torch.Tensor):
    """Compute accuracy, balanced accuracy, precision, recall/TPR, TNR, F1 per component.

    Args:
        pred: (N, 23) binary predictions.
        gt:   (N, 23) binary ground truth.

    Returns:
        List of 23 dicts, one per component.
    """
    results = []
    N = pred.shape[0]

    for i in range(NUM_COMPONENTS):
        p = pred[:, i]
        g = gt[:, i]

        tp = ((p == 1) & (g == 1)).sum().float()
        tn = ((p == 0) & (g == 0)).sum().float()
        fp = ((p == 1) & (g == 0)).sum().float()
        fn = ((p == 0) & (g == 1)).sum().float()

        accuracy     = (tp + tn) / N
        tpr          = tp / (tp + fn) if (tp + fn) > 0 else torch.tensor(0.0)
        tnr          = tn / (tn + fp) if (tn + fp) > 0 else torch.tensor(0.0)
        precision    = tp / (tp + fp) if (tp + fp) > 0 else torch.tensor(0.0)
        f1           = (2 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else torch.tensor(0.0)
        balanced_acc = (tpr + tnr) / 2.0

        results.append({
            "name":         COMPONENT_NAMES[i],
            "accuracy":     accuracy.item(),
            "balanced_acc": balanced_acc.item(),
            "precision":    precision.item(),
            "tpr":          tpr.item(),
            "tnr":          tnr.item(),
            "f1":           f1.item(),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            "gt_positives":   int(tp + fn),
            "pred_positives": int(tp + fp),
        })

    return results


def print_component_accuracy(results: list, total: int, split_name: str):
    """Pretty-print per-component accuracy results, grouped by rule."""
    print(f"\n{'='*110}")
    print(f"  Per-Component Accuracy — {split_name} split  ({total} samples)")
    print(f"{'='*110}")
    print(
        f"{'Component':<45} | "
        f"{'BalAcc':>8} | {'F1':>8} | {'TPR':>8} | {'TNR':>8} | "
        f"{'TP':>6} | {'TN':>6} | {'FP':>6} | {'FN':>6}"
    )
    print("-" * 110)

    bal_accs, f1s = [], []
    current_rule = None

    for r in results:
        # Print a separator when the rule changes
        rule_prefix = r["name"].rsplit(" / ", 1)[0]
        if current_rule is not None and rule_prefix != current_rule:
            print(f"  {'-'*106}")
        current_rule = rule_prefix

        print(
            f"  {r['name']:<43} | "
            f"{r['balanced_acc']*100:7.2f}% | "
            f"{r['f1']*100:7.2f}% | "
            f"{r['tpr']*100:7.2f}% | "
            f"{r['tnr']*100:7.2f}% | "
            f"{r['tp']:6d} | "
            f"{r['tn']:6d} | "
            f"{r['fp']:6d} | "
            f"{r['fn']:6d}"
        )
        bal_accs.append(r["balanced_acc"])
        f1s.append(r["f1"])

    mean_bal = np.mean(bal_accs) * 100
    mean_f1 = np.mean(f1s) * 100

    print("-" * 110)
    print(
        f"  {'Mean':<43} | "
        f"{mean_bal:7.2f}% | {mean_f1:7.2f}% | {'':>8} | {'':>8} | "
        f"{'':>6} | {'':>6} | {'':>6} | {'':>6}"
    )
    print("-" * 110)
    print()


# ──────────────────────────────────────────────────────────────────────
# Evaluation function
# ──────────────────────────────────────────────────────────────────────
def evaluate_split(json_path: str, counts_path: str, split_name: str):
    """Run evaluation for a single split."""
    if not os.path.exists(json_path):
        print(f"Skipping {split_name} split: JSON file not found at {json_path}")
        return
    if not os.path.exists(counts_path):
        print(f"Skipping {split_name} split: precomputed counts file not found at {counts_path}")
        return

    print(f"Loading ground truth from {json_path}...")
    image_ids, gt_components = load_gt_components(json_path)
    total = len(image_ids)

    print(f"Loading counts from {counts_path}...")
    counts = torch.load(counts_path, map_location="cpu")
    assert len(counts) == total, (
        f"Counts size ({len(counts)}) does not match JSON size ({total}) for split {split_name}"
    )

    # Compute rule components using simple_cbm preprocessor
    # We do NOT use binary=True because some rules rely on counts (e.g. Rule 3, 5, 10)
    # The preprocessor handles boolean conversion internally for features that only need presence.
    print("Computing rule components from category counts...")
    preprocessed = preprocess_counts(counts, binary=False, use_rule_components=True)
    
    # Preprocessed tensor shape is (N, 80 + 23). The 23 rule components are at the end.
    pred_components = preprocessed[:, 80:]

    # Compute metrics
    results = compute_per_component_accuracy(pred_components, gt_components)

    # Print results
    print_component_accuracy(results, total, split_name)


# ──────────────────────────────────────────────────────────────────────
# Main CLI
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Measure per-component accuracy of Mask-R-CNN-based logic rule components vs. ground truth."
    )
    parser.add_argument(
        "--preprocessing_dir", type=str, default="preprocessings_0.6",
        help="Path to the preprocessing directory containing od_train/test_category_counts.pt",
    )
    parser.add_argument(
        "--split", type=str, default="both", choices=["train", "test", "both"],
        help="Which split to evaluate (default: both).",
    )
    parser.add_argument(
        "--subsampled", action="store_true",
        help="Whether to use subsampled version of the datasets",
    )
    parser.add_argument(
        "--train_json", type=str, default=None,
        help="Override path to training JSON file",
    )
    parser.add_argument(
        "--test_json", type=str, default=None,
        help="Override path to test JSON file",
    )
    args = parser.parse_args()

    coco_dir = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

    # Resolve JSON paths
    if args.subsampled:
        train_json = args.train_json or os.path.join(coco_dir, "cocologic_train_subsampled_final.json")
        test_json = args.test_json or os.path.join(coco_dir, "cocologic_test_subsampled_final.json")
        train_counts_file = "od_train_subsampled_category_counts.pt"
        test_counts_file = "od_test_subsampled_category_counts.pt"
    else:
        train_json = args.train_json or os.path.join(coco_dir, "cocologic_train_final.json")
        test_json = args.test_json or os.path.join(coco_dir, "cocologic_test_final.json")
        train_counts_file = "od_train_category_counts.pt"
        test_counts_file = "od_test_category_counts.pt"

    # Resolve counts paths
    train_counts_path = os.path.join(args.preprocessing_dir, train_counts_file)
    test_counts_path = os.path.join(args.preprocessing_dir, test_counts_file)

    print(f"Preprocessing directory: {args.preprocessing_dir}")
    print(f"Evaluation split(s):      {args.split}")

    if args.split in ("test", "both"):
        evaluate_split(test_json, test_counts_path, "test")

    if args.split in ("train", "both"):
        evaluate_split(train_json, train_counts_path, "train")


if __name__ == "__main__":
    main()
