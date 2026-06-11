"""
Accuracy measurement for individual rule COMPONENTS computed from CLIP features
vs. ground truth rule_components from COCOLogic JSON files.

This is the component-level counterpart of accuracy.py. Instead of measuring
accuracy for 6 whole rules, it measures accuracy for all 16 individual
positive components (P1, P2, … per rule).

Usage (on the GPU server):
    cd /workspaces/SpLiCE
    python coco/accuracy_components.py
    python coco/accuracy_components.py --split test
    python coco/accuracy_components.py --threshold_method percentile_80
"""

import argparse
import json
import os
import sys

import numpy as np
import torch


# ──────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────
BASE_DIR = "/workspaces/SpLiCE"

# ──────────────────────────────────────────────────────────────────────
# Component definitions
# ──────────────────────────────────────────────────────────────────────
# The 6 rules we compute, with their GT rule index (0-based into the
# 10-element rule_components list) and number of positive components.
#
# The flat 16-dim vector is ordered:
#   [R1_P1, R1_P2, R1_P3,  R2_P1, R2_P2, R2_P3,  R4_P1, R4_P2,
#    R7_P1, R7_P2,  R8_P1, R8_P2, R8_P3, R8_P4,  R9_P1, R9_P2]
COMPONENT_RULES = [
    {"rule_name": "Rule 1 – Signal and Ride",    "gt_rule_idx": 0, "num_components": 3},
    {"rule_name": "Rule 2 – Double Serving",     "gt_rule_idx": 1, "num_components": 3},
    {"rule_name": "Rule 4 – Dog or Car",         "gt_rule_idx": 3, "num_components": 2},
    {"rule_name": "Rule 7 – Empty Seat",         "gt_rule_idx": 6, "num_components": 2},
    {"rule_name": "Rule 8 – Single Mode Traffic","gt_rule_idx": 7, "num_components": 4},
    {"rule_name": "Rule 9 – Personal Transport", "gt_rule_idx": 8, "num_components": 2},
]

# Build flat component names for pretty printing (16 total)
COMPONENT_NAMES = []
for rule in COMPONENT_RULES:
    for p in range(1, rule["num_components"] + 1):
        COMPONENT_NAMES.append(f"{rule['rule_name']} / P{p}")

NUM_COMPONENTS = len(COMPONENT_NAMES)  # 16

# CLIP concept indices (0-based, 80-class COCO order)
IDX_PERSON       = 0
IDX_BICYCLE      = 1
IDX_CAR          = 2
IDX_MOTORCYCLE   = 3
IDX_BUS          = 5
IDX_TRAIN        = 6
IDX_TRAFFIC_LIGHT= 9
IDX_DOG          = 16
IDX_BOTTLE       = 39
IDX_CUP          = 41
IDX_PIZZA        = 53
IDX_CHAIR        = 56
IDX_COUCH        = 57


# ──────────────────────────────────────────────────────────────────────
# Threshold computation
# ──────────────────────────────────────────────────────────────────────
def compute_clip_thresholds(clip_train_dir: str, method: str = "mean") -> torch.Tensor:
    """Compute per-concept thresholds from the *training* CLIP features."""
    files = sorted(f for f in os.listdir(clip_train_dir) if f.endswith(".npy"))
    all_concepts = []
    for f in files:
        try:
            all_concepts.append(np.load(os.path.join(clip_train_dir, f)))
        except Exception as e:
            print(f"Warning: could not load {f}: {e}")

    if not all_concepts:
        raise RuntimeError(f"No CLIP features found in {clip_train_dir}")

    all_concepts = np.array(all_concepts)
    if method == "percentile_80":
        thresholds = np.percentile(all_concepts, 80, axis=0)
    elif method == "percentile_90":
        thresholds = np.percentile(all_concepts, 90, axis=0)
    else:
        print("x")
        thresholds = np.mean(all_concepts, axis=0)

    print(f"Computed CLIP thresholds (method='{method}') from {len(files)} training files.")
    return torch.from_numpy(thresholds).float()


# ──────────────────────────────────────────────────────────────────────
# Component computation from CLIP (mirrors the commented-out code)
# ──────────────────────────────────────────────────────────────────────
def compute_components_from_clip(clip_concepts: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor:
    """Compute the 16 rule components from a batch of CLIP concept vectors.

    Args:
        clip_concepts: Tensor of shape (B, 80).
        thresholds:    Tensor of shape (80,).

    Returns:
        Tensor of shape (B, 16) with binary component activations.
    """
    active = clip_concepts > thresholds.to(clip_concepts.device)

    # Rule 1: Signal and Ride (3 components)
    r1_p1 = active[..., IDX_TRAFFIC_LIGHT] & active[..., IDX_BICYCLE]
    r1_p2 = active[..., IDX_TRAFFIC_LIGHT] & active[..., IDX_BUS]
    r1_p3 = active[..., IDX_TRAFFIC_LIGHT] & active[..., IDX_TRAIN]

    # Rule 2: Double Serving (3 components – exactly 2 of 3 present)
    r2_p1 = active[..., IDX_BOTTLE] & active[..., IDX_CUP] & ~active[..., IDX_PIZZA]
    r2_p2 = active[..., IDX_BOTTLE] & ~active[..., IDX_CUP] & active[..., IDX_PIZZA]
    r2_p3 = ~active[..., IDX_BOTTLE] & active[..., IDX_CUP] & active[..., IDX_PIZZA]

    # Rule 4: Dog or Car (2 components – XOR)
    r4_p1 = active[..., IDX_DOG] & ~active[..., IDX_CAR]
    r4_p2 = ~active[..., IDX_DOG] & active[..., IDX_CAR]

    # Rule 7: Empty Seat (2 components)
    r7_p1 = active[..., IDX_COUCH] & ~active[..., IDX_PERSON]
    r7_p2 = active[..., IDX_CHAIR] & ~active[..., IDX_PERSON]

    # Rule 8: Single Mode Traffic (4 components – exactly 1 of 4 vehicles)
    no_motor_car_bus   = ~active[..., IDX_MOTORCYCLE] & ~active[..., IDX_CAR] & ~active[..., IDX_BUS]
    no_bike_car_bus    = ~active[..., IDX_BICYCLE]    & ~active[..., IDX_CAR] & ~active[..., IDX_BUS]
    no_bike_motor_bus  = ~active[..., IDX_BICYCLE]    & ~active[..., IDX_MOTORCYCLE] & ~active[..., IDX_BUS]
    no_bike_motor_car  = ~active[..., IDX_BICYCLE]    & ~active[..., IDX_MOTORCYCLE] & ~active[..., IDX_CAR]

    r8_p1 = active[..., IDX_BICYCLE]    & no_motor_car_bus
    r8_p2 = active[..., IDX_MOTORCYCLE] & no_bike_car_bus
    r8_p3 = active[..., IDX_CAR]        & no_bike_motor_bus
    r8_p4 = active[..., IDX_BUS]        & no_bike_motor_car

    # Rule 9: Personal Transport (2 components – person AND bike XOR car)
    r9_p1 = active[..., IDX_PERSON] & active[..., IDX_BICYCLE] & ~active[..., IDX_CAR]
    r9_p2 = active[..., IDX_PERSON] & ~active[..., IDX_BICYCLE] & active[..., IDX_CAR]

    return torch.stack([
        r1_p1.float(), r1_p2.float(), r1_p3.float(),
        r2_p1.float(), r2_p2.float(), r2_p3.float(),
        r4_p1.float(), r4_p2.float(),
        r7_p1.float(), r7_p2.float(),
        r8_p1.float(), r8_p2.float(), r8_p3.float(), r8_p4.float(),
        r9_p1.float(), r9_p2.float(),
    ], dim=-1)


# ──────────────────────────────────────────────────────────────────────
# Ground truth conversion
# ──────────────────────────────────────────────────────────────────────
def rule_components_to_flat_vector(rule_components: list) -> torch.Tensor:
    """Convert a single sample's rule_components (list of 10 lists) into a
    flat binary vector of shape (16,) matching the 16 computed components.

    The GT rule_components uses 1-based indexing:
        rule_components[rule_idx] = [1, 3]  →  P1 and P3 are active
        rule_components[rule_idx] = []       →  no component active (all zeros)

    Returns:
        Tensor of shape (16,) with 0/1 values.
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


# ──────────────────────────────────────────────────────────────────────
# Loading helpers
# ──────────────────────────────────────────────────────────────────────
def load_gt_components(json_path: str):
    """Load ground truth rule_components from a COCOLogic JSON file.

    Returns:
        image_ids:     list[str]
        gt_components: Tensor of shape (N, 16) – flat binary component vector.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    image_ids = []
    components_list = []
    for image_id, sample in data["images"].items():
        rc = sample.get("rule_components")
        if rc is None:
            continue
        image_ids.append(image_id)
        components_list.append(rule_components_to_flat_vector(rc))

    gt_components = torch.stack(components_list, dim=0)  # (N, 16)
    return image_ids, gt_components


def load_clip_features_batch(clip_dir: str, image_ids: list) -> torch.Tensor:
    """Load pre-computed CLIP features for a list of image IDs."""
    features = []
    for img_id in image_ids:
        path = os.path.join(clip_dir, f"{img_id}.npy")
        features.append(np.load(path))
    return torch.from_numpy(np.array(features)).float()


# ──────────────────────────────────────────────────────────────────────
# Accuracy metrics
# ──────────────────────────────────────────────────────────────────────
def compute_per_component_accuracy(pred: torch.Tensor, gt: torch.Tensor):
    """Compute accuracy, balanced accuracy, precision, recall, F1 per component.

    Args:
        pred: (N, 16) binary predictions.
        gt:   (N, 16) binary ground truth.

    Returns:
        List of 16 dicts, one per component.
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
        sensitivity  = tp / (tp + fn) if (tp + fn) > 0 else torch.tensor(0.0)
        specificity  = tn / (tn + fp) if (tn + fp) > 0 else torch.tensor(0.0)
        precision    = tp / (tp + fp) if (tp + fp) > 0 else torch.tensor(0.0)
        recall       = sensitivity
        f1           = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else torch.tensor(0.0)
        balanced_acc = (sensitivity + specificity) / 2.0

        results.append({
            "name":         COMPONENT_NAMES[i],
            "accuracy":     accuracy.item(),
            "balanced_acc": balanced_acc.item(),
            "precision":    precision.item(),
            "recall":       recall.item(),
            "f1":           f1.item(),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            "gt_positives":   int(tp + fn),
            "pred_positives": int(tp + fp),
        })

    return results


def compute_component_activation_stats(pred: torch.Tensor, gt: torch.Tensor, total: int):
    """Compare activation counts between computed components and GT."""
    stats = []
    for i in range(NUM_COMPONENTS):
        pred_count = pred[:, i].sum().item()
        gt_count   = gt[:, i].sum().item()
        stats.append({
            "name":             COMPONENT_NAMES[i],
            "pred_activations": int(pred_count),
            "pred_pct":         pred_count / total * 100,
            "gt_activations":   int(gt_count),
            "gt_pct":           gt_count / total * 100,
            "diff":             int(pred_count - gt_count),
        })
    return stats


# ──────────────────────────────────────────────────────────────────────
# Pretty printing
# ──────────────────────────────────────────────────────────────────────
def print_component_accuracy(results: list, total: int, split_name: str):
    """Pretty-print per-component accuracy results, grouped by rule."""
    print(f"\n{'='*120}")
    print(f"  Per-Component Accuracy — {split_name} split  ({total} samples)")
    print(f"{'='*120}")
    print(
        f"{'Component':<45} "
        f"{'Acc':>7} {'BalAcc':>7} {'Prec':>7} {'Rec':>7}{'F1':>7}  "
        f"{'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5}"
    )
    print("-" * 120)

    accs, bal_accs = [], []
    current_rule = None

    for r in results:
        # Print a separator when the rule changes
        rule_prefix = r["name"].rsplit(" / ", 1)[0]
        if current_rule is not None and rule_prefix != current_rule:
            print(f"  {'—'*116}")
        current_rule = rule_prefix

        print(
            f"  {r['name']:<43} "
            f"{r['accuracy']*100:6.2f}% "
            f"{r['balanced_acc']*100:6.2f}% "
            f"{r['precision']*100:6.2f}% "
            f"{r['recall']*100:6.2f}% "
            f"{r['f1']*100:6.2f}%  "
            f"{r['tp']:5d} {r['fp']:5d} {r['fn']:5d} {r['tn']:5d}"
        )
        accs.append(r["accuracy"])
        bal_accs.append(r["balanced_acc"])

    mean_acc = np.mean(accs) * 100
    mean_bal = np.mean(bal_accs) * 100
    geom_bal = np.exp(np.mean(np.log(np.clip(bal_accs, 1e-8, 1.0)))) * 100

    print("-" * 120)
    print(f"  {'Mean':<43} {mean_acc:6.2f}% {mean_bal:6.2f}%")
    print(f"  {'Geometric Mean Bal. Acc':<43}         {geom_bal:6.2f}%")
    print()

    # Also print per-rule aggregate (averaging over that rule's components)
    print(f"  Per-Rule Aggregate (mean over components):")
    print(f"  {'Rule':<43} {'Acc':>7} {'BalAcc':>7} {'F1':>7}")
    print(f"  {'-'*70}")
    offset = 0
    for rule_info in COMPONENT_RULES:
        n = rule_info["num_components"]
        rule_results = results[offset:offset + n]
        rule_acc = np.mean([r["accuracy"] for r in rule_results]) * 100
        rule_bal = np.mean([r["balanced_acc"] for r in rule_results]) * 100
        rule_f1  = np.mean([r["f1"] for r in rule_results]) * 100
        print(f"  {rule_info['rule_name']:<43} {rule_acc:6.2f}% {rule_bal:6.2f}% {rule_f1:6.2f}%")
        offset += n
    print()


def print_component_activation_stats(stats: list, total: int, split_name: str):
    """Pretty-print activation comparison between computed and GT components."""
    print(f"\n{'='*100}")
    print(f"  Component Activation Statistics — {split_name} split  ({total} samples)")
    print(f"{'='*100}")
    print(f"{'Component':<45} {'Pred #':>8} {'Pred %':>8} {'GT #':>8} {'GT %':>8} {'Diff':>8}")
    print("-" * 100)

    current_rule = None
    for s in stats:
        rule_prefix = s["name"].rsplit(" / ", 1)[0]
        if current_rule is not None and rule_prefix != current_rule:
            print(f"  {'—'*96}")
        current_rule = rule_prefix

        print(
            f"  {s['name']:<43} "
            f"{s['pred_activations']:8d} "
            f"{s['pred_pct']:7.2f}% "
            f"{s['gt_activations']:8d} "
            f"{s['gt_pct']:7.2f}% "
            f"{s['diff']:+8d}"
        )
    print()


# ──────────────────────────────────────────────────────────────────────
# Main evaluation
# ──────────────────────────────────────────────────────────────────────
def evaluate(
    json_path: str,
    clip_features_dir: str,
    clip_train_dir: str,
    threshold_method: str = "mean",
    split_name: str = "test",
):
    """Run the full component-level accuracy evaluation for one split."""
    # 1. Compute thresholds from training data
    thresholds = compute_clip_thresholds(clip_train_dir, method=threshold_method)

    # 2. Load ground truth components
    image_ids, gt_components = load_gt_components(json_path)  # (N, 16)
    total = len(image_ids)
    print(f"Loaded {total} images from {os.path.basename(json_path)}")

    # 3. Load CLIP features and compute components
    clip_features = load_clip_features_batch(clip_features_dir, image_ids)  # (N, 80)
    pred_components = compute_components_from_clip(clip_features, thresholds)  # (N, 16)

    # 4. Compute metrics
    accuracy_results  = compute_per_component_accuracy(pred_components, gt_components)
    activation_stats  = compute_component_activation_stats(pred_components, gt_components, total)

    # 5. Print
    print_component_accuracy(accuracy_results, total, split_name)
    print_component_activation_stats(activation_stats, total, split_name)

    return accuracy_results, activation_stats


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Measure per-component accuracy of CLIP-based logic rule components vs. ground truth."
    )
    parser.add_argument(
        "--split", type=str, default="both", choices=["train", "test", "both"],
        help="Which split to evaluate (default: both).",
    )
    parser.add_argument(
        "--threshold_method", type=str, default="mean", choices=["mean", "percentile_80", "percentile_90"],
        help="Thresholding method for CLIP concept activation (default: mean).",
    )
    parser.add_argument(
        "--base_dir", type=str, default=BASE_DIR,
        help="Root directory of the SpLiCE workspace.",
    )
    args = parser.parse_args()

    clip_train_dir = os.path.join(args.base_dir, "coco", "clip_features", "train")
    clip_val_dir   = os.path.join(args.base_dir, "coco", "clip_features", "val")
    json_train     = os.path.join(args.base_dir, "coco", "cocologic_train_final.json")
    json_test      = os.path.join(args.base_dir, "coco", "cocologic_test_final.json")

    print(f"Threshold method: {args.threshold_method}")
    print(f"Base directory:   {args.base_dir}")

    if args.split in ("test", "both"):
        evaluate(
            json_path=json_test,
            clip_features_dir=clip_val_dir,
            clip_train_dir=clip_train_dir,
            threshold_method=args.threshold_method,
            split_name="test",
        )

    if args.split in ("train", "both"):
        evaluate(
            json_path=json_train,
            clip_features_dir=clip_train_dir,
            clip_train_dir=clip_train_dir,
            threshold_method=args.threshold_method,
            split_name="train",
        )


if __name__ == "__main__":
    main()
