"""
Accuracy measurement for logic rules computed from CLIP features
vs. ground truth labels from COCOLogic JSON files.

Usage (on the GPU server):
    cd /workspaces/SpLiCE
    python coco/accuracy.py
    python coco/accuracy.py --split test
    python coco/accuracy.py --split train
    python coco/accuracy.py --threshold_method percentile_80
"""

import argparse
import json
import os
import sys

import numpy as np
import torch


# ──────────────────────────────────────────────────────────────────────
# Paths  (adjust if your layout differs)
# ──────────────────────────────────────────────────────────────────────
BASE_DIR = "/workspaces/SpLiCE"

CLIP_FEATURES_TRAIN = os.path.join(BASE_DIR, "coco", "clip_features", "train")
CLIP_FEATURES_VAL   = os.path.join(BASE_DIR, "coco", "clip_features", "val")

JSON_TRAIN = os.path.join(BASE_DIR, "coco", "cocologic_train_final.json")
JSON_TEST  = os.path.join(BASE_DIR, "coco", "cocologic_test_final.json")

# ──────────────────────────────────────────────────────────────────────
# Rule definitions
# ──────────────────────────────────────────────────────────────────────
# The 6 rules computed by add_logic_to_clip, and their index in the
# ground-truth labels list (which has 10 entries, one per rule 1–10).
COMPUTED_RULES = [
    {"name": "Rule 1 – Signal and Ride",    "gt_label_idx": 0},
    {"name": "Rule 2 – Double Serving",     "gt_label_idx": 1},
    {"name": "Rule 4 – Dog or Car",         "gt_label_idx": 3},
    {"name": "Rule 7 – Empty Seat",         "gt_label_idx": 6},
    {"name": "Rule 8 – Single Mode Traffic","gt_label_idx": 7},
    {"name": "Rule 9 – Personal Transport", "gt_label_idx": 8},
]

ALL_RULE_NAMES = [
    "Rule 1 – Signal and Ride",
    "Rule 2 – Double Serving",
    "Rule 3 – Herd Alone",
    "Rule 4 – Dog or Car",
    "Rule 5 – Three of a Kind",
    "Rule 6 – Car Majority",
    "Rule 7 – Empty Seat",
    "Rule 8 – Single Mode Traffic",
    "Rule 9 – Personal Transport",
    "Rule 10 – Surf Trip",
]

# CLIP concept indices (0-based, 80-class COCO order used in clip_features)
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
# Threshold computation (mirrors CocoLogicDataset._get_clip_means)
# ──────────────────────────────────────────────────────────────────────
def compute_clip_thresholds(clip_train_dir: str, method: str = "mean") -> torch.Tensor:
    """Compute per-concept thresholds from the *training* CLIP features.

    Args:
        clip_train_dir: Path to the directory with .npy training features.
        method: "mean" or "percentile_80".

    Returns:
        Tensor of shape (80,) with one threshold per CLIP concept.
    """
    files = sorted(f for f in os.listdir(clip_train_dir) if f.endswith(".npy"))
    all_concepts = []
    for f in files:
        try:
            all_concepts.append(np.load(os.path.join(clip_train_dir, f)))
        except Exception as e:
            print(f"Warning: could not load {f}: {e}")

    if not all_concepts:
        raise RuntimeError(f"No CLIP features found in {clip_train_dir}")

    all_concepts = np.array(all_concepts)  # (N, 80)
    # if method == "percentile_80":
    #     thresholds = np.percentile(all_concepts, 80, axis=0)
    # if method == "percentile_90":
    #     thresholds = np.percentile(all_concepts, 90, axis=0)
    # else:
    #     thresholds = np.mean(all_concepts, axis=0)
    thresholds = np.percentile(all_concepts, 80, axis=0)

    print(f"Computed CLIP thresholds (method='{method}') from {len(files)} training files.")
    return torch.from_numpy(thresholds).float()


# ──────────────────────────────────────────────────────────────────────
# Rule computation (mirrors CocoLogicDataset.add_logic_to_clip)
# ──────────────────────────────────────────────────────────────────────
def compute_rules_from_clip(clip_concepts: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor:
    """Compute the 6 logic rules from a batch of CLIP concept vectors.

    Args:
        clip_concepts: Tensor of shape (B, 80).
        thresholds:    Tensor of shape (80,).

    Returns:
        Tensor of shape (B, 6) with binary rule activations.
    """
    active = clip_concepts > thresholds.to(clip_concepts.device)

    # Rule 1: Signal and Ride
    signal_ride = active[..., IDX_TRAFFIC_LIGHT] & (
        active[..., IDX_BICYCLE] | active[..., IDX_BUS] | active[..., IDX_TRAIN]
    )

    # Rule 2: Double Serving (exactly 2 of bottle, cup, pizza)
    food_sum = (
        active[..., IDX_BOTTLE].int()
        + active[..., IDX_CUP].int()
        + active[..., IDX_PIZZA].int()
    )
    double_serving = food_sum == 2

    # Rule 4: Dog or Car (XOR)
    dog_or_car = (active[..., IDX_DOG].int() + active[..., IDX_CAR].int()) == 1

    # Rule 7: Empty Seat (furniture, no person)
    empty_seat = (active[..., IDX_CHAIR] | active[..., IDX_COUCH]) & ~active[..., IDX_PERSON]

    # Rule 8: Single Mode Traffic (exactly 1 of bicycle, motorcycle, car, bus)
    traffic_sum = (
        active[..., IDX_BICYCLE].int()
        + active[..., IDX_MOTORCYCLE].int()
        + active[..., IDX_CAR].int()
        + active[..., IDX_BUS].int()
    )
    single_mode = traffic_sum == 1

    # Rule 9: Personal Transport (person AND exactly 1 of bicycle/car)
    transport_sum = active[..., IDX_BICYCLE].int() + active[..., IDX_CAR].int()
    personal_transport = active[..., IDX_PERSON] & (transport_sum == 1)

    return torch.stack(
        [
            signal_ride.float(),
            double_serving.float(),
            dog_or_car.float(),
            empty_seat.float(),
            single_mode.float(),
            personal_transport.float(),
        ],
        dim=-1,
    )


# ──────────────────────────────────────────────────────────────────────
# Loading helpers
# ──────────────────────────────────────────────────────────────────────
def load_gt_labels(json_path: str):
    """Load ground truth labels from a COCOLogic JSON file.

    Returns:
        image_ids: list[str]
        gt_labels: Tensor of shape (N, 10) – one row per image.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    image_ids = []
    labels_list = []
    for image_id, sample in data["images"].items():
        labels = sample.get("labels")
        if labels is None:
            continue
        image_ids.append(image_id)
        labels_list.append(labels)

    gt_labels = torch.tensor(labels_list, dtype=torch.float32)  # (N, 10)
    return image_ids, gt_labels


def load_clip_features_batch(clip_dir: str, image_ids: list) -> torch.Tensor:
    """Load pre-computed CLIP features for a list of image IDs.

    Returns:
        Tensor of shape (N, 80).
    """
    features = []
    for img_id in image_ids:
        path = os.path.join(clip_dir, f"{img_id}.npy")
        features.append(np.load(path))
    return torch.from_numpy(np.array(features)).float()


# ──────────────────────────────────────────────────────────────────────
# Accuracy metrics
# ──────────────────────────────────────────────────────────────────────
def compute_per_rule_accuracy(pred: torch.Tensor, gt: torch.Tensor):
    """Compute accuracy, balanced accuracy, precision, recall, and F1 per rule.

    Args:
        pred: (N, 6) binary predictions from computed rules.
        gt:   (N, 6) ground truth labels (matching subset of the 10 labels).

    Returns:
        List of dicts, one per rule.
    """
    results = []
    N = pred.shape[0]

    for i, rule_info in enumerate(COMPUTED_RULES):
        p = pred[:, i]
        g = gt[:, i]

        tp = ((p == 1) & (g == 1)).sum().float()
        tn = ((p == 0) & (g == 0)).sum().float()
        fp = ((p == 1) & (g == 0)).sum().float()
        fn = ((p == 0) & (g == 1)).sum().float()

        accuracy    = (tp + tn) / N
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else torch.tensor(0.0)  # recall
        specificity = tn / (tn + fp) if (tn + fp) > 0 else torch.tensor(0.0)
        precision   = tp / (tp + fp) if (tp + fp) > 0 else torch.tensor(0.0)
        recall      = sensitivity
        f1          = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else torch.tensor(0.0)
        balanced_acc = (sensitivity + specificity) / 2.0

        results.append({
            "name":         rule_info["name"],
            "gt_label_idx": rule_info["gt_label_idx"],
            "accuracy":     accuracy.item(),
            "balanced_acc": balanced_acc.item(),
            "precision":    precision.item(),
            "recall":       recall.item(),
            "f1":           f1.item(),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            "gt_positives": int(tp + fn),
            "pred_positives": int(tp + fp),
        })

    return results


def compute_activation_stats(pred: torch.Tensor, gt: torch.Tensor, total: int):
    """Compare activation counts between computed rules and ground truth.

    Similar to get_logic_activation_stats, but also shows GT counts.

    Args:
        pred: (N, 6) computed rule activations.
        gt:   (N, 6) ground truth labels for the 6 rules.
        total: total number of samples.

    Returns:
        List of dicts with activation statistics.
    """
    stats = []
    for i, rule_info in enumerate(COMPUTED_RULES):
        pred_count = pred[:, i].sum().item()
        gt_count   = gt[:, i].sum().item()
        stats.append({
            "name":           rule_info["name"],
            "pred_activations": int(pred_count),
            "pred_pct":       pred_count / total * 100,
            "gt_activations":  int(gt_count),
            "gt_pct":         gt_count / total * 100,
            "diff":           int(pred_count - gt_count),
        })
    return stats


# ──────────────────────────────────────────────────────────────────────
# Pretty printing
# ──────────────────────────────────────────────────────────────────────
def print_accuracy_results(results: list, total: int, split_name: str):
    """Pretty-print per-rule accuracy results."""
    print(f"\n{'='*80}")
    print(f"  Per-Rule Accuracy — {split_name} split  ({total} samples)")
    print(f"{'='*80}")
    print(f"{'Rule':<35} {'Acc':>7} {'BalAcc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7}  {'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5}")
    print("-" * 110)

    accs, bal_accs = [], []
    for r in results:
        print(
            f"{r['name']:<35} "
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

    print("-" * 110)
    print(f"{'Mean':<35} {mean_acc:6.2f}% {mean_bal:6.2f}%")
    print(f"{'Geometric Mean Bal. Acc':<35}         {geom_bal:6.2f}%")
    print()


def print_activation_stats(stats: list, total: int, split_name: str):
    """Pretty-print activation comparison between computed and GT."""
    print(f"\n{'='*80}")
    print(f"  Activation Statistics — {split_name} split  ({total} samples)")
    print(f"{'='*80}")
    print(f"{'Rule':<35} {'Pred #':>8} {'Pred %':>8} {'GT #':>8} {'GT %':>8} {'Diff':>8}")
    print("-" * 85)

    for s in stats:
        print(
            f"{s['name']:<35} "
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
    """Run the full accuracy evaluation for one split.

    Args:
        json_path:        Path to cocologic_{train,test}_final.json.
        clip_features_dir: Directory with .npy CLIP features for this split.
        clip_train_dir:    Directory with *training* .npy features (for thresholds).
        threshold_method:  "mean" or "percentile_80".
        split_name:        Label for printing ("train" / "test").

    Returns:
        Tuple of (accuracy_results, activation_stats).
    """
    # 1. Compute thresholds from training data
    thresholds = compute_clip_thresholds(clip_train_dir, method=threshold_method)

    # 2. Load ground truth
    image_ids, gt_labels_all = load_gt_labels(json_path)  # gt_labels_all: (N, 10)
    total = len(image_ids)
    print(f"Loaded {total} images from {os.path.basename(json_path)}")

    # 3. Extract GT labels for the 6 computed rules only
    gt_indices = [r["gt_label_idx"] for r in COMPUTED_RULES]
    gt_labels_6 = gt_labels_all[:, gt_indices]  # (N, 6)

    # 4. Load CLIP features and compute rules
    clip_features = load_clip_features_batch(clip_features_dir, image_ids)  # (N, 80)
    pred_rules = compute_rules_from_clip(clip_features, thresholds)          # (N, 6)

    # 5. Compute metrics
    accuracy_results = compute_per_rule_accuracy(pred_rules, gt_labels_6)
    activation_stats = compute_activation_stats(pred_rules, gt_labels_6, total)

    # 6. Print
    print_accuracy_results(accuracy_results, total, split_name)
    print_activation_stats(activation_stats, total, split_name)

    return accuracy_results, activation_stats


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Measure per-rule accuracy of CLIP-based logic rules vs. ground truth."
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

    # Resolve paths relative to base_dir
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
