"""
Shortcut Learning Test for Rule 1 ("Signal and Ride")

This script trains a linear predictor using ONLY the 4 CLIP features
relevant to Rule 1 (traffic light, bicycle, bus, train) and evaluates
whether these features alone are sufficient to predict Rule 1.

Interpretation:
  - HIGH accuracy → No shortcut learning (model uses the correct concepts)
  - LOW accuracy  → Shortcut learning (model was relying on spurious features)

Usage (on the GPU server):
    cd /workspaces/SpLiCE
    python coco/train_shortcut_rule1.py
    python coco/train_shortcut_rule1.py --epochs 200 --lr 0.001
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

CLIP_THRESHOLD_METHOD = "percentile_90"  # Options: "mean", "percentile_80", "percentile_90"

# ──────────────────────────────────────────────────────────────────────
# Dataset: loads 4-dim CLIP features + Rule 1 label only
# ──────────────────────────────────────────────────────────────────────
class Rule1Dataset(Dataset):
    """Dataset for the Rule 1 shortcut learning experiment.

    Loads pre-computed 4-dimensional CLIP features (traffic light, bicycle,
    bus, train) and extracts only the Rule 1 label (index 0) from the
    10-element labels array.
    """

    def __init__(self, json_path: str, clip_features_dir: str):
        with open(json_path, "r") as f:
            data = json.load(f)

        self.clip_features_dir = clip_features_dir
        self._cached_clip_means = None
        self.items = []

        for image_id, sample in data["images"].items():
            labels = sample.get("labels")
            if labels is None:
                continue

            # Extract only Rule 1 label (index 0)
            rule1_label = float(labels[0])

            # Extract negative_type for Rule 1 (index 0)
            # 0 = easy negative (or positive), != 0 = hard negative
            negative_type = sample.get("negative_type", [0] * 10)
            rule1_neg_type = float(negative_type[0]) if len(negative_type) > 0 else 0.0

            self.items.append({
                "image_id": image_id,
                "rule1_label": rule1_label,
                "rule1_neg_type": rule1_neg_type,
            })

    
    def _get_clip_means(self):
        """Compute CLIP concept thresholds from training data.
        
        Uses the global CLIP_THRESHOLD_METHOD to decide between mean and 80th percentile.
        
        Returns:
            Tensor of shape (80,) with threshold values for each CLIP concept.
        """
        
        if self._cached_clip_means is not None:
            return self._cached_clip_means

        # Use the train directory for threshold computation
        train_dir = '/workspaces/SpLiCE/coco/clip_features_rule1_4/train'
        
        # Fallback for paths outside standard workspace
        if not os.path.exists('/workspaces/SpLiCE'):
            base_dir = os.path.dirname(os.path.dirname(__file__))
            train_dir = os.path.join(base_dir, 'coco', 'clip_features_rule1_4', 'train')

        # Compute thresholds from training data
        #print(f"Computing CLIP concept thresholds (method='{CLIP_THRESHOLD_METHOD}') from training data...")
        all_concepts = []
        if os.path.exists(train_dir):
            concept_files = sorted([f for f in os.listdir(train_dir) if f.endswith('.npy')])
            for f in concept_files:
                try:
                    all_concepts.append(np.load(os.path.join(train_dir, f)))
                except Exception as e:
                    print(f"Warning: Could not load {f}: {e}")
        
        if len(all_concepts) > 0:
            all_concepts = np.array(all_concepts)
            if CLIP_THRESHOLD_METHOD == "percentile_80":
                thresholds = np.percentile(all_concepts, 80, axis=0)
            elif CLIP_THRESHOLD_METHOD == "percentile_90":
                thresholds = np.percentile(all_concepts, 90, axis=0)
            else:  # default: "mean"
                thresholds = np.mean(all_concepts, axis=0)
                


            self._cached_clip_means = torch.from_numpy(thresholds).float()
            self._cached_clip_mins = torch.from_numpy(np.min(all_concepts, axis=0)).float()
            self._cached_clip_maxs = torch.from_numpy(np.max(all_concepts, axis=0)).float()

        else:
            print(f"Warning: Could not find training features in {train_dir}. Using zeros.")
            # ABC
            self._cached_clip_means = torch.zeros(4).float()
            self._cached_clip_mins = torch.zeros(4).float()
            self._cached_clip_maxs = torch.ones(4).float()
        
        return self._cached_clip_means
    
    # def add_logic_to_clip(self, clip_concepts):
    #     idx_bicycle = 1
    #     idx_bus = 2
    #     idx_train = 3
    #     idx_traffic_light = 0
    #     # Keep the features continuous (do NOT use thresholds or active masks)
    #     t_light = clip_concepts[..., idx_traffic_light]
    #     bicycle = clip_concepts[..., idx_bicycle]
    #     bus     = clip_concepts[..., idx_bus]
    #     train   = clip_concepts[..., idx_train]
        
    #     # Continuous Product T-Norm (Fuzzy AND operation)
    #     r1_p1_soft = t_light * bicycle
    #     r1_p2_soft = t_light * bus
    #     r1_p3_soft = t_light * train
        
    #     # Stack all 7 continuous interaction features
    #     soft_logic_features = torch.stack([
    #         r1_p1_soft, r1_p2_soft, r1_p3_soft          # Positive conditions
    #     ], dim=-1)
        
    #     return torch.cat([clip_concepts, soft_logic_features], dim=-1)
    
    def add_logic_to_clip(self, clip_concepts):
            """Append logic constraints to the CLIP concept vector.
            
            Supports both single samples (80,) and batches (B, 80).
            
            Args:
                clip_concepts: Tensor of shape (80,) or (B, 80) with CLIP concept values.
            
            Returns:
                Augmented tensor of shape (96,) or (B, 96) with additional 16 logic component features.
            """
            # Indices based on COCO class names
            idx_person = 0
            idx_bicycle = 1
            idx_car = 2
            idx_motorcycle = 3
            idx_bus = 5
            idx_train = 6
            idx_traffic_light = 9
            idx_bottle = 39
            idx_cup = 41
            idx_pizza = 53
            idx_dog = 16
            idx_chair = 56
            idx_couch = 57

            # idx_bicycle = 1
            # idx_bus = 2
            # idx_train = 3
            # idx_traffic_light = 0

            means = self._get_clip_means().to(clip_concepts.device)
            
            # Determine active concepts: value > mean (works for both single and batch)
            active = clip_concepts > means
            
            # Rule 1: Signal and Ride (3 components)
            r1_p1 = active[..., idx_traffic_light] & active[..., idx_bicycle]
            r1_p2 = active[..., idx_traffic_light] & active[..., idx_bus]
            r1_p3 = active[..., idx_traffic_light] & active[..., idx_train]
            
            # Rule 2: Double Serving (3 components, exactly 2 present means the 3rd must be False)
            r2_p1 = active[..., idx_bottle] & active[..., idx_cup] & ~active[..., idx_pizza]
            r2_p2 = active[..., idx_bottle] & ~active[..., idx_cup] & active[..., idx_pizza]
            r2_p3 = ~active[..., idx_bottle] & active[..., idx_cup] & active[..., idx_pizza]
            
            # Rule 4: Dog or Car (2 components, XOR)
            r4_p1 = active[..., idx_dog] & ~active[..., idx_car]
            r4_p2 = ~active[..., idx_dog] & active[..., idx_car]
            
            # Rule 7: Empty Seat (2 components)
            r7_p1 = active[..., idx_couch] & ~active[..., idx_person]
            r7_p2 = active[..., idx_chair] & ~active[..., idx_person]
            
            # Rule 8: Single Mode Traffic (4 components, exactly 1 present)
            # Helper masks to ensure the *other* 3 vehicles are absent
            no_motor_car_bus = ~active[..., idx_motorcycle] & ~active[..., idx_car] & ~active[..., idx_bus]
            no_bike_car_bus = ~active[..., idx_bicycle] & ~active[..., idx_car] & ~active[..., idx_bus]
            no_bike_motor_bus = ~active[..., idx_bicycle] & ~active[..., idx_motorcycle] & ~active[..., idx_bus]
            no_bike_motor_car = ~active[..., idx_bicycle] & ~active[..., idx_motorcycle] & ~active[..., idx_car]
            
            r8_p1 = active[..., idx_bicycle] & no_motor_car_bus
            r8_p2 = active[..., idx_motorcycle] & no_bike_car_bus
            r8_p3 = active[..., idx_car] & no_bike_motor_bus
            r8_p4 = active[..., idx_bus] & no_bike_motor_car
            
            # Rule 9: Personal Transport (2 components, person AND (bike XOR car))
            r9_p1 = active[..., idx_person] & active[..., idx_bicycle] & ~active[..., idx_car]
            r9_p2 = active[..., idx_person] & ~active[..., idx_bicycle] & active[..., idx_car]
            
            # Stack all 16 logic features (dim=-1 handles both single and batch cases)
            logic_features = torch.stack([
                r1_p1.float(), r1_p2.float(), r1_p3.float(),             # Rule 1
                r2_p1.float(), r2_p2.float(), r2_p3.float(),             # Rule 2
                r4_p1.float(), r4_p2.float(),                            # Rule 4
                r7_p1.float(), r7_p2.float(),                            # Rule 7
                r8_p1.float(), r8_p2.float(), r8_p3.float(), r8_p4.float(), # Rule 8
                r9_p1.float(), r9_p2.float()                             # Rule 9
            ], dim=-1)
            logic_features = torch.stack([
                r1_p1.float(), r1_p2.float(), r1_p3.float(),
            ], dim=-1)
                
            # Append to concept vector (dim=-1 handles both single and batch cases)
            return torch.cat([clip_concepts, logic_features], dim=-1) # torch.cat([clip_concepts, logic_features], dim=-1)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]

        # Load 4-dim CLIP features
        clip_file = os.path.join(self.clip_features_dir, f"{item['image_id']}.npy")
        features = torch.from_numpy(np.load(clip_file)).float()  # shape: (4,)
        features = self.add_logic_to_clip(features)  

        label = torch.tensor([item["rule1_label"]], dtype=torch.float32)  # shape: (1,)
        neg_type = torch.tensor([item["rule1_neg_type"]], dtype=torch.float32)  # shape: (1,)

        return features, label, neg_type


def collate_fn(batch):
    features = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.stack([item[1] for item in batch], dim=0)
    neg_types = torch.stack([item[2] for item in batch], dim=0)
    return features, labels, neg_types


# ──────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────
class LinearPredictor(nn.Module):
    def __init__(self, input_dim: int = 4):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)


class FocalLoss(nn.Module):                                                                                       
        def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):                                                  
            super().__init__()                                                                                        
            self.alpha = alpha                                                                                        
            self.gamma = gamma                                                                                        
            self.reduction = reduction                                                                                
                                                                                                                      
        def forward(self, inputs, targets):                                                                           
            # Compute standard binary cross entropy loss with logits for stability                                    
            bce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')              
            probs = torch.sigmoid(inputs)                                                                             
                                                                                                                      
            # Calculate p_t                                                                                           
            p_t = probs * targets + (1 - probs) * (1 - targets)                                                       
            focal_weight = (1 - p_t) ** self.gamma                                                                    
                                                                                                                      
            # Apply class-balancing weight                                                                            
            if self.alpha is not None:                                                                                
                alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)                                     
                loss = alpha_t * focal_weight * bce_loss                                                              
            else:                                                                                                     
                loss = focal_weight * bce_loss                                                                        
                                                                                                                      
            if self.reduction == 'mean':                                                                              
                return loss.mean()                                                                                    
            elif self.reduction == 'sum':                                                                             
                return loss.sum()                                                                                     
            else:                                                                                                     
                return loss 

# ──────────────────────────────────────────────────────────────────────
# Training & Evaluation
# ──────────────────────────────────────────────────────────────────────
def compute_class_weights(dataloader, device):
    """Compute pos_weight for BCEWithLogitsLoss based on training set."""
    all_labels = []
    for _, labels, _ in dataloader:
        all_labels.append(labels)
    all_labels = torch.cat(all_labels, dim=0)

    num_positives = all_labels.sum(dim=0)
    num_negatives = all_labels.shape[0] - num_positives

    pos_weight = num_negatives / torch.clamp(num_positives, min=1.0)
    print(f"Rule 1 class weights: pos_weight={pos_weight.item():.2f} "
          f"(positives={int(num_positives.item())}, negatives={int(num_negatives.item())})")
    return pos_weight.to(device)


def evaluate(model, dataloader, criterion, device):
    """Evaluate model and return loss + detailed accuracy metrics for Rule 1,
    including Hard Negative Accuracy."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_neg_types = []

    with torch.no_grad():
        for features, labels, neg_types in dataloader:
            features = features.to(device)
            labels = labels.to(device)
            neg_types = neg_types.to(device)
            outputs = model(features)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * features.size(0)

            predictions = (outputs >= 0.0).float()
            all_preds.append(predictions)
            all_labels.append(labels)
            all_neg_types.append(neg_types)

    avg_loss = total_loss / len(dataloader.dataset)
    all_preds = torch.cat(all_preds, dim=0).squeeze()
    all_labels = torch.cat(all_labels, dim=0).squeeze()
    all_neg_types = torch.cat(all_neg_types, dim=0).squeeze()

    # --- Overall metrics ---
    tp = ((all_preds == 1) & (all_labels == 1)).sum().float()
    tn = ((all_preds == 0) & (all_labels == 0)).sum().float()
    fp = ((all_preds == 1) & (all_labels == 0)).sum().float()
    fn = ((all_preds == 0) & (all_labels == 1)).sum().float()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else torch.tensor(0.0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else torch.tensor(0.0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else torch.tensor(0.0)
    balanced_acc = (sensitivity + specificity) / 2.0

    # --- Hard Negative metrics ---
    # --- OLD CODE (grouped hard negative accuracy) ---
    # hard_neg_mask = all_neg_types != 0
    # num_hard_neg = hard_neg_mask.sum().item()
    # if num_hard_neg > 0:
    #     hard_neg_preds = all_preds[hard_neg_mask]
    #     hard_neg_labels = all_labels[hard_neg_mask]
    #     # Hard negatives should have label=0. Correct prediction = model outputs 0.
    #     hard_neg_correct = (hard_neg_preds == hard_neg_labels).sum().float()
    #     hard_neg_acc = (hard_neg_correct / num_hard_neg).item()
    #     # How many hard negatives did the model incorrectly predict as positive?
    #     hard_neg_misclassified = (hard_neg_preds == 1).sum().item()
    # else:
    #     hard_neg_acc = 0.0
    #     hard_neg_misclassified = 0

    # --- NEW CODE (accuracy per type, averaged over types) ---
    unique_types = torch.unique(all_neg_types)
    unique_types = unique_types[unique_types != 0]

    type_accs = []
    total_hard_samples = 0
    total_misclassified = 0
    for t in unique_types:
        mask_t = all_neg_types == t
        num_t = mask_t.sum().item()
        if num_t > 0:
            total_hard_samples += num_t
            correct_t = ((all_preds[mask_t] == all_labels[mask_t]).sum().float()).item()
            type_accs.append(correct_t / num_t)
            total_misclassified += (all_preds[mask_t] == 1).sum().item()

    num_hard_neg = total_hard_samples
    hard_neg_misclassified = total_misclassified
    if len(type_accs) > 0:
        hard_neg_acc = np.mean(type_accs)
    else:
        hard_neg_acc = 0.0

    # --- Easy Negative metrics ---
    # Easy negatives: negative_type == 0 AND label == 0
    easy_neg_mask = (all_neg_types == 0) & (all_labels == 0)
    num_easy_neg = easy_neg_mask.sum().item()

    if num_easy_neg > 0:
        easy_neg_preds = all_preds[easy_neg_mask]
        easy_neg_correct = (easy_neg_preds == 0).sum().float()
        easy_neg_acc = (easy_neg_correct / num_easy_neg).item()
    else:
        easy_neg_acc = 0.0

    return {
        "loss": avg_loss,
        "balanced_acc": balanced_acc.item(),
        "sensitivity": sensitivity.item(),
        "specificity": specificity.item(),
        "precision": precision.item(),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        # Hard negative metrics
        "hard_neg_acc": hard_neg_acc,
        "hard_neg_total": int(num_hard_neg),
        "hard_neg_misclassified": int(hard_neg_misclassified),
        # Easy negative metrics
        "easy_neg_acc": easy_neg_acc,
        "easy_neg_total": int(num_easy_neg),
    }


def train(
    train_json, val_json, clip_train_dir, clip_val_dir,
    batch_size=64, lr=1e-3, epochs=200, device=None, patience=10
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Build dataloaders
    train_dataset = Rule1Dataset(train_json, clip_train_dir)
    val_dataset = Rule1Dataset(val_json, clip_val_dir)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=1, pin_memory=True, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=1, pin_memory=True, collate_fn=collate_fn,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")

    sample_item = next(iter(train_loader))
    input_dim = sample_item[0].shape[1]
    output_dim = sample_item[1].shape[1]

    # Model
    model = LinearPredictor(input_dim=input_dim).to(device)
    print(f"Model: Linear({input_dim} → {output_dim})")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")

    # Loss with class weighting
    pos_weight = compute_class_weights(train_loader, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # # Focal Loss
    # all_labels = torch.tensor([item["rule1_label"] for item in train_loader.dataset.items], dtype=torch.float32)  
    # num_pos = all_labels.sum().item()
    # num_neg = all_labels.shape[0] - num_pos
    # alpha = num_neg / (num_pos + num_neg) if (num_pos + num_neg) > 0 else 0.5
    # alpha = 0.5
    # gamma = 2.0
    # # print("Alpha = 0.5")
    # # print("Gamma = 3.0")
    # #print(f"Rule 1 class distribution: pos={int(num_pos)}, neg={int(num_neg)} -> Focal Loss alpha={alpha:.4f}")   
    # criterion = FocalLoss(alpha=alpha, gamma=gamma, reduction='mean')
    # optimizer = optim.Adam(model.parameters(), lr=lr)

    best_balanced_acc = 0.0
    best_val_loss = float('inf')
    patience_counter = 0

    print(f"\n{'='*80}")
    print(f"  Shortcut Learning Test – Rule 1 (Signal and Ride)")
    print(f"  Features: traffic light, bicycle, bus, train (4-dim)")
    print(f"{'='*80}\n")

    for epoch in range(1, epochs + 1):
        # ---- Train ----
        model.train()
        running_loss = 0.0
        for features, labels, _ in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * features.size(0)

        avg_train_loss = running_loss / len(train_dataset)

        # ---- Validate ----
        val_metrics = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:03d}/{epochs:03d}: "
            f"train_loss={avg_train_loss:.4f}, "
            f"val_loss={val_metrics['loss']:.4f}, "
            f"Bal.Acc={val_metrics['balanced_acc']*100:.2f}%, "
            f"Sens={val_metrics['sensitivity']*100:.1f}%, "
            f"Spec={val_metrics['specificity']*100:.1f}%, "
            f"HardNeg.Acc={val_metrics['hard_neg_acc']*100:.1f}%"
        )

        # Track the best accuracy achieved (for reporting)                                                        
        if val_metrics["balanced_acc"] > best_balanced_acc:
            best_balanced_acc = val_metrics["balanced_acc"]

        # Early stopping based on Validation Loss
        val_loss = val_metrics["loss"]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch}!")
                break

    # ---- Final Summary ----
    final_metrics = evaluate(model, val_loader, criterion, device)

    print(f"  Balanced Accuracy:  {final_metrics['balanced_acc']*100:.2f}%")
    print(f"  Sensitivity (TPR):  {final_metrics['sensitivity']*100:.2f}%")
    print(f"  Specificity (TNR):  {final_metrics['specificity']*100:.2f}%")
    print(f"  Precision:          {final_metrics['precision']*100:.2f}%")
    print(f"  TP={final_metrics['tp']}, TN={final_metrics['tn']}, "
          f"FP={final_metrics['fp']}, FN={final_metrics['fn']}")
    print(f"  Hard Negative Accuracy:         {final_metrics['hard_neg_acc']*100:.2f}%")
    print(f"  Easy Negative Accuracy:         {final_metrics['easy_neg_acc']*100:.2f}%")
    print()
    print(f"  Best Balanced Accuracy: {best_balanced_acc*100:.2f}%")
    print()

    # ---- Hard Negative Analysis ----
    print(f"  {'─'*60}")
    print(f"  Hard Negative Analysis (Rule 1)")
    print(f"  {'─'*60}")
    print(f"  Hard Negatives (negative_type != 0):")
    print(f"    Total:            {final_metrics['hard_neg_total']}")
    print(f"    Accuracy:         {final_metrics['hard_neg_acc']*100:.2f}%")
    print(f"    Misclassified:    {final_metrics['hard_neg_misclassified']} "
          f"(predicted positive, but should be negative)")
    print()
    print(f"  Easy Negatives (negative_type == 0 & label == 0):")
    print(f"    Total:            {final_metrics['easy_neg_total']}")
    print(f"    Accuracy:         {final_metrics['easy_neg_acc']*100:.2f}%")
    print()

    # Print learned weights for interpretability
    with torch.no_grad():
        weights = model.linear.weight.squeeze().cpu().numpy()
        bias = model.linear.bias.squeeze().cpu().numpy()
        concept_names = ['traffic light', 'bicycle', 'bus', 'train']
        print(f"  Learned Linear Weights:")
        for idx, weight in enumerate(weights):
            print(f"    {idx}: {weight:+.4f}")
        print(f"    {'bias':>15s}: {bias:+.4f}")

    print()

    return model


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────
# if __name__ == "__main__":
parser = argparse.ArgumentParser(
    description="Shortcut Learning Test: Train linear predictor on 4 Rule 1 CLIP features."
)
parser.add_argument("--train_json", type=str,
                    default="/workspaces/SpLiCE/coco/cocologic_train_final.json")
parser.add_argument("--val_json", type=str,
                    default="/workspaces/SpLiCE/coco/cocologic_test_final.json")
parser.add_argument("--clip_features_dir", type=str,
                    default="/workspaces/SpLiCE/coco/clip_features_rule1_4",
                    help="Base directory with train/ and val/ subdirs containing 4-dim .npy features.")
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--patience", type=int, default=20)
parser.add_argument("--device", type=str, default=None)
args = parser.parse_args()

clip_train_dir = os.path.join(args.clip_features_dir, "train")
clip_val_dir = os.path.join(args.clip_features_dir, "val")

print("=" * 80)
print("  Shortcut Learning Experiment – Rule 1 (Signal and Ride)")
print("=" * 80)
print(f"  Train JSON:     {args.train_json}")
print(f"  Val JSON:       {args.val_json}")
print(f"  CLIP train dir: {clip_train_dir}")
print(f"  CLIP val dir:   {clip_val_dir}")
print(f"  Device:         {args.device or ('cuda' if torch.cuda.is_available() else 'cpu')}")
print(f"  Epochs:         {args.epochs}")
print(f"  LR:             {args.lr}")
print(f"  Batch size:     {args.batch_size}")
print(f"  Patience:       {args.patience}")
#print("  No Rule Components")
#print(f"  Threshold method: {CLIP_THRESHOLD_METHOD}")
#print("FOCAL LOSS")
print("SOFT LOGIC")
#print("Features + Rule Components (7-dim):")
print("Logic Rule Components only")
print()

train(
    train_json=args.train_json,
    val_json=args.val_json,
    clip_train_dir=clip_train_dir,
    clip_val_dir=clip_val_dir,
    batch_size=args.batch_size,
    lr=args.lr,
    epochs=args.epochs,
    device=args.device,
    patience=args.patience,
)
