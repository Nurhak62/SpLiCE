"""
Train an MLP Components Predictor to predict the 23 COCOLogic rule components 
directly from the 80 continuous concept features (sum of detector scores).
Saves the trained model to preprocessings_raw/mlp_components.pth.
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Map 91-dim counts to 80-dim concepts
skipped_ids = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
mapping_80_to_91 = []
current_id = 1
for _ in range(80):
    while current_id in skipped_ids:
        current_id += 1
    mapping_80_to_91.append(current_id)
    current_id += 1


COMPONENT_RULES = [
    {"rule_name": "Rule 1 – Signal and Ride",    "num_components": 3},
    {"rule_name": "Rule 2 – Double Serving",     "num_components": 3},
    {"rule_name": "Rule 3 – Herd Alone",         "num_components": 3},
    {"rule_name": "Rule 4 – Dog or Car",         "num_components": 2},
    {"rule_name": "Rule 5 – Three of a Kind",    "num_components": 2},
    {"rule_name": "Rule 6 – Car Majority",       "num_components": 1},
    {"rule_name": "Rule 7 – Empty Seat",         "num_components": 2},
    {"rule_name": "Rule 8 – Single Mode Traffic","num_components": 4},
    {"rule_name": "Rule 9 – Personal Transport", "num_components": 2},
    {"rule_name": "Rule 10 – Surf Trip",         "num_components": 1},
]

COMPONENT_NAMES = []
for rule in COMPONENT_RULES:
    for p in range(1, rule["num_components"] + 1):
        COMPONENT_NAMES.append(f"{rule['rule_name']} / P{p}")

NUM_COMPONENTS = len(COMPONENT_NAMES)  # 23


class ContinuousComponentsDataset(Dataset):
    """
    Dataset to load continuous features (shape (91,)) mapped to (80,) concepts,
    and encode target rule_components (shape (23,)).
    """
    def __init__(self, json_path: str, counts_path: str):
        self.json_path = json_path
        self.counts_path = counts_path

        print(f"Loading dataset JSON from {json_path}...")
        with open(json_path, "r") as f:
            data = json.load(f)

        self.image_ids = list(data["images"].keys())
        self.samples = data["images"]

        # Load category count tensors: shape (N, 91)
        print(f"Loading continuous category features from {counts_path}...")
        raw_counts = torch.load(counts_path, map_location="cpu")
        assert len(raw_counts) == len(self.image_ids), \
            f"Counts length ({len(raw_counts)}) does not match JSON length ({len(self.image_ids)})"

        # Map 91-dim to 80-dim
        mapping_tensor = torch.tensor(mapping_80_to_91, dtype=torch.long)
        self.features = raw_counts.index_select(-1, mapping_tensor)

        # Precompute the target tensors of shape (23,)
        print("Encoding ground truth rule components...")
        targets_list = []
        for img_id in self.image_ids:
            rc = self.samples[img_id].get("rule_components", [[]]*10)
            targets_list.append(self._encode_rule_components_23(rc))
        self.targets = torch.tensor(np.array(targets_list), dtype=torch.float32)

    def _encode_rule_components_23(self, rule_components) -> np.ndarray:
        p_counts = [3, 3, 3, 2, 2, 1, 2, 4, 2, 1]
        offsets = [0, 3, 6, 9, 11, 13, 14, 16, 20, 22]
        vec = np.zeros(NUM_COMPONENTS, dtype=np.float32)
        
        if rule_components is None:
            return vec
            
        for rule_idx, active_comps in enumerate(rule_components):
            if rule_idx < len(offsets) and active_comps is not None:
                rule_offset = offsets[rule_idx]
                for comp in active_comps:
                    comp_0based = comp - 1
                    if 0 <= comp_0based < p_counts[rule_idx]:
                        global_index = rule_offset + comp_0based
                        vec[global_index] = 1.0
        return vec

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        return self.features[idx], self.targets[idx]


class MLPComponentsPredictor(nn.Module):
    def __init__(self, input_dim: int = 80, output_dim: int = 23, 
                 hidden_dims: tuple = (256, 128), dropout: float = 0.1, 
                 use_batchnorm: bool = True):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def compute_component_metrics(preds: np.ndarray, gts: np.ndarray):
    results = []
    N = preds.shape[0]
    for i in range(NUM_COMPONENTS):
        p = preds[:, i]
        g = gts[:, i]
        
        tp = int(((p == 1) & (g == 1)).sum())
        tn = int(((p == 0) & (g == 0)).sum())
        fp = int(((p == 1) & (g == 0)).sum())
        fn = int(((p == 0) & (g == 1)).sum())
        
        accuracy = (tp + tn) / N if N > 0 else 0.0
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        balanced_acc = (sensitivity + specificity) / 2.0
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = sensitivity
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        results.append({
            "name": COMPONENT_NAMES[i],
            "accuracy": accuracy,
            "balanced_acc": balanced_acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Train MLP Components Predictor on Continuous Concept Sums")
    parser.add_argument("--train_counts", type=str, default="preprocessings_raw/od_train_continuous_sum.pt")
    parser.add_argument("--test_counts", type=str, default="preprocessings_raw/od_test_continuous_sum.pt")
    parser.add_argument("--train_json", type=str, default="cocologic_train_final.json")
    parser.add_argument("--test_json", type=str, default="cocologic_test_final.json")
    parser.add_argument("--save_path", type=str, default="preprocessings_raw/mlp_components.pth")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    # Resolve paths relative to parent directory if necessary
    for path_attr in ["train_json", "test_json"]:
        val = getattr(args, path_attr)
        if not os.path.exists(val):
            parent_val = os.path.join("..", val)
            if os.path.exists(parent_val):
                setattr(args, path_attr, parent_val)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load datasets
    train_dataset = ContinuousComponentsDataset(args.train_json, args.train_counts)
    test_dataset = ContinuousComponentsDataset(args.test_json, args.test_counts)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Calculate class weights for BCE loss to handle class imbalance
    print("Calculating positive class weights...")
    all_targets = []
    for _, targets in train_loader:
        all_targets.append(targets)
    all_targets = torch.cat(all_targets, dim=0)
    num_pos = all_targets.sum(dim=0)
    num_neg = all_targets.shape[0] - num_pos
    pos_weight = num_neg / torch.clamp(num_pos, min=1.0)
    pos_weight = pos_weight.to(device)

    model = MLPComponentsPredictor(input_dim=80, output_dim=23).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    best_val_bal_acc = -1.0
    patience_counter = 0
    best_epoch = 0

    print("Starting training...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)

        avg_train_loss = train_loss / len(train_dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_val_targets = []
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                preds = (outputs >= 0.0).float()
                all_preds.append(preds.cpu().numpy())
                all_val_targets.append(targets.cpu().numpy())

        avg_val_loss = val_loss / len(test_dataset)
        all_preds = np.concatenate(all_preds, axis=0)
        all_val_targets = np.concatenate(all_val_targets, axis=0)

        epoch_metrics = compute_component_metrics(all_preds, all_val_targets)
        mean_val_bal_acc = np.mean([r["balanced_acc"] for r in epoch_metrics])

        print(f"Epoch {epoch:03d}/{args.epochs:03d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val BalAcc: {mean_val_bal_acc*100:.2f}%")

        if mean_val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = mean_val_bal_acc
            best_epoch = epoch
            patience_counter = 0
            os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
            torch.save(model.state_dict(), args.save_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping triggered. Best Epoch: {best_epoch} with Val BalAcc: {best_val_bal_acc*100:.2f}%")
                break

    # Load best model and evaluate
    print(f"\nLoading best model from epoch {best_epoch} and running final evaluation...")
    model.load_state_dict(torch.load(args.save_path))
    model.eval()

    all_preds = []
    all_val_targets = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = (outputs >= 0.0).float()
            all_preds.append(preds.cpu().numpy())
            all_val_targets.append(targets.numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_val_targets = np.concatenate(all_val_targets, axis=0)
    final_metrics = compute_component_metrics(all_preds, all_val_targets)

    # Save Markdown Summary report
    summary_dir = "artifacts"
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, "mlp_continuous_components_summary.md")
    
    with open(summary_path, "w") as f:
        f.write("# MLP Rule Components Predictor (Continuous Features) Summary\n\n")
        f.write(f"- **Input**: 80 Continuous Concept features (sum of detector scores)\n")
        f.write(f"- **Output**: 23 Rule Components\n")
        f.write(f"- **Model Save Path**: `{args.save_path}`\n")
        f.write(f"- **Best Epoch**: {best_epoch}\n")
        f.write(f"- **Mean Balanced Accuracy (Test)**: {best_val_bal_acc*100:.2f}%\n\n")
        
        f.write("## Per-Component Final Test Metrics\n\n")
        f.write("| Component Name | Accuracy | Balanced Accuracy | Precision | Recall | F1-Score |\n")
        f.write("| --- | --- | --- | --- | --- | --- |\n")
        for m in final_metrics:
            f.write(
                f"| **{m['name']}** | {m['accuracy']*100:.2f}% | {m['balanced_acc']*100:.2f}% | "
                f"{m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['f1']*100:.2f}% |\n"
            )

    print(f"Saved summary report to {summary_path}")


if __name__ == "__main__":
    main()
