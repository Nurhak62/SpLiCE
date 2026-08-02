"""
Neural Probing Models for Object Detection Presence & Count Prediction.
Supports:
1. Category-Specific Linear / MLP Probing Heads over Top-K Detection Scores
2. Parametric Soft Thresholding & Score Accumulator
3. ObjPresenceModel (Binary Presence [B, 80])
4. CountProbingModel (Multi-category Count Probing [B, 80, 11], [B, 80, 10], [B, 80, 1])
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CategorySpecificLinear(nn.Module):
    """
    Independent linear projection per category.
    Input shape:  (B, num_categories, in_features)
    Output shape: (B, num_categories, out_features)
    """
    def __init__(self, num_categories, in_features, out_features):
        super().__init__()
        self.num_categories = num_categories
        self.in_features = in_features
        self.out_features = out_features
        
        # Weight shape: (num_categories, in_features, out_features)
        self.weight = nn.Parameter(torch.empty(num_categories, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(num_categories, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        for c in range(self.num_categories):
            nn.init.kaiming_uniform_(self.weight[c], a=5**0.5)
            bound = 1 / (self.in_features ** 0.5)
            nn.init.uniform_(self.bias[c], -bound, bound)

    def forward(self, x):
        # x: (B, C, in_features)
        # torch.einsum: b c i, c i o -> b c o
        return torch.einsum("bci,cio->bco", x, self.weight) + self.bias


class CategorySpecificMLP(nn.Module):
    """
    Independent MLP per category: Linear -> LayerNorm -> ReLU -> Dropout -> Linear.
    Input shape:  (B, num_categories, in_features)
    Output shape: (B, num_categories, out_features)
    """
    def __init__(self, num_categories, in_features, hidden_dim=64, out_features=1, dropout=0.1):
        super().__init__()
        self.fc1 = CategorySpecificLinear(num_categories, in_features, hidden_dim)
        self.norm = nn.LayerNorm([num_categories, hidden_dim])
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = CategorySpecificLinear(num_categories, hidden_dim, out_features)

    def forward(self, x):
        h = self.fc1(x)
        h = self.norm(h)
        h = self.relu(h)
        h = self.dropout(h)
        return self.fc2(h)


class ParametricSoftThresholdAccumulator(nn.Module):
    """
    Differentiable Parametric Soft Thresholding & Score Accumulator.
    Learns category-specific confidence threshold (tau) and temperature scale (beta)
    to count detections continuously via sum_k sigmoid(beta * (score_k - tau)).
    
    Output shape: (B, num_categories, 1) or continuous accumulated counts.
    """
    def __init__(self, num_categories=80, init_tau=0.2, init_beta=10.0):
        super().__init__()
        self.num_categories = num_categories
        self.tau = nn.Parameter(torch.full((num_categories, 1), float(init_tau)))
        self.beta = nn.Parameter(torch.full((num_categories, 1), float(init_beta)))

    def forward(self, top_k_scores):
        # top_k_scores: (B, C, top_k)
        # Soft counting per category
        soft_counts = torch.sigmoid(self.beta.unsqueeze(0) * (top_k_scores - self.tau.unsqueeze(0))).sum(dim=-1, keepdim=True)
        return soft_counts


class ObjPresenceModel(nn.Module):
    """
    Direct Binary Object Presence Model.
    Predicts logits for binary presence [B, 80] for 80 COCO categories.
    """
    def __init__(self, num_categories=80, top_k=20, arch="mlp", hidden_dim=64, dropout=0.1):
        super().__init__()
        self.num_categories = num_categories
        self.arch = arch
        
        if arch == "linear":
            self.head = CategorySpecificLinear(num_categories, top_k, 1)
        elif arch == "mlp":
            self.head = CategorySpecificMLP(num_categories, top_k, hidden_dim=hidden_dim, out_features=1, dropout=dropout)
        elif arch == "parametric":
            self.accumulator = ParametricSoftThresholdAccumulator(num_categories)
            self.head = CategorySpecificLinear(num_categories, 1, 1)
        else:
            raise ValueError(f"Unknown architecture: {arch}")

    def forward(self, x):
        # x: (B, C, top_k)
        if self.arch == "parametric":
            accum_counts = self.accumulator(x)  # (B, C, 1)
            logits = self.head(accum_counts).squeeze(-1)  # (B, C)
        else:
            logits = self.head(x).squeeze(-1)  # (B, C)
        return logits


class CountProbingModel(nn.Module):
    """
    Multi-Category Count-Supervised Probing Model.
    Supports three loss formulations:
    - 'classification': Output shape (B, 80, 11) for 11 discrete class bins (0..10)
    - 'corn': Output shape (B, 80, 10) for 10 conditional threshold logits
    - 'regression': Output shape (B, 80, 1) continuous predicted count
    """
    def __init__(self, num_categories=80, top_k=20, formulation="classification", arch="mlp", hidden_dim=64, dropout=0.1):
        super().__init__()
        self.num_categories = num_categories
        self.formulation = formulation
        self.arch = arch

        if formulation == "classification":
            out_features = 11  # 11 discrete count bins: 0, 1, ..., 10
        elif formulation == "corn":
            out_features = 10  # 10 conditional threshold probabilities (1..10)
        elif formulation == "regression":
            out_features = 1   # Continuous count
        else:
            raise ValueError(f"Unsupported formulation: {formulation}. Must be 'classification', 'corn', or 'regression'.")

        if arch == "linear":
            self.head = CategorySpecificLinear(num_categories, top_k, out_features)
        elif arch == "mlp":
            self.head = CategorySpecificMLP(num_categories, top_k, hidden_dim=hidden_dim, out_features=out_features, dropout=dropout)
        elif arch == "parametric":
            self.accumulator = ParametricSoftThresholdAccumulator(num_categories)
            self.head = CategorySpecificLinear(num_categories, 1, out_features)
        else:
            raise ValueError(f"Unknown architecture: {arch}")

    def forward(self, x):
        # x: (B, C, top_k)
        if self.arch == "parametric":
            feats = self.accumulator(x)  # (B, C, 1)
        else:
            feats = x
            
        out = self.head(feats)  # (B, C, out_features)
        return out
