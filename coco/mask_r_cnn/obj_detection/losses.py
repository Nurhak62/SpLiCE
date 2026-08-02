"""
Loss Functions for Object Detection Presence & Count Probing.
Implements:
1. BinaryFocalLoss for binary object presence probing
2. MultiClassFocalLoss for 11-bin count classification
3. CORNLoss (Conditional Ordinal Binary CrossEntropy / Focal Loss)
4. RegressionLoss (MSE / Smooth L1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module):
    """
    Focal Loss for binary presence classification to handle severe zero target imbalance.
    FL(p_t) = - alpha * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha=0.75, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        # logits: (B, C), targets: (B, C) binary floats 0.0/1.0
        p = torch.sigmoid(logits)
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        focal_weight = alpha_t * (1.0 - p_t) ** self.gamma
        focal_loss = focal_weight * bce_loss
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class MultiClassFocalLoss(nn.Module):
    """
    Multi-Class Focal Loss for 11-bin count classification.
    FL(p_t) = - (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, gamma=2.0, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        # logits: (N, K), targets: (N,) long indices
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        
        target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        focal_loss = - ((1.0 - target_probs) ** self.gamma) * target_log_probs
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class CORNLoss(nn.Module):
    """
    CORN (Conditional Ordinal Regression for Neural Networks) Loss.
    Eliminates distant threshold gradient conflicts by training conditional classifiers:
    P(Y >= k | Y >= k-1) for k in {1, 2, ..., 10}.
    Supports optional Focal Loss per binary threshold.
    """
    def __init__(self, max_count=10, use_focal_loss=False, alpha=0.75, gamma=2.0):
        super().__init__()
        self.max_count = max_count
        self.use_focal_loss = use_focal_loss
        if use_focal_loss:
            self.focal_fn = BinaryFocalLoss(alpha=alpha, gamma=gamma, reduction="sum")

    def forward(self, logits, target_counts):
        # logits: (B, C, 10), target_counts: (B, C) integer counts 0..10
        B, C, K = logits.shape
        assert K == self.max_count
        
        total_loss = 0.0
        total_terms = 0
        
        for k in range(1, K + 1):
            # Condition: Y >= k-1
            condition_mask = (target_counts >= (k - 1))
            if condition_mask.sum() == 0:
                continue
                
            # Binary target for k-th threshold: 1.0 if Y >= k else 0.0
            binary_target = (target_counts[condition_mask] >= k).float()
            k_logits = logits[:, :, k - 1][condition_mask]
            
            if self.use_focal_loss:
                loss_k = self.focal_fn(k_logits, binary_target)
            else:
                loss_k = F.binary_cross_entropy_with_logits(k_logits, binary_target, reduction="sum")
                
            total_loss += loss_k
            total_terms += condition_mask.sum().item()
            
        return total_loss / max(total_terms, 1)


def compute_count_loss(logits, target_counts, formulation="classification", regression_loss_type="mse", use_focal_loss=False):
    """
    Compute count-supervised probing loss.
    
    Args:
        logits: Output tensor from CountProbingModel
                - classification: (B, C, 11)
                - corn: (B, C, 10)
                - regression: (B, C, 1)
        target_counts: (B, C) integer targets 0..10
        formulation: 'classification', 'corn', or 'regression'
        regression_loss_type: 'mse', 'l1', or 'huber'
        use_focal_loss: Apply focal loss weighting to classification / corn
    """
    if formulation == "classification":
        B, C, K = logits.shape
        logits_flat = logits.reshape(-1, K)
        targets_flat = target_counts.reshape(-1)
        if use_focal_loss:
            focal_loss_fn = MultiClassFocalLoss(gamma=2.0)
            return focal_loss_fn(logits_flat, targets_flat)
        else:
            return F.cross_entropy(logits_flat, targets_flat)
        
    elif formulation == "corn":
        corn_fn = CORNLoss(max_count=10, use_focal_loss=use_focal_loss)
        return corn_fn(logits, target_counts)
        
    elif formulation == "regression":
        pred_counts = logits.squeeze(-1)  # (B, C)
        targets_float = target_counts.float()
        if regression_loss_type == "mse":
            return F.mse_loss(pred_counts, targets_float)
        elif regression_loss_type == "l1":
            return F.l1_loss(pred_counts, targets_float)
        elif regression_loss_type == "huber":
            return F.smooth_l1_loss(pred_counts, targets_float)
        else:
            raise ValueError(f"Unknown regression loss type: {regression_loss_type}")
    else:
        raise ValueError(f"Unknown formulation: {formulation}")
