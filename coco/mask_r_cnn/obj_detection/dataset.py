"""
Dataset module for Object Detection Presence & Count Probing.
Loads pre-extracted detector predictions (scores and labels) from Mask R-CNN or RF-DETR,
extracts category-level confidence features (e.g. top-K scores per class),
and loads target ground-truth object counts mapped to the 80 active COCO categories.
"""

import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset

# Standard 80 active COCO category IDs in the 91-class schema
COCO_80_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90
]

COCO_80_ID_TO_IDX = {cid: idx for idx, cid in enumerate(COCO_80_IDS)}

COCO_80_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]


class ObjDetectionProbingDataset(Dataset):
    """
    Dataset for loading detector score representations and target count / presence labels.
    
    Args:
        json_path (str): Path to COCOLogic JSON file (containing 'categories' counts array per image).
        raw_pt_path (str): Path to precomputed detector raw predictions .pt file.
        top_k (int): Number of top confidence scores per category to retain per image (default: 20).
        num_categories (int): Number of active categories (default: 80).
        max_count (int): Maximum count threshold for clipping ground truth counts (default: 10).
    """
    def __init__(self, json_path, raw_pt_path, top_k=20, num_categories=80, max_count=10):
        self.json_path = json_path
        self.raw_pt_path = raw_pt_path
        self.top_k = top_k
        self.num_categories = num_categories
        self.max_count = max_count
        
        with open(json_path, "r") as f:
            data = json.load(f)
            
        self.image_ids = list(data["images"].keys())
        self.samples = data["images"]
        
        if not os.path.exists(raw_pt_path):
            raise FileNotFoundError(f"Raw detector predictions file not found at: {raw_pt_path}")
            
        print(f"Loading raw detector predictions from {raw_pt_path}...")
        self.raw_outputs = torch.load(raw_pt_path, map_location="cpu")
        assert len(self.raw_outputs) == len(self.image_ids), \
            f"Mismatch: raw_outputs len ({len(self.raw_outputs)}) != JSON samples len ({len(self.image_ids)})"
            
        # Pre-extract top-k scores per category for all images: shape (N, 80, top_k)
        print(f"Extracting top-{top_k} confidence scores for {self.num_categories} categories...")
        self.features = self._extract_score_features(self.raw_outputs, top_k=top_k)
        
        # Pre-extract target ground-truth counts (mapped to 80 active categories)
        self.target_counts = []
        self.target_presence = []
        for img_id in self.image_ids:
            sample = self.samples[img_id]
            cats_91 = sample.get("categories", [0] * 91)
            # Map 91-class schema counts to 80 active categories
            cats_80 = [cats_91[cid] if cid < len(cats_91) else 0 for cid in COCO_80_IDS[:self.num_categories]]
            
            # Clip count to max_count
            counts = [min(c, self.max_count) for c in cats_80]
            presence = [1.0 if c >= 1 else 0.0 for c in counts]
            
            self.target_counts.append(counts)
            self.target_presence.append(presence)
            
        self.target_counts = torch.tensor(self.target_counts, dtype=torch.long)
        self.target_presence = torch.tensor(self.target_presence, dtype=torch.float32)

    def _extract_score_features(self, raw_outputs, top_k=20):
        """Extract top-k scores per category across all images."""
        N = len(raw_outputs)
        features = torch.zeros(N, self.num_categories, top_k, dtype=torch.float32)
        
        for i, item in enumerate(raw_outputs):
            if item is None or "scores" not in item or "labels" not in item:
                continue
            scores = item["scores"]
            labels = item["labels"]
            if len(scores) == 0:
                continue
                
            if isinstance(scores, numpy_array_type := (np.ndarray, list)):
                scores = torch.tensor(scores, dtype=torch.float32)
            if isinstance(labels, numpy_array_type):
                labels = torch.tensor(labels, dtype=torch.long)
                
            scores = scores.cpu().float()
            labels = labels.cpu().long()
            
            # Group scores by COCO 80 category index
            for c_idx, cid in enumerate(COCO_80_IDS[:self.num_categories]):
                mask = (labels == cid)
                if mask.sum() > 0:
                    cls_scores = scores[mask]
                    sorted_scores, _ = torch.sort(cls_scores, descending=True)
                    k = min(len(sorted_scores), top_k)
                    features[i, c_idx, :k] = sorted_scores[:k]
                    
        return features

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        return {
            "image_id": self.image_ids[idx],
            "features": self.features[idx],                # [80, top_k]
            "target_counts": self.target_counts[idx],      # [80] integer 0..10
            "target_presence": self.target_presence[idx]   # [80] binary 0.0/1.0
        }
