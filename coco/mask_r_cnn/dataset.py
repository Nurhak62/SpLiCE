import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image

class COCOLogicDataset(Dataset):
    """
    Dataset for loading raw images and target labels from COCOLogic JSON.
    Used by generate_detector_counts.py to run the object detector.
    """
    def __init__(self, json_path, base_path, transform=None):
        self.json_path = json_path
        self.base_path = base_path
        self.transform = transform

        with open(json_path, "r") as f:
            data = json.load(f)

        self.image_ids = list(data["images"].keys())
        self.samples = data["images"]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        sample = self.samples[image_id]
        
        # Load image
        img_path = os.path.join(self.base_path, sample["file_name"])
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Error loading image {img_path}: {e}")
            
        if self.transform is not None:
            image = self.transform(image)
            
        # Get labels, negative types, and original categories
        labels = torch.tensor(sample["labels"], dtype=torch.float32)
        negative_type = torch.tensor(sample.get("negative_type", [0]*10), dtype=torch.float32)
        categories = torch.tensor(sample.get("categories", []), dtype=torch.float32)
        
        return {
            "image_id": image_id,
            "image": image,
            "labels": labels,
            "negative_type": negative_type,
            "categories": categories,
            "index": idx
        }


class COCOLogicDetectorCountsDataset(Dataset):
    """
    Dataset for loading precomputed Mask-R-CNN detector count tensors and rule labels.
    Used for training and evaluating CBM predictors.
    """
    def __init__(self, json_path, counts_path, problog_components_path=None):
        self.json_path = json_path
        self.counts_path = counts_path
        
        with open(json_path, "r") as f:
            data = json.load(f)
            
        self.image_ids = list(data["images"].keys())
        self.samples = data["images"]
        
        # Load precomputed counts: shape (N, 91)
        self.counts = torch.load(counts_path, map_location="cpu")
        assert len(self.counts) == len(self.image_ids), \
            f"Counts length ({len(self.counts)}) does not match JSON length ({len(self.image_ids)})"
            
        self.problog_components = None
        if problog_components_path is not None:
            self.problog_components = torch.load(problog_components_path, map_location="cpu")
            assert len(self.problog_components) == len(self.image_ids), \
                f"ProbLog components length ({len(self.problog_components)}) does not match JSON length ({len(self.image_ids)})"
            
    def __len__(self):
        return len(self.image_ids)
        
    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        sample = self.samples[image_id]
        
        counts = self.counts[idx]
        labels = torch.tensor(sample["labels"], dtype=torch.float32)
        negative_type = torch.tensor(sample.get("negative_type", [0]*10), dtype=torch.float32)
        
        if self.problog_components is not None:
            return counts, labels, negative_type, self.problog_components[idx]
        return counts, labels, negative_type
