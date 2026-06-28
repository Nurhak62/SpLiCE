"""
Precompute raw MaskRCNN detector outputs (scores and labels) for COCOLogicV2.

For each image, run MaskRCNN and save the raw scores and labels for all detections
above a minimum score threshold (default 0.0 to keep all).
Saves a list of dictionaries aligned with COCOLogicDataset.image_ids.
"""

import argparse
import os
import torch
import numpy as np
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn
from tqdm import tqdm
from torch.utils.data import DataLoader

from dataset import COCOLogicDataset

NUM_CATEGORIES = 91


def collate_fn(batch):
    images = [item["image"] for item in batch]
    indices = [item["index"] for item in batch]
    return images, indices


def process_split(json_path, base_path, detector, device, batch_size=16, num_samples=None, score_thresh=0.0):
    """Process one split and return a list of dictionaries with raw outputs."""
    transform = transforms.Compose([
        transforms.ToTensor(),  # MaskRCNN expects [0,1] tensors
    ])

    dataset = COCOLogicDataset(json_path, base_path, transform=transform)
    
    # If num_samples is specified, subset the dataset
    if num_samples is not None:
        num_samples = min(num_samples, len(dataset))
        dataset.image_ids = dataset.image_ids[:num_samples]
        print(f"Subsampled dataset to first {num_samples} samples for validation/testing.")

    N = len(dataset)
    raw_outputs = [None] * N

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )

    for images, indices in tqdm(dataloader, desc=f"Detecting raw {json_path}"):
        images_device = [img.to(device) for img in images]
        with torch.no_grad():
            outputs = detector(images_device)
        for idx, output in zip(indices, outputs):
            scores = output["scores"].cpu()
            labels = output["labels"].cpu()
            
            # Apply a minimum score threshold to filter out extremely low confidence detections if specified
            if score_thresh > 0.0:
                mask = scores >= score_thresh
                scores = scores[mask]
                labels = labels[mask]
                
            raw_outputs[idx] = {
                "scores": scores,
                "labels": labels
            }

    return raw_outputs


def reconstruct_counts(raw_outputs, threshold=0.2, num_categories=91):
    """
    Reconstruct (N, 91) category count tensor from raw outputs.
    
    Args:
        raw_outputs (list): List of dicts, each with "scores" and "labels".
        threshold (float or Tensor): Threshold(s). Can be a scalar or a (91,) shape tensor for class-specific thresholds.
        num_categories (int): Number of categories (default 91).
        
    Returns:
        Tensor of shape (N, 91) with category counts.
    """
    N = len(raw_outputs)
    counts = torch.zeros(N, num_categories)
    
    # Check if threshold is a collection of per-class thresholds
    is_per_class = isinstance(threshold, (torch.Tensor, np.ndarray, list))
    if is_per_class:
        if isinstance(threshold, list):
            threshold = torch.tensor(threshold)
        elif isinstance(threshold, np.ndarray):
            threshold = torch.from_numpy(threshold)
        threshold = threshold.cpu().float()
        assert threshold.shape[0] == num_categories, f"Per-class threshold must be of length {num_categories}."
        
    for idx, img_output in enumerate(raw_outputs):
        scores = img_output["scores"]
        labels = img_output["labels"]
        
        if is_per_class:
            class_thresholds = threshold[labels]
            mask = scores >= class_thresholds
        else:
            mask = scores >= threshold
            
        for label in labels[mask]:
            cat_id = label.item()
            if cat_id < num_categories:
                counts[idx, cat_id] += 1
                
    return counts


def reconstruct_continuous_features(raw_outputs, num_categories=91, mode="sum"):
    """
    Reconstruct continuous (N, 91) category feature tensor from raw outputs.
    
    Args:
        raw_outputs (list): List of dicts, each with "scores" and "labels".
        num_categories (int): Number of categories (default 91).
        mode (str): Aggregation mode. 'sum' to sum scores, 'max' to take maximum score.
        
    Returns:
        Tensor of shape (N, 91) with aggregated continuous features.
    """
    N = len(raw_outputs)
    features = torch.zeros(N, num_categories)
    
    for idx, img_output in enumerate(raw_outputs):
        scores = img_output["scores"]
        labels = img_output["labels"]
        
        if mode == "sum":
            if len(scores) > 0:
                features[idx] = torch.bincount(labels, weights=scores, minlength=num_categories)
        elif mode == "max":
            for c in torch.unique(labels):
                cat_id = c.item()
                if cat_id < num_categories:
                    features[idx, cat_id] = scores[labels == c].max()
        else:
            raise ValueError(f"Unknown aggregation mode: {mode}")
            
    return features


def main():
    parser = argparse.ArgumentParser(description="Precompute raw MaskRCNN detector outputs")
    default_base_path = "/datasets/coco/images" if os.path.exists("/datasets/coco/images") else "../datasets/coco/images"
    parser.add_argument("--train_json", type=str, default="cocologic_train_final.json")
    parser.add_argument("--test_json", type=str, default="cocologic_test_final.json")
    parser.add_argument("--base_path", type=str, default=default_base_path)
    parser.add_argument("--score_thresh", type=float, default=0.0, 
                        help="Minimum score threshold to save (default 0.0 to save everything)")
    parser.add_argument("--output_dir", type=str, default="preprocessings_raw/")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for MaskRCNN inference")
    parser.add_argument("--num_samples", type=int, default=None, 
                        help="Only process the first N samples (useful for quick validation/testing)")
    args = parser.parse_args()

    # Resolve paths
    # If the default JSON paths aren't found in current directory, check parent directory
    for path_attr in ["train_json", "test_json"]:
        val = getattr(args, path_attr)
        if not os.path.exists(val):
            parent_val = os.path.join("..", val)
            if os.path.exists(parent_val):
                setattr(args, path_attr, parent_val)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Train JSON: {args.train_json}")
    print(f"Test JSON: {args.test_json}")

    os.makedirs(args.output_dir, exist_ok=True)

    detector = maskrcnn_resnet50_fpn(pretrained=True).to(device).eval()

    for split_name, json_path in [("train", args.train_json), ("test", args.test_json)]:
        if not os.path.exists(json_path):
            print(f"Warning: JSON path {json_path} does not exist. Skipping split {split_name}.")
            continue
        print(f"\n--- Processing {split_name} split ---")
        raw_outputs = process_split(
            json_path=json_path, 
            base_path=args.base_path, 
            detector=detector, 
            device=device, 
            batch_size=args.batch_size, 
            num_samples=args.num_samples,
            score_thresh=args.score_thresh
        )
        out_path = os.path.join(args.output_dir, f"od_{split_name}_raw.pt")
        torch.save(raw_outputs, out_path)
        print(f"Saved {out_path} — length {len(raw_outputs)}")


if __name__ == "__main__":
    main()
