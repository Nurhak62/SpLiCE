"""
Precompute MaskRCNN detector category counts for COCOLogicV2.

For each image, run MaskRCNN and count detections per COCO category (91 dims)
above a score threshold. Saves (N, 91) tensors aligned with COCOLogicDataset.image_ids.
"""

import argparse
import json
import os

import torch
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn
from tqdm import tqdm

from dataset import COCOLogicDataset

from torch.utils.data import DataLoader

NUM_CATEGORIES = 91


def collate_fn(batch):
    images = [item["image"] for item in batch]
    indices = [item["index"] for item in batch]
    return images, indices


def process_split(json_path, base_path, detector, score_thresh, device, batch_size=16):
    """Process one split and return (N, 91) category count tensor."""
    transform = transforms.Compose([
        transforms.ToTensor(),  # MaskRCNN expects [0,1] tensors
    ])

    dataset = COCOLogicDataset(json_path, base_path, transform=transform)
    N = len(dataset)
    all_counts = torch.zeros(N, NUM_CATEGORIES)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )

    for images, indices in tqdm(dataloader, desc=f"Detecting {json_path}"):
        images_device = [img.to(device) for img in images]
        with torch.no_grad():
            outputs = detector(images_device)
        for idx, output in zip(indices, outputs):
            scores = output["scores"]
            labels = output["labels"]
            mask = scores >= score_thresh
            for label in labels[mask]:
                cat_id = label.item()
                if cat_id < NUM_CATEGORIES:
                    all_counts[idx, cat_id] += 1

    return all_counts


def main():
    parser = argparse.ArgumentParser(description="Precompute MaskRCNN detector category counts")
    default_base_path = "/datasets/coco/images" if os.path.exists("/datasets/coco/images") else "../datasets/coco/images"
    parser.add_argument("--train_json", type=str, default="cocologic_train_final.json")
    parser.add_argument("--test_json", type=str, default="cocologic_test_final.json")
    parser.add_argument("--base_path", type=str, default=default_base_path)
    parser.add_argument("--score_thresh", type=float, default=0.2)
    parser.add_argument("--output_dir", type=str, default="preprocessings/")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for MaskRCNN inference")
    args = parser.parse_args()

    # Resolve JSON paths to parent directory if not found locally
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
    print(f"Base path:  {args.base_path}")

    os.makedirs(args.output_dir, exist_ok=True)

    detector = maskrcnn_resnet50_fpn(pretrained=True).to(device).eval()

    for split_name, json_path in [("train", args.train_json), ("test", args.test_json)]:
        print(f"\n--- Processing {split_name} split ---")
        counts = process_split(json_path, args.base_path, detector, args.score_thresh, device, args.batch_size)
        out_path = os.path.join(args.output_dir, f"od_{split_name}_category_counts.pt")
        torch.save(counts, out_path)
        print(f"Saved {out_path} — shape {counts.shape}")


if __name__ == "__main__":
    main()
