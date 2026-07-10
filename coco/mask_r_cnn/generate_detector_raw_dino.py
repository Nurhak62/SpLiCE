"""
Precompute raw Grounding DINO detector outputs (scores and labels) for COCOLogicV2.

For each image, run Grounding DINO zero-shot object detection with standard COCO classes
and save the raw scores and labels (mapped back to COCO 91-class schema IDs)
above a minimum threshold.
Saves a list of dictionaries aligned with COCOLogicDataset.image_ids.
"""

import argparse
import os
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from PIL import Image

from dataset import COCOLogicDataset

# Standard COCO category IDs to class names (91-class schema)
COCO_CATEGORIES = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
    27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase",
    34: "frisbee", 35: "skis", 36: "snowboard", 37: "sports ball", 38: "kite",
    39: "baseball bat", 40: "baseball glove", 41: "skateboard", 42: "surfboard",
    43: "tennis racket", 44: "bottle", 46: "wine glass", 47: "cup", 48: "fork",
    49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple",
    54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog",
    59: "pizza", 60: "donut", 61: "cake", 62: "chair", 63: "couch",
    64: "potted plant", 65: "bed", 67: "dining table", 70: "toilet", 72: "tv",
    73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone",
    78: "microwave", 79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator",
    84: "book", 85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush"
}

# Invert COCO_CATEGORIES for fast lookup
CLASS_TO_ID = {name: cid for cid, name in COCO_CATEGORIES.items()}


def collate_fn(batch):
    images = [item["image"] for item in batch]
    indices = [item["index"] for item in batch]
    return images, indices


def map_label_to_coco_id(label, class_to_id):
    """Map predicted string label back to COCO category ID in 91-class schema."""
    label_clean = label.strip().lower()
    
    # Try exact match
    if label_clean in class_to_id:
        return class_to_id[label_clean]
        
    # Try partial matching/containment (e.g. "traffic light" vs "traffic light")
    for name, cid in class_to_id.items():
        if label_clean == name:
            return cid
            
    # Try substring match
    for name, cid in class_to_id.items():
        if label_clean in name or name in label_clean:
            return cid
            
    return None


def process_split(json_path, base_path, processor, model, device, batch_size=8, 
                  num_samples=None, box_threshold=0.05, text_threshold=0.05,
                  chunk_idx=None, num_chunks=None):
    """Process one split and return a list of dictionaries with raw outputs."""
    # We do NOT apply any transform so the dataset yields PIL Images directly
    dataset = COCOLogicDataset(json_path, base_path, transform=None)
    
    # If num_samples is specified, subset the dataset
    if num_samples is not None:
        num_samples = min(num_samples, len(dataset))
        dataset.image_ids = dataset.image_ids[:num_samples]
        print(f"Subsampled dataset to first {num_samples} samples for validation/testing.")

    # Handle dataset chunking for parallel multi-GPU run
    if num_chunks is not None and chunk_idx is not None:
        chunk_size = int(np.ceil(len(dataset.image_ids) / num_chunks))
        start_idx = chunk_idx * chunk_size
        end_idx = min(start_idx + chunk_size, len(dataset.image_ids))
        dataset.image_ids = dataset.image_ids[start_idx:end_idx]
        print(f"Processing chunk {chunk_idx + 1}/{num_chunks}: samples {start_idx} to {end_idx - 1} (total: {len(dataset.image_ids)})")

    N = len(dataset)
    raw_outputs = [None] * N

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=False  # PIL images can't be pinned directly
    )

    # Construct the query prompt text: all 80 classes separated by " . "
    sorted_names = [COCO_CATEGORIES[cid] for cid in sorted(COCO_CATEGORIES.keys())]
    prompt_text = " . ".join(sorted_names) + " ."

    for images, indices in tqdm(dataloader, desc=f"Detecting raw {json_path}"):
        # Grounding DINO processor handles a batch of images and a batch of text queries
        prompts = [prompt_text] * len(images)
        inputs = processor(images=images, text=prompts, padding=True, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            
        target_sizes = [img.size[::-1] for img in images]  # list of (height, width)
        
        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=target_sizes
        )
        
        for idx, result in zip(indices, results):
            scores = result["scores"].cpu()
            labels_str = result.get("text_labels", result.get("labels", []))
            
            # Map string labels back to numeric IDs in 91-class COCO schema
            mapped_ids = []
            for lbl in labels_str:
                cid = map_label_to_coco_id(lbl, CLASS_TO_ID)
                mapped_ids.append(cid if cid is not None else -1)
                
            labels_tensor = torch.tensor(mapped_ids, dtype=torch.long)
            
            # Filter out unmapped categories (if any)
            valid_mask = labels_tensor != -1
            scores = scores[valid_mask]
            labels = labels_tensor[valid_mask]
            
            raw_outputs[idx] = {
                "scores": scores,
                "labels": labels
            }

    return raw_outputs


def main():
    parser = argparse.ArgumentParser(description="Precompute raw Grounding DINO detector outputs")
    default_base_path = "/datasets/coco/images" if os.path.exists("/datasets/coco/images") else "../datasets/coco/images"
    parser.add_argument("--train_json", type=str, default="cocologic_train_final.json")
    parser.add_argument("--test_json", type=str, default="cocologic_test_final.json")
    parser.add_argument("--base_path", type=str, default=default_base_path)
    parser.add_argument("--box_threshold", type=float, default=0.05, 
                        help="Box threshold for Grounding DINO post-processing (default 0.05)")
    parser.add_argument("--text_threshold", type=float, default=0.05, 
                        help="Text threshold for Grounding DINO post-processing (default 0.05)")
    parser.add_argument("--output_dir", type=str, default="preprocessings_dino_raw/")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for DINO inference")
    parser.add_argument("--num_samples", type=int, default=None, 
                        help="Only process the first N samples (useful for quick validation/testing)")
    parser.add_argument("--model_id", type=str, default="IDEA-Research/grounding-dino-base",
                        help="Hugging Face checkpoint to load (default: IDEA-Research/grounding-dino-base)")
    parser.add_argument("--chunk_idx", type=int, default=None,
                        help="Index of the chunk to process (0-indexed)")
    parser.add_argument("--num_chunks", type=int, default=None,
                        help="Total number of chunks to split the dataset into")
    args = parser.parse_args()

    # Resolve paths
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
    print(f"Loading Grounding DINO model: {args.model_id}")

    os.makedirs(args.output_dir, exist_ok=True)

    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model_id).to(device).eval()

    for split_name, json_path in [("train", args.train_json), ("test", args.test_json)]:
        if not os.path.exists(json_path):
            print(f"Warning: JSON path {json_path} does not exist. Skipping split {split_name}.")
            continue
        print(f"\n--- Processing {split_name} split ---")
        raw_outputs = process_split(
            json_path=json_path, 
            base_path=args.base_path, 
            processor=processor,
            model=model,
            device=device, 
            batch_size=args.batch_size, 
            num_samples=args.num_samples,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            chunk_idx=args.chunk_idx,
            num_chunks=args.num_chunks
        )
        
        out_name = f"od_{split_name}_raw.pt"
        if args.num_chunks is not None and args.chunk_idx is not None:
            out_name = f"od_{split_name}_raw_chunk_{args.chunk_idx}_of_{args.num_chunks}.pt"
        out_path = os.path.join(args.output_dir, out_name)
        torch.save(raw_outputs, out_path)
        print(f"Saved {out_path} — length {len(raw_outputs)}")


if __name__ == "__main__":
    main()
