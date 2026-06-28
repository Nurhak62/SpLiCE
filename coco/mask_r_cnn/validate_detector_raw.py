"""
Validation script to check that reconstruct_counts from generate_detector_raw.py
produces the exact same results as generate_detector_counts.py.
"""

import os
import torch
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn

# Local imports
from dataset import COCOLogicDataset
from generate_detector_raw import process_split as process_split_raw, reconstruct_counts

# We also implement process_split from generate_detector_counts with a sample limit for testing
def process_split_counts_sample(json_path, base_path, detector, score_thresh, device, num_samples=10, batch_size=2):
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = COCOLogicDataset(json_path, base_path, transform=transform)
    if num_samples is not None:
        dataset.image_ids = dataset.image_ids[:num_samples]
    
    N = len(dataset)
    all_counts = torch.zeros(N, 91)
    
    from torch.utils.data import DataLoader
    def collate_fn(batch):
        images = [item["image"] for item in batch]
        indices = [item["index"] for item in batch]
        return images, indices

    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn
    )
    
    for images, indices in dataloader:
        images_device = [img.to(device) for img in images]
        with torch.no_grad():
            outputs = detector(images_device)
        for idx, output in zip(indices, outputs):
            scores = output["scores"]
            labels = output["labels"]
            mask = scores >= score_thresh
            for label in labels[mask]:
                cat_id = label.item()
                if cat_id < 91:
                    all_counts[idx, cat_id] += 1
    return all_counts

def main():
    json_path = "../cocologic_test_final.json"
    base_path = "/datasets/coco/images"
    num_samples = 10
    batch_size = 2
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running validation on {device}...")
    
    detector = maskrcnn_resnet50_fpn(pretrained=True).to(device).eval()
    
    # 1. Generate counts directly with threshold 0.2
    print("Step 1: Generating counts directly at threshold 0.2...")
    direct_counts_02 = process_split_counts_sample(
        json_path, base_path, detector, score_thresh=0.2, device=device, num_samples=num_samples, batch_size=batch_size
    )
    
    # 2. Generate counts directly with threshold 0.6
    print("Step 2: Generating counts directly at threshold 0.6...")
    direct_counts_06 = process_split_counts_sample(
        json_path, base_path, detector, score_thresh=0.6, device=device, num_samples=num_samples, batch_size=batch_size
    )
    
    # 3. Generate raw outputs (no threshold, i.e., threshold 0.0)
    print("Step 3: Generating raw outputs...")
    raw_outputs = process_split_raw(
        json_path, base_path, detector, device=device, batch_size=batch_size, num_samples=num_samples, score_thresh=0.0
    )
    
    # 4. Reconstruct counts from raw outputs at threshold 0.2
    print("Step 4: Reconstructing counts at threshold 0.2...")
    reconstructed_counts_02 = reconstruct_counts(raw_outputs, threshold=0.2)
    
    # 5. Reconstruct counts from raw outputs at threshold 0.6
    print("Step 5: Reconstructing counts at threshold 0.6...")
    reconstructed_counts_06 = reconstruct_counts(raw_outputs, threshold=0.6)
    
    # 6. Verify they match
    match_02 = torch.equal(direct_counts_02, reconstructed_counts_02)
    match_06 = torch.equal(direct_counts_06, reconstructed_counts_06)
    
    print("\n--- Validation Results ---")
    print(f"Reconstructed vs. Direct Counts match at threshold 0.2: {match_02}")
    print(f"Reconstructed vs. Direct Counts match at threshold 0.6: {match_06}")
    
    # Write report
    os.makedirs("artifacts", exist_ok=True)
    report_path = "artifacts/validation_results.md"
    with open(report_path, "w") as f:
        f.write("# Validation Results for Detector Raw Outputs\n\n")
        f.write(f"Validated on: {num_samples} samples from `cocologic_test_final.json`\n")
        f.write(f"Device used: {device}\n\n")
        f.write("## Comparison Table\n\n")
        f.write("| Threshold | Direct Counts Shape | Reconstructed Counts Shape | Match? |\n")
        f.write("| --------- | ------------------- | -------------------------- | ------ |\n")
        f.write(f"| 0.2       | {list(direct_counts_02.shape)} | {list(reconstructed_counts_02.shape)} | {match_02} |\n")
        f.write(f"| 0.6       | {list(direct_counts_06.shape)} | {list(reconstructed_counts_06.shape)} | {match_06} |\n\n")
        f.write("## Sample Reconstruction Check\n\n")
        f.write("Below are the sum of category counts for the sample images across all categories:\n")
        f.write(f"- Direct Counts @ 0.2 sum: {direct_counts_02.sum().item()}\n")
        f.write(f"- Reconstructed Counts @ 0.2 sum: {reconstructed_counts_02.sum().item()}\n")
        f.write(f"- Direct Counts @ 0.6 sum: {direct_counts_06.sum().item()}\n")
        f.write(f"- Reconstructed Counts @ 0.6 sum: {reconstructed_counts_06.sum().item()}\n\n")
        if match_02 and match_06:
            f.write("> [!IMPORTANT]\n")
            f.write("> **SUCCESS**: The counts reconstructed from continuous raw outputs are exactly identical to the counts obtained via the direct counting script.\n")
        else:
            f.write("> [!CAUTION]\n")
            f.write("> **FAILURE**: There is a mismatch between direct counting and reconstruction. Please debug the code.\n")
            
    print(f"Report written to {report_path}")

if __name__ == "__main__":
    main()
