"""
Aggregate continuous Mask R-CNN detector outputs (scores) for each concept.
Supports summing scores ('sum') or taking the maximum score ('max') per class.
"""

import argparse
import os
import torch

from generate_detector_raw import reconstruct_continuous_features

def main():
    parser = argparse.ArgumentParser(description="Aggregate continuous detector outputs per concept")
    parser.add_argument("--train_raw", type=str, default="preprocessings_raw/od_train_raw.pt")
    parser.add_argument("--test_raw", type=str, default="preprocessings_raw/od_test_raw.pt")
    parser.add_argument("--mode", type=str, default="sum", choices=["sum", "max"],
                        help="Aggregation mode (sum scores or take max score per class)")
    parser.add_argument("--output_dir", type=str, default="preprocessings_raw/")
    args = parser.parse_args()

    print(f"Loading raw train predictions from {args.train_raw}...")
    train_raw = torch.load(args.train_raw, map_location="cpu")
    print(f"Aggregating train split (mode: {args.mode})...")
    train_cont = reconstruct_continuous_features(train_raw, mode=args.mode)
    
    train_out_path = os.path.join(args.output_dir, f"od_train_continuous_{args.mode}.pt")
    torch.save(train_cont, train_out_path)
    print(f"Saved aggregated train features to {train_out_path} (shape {train_cont.shape})")

    print(f"\nLoading raw test predictions from {args.test_raw}...")
    test_raw = torch.load(args.test_raw, map_location="cpu")
    print(f"Aggregating test split (mode: {args.mode})...")
    test_cont = reconstruct_continuous_features(test_raw, mode=args.mode)
    
    test_out_path = os.path.join(args.output_dir, f"od_test_continuous_{args.mode}.pt")
    torch.save(test_cont, test_out_path)
    print(f"Saved aggregated test features to {test_out_path} (shape {test_cont.shape})")

if __name__ == "__main__":
    main()
