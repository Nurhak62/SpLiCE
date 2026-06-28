"""
Generate the 23 COCOLogic rule components or 10 rule probabilities using ProbLog exact reasoning
directly over raw Mask R-CNN detections (treated as independent probabilistic facts).
Saves (N, D) probability tensors in preprocessings_raw/.
"""

import os
import argparse
import torch
import numpy as np
import problog
from problog.program import PrologString
from problog import get_evaluatable
import multiprocessing as mp
from tqdm import tqdm

# Relevant category IDs in standard COCO 91-class schema
RELEVANT_CLASSES = {1, 2, 3, 4, 6, 7, 8, 10, 18, 20, 21, 22, 42, 44, 47, 51, 59, 62, 63}

PROBLOG_RULES_BODY = """
% --- Probabilistic helpers ---
present(C) :- det(C, _).

count_ge(C, 1) :- det(C, _).
count_ge(C, 2) :- det(C, I1), det(C, I2), I1 < I2.
count_ge(C, 3) :- det(C, I1), det(C, I2), det(C, I3), I1 < I2, I2 < I3.
count_ge(C, 4) :- det(C, I1), det(C, I2), det(C, I3), det(C, I4), I1 < I2, I2 < I3, I3 < I4.
count_ge(C, 5) :- det(C, I1), det(C, I2), det(C, I3), det(C, I4), det(C, I5), I1 < I2, I2 < I3, I3 < I4, I4 < I5.

count_exact(C, 1) :- count_ge(C, 1), \\+ count_ge(C, 2).
count_exact(C, 2) :- count_ge(C, 2), \\+ count_ge(C, 3).
count_exact(C, 3) :- count_ge(C, 3), \\+ count_ge(C, 4).
count_exact(C, 4) :- count_ge(C, 4), \\+ count_ge(C, 5).

% --- The 23 Rule Components ---

% Rule 1 – Signal and Ride
r1_p1 :- present(10), present(2).
r1_p2 :- present(10), present(6).
r1_p3 :- present(10), present(7).

% Rule 2 – Double Serving
r2_p1 :- present(44), present(47), \\+ present(59).
r2_p2 :- present(44), \\+ present(47), present(59).
r2_p3 :- \\+ present(44), present(47), present(59).

% Rule 3 – Herd Alone
r3_p1 :- count_ge(21, 2), \\+ present(1).
r3_p2 :- count_ge(22, 2), \\+ present(1).
r3_p3 :- count_ge(20, 2), \\+ present(1).

% Rule 4 – Dog or Car
r4_p1 :- present(18), \\+ present(3).
r4_p2 :- \\+ present(18), present(3).

% Rule 5 – Three of a Kind
r5_p1 :- count_exact(51, 3).
r5_p2 :- count_exact(47, 3).

% Rule 6 – Car Majority
r6_p1 :- count_exact(3, 2), count_exact(8, 1).
r6_p1 :- count_exact(3, 3), count_exact(8, 1).
r6_p1 :- count_exact(3, 3), count_exact(8, 2).
r6_p1 :- count_exact(3, 4), count_exact(8, 1).
r6_p1 :- count_exact(3, 4), count_exact(8, 2).
r6_p1 :- count_exact(3, 4), count_exact(8, 3).
r6_p1 :- count_ge(3, 5), count_exact(8, 1).
r6_p1 :- count_ge(3, 5), count_exact(8, 2).
r6_p1 :- count_ge(3, 5), count_exact(8, 3).
r6_p1 :- count_ge(3, 5), count_exact(8, 4).

% Rule 7 – Empty Seat
r7_p1 :- present(63), \\+ present(1).
r7_p2 :- present(62), \\+ present(1).

% Rule 8 – Single Mode Traffic
r8_p1 :- present(2), \\+ present(4), \\+ present(3), \\+ present(6).
r8_p2 :- \\+ present(2), present(4), \\+ present(3), \\+ present(6).
r8_p3 :- \\+ present(2), \\+ present(4), present(3), \\+ present(6).
r8_p4 :- \\+ present(2), \\+ present(4), \\+ present(3), present(6).

% Rule 9 – Personal Transport
r9_p1 :- present(1), present(2), \\+ present(3).
r9_p2 :- present(1), \\+ present(2), present(3).

% Rule 10 – Surf Trip
r10_p1 :- count_exact(1, 1), count_exact(42, 1).
r10_p1 :- count_exact(1, 2), count_exact(42, 2).
r10_p1 :- count_exact(1, 3), count_exact(42, 3).
r10_p1 :- count_exact(1, 4), count_exact(42, 4).
r10_p1 :- count_ge(1, 5), count_ge(42, 5).
"""

PROBLOG_COMPONENT_QUERIES = """
query(r1_p1).
query(r1_p2).
query(r1_p3).
query(r2_p1).
query(r2_p2).
query(r2_p3).
query(r3_p1).
query(r3_p2).
query(r3_p3).
query(r4_p1).
query(r4_p2).
query(r5_p1).
query(r5_p2).
query(r6_p1).
query(r7_p1).
query(r7_p2).
query(r8_p1).
query(r8_p2).
query(r8_p3).
query(r8_p4).
query(r9_p1).
query(r9_p2).
query(r10_p1).
"""

PROBLOG_RULE_QUERIES = """
r1 :- r1_p1. r1 :- r1_p2. r1 :- r1_p3.
r2 :- r2_p1. r2 :- r2_p2. r2 :- r2_p3.
r3 :- r3_p1. r3 :- r3_p2. r3 :- r3_p3.
r4 :- r4_p1. r4 :- r4_p2.
r5 :- r5_p1. r5 :- r5_p2.
r6 :- r6_p1.
r7 :- r7_p1. r7 :- r7_p2.
r8 :- r8_p1. r8 :- r8_p2. r8 :- r8_p3. r8 :- r8_p4.
r9 :- r9_p1. r9 :- r9_p2.
r10 :- r10_p1.

query(r1). query(r2). query(r3). query(r4). query(r5).
query(r6). query(r7). query(r8). query(r9). query(r10).
"""

PROBLOG_COMPONENT_NAMES = [
    "r1_p1", "r1_p2", "r1_p3",
    "r2_p1", "r2_p2", "r2_p3",
    "r3_p1", "r3_p2", "r3_p3",
    "r4_p1", "r4_p2",
    "r5_p1", "r5_p2",
    "r6_p1",
    "r7_p1", "r7_p2",
    "r8_p1", "r8_p2", "r8_p3", "r8_p4",
    "r9_p1", "r9_p2",
    "r10_p1"
]

PROBLOG_RULE_NAMES = [
    "r1", "r2", "r3", "r4", "r5",
    "r6", "r7", "r8", "r9", "r10"
]

# Global constraints (will be configured in main)
MIN_SCORE = 0.05
MAX_PER_CLASS = 5
PROBLOG_PROGRAM_TEMPLATE = ""
PROBLOG_QUERY_NAMES = []


def process_image(img_raw):
    """Processes a single image raw outputs with sorted confidence filtering and per-class capping."""
    global MIN_SCORE, MAX_PER_CLASS, PROBLOG_PROGRAM_TEMPLATE, PROBLOG_QUERY_NAMES
    scores = img_raw["scores"]
    labels = img_raw["labels"]
    
    # 1. Zip and sort all detections by score descending
    detections = sorted(zip(scores, labels), key=lambda x: x[0].item(), reverse=True)
    
    facts = []
    counts_by_label = {}
    
    for score_tensor, label_tensor in detections:
        score = score_tensor.item()
        cat_id = label_tensor.item()
        
        # 2. Filter out low-confidence background noise
        if score < MIN_SCORE:
            continue
            
        # 3. Cap at max_per_class to prevent combinatorial explosion in query compilation
        if cat_id in RELEVANT_CLASSES:
            current_count = counts_by_label.get(cat_id, 0)
            if current_count < MAX_PER_CLASS:
                counts_by_label[cat_id] = current_count + 1
                det_idx = counts_by_label[cat_id]
                facts.append(f"{score}::det({cat_id}, {det_idx}).")
                
    program_str = "\n".join(facts) + "\n" + PROBLOG_PROGRAM_TEMPLATE
    program = PrologString(program_str)
    
    vector = np.zeros(len(PROBLOG_QUERY_NAMES))
    try:
        results = get_evaluatable().create_from(program).evaluate()
        for idx, name in enumerate(PROBLOG_QUERY_NAMES):
            term = problog.logic.Term(name)
            vector[idx] = results.get(term, 0.0)
    except Exception as e:
        # Fallback to zero if any error occurs
        pass
        
    return vector


def main():
    global MIN_SCORE, MAX_PER_CLASS, PROBLOG_PROGRAM_TEMPLATE, PROBLOG_QUERY_NAMES
    parser = argparse.ArgumentParser(description="Generate rule components or rule probabilities via ProbLog reasoning")
    parser.add_argument("--train_raw", type=str, default="preprocessings_raw/od_train_raw.pt")
    parser.add_argument("--test_raw", type=str, default="preprocessings_raw/od_test_raw.pt")
    parser.add_argument("--output_dir", type=str, default="preprocessings_raw/")
    parser.add_argument("--min_score", type=float, default=0.05, 
                        help="Minimum score threshold to consider a detection (default 0.05)")
    parser.add_argument("--max_per_class", type=int, default=5, 
                        help="Maximum number of top-confidence detections to retain per class (default 5)")
    parser.add_argument("--query_type", type=str, choices=["components", "rules"], default="components",
                        help="Whether to query components (23 dimensions) or rules (10 dimensions) (default 'components')")
    parser.add_argument("--num_samples", type=int, default=None, 
                        help="Only process the first N samples (useful for check/validation)")
    parser.add_argument("--num_workers", type=int, default=None, 
                        help="Number of workers for multiprocessing (default: CPU count)")
    args = parser.parse_args()

    MIN_SCORE = args.min_score
    MAX_PER_CLASS = args.max_per_class
    
    # Configure template and query names based on argument
    if args.query_type == "components":
        PROBLOG_PROGRAM_TEMPLATE = PROBLOG_RULES_BODY + "\n" + PROBLOG_COMPONENT_QUERIES
        PROBLOG_QUERY_NAMES = PROBLOG_COMPONENT_NAMES
        output_file_pattern = "od_{split}_problog_components{suffix}.pt"
    else:
        PROBLOG_PROGRAM_TEMPLATE = PROBLOG_RULES_BODY + "\n" + PROBLOG_RULE_QUERIES
        PROBLOG_QUERY_NAMES = PROBLOG_RULE_NAMES
        output_file_pattern = "od_{split}_problog_rules{suffix}.pt"

    num_workers = args.num_workers or min(mp.cpu_count(), 16)
    print(f"Using {num_workers} parallel workers for ProbLog inference.")
    print(f"Query Type: {args.query_type} | min_score: {MIN_SCORE} | max_per_class: {MAX_PER_CLASS}")

    # Make output directory
    os.makedirs(args.output_dir, exist_ok=True)

    for split_name, raw_path in [("train", args.train_raw), ("test", args.test_raw)]:
        if not os.path.exists(raw_path):
            print(f"Warning: Raw predictions path {raw_path} does not exist. Skipping split {split_name}.")
            continue
            
        print(f"\n--- Processing {split_name} split ---")
        print(f"Loading raw predictions from {raw_path}...")
        raw_data = torch.load(raw_path, map_location="cpu")
        
        if args.num_samples is not None:
            raw_data = raw_data[:args.num_samples]
            print(f"Subsampled to first {args.num_samples} images for check/validation.")
            
        N = len(raw_data)
        
        # Parallel execution using mp.Pool
        print("Running ProbLog inference...")
        results = []
        with mp.Pool(processes=num_workers) as pool:
            for result in pool.imap(process_image, raw_data):
                results.append(result)
                
        features = torch.tensor(np.array(results), dtype=torch.float32)
        
        suffix = "_sample" if args.num_samples is not None else ""
        out_filename = output_file_pattern.format(split=split_name, suffix=suffix)
        out_path = os.path.join(args.output_dir, out_filename)
        torch.save(features, out_path)
        print(f"Saved ProbLog {args.query_type} tensor to {out_path} (shape {features.shape})")

        # Print check/validation stats
        if args.num_samples is not None:
            print("\nVerification Stats (First Image):")
            first_img_probs = features[0].numpy()
            for idx, name in enumerate(PROBLOG_QUERY_NAMES):
                print(f"  {name}: {first_img_probs[idx]:.4f}")


if __name__ == "__main__":
    main()
