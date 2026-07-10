"""
Merge precomputed Grounding DINO raw detection chunks into a single unified file.
"""

import argparse
import os
import torch


def main():
    parser = argparse.ArgumentParser(description="Merge Grounding DINO raw chunks")
    parser.add_argument("--output_dir", type=str, default="preprocessings_dino_raw/",
                        help="Directory where chunk files are saved and merged files will be written")
    parser.add_argument("--num_chunks", type=int, required=True,
                        help="Total number of chunks to merge")
    parser.add_argument("--delete_chunks", action="store_true", default=True,
                        help="Delete chunk files after successful merge")
    parser.add_argument("--no_delete", dest="delete_chunks", action="store_false",
                        help="Do not delete chunk files after merging")
    args = parser.parse_args()

    for split in ["train", "test"]:
        print(f"\n--- Merging {split} split chunks ---")
        merged_outputs = []
        chunks_missing = False

        for chunk_idx in range(args.num_chunks):
            chunk_name = f"od_{split}_raw_chunk_{chunk_idx}_of_{args.num_chunks}.pt"
            chunk_path = os.path.join(args.output_dir, chunk_name)
            
            if not os.path.exists(chunk_path):
                print(f"Error: Chunk file {chunk_path} is missing.")
                chunks_missing = True
                break
                
            chunk_data = torch.load(chunk_path, map_location="cpu")
            assert isinstance(chunk_data, list), f"Expected chunk data to be list, got {type(chunk_data)}"
            merged_outputs.extend(chunk_data)
            print(f"Loaded {chunk_name} (length: {len(chunk_data)})")

        if chunks_missing:
            print(f"Skipping merge for {split} split due to missing chunks.")
            continue

        out_path = os.path.join(args.output_dir, f"od_{split}_raw.pt")
        torch.save(merged_outputs, out_path)
        print(f"Successfully saved merged raw output to {out_path} (length: {len(merged_outputs)})")

        if args.delete_chunks:
            print("Cleaning up chunk files...")
            for chunk_idx in range(args.num_chunks):
                chunk_name = f"od_{split}_raw_chunk_{chunk_idx}_of_{args.num_chunks}.pt"
                chunk_path = os.path.join(args.output_dir, chunk_name)
                try:
                    os.remove(chunk_path)
                except Exception as e:
                    print(f"Warning: Failed to delete {chunk_path}: {e}")


if __name__ == "__main__":
    main()
