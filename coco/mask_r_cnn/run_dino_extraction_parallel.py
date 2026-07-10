"""
Run Grounding DINO extraction in parallel across multiple GPUs.
Splits the dataset into chunks, processes them in parallel, and merges them.
"""

import argparse
import os
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description="Parallel Grounding DINO extraction runner")
    parser.add_argument("--num_gpus", type=int, default=4,
                        help="Number of GPUs to run parallel processes on (default: 4)")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size per process (default: 8)")
    parser.add_argument("--model_id", type=str, default="IDEA-Research/grounding-dino-base",
                        help="DINO model checkpoint (default: IDEA-Research/grounding-dino-base)")
    args = parser.parse_args()

    os.makedirs("preprocessings_dino_raw", exist_ok=True)

    print(f"============================================================")
    print(f"Starting Parallel Grounding DINO Extraction")
    print(f"GPUs: {args.num_gpus} (cuda:0 to cuda:{args.num_gpus - 1})")
    print(f"Batch Size: {args.batch_size} per GPU")
    print(f"Model ID: {args.model_id}")
    print(f"============================================================")

    processes = []
    log_files = []

    for gpu_idx in range(args.num_gpus):
        device = f"cuda:{gpu_idx}"
        log_path = f"preprocessings_dino_raw/chunk_{gpu_idx}.log"
        
        cmd = [
            sys.executable,
            "generate_detector_raw_dino.py",
            "--num_chunks", str(args.num_gpus),
            "--chunk_idx", str(gpu_idx),
            "--device", device,
            "--batch_size", str(args.batch_size),
            "--model_id", args.model_id
        ]
        
        print(f"Launching chunk {gpu_idx + 1}/{args.num_gpus} on {device} (logging to {log_path})...")
        f = open(log_path, "w")
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        processes.append((p, log_path))
        log_files.append(f)

    # Monitor processes
    print("\nAll processes launched. Monitoring progress...")
    start_time = time.time()
    
    while True:
        alive_count = 0
        for p, _ in processes:
            if p.poll() is None:
                alive_count += 1
                
        if alive_count == 0:
            break
            
        elapsed = time.time() - start_time
        print(f"[{elapsed:.1f}s elapsed] {alive_count}/{args.num_gpus} processes still running... (checking in 30 seconds)")
        time.sleep(30)

    # Close file handles
    for f in log_files:
        f.close()

    print("\nAll chunk processes finished. Checking status...")
    failures = 0
    for idx, (p, log_path) in enumerate(processes):
        code = p.returncode
        if code != 0:
            print(f"[-] Chunk {idx} on cuda:{idx} failed with exit code {code}. Check log: {log_path}")
            failures += 1
        else:
            print(f"[+] Chunk {idx} on cuda:{idx} completed successfully.")

    if failures > 0:
        print("\nError: Extraction failed because some chunks did not finish successfully.")
        sys.exit(1)

    print("\nAll processes completed successfully! Merging chunks...")
    
    merge_cmd = [
        sys.executable,
        "merge_dino_chunks.py",
        "--num_chunks", str(args.num_gpus)
    ]
    res = subprocess.run(merge_cmd)
    
    if res.returncode == 0:
        total_time = time.time() - start_time
        print(f"\n============================================================")
        print(f"[SUCCESS] Parallel Grounding DINO extraction & merge completed!")
        print(f"Total time taken: {total_time/60:.2f} minutes")
        print(f"============================================================")
    else:
        print("\n[-] Error: Failed to merge chunk files.")
        sys.exit(1)


if __name__ == "__main__":
    main()
