"""
Multi-GPU Parallel Training & Execution Orchestrator.

Runs a suite of high-impact Object Detection Presence & Count Probing experiments concurrently
across multiple GPUs (cuda:0, cuda:1, cuda:2, cuda:3) using Python ProcessPoolExecutor.
Isolates process outputs to per-GPU log files via TeeLogger and executes automated re-evaluation.
"""

import os
import sys
import json
import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

class TeeLogger:
    """Tee logger to write output simultaneously to stdout and a per-GPU log file."""
    def __init__(self, log_filepath):
        os.makedirs(os.path.dirname(log_filepath), exist_ok=True)
        self.file = open(log_filepath, "w")
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.stdout.flush()
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def run_single_experiment(gpu_id, config, epochs, patience, save_dir, base_dir):
    """Executes a single probing training experiment on a specified GPU."""
    cmd = [
        sys.executable, "-u",
        os.path.join(base_dir, config["script"]),
        "--detector", config["detector"],
        "--arch", config["arch"],
        "--epochs", str(epochs),
        "--patience", str(patience),
        "--save-dir", save_dir,
    ]
    
    if "formulation" in config:
        cmd.extend(["--loss-formulation", config["formulation"]])
    if config.get("use_focal_loss"):
        cmd.append("--use-focal-loss")
    if config.get("use_pos_weight"):
        cmd.append("--use-pos-weight")

    # Pass CUDA device via environment variable
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id.replace("cuda:", "")
    
    print(f"[{gpu_id}] Starting command: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(res.stdout, flush=True)
    if res.returncode != 0:
        print(f"[{gpu_id}] Command failed with exit code {res.returncode}", flush=True)


def gpu_worker(gpu_id, task_queue, epochs, patience, save_dir, log_dir, base_dir):
    """Worker process assigned to a specific GPU queue."""
    log_file = os.path.join(log_dir, f"{gpu_id.replace(':', '_')}.log")
    sys.stdout = TeeLogger(log_file)
    sys.stderr = sys.stdout
    
    print(f"🚀 Worker {gpu_id} started. Tasks assigned: {len(task_queue)}")
    for config in task_queue:
        run_single_experiment(gpu_id, config, epochs, patience, save_dir, base_dir)
        
    print(f"🎉 Worker {gpu_id} completed all tasks.")
    return gpu_id


def main():
    parser = argparse.ArgumentParser(description="Multi-GPU Parallel Training Orchestrator")
    parser.add_argument("--gpus", nargs="+", default=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
                        help="List of GPU devices to use")
    parser.add_argument("--detector", type=str, default="all",
                        help="Detector backend to probe ('rf_detr', 'maskrcnn', 'dino', 'owl', or 'all')")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum epochs per training run")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--save-dir", type=str, default="checkpoints_parallel", help="Directory for saved checkpoints")
    parser.add_argument("--log-dir", type=str, default="logs_parallel", help="Directory for worker log files")
    parser.add_argument("--summary-path", type=str, default="probing_parallel_results.json", help="Summary report path")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    if args.detector == "all":
        detectors = ["rf_detr", "maskrcnn", "dino", "owl"]
    elif args.detector == "both":
        detectors = ["rf_detr", "maskrcnn"]
    else:
        detectors = [args.detector]

    # Build flagship MLP experiment suite across selected detectors
    all_configs = []
    for det in detectors:
        # Presence Task Runs
        all_configs.append({"script": "train_obj_presence.py", "detector": det, "arch": "mlp", "use_focal_loss": True})
        all_configs.append({"script": "train_obj_presence.py", "detector": det, "arch": "mlp", "use_pos_weight": True})
        
        # Count Task Runs (with Focal Loss)
        all_configs.append({"script": "train.py", "detector": det, "arch": "mlp", "formulation": "corn", "use_focal_loss": True})
        all_configs.append({"script": "train.py", "detector": det, "arch": "mlp", "formulation": "classification", "use_focal_loss": True})

    print(f"\n==================================================================")
    print(f"🎯 Launching {len(all_configs)} Experiments across {len(args.gpus)} GPUs: {args.gpus}")
    print(f"==================================================================\n")

    # Distribute configs across GPUs round-robin
    gpu_queues = {gpu: [] for gpu in args.gpus}
    for idx, config in enumerate(all_configs):
        assigned_gpu = args.gpus[idx % len(args.gpus)]
        gpu_queues[assigned_gpu].append(config)

    # Launch parallel process pool
    with ProcessPoolExecutor(max_workers=len(args.gpus)) as executor:
        futures = [
            executor.submit(
                gpu_worker, gpu, gpu_queues[gpu],
                args.epochs, args.patience, args.save_dir, args.log_dir, base_dir
            )
            for gpu in args.gpus if len(gpu_queues[gpu]) > 0
        ]
        for future in as_completed(futures):
            finished_gpu = future.result()
            print(f"✅ GPU {finished_gpu} finished execution.", flush=True)

    print("\n--- Running Automated Post-Training Re-Evaluation ---")
    reeval_script = os.path.join(base_dir, "reeval.py")
    subprocess.run([
        sys.executable, reeval_script,
        "--models-dir", args.save_dir,
        "--detector", detectors[0],
        "--summary-path", args.summary_path,
        "--device", args.gpus[0]
    ])
    print(f"\n✨ Benchmark complete! Summary saved to {args.summary_path}")


if __name__ == "__main__":
    main()
