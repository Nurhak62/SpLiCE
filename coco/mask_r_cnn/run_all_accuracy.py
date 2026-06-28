#!/usr/bin/env python3
import os
import subprocess

def main():
    threshold_dirs = [
        "preprocessings",
        "preprocessings_0.3",
        "preprocessings_0.4",
        "preprocessings_0.5",
        "preprocessings_0.6",
        "preprocessings_0.7",
        "preprocessings_0.8"
    ]
    results_file = "/workspaces/SpLiCE/coco/mask_r_cnn/results_accuracy_components_16.md"
    cwd = "/workspaces/SpLiCE/coco/mask_r_cnn"

    with open(results_file, "w") as f:
        f.write("# Mask-R-CNN Logic Rule Component Accuracy Results Across Thresholds\n\n")
        f.write("This file contains the component-level accuracy results for all preprocessing directories.\n\n")

    for thresh_dir in threshold_dirs:
        cmd = [
            "python", "accuracy_component.py",
            "--preprocessing_dir", thresh_dir
        ]
        print(f"Running: {' '.join(cmd)} ...")
        
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
        if res.returncode != 0:
            print(f"Error running {' '.join(cmd)}:\n{res.stderr}")
            continue

        stdout = res.stdout
        with open(results_file, "a") as f:
            f.write(f"## Preprocessing Directory: {thresh_dir}\n\n")
            f.write("```\n")
            f.write(stdout.strip())
            f.write("\n```\n\n")
            f.write("---\n\n")
        print(f"Finished: {thresh_dir}")

    print(f"All accuracy runs completed. Results written to {results_file}")

if __name__ == "__main__":
    main()
