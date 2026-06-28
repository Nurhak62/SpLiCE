#!/usr/bin/env python3
import os
import subprocess

def main():
    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    results_file = "/workspaces/SpLiCE/coco/mask_r_cnn/results.md"
    cwd = "/workspaces/SpLiCE/coco/mask_r_cnn"

    with open(results_file, "w") as f:
        f.write("# Mask-R-CNN CBM Predictor Results Across Thresholds\n\n")
        f.write("This file contains the detailed evaluation report for all configurations across thresholds 0.2 to 0.8 (100 epochs each).\n\n")

    for thresh in thresholds:
        if thresh == 0.2:
            train_counts = "preprocessings/od_train_category_counts.pt"
            test_counts = "preprocessings/od_test_category_counts.pt"
        else:
            train_counts = f"preprocessings_{thresh}/od_train_category_counts.pt"
            test_counts = f"preprocessings_{thresh}/od_test_category_counts.pt"

        for use_rc in [False, True]:
            cmd = [
                "python", "simple_cbm.py",
                "--train_counts", train_counts,
                "--test_counts", test_counts,
                "--model_type", "mlp",
                "--epochs", "100"
            ]
            if use_rc:
                cmd.append("--use_rule_components")

            print(f"Running: {' '.join(cmd)} ...")
            
            res = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
            if res.returncode != 0:
                print(f"Error running {' '.join(cmd)}:\n{res.stderr}")
                continue

            stdout = res.stdout
            report_start = stdout.find("FINAL DETAILED EVALUATION REPORT")
            if report_start != -1:
                report = stdout[report_start:]
                with open(results_file, "a") as f:
                    f.write(f"## Threshold: {thresh} | Use Rule Components: {use_rc}\n\n")
                    f.write("```\n")
                    f.write(report.strip())
                    f.write("\n```\n\n")
                    f.write("---\n\n")
                print(f"Finished Threshold: {thresh} | Use Rule Components: {use_rc}")
            else:
                print(f"Warning: Could not find report header in output of threshold {thresh} (Use Rule Comps: {use_rc})")

    print(f"All runs completed. Results written to {results_file}")

if __name__ == "__main__":
    main()
