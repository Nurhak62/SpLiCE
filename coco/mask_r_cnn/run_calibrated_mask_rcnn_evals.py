"""
Automated ProbLog-based evaluations for Calibrated Mask R-CNN.
Runs continuous aggregation, ProbLog component/rule generation, CBM training,
and symbolic predictor evaluation.
"""

import os
import re
import subprocess
import sys

def run_cmd(cmd, desc):
    print(f"\n>>> Running: {desc} ...")
    print(f"Command: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd="/workspaces/SpLiCE/coco/mask_r_cnn")
    if res.returncode != 0:
        print(f"[-] Error running command:\n{res.stderr}")
        sys.exit(1)
    return res.stdout


def main():
    output_dir = "preprocessings_mask_rcnn_calibrated"
    raw_train_path = os.path.join(output_dir, "od_train_raw.pt")
    raw_test_path = os.path.join(output_dir, "od_test_raw.pt")

    if not os.path.exists(raw_train_path) or not os.path.exists(raw_test_path):
        print(f"Error: Calibrated Mask R-CNN files not found in {output_dir}.")
        sys.exit(1)

    print("=============================================================")
    print("STEP 1: Aggregating continuous scores ('sum' aggregation)")
    print("=============================================================")
    cmd_agg = [
        sys.executable, "aggregate_continuous.py",
        "--train_raw", raw_train_path,
        "--test_raw", raw_test_path,
        "--output_dir", output_dir,
        "--mode", "sum"
    ]
    run_cmd(cmd_agg, "Continuous Score Sum Aggregation")

    print("\n=============================================================")
    print("STEP 2: Generating ProbLog Components (23-dim) and Rules (10-dim)")
    print("=============================================================")
    # Components
    cmd_prob_comp = [
        sys.executable, "problog/generate_problog_components.py",
        "--train_raw", raw_train_path,
        "--test_raw", raw_test_path,
        "--output_dir", output_dir,
        "--query_type", "components"
    ]
    run_cmd(cmd_prob_comp, "ProbLog 23-dim Components Generation")

    # Rules
    cmd_prob_rules = [
        sys.executable, "problog/generate_problog_components.py",
        "--train_raw", raw_train_path,
        "--test_raw", raw_test_path,
        "--output_dir", output_dir,
        "--query_type", "rules"
    ]
    run_cmd(cmd_prob_rules, "ProbLog 10-dim Rules Generation")

    print("\n=============================================================")
    print("STEP 3: Running Downstream ProbLog-based Classifier Sweeps")
    print("=============================================================")

    configurations = [
        {
            "name": "ProbLog Reasoning (Concatenated)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(output_dir, "od_train_continuous_sum.pt"),
                "--test_counts", os.path.join(output_dir, "od_test_continuous_sum.pt"),
                "--train_problog_components", os.path.join(output_dir, "od_train_problog_components.pt"),
                "--test_problog_components", os.path.join(output_dir, "od_test_problog_components.pt"),
                "--model_type", "linear", "--epochs", "100", "--patience", "10"
            ]
        },
        {
            "name": "ProbLog Reasoning (Only Components)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(output_dir, "od_train_continuous_sum.pt"),
                "--test_counts", os.path.join(output_dir, "od_test_continuous_sum.pt"),
                "--train_problog_components", os.path.join(output_dir, "od_train_problog_components.pt"),
                "--test_problog_components", os.path.join(output_dir, "od_test_problog_components.pt"),
                "--model_type", "linear", "--epochs", "100", "--patience", "10", "--only_components"
            ]
        },
        {
            "name": "Direct Symbolic ProbLog Predictor",
            "cmd": [
                sys.executable, "problog/evaluate_problog_rules.py",
                "--rules_path", os.path.join(output_dir, "od_test_problog_rules.pt"),
                "--find_best_threshold"
            ]
        }
    ]

    print("\n=============================================================")
    print("RESULTS REPORT FOR CALIBRATED MASK R-CNN")
    print("=============================================================")
    for config in configurations:
        name = config["name"]
        cmd = config["cmd"]
        
        stdout = run_cmd(cmd, name)
        
        f1_match = re.search(r"Final Test\s+F1-Score:\s+([\d.]+)%", stdout)
        gmean_match = re.search(r"Final Test Geometric Mean Balanced Accuracy:\s+([\d.]+)%", stdout)
        hard_neg_match = re.search(r"Final Test Mean Hard Negatives Accuracy:\s+([\d.]+)%", stdout)
        comp_match = re.search(r"Final Test Mean Rule Components Accuracy:\s+([\d.]+)%", stdout)
        
        f1_val = f1_match.group(1) + "%" if f1_match else "N/A"
        gmean_val = gmean_match.group(1) + "%" if gmean_match else "N/A"
        hard_neg_val = hard_neg_match.group(1) + "%" if hard_neg_match else "N/A"
        comp_val = comp_match.group(1) + "%" if comp_match else "N/A"
        
        print(f"[{name}]")
        print(f"  F1-Score: {f1_val}")
        print(f"  G-Mean Balanced Acc: {gmean_val}")
        print(f"  Mean Hard Negatives Acc (HNA): {hard_neg_val}")
        print(f"  Mean Rule Components Acc: {comp_val}")
        print("-" * 50)


if __name__ == "__main__":
    main()
