"""
Automated downstream pipeline and evaluation sweeps for Grounding DINO CBMs.
Reconstructs counts, aggregates continuous features, runs ProbLog components/rules,
trains MLP predictor, runs all CBM variations, and compiles a comparison report.
"""

import os
import re
import subprocess
import sys
import torch
import numpy as np

from generate_detector_raw import reconstruct_counts

def run_cmd(cmd, desc):
    print(f"\n>>> Running: {desc} ...")
    print(f"Command: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd="/workspaces/SpLiCE/coco/mask_r_cnn")
    if res.returncode != 0:
        print(f"[-] Error running command:\n{res.stderr}")
        sys.exit(1)
    return res.stdout


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run downstream CBM evaluation pipeline")
    parser.add_argument("--output_dir", type=str, default="preprocessings_dino_raw",
                        help="Input/output directory containing raw detections")
    parser.add_argument("--artifacts_dir", type=str, default="artifacts_dino",
                        help="Directory to save evaluation reports and plots")
    parser.add_argument("--encoder_name", type=str, default="Grounding DINO",
                        help="Name of the encoder to print in the comparison table")
    args = parser.parse_args()

    output_dir = args.output_dir
    artifacts_dir = args.artifacts_dir
    encoder_name = args.encoder_name
    os.makedirs(artifacts_dir, exist_ok=True)

    raw_train_path = os.path.join(output_dir, "od_train_raw.pt")
    raw_test_path = os.path.join(output_dir, "od_test_raw.pt")

    if not os.path.exists(raw_train_path) or not os.path.exists(raw_test_path):
        print(f"Error: Raw Grounding DINO files not found in {output_dir}.")
        print("Please run run_dino_extraction_parallel.py first.")
        sys.exit(1)

    print("=============================================================")
    print("STEP 1: Reconstructing category counts for thresholds 0.5 and 0.6")
    print("=============================================================")
    raw_train = torch.load(raw_train_path, map_location="cpu")
    raw_test = torch.load(raw_test_path, map_location="cpu")

    for thresh in [0.5, 0.6]:
        print(f"Reconstructing counts for threshold {thresh}...")
        train_counts = reconstruct_counts(raw_train, threshold=thresh)
        test_counts = reconstruct_counts(raw_test, threshold=thresh)
        
        train_out = os.path.join(output_dir, f"od_train_counts_{thresh}.pt")
        test_out = os.path.join(output_dir, f"od_test_counts_{thresh}.pt")
        
        torch.save(train_counts, train_out)
        torch.save(test_counts, test_out)
        print(f"Saved: {train_out} and {test_out}")

    print("\n=============================================================")
    print("STEP 2: Aggregating continuous scores ('sum' aggregation)")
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
    print("STEP 3: Generating ProbLog Components (23-dim) and Rules (10-dim)")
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
    print("STEP 4: Optimizing category thresholds dynamically (F1-binary optimal)")
    print("=============================================================")
    cmd_thresh = [
        sys.executable, "determine_dynamic_thresholds.py",
        "--train_raw", raw_train_path,
        "--test_raw", raw_test_path,
        "--metric", "f1_binary",
        "--output_dir", output_dir,
        "--artifacts_dir", artifacts_dir
    ]
    run_cmd(cmd_thresh, "Dynamic F1-Binary Threshold Optimization")

    print("\n=============================================================")
    print("STEP 5: Training MLP Component Predictor")
    print("=============================================================")
    cmd_mlp_train = [
        sys.executable, "train_mlp_components.py",
        "--train_counts", os.path.join(output_dir, "od_train_continuous_sum.pt"),
        "--test_counts", os.path.join(output_dir, "od_test_continuous_sum.pt"),
        "--save_path", os.path.join(output_dir, "mlp_components.pth"),
        "--epochs", "80"
    ]
    run_cmd(cmd_mlp_train, "MLP Component Predictor Training")

    print("\n=============================================================")
    print("STEP 6: Running Downstream Classifier Sweeps")
    print("=============================================================")

    # Define the 10 configurations to evaluate
    configurations = [
        {
            "name": "DINO (Global Thresh=0.5)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(output_dir, "od_train_counts_0.5.pt"),
                "--test_counts", os.path.join(output_dir, "od_test_counts_0.5.pt"),
                "--model_type", "linear", "--epochs", "50"
            ]
        },
        {
            "name": "DINO (Global Thresh=0.6)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(output_dir, "od_train_counts_0.6.pt"),
                "--test_counts", os.path.join(output_dir, "od_test_counts_0.6.pt"),
                "--model_type", "linear", "--epochs", "50"
            ]
        },
        {
            "name": "DINO + Components (Thresh=0.5)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(output_dir, "od_train_counts_0.5.pt"),
                "--test_counts", os.path.join(output_dir, "od_test_counts_0.5.pt"),
                "--model_type", "linear", "--use_rule_components", "--epochs", "50"
            ]
        },
        {
            "name": "DINO + Components (Thresh=0.6)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(output_dir, "od_train_counts_0.6.pt"),
                "--test_counts", os.path.join(output_dir, "od_test_counts_0.6.pt"),
                "--model_type", "linear", "--use_rule_components", "--epochs", "50"
            ]
        },
        {
            "name": "Dynamic Thresholds (F1-opt)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(output_dir, "od_train_optimized_f1_binary_category_counts.pt"),
                "--test_counts", os.path.join(output_dir, "od_test_optimized_f1_binary_category_counts.pt"),
                "--model_type", "linear", "--epochs", "50"
            ]
        },
        {
            "name": "Dynamic Thresholds + Components (F1)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(output_dir, "od_train_optimized_f1_binary_category_counts.pt"),
                "--test_counts", os.path.join(output_dir, "od_test_optimized_f1_binary_category_counts.pt"),
                "--model_type", "linear", "--use_rule_components", "--epochs", "50"
            ]
        },
        {
            "name": "MLP Component Prediction",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(output_dir, "od_train_continuous_sum.pt"),
                "--test_counts", os.path.join(output_dir, "od_test_continuous_sum.pt"),
                "--mlp_components_path", os.path.join(output_dir, "mlp_components.pth"),
                "--model_type", "linear", "--epochs", "100", "--patience", "10"
            ]
        },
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

    summary_results = []

    for config in configurations:
        name = config["name"]
        cmd = config["cmd"]
        
        stdout = run_cmd(cmd, name)
        
        # Regex search for the target metric strings
        f1_match = re.search(r"Final Test\s+F1-Score:\s+([\d.]+)%", stdout)
        gmean_match = re.search(r"Final Test Geometric Mean Balanced Accuracy:\s+([\d.]+)%", stdout)
        hard_neg_match = re.search(r"Final Test Mean Hard Negatives Accuracy:\s+([\d.]+)%", stdout)
        comp_match = re.search(r"Final Test Mean Rule Components Accuracy:\s+([\d.]+)%", stdout)
        
        f1_val = f1_match.group(1) + "%" if f1_match else "N/A"
        gmean_val = gmean_match.group(1) + "%" if gmean_match else "N/A"
        hard_neg_val = hard_neg_match.group(1) + "%" if hard_neg_match else "N/A"
        comp_val = comp_match.group(1) + "%" if comp_match else "N/A"
        
        # In direct symbolic solver, the F1 has slightly different spaces sometimes
        if f1_val == "N/A":
            f1_alt = re.search(r"Final Test\s+F1-Score:\s+([\d.]+)%", stdout)
            if f1_alt:
                f1_val = f1_alt.group(1) + "%"
        
        summary_results.append({
            "name": name,
            "f1": f1_val,
            "gmean": gmean_val,
            "hard_neg": hard_neg_val,
            "comp": comp_val
        })
        print(f"[+] Completed {name} | F1: {f1_val} | G-Mean: {gmean_val} | HNA: {hard_neg_val}")

    print("\n=============================================================")
    print("STEP 7: Generating Markdown Report")
    print("=============================================================")

    # Mask R-CNN baseline values for direct comparison
    baselines = {
        "DINO (Global Thresh=0.5)": {"f1": "50.88%", "gmean": "89.10%", "hn": "43.41%", "comp": "89.00%"},
        "DINO (Global Thresh=0.6)": {"f1": "51.73%", "gmean": "89.06%", "hn": "44.61%", "comp": "88.88%"},
        "DINO + Components (Thresh=0.5)": {"f1": "59.60%", "gmean": "91.58%", "hn": "55.85%", "comp": "90.44%"},
        "DINO + Components (Thresh=0.6)": {"f1": "59.63%", "gmean": "90.72%", "hn": "60.63%", "comp": "88.40%"},
        "Dynamic Thresholds (F1-opt)": {"f1": "51.61%", "gmean": "88.83%", "hn": "42.82%", "comp": "88.23%"},
        "Dynamic Thresholds + Components (F1)": {"f1": "59.42%", "gmean": "89.71%", "hn": "58.69%", "comp": "86.28%"},
        "MLP Component Prediction": {"f1": "58.81%", "gmean": "92.57%", "hn": "45.91%", "comp": "93.75%"},
        "ProbLog Reasoning (Concatenated)": {"f1": "61.48%", "gmean": "92.15%", "hn": "60.71%", "comp": "90.95%"},
        "ProbLog Reasoning (Only Components)": {"f1": "64.87%", "gmean": "91.10%", "hn": "74.49%", "comp": "87.78%"},
        "Direct Symbolic ProbLog Predictor": {"f1": "67.15%", "gmean": "83.46%", "hn": "90.54%", "comp": "69.80%"},
    }

    report_path = os.path.join(artifacts_dir, "summary_dino.md")
    
    with open(report_path, "w") as f:
        f.write("# Grounding DINO CBM Evaluation Report & Comparison\n\n")
        f.write("This report compiles downstream CBM and Symbolic Predictor results utilizing concepts extracted by the zero-shot transformer **Grounding DINO** (IDEA-Research/grounding-dino-base). ")
        f.write("For verification, the results are compared directly against the torchvision **Mask R-CNN** (ResNet-50) baseline.\n\n")
        
        f.write("## 1. Downstream Performance Comparison Table\n\n")
        f.write("| Downstream Config | Concept Encoder | Input Dim | Test F1-Score | G-Mean Balanced Acc | Mean Hard Neg Acc (HNA) | Mean Rule Components Acc |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |\n")
        
        for res in summary_results:
            name = res["name"]
            # Map name to dimension
            dim = "80"
            if "Concat" in name or "Components" in name:
                dim = "103"
            elif "Only Components" in name:
                dim = "23"
            elif "Direct Symbolic" in name:
                dim = "-"
                
            # Write DINO row
            f.write(f"| **{name}** | {encoder_name} | {dim} | {res['f1']} | {res['gmean']} | {res['hard_neg']} | {res['comp']} |\n")
            
            # Write Mask R-CNN baseline row
            base = baselines.get(name, {"f1": "N/A", "gmean": "N/A", "hn": "N/A", "comp": "N/A"})
            f.write(f"| | Mask R-CNN (Base) | {dim} | {base['f1']} | {base['gmean']} | {base['hn']} | {base['comp']} |\n")
            f.write("| --- | --- | --- | --- | --- | --- | --- |\n")
            
        f.write("\n\n## 2. Key Findings & Discussion\n\n")
        f.write("### Impact of Open-Vocabulary Representation\n")
        f.write("Grounding DINO benefits from zero-shot open-vocabulary training, allowing it to leverage richer semantic representations. ")
        f.write("Evaluate the performance delta above to see if better concept calibration translates to improved downstream accuracies, ")
        f.write("especially under pure symbolic logic reasoning where concept noise is not masked by soft neural weight shortcuts.\n\n")
        
    print(f"\n=============================================================")
    print(f"[SUCCESS] Evaluation sweep complete! Summary written to {report_path}")
    print("=============================================================")


if __name__ == "__main__":
    main()
