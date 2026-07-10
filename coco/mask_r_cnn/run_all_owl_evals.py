"""
Automated calibration, sweeps, and metric extraction for OWLv2.
"""

import subprocess
import sys
import re
import os

def run_cmd(cmd, desc):
    print(f"\n>>> Running: {desc} ...")
    print(f"Command: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd="/workspaces/SpLiCE/coco/mask_r_cnn")
    if res.returncode != 0:
        print(f"[-] Error running command:\n{res.stderr}")
        sys.exit(1)
    return res.stdout


def run_and_parse_metrics(cmd, name):
    res = subprocess.run(cmd, capture_output=True, text=True, cwd="/workspaces/SpLiCE/coco/mask_r_cnn")
    if res.returncode != 0:
        print(f"Error running {name}:\n{res.stderr}")
        return {}
    
    stdout = res.stdout
    
    # Parse macro metrics from simple_cbm stdout
    f1_match = re.search(r"Final Test\s+F1-Score:\s+([\d.]+)%", stdout)
    gmean_match = re.search(r"Final Test Geometric Mean Balanced Accuracy:\s+([\d.]+)%", stdout)
    hard_neg_match = re.search(r"Final Test Mean Hard Negatives Accuracy:\s+([\d.]+)%", stdout)
    comp_match = re.search(r"Final Test Mean Rule Components Accuracy:\s+([\d.]+)%", stdout)
    
    f1_val = f1_match.group(1) + "%" if f1_match else "N/A"
    gmean_val = gmean_match.group(1) + "%" if gmean_match else "N/A"
    hard_neg_val = hard_neg_match.group(1) + "%" if hard_neg_match else "N/A"
    comp_val = comp_match.group(1) + "%" if comp_match else "N/A"
    
    # Parse individual rules to compute macro prec/rec
    lines = stdout.split("\n")
    precs = []
    recs = []
    
    for line in lines:
        if any(f"R{i}:" in line for i in range(1, 11)) or any(f"Rule {i}" in line for i in range(1, 11)):
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 6:
                try:
                    prec_val = float(parts[3].replace("%", ""))
                    rec_val = float(parts[4].replace("%", ""))
                    precs.append(prec_val)
                    recs.append(rec_val)
                except ValueError:
                    pass
                    
    macro_prec = f"{sum(precs) / len(precs):.2f}%" if len(precs) > 0 else "N/A"
    macro_rec = f"{sum(recs) / len(recs):.2f}%" if len(recs) > 0 else "N/A"
    
    return {
        "f1": f1_val,
        "gmean": gmean_val,
        "hard_neg": hard_neg_val,
        "comp": comp_val,
        "prec": macro_prec,
        "rec": macro_rec
    }


def main():
    owl_raw_dir = "preprocessings_owl_raw"
    owl_cal_dir = "preprocessings_owl_calibrated"
    
    # Step 1: Calibrate OWLv2 scores
    cmd_cal = [
        sys.executable, "calibrate_dino_scores.py",
        "--train_raw", os.path.join(owl_raw_dir, "od_train_raw.pt"),
        "--test_raw", os.path.join(owl_raw_dir, "od_test_raw.pt"),
        "--output_dir", owl_cal_dir
    ]
    run_cmd(cmd_cal, "OWLv2 Score Calibration (Platt Scaling)")

    # Step 2: Run all downstream sweeps for OWLv2 (Raw)
    cmd_raw_sweeps = [
        sys.executable, "run_all_dino_downstream.py",
        "--output_dir", owl_raw_dir,
        "--artifacts_dir", "artifacts_owl",
        "--encoder_name", "OWLv2 (Raw)"
    ]
    run_cmd(cmd_raw_sweeps, "Downstream Sweeps for OWLv2 (Raw)")

    # Step 3: Run all downstream sweeps for OWLv2 (Calibrated)
    cmd_cal_sweeps = [
        sys.executable, "run_all_dino_downstream.py",
        "--output_dir", owl_cal_dir,
        "--artifacts_dir", "artifacts_owl_calibrated",
        "--encoder_name", "OWLv2 (Calibrated)"
    ]
    run_cmd(cmd_cal_sweeps, "Downstream Sweeps for OWLv2 (Calibrated)")

    # Step 4: Extract complete Precision and Recall for both Raw and Calibrated
    print("\n=============================================================")
    print("STEP 4: Extracting complete detailed metrics for OWLv2")
    print("=============================================================")

    # We define configurations
    configs = [
        ("Global Thresh=0.5", "simple_cbm.py", ["--model_type", "linear", "--epochs", "50"]),
        ("Global Thresh=0.6", "simple_cbm.py", ["--model_type", "linear", "--epochs", "50"]),
        ("Fixed Thresh + Components (0.5)", "simple_cbm.py", ["--model_type", "linear", "--use_rule_components", "--epochs", "50"]),
        ("Fixed Thresh + Components (0.6)", "simple_cbm.py", ["--model_type", "linear", "--use_rule_components", "--epochs", "50"]),
        ("Dynamic Thresholds (F1-opt)", "simple_cbm.py", ["--model_type", "linear", "--epochs", "50"]),
        ("Dynamic Thresholds + Components (F1)", "simple_cbm.py", ["--model_type", "linear", "--use_rule_components", "--epochs", "50"]),
        ("MLP Component Prediction", "simple_cbm.py", ["--model_type", "linear", "--epochs", "100", "--patience", "10"]),
        ("ProbLog Reasoning (Concatenated)", "simple_cbm.py", ["--model_type", "linear", "--epochs", "100", "--patience", "10"]),
        ("ProbLog Reasoning (Only Components)", "simple_cbm.py", ["--model_type", "linear", "--epochs", "100", "--patience", "10", "--only_components"]),
        ("Direct Symbolic ProbLog Predictor", "problog/evaluate_problog_rules.py", ["--find_best_threshold"])
    ]

    for is_calibrated, current_dir in [(False, owl_raw_dir), (True, owl_cal_dir)]:
        label = "Calibrated" if is_calibrated else "Raw"
        print(f"\n--- Extracting detailed metrics for OWLv2 ({label}) ---")
        
        for name, script, base_args in configs:
            # Construct args
            args = [sys.executable, script]
            
            if script == "simple_cbm.py":
                if "Global Thresh=0.5" in name:
                    args += ["--train_counts", os.path.join(current_dir, "od_train_counts_0.5.pt"),
                             "--test_counts", os.path.join(current_dir, "od_test_counts_0.5.pt")]
                elif "Global Thresh=0.6" in name:
                    args += ["--train_counts", os.path.join(current_dir, "od_train_counts_0.6.pt"),
                             "--test_counts", os.path.join(current_dir, "od_test_counts_0.6.pt")]
                elif "Fixed Thresh + Components (0.5)" in name:
                    args += ["--train_counts", os.path.join(current_dir, "od_train_counts_0.5.pt"),
                             "--test_counts", os.path.join(current_dir, "od_test_counts_0.5.pt"),
                             "--train_problog_components", os.path.join(current_dir, "od_train_problog_components.pt"),
                             "--test_problog_components", os.path.join(current_dir, "od_test_problog_components.pt")]
                elif "Fixed Thresh + Components (0.6)" in name:
                    args += ["--train_counts", os.path.join(current_dir, "od_train_counts_0.6.pt"),
                             "--test_counts", os.path.join(current_dir, "od_test_counts_0.6.pt"),
                             "--train_problog_components", os.path.join(current_dir, "od_train_problog_components.pt"),
                             "--test_problog_components", os.path.join(current_dir, "od_test_problog_components.pt")]
                elif "Dynamic Thresholds (F1-opt)" in name:
                    args += ["--train_counts", os.path.join(current_dir, "od_train_optimized_f1_binary_category_counts.pt"),
                             "--test_counts", os.path.join(current_dir, "od_test_optimized_f1_binary_category_counts.pt")]
                elif "Dynamic Thresholds + Components (F1)" in name:
                    args += ["--train_counts", os.path.join(current_dir, "od_train_optimized_f1_binary_category_counts.pt"),
                             "--test_counts", os.path.join(current_dir, "od_test_optimized_f1_binary_category_counts.pt"),
                             "--train_problog_components", os.path.join(current_dir, "od_train_problog_components.pt"),
                             "--test_problog_components", os.path.join(current_dir, "od_test_problog_components.pt")]
                elif "MLP Component Prediction" in name:
                    args += ["--train_counts", os.path.join(current_dir, "od_train_continuous_sum.pt"),
                             "--test_counts", os.path.join(current_dir, "od_test_continuous_sum.pt"),
                             "--mlp_components_path", os.path.join(current_dir, "mlp_components.pth")]
                elif "ProbLog Reasoning (Concatenated)" in name:
                    args += ["--train_counts", os.path.join(current_dir, "od_train_continuous_sum.pt"),
                             "--test_counts", os.path.join(current_dir, "od_test_continuous_sum.pt"),
                             "--train_problog_components", os.path.join(current_dir, "od_train_problog_components.pt"),
                             "--test_problog_components", os.path.join(current_dir, "od_test_problog_components.pt")]
                elif "ProbLog Reasoning (Only Components)" in name:
                    args += ["--train_counts", os.path.join(current_dir, "od_train_continuous_sum.pt"),
                             "--test_counts", os.path.join(current_dir, "od_test_continuous_sum.pt"),
                             "--train_problog_components", os.path.join(current_dir, "od_train_problog_components.pt"),
                             "--test_problog_components", os.path.join(current_dir, "od_test_problog_components.pt")]
                
                args += base_args
            else:
                # evaluate_problog_rules.py
                args += ["--rules_path", os.path.join(current_dir, "od_test_problog_rules.pt")] + base_args
                
            res_dict = run_and_parse_metrics(args, f"{name} ({label})")
            print(f"[{name}]")
            print(f"  F1: {res_dict.get('f1', 'N/A')} | G-Mean: {res_dict.get('gmean', 'N/A')} | HNA: {res_dict.get('hard_neg', 'N/A')} | Comp: {res_dict.get('comp', 'N/A')}")
            print(f"  Precision: {res_dict.get('prec', 'N/A')} | Recall: {res_dict.get('rec', 'N/A')}")
            print("-" * 50)


if __name__ == "__main__":
    main()
