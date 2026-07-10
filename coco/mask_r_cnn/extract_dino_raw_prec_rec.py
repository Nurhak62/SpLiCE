"""
Extract macro Precision and Recall values for the uncalibrated Grounding DINO (Raw) configurations.
"""

import subprocess
import sys
import os

def run_and_parse(cmd, name):
    print(f"Running {name}...")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd="/workspaces/SpLiCE/coco/mask_r_cnn")
    if res.returncode != 0:
        print(f"Error running {name}:\n{res.stderr}")
        return "N/A", "N/A"
    
    stdout = res.stdout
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
                    
    if len(precs) > 0:
        macro_prec = sum(precs) / len(precs)
        macro_rec = sum(recs) / len(recs)
        return f"{macro_prec:.2f}%", f"{macro_rec:.2f}%"
    else:
        return "N/A", "N/A"


def main():
    raw_dir = "preprocessings_dino_raw"

    configs = [
        {
            "name": "DINO Raw (Global Thresh=0.5)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(raw_dir, "od_train_counts_0.5.pt"),
                "--test_counts", os.path.join(raw_dir, "od_test_counts_0.5.pt"),
                "--model_type", "linear", "--epochs", "50"
            ]
        },
        {
            "name": "DINO Raw (Global Thresh=0.6)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(raw_dir, "od_train_counts_0.6.pt"),
                "--test_counts", os.path.join(raw_dir, "od_test_counts_0.6.pt"),
                "--model_type", "linear", "--epochs", "50"
            ]
        },
        {
            "name": "DINO Raw + Components (Thresh=0.5)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(raw_dir, "od_train_counts_0.5.pt"),
                "--test_counts", os.path.join(raw_dir, "od_test_counts_0.5.pt"),
                "--train_problog_components", os.path.join(raw_dir, "od_train_problog_components.pt"),
                "--test_problog_components", os.path.join(raw_dir, "od_test_problog_components.pt"),
                "--model_type", "linear", "--use_rule_components", "--epochs", "50"
            ]
        },
        {
            "name": "DINO Raw + Components (Thresh=0.6)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(raw_dir, "od_train_counts_0.6.pt"),
                "--test_counts", os.path.join(raw_dir, "od_test_counts_0.6.pt"),
                "--train_problog_components", os.path.join(raw_dir, "od_train_problog_components.pt"),
                "--test_problog_components", os.path.join(raw_dir, "od_test_problog_components.pt"),
                "--model_type", "linear", "--use_rule_components", "--epochs", "50"
            ]
        },
        {
            "name": "Dynamic Thresholds (F1-opt)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(raw_dir, "od_train_optimized_f1_binary_category_counts.pt"),
                "--test_counts", os.path.join(raw_dir, "od_test_optimized_f1_binary_category_counts.pt"),
                "--model_type", "linear", "--epochs", "50"
            ]
        },
        {
            "name": "Dynamic Thresholds + Components (F1)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(raw_dir, "od_train_optimized_f1_binary_category_counts.pt"),
                "--test_counts", os.path.join(raw_dir, "od_test_optimized_f1_binary_category_counts.pt"),
                "--train_problog_components", os.path.join(raw_dir, "od_train_problog_components.pt"),
                "--test_problog_components", os.path.join(raw_dir, "od_test_problog_components.pt"),
                "--model_type", "linear", "--use_rule_components", "--epochs", "50"
            ]
        },
        {
            "name": "MLP Component Prediction",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(raw_dir, "od_train_continuous_sum.pt"),
                "--test_counts", os.path.join(raw_dir, "od_test_continuous_sum.pt"),
                "--mlp_components_path", os.path.join(raw_dir, "mlp_components.pth"),
                "--model_type", "linear", "--epochs", "100", "--patience", "10"
            ]
        },
        {
            "name": "ProbLog Reasoning (Concatenated)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(raw_dir, "od_train_continuous_sum.pt"),
                "--test_counts", os.path.join(raw_dir, "od_test_continuous_sum.pt"),
                "--train_problog_components", os.path.join(raw_dir, "od_train_problog_components.pt"),
                "--test_problog_components", os.path.join(raw_dir, "od_test_problog_components.pt"),
                "--model_type", "linear", "--epochs", "100", "--patience", "10"
            ]
        },
        {
            "name": "ProbLog Reasoning (Only Components)",
            "cmd": [
                sys.executable, "simple_cbm.py",
                "--train_counts", os.path.join(raw_dir, "od_train_continuous_sum.pt"),
                "--test_counts", os.path.join(raw_dir, "od_test_continuous_sum.pt"),
                "--train_problog_components", os.path.join(raw_dir, "od_train_problog_components.pt"),
                "--test_problog_components", os.path.join(raw_dir, "od_test_problog_components.pt"),
                "--model_type", "linear", "--epochs", "100", "--patience", "10", "--only_components"
            ]
        },
        {
            "name": "Direct Symbolic ProbLog Predictor",
            "cmd": [
                sys.executable, "problog/evaluate_problog_rules.py",
                "--rules_path", os.path.join(raw_dir, "od_test_problog_rules.pt"),
                "--find_best_threshold"
            ]
        }
    ]

    print("=== DINO RAW PRECISION & RECALL ===")
    for conf in configs:
        prec, rec = run_and_parse(conf["cmd"], conf["name"])
        print(f"{conf['name']}: Precision = {prec}, Recall = {rec}")


if __name__ == "__main__":
    main()
