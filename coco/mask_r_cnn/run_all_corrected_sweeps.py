"""
Orchestrates the corrected sweeps for all models and outputs the updated comparison tables.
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
    configs = [
        # Model Name, Preprocessings Folder, Artifacts Target Folder, Encoder Display Name
        ("Mask R-CNN (Base)", "preprocessings_raw", "artifacts_maskrcnn", "Mask R-CNN (Base)"),
        ("Mask R-CNN (Calibrated)", "preprocessings_mask_rcnn_calibrated", "artifacts_maskrcnn_calibrated", "Mask R-CNN (Calibrated)"),
        ("Grounding DINO (Raw)", "preprocessings_dino_raw", "artifacts_dino", "Grounding DINO (Raw)"),
        ("Grounding DINO (Calibrated)", "preprocessings_dino_calibrated", "artifacts_dino_calibrated", "Grounding DINO (Calibrated)"),
        ("OWLv2 (Raw)", "preprocessings_owl_raw", "artifacts_owl", "OWLv2 (Raw)"),
        ("OWLv2 (Calibrated)", "preprocessings_owl_calibrated", "artifacts_owl_calibrated", "OWLv2 (Calibrated)"),
        ("RF-DETR (Raw)", "preprocessings_rf_detr_raw", "artifacts_rf_detr", "RF-DETR (Raw)"),
        ("RF-DETR (Calibrated)", "preprocessings_rf_detr_calibrated", "artifacts_rf_detr_calibrated", "RF-DETR (Calibrated)")
    ]

    # Run the corrected pipeline for all 8 configurations
    for name, prep_dir, art_dir, disp_name in configs:
        cmd = [
            sys.executable, "run_all_dino_downstream.py",
            "--output_dir", prep_dir,
            "--artifacts_dir", art_dir,
            "--encoder_name", disp_name
        ]
        run_cmd(cmd, f"Sweeps for {name}")

    print("\n=============================================================")
    print("FINISHED ALL RUNS! Extracting new metrics for CBM + Components...")
    print("=============================================================")

    # Configurations to extract and print:
    # 1. Fixed Thresh + Comp. (0.5)
    # 2. Fixed Thresh + Comp. (0.6)
    # 3. Dynamic Thresholds + Components (F1)
    
    comp_configs = [
        ("Fixed Thresh + Comp. (0.5)", "simple_cbm.py", lambda prep_dir: [
            "--train_counts", os.path.join(prep_dir, "od_train_counts_0.5.pt"),
            "--test_counts", os.path.join(prep_dir, "od_test_counts_0.5.pt"),
            "--model_type", "linear", "--use_rule_components", "--epochs", "50"
        ]),
        ("Fixed Thresh + Comp. (0.6)", "simple_cbm.py", lambda prep_dir: [
            "--train_counts", os.path.join(prep_dir, "od_train_counts_0.6.pt"),
            "--test_counts", os.path.join(prep_dir, "od_test_counts_0.6.pt"),
            "--model_type", "linear", "--use_rule_components", "--epochs", "50"
        ]),
        ("Dynamic Thresholds + Components (F1)", "simple_cbm.py", lambda prep_dir: [
            "--train_counts", os.path.join(prep_dir, "od_train_optimized_f1_binary_category_counts.pt"),
            "--test_counts", os.path.join(prep_dir, "od_test_optimized_f1_binary_category_counts.pt"),
            "--model_type", "linear", "--use_rule_components", "--epochs", "50"
        ])
    ]

    for config_name, script, arg_func in comp_configs:
        print(f"\n--- {config_name} ---")
        for disp_name, prep_dir, _, _ in configs:
            # We skip calibrated versions for the raw baseline sweeps, but keep calibrated versions if appropriate.
            # Actually, let's just print for all 8!
            args = [sys.executable, script] + arg_func(prep_dir)
            res = run_and_parse_metrics(args, f"{disp_name} - {config_name}")
            print(f"| {disp_name} | F1: {res.get('f1', 'N/A')} | BalAcc: {res.get('gmean', 'N/A')} | HNA: {res.get('hard_neg', 'N/A')} | Prec: {res.get('prec', 'N/A')} | Rec: {res.get('rec', 'N/A')} | Comp: {res.get('comp', 'N/A')} |")


if __name__ == "__main__":
    main()
