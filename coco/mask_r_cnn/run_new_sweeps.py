#!/usr/bin/env python3
import os
import re
import subprocess

def run_configuration(model_type, num_components, output_file):
    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    cwd = "/workspaces/SpLiCE/coco/mask_r_cnn"
    
    summary_data = {}
    run_reports = []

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
                "--epochs", "100",
                "--model_type", model_type,
                "--num_rule_components", str(num_components),
                "--patience", "10"
            ]
            if use_rc:
                cmd.append("--use_rule_components")

            print(f"Running: {' '.join(cmd)}")
            res = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
            if res.returncode != 0:
                print(f"Error running {' '.join(cmd)}:\n{res.stderr}")
                continue

            stdout = res.stdout
            
            # Extract final metrics from stdout
            f1_match = re.search(r"Final Test\s+F1-Score:\s+([\d.]+)%", stdout)
            gmean_match = re.search(r"Final Test Geometric Mean Balanced Accuracy:\s+([\d.]+)%", stdout)
            hard_neg_match = re.search(r"Final Test Mean Hard Negatives Accuracy:\s+([\d.]+)%", stdout)
            comp_match = re.search(r"Final Test Mean Rule Components Accuracy:\s+([\d.]+)%", stdout)
            
            f1_val = f1_match.group(1) + "%" if f1_match else "N/A"
            gmean_val = gmean_match.group(1) + "%" if gmean_match else "N/A"
            hard_neg_val = hard_neg_match.group(1) + "%" if hard_neg_match else "N/A"
            comp_val = comp_match.group(1) + "%" if comp_match else "N/A"
            
            summary_data[(thresh, use_rc)] = {
                "f1": f1_val,
                "gmean": gmean_val,
                "hard_neg": hard_neg_val,
                "comp": comp_val
            }
            
            report_start = stdout.find("FINAL DETAILED EVALUATION REPORT")
            if report_start != -1:
                report = stdout[report_start:]
                run_reports.append((thresh, use_rc, report.strip()))
            else:
                print(f"Warning: Could not find report header for thresh {thresh}, rc {use_rc}")
                run_reports.append((thresh, use_rc, "REPORT NOT FOUND"))

    # Write summary tables and reports to output_file
    with open(output_file, "w") as f:
        f.write(f"# Mask-R-CNN CBM Predictor Results Across Thresholds (Early Stopping: Patience 10)\n\n")
        f.write(f"Model: {model_type.upper()} | Components: {num_components}\n\n")
        
        f.write("## High-Level Sweep Summary\n\n")
        
        # Table 1: Use Rule Components = False
        f.write("### 1. Downstream CBM Predictor Performance (Without Rule Components - Use Rule Components: False)\n\n")
        f.write("| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |\n")
        f.write("| :---: | :---: | :---: | :---: | :---: |\n")
        
        best_f1, best_gmean, best_hard_neg = -1.0, -1.0, -1.0
        best_f1_thresh, best_gmean_thresh, best_hard_neg_thresh = None, None, None
        
        for thresh in thresholds:
            data = summary_data.get((thresh, False), {})
            try:
                f1_num = float(data.get("f1", "0").replace("%", ""))
                gmean_num = float(data.get("gmean", "0").replace("%", ""))
                hn_num = float(data.get("hard_neg", "0").replace("%", ""))
                if f1_num > best_f1:
                    best_f1 = f1_num
                    best_f1_thresh = thresh
                if gmean_num > best_gmean:
                    best_gmean = gmean_num
                    best_gmean_thresh = thresh
                if hn_num > best_hard_neg:
                    best_hard_neg = hn_num
                    best_hard_neg_thresh = thresh
            except ValueError:
                pass
                
        for thresh in thresholds:
            data = summary_data.get((thresh, False), {"f1": "N/A", "gmean": "N/A", "hard_neg": "N/A", "comp": "N/A"})
            f1_str = f"**{data['f1']}**" if thresh == best_f1_thresh else data['f1']
            gmean_str = f"**{data['gmean']}**" if thresh == best_gmean_thresh else data['gmean']
            hn_str = f"**{data['hard_neg']}**" if thresh == best_hard_neg_thresh else data['hard_neg']
            f.write(f"| **{thresh}** | {f1_str} | {gmean_str} | {hn_str} | {data['comp']} |\n")
            
        f.write("\n")
        
        # Table 2: Use Rule Components = True
        f.write("### 2. Downstream CBM Predictor Performance (With Rule Components - Use Rule Components: True)\n\n")
        f.write("| Threshold | Final Test F1-Score | G-Mean Balanced Accuracy | Mean Hard Negatives Accuracy | Mean Rule Components Accuracy |\n")
        f.write("| :---: | :---: | :---: | :---: | :---: |\n")
        
        best_f1, best_gmean, best_hard_neg = -1.0, -1.0, -1.0
        best_f1_thresh, best_gmean_thresh, best_hard_neg_thresh = None, None, None
        
        for thresh in thresholds:
            data = summary_data.get((thresh, True), {})
            try:
                f1_num = float(data.get("f1", "0").replace("%", ""))
                gmean_num = float(data.get("gmean", "0").replace("%", ""))
                hn_num = float(data.get("hard_neg", "0").replace("%", ""))
                if f1_num > best_f1:
                    best_f1 = f1_num
                    best_f1_thresh = thresh
                if gmean_num > best_gmean:
                    best_gmean = gmean_num
                    best_gmean_thresh = thresh
                if hn_num > best_hard_neg:
                    best_hard_neg = hn_num
                    best_hard_neg_thresh = thresh
            except ValueError:
                pass
                
        for thresh in thresholds:
            data = summary_data.get((thresh, True), {"f1": "N/A", "gmean": "N/A", "hard_neg": "N/A", "comp": "N/A"})
            f1_str = f"**{data['f1']}**" if thresh == best_f1_thresh else data['f1']
            gmean_str = f"**{data['gmean']}**" if thresh == best_gmean_thresh else data['gmean']
            hn_str = f"**{data['hard_neg']}**" if thresh == best_hard_neg_thresh else data['hard_neg']
            f.write(f"| **{thresh}** | {f1_str} | {gmean_str} | {hn_str} | {data['comp']} |\n")
            
        f.write("\n---\n\n")
        
        # Detailed reports
        for thresh, use_rc, report in run_reports:
            f.write(f"## Threshold: {thresh} | Use Rule Components: {use_rc}\n\n")
            f.write("```\n")
            f.write(report)
            f.write("\n```\n\n")
            f.write("---\n\n")

def main():
    print("--- Starting Sweep 1: MLP with 23 Components -> new_results.md ---")
    run_configuration("mlp", 23, "/workspaces/SpLiCE/coco/mask_r_cnn/new_results.md")
    
    print("\n--- Starting Sweep 2: Linear with 23 Components -> new_results_linear.md ---")
    run_configuration("linear", 23, "/workspaces/SpLiCE/coco/mask_r_cnn/new_results_linear.md")
    
    print("\n--- Starting Sweep 3: Linear with 16 Components -> new_results_linear_16.md ---")
    run_configuration("linear", 16, "/workspaces/SpLiCE/coco/mask_r_cnn/new_results_linear_16.md")
    
    print("\n--- All sweeps finished successfully! ---")

if __name__ == "__main__":
    main()
