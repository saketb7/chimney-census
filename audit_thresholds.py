"""
audit_thresholds.py: Non-destructive audit script comparing global vs. calibrated
thresholds on held-out validation predictions.
"""

import pandas as pd
import numpy as np
from src.local_scorer import evaluate_predictions

val_preds = pd.read_csv("runs/val_predictions_full.csv")
print(f"Total validation predictions loaded: {len(val_preds):,}")

scenarios = {
    "Global conf >= 0.05 (Unfiltered)": {"CFCBK": 0.05, "FCBK": 0.05, "Zigzag": 0.05},
    "Global conf >= 0.25 (Standard)":   {"CFCBK": 0.25, "FCBK": 0.25, "Zigzag": 0.25},
    "Global conf >= 0.50 (Strict)":     {"CFCBK": 0.50, "FCBK": 0.50, "Zigzag": 0.50},
    "Calibrated (Stage 4)":             {"CFCBK": 0.25, "FCBK": 0.314, "Zigzag": 0.241},
    "F1-Optimal (Stage 4 max F1)":      {"CFCBK": 0.386, "FCBK": 0.314, "Zigzag": 0.241}
}

summary_records = []

for name, thresh_map in scenarios.items():
    mask = False
    for cname, t in thresh_map.items():
        mask = mask | ((val_preds["class_name"] == cname) & (val_preds["confidence"] >= t))
    filtered_df = val_preds[mask].copy()

    res = evaluate_predictions(filtered_df, val_labels_dir="data/dataset/val/labels")

    total_tp = sum(res["class_metrics"][c]["tp"] for c in ["CFCBK", "FCBK", "Zigzag"])
    total_fp = sum(res["class_metrics"][c]["fp"] for c in ["CFCBK", "FCBK", "Zigzag"])
    total_gt = sum(res["class_metrics"][c]["gt"] for c in ["CFCBK", "FCBK", "Zigzag"])
    macro_p = total_tp / max(total_tp + total_fp, 1)
    macro_r = total_tp / max(total_gt, 1)
    macro_f1 = (2 * macro_p * macro_r) / max(macro_p + macro_r, 1e-6)

    rec = {
        "Scenario": name,
        "N_Preds": len(filtered_df),
        "Overall_mAP50": round(res["mAP50"], 4),
        "Overall_Precision": round(macro_p, 4),
        "Overall_Recall": round(macro_r, 4),
        "Overall_F1": round(macro_f1, 4),
        "CFCBK_AP": round(res["class_aps"]["CFCBK"], 4),
        "FCBK_AP": round(res["class_aps"]["FCBK"], 4),
        "Zigzag_AP": round(res["class_aps"]["Zigzag"], 4),
    }
    summary_records.append(rec)

summary_df = pd.DataFrame(summary_records)
print("\n" + "=" * 90)
print("AUDIT COMPARISON: GLOBAL VS CALIBRATED THRESHOLDS ON HELD-OUT VALIDATION SET")
print("=" * 90)
print(summary_df.to_string(index=False))
print("=" * 90)
