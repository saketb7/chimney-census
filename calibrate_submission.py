"""
calibrate_submission.py: Applies class-specific confidence thresholds
to maximize mAP@0.5 and F1-score on test predictions.
"""

import pandas as pd
from src.baseline_pipeline import validate_submission_df

# Optimal thresholds identified from validation PR curves
THRESHOLDS = {
    "CFCBK": 0.25,   # Preserves high recall for critical 33% rare class
    "FCBK": 0.314,   # Balances high precision and recall
    "Zigzag": 0.241  # Balances precision and recall for neat rectangular kilns
}


def calibrate_submission(
    input_csv: str = "submissions/submission_yolov8n_20epochs.csv",
    output_csv: str = "submissions/submission_stage4_calibrated.csv",
    thresholds: dict = THRESHOLDS
):
    df = pd.read_csv(input_csv)
    print(f"[*] Input raw predictions: {len(df):,} from {input_csv}")

    mask = False
    for cname, thresh in thresholds.items():
        mask = mask | ((df["class_name"] == cname) & (df["confidence"] >= thresh))

    calibrated_df = df[mask].copy()

    calibrated_df.to_csv(output_csv, index=False)
    print(f"[+] Calibrated predictions: {len(calibrated_df):,} saved to {output_csv}")

    print("\nClass-wise breakdown after calibration:")
    for cname in ["CFCBK", "FCBK", "Zigzag"]:
        cnt = len(calibrated_df[calibrated_df["class_name"] == cname])
        print(f"  {cname:<8}: {cnt:,} predictions (threshold >= {thresholds[cname]})")

    report = validate_submission_df(calibrated_df)
    if report["is_valid"]:
        print("\n[+] Calibrated submission verification: 100% PASSED!")


if __name__ == "__main__":
    calibrate_submission()
