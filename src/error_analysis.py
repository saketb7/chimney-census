"""
error_analysis.py: Rare-Class and Multi-Class Error Diagnosis for Chimney Census Hackathon (Stage 4).
Categorizes errors into:
 1. Missed Detections (False Negatives - FN)
 2. Inter-Class Confusion (e.g. CFCBK misclassified as FCBK)
 3. Background False Alarms (False Positives - FP on empty tiles)
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from src.utils_obb import CLASSES, CLASS_TO_ID, parse_yolo_obb_line
    from src.local_scorer import compute_rotated_iou
except ImportError:
    from utils_obb import CLASSES, CLASS_TO_ID, parse_yolo_obb_line
    from local_scorer import compute_rotated_iou


def run_error_diagnostics(
    predictions_df: pd.DataFrame,
    val_labels_dir: str = "data/dataset/val/labels",
    iou_thresh: float = 0.5,
    conf_thresh: float = 0.25,
    output_plot: str = "runs/stage4_confusion_matrix.png"
) -> Dict[str, Union[Dict, pd.DataFrame]]:
    """
    Performs error diagnosis distinguishing between missing detections,
    background false alarms, and inter-class confusion.
    """
    val_path = Path(val_labels_dir)
    class_names = ["CFCBK", "FCBK", "Zigzag"]
    all_classes_with_bg = ["CFCBK", "FCBK", "Zigzag", "Background"]

    # Filter predictions by confidence
    preds_df = predictions_df[predictions_df["confidence"] >= conf_thresh].copy()

    # Load Ground Truth
    gt_boxes_by_tile = {}
    for lf in val_path.glob("*.txt"):
        lines = lf.read_text(encoding="utf-8").strip().splitlines()
        boxes = []
        for line in lines:
            if not line.strip():
                continue
            cid, corners = parse_yolo_obb_line(line)
            boxes.append({"class_name": CLASSES[cid], "corners": corners, "matched": False})
        gt_boxes_by_tile[lf.stem] = boxes

    # 4x4 Confusion Matrix: Rows = True, Cols = Pred
    conf_matrix = pd.DataFrame(0, index=all_classes_with_bg, columns=all_classes_with_bg)

    matched_preds = set()

    # Step 1: Match predictions to Ground Truth
    for pred_idx, row in preds_df.iterrows():
        tile_id = row["tile_id"]
        pred_cls = row["class_name"]
        p_corners = np.array([
            [row["x1"], row["y1"]],
            [row["x2"], row["y2"]],
            [row["x3"], row["y3"]],
            [row["x4"], row["y4"]],
        ], dtype=np.float32)

        tile_gts = gt_boxes_by_tile.get(tile_id, [])
        best_iou = 0.0
        best_gt_idx = -1

        for g_i, gt in enumerate(tile_gts):
            iou = compute_rotated_iou(p_corners, gt["corners"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = g_i

        if best_iou >= iou_thresh and best_gt_idx >= 0:
            gt_cls = tile_gts[best_gt_idx]["class_name"]
            conf_matrix.loc[gt_cls, pred_cls] += 1
            tile_gts[best_gt_idx]["matched"] = True
            matched_preds.add(pred_idx)
        elif best_iou < 0.1:
            # Background false alarm
            conf_matrix.loc["Background", pred_cls] += 1
        else:
            # Poor localization (IoU between 0.1 and 0.5)
            gt_cls = tile_gts[best_gt_idx]["class_name"] if best_gt_idx >= 0 else "Background"
            conf_matrix.loc[gt_cls, pred_cls] += 1

    # Step 2: Unmatched Ground Truth are Missed (True Class -> Pred Background)
    for tile_id, gts in gt_boxes_by_tile.items():
        for gt in gts:
            if not gt["matched"]:
                conf_matrix.loc[gt["class_name"], "Background"] += 1

    # Step 3: Analyze CFCBK error breakdown specifically
    cfcbk_total = conf_matrix.loc["CFCBK"].sum()
    cfcbk_correct = conf_matrix.loc["CFCBK", "CFCBK"]
    cfcbk_missed = conf_matrix.loc["CFCBK", "Background"]
    cfcbk_confused_fcbk = conf_matrix.loc["CFCBK", "FCBK"]
    cfcbk_confused_zigzag = conf_matrix.loc["CFCBK", "Zigzag"]

    print("\n" + "=" * 65)
    print("STAGE 4: RARE-CLASS (CFCBK) ERROR ANALYSIS REPORT")
    print("=" * 65)
    print(f"Total True CFCBK Kilns: {cfcbk_total:,}")
    print(f"  - Correctly Detected (TP):           {cfcbk_correct:,} ({cfcbk_correct / max(cfcbk_total, 1) * 100:.1f}%)")
    print(f"  - Missed Entirely (False Negative):  {cfcbk_missed:,} ({cfcbk_missed / max(cfcbk_total, 1) * 100:.1f}%)")
    print(f"  - Misclassified as FCBK:             {cfcbk_confused_fcbk:,} ({cfcbk_confused_fcbk / max(cfcbk_total, 1) * 100:.1f}%)")
    print(f"  - Misclassified as Zigzag:           {cfcbk_confused_zigzag:,} ({cfcbk_confused_zigzag / max(cfcbk_total, 1) * 100:.1f}%)")
    print("-" * 65)
    print("Multi-Class Confusion Matrix:")
    print(conf_matrix)
    print("=" * 65)

    # Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(conf_matrix.values, cmap="Blues")

    ax.set_xticks(range(len(all_classes_with_bg)))
    ax.set_yticks(range(len(all_classes_with_bg)))
    ax.set_xticklabels(all_classes_with_bg, fontsize=10, rotation=30)
    ax.set_yticklabels(all_classes_with_bg, fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Ground Truth Class", fontsize=11, fontweight="bold")
    ax.set_title("Stage 4 Confusion Matrix (incl. Background)", fontsize=12, fontweight="bold")

    # Annotate values
    for i in range(len(all_classes_with_bg)):
        for j in range(len(all_classes_with_bg)):
            val = conf_matrix.iloc[i, j]
            color = "white" if val > conf_matrix.values.max() * 0.5 else "black"
            ax.text(j, i, f"{val:,}", ha="center", va="center", color=color, fontsize=10)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_plot)), exist_ok=True)
    plt.savefig(output_plot, dpi=200)
    plt.close()
    print(f"[+] Saved confusion matrix heatmap to: {output_plot}")

    return {
        "confusion_matrix": conf_matrix,
        "cfcbk_diagnostics": {
            "total": int(cfcbk_total),
            "correct": int(cfcbk_correct),
            "missed": int(cfcbk_missed),
            "confused_fcbk": int(cfcbk_confused_fcbk),
            "confused_zigzag": int(cfcbk_confused_zigzag)
        }
    }
