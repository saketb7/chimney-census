"""
pr_optimizer.py: Class-Wise Precision-Recall Analysis and Optimal
Confidence Threshold Search for Chimney Census Hackathon (Stage 4).
"""

import os
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from src.utils_obb import CLASSES, CLASS_TO_ID, parse_yolo_obb_line
    from src.local_scorer import compute_rotated_iou, compute_ap
except ImportError:
    from utils_obb import CLASSES, CLASS_TO_ID, parse_yolo_obb_line
    from local_scorer import compute_rotated_iou, compute_ap


def evaluate_class_pr_curve(
    cls_preds: pd.DataFrame,
    cls_gts: Dict[str, List[np.ndarray]],
    iou_thresh: float = 0.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Computes precision, recall, and confidence thresholds for a specific class.
    Returns: (confidences, precisions, recalls, AP).
    """
    total_gt = sum(len(boxes) for boxes in cls_gts.values())
    if total_gt == 0 or cls_preds.empty:
        return np.array([0.0]), np.array([0.0]), np.array([0.0]), 0.0

    sorted_preds = cls_preds.sort_values(by="confidence", ascending=False).reset_index(drop=True)
    n_preds = len(sorted_preds)

    tp = np.zeros(n_preds)
    fp = np.zeros(n_preds)
    confs = sorted_preds["confidence"].values

    matched_gt = {tid: set() for tid in cls_gts.keys()}

    for i, row in sorted_preds.iterrows():
        tile_id = row["tile_id"]
        p_corners = np.array([
            [row["x1"], row["y1"]],
            [row["x2"], row["y2"]],
            [row["x3"], row["y3"]],
            [row["x4"], row["y4"]],
        ], dtype=np.float32)

        tile_gts = cls_gts.get(tile_id, [])
        best_iou = 0.0
        best_idx = -1

        for g_i, gt_corners in enumerate(tile_gts):
            if g_i in matched_gt[tile_id]:
                continue
            iou = compute_rotated_iou(p_corners, gt_corners)
            if iou > best_iou:
                best_iou = iou
                best_idx = g_i

        if best_iou >= iou_thresh and best_idx >= 0:
            tp[i] = 1
            matched_gt[tile_id].add(best_idx)
        else:
            fp[i] = 1

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / total_gt
    precisions = cum_tp / (cum_tp + cum_fp)

    ap = compute_ap(recalls, precisions)
    return confs, precisions, recalls, ap


def find_optimal_thresholds(
    predictions_df: pd.DataFrame,
    val_labels_dir: str = "data/dataset/val/labels",
    output_plot: str = "runs/stage4_pr_curves.png"
) -> Dict[str, float]:
    """
    Analyzes class-wise PR curves and identifies the optimal confidence threshold
    that maximizes the F1-score for each class.
    """
    val_path = Path(val_labels_dir)
    gt_by_class = {c: {} for c in CLASSES.values()}

    print(f"[*] Loading validation ground truth labels from {val_labels_dir}...")
    for lf in val_path.glob("*.txt"):
        tile_id = lf.stem
        lines = lf.read_text(encoding="utf-8").strip().splitlines()
        for line in lines:
            if not line.strip():
                continue
            cid, corners = parse_yolo_obb_line(line)
            cname = CLASSES[cid]
            if tile_id not in gt_by_class[cname]:
                gt_by_class[cname][tile_id] = []
            gt_by_class[cname][tile_id].append(corners)

    optimal_thresholds = {}
    class_stats = {}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, cname in enumerate(["CFCBK", "FCBK", "Zigzag"]):
        cls_preds = predictions_df[predictions_df["class_name"] == cname]
        cls_gts = gt_by_class[cname]

        confs, precisions, recalls, ap = evaluate_class_pr_curve(cls_preds, cls_gts, iou_thresh=0.5)

        # Compute F1 curve
        f1_scores = np.zeros_like(precisions)
        valid_mask = (precisions + recalls) > 0
        f1_scores[valid_mask] = (2 * precisions[valid_mask] * recalls[valid_mask]) / (precisions[valid_mask] + recalls[valid_mask])

        if len(f1_scores) > 0 and np.max(f1_scores) > 0:
            best_idx = np.argmax(f1_scores)
            best_thresh = float(confs[best_idx])
            best_f1 = float(f1_scores[best_idx])
            best_p = float(precisions[best_idx])
            best_r = float(recalls[best_idx])
        else:
            best_thresh = 0.25
            best_f1 = 0.0
            best_p = 0.0
            best_r = 0.0

        optimal_thresholds[cname] = round(best_thresh, 3)
        class_stats[cname] = {
            "ap": round(ap, 4),
            "opt_threshold": round(best_thresh, 3),
            "max_f1": round(best_f1, 4),
            "precision": round(best_p, 4),
            "recall": round(best_r, 4)
        }

        # Plot PR Curve
        ax = axes[idx]
        ax.plot(recalls, precisions, color="#1f77b4", lw=2, label=f"PR (AP={ap:.3f})")
        ax.scatter([best_r], [best_p], color="red", s=60, zorder=5, label=f"Opt @ {best_thresh:.2f} (F1={best_f1:.3f})")
        ax.set_title(f"Class: {cname}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Recall", fontsize=10)
        ax.set_ylabel("Precision", fontsize=10)
        ax.set_xlim([0.0, 1.05])
        ax.set_ylim([0.0, 1.05])
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="lower left", fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_plot)), exist_ok=True)
    plt.savefig(output_plot, dpi=200)
    plt.close()

    print("\n" + "=" * 65)
    print("STAGE 4: CLASS-WISE THRESHOLD & PR OPTIMIZATION RESULTS")
    print("=" * 65)
    print(f"{'Class':<10} | {'AP@0.5':<8} | {'Opt Thresh':<11} | {'Max F1':<8} | {'Precision':<10} | {'Recall':<8}")
    print("-" * 65)
    for cname in ["CFCBK", "FCBK", "Zigzag"]:
        s = class_stats[cname]
        print(f"{cname:<10} | {s['ap']:<8.4f} | {s['opt_threshold']:<11.3f} | {s['max_f1']:<8.4f} | {s['precision']:<10.4f} | {s['recall']:<8.4f}")
    print("-" * 65)
    print(f"[+] Saved PR curves visualization to: {output_plot}")
    print("=" * 65)

    return optimal_thresholds
