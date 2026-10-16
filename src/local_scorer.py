"""
local_scorer.py: Exact Rotated IoU >= 0.5 DOTA-style Local AP Scorer
for Chimney Census Hackathon.
"""

import os
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

try:
    from src.utils_obb import CLASSES, CLASS_TO_ID, parse_yolo_obb_line
except ImportError:
    from utils_obb import CLASSES, CLASS_TO_ID, parse_yolo_obb_line


def compute_rotated_iou(corners1: np.ndarray, corners2: np.ndarray) -> float:
    """
    Computes exact oriented/rotated IoU between two 4-corner polygons using Shapely.
    """
    poly1 = Polygon(corners1)
    poly2 = Polygon(corners2)

    if not poly1.is_valid:
        poly1 = poly1.buffer(0)
    if not poly2.is_valid:
        poly2 = poly2.buffer(0)

    if poly1.area <= 1e-8 or poly2.area <= 1e-8:
        return 0.0

    try:
        inter_area = poly1.intersection(poly2).area
        union_area = poly1.area + poly2.area - inter_area
        if union_area <= 0:
            return 0.0
        return float(inter_area / union_area)
    except Exception:
        return 0.0


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """
    Computes Average Precision (AP) using standard 101-point continuous interpolation (COCO/VOC style).
    """
    # Prepend 0 and append 1 to recall; prepend 0 and append 0 to precision
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    # Compute precision envelope (monotonically decreasing)
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    # Find points where recall changes
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return float(ap)


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    val_labels_dir: str = "data/dataset/val/labels",
    iou_threshold: float = 0.5,
    max_eval_tiles: Optional[int] = None
) -> Dict[str, Union[float, Dict]]:
    """
    Evaluates predictions DataFrame against ground truth labels using exact
    Rotated IoU >= iou_threshold DOTA-style evaluation.
    """
    val_labels_path = Path(val_labels_dir)
    all_label_files = list(val_labels_path.glob("*.txt"))
    if max_eval_tiles:
        all_label_files = all_label_files[:max_eval_tiles]

    # Load Ground Truth
    gt_by_tile = {}
    gt_counts_by_class = {c: 0 for c in CLASSES.values()}
    background_tiles = set()

    for lf in all_label_files:
        tile_id = lf.stem
        lines = lf.read_text(encoding="utf-8").strip().splitlines()
        boxes = []
        for line in lines:
            if not line.strip():
                continue
            cls_id, corners = parse_yolo_obb_line(line)
            cls_name = CLASSES.get(cls_id, f"Class_{cls_id}")
            boxes.append({"class_name": cls_name, "corners": corners})
            gt_counts_by_class[cls_name] += 1

        gt_by_tile[tile_id] = boxes
        if len(boxes) == 0:
            background_tiles.add(tile_id)

    total_gt_tiles = len(gt_by_tile)
    eval_tiles = set(gt_by_tile.keys())

    # Filter predictions to evaluated tiles
    preds_df = predictions_df[predictions_df["tile_id"].isin(eval_tiles)].copy()

    # Track false alarms on background tiles
    bg_preds = preds_df[preds_df["tile_id"].isin(background_tiles)]
    total_bg_false_positives = len(bg_preds)
    bg_fpr = total_bg_false_positives / max(len(background_tiles), 1)

    class_aps = {}
    class_metrics = {}

    for cls_name in ["CFCBK", "FCBK", "Zigzag"]:
        cls_preds = preds_df[preds_df["class_name"] == cls_name].sort_values(by="confidence", ascending=False)
        total_gt = gt_counts_by_class[cls_name]

        if total_gt == 0:
            class_aps[cls_name] = 0.0
            continue

        if cls_preds.empty:
            class_aps[cls_name] = 0.0
            class_metrics[cls_name] = {"tp": 0, "fp": 0, "gt": total_gt, "ap": 0.0}
            continue

        # Matched ground truth tracker: {tile_id: set of matched gt indices}
        matched_gt = {tid: set() for tid in eval_tiles}

        tp = np.zeros(len(cls_preds))
        fp = np.zeros(len(cls_preds))

        pred_idx = 0
        for _, row in cls_preds.iterrows():
            tile_id = row["tile_id"]
            p_corners = np.array([
                [row["x1"], row["y1"]],
                [row["x2"], row["y2"]],
                [row["x3"], row["y3"]],
                [row["x4"], row["y4"]],
            ], dtype=np.float32)

            tile_gts = [gt for gt in gt_by_tile.get(tile_id, []) if gt["class_name"] == cls_name]

            best_iou = 0.0
            best_gt_idx = -1

            for g_i, gt in enumerate(tile_gts):
                if g_i in matched_gt[tile_id]:
                    continue
                iou = compute_rotated_iou(p_corners, gt["corners"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_i

            if best_iou >= iou_threshold and best_gt_idx >= 0:
                tp[pred_idx] = 1
                matched_gt[tile_id].add(best_gt_idx)
            else:
                fp[pred_idx] = 1

            pred_idx += 1

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / total_gt
        precisions = cum_tp / (cum_tp + cum_fp)

        ap = compute_ap(recalls, precisions)
        class_aps[cls_name] = ap
        class_metrics[cls_name] = {
            "tp": int(cum_tp[-1]) if len(cum_tp) > 0 else 0,
            "fp": int(cum_fp[-1]) if len(cum_fp) > 0 else 0,
            "gt": total_gt,
            "ap": round(ap, 4)
        }

    # Macro mAP@0.5 across classes present with ground truth
    valid_aps = [ap for cname, ap in class_aps.items() if gt_counts_by_class[cname] > 0]
    mean_ap50 = float(np.mean(valid_aps)) if valid_aps else 0.0

    print("\n" + "=" * 60)
    print(f"EXACT ROTATED IoU >= {iou_threshold} EVALUATION REPORT")
    print("=" * 60)
    print(f"Evaluated Tiles: {total_gt_tiles:,} (Ground Truth: {sum(gt_counts_by_class.values()):,} kilns, {len(background_tiles):,} background)")
    print(f"Total Predictions Evaluated: {len(preds_df):,}")
    print("-" * 60)
    for cname in ["CFCBK", "FCBK", "Zigzag"]:
        m = class_metrics.get(cname, {})
        print(f"  {cname:<8}: AP@0.5 = {class_aps.get(cname, 0.0):.4f}  (TP={m.get('tp',0):,}, FP={m.get('fp',0):,}, GT={m.get('gt',0):,})")
    print("-" * 60)
    print(f"  --> Macro mAP@0.5: {mean_ap50:.4f} ({mean_ap50*100:.2f}%)")
    print("-" * 60)
    print(f"  Background Tiles: {len(background_tiles):,} | False Alarms: {total_bg_false_positives:,} | FPR: {bg_fpr:.3f} false kilns/tile")
    print("=" * 60)

    return {
        "mAP50": mean_ap50,
        "class_aps": class_aps,
        "class_metrics": class_metrics,
        "background_fpr": bg_fpr,
        "total_bg_false_positives": total_bg_false_positives
    }


def evaluate_submission_file(csv_path: str, val_labels_dir: str = "data/dataset/val/labels", max_tiles: Optional[int] = None):
    df = pd.read_csv(csv_path)
    return evaluate_predictions(df, val_labels_dir=val_labels_dir, max_eval_tiles=max_tiles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exact Rotated IoU Local Scorer")
    parser.add_argument("--sub", type=str, required=True, help="Path to submission.csv")
    parser.add_argument("--labels", type=str, default="data/dataset/val/labels", help="Ground truth labels dir")
    parser.add_argument("--max-tiles", type=int, default=None, help="Optional tile limit for fast testing")
    args = parser.parse_args()

    evaluate_submission_file(args.sub, val_labels_dir=args.labels, max_tiles=args.max_tiles)
