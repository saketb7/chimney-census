"""
audit_cfcbk_errors.py: Non-destructive audit of CFCBK error counts,
one-to-one matching logic, and empirical validation of small-object hypothesis.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import cv2

from src.utils_obb import parse_yolo_obb_line, CLASSES, polygon_area, denormalize_corners
from src.local_scorer import compute_rotated_iou
from src.visualize import draw_obb

# Load ground truth
val_path = Path("data/dataset/val/labels")
gt_by_tile = {}
cfcbk_gt_total = 0
all_cfcbk_boxes = []

for lf in val_path.glob("*.txt"):
    lines = lf.read_text(encoding="utf-8").strip().splitlines()
    boxes = []
    for line in lines:
        if not line.strip():
            continue
        cid, corners = parse_yolo_obb_line(line)
        cname = CLASSES[cid]
        boxes.append({"class_name": cname, "corners": corners, "area": polygon_area(corners), "matched": False})
        if cname == "CFCBK":
            cfcbk_gt_total += 1
            all_cfcbk_boxes.append((lf.stem, corners, polygon_area(corners)))
    gt_by_tile[lf.stem] = boxes

print(f"Verified Ground Truth CFCBK Count in val: {cfcbk_gt_total:,}")

# Load predictions
val_preds = pd.read_csv("runs/val_predictions_full.csv")
# Filter to conf >= 0.25
preds_25 = val_preds[val_preds["confidence"] >= 0.25].sort_values(by="confidence", ascending=False)

# One-to-one matching audit
matched_gt = {tid: set() for tid in gt_by_tile.keys()}

tp_cfcbk = 0
confused_fcbk = 0
confused_zigzag = 0
poor_loc = 0
fp_background = 0

gt_match_status = {} # (tile_id, g_idx) -> status

for _, row in preds_25.iterrows():
    tid = row["tile_id"]
    p_cls = row["class_name"]
    p_corners = np.array([
        [row["x1"], row["y1"]], [row["x2"], row["y2"]],
        [row["x3"], row["y3"]], [row["x4"], row["y4"]]
    ], dtype=np.float32)

    tile_gts = gt_by_tile.get(tid, [])
    best_iou = 0.0
    best_idx = -1

    for g_i, gt in enumerate(tile_gts):
        if g_i in matched_gt[tid]:
            continue
        iou = compute_rotated_iou(p_corners, gt["corners"])
        if iou > best_iou:
            best_iou = iou
            best_idx = g_i

    if best_iou >= 0.5 and best_idx >= 0:
        matched_gt[tid].add(best_idx)
        gt_cls = tile_gts[best_idx]["class_name"]
        if gt_cls == "CFCBK":
            if p_cls == "CFCBK":
                tp_cfcbk += 1
                gt_match_status[(tid, best_idx)] = "TP"
            elif p_cls == "FCBK":
                confused_fcbk += 1
                gt_match_status[(tid, best_idx)] = "CONFUSED_FCBK"
            elif p_cls == "Zigzag":
                confused_zigzag += 1
                gt_match_status[(tid, best_idx)] = "CONFUSED_ZIGZAG"
    elif best_iou >= 0.1 and best_idx >= 0:
        if tile_gts[best_idx]["class_name"] == "CFCBK":
            poor_loc += 1
            if (tid, best_idx) not in gt_match_status:
                gt_match_status[(tid, best_idx)] = "POOR_LOC"
    else:
        if p_cls == "CFCBK":
            fp_background += 1

# Analyze unmatched ground truth CFCBKs
missed_cfcbk_areas = []
detected_cfcbk_areas = []
missed_samples = []
detected_samples = []

for tid, gts in gt_by_tile.items():
    for g_i, gt in enumerate(gts):
        if gt["class_name"] == "CFCBK":
            status = gt_match_status.get((tid, g_i), "MISSED")
            area = gt["area"]
            if status == "TP":
                detected_cfcbk_areas.append(area)
                if len(detected_samples) < 3:
                    detected_samples.append((tid, gt["corners"]))
            else:
                missed_cfcbk_areas.append(area)
                if len(missed_samples) < 3:
                    missed_samples.append((tid, gt["corners"], status))

missed_entirely = sum(1 for tid, gts in gt_by_tile.items() for g_i, gt in enumerate(gts) if gt["class_name"] == "CFCBK" and (tid, g_i) not in gt_match_status)

print("\n" + "=" * 65)
print("AUDITED CFCBK ERROR METRICS (STRICT ONE-TO-ONE MATCHING)")
print("=" * 65)
print(f"Total True Ground-Truth CFCBK:      {cfcbk_gt_total}")
print(f"  - True Positives (IoU >= 0.5):      {tp_cfcbk} ({tp_cfcbk / cfcbk_gt_total * 100:.2f}%)")
print(f"  - Confused as FCBK:                {confused_fcbk} ({confused_fcbk / cfcbk_gt_total * 100:.2f}%)")
print(f"  - Confused as Zigzag:              {confused_zigzag} ({confused_zigzag / cfcbk_gt_total * 100:.2f}%)")
print(f"  - Poor Localization (0.1<=IoU<0.5): {poor_loc} ({poor_loc / cfcbk_gt_total * 100:.2f}%)")
print(f"  - Completely Missed (IoU < 0.1):   {missed_entirely} ({missed_entirely / cfcbk_gt_total * 100:.2f}%)")
print(f"Total Unmatched / Missed (FN):       {cfcbk_gt_total - tp_cfcbk - confused_fcbk - confused_zigzag} ({(cfcbk_gt_total - tp_cfcbk - confused_fcbk - confused_zigzag)/cfcbk_gt_total*100:.2f}%)")
print(f"False Positives on Background:       {fp_background}")
print("=" * 65)

# Size comparison (area in normalized px^2, multiply by 128x128 for actual px^2)
avg_detected_area_px = np.mean(detected_cfcbk_areas) * (128 * 128)
avg_missed_area_px = np.mean(missed_cfcbk_areas) * (128 * 128)

print("\n--- Empirical Size Analysis of CFCBK Objects ---")
print(f"Average Detected CFCBK Area: {avg_detected_area_px:.1f} px^2 (~{np.sqrt(avg_detected_area_px):.1f} x {np.sqrt(avg_detected_area_px):.1f} px)")
print(f"Average Missed CFCBK Area:   {avg_missed_area_px:.1f} px^2 (~{np.sqrt(avg_missed_area_px):.1f} x {np.sqrt(avg_missed_area_px):.1f} px)")
print(f"Ratio (Detected / Missed):   {avg_detected_area_px / avg_missed_area_px:.2f}x larger")

# Generate visual comparison tile examples
out_vis_dir = Path("runs/audit_cfcbk_samples")
out_vis_dir.mkdir(parents=True, exist_ok=True)

for i, (tid, corners) in enumerate(detected_samples):
    img_p = Path("data/dataset/val/images") / f"{tid}.png"
    if img_p.exists():
        img = cv2.imread(str(img_p))
        px_corners = denormalize_corners(corners, 128, 128)
        draw_obb(img, px_corners, "CFCBK_TP", color=(0, 255, 0), thickness=1)
        img_res = cv2.resize(img, (256, 256), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_vis_dir / f"detected_cfcbk_{i}_{tid}.png"), img_res)

for i, (tid, corners, status) in enumerate(missed_samples):
    img_p = Path("data/dataset/val/images") / f"{tid}.png"
    if img_p.exists():
        img = cv2.imread(str(img_p))
        px_corners = denormalize_corners(corners, 128, 128)
        draw_obb(img, px_corners, f"CFCBK_{status}", color=(0, 0, 255), thickness=1)
        img_res = cv2.resize(img, (256, 256), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_vis_dir / f"missed_cfcbk_{i}_{tid}.png"), img_res)

print(f"[+] Visual examples saved to {out_vis_dir}/")
