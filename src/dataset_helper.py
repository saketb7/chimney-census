"""
dataset_helper.py: Utility to organize, convert, and split Chimney Census data
into YOLO-OBB format.
"""

import os
import shutil
import glob
from typing import List, Dict, Optional, Tuple
import pandas as pd
import numpy as np

try:
    from src.utils_obb import CLASS_TO_ID, CLASSES, format_yolo_obb_line
except ImportError:
    from utils_obb import CLASS_TO_ID, CLASSES, format_yolo_obb_line


def convert_dota_to_yolo_obb(
    dota_label_file: str,
    output_yolo_file: str,
    img_w: float = 128.0,
    img_h: float = 128.0
):
    """
    Converts standard DOTA format:
    'x1 y1 x2 y2 x3 y4 x4 y4 class_name difficult'
    into YOLO-OBB format:
    'class_id x1 y1 x2 y2 x3 y4' (normalized to [0, 1]).
    """
    yolo_lines = []
    if not os.path.exists(dota_label_file):
        return

    with open(dota_label_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 8:
            continue
        # DOTA line starts with 8 corner coordinates
        coords = [float(p) for p in parts[:8]]
        class_name = parts[8] if len(parts) > 8 else "FCBK"

        cls_id = CLASS_TO_ID.get(class_name, 0)
        corners = np.array(coords, dtype=np.float32).reshape(4, 2)

        # Normalize
        corners[:, 0] = np.clip(corners[:, 0] / img_w, 0.0, 1.0)
        corners[:, 1] = np.clip(corners[:, 1] / img_h, 0.0, 1.0)

        yolo_lines.append(format_yolo_obb_line(cls_id, corners))

    os.makedirs(os.path.dirname(os.path.abspath(output_yolo_file)), exist_ok=True)
    with open(output_yolo_file, "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines) + "\n")


def convert_csv_to_yolo_obb(
    annotations_csv: str,
    images_dir: str,
    output_labels_dir: str,
    img_w: float = 128.0,
    img_h: float = 128.0
):
    """
    Converts tabular CSV annotations (e.g. tile_id, class_name, x1, y1 ... x4, y4)
    into per-tile YOLO-OBB label text files.
    """
    df = pd.read_csv(annotations_csv)
    os.makedirs(output_labels_dir, exist_ok=True)

    grouped = df.groupby("tile_id")
    for tile_id, group in grouped:
        label_file = os.path.join(output_labels_dir, f"{tile_id}.txt")
        lines = []
        for _, row in group.iterrows():
            cls_name = row.get("class_name", row.get("class", "FCBK"))
            cls_id = CLASS_TO_ID.get(str(cls_name).strip(), 0)

            # Check if coords are already normalized or in pixels
            x_vals = [row[c] for c in ["x1", "x2", "x3", "x4"]]
            y_vals = [row[c] for c in ["y1", "y2", "y3", "y4"]]

            is_normalized = max(x_vals + y_vals) <= 1.0 + 1e-4

            corners = np.array([
                [row["x1"], row["y1"]],
                [row["x2"], row["y2"]],
                [row["x3"], row["y3"]],
                [row["x4"], row["y4"]],
            ], dtype=np.float32)

            if not is_normalized:
                corners[:, 0] = np.clip(corners[:, 0] / img_w, 0.0, 1.0)
                corners[:, 1] = np.clip(corners[:, 1] / img_h, 0.0, 1.0)

            lines.append(format_yolo_obb_line(cls_id, corners))

        with open(label_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    print(f"[+] Converted CSV annotations for {len(grouped)} tiles to {output_labels_dir}")
