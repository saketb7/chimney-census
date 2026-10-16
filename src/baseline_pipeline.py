"""
baseline_pipeline.py: End-to-end baseline pipeline & submission generator
for Chimney Census hackathon.
"""

import os
import argparse
from typing import List, Dict, Optional, Union
import numpy as np
import pandas as pd

try:
    from src.utils_obb import (
        CLASSES,
        CLASS_TO_ID,
        normalize_corners,
        denormalize_corners,
        passes_50_percent_edge_rule,
        xywhr_to_corners,
        parse_yolo_obb_line
    )
except ImportError:
    from utils_obb import (
        CLASSES,
        CLASS_TO_ID,
        normalize_corners,
        denormalize_corners,
        passes_50_percent_edge_rule,
        xywhr_to_corners,
        parse_yolo_obb_line
    )


# Standard competition submission columns
SUBMISSION_COLUMNS = [
    "tile_id",
    "class_name",
    "confidence",
    "x1", "y1",
    "x2", "y2",
    "x3", "y3",
    "x4", "y4"
]


def validate_submission_df(df: pd.DataFrame) -> Dict[str, Union[bool, int, str]]:
    """
    Validates submission DataFrame against all competition rules:
    - Expected columns present
    - No NaN/null values
    - Valid class names ('FCBK', 'Zigzag', 'CFCBK')
    - Confidence scores in [0.0, 1.0]
    - Normalized corner coordinates in [0.0, 1.0]
    """
    report = {
        "is_valid": True,
        "num_rows": len(df),
        "num_tiles": 0,
        "issues": []
    }

    if df.empty:
        report["issues"].append("DataFrame is empty.")
        report["is_valid"] = False
        return report

    report["num_tiles"] = df["tile_id"].nunique()

    # Column check
    missing_cols = [c for c in SUBMISSION_COLUMNS if c not in df.columns]
    if missing_cols:
        report["issues"].append(f"Missing columns: {missing_cols}")
        report["is_valid"] = False

    # Null check
    null_counts = df.isnull().sum()
    if null_counts.any():
        cols_with_nulls = null_counts[null_counts > 0].to_dict()
        report["issues"].append(f"Null values detected: {cols_with_nulls}")
        report["is_valid"] = False

    # Class name validation
    valid_classes = set(CLASS_TO_ID.keys())
    unique_classes = set(df["class_name"].unique())
    invalid_classes = unique_classes - valid_classes
    if invalid_classes:
        report["issues"].append(f"Invalid class names detected: {invalid_classes}")
        report["is_valid"] = False

    # Confidence range validation
    if (df["confidence"] < 0.0).any() or (df["confidence"] > 1.0).any():
        report["issues"].append("Confidence scores out of bounds [0.0, 1.0].")
        report["is_valid"] = False

    # Coordinate range validation
    coord_cols = ["x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"]
    for col in coord_cols:
        if (df[col] < 0.0).any() or (df[col] > 1.0).any():
            report["issues"].append(f"Coordinate column '{col}' has values outside [0.0, 1.0].")
            report["is_valid"] = False

    return report


def generate_dummy_submission(
    test_tiles_dir: Optional[str] = None,
    output_csv: str = "submissions/submission_dummy.csv",
    num_dummy_tiles: int = 50
) -> pd.DataFrame:
    """
    Generates a valid dummy submission file adhering strictly to competition specifications:
    - Output normalized coordinates in [0.0, 1.0]
    - Proper class balance representation
    - 50% boundary check applied
    """
    rows = []

    if test_tiles_dir and os.path.exists(test_tiles_dir):
        image_extensions = (".png", ".jpg", ".jpeg", ".tif")
        tile_files = [f for f in os.listdir(test_tiles_dir) if f.lower().endswith(image_extensions)]
        tile_ids = [os.path.splitext(f)[0] for f in tile_files]
    else:
        # Generate mock tile IDs matching the ~8,000 test tile format
        tile_ids = [f"test_tile_{i:05d}" for i in range(num_dummy_tiles)]

    # Probabilistic class distribution matching training reality:
    # FCBK: ~54.2%, Zigzag: ~42.7%, CFCBK: ~3.1%
    class_probs = [0.54, 0.43, 0.03]
    classes = ["FCBK", "Zigzag", "CFCBK"]

    for tile_id in tile_ids:
        # Roughly 64% of tiles contain kilns, 36% are kiln-free background
        if np.random.rand() > 0.36:
            # 1 to 2 kilns in tile
            num_kilns = np.random.choice([1, 2], p=[0.85, 0.15])
            for _ in range(num_kilns):
                chosen_class = np.random.choice(classes, p=class_probs)
                conf = float(np.random.uniform(0.55, 0.98))

                # Typical kiln sizes in 128x128 satellite imagery:
                # FCBK: ~40-50px length, ~20-25px width
                # Zigzag: ~35-45px length, ~18-22px width
                # CFCBK: ~28-35px diameter
                if chosen_class == "CFCBK":
                    w = np.random.uniform(26, 36)
                    h = w * np.random.uniform(0.9, 1.1)
                else:
                    w = np.random.uniform(36, 50)
                    h = np.random.uniform(18, 25)

                cx = np.random.uniform(25, 103)
                cy = np.random.uniform(25, 103)
                angle = np.random.uniform(-np.pi / 2, np.pi / 2)

                corners_px = xywhr_to_corners(cx, cy, w, h, angle)
                norm_corners = normalize_corners(corners_px, 128, 128)

                # Filter by 50% tile rule
                if passes_50_percent_edge_rule(norm_corners, tile_w=1.0, tile_h=1.0):
                    flat = norm_corners.flatten()
                    rows.append({
                        "tile_id": tile_id,
                        "class_name": chosen_class,
                        "confidence": round(conf, 4),
                        "x1": round(float(flat[0]), 6),
                        "y1": round(float(flat[1]), 6),
                        "x2": round(float(flat[2]), 6),
                        "y2": round(float(flat[3]), 6),
                        "x3": round(float(flat[4]), 6),
                        "y3": round(float(flat[5]), 6),
                        "x4": round(float(flat[6]), 6),
                        "y4": round(float(flat[7]), 6),
                    })

    df = pd.DataFrame(rows, columns=SUBMISSION_COLUMNS)

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"[+] Dummy submission written to: {output_csv} ({len(df)} predictions across {len(tile_ids)} tiles)")

    # Validation check
    val_report = validate_submission_df(df)
    if val_report["is_valid"]:
        print("[+] Submission verification PASSED: 100% valid schema and coordinate ranges.")
    else:
        print(f"[-] Submission verification FAILED: {val_report['issues']}")

    return df


def generate_yolo_submission(
    model_weights: str,
    test_images_dir: str,
    output_csv: str = "submissions/submission_yolov8n_20epochs.csv",
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.5,
    imgsz: int = 128,
    batch_size: int = 64,
    device: str = "0"
) -> pd.DataFrame:
    """
    Runs high-speed batch inference using trained YOLO-OBB model weights
    and outputs a validated competition submission file.
    """
    from pathlib import Path
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("ultralytics is not installed.")

    print(f"[*] Loading model from: {model_weights}")
    model = YOLO(model_weights)

    print(f"[*] Running inference on {test_images_dir} (conf={conf_thresh}, imgsz={imgsz}, batch={batch_size})...")
    results = model.predict(
        source=test_images_dir,
        conf=conf_thresh,
        iou=iou_thresh,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        stream=True,
        verbose=False
    )

    rows = []
    tile_count = 0

    for result in results:
        tile_count += 1
        tile_id = Path(result.path).stem

        if result.obb is not None and len(result.obb) > 0:
            classes = result.obb.cls.cpu().numpy()
            confs = result.obb.conf.cpu().numpy()
            norm_corners = result.obb.xyxyxyxyn.cpu().numpy()

            for cls_idx, conf, corners in zip(classes, confs, norm_corners):
                cls_id = int(cls_idx)
                cls_name = CLASSES.get(cls_id, "FCBK")

                # Enforce competition 50% boundary rule
                if passes_50_percent_edge_rule(corners, tile_w=1.0, tile_h=1.0):
                    clipped = np.clip(corners, 0.0, 1.0)
                    flat = clipped.flatten()
                    rows.append({
                        "tile_id": tile_id,
                        "class_name": cls_name,
                        "confidence": round(float(conf), 4),
                        "x1": round(float(flat[0]), 6),
                        "y1": round(float(flat[1]), 6),
                        "x2": round(float(flat[2]), 6),
                        "y2": round(float(flat[3]), 6),
                        "x3": round(float(flat[4]), 6),
                        "y3": round(float(flat[5]), 6),
                        "x4": round(float(flat[6]), 6),
                        "y4": round(float(flat[7]), 6),
                    })

        if tile_count % 5000 == 0:
            print(f"    Processed {tile_count:,} tiles...")

    print(f"[+] Processed {tile_count:,} test tiles, generated {len(rows):,} kiln predictions.")
    df = pd.DataFrame(rows, columns=SUBMISSION_COLUMNS)

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"[+] Saved submission to: {output_csv}")

    # Validate output schema
    val_report = validate_submission_df(df)
    if val_report["is_valid"]:
        print("[+] Submission verification PASSED: 100% valid schema and coordinate ranges.")
    else:
        print(f"[-] Submission verification WARNING: {val_report['issues']}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Inference & Generate Submission")
    parser.add_argument("--model", type=str, default=None, help="Path to trained YOLO-OBB weights")
    parser.add_argument("--test-dir", type=str, default="data/dataset/test/images", help="Test images directory")
    parser.add_argument("--output", type=str, default="submissions/submission_yolov8n_20epochs.csv", help="Submission output path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--batch", type=int, default=64, help="Inference batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device ID ('0') or 'cpu'")
    parser.add_argument("--dummy", action="store_true", help="Generate dummy submission instead of model inference")
    args = parser.parse_args()

    if args.dummy or args.model is None:
        generate_dummy_submission(test_tiles_dir=args.test_dir, output_csv=args.output)
    else:
        generate_yolo_submission(
            model_weights=args.model,
            test_images_dir=args.test_dir,
            output_csv=args.output,
            conf_thresh=args.conf,
            batch_size=args.batch,
            device=args.device
        )
