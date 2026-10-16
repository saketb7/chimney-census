"""
verify_stage1.py: Master verification script for Stage 1 (Hours 0-2)
Checks all Stage 1 deliverables:
 1. Directory structure and configs/data.yaml integrity.
 2. OBB coordinate transformations and 50% edge rule.
 3. Visualizer script rendering 4-corner polygons on 128x128 tiles.
 4. Baseline dummy submission generation and format validation.
"""

import os
import sys
import yaml
import numpy as np
import pandas as pd

from src.utils_obb import (
    CLASSES,
    CLASS_TO_ID,
    xywhr_to_corners,
    normalize_corners,
    denormalize_corners,
    passes_50_percent_edge_rule,
    order_corners,
    format_yolo_obb_line,
    parse_yolo_obb_line
)
from src.visualize import create_synthetic_demo_data, visualize_tile
from src.baseline_pipeline import generate_dummy_submission, validate_submission_df, SUBMISSION_COLUMNS


def test_config():
    print("\n--- [1/4] Checking configs/data.yaml ---")
    config_path = "configs/data.yaml"
    assert os.path.exists(config_path), f"Missing {config_path}"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert "names" in cfg, "Missing 'names' field in data.yaml"
    assert cfg["nc"] == 3, f"Expected nc=3, got {cfg.get('nc')}"
    assert cfg["names"][0] == "CFCBK", "Class 0 should be CFCBK"
    assert cfg["names"][1] == "FCBK", "Class 1 should be FCBK"
    assert cfg["names"][2] == "Zigzag", "Class 2 should be Zigzag"
    print(f"[PASS] configs/data.yaml is valid with {cfg['nc']} classes: {cfg['names']}")


def test_obb_geometry():
    print("\n--- [2/4] Testing OBB Geometry & 50% Edge Rule ---")
    # Test 1: Forward & inverse conversion for a centered 40x20 box
    cx, cy, w, h, angle = 64.0, 64.0, 40.0, 20.0, np.radians(30)
    corners = xywhr_to_corners(cx, cy, w, h, angle)
    assert corners.shape == (4, 2), "Corners shape must be (4, 2)"

    # Check normalization & denormalization
    norm = normalize_corners(corners, 128.0, 128.0)
    assert (norm >= 0.0).all() and (norm <= 1.0).all(), "Normalized coordinates must be in [0, 1]"
    denorm = denormalize_corners(norm, 128.0, 128.0)
    np.testing.assert_allclose(corners, denorm, atol=1e-4)

    # Test 2: Formatting & Parsing YOLO-OBB line
    line = format_yolo_obb_line(1, norm)
    cid, parsed_corners = parse_yolo_obb_line(line)
    assert cid == 1, "Class ID should match"
    np.testing.assert_allclose(norm, parsed_corners, atol=1e-5)

    # Test 3: 50% Edge Rule
    # Center box fully inside -> True
    assert passes_50_percent_edge_rule(norm, 1.0, 1.0) is True

    # Box centered well outside (e.g. centroid at 1.2, 1.2) -> False
    outside_corners = xywhr_to_corners(1.2, 1.2, 0.2, 0.1, 0.0)
    assert passes_50_percent_edge_rule(outside_corners, 1.0, 1.0) is False
    print("[PASS] OBB conversions and 50% boundary logic verified.")


def test_visualization():
    print("\n--- [3/4] Testing Tile Visualization & Demo Generation ---")
    demo_dir = "data/demo"
    create_synthetic_demo_data(demo_dir)

    vis_fcbk = os.path.join(demo_dir, "vis_fcbk.png")
    visualize_tile(
        os.path.join(demo_dir, "images/demo_fcbk.png"),
        os.path.join(demo_dir, "labels/demo_fcbk.txt"),
        vis_fcbk,
        upscale_factor=2
    )
    assert os.path.exists(vis_fcbk), "vis_fcbk.png should be generated"
    assert os.path.getsize(vis_fcbk) > 0, "Visualization output is empty"
    print(f"[PASS] Visualizations generated and saved to {demo_dir}/")


def test_submission_pipeline():
    print("\n--- [4/4] Testing Baseline Dummy Submission Generator ---")
    sub_path = "submissions/submission_dummy.csv"
    df = generate_dummy_submission(output_csv=sub_path, num_dummy_tiles=100)

    assert os.path.exists(sub_path), "Submission CSV file was not created"
    val_report = validate_submission_df(df)
    assert val_report["is_valid"], f"Validation failed: {val_report['issues']}"

    # Check column names
    assert list(df.columns) == SUBMISSION_COLUMNS, f"Columns mismatch: {df.columns}"
    print(f"[PASS] Dummy submission successfully verified ({len(df)} predictions across {df['tile_id'].nunique()} tiles).")


if __name__ == "__main__":
    print("=" * 60)
    print("CHIMNEY CENSUS HACKATHON - STAGE 1 SANITY VERIFICATION")
    print("=" * 60)
    try:
        test_config()
        test_obb_geometry()
        test_visualization()
        test_submission_pipeline()
        print("\n" + "=" * 60)
        print("ALL STAGE 1 CHECKS PASSED SUCCESSFULLY!")
        print("=" * 60)
    except Exception as e:
        print(f"\n[ERROR] Verification failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
