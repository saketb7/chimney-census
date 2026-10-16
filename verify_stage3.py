"""
verify_stage3.py: Master verification script for Stage 3 (Hours 5-10)
Checks all Stage 3 deliverables:
 1. Rare-class CFCBK oversampling pipeline and data_stage3.yaml.
 2. OBB geometric augmentations (90/180/270 rotations and flips).
 3. Hyperparameter configuration for high-resolution upscaling (imgsz=256).
"""

import os
import sys
import yaml
import numpy as np
import cv2

from src.utils_obb import xywhr_to_corners, normalize_corners, polygon_area
from src.augmentations import (
    rotate_obb_90,
    rotate_obb_180,
    rotate_obb_270,
    flip_obb_horizontal,
    flip_obb_vertical,
    augment_tile
)
from src.oversampler import (
    scan_class_distribution,
    generate_oversampled_train_list,
    create_stage3_data_yaml
)


def test_oversampling():
    print("\n--- [1/3] Testing Rare-Class Oversampling Pipeline ---")
    txt_path = generate_oversampled_train_list(
        output_txt="data/train_oversampled.txt",
        cfcbk_multiplier=5
    )
    assert os.path.exists(txt_path), f"File {txt_path} not found"

    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    assert len(lines) > 71856, "Oversampled dataset must have more entries than original"
    print(f"[PASS] Oversampled file list created with {len(lines):,} entries.")

    yaml_path = create_stage3_data_yaml(
        oversampled_txt=txt_path,
        output_yaml="configs/data_stage3.yaml"
    )
    assert os.path.exists(yaml_path), f"File {yaml_path} not found"
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["nc"] == 3, "Expected 3 classes"
    assert cfg["names"][0] == "CFCBK", "Class 0 must be CFCBK"
    print("[PASS] configs/data_stage3.yaml generated and validated.")


def test_augmentations_geometry():
    print("\n--- [2/3] Testing OBB Rotations and Flips Geometry ---")
    # Base box: centered at (0.5, 0.5), width 0.3, height 0.15, angle 25 deg
    cx, cy, w, h = 0.5, 0.5, 0.3, 0.15
    base_box = xywhr_to_corners(cx, cy, w, h, np.radians(25))
    orig_area = polygon_area(base_box)

    # 1. Rot90
    r90 = rotate_obb_90(base_box)
    assert (r90 >= 0.0).all() and (r90 <= 1.0).all(), "r90 out of [0, 1]"
    assert abs(polygon_area(r90) - orig_area) < 1e-5, "r90 area must match original"

    # 2. Rot180
    r180 = rotate_obb_180(base_box)
    assert (r180 >= 0.0).all() and (r180 <= 1.0).all(), "r180 out of [0, 1]"
    assert abs(polygon_area(r180) - orig_area) < 1e-5, "r180 area must match original"

    # 3. Rot270
    r270 = rotate_obb_270(base_box)
    assert (r270 >= 0.0).all() and (r270 <= 1.0).all(), "r270 out of [0, 1]"
    assert abs(polygon_area(r270) - orig_area) < 1e-5, "r270 area must match original"

    # 4. Flip H & V
    fh = flip_obb_horizontal(base_box)
    fv = flip_obb_vertical(base_box)
    assert abs(polygon_area(fh) - orig_area) < 1e-5, "Horizontal flip area must match"
    assert abs(polygon_area(fv) - orig_area) < 1e-5, "Vertical flip area must match"

    # Test full tile augmentation
    dummy_img = np.zeros((128, 128, 3), dtype=np.uint8)
    aug_img, aug_boxes = augment_tile(dummy_img, [(0, base_box)], mode="rot90")
    assert aug_img.shape == (128, 128, 3), "Augmented image shape must match"
    assert len(aug_boxes) == 1, "Must have 1 augmented box"
    print("[PASS] All 90/180/270 rotations and horizontal/vertical flips preserve coordinates and area.")


def test_hyp_config():
    print("\n--- [3/3] Testing Stage 3 Hyperparameters Config ---")
    hyp_path = "configs/hyp_stage3.yaml"
    assert os.path.exists(hyp_path), f"Missing {hyp_path}"
    with open(hyp_path, "r", encoding="utf-8") as f:
        hyp = yaml.safe_load(f)

    assert hyp.get("degrees") == 180.0, "degrees should be 180.0 for full rotation invariance"
    assert hyp.get("fliplr") == 0.5, "fliplr should be 0.5"
    assert hyp.get("flipud") == 0.5, "flipud should be 0.5"
    assert hyp.get("mosaic") == 1.0, "mosaic should be enabled"
    print("[PASS] configs/hyp_stage3.yaml verified.")


if __name__ == "__main__":
    print("=" * 60)
    print("CHIMNEY CENSUS HACKATHON - STAGE 3 VERIFICATION")
    print("=" * 60)
    try:
        test_oversampling()
        test_augmentations_geometry()
        test_hyp_config()
        print("\n" + "=" * 60)
        print("ALL STAGE 3 CHECKS PASSED SUCCESSFULLY!")
        print("=" * 60)
    except Exception as e:
        print(f"\n[ERROR] Stage 3 verification failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
