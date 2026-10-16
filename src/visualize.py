"""
visualize.py: Label visualization script to overlay 4-corner polygons
on 128x128 Sentinel-2 tiles to verify coordinates.
"""

import os
import argparse
from typing import List, Optional, Tuple
import numpy as np
import cv2

try:
    from src.utils_obb import (
        CLASSES,
        CLASS_COLORS,
        denormalize_corners,
        parse_yolo_obb_line,
        xywhr_to_corners,
        normalize_corners,
        format_yolo_obb_line
    )
except ImportError:
    from utils_obb import (
        CLASSES,
        CLASS_COLORS,
        denormalize_corners,
        parse_yolo_obb_line,
        xywhr_to_corners,
        normalize_corners,
        format_yolo_obb_line
    )


def draw_obb(
    image: np.ndarray,
    corners: np.ndarray,
    class_name: str,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 1,
    alpha: float = 0.25
) -> np.ndarray:
    """
    Draws an oriented bounding box polygon on an image with optional translucent fill
    and class label badge.
    """
    pts = np.int32(corners).reshape((-1, 1, 2))
    overlay = image.copy()

    # Translucent polygon fill
    if alpha > 0.0:
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

    # Polygon outline
    cv2.polylines(image, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)

    # Draw small label badge at top-left corner
    tl = corners[0]
    badge_x = int(np.clip(tl[0], 0, image.shape[1] - 40))
    badge_y = int(np.clip(tl[1] - 2, 8, image.shape[0]))

    cv2.putText(
        image,
        class_name,
        (badge_x, badge_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.3,
        (0, 0, 0),
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        image,
        class_name,
        (badge_x, badge_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.3,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return image


def visualize_tile(
    image_path: str,
    label_path: Optional[str] = None,
    output_path: Optional[str] = None,
    upscale_factor: int = 2
) -> np.ndarray:
    """
    Loads a 128x128 image tile, overlays the corresponding YOLO-OBB annotations,
    optionally upscales for clear visual inspection, and saves/returns the result.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    h, w = img.shape[:2]

    if label_path and os.path.exists(label_path):
        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue
            cls_id, norm_corners = parse_yolo_obb_line(line)
            corners_px = denormalize_corners(norm_corners, img_w=w, img_h=h)
            cls_name = CLASSES.get(cls_id, f"Class_{cls_id}")
            color = CLASS_COLORS.get(cls_id, (0, 255, 0))
            draw_obb(img, corners_px, cls_name, color=color, thickness=1, alpha=0.3)

    if upscale_factor > 1:
        img = cv2.resize(img, (w * upscale_factor, h * upscale_factor), interpolation=cv2.INTER_NEAREST)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, img)
        print(f"[+] Saved visualization to: {output_path}")

    return img


def create_synthetic_demo_data(data_dir: str = "data/demo"):
    """
    Generates synthetic 128x128 Sentinel-2-style tiles with ground truth
    labels for FCBK, Zigzag, and CFCBK kilns for pipeline sanity testing.
    """
    os.makedirs(os.path.join(data_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(data_dir, "labels"), exist_ok=True)

    # 1. Tile 1: FCBK (Oval ring kiln)
    tile1 = np.full((128, 128, 3), (45, 60, 50), dtype=np.uint8)  # greenish terrain
    # Add soil noise
    noise = np.random.randint(-10, 10, (128, 128, 3), dtype=np.int16)
    tile1 = np.clip(tile1.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Draw oval trench
    cv2.ellipse(tile1, (64, 64), (22, 11), 35, 0, 360, (20, 25, 120), -1)  # reddish brick soil
    cv2.ellipse(tile1, (64, 64), (14, 5), 35, 0, 360, (40, 50, 45), -1)   # center island
    cv2.circle(tile1, (64, 64), 2, (15, 15, 15), -1)                       # chimney stack

    corners1 = xywhr_to_corners(64, 64, 46, 24, np.radians(35))
    norm_c1 = normalize_corners(corners1, 128, 128)

    # 2. Tile 2: Zigzag (Neat rectangular kiln)
    tile2 = np.full((128, 128, 3), (50, 65, 55), dtype=np.uint8)
    tile2 = np.clip(tile2.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    rect_pts = xywhr_to_corners(50, 60, 40, 20, np.radians(-25)).astype(np.int32)
    cv2.fillPoly(tile2, [rect_pts], (25, 30, 130))
    cv2.circle(tile2, (50, 60), 2, (15, 15, 15), -1)

    corners2 = xywhr_to_corners(50, 60, 40, 20, np.radians(-25))
    norm_c2 = normalize_corners(corners2, 128, 128)

    # 3. Tile 3: CFCBK (Circular ring kiln - rare class)
    tile3 = np.full((128, 128, 3), (42, 58, 48), dtype=np.uint8)
    tile3 = np.clip(tile3.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.circle(tile3, (70, 70), 16, (20, 30, 135), -1)
    cv2.circle(tile3, (70, 70), 8, (42, 58, 48), -1)
    cv2.circle(tile3, (70, 70), 2, (10, 10, 10), -1)

    corners3 = xywhr_to_corners(70, 70, 34, 34, 0.0)
    norm_c3 = normalize_corners(corners3, 128, 128)

    samples = [
        ("demo_fcbk", tile1, 0, norm_c1),
        ("demo_zigzag", tile2, 1, norm_c2),
        ("demo_cfcbk", tile3, 2, norm_c3),
    ]

    for name, img, cid, corners in samples:
        img_path = os.path.join(data_dir, "images", f"{name}.png")
        lbl_path = os.path.join(data_dir, "labels", f"{name}.txt")
        cv2.imwrite(img_path, img)
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write(format_yolo_obb_line(cid, corners) + "\n")

    print(f"[+] Synthetic demo dataset created at: {data_dir}")
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize YOLO-OBB annotations on Sentinel-2 tiles.")
    parser.add_argument("--image", type=str, help="Path to image file")
    parser.add_argument("--label", type=str, help="Path to YOLO-OBB label file")
    parser.add_argument("--output", type=str, default="demo_vis.png", help="Output path")
    parser.add_argument("--create-demo", action="store_true", help="Generate synthetic demo tiles")
    args = parser.parse_args()

    if args.create_demo or (args.image is None):
        print("[*] Running synthetic tile visualization demo...")
        create_synthetic_demo_data("data/demo")
        visualize_tile("data/demo/images/demo_fcbk.png", "data/demo/labels/demo_fcbk.txt", "data/demo/vis_fcbk.png")
        visualize_tile("data/demo/images/demo_zigzag.png", "data/demo/labels/demo_zigzag.txt", "data/demo/vis_zigzag.png")
        visualize_tile("data/demo/images/demo_cfcbk.png", "data/demo/labels/demo_cfcbk.txt", "data/demo/vis_cfcbk.png")
        print("[+] Demo visualizations generated successfully.")
    else:
        visualize_tile(args.image, args.label, args.output)
