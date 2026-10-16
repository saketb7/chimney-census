"""
utils_obb.py: Oriented Bounding Box (OBB) geometry and conversion utilities
for Chimney Census hackathon.
"""

from typing import List, Tuple, Union
import numpy as np

# Competition Class Definitions
CLASSES = {
    0: "CFCBK",   # Circular FCBK (Circular ring, rare critical class)
    1: "FCBK",    # Fixed Chimney Bull's Trench (Oval ring)
    2: "Zigzag"   # Zigzag design (Neat rectangle)
}
CLASS_TO_ID = {v: k for k, v in CLASSES.items()}

# Class visualization colors (BGR format for OpenCV)
CLASS_COLORS = {
    0: (0, 255, 127),  # Bright Spring Green / Pink-Violet for rare CFCBK
    1: (0, 165, 255),  # Orange for FCBK
    2: (255, 210, 0)   # Cyan-blue for Zigzag
}


def order_corners(corners: np.ndarray) -> np.ndarray:
    """
    Orders 4 corner points clockwise starting from top-left:
    [top-left, top-right, bottom-right, bottom-left].
    """
    corners = np.asarray(corners, dtype=np.float32)
    assert corners.shape == (4, 2), f"Expected shape (4, 2), got {corners.shape}"

    # Sort by sum of (x + y): smallest is top-left, largest is bottom-right
    s = corners.sum(axis=1)
    diff = np.diff(corners, axis=1)

    top_left = corners[np.argmin(s)]
    bottom_right = corners[np.argmax(s)]
    top_right = corners[np.argmin(diff)]
    bottom_left = corners[np.argmax(diff)]

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def xywhr_to_corners(cx: float, cy: float, w: float, h: float, angle_rad: float) -> np.ndarray:
    """
    Converts oriented bounding box parameters (cx, cy, w, h, angle in radians)
    into 4 corners (4, 2).
    """
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)

    hw = w / 2.0
    hh = h / 2.0

    # Local corners centered at origin
    local_corners = np.array([
        [-hw, -hh],
        [ hw, -hh],
        [ hw,  hh],
        [-hw,  hh]
    ], dtype=np.float32)

    # Rotation matrix
    R = np.array([
        [cos_a, -sin_a],
        [sin_a,  cos_a]
    ], dtype=np.float32)

    # Rotate and translate
    rotated = np.dot(local_corners, R.T)
    corners = rotated + np.array([cx, cy], dtype=np.float32)

    return order_corners(corners)


def normalize_corners(corners: np.ndarray, img_w: float = 128.0, img_h: float = 128.0, clip: bool = False) -> np.ndarray:
    """
    Normalizes corner coordinates from pixel space [0, img_w], [0, img_h] to [0.0, 1.0].
    """
    corners = np.asarray(corners, dtype=np.float32).copy()
    corners[:, 0] = corners[:, 0] / img_w
    corners[:, 1] = corners[:, 1] / img_h
    if clip:
        corners[:, 0] = np.clip(corners[:, 0], 0.0, 1.0)
        corners[:, 1] = np.clip(corners[:, 1], 0.0, 1.0)
    return corners


def denormalize_corners(corners: np.ndarray, img_w: float = 128.0, img_h: float = 128.0) -> np.ndarray:
    """
    Denormalizes corner coordinates from [0.0, 1.0] to pixel space.
    """
    corners = np.asarray(corners, dtype=np.float32).copy()
    corners[:, 0] = corners[:, 0] * img_w
    corners[:, 1] = corners[:, 1] * img_h
    return corners


def polygon_area(corners: np.ndarray) -> float:
    """
    Computes polygon area using the Shoelace formula.
    """
    x = corners[:, 0]
    y = corners[:, 1]
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def passes_50_percent_edge_rule(
    corners: np.ndarray,
    tile_w: float = 1.0,
    tile_h: float = 1.0,
    use_shapely: bool = True
) -> bool:
    """
    Enforces the competition rule:
    A kiln cut by a tile boundary only counts in that tile if >= 50% of its area
    lies inside the tile boundary [0, tile_w] x [0, tile_h].
    """
    corners = np.asarray(corners, dtype=np.float32)
    # Check if all points are inside
    inside_mask = (
        (corners[:, 0] >= 0.0) & (corners[:, 0] <= tile_w) &
        (corners[:, 1] >= 0.0) & (corners[:, 1] <= tile_h)
    )
    if np.all(inside_mask):
        return True

    # Check centroid fast approximation
    centroid_x = np.mean(corners[:, 0])
    centroid_y = np.mean(corners[:, 1])
    centroid_inside = (0.0 <= centroid_x <= tile_w) and (0.0 <= centroid_y <= tile_h)

    if not use_shapely:
        return centroid_inside

    try:
        from shapely.geometry import Polygon, box as sbox
        poly = Polygon(corners)
        if not poly.is_valid:
            poly = poly.buffer(0)
        tile_box = sbox(0.0, 0.0, tile_w, tile_h)
        inter = poly.intersection(tile_box)
        if poly.area <= 1e-7:
            return False
        return (inter.area / poly.area) >= 0.50
    except ImportError:
        return centroid_inside


def parse_yolo_obb_line(line: str) -> Tuple[int, np.ndarray]:
    """
    Parses a single YOLO-OBB annotation line:
    'class_id x1 y1 x2 y2 x3 y4'
    Returns (class_id, corners (4, 2) in normalized [0, 1]).
    """
    parts = line.strip().split()
    if len(parts) < 9:
        raise ValueError(f"Invalid YOLO-OBB line format, expected >= 9 tokens: {line}")
    cls_id = int(parts[0])
    coords = [float(p) for p in parts[1:9]]
    corners = np.array(coords, dtype=np.float32).reshape(4, 2)
    return cls_id, corners


def format_yolo_obb_line(cls_id: int, corners: np.ndarray) -> str:
    """
    Formats class ID and 4 corners into standard YOLO-OBB string:
    'class_id x1 y1 x2 y2 x3 y4'
    """
    corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    flat = corners.flatten()
    coords_str = " ".join(f"{c:.6f}" for c in flat)
    return f"{cls_id} {coords_str}"
