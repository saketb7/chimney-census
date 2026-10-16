"""
augmentations.py: Exact OBB Geometric Augmentations (90/180/270 rotations and flips)
for Chimney Census Hackathon (Stage 3).
"""

from typing import Tuple, List, Optional
import numpy as np
import cv2

try:
    from src.utils_obb import order_corners, normalize_corners, denormalize_corners
except ImportError:
    from utils_obb import order_corners, normalize_corners, denormalize_corners


def flip_obb_horizontal(corners: np.ndarray) -> np.ndarray:
    """
    Applies horizontal flip to normalized corners in [0, 1]:
    x' = 1.0 - x, y' = y.
    """
    c = np.asarray(corners, dtype=np.float32).copy()
    c[:, 0] = 1.0 - c[:, 0]
    return order_corners(c)


def flip_obb_vertical(corners: np.ndarray) -> np.ndarray:
    """
    Applies vertical flip to normalized corners in [0, 1]:
    x' = x, y' = 1.0 - y.
    """
    c = np.asarray(corners, dtype=np.float32).copy()
    c[:, 1] = 1.0 - c[:, 1]
    return order_corners(c)


def rotate_obb_90(corners: np.ndarray) -> np.ndarray:
    """
    Applies 90 degrees clockwise rotation to normalized corners:
    x' = 1.0 - y, y' = x.
    """
    c = np.asarray(corners, dtype=np.float32).copy()
    new_x = 1.0 - c[:, 1]
    new_y = c[:, 0]
    rotated = np.column_stack([new_x, new_y])
    return order_corners(rotated)


def rotate_obb_180(corners: np.ndarray) -> np.ndarray:
    """
    Applies 180 degrees rotation to normalized corners:
    x' = 1.0 - x, y' = 1.0 - y.
    """
    c = np.asarray(corners, dtype=np.float32).copy()
    c[:, 0] = 1.0 - c[:, 0]
    c[:, 1] = 1.0 - c[:, 1]
    return order_corners(c)


def rotate_obb_270(corners: np.ndarray) -> np.ndarray:
    """
    Applies 270 degrees clockwise (90 deg counter-clockwise) rotation to normalized corners:
    x' = y, y' = 1.0 - x.
    """
    c = np.asarray(corners, dtype=np.float32).copy()
    new_x = c[:, 1]
    new_y = 1.0 - c[:, 0]
    rotated = np.column_stack([new_x, new_y])
    return order_corners(rotated)


def augment_tile(
    image: np.ndarray,
    boxes: List[Tuple[int, np.ndarray]],
    mode: str = "rot90"
) -> Tuple[np.ndarray, List[Tuple[int, np.ndarray]]]:
    """
    Applies simultaneous image and OBB coordinate transform.
    Modes: 'rot90', 'rot180', 'rot270', 'fliph', 'flipv'
    """
    aug_boxes = []

    if mode == "rot90":
        aug_img = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        for cid, corners in boxes:
            aug_boxes.append((cid, rotate_obb_90(corners)))
    elif mode == "rot180":
        aug_img = cv2.rotate(image, cv2.ROTATE_180)
        for cid, corners in boxes:
            aug_boxes.append((cid, rotate_obb_180(corners)))
    elif mode == "rot270":
        aug_img = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        for cid, corners in boxes:
            aug_boxes.append((cid, rotate_obb_270(corners)))
    elif mode == "fliph":
        aug_img = cv2.flip(image, 1)
        for cid, corners in boxes:
            aug_boxes.append((cid, flip_obb_horizontal(corners)))
    elif mode == "flipv":
        aug_img = cv2.flip(image, 0)
        for cid, corners in boxes:
            aug_boxes.append((cid, flip_obb_vertical(corners)))
    else:
        raise ValueError(f"Unknown augmentation mode: {mode}")

    return aug_img, aug_boxes
