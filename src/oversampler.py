"""
oversampler.py: Custom dataset oversampler targeting the rare CFCBK class (Circular FCBK)
for Chimney Census Hackathon (Stage 3).
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter
import yaml

try:
    from src.utils_obb import CLASSES, parse_yolo_obb_line
except ImportError:
    from utils_obb import CLASSES, parse_yolo_obb_line


def scan_class_distribution(labels_dir: str = "data/dataset/train/labels") -> Tuple[Dict[int, int], Dict[str, List[int]]]:
    """
    Scans label files and returns:
    1. Overall instance count per class.
    2. Mapping of {tile_id: list of class_ids present in that tile}.
    """
    labels_path = Path(labels_dir)
    class_counts = Counter()
    tile_classes = {}

    for lf in labels_path.glob("*.txt"):
        tile_id = lf.stem
        lines = lf.read_text(encoding="utf-8").strip().splitlines()
        present = []
        for line in lines:
            if not line.strip():
                continue
            cid, _ = parse_yolo_obb_line(line)
            class_counts[cid] += 1
            present.append(cid)
        tile_classes[tile_id] = present

    return dict(class_counts), tile_classes


def generate_oversampled_train_list(
    images_dir: str = "data/dataset/train/images",
    labels_dir: str = "data/dataset/train/labels",
    output_txt: str = "data/train_oversampled.txt",
    cfcbk_multiplier: int = 5,
    random_seed: int = 42
) -> str:
    """
    Generates a train file list (train_oversampled.txt) where tiles containing the rare
    CFCBK class (class 0) are oversampled by `cfcbk_multiplier`x.
    """
    import numpy as np

    images_path = Path(images_dir)
    labels_path = Path(labels_dir)

    print(f"[*] Scanning training labels for rare class distribution...")
    class_counts, tile_classes = scan_class_distribution(labels_dir)

    print("Initial Training Class Counts:")
    for cid, cname in CLASSES.items():
        cnt = class_counts.get(cid, 0)
        print(f"  Class {cid} ({cname}): {cnt:,} instances")

    # Build list of image paths
    image_paths = []
    cfcbk_count = 0
    standard_count = 0

    all_images = list(images_path.glob("*.png"))
    for img_p in all_images:
        tile_id = img_p.stem
        classes_in_tile = tile_classes.get(tile_id, [])

        # Check if tile contains CFCBK (class 0)
        if 0 in classes_in_tile:
            cfcbk_count += 1
            # Add cfcbk_multiplier copies
            for _ in range(cfcbk_multiplier):
                image_paths.append(str(img_p.resolve()).replace("\\", "/"))
        else:
            standard_count += 1
            image_paths.append(str(img_p.resolve()).replace("\\", "/"))

    # Shuffle paths
    np.random.seed(random_seed)
    np.random.shuffle(image_paths)

    output_path = Path(output_txt)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(image_paths) + "\n", encoding="utf-8")

    total_samples = len(image_paths)
    oversampled_cfcbk = cfcbk_count * cfcbk_multiplier

    print("\n--- Oversampling Summary ---")
    print(f"  Standard/Background Tiles: {standard_count:,}")
    print(f"  Unique CFCBK Tiles: {cfcbk_count:,}")
    print(f"  CFCBK Multiplier: {cfcbk_multiplier}x (Total CFCBK appearances: {oversampled_cfcbk:,})")
    print(f"  Final Training Dataset Size: {total_samples:,} entries (written to {output_txt})")

    return str(output_path.resolve())


def create_stage3_data_yaml(
    oversampled_txt: str = "data/train_oversampled.txt",
    val_images_dir: str = "C:/Users/Namish/Desktop/Overclock/data/dataset/val/images",
    output_yaml: str = "configs/data_stage3.yaml"
) -> str:
    """
    Creates a dedicated YOLO data.yaml pointing to the oversampled training file list.
    """
    data = {
        "path": "C:/Users/Namish/Desktop/Overclock",
        "train": str(Path(oversampled_txt).resolve()).replace("\\", "/"),
        "val": val_images_dir.replace("\\", "/"),
        "nc": 3,
        "names": {
            0: "CFCBK",
            1: "FCBK",
            2: "Zigzag"
        }
    }

    out_p = Path(output_yaml)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        yaml.dump(data, f, sort_keys=False)

    print(f"[+] Stage 3 dataset config created at: {output_yaml}")
    return str(out_p.resolve())


if __name__ == "__main__":
    txt_path = generate_oversampled_train_list()
    create_stage3_data_yaml(txt_path)
