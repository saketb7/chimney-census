"""
create_background_labels.py: Creates empty .txt label files for all kiln-free
background tiles so YOLO treats them as negative samples (penalizes false positives).
"""

from pathlib import Path
import time


def ensure_background_labels(dataset_root: str = "data/dataset"):
    root = Path(dataset_root)
    t0 = time.time()
    total_created = 0

    for split in ["train", "val", "test"]:
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            continue

        imgs = {p.stem for p in img_dir.glob("*.png")}
        lbls = {p.stem for p in lbl_dir.glob("*.txt")}
        missing = imgs - lbls

        print(f"[{split.upper()}] Total images: {len(imgs):,} | Kiln labels: {len(lbls):,} | Kiln-free: {len(missing):,}")

        for stem in missing:
            (lbl_dir / f"{stem}.txt").touch()

        total_created += len(missing)

    elapsed = time.time() - t0
    print(f"[+] Created {total_created:,} empty background label files in {elapsed:.2f}s.")


if __name__ == "__main__":
    ensure_background_labels()
