"""
extract_dataset.py: High-speed extraction and organization of archive.zip
into Ultralytics YOLO-OBB dataset structure.
"""

import os
import sys
import zipfile
import time
from pathlib import Path

ZIP_PATH = r"D:\package\archive.zip"
TARGET_DIR = r"C:\Users\Namish\Desktop\Overclock\data\dataset"


def extract_archive(zip_path: str = ZIP_PATH, target_dir: str = TARGET_DIR):
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Archive not found at {zip_path}")

    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    print(f"[*] Opening archive: {zip_path}")
    t0 = time.time()

    with zipfile.ZipFile(zip_path, "r") as z:
        infolist = z.infolist()
        total_files = len(infolist)
        print(f"[*] Found {total_files:,} entries in archive.")
        print(f"[*] Extracting into: {target_dir}...")

        # Extract files while mapping yolo_obb_labels to labels/ for Ultralytics YOLO
        count = 0
        for info in infolist:
            # Skip directories
            if info.is_dir():
                continue

            orig_name = info.filename
            # Destination path: also create a copy under 'labels' if it's in 'yolo_obb_labels'
            dest_file = target_path / orig_name
            dest_file.parent.mkdir(parents=True, exist_ok=True)

            # Extract original file
            with z.open(info) as src, open(dest_file, "wb") as dst:
                dst.write(src.read())

            # If it's a yolo_obb_labels file, also write to standard labels/ folder
            if "yolo_obb_labels" in orig_name:
                yolo_labels_name = orig_name.replace("yolo_obb_labels", "labels")
                yolo_dest = target_path / yolo_labels_name
                yolo_dest.parent.mkdir(parents=True, exist_ok=True)
                # Copy or write
                with z.open(info) as src, open(yolo_dest, "wb") as dst:
                    dst.write(src.read())

            count += 1
            if count % 25000 == 0 or count == total_files:
                elapsed = time.time() - t0
                pct = (count / total_files) * 100
                print(f"    Progress: {count:,} / {total_files:,} files ({pct:.1f}%) in {elapsed:.1f}s")

    t_total = time.time() - t0
    print(f"[+] Extraction completed in {t_total:.1f}s!")

    # Verify counts
    print("\n--- Dataset Summary ---")
    for split in ["train", "val", "test"]:
        img_dir = target_path / split / "images"
        lbl_dir = target_path / split / "labels"
        n_imgs = len(list(img_dir.glob("*.png"))) if img_dir.exists() else 0
        n_lbls = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
        print(f"  [{split.upper()}] Images: {n_imgs:,} | Labels: {n_lbls:,}")


if __name__ == "__main__":
    extract_archive()
