"""
overlap_analyzer.py: Tile overlap detection, data leakage prevention,
and spatial group splitting for Chimney Census Hackathon.
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Set
import numpy as np
import pandas as pd


# Geodetic constants (Sentinel-2 10m/pixel)
TILE_PIXELS = 128
OVERLAP_PIXELS = 30
STRIDE_PIXELS = TILE_PIXELS - OVERLAP_PIXELS  # 98 px
METERS_PER_PIXEL = 10.0

TILE_SIZE_METERS = TILE_PIXELS * METERS_PER_PIXEL      # 1280 m
STRIDE_METERS = STRIDE_PIXELS * METERS_PER_PIXEL          # 980 m
OVERLAP_METERS = OVERLAP_PIXELS * METERS_PER_PIXEL        # 300 m

METERS_PER_DEG_LAT = 111_320.0


def parse_tile_coords(tile_name: str) -> Tuple[float, float]:
    """
    Extracts (latitude, longitude) from tile filename or tile_id:
    e.g. '21.0635_72.8972.png' -> (21.0635, 72.8972)
    or '21.0635_72.8972' -> (21.0635, 72.8972)
    """
    name = str(tile_name)
    for ext in [".png", ".jpg", ".jpeg", ".txt"]:
        if name.lower().endswith(ext):
            name = name[:-len(ext)]
            break
    parts = name.split("_")
    if len(parts) >= 2:
        try:
            return float(parts[0]), float(parts[1])
        except ValueError:
            pass
    raise ValueError(f"Could not parse latitude and longitude from '{tile_name}'")


def get_tile_degree_dims(lat: float) -> Tuple[float, float]:
    """
    Returns tile size in degrees (d_lat, d_lon) for a given latitude.
    """
    d_lat = TILE_SIZE_METERS / METERS_PER_DEG_LAT
    meters_per_deg_lon = METERS_PER_DEG_LAT * np.cos(np.radians(lat))
    d_lon = TILE_SIZE_METERS / max(meters_per_deg_lon, 1e-4)
    return d_lat, d_lon


def analyze_split_leakage(
    train_dir: str = "data/dataset/train/images",
    val_dir: str = "data/dataset/val/images",
    sample_size: int = 5000
) -> Dict[str, float]:
    """
    Analyzes spatial overlap between training and validation tiles to detect
    cross-split data leakage due to the 30px tile overlap.
    """
    train_files = [f.name for f in Path(train_dir).glob("*.png")]
    val_files = [f.name for f in Path(val_dir).glob("*.png")]

    print(f"[*] Analyzing spatial overlap across {len(train_files):,} train tiles and {len(val_files):,} val tiles...")

    # Extract coordinates
    train_coords = np.array([parse_tile_coords(f) for f in train_files], dtype=np.float64)
    val_coords = np.array([parse_tile_coords(f) for f in val_files], dtype=np.float64)

    # Use KD-Tree for fast nearest-neighbor distance calculation
    from scipy.spatial import cKDTree

    # Convert coordinates to approximate local meters (referenced to median lat/lon)
    ref_lat = np.median(train_coords[:, 0])
    ref_lon = np.median(train_coords[:, 1])

    m_per_deg_lon = METERS_PER_DEG_LAT * np.cos(np.radians(ref_lat))

    def to_meters(coords):
        y = (coords[:, 0] - ref_lat) * METERS_PER_DEG_LAT
        x = (coords[:, 1] - ref_lon) * m_per_deg_lon
        return np.column_stack([x, y])

    train_xy = to_meters(train_coords)
    val_xy = to_meters(val_coords)

    val_tree = cKDTree(val_xy)

    # Any pair closer than TILE_SIZE_METERS (1,280m) overlaps spatially
    # Stride is 980m, overlap is 300m
    dists, indices = val_tree.query(train_xy, k=1)

    overlapping_mask = dists < (TILE_SIZE_METERS - 10)  # within 1270m
    num_overlapping_train = np.sum(overlapping_mask)
    leakage_pct = (num_overlapping_train / len(train_files)) * 100.0

    print("\n--- Spatial Overlap & Leakage Report ---")
    print(f"  Total Train Tiles: {len(train_files):,}")
    print(f"  Total Val Tiles: {len(val_files):,}")
    print(f"  Train Tiles with Val Overlap (< 1,280m): {num_overlapping_train:,} ({leakage_pct:.2f}%)")
    print(f"  Median Distance to Nearest Val Tile: {np.median(dists):.1f} meters")

    return {
        "num_train": len(train_files),
        "num_val": len(val_files),
        "num_overlapping": int(num_overlapping_train),
        "leakage_pct": float(leakage_pct)
    }


def create_spatial_block_splits(
    dataset_root: str = "data/dataset",
    block_size_km: float = 10.0,
    val_ratio: float = 0.20,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Creates a leak-free Spatial Group split by assigning geographic blocks (e.g. 10km x 10km)
    entirely to either Train or Val. This ensures zero tile overlap across splits.
    """
    train_dir = Path(dataset_root) / "train" / "images"
    val_dir = Path(dataset_root) / "val" / "images"

    all_files = list(train_dir.glob("*.png")) + list(val_dir.glob("*.png"))
    print(f"[*] Creating leak-free spatial blocks for {len(all_files):,} total tiles...")

    records = []
    for f in all_files:
        lat, lon = parse_tile_coords(f.name)
        records.append({"tile_id": f.stem, "filename": f.name, "path": str(f), "lat": lat, "lon": lon})

    df = pd.DataFrame(records)

    # Convert coordinates to km grid
    ref_lat = df["lat"].median()
    m_per_deg_lon = METERS_PER_DEG_LAT * np.cos(np.radians(ref_lat))

    y_km = (df["lat"] - ref_lat) * (METERS_PER_DEG_LAT / 1000.0)
    x_km = (df["lon"] - df["lon"].median()) * (m_per_deg_lon / 1000.0)

    # Assign block ID based on block_size_km
    df["block_x"] = np.floor(x_km / block_size_km).astype(int)
    df["block_y"] = np.floor(y_km / block_size_km).astype(int)
    df["block_id"] = df["block_x"].astype(str) + "_" + df["block_y"].astype(str)

    unique_blocks = np.array(df["block_id"].unique(), dtype=str)
    np.random.seed(random_seed)
    np.random.shuffle(unique_blocks)

    n_val_blocks = max(1, int(len(unique_blocks) * val_ratio))
    val_blocks = set(unique_blocks[:n_val_blocks])

    df["leak_free_split"] = df["block_id"].apply(lambda b: "val" if b in val_blocks else "train")

    split_counts = df["leak_free_split"].value_counts()
    print(f"[+] Spatial Block Split Generated ({block_size_km}km blocks, {len(unique_blocks)} total blocks):")
    for s, c in split_counts.items():
        print(f"    {s.upper()}: {c:,} tiles ({c / len(df) * 100:.1f}%)")

    return df


if __name__ == "__main__":
    analyze_split_leakage()
