"""
geospatial_engine.py: Geospatial Analysis Engine for Chimney Census Hackathon (Stage 6).
Handles:
 1. Tile pixel to real-world WGS84 Lat/Lon coordinate transformation & GeoJSON export.
 2. KD-Tree 1 km spatial proximity check (environmental separation regulation).
 3. Historical FCBK vs. Current Zigzag conversion tracking.
 4. Multi-criteria Priority Scoring for Inspector Farida Khan's Top 20 Field Visits.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, Point, mapping

try:
    from src.overlap_analyzer import parse_tile_coords, METERS_PER_DEG_LAT
except ImportError:
    from overlap_analyzer import parse_tile_coords, METERS_PER_DEG_LAT


# Geodetic constants for Sentinel-2 10m/px
TILE_METERS = 1280.0  # 128 px * 10 m/px


def tile_corners_to_wgs84(
    tile_name: str,
    norm_corners: np.ndarray
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """
    Converts 4 normalized corner coordinates [0, 1] within a tile to WGS84 Lat/Lon coordinates.
    Returns:
      (polygon_lon_lat_coords: (4, 2) array [[lon, lat], ...], centroid: (lat, lon))
    """
    tile_lat, tile_lon = parse_tile_coords(tile_name)

    # 1280 meters in degrees
    d_lat = TILE_METERS / METERS_PER_DEG_LAT
    m_per_deg_lon = METERS_PER_DEG_LAT * np.cos(np.radians(tile_lat))
    d_lon = TILE_METERS / max(m_per_deg_lon, 1e-4)

    # Map normalized corners: x is East (lon +), y is South (lat -)
    lons = tile_lon + (norm_corners[:, 0] * d_lon)
    lats = tile_lat - (norm_corners[:, 1] * d_lat)

    geo_corners = np.column_stack([lons, lats])
    centroid_lat = float(np.mean(lats))
    centroid_lon = float(np.mean(lons))

    return geo_corners, (centroid_lat, centroid_lon)


def build_geospatial_inventory(
    submission_csv: str = "submissions/submission_stage5_final.csv",
    output_geojson: str = "reports/kiln_inventory.geojson",
    output_csv: str = "reports/kilns_geospatial.csv"
) -> pd.DataFrame:
    """
    Parses submission CSV and maps all detected kilns to physical Lat/Lon coordinates,
    exporting both CSV and standard GeoJSON FeatureCollection.
    """
    print(f"[*] Loading detections from: {submission_csv}")
    df = pd.read_csv(submission_csv)

    features = []
    records = []

    for idx, row in df.iterrows():
        tile_id = row["tile_id"]
        cname = row["class_name"]
        conf = row["confidence"]

        norm_corners = np.array([
            [row["x1"], row["y1"]],
            [row["x2"], row["y2"]],
            [row["x3"], row["y3"]],
            [row["x4"], row["y4"]]
        ], dtype=np.float32)

        geo_corners, (c_lat, c_lon) = tile_corners_to_wgs84(tile_id, norm_corners)

        kiln_id = f"KILN_{idx:05d}_{tile_id}"

        # Closed polygon for GeoJSON (5 points: start == end)
        closed_poly_coords = geo_corners.tolist() + [geo_corners[0].tolist()]

        feature = {
            "type": "Feature",
            "id": kiln_id,
            "geometry": {
                "type": "Polygon",
                "coordinates": [closed_poly_coords]
            },
            "properties": {
                "kiln_id": kiln_id,
                "tile_id": tile_id,
                "class_name": cname,
                "confidence": float(conf),
                "latitude": round(c_lat, 6),
                "longitude": round(c_lon, 6)
            }
        }
        features.append(feature)

        records.append({
            "kiln_id": kiln_id,
            "tile_id": tile_id,
            "class_name": cname,
            "confidence": conf,
            "latitude": round(c_lat, 6),
            "longitude": round(c_lon, 6),
            "x1_lon": round(geo_corners[0, 0], 6), "y1_lat": round(geo_corners[0, 1], 6),
            "x2_lon": round(geo_corners[1, 0], 6), "y2_lat": round(geo_corners[1, 1], 6),
            "x3_lon": round(geo_corners[2, 0], 6), "y3_lat": round(geo_corners[2, 1], 6),
            "x4_lon": round(geo_corners[3, 0], 6), "y4_lat": round(geo_corners[3, 1], 6),
        })

    geo_df = pd.DataFrame(records)

    # Save CSV
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    geo_df.to_csv(output_csv, index=False)
    print(f"[+] Saved geospatial inventory to: {output_csv} ({len(geo_df):,} kilns)")

    # Save GeoJSON
    geojson_data = {
        "type": "FeatureCollection",
        "name": "ChimneyCensus_Kiln_Inventory",
        "features": features
    }
    with open(output_geojson, "w", encoding="utf-8") as f:
        json.dump(geojson_data, f, indent=2)
    print(f"[+] Saved GeoJSON inventory to: {output_geojson}")

    return geo_df


def perform_proximity_analysis(
    geo_df: pd.DataFrame,
    threshold_meters: float = 1000.0
) -> pd.DataFrame:
    """
    Uses KD-Tree spatial distance calculations to flag all kilns operating
    within 1,000 meters of another kiln (environmental cluster violation).
    """
    print(f"[*] Executing KD-Tree 1 km proximity analysis on {len(geo_df):,} kilns...")
    coords = geo_df[["latitude", "longitude"]].values

    # Convert coordinates to local Cartesian meters relative to median
    ref_lat = np.median(coords[:, 0])
    ref_lon = np.median(coords[:, 1])
    m_per_deg_lon = METERS_PER_DEG_LAT * np.cos(np.radians(ref_lat))

    y_m = (coords[:, 0] - ref_lat) * METERS_PER_DEG_LAT
    x_m = (coords[:, 1] - ref_lon) * m_per_deg_lon
    xy_meters = np.column_stack([x_m, y_m])

    tree = cKDTree(xy_meters)

    # Query neighbors within threshold_meters (k=50 to get cluster density)
    neighbors_list = tree.query_ball_point(xy_meters, r=threshold_meters)

    # Each point finds at least itself (count >= 1)
    cluster_counts = [len(n) - 1 for n in neighbors_list]  # other kilns within 1km
    has_violation = [cnt > 0 for cnt in cluster_counts]

    # Find nearest neighbor distance
    dists, _ = tree.query(xy_meters, k=2)  # k=1 is self (dist=0), k=2 is nearest neighbor
    nearest_dist_m = dists[:, 1]

    geo_df["neighbors_within_1km"] = cluster_counts
    geo_df["proximity_violation"] = has_violation
    geo_df["nearest_kiln_dist_meters"] = np.round(nearest_dist_m, 1)

    num_violations = sum(has_violation)
    pct_violations = (num_violations / len(geo_df)) * 100.0
    print("\n--- 1 km Spatial Proximity Report ---")
    print(f"  Total Kilns Analyzed:                     {len(geo_df):,}")
    print(f"  Kilns Operating Within 1 km of Another:   {num_violations:,} ({pct_violations:.1f}%)")
    print(f"  Isolated / Compliant Kilns (> 1 km apart): {len(geo_df) - num_violations:,} ({100.0 - pct_violations:.1f}%)")
    print(f"  Max Cluster Density:                      {max(cluster_counts)} kilns within 1 km")
    print(f"  Median Nearest Kiln Distance:             {np.median(nearest_dist_m):.1f} meters")

    return geo_df


def track_historical_conversions(
    current_df: pd.DataFrame,
    historical_labels_dir: str = "data/dataset/train/labels"
) -> pd.DataFrame:
    """
    Compares historical baseline FCBK labels against current detections
    to track FCBK-to-Zigzag green conversions and unregistered new kilns.
    """
    print(f"[*] Running conversion tracking against historical registry in {historical_labels_dir}...")
    hist_path = Path(historical_labels_dir)

    # Load historical FCBK locations
    hist_records = []
    for lf in hist_path.glob("*.txt"):
        lines = lf.read_text(encoding="utf-8").strip().splitlines()
        for line in lines:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) >= 9 and parts[0] == "1":  # Class 1 is FCBK
                coords = [float(p) for p in parts[1:9]]
                norm_corners = np.array(coords, dtype=np.float32).reshape(4, 2)
                _, (c_lat, c_lon) = tile_corners_to_wgs84(lf.stem, norm_corners)
                hist_records.append((c_lat, c_lon))

    print(f"[*] Loaded {len(hist_records):,} historical FCBK reference records.")

    if len(hist_records) > 0:
        hist_coords = np.array(hist_records)
        ref_lat = np.median(hist_coords[:, 0])
        ref_lon = np.median(hist_coords[:, 1])
        m_per_deg_lon = METERS_PER_DEG_LAT * np.cos(np.radians(ref_lat))

        hist_xy = np.column_stack([
            (hist_coords[:, 1] - ref_lon) * m_per_deg_lon,
            (hist_coords[:, 0] - ref_lat) * METERS_PER_DEG_LAT
        ])
        hist_tree = cKDTree(hist_xy)

        curr_coords = current_df[["latitude", "longitude"]].values
        curr_xy = np.column_stack([
            (curr_coords[:, 1] - ref_lon) * m_per_deg_lon,
            (curr_coords[:, 0] - ref_lat) * METERS_PER_DEG_LAT
        ])

        # Match current detections to historical within 150m (approx tile kiln footprint)
        dists, _ = hist_tree.query(curr_xy, k=1)
        matched_history = dists < 150.0  # within 150m
    else:
        matched_history = np.zeros(len(current_df), dtype=bool)

    current_df["matched_historical_fcbk"] = matched_history

    status_list = []
    for _, row in current_df.iterrows():
        cname = row["class_name"]
        is_hist = row["matched_historical_fcbk"]

        if is_hist and cname == "Zigzag":
            status_list.append("Candidate Conversion (FCBK -> Zigzag)")
        elif is_hist and cname in ["FCBK", "CFCBK"]:
            status_list.append("Candidate Retained FCBK (Historical)")
        elif not is_hist and cname in ["FCBK", "CFCBK"]:
            status_list.append("Candidate New FCBK (No Hist. Colocation)")
        else:
            status_list.append("Candidate New Zigzag")

    current_df["conversion_status"] = status_list
    counts = current_df["conversion_status"].value_counts()

    print("\n--- Conversion Tracking Summary (Candidate Classifications) ---")
    for s, c in counts.items():
        print(f"  {s:<42}: {c:,} kilns ({c / len(current_df) * 100:.1f}%)")

    return current_df


def rank_top20_priority_visits(
    geo_df: pd.DataFrame,
    output_csv: str = "reports/top20_priority_visits.csv"
) -> pd.DataFrame:
    """
    Ranks field inspection visits for Inspector Farida Khan based on:
    - High-polluting technology profile (CFCBK/FCBK: up to 40 pts)
    - Cluster density / spatial proximity violations (up to 30 pts)
    - Proximity to nearest neighboring kiln (up to 15 pts)
    - Detection confidence (up to 15 pts)
    Deduplicates cross-tile twin detections so Top 20 contains distinct physical kilns.
    """
    print(f"[*] Calculating priority scores for Inspector Farida Khan...")
    scores = []
    reasons = []

    for _, row in geo_df.iterrows():
        score = 0.0
        reason_parts = []

        # 1. Kiln Technology Weight (40 pts max)
        cname = row["class_name"]
        status = row.get("conversion_status", "")

        if cname == "CFCBK":
            score += 40.0
            reason_parts.append("Rare legacy Circular FCBK (high emissions)")
        elif cname == "FCBK":
            score += 35.0
            reason_parts.append("Bull's Trench FCBK (unabated emissions)")
        else:
            score += 5.0
            reason_parts.append("Zigzag technology (lower emissions)")

        # 2. Cluster density within 1km (30 pts max)
        neighbors = row.get("neighbors_within_1km", 0)
        cluster_score = min(30.0, neighbors * 6.0)
        score += cluster_score
        if neighbors >= 3:
            reason_parts.append(f"High-density cluster ({neighbors} kilns within 1km)")
        elif neighbors > 0:
            reason_parts.append(f"Cluster ({neighbors} kilns within 1km)")

        # 3. Proximity distance to nearest neighbor (15 pts max)
        nearest_d = row.get("nearest_kiln_dist_meters", 1500.0)
        if nearest_d < 300.0:
            score += 15.0
            reason_parts.append(f"Immediate proximity ({nearest_d:.0f}m from neighbor)")
        elif nearest_d < 600.0:
            score += 10.0
            reason_parts.append(f"Proximity ({nearest_d:.0f}m from neighbor)")
        elif nearest_d < 1000.0:
            score += 5.0

        # 4. Model Confidence (15 pts max)
        conf = row["confidence"]
        score += conf * 15.0
        reason_parts.append(f"Confidence {conf:.2f}")

        scores.append(round(score, 2))
        reasons.append("; ".join(reason_parts))

    geo_df["priority_score"] = scores
    geo_df["action_rationale"] = reasons

    # Sort descending by priority score
    ranked_df = geo_df.sort_values(by="priority_score", ascending=False).reset_index(drop=True)

    # Deduplicate cross-tile twin predictions (<20m separation)
    selected_indices = []
    selected_coords = []
    for idx, row in ranked_df.iterrows():
        lat, lon = row["latitude"], row["longitude"]
        is_dup = False
        for s_lat, s_lon in selected_coords:
            d_lat = (lat - s_lat) * METERS_PER_DEG_LAT
            d_lon = (lon - s_lon) * (METERS_PER_DEG_LAT * np.cos(np.radians(lat)))
            dist_m = np.sqrt(d_lat**2 + d_lon**2)
            if dist_m < 20.0:
                is_dup = True
                break
        if not is_dup:
            selected_indices.append(idx)
            selected_coords.append((lat, lon))
        if len(selected_indices) == 20:
            break

    top20 = ranked_df.loc[selected_indices].copy().reset_index(drop=True)
    top20["rank"] = range(1, len(top20) + 1)

    # Reorder display columns
    cols = [
        "rank", "priority_score", "kiln_id", "class_name", "confidence",
        "latitude", "longitude", "neighbors_within_1km", "nearest_kiln_dist_meters",
        "conversion_status", "action_rationale"
    ]
    top20_display = top20[cols]

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    top20_display.to_csv(output_csv, index=False)
    print(f"\n[+] Top 20 Priority Inspection Schedule saved to: {output_csv}")

    print("\n" + "=" * 90)
    print("TOP 20 DISTINCT INSPECTION VISITS FOR INSPECTOR FARIDA KHAN")
    print("=" * 90)
    for _, r in top20_display.iterrows():
        print(f"Rank {r['rank']:<2} | Score {r['priority_score']:<5.1f} | {r['class_name']:<6} (conf {r['confidence']:.2f}) | Lat/Lon: ({r['latitude']:.4f}, {r['longitude']:.4f}) | {r['neighbors_within_1km']} neighbors | {r['action_rationale']}")
    print("=" * 90)

    return top20_display


def run_full_stage6_geospatial_pipeline(
    submission_csv: str = "submissions/submission_stage5_final.csv"
):
    """
    Executes the entire Stage 6 Geospatial Analysis Workflow:
    Mapping -> Proximity Check -> Conversion Tracking -> Top 20 Ranking.
    """
    geo_df = build_geospatial_inventory(submission_csv=submission_csv)
    geo_df = perform_proximity_analysis(geo_df, threshold_meters=1000.0)
    geo_df = track_historical_conversions(geo_df)
    top20 = rank_top20_priority_visits(geo_df)

    # Save final enriched geospatial dataset
    geo_df.to_csv("reports/kilns_geospatial.csv", index=False)
    print("[+] Enriched geospatial dataset updated at: reports/kilns_geospatial.csv")

    return geo_df, top20


if __name__ == "__main__":
    run_full_stage6_geospatial_pipeline()
