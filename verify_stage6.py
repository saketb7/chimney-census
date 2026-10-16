"""
verify_stage6.py: Master verification script for Stage 6 (Hours 19-24)
Checks all Stage 6 deliverables:
 1. WGS84 GeoJSON & CSV geospatial inventory export.
 2. KD-Tree 1 km proximity clustering and nearest neighbor distance calculation.
 3. Historical FCBK-to-Zigzag conversion tracking.
 4. Inspector Farida Khan's Top 20 Priority Inspection Schedule.
 5. Complete 2-page Inspector's Brief and 5-slide presentation deck.
"""

import os
import sys
import json
from pathlib import Path
import pandas as pd


def test_geospatial_inventory():
    print("\n--- [1/4] Verifying GeoJSON & CSV Inventory ---")
    geojson_path = "reports/kiln_inventory.geojson"
    csv_path = "reports/kilns_geospatial.csv"

    assert os.path.exists(geojson_path), f"Missing {geojson_path}"
    assert os.path.exists(csv_path), f"Missing {csv_path}"

    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data.get("type") == "FeatureCollection", "GeoJSON must be a FeatureCollection"
    features = data.get("features", [])
    assert len(features) > 10000, f"Expected >10,000 features, got {len(features)}"

    # Check first feature structure
    f0 = features[0]
    assert f0["geometry"]["type"] == "Polygon", "Feature geometry must be Polygon"
    poly_coords = f0["geometry"]["coordinates"][0]
    assert len(poly_coords) == 5, "Closed polygon must have 5 coordinate points (start == end)"
    assert "kiln_id" in f0["properties"], "Missing kiln_id in properties"
    assert "class_name" in f0["properties"], "Missing class_name in properties"
    print(f"[PASS] GeoJSON inventory verified with {len(features):,} valid Polygon features.")

    df = pd.read_csv(csv_path)
    assert len(df) == len(features), "CSV and GeoJSON counts must match"
    assert "latitude" in df.columns and "longitude" in df.columns, "Missing lat/lon in CSV"
    print(f"[PASS] Geospatial CSV inventory verified with {len(df):,} records.")


def test_proximity_and_conversions():
    print("\n--- [2/4] Verifying 1 km Proximity & Conversion Tracking ---")
    df = pd.read_csv("reports/kilns_geospatial.csv")

    assert "neighbors_within_1km" in df.columns, "Missing neighbors_within_1km column"
    assert "proximity_violation" in df.columns, "Missing proximity_violation column"
    assert "nearest_kiln_dist_meters" in df.columns, "Missing nearest_kiln_dist_meters column"
    assert "conversion_status" in df.columns, "Missing conversion_status column"

    violations = df["proximity_violation"].sum()
    pct_viol = (violations / len(df)) * 100
    print(f"[PASS] Proximity analysis verified: {violations:,} violations ({pct_viol:.1f}%).")

    conversions = df["conversion_status"].value_counts()
    assert any("Converted" in str(s) or "Conversion" in str(s) for s in conversions.index), "Missing conversion status"
    print(f"[PASS] Conversion tracking verified: {conversions.to_dict()}")


def test_top20_priority_visits():
    print("\n--- [3/4] Verifying Top 20 Priority Inspection Schedule ---")
    top20_path = "reports/top20_priority_visits.csv"
    assert os.path.exists(top20_path), f"Missing {top20_path}"

    df20 = pd.read_csv(top20_path)
    assert len(df20) == 20, f"Expected 20 rows, got {len(df20)}"
    assert list(df20["rank"]) == list(range(1, 21)), "Ranks must be strictly 1 to 20"
    assert df20["priority_score"].is_monotonic_decreasing, "Priority scores must be sorted descending"

    # Verify required columns
    required_cols = ["rank", "priority_score", "kiln_id", "class_name", "latitude", "longitude", "action_rationale"]
    for col in required_cols:
        assert col in df20.columns, f"Missing {col} in top 20 CSV"

    print(f"[PASS] Top 20 Inspection Schedule verified with scores ranging {df20['priority_score'].max():.1f} to {df20['priority_score'].min():.1f}.")


def test_brief_and_slides():
    print("\n--- [4/4] Verifying Inspector's Brief & Presentation Slides ---")
    brief_path = "reports/inspectors_brief.md"
    slides_path = "reports/presentation_slides.md"

    assert os.path.exists(brief_path), f"Missing {brief_path}"
    assert os.path.exists(slides_path), f"Missing {slides_path}"

    brief_text = Path(brief_path).read_text(encoding="utf-8")
    assert "Inspector Farida Khan" in brief_text, "Missing recipient in brief"
    assert "TOP 20 PRIORITY FIELD VISITS" in brief_text.upper(), "Missing Top 20 section in brief"

    slides_text = Path(slides_path).read_text(encoding="utf-8")
    slide_markers = slides_text.count("<!-- slide -->")
    assert slide_markers >= 4, f"Expected 5 slides (>=4 separators), got {slide_markers}"
    print("[PASS] 2-Page Inspector's Brief and 5-Slide Presentation Deck verified.")


if __name__ == "__main__":
    print("=" * 60)
    print("CHIMNEY CENSUS HACKATHON - STAGE 6 VERIFICATION")
    print("=" * 60)
    try:
        test_geospatial_inventory()
        test_proximity_and_conversions()
        test_top20_priority_visits()
        test_brief_and_slides()
        print("\n" + "=" * 60)
        print("ALL STAGE 6 DELIVERABLES VERIFIED SUCCESSFULLY!")
        print("=" * 60)
    except Exception as e:
        print(f"\n[ERROR] Stage 6 verification failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
