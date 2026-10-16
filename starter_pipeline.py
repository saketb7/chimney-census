# %% [markdown]
# # Stage 1: Baseline Pipeline & Sanity Check
# **Chimney Census Hackathon (24-Hour Plan)**
#
# This notebook/script establishes the end-to-end baseline pipeline:
# 1. Directory configuration and YOLO-OBB data setup.
# 2. Polygon coordinate conversion and 50% boundary rule enforcement.
# 3. Label overlay visualization for 128x128 Sentinel-2 tiles.
# 4. Dummy & baseline submission generation with exact competition schema.

# %%
import os
import sys
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2

# Import local modules
from src.utils_obb import (
    CLASSES,
    CLASS_TO_ID,
    CLASS_COLORS,
    xywhr_to_corners,
    normalize_corners,
    denormalize_corners,
    passes_50_percent_edge_rule,
    order_corners,
    format_yolo_obb_line,
    parse_yolo_obb_line
)
from src.visualize import visualize_tile, create_synthetic_demo_data
from src.baseline_pipeline import generate_dummy_submission, validate_submission_df, SUBMISSION_COLUMNS

print("Modules imported successfully!")
print("Classes:", CLASSES)

# %% [markdown]
# ## 1. Verify Dataset Configuration (`configs/data.yaml`)

# %%
config_path = "configs/data.yaml"
with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

print("YOLO-OBB Configuration:")
for k, v in config.items():
    print(f"  {k}: {v}")

# %% [markdown]
# ## 2. Generate Synthetic Demo Data & Visualize 128x128 Kiln Annotations
# Sentinel-2 imagery (10m/px) means kilns appear as small shapes:
# - FCBK (Oval trench): ~40-50px length
# - Zigzag (Neat rectangle): ~35-45px length
# - CFCBK (Circular ring): ~28-35px diameter (Rare Class: 3.1% data, 33.3% score!)

# %%
demo_samples = create_synthetic_demo_data("data/demo")

# Visualize all 3 classes side by side
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
titles = ["FCBK (Oval Ring)", "Zigzag (Neat Rectangle)", "CFCBK (Circular - 33% Score)"]

for i, (name, _, cid, _) in enumerate(demo_samples):
    img_p = f"data/demo/images/{name}.png"
    lbl_p = f"data/demo/labels/{name}.txt"
    vis_img = visualize_tile(img_p, lbl_p, upscale_factor=2)
    # Convert BGR to RGB for matplotlib
    vis_rgb = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)
    axes[i].imshow(vis_rgb)
    axes[i].set_title(titles[i], fontsize=11, fontweight="bold")
    axes[i].axis("off")

plt.tight_layout()
plt.savefig("data/demo/montage_baseline.png", dpi=200)
print("[+] Saved montage visualization to data/demo/montage_baseline.png")

# %% [markdown]
# ## 3. Test 50% Boundary Edge Rule
# In competition rules, a boundary kiln is retained only if >= 50% of its area
# is inside the tile boundary [0, 1] x [0, 1].

# %%
# Fully inside box
box_inside = xywhr_to_corners(64, 64, 40, 20, 0.0)
norm_inside = normalize_corners(box_inside, 128, 128)
print("Box fully inside tile passes:", passes_50_percent_edge_rule(norm_inside, 1.0, 1.0))

# Edge box with >50% inside
box_edge_ok = xywhr_to_corners(120, 64, 40, 20, 0.0)
norm_edge_ok = normalize_corners(box_edge_ok, 128, 128)
print("Box centered at x=120 (majority inside) passes:", passes_50_percent_edge_rule(norm_edge_ok, 1.0, 1.0))

# Edge box with centroid outside
box_outside = xywhr_to_corners(140, 64, 40, 20, 0.0)
norm_outside = normalize_corners(box_outside, 128, 128)
print("Box centered at x=140 (majority outside) passes:", passes_50_percent_edge_rule(norm_outside, 1.0, 1.0))

# %% [markdown]
# ## 4. Generate Baseline Submission & Validate Format
# The submission file must contain normalized box corners (x1, y1 ... x4, y4) in [0, 1].

# %%
sub_file = "submissions/submission_dummy.csv"
sub_df = generate_dummy_submission(output_csv=sub_file, num_dummy_tiles=50)

print("\nSample Submission Rows:")
print(sub_df.head())

report = validate_submission_df(sub_df)
print("\nSubmission Validation Report:")
for k, v in report.items():
    print(f"  {k}: {v}")

print("\n[+] Stage 1 Baseline Pipeline executed successfully!")
