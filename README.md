# Chimney Census: Automated YOLO-OBB Brick Kiln Detection & Geospatial Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2BCU124-EE4C2C.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8--OBB-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, high-performance oriented object detection (OBB) and geospatial intelligence pipeline designed for the **Chimney Census Hackathon**. The system detects, outlines, and classifies three brick-kiln designs in 128×128 Sentinel-2 RGB satellite imagery (10m/pixel):
- **FCBK (Fixed Chimney Bull's Trench Kiln)**: High-polluting oval continuous coal trench kilns.
- **Zigzag**: Modern energy-efficient rectangular kilns with 70% lower black carbon emissions.
- **CFCBK (Circular FCBK)**: Rare legacy circular ring kilns (3.1% dataset presence, 33.3% metric weight).

---

## 1. Provenance & Validation Benchmarks

- **Model Checkpoint**: `runs/obb/runs/train/yolov8n_obb_20epochs/weights/best.pt` (6.06 MB, 144 layers, 3,083,100 parameters)
- **Input Resolution**: Native 128×128 pixels (trained at native Sentinel-2 tile scale)
- **Training Epochs & Batch**: 20 epochs, batch size 64, cosine LR decay, deterministic seed=0
- **Dataset Composition**:
  - `Train`: 71,856 tiles (47,214 kiln-bearing + 24,642 negative background tiles to penalize false alarms)
  - `Val`: 23,952 tiles (15,738 kiln-bearing + 8,214 negative background tiles)
  - `Test`: 18,492 tiles (evaluated in batch mode)
- **Official Native Validation Score (`model.val()` on Held-Out 23,952 Val Set)**:
  - **Overall mAP@0.5**: **0.6302 (63.02%)**
  - **Overall mAP@0.5:0.95**: **0.3816**
  - **Overall Precision**: **0.6333** | **Overall Recall**: **0.6313**
  - **Per-Class AP@0.5**:
    - **CFCBK (Rare Class)**: **0.5786**
    - **FCBK**: **0.6224**
    - **Zigzag**: **0.6895**

---

## 2. Environment Setup

```bash
# Clone and enter workspace
git clone <repo-url>
cd Overclock

# Install dependencies
pip install -r requirements.txt
```

---

## 3. Single Command Inference Reproduction

### Windows Native (PowerShell / Command Prompt):
```powershell
python src/inference_stage5.py --model runs/obb/runs/train/yolov8n_obb_20epochs/weights/best.pt --test-dir data/dataset/test/images --output submissions/submission_final_audited.csv --conf 0.10 --batch 64 --device 0
```

### Linux / Mac (Bash):
```bash
python src/inference_stage5.py \
  --model runs/obb/runs/train/yolov8n_obb_20epochs/weights/best.pt \
  --test-dir data/dataset/test/images \
  --output submissions/submission_final_audited.csv \
  --conf 0.10 \
  --batch 64 \
  --device 0
```

### Measured Hardware Runtime:
- **Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM), CUDA 12.4
- **Processed Tiles**: 18,492 images in **46.62 seconds**
- **Average Throughput**: **2.52 ms / tile** (44.6× faster than the hackathon 15-minute limit of 112.5 ms/tile)
- **Detections Generated**: 15,273 oriented bounding boxes across 9,970 prediction-bearing tiles

---

## 4. Submission Schema Compliance

The output CSV strictly satisfies the competition's required 11-column format:
```csv
tile_id,class,x1,y1,x2,y2,x3,y3,x4,y4,score
21.0635_72.8972,FCBK,0.484863,0.366472,0.518667,0.364024,0.531899,0.367058,0.498097,0.369506,0.5947
```
- Corner coordinates $(x_1, y_1 \dots x_4, y_4) \in [0.0, 1.0]$ are normalized and clockwise-ordered.
- Bounding boxes strictly pass the **50% edge area ratio rule** via polygon intersection.
- Validated: 100% non-degenerate quadrilaterals with zero null values.

---

## 5. Geospatial Deliverables & Inspector's Brief

Execute the geospatial analysis engine to generate real-world WGS84 coordinates, 1 km cluster density analysis, and the Inspector's Priority Visit Schedule:
```bash
python src/geospatial_engine.py
```

### Generated Deliverables:
1. `submissions/submission_final_audited.csv`: Final competition submission (15,273 rows).
2. `reports/kiln_inventory.geojson`: Standard GeoJSON FeatureCollection of all 15,273 physical kiln polygons in WGS84 (EPSG:4326).
3. `reports/kilns_geospatial.csv`: Enriched geospatial database with nearest-neighbor distances and 1 km cluster density.
4. `reports/top20_priority_visits.csv`: Ranked enforcement schedule for Inspector Farida Khan based on objective technology risk and cluster density.
5. `reports/inspectors_brief.md`: 2-page executive memorandum detailing technology distribution, uncertainty, and directives.
6. `reports/presentation_slides.md`: 5-slide executive presentation deck.
