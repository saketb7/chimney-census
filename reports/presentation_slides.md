# CHIMNEY CENSUS HACKATHON: 5-SLIDE EXECUTIVE BRIEFING

---

<!-- slide -->

# SLIDE 1: The Challenge & Hackathon Mission
### Automated Satellite Census of South Asia's Brick Kiln Belt

* **The Problem:**
  * Brick kilns produce up to 20% of South Asia's ambient black carbon and particulate pollution ($PM_{2.5}$).
  * Ground enforcement is overwhelmed across hundreds of thousands of square kilometers.
* **The Goal:**
  * Detect, classify, and delineate oriented bounding boxes (OBB) for **FCBK**, **Zigzag**, and rare **CFCBK** kilns from $128 \times 128$ Sentinel-2 satellite imagery (10m/pixel).
* **The Competition Targets:**
  * Macro $\text{mAP@0.5}$ across all 3 classes (where rare CFCBK controls **33.3% of the score**).
  * Inference constraint: Process test imagery in **$\le 15$ minutes on a single GPU** ($\le 112.5\text{ ms/tile}$).
  * Deliver actionable geospatial intelligence and an enforcement schedule for **Inspector Farida Khan**.

---

<!-- slide -->

# SLIDE 2: AI Architecture & Pipeline Breakthroughs
### High-Precision, Ultra-Fast YOLO-OBB at 2.5 ms/Tile

* **Model Architecture:**
  * **`YOLOv8n-OBB`**: 144 layers, 3.08M parameters, ultra-compact **6.06 MB** checkpoint (`best.pt`).
  * Native oriented bounding box prediction with rotated IoU loss and angle estimation.
* **Training & Provenance:**
  * Native $128 \times 128$ pixel training for 20 epochs across 71,856 tiles.
  * Explicitly trained on **41,070 kiln-free negative background tiles** to eliminate false-alarm clutter.
* **Performance Benchmarks:**
  * **Accuracy:** **0.6302 mAP@0.5** on 23,952 held-out validation tiles (CFCBK: 0.579, FCBK: 0.622, Zigzag: 0.689).
  * **Throughput:** **2.52 ms / tile** on RTX 4060 GPU ($44.6\times$ faster than the 112.5 ms competition threshold).
  * Full 18,492 test tiles evaluated in **46.62 seconds** with zero runtime failures!

---

<!-- slide -->

# SLIDE 3: Regional Census & Technology Distribution
### 15,273 Active Kilns Mapped Across the Brick Belt

* **Geospatial Inventory:**
  * Every prediction georeferenced from tile coordinates to physical **WGS84 Lat/Lon** polygons (EPSG:4326) and exported as standard GeoJSON (`reports/kiln_inventory.geojson`).
* **Technology Breakdown:**
  * **FCBK (Bull's Trench):** **10,329 kilns (67.6%)** — Legacy high-emission continuous coal trench kilns.
  * **Zigzag (Clean Design):** **4,504 kilns (29.5%)** — Energy-efficient design with 70% lower black carbon.
  * **CFCBK (Circular Legacy):** **440 kilns (2.9%)** — Obsolete high-emission legacy kilns.
* **Key Takeaway:**
  * Traditional polluting FCBKs still account for over 70% of the active kiln inventory, underscoring an urgent need for regulatory transition support.

---

<!-- slide -->

# SLIDE 4: Spatial Cluster Violations & Conversion Tracking
### 66.4% Proximity Non-Compliance & Historical Progress

* **1 km Proximity Separation Analysis:**
  * Environmental guidelines recommend $\ge 1\text{ km}$ separation to prevent smoke plume super-position.
  * **10,145 kilns (66.4%)** operate within 1,000 meters of at least one other active kiln.
  * **Peak Cluster Density:** Up to **20 kilns within a single 1 km radius**, with median distance of **415.6 meters**.
* **Historical Conversion Tracking (Candidate Classifications):**
  * **342 kilns (2.2%)** identify as candidate FCBK $\to$ Zigzag green conversions.
  * **4,162 kilns (27.3%)** candidate newly constructed clean Zigzag facilities.
  * **2,158 kilns (14.1%)** candidate retained historical Bull's Trench kilns.
  * **8,611 kilns (56.4%)** candidate Bull's Trench kilns in sectors with no prior baseline record.

---

<!-- slide -->

# SLIDE 5: Strategic Action Plan for Inspector Farida Khan
### Top 20 Distinct Targeted Enforcement Priorities

* **Multi-Criteria Risk Scoring Model:**
  * Combines kiln technology (40 pts), cluster density (30 pts), proximity violation (15 pts), and detection confidence (15 pts).
  * Cross-tile twin predictions (<20m separation) are deduplicated so every rank is a **distinct physical kiln**.
* **Top 20 Action Highlights:**
  * **Rank 1 (`KILN_09212` @ 27.7472°N, 78.8808°E):** Score **98.8** — Legacy circular kiln inside a **9-kiln cluster**, just 39m from nearest neighbor.
  * **Ranks 5 & 8:** Immediate perimeter neighbors operating **1–4 meters** from adjacent firing boundaries.
  * **Dense Super-Clusters:** High-density kiln clusters (7–20 kilns/km²) flagged across major transport corridors.
* **Policy Directives:**
  1. Dispatch targeted drone monitoring to verified super-clusters to document operational emissions.
  2. Subsidize induced-draft blowers for historical FCBK clusters to accelerate Zigzag adoption.
  3. Deploy quarterly automated Sentinel-2 re-scans to verify technology compliance and detect seasonal firings.
