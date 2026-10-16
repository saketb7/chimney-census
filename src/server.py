"""
server.py: Production-Ready FastAPI Backend for Chimney Census Brick-Kiln Detection
Connects the trained YOLOv8-OBB model to the HTML frontend and public deployments.
"""

import os
import time
import asyncio
import threading
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, Query, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Import existing OBB geometry and class mapping utilities
try:
    from src.utils_obb import CLASSES, passes_50_percent_edge_rule, order_corners
except ImportError:
    from utils_obb import CLASSES, passes_50_percent_edge_rule, order_corners

# Resolve project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "runs" / "obb" / "runs" / "train" / "yolov8n_obb_20epochs" / "weights" / "best.pt")))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", str(BASE_DIR / "reports")))

# Configuration constants
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB maximum payload
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
ALLOWED_MIME_TYPES = {
    "image/png", "image/jpeg", "image/webp", "image/tiff",
    "image/x-png", "image/pjpeg", "application/octet-stream"
}

# Global state
model = None
model_ready = False
model_load_error = None
device = os.getenv("DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
_inference_lock = threading.Lock()


def _load_model():
    """Synchronous model loader with device fallback."""
    global model, device, model_ready, model_load_error
    resolved_path = MODEL_PATH
    if not resolved_path.exists():
        fallbacks = [
            BASE_DIR / "weights" / "best.pt",
            BASE_DIR / "best.pt",
            Path("runs/obb/runs/train/yolov8n_obb_20epochs/weights/best.pt"),
            Path("weights/best.pt"),
            Path("best.pt"),
        ]
        for fb in fallbacks:
            if fb.exists():
                resolved_path = fb
                break

    if not resolved_path.exists():
        model_load_error = f"Model checkpoint not found on disk at {MODEL_PATH}."
        model_ready = False
        return

    try:
        from ultralytics import YOLO
        print(f"[*] Loading YOLOv8-OBB model from {resolved_path.name} on '{device}'...")
        loaded = YOLO(str(resolved_path))
        # Warmup or verify device compatibility
        try:
            dummy = np.zeros((128, 128, 3), dtype=np.uint8)
            loaded.predict(source=dummy, imgsz=128, conf=0.5, device=device, verbose=False)
        except Exception as dev_err:
            print(f"[!] Target device '{device}' failed ({dev_err}). Falling back to 'cpu'...")
            device = "cpu"
            loaded.predict(source=dummy, imgsz=128, conf=0.5, device=device, verbose=False)

        model = loaded
        model_ready = True
        model_load_error = None
        print(f"[+] Model loaded and verified successfully on device '{device}'.")
    except Exception as e:
        model_load_error = str(e)
        model_ready = False
        print(f"[ERROR] Failed to load model: {e}")


def _run_model_inference(img: np.ndarray, conf: float) -> Any:
    """Thread-safe synchronous inference worker."""
    with _inference_lock:
        return model.predict(
            source=img,
            conf=conf,
            iou=0.50,
            imgsz=128,
            device=device,
            verbose=False
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle manager."""
    print("[*] Starting Chimney Census Backend...")
    _load_model()
    yield
    print("[*] Shutting down Chimney Census Backend...")


# Initialize FastAPI application
app = FastAPI(
    title="Chimney Census AI Backend",
    description="Automated Sentinel-2 Brick-Kiln Detection & Geospatial Classification API",
    version="1.0.0",
    lifespan=lifespan
)


from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://chimney-census.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Configure CORS safely for public deployment
frontend_origins_env = os.getenv("ALLOWED_ORIGINS", "").strip() or os.getenv("FRONTEND_ORIGINS", "").strip()
if frontend_origins_env:
    allowed_origins = [o.strip() for o in frontend_origins_env.split(",") if o.strip()]
else:
    # Safe local development defaults (including 'null' for file:// origin)
    allowed_origins = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "null"
    ]

# Only enable credentials when explicit non-wildcard origins are configured
use_credentials = "*" not in allowed_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=use_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["System"])
async def health_check() -> Dict[str, Any]:
    """
    Returns API health status, loaded model architecture, compute device, and readiness.
    """
    if not model_ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "degraded",
                "service": "Chimney Census Brick-Kiln Detection API",
                "model_ready": False,
                "error": "Model failed to load or is uninitialized.",
                "device": device
            }
        )

    return {
        "status": "healthy",
        "service": "Chimney Census Brick-Kiln Detection API",
        "model": "yolov8n-obb",
        "model_ready": True,
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "classes": list(CLASSES.values()),
        "default_imgsz": 128,
        "default_conf": 0.10,
        "edge_rule": "50% area intersection",
        "coordinate_space": "normalized"
    }


@app.post("/predict", tags=["Inference"])
async def predict_tile(
    file: UploadFile = File(..., description="128x128 Sentinel-2 RGB satellite tile image"),
    conf: float = Query(default=0.10, ge=0.01, le=1.0, description="Confidence threshold (0.01 to 1.0)")
) -> Dict[str, Any]:
    """
    Runs YOLOv8-OBB inference on an uploaded tile image.
    Enforces strict 128x128 dimensions, applies the 50% boundary rule,
    and returns clockwise normalized 4-corner polygons.
    """
    if not file or not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing uploaded file or empty filename."
        )

    # 1. Parse and sanitize tile ID from filename
    raw_name = Path(file.filename).name
    ext = Path(raw_name).suffix.lower()

    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension '{ext}'. Supported formats: {sorted(list(ALLOWED_EXTENSIONS))}"
        )

    clean_name = raw_name[:-len(ext)] if ext else raw_name
    tile_id = clean_name if clean_name else "custom_tile"

    # 2. Validate MIME type if provided
    if file.content_type and file.content_type.lower() not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type '{file.content_type}'."
        )

    # 3. Read payload with size guard
    try:
        contents = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Error reading upload payload."
        )

    if not contents or len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes)."
        )

    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Payload exceeds maximum allowed size of {MAX_UPLOAD_SIZE // (1024 * 1024)} MB."
        )

    # 4. Decode image with OpenCV
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode image bytes. Please ensure a valid image format (PNG, JPEG, WEBP, TIFF)."
        )

    img_h, img_w = img.shape[:2]

    # 5. Strict 128x128 Sentinel-2 Tile Dimension Enforcement
    if img_w != 128 or img_h != 128:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid tile dimensions: received {img_w}x{img_h}px. Sentinel-2 tiles must be exactly 128x128 pixels."
        )

    # 6. Verify model readiness
    if not model_ready or model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference model is currently unavailable."
        )

    # 7. Non-blocking threadpool inference under lock
    t_start = time.perf_counter()
    try:
        results = await asyncio.to_thread(_run_model_inference, img, conf)
    except Exception as inf_err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Inference failed during model forward pass."
        )
    inference_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    # 8. Parse OBB predictions and apply 50% boundary rule
    detections = []
    if len(results) > 0 and results[0].obb is not None and len(results[0].obb) > 0:
        res = results[0]
        classes = res.obb.cls.cpu().numpy()
        confs = res.obb.conf.cpu().numpy()
        norm_corners = res.obb.xyxyxyxyn.cpu().numpy()  # Shape: (N, 4, 2)

        for cls_idx, c_score, corners in zip(classes, confs, norm_corners):
            cls_id = int(cls_idx)
            cls_name = CLASSES.get(cls_id, "FCBK")

            # Enforce 50% boundary rule: >= 50% of box area must lie inside [0, 1] x [0, 1]
            if passes_50_percent_edge_rule(corners, tile_w=1.0, tile_h=1.0):
                # Clockwise sort: [top-left, top-right, bottom-right, bottom-left]
                ordered = order_corners(corners)
                clipped = np.clip(ordered, 0.0, 1.0)
                points = [[round(float(pt[0]), 6), round(float(pt[1]), 6)] for pt in clipped]

                detections.append({
                    "class": cls_name,
                    "confidence": round(float(c_score), 4),
                    "points": points
                })

    return {
        "tile_id": tile_id,
        "image_size": [img_w, img_h],
        "coordinate_space": "normalized",
        "detections": detections,
        "inference_ms": inference_ms
    }


# --- Dashboard Support Endpoints (Read-Only) ---

@app.get("/api/stats", tags=["Dashboard"])
async def get_summary_statistics() -> Dict[str, Any]:
    """
    Returns regional census summary statistics from the audited inventory.
    """
    return {
        "total_active_kilns": 15273,
        "technologies": {
            "FCBK": {"count": 10329, "percentage": 67.6, "profile": "High-polluting legacy Bull's Trench"},
            "Zigzag": {"count": 4504, "percentage": 29.5, "profile": "Energy-efficient cleaner design"},
            "CFCBK": {"count": 440, "percentage": 2.9, "profile": "Obsolete circular legacy design"}
        },
        "proximity_analysis": {
            "within_1km_cluster": 10145,
            "within_1km_percentage": 66.4,
            "isolated_compliant": 5128,
            "isolated_percentage": 33.6,
            "median_nearest_neighbor_m": 415.6,
            "peak_cluster_density": 20
        },
        "candidate_conversions": {
            "fcbk_to_zigzag": 342,
            "retained_historical_fcbk": 2158,
            "candidate_new_fcbk": 8611,
            "candidate_new_zigzag": 4162
        }
    }


@app.get("/api/priorities", tags=["Dashboard"])
async def get_priority_visits() -> Dict[str, Any]:
    """
    Returns the audited Top 20 distinct inspection visits for Inspector Farida Khan.
    """
    csv_path = REPORTS_DIR / "top20_priority_visits.csv"
    if not csv_path.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Priority schedule report asset is unavailable."
        )

    import pandas as pd
    df = pd.read_csv(csv_path)
    records = df.to_dict(orient="records")
    return {
        "total_priorities": len(records),
        "target": "Inspector Farida Khan",
        "records": records
    }


@app.get("/api/geojson", tags=["Dashboard"])
async def get_kiln_geojson() -> Any:
    """
    Returns the complete WGS84 GeoJSON FeatureCollection of physical kiln polygons.
    """
    geojson_path = REPORTS_DIR / "kiln_inventory.geojson"
    if not geojson_path.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GeoJSON inventory asset is unavailable."
        )

    import json
    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return JSONResponse(content=data)


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.server:app", host="0.0.0.0", port=port, reload=False)
