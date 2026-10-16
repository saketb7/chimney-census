"""
tests/test_api.py: Comprehensive 15-Scenario Automated Test Suite
Validates the Chimney Census FastAPI backend for public deployment and hackathon evaluation.
"""

import os
import io
import cv2
import json
import unittest
import numpy as np
import concurrent.futures
from pathlib import Path
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient
from src.server import app, _run_model_inference

# Paths to genuine test assets
TEST_TILE_PATH = Path("data/dataset/test/images/21.0635_72.8972.png")
ZERO_DET_TILE_PATH = Path("data/dataset/test/images/20.1749_72.7295.png")


class TestChimneyCensusAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        # Enter app lifespan context to initialize model once
        cls._lifespan_cm = cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    # 1. Health & readiness endpoints
    def test_01_health_and_readiness(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_ready"])
        self.assertIn("device", data)
        self.assertEqual(data["classes"], ["CFCBK", "FCBK", "Zigzag"])
        self.assertEqual(data["default_imgsz"], 128)
        self.assertEqual(data["coordinate_space"], "normalized")

    # 2. Valid image upload & full prediction response schema
    def test_02_valid_prediction_schema(self):
        self.assertTrue(TEST_TILE_PATH.exists(), f"Missing test tile {TEST_TILE_PATH}")
        with open(TEST_TILE_PATH, "rb") as f:
            res = self.client.post("/predict", files={"file": (TEST_TILE_PATH.name, f.read(), "image/png")})

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("tile_id", data)
        self.assertIn("image_size", data)
        self.assertIn("coordinate_space", data)
        self.assertIn("detections", data)
        self.assertIn("inference_ms", data)

        self.assertEqual(data["coordinate_space"], "normalized")
        self.assertIsInstance(data["inference_ms"], (int, float))
        self.assertGreater(data["inference_ms"], 0)

        # Check detection structure
        self.assertGreater(len(data["detections"]), 0)
        det = data["detections"][0]
        self.assertIn(det["class"], ["FCBK", "Zigzag", "CFCBK"])
        self.assertGreaterEqual(det["confidence"], 0.0)
        self.assertLessEqual(det["confidence"], 1.0)
        self.assertEqual(len(det["points"]), 4)
        for pt in det["points"]:
            self.assertEqual(len(pt), 2)
            self.assertGreaterEqual(pt[0], 0.0)
            self.assertLessEqual(pt[0], 1.0)
            self.assertGreaterEqual(pt[1], 0.0)
            self.assertLessEqual(pt[1], 1.0)

    # 3. Correct tile ID and image dimensions
    def test_03_tile_id_and_dimensions(self):
        with open(TEST_TILE_PATH, "rb") as f:
            res = self.client.post("/predict", files={"file": ("21.0635_72.8972.png", f.read(), "image/png")})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["tile_id"], "21.0635_72.8972")
        self.assertEqual(data["image_size"], [128, 128])

        # Test fallback on custom name
        with open(TEST_TILE_PATH, "rb") as f:
            res2 = self.client.post("/predict", files={"file": ("unnamed_satellite.jpg", f.read(), "image/jpeg")})
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.json()["tile_id"], "unnamed_satellite")

    # 4. Confidence parameter validation
    def test_04_confidence_parameter_validation(self):
        with open(TEST_TILE_PATH, "rb") as f:
            img_bytes = f.read()

        # Valid conf 0.50
        res = self.client.post("/predict?conf=0.50", files={"file": ("tile.png", img_bytes, "image/png")})
        self.assertEqual(res.status_code, 200)

        # Invalid conf > 1.0 -> 422 Unprocessable Entity
        res_high = self.client.post("/predict?conf=1.5", files={"file": ("tile.png", img_bytes, "image/png")})
        self.assertEqual(res_high.status_code, 422)

        # Invalid conf < 0.01 -> 422 Unprocessable Entity
        res_low = self.client.post("/predict?conf=0.001", files={"file": ("tile.png", img_bytes, "image/png")})
        self.assertEqual(res_low.status_code, 422)

    # 5. Empty upload rejection
    def test_05_empty_upload(self):
        res = self.client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
        self.assertEqual(res.status_code, 400)
        self.assertIn("0 bytes", res.json()["detail"])

    # 6. Corrupted image rejection
    def test_06_corrupted_image(self):
        res = self.client.post("/predict", files={"file": ("corrupt.png", b"NOT_A_VALID_IMAGE_DATA", "image/png")})
        self.assertEqual(res.status_code, 400)
        self.assertIn("Could not decode image bytes", res.json()["detail"])

    # 7. Unsupported media type
    def test_07_unsupported_media_type(self):
        res = self.client.post("/predict", files={"file": ("script.exe", b"binarydata", "application/x-msdownload")})
        self.assertEqual(res.status_code, 415)
        self.assertIn("Unsupported", res.json()["detail"])

    # 8. Invalid tile dimensions (rejection of non-128x128 images)
    def test_08_invalid_tile_dimensions(self):
        # Create a 256x256 image
        img_256 = np.zeros((256, 256, 3), dtype=np.uint8)
        _, enc = cv2.imencode(".png", img_256)
        res = self.client.post("/predict", files={"file": ("tile_256.png", enc.tobytes(), "image/png")})
        self.assertEqual(res.status_code, 400)
        self.assertIn("must be exactly 128x128 pixels", res.json()["detail"])

        # Create a 64x64 image
        img_64 = np.zeros((64, 64, 3), dtype=np.uint8)
        _, enc_64 = cv2.imencode(".png", img_64)
        res_64 = self.client.post("/predict", files={"file": ("tile_64.png", enc_64.tobytes(), "image/png")})
        self.assertEqual(res_64.status_code, 400)
        self.assertIn("must be exactly 128x128 pixels", res_64.json()["detail"])

    # 9. Real image with zero detections
    def test_09_zero_detections_real_tile(self):
        self.assertTrue(ZERO_DET_TILE_PATH.exists(), f"Missing zero detection tile {ZERO_DET_TILE_PATH}")
        with open(ZERO_DET_TILE_PATH, "rb") as f:
            res = self.client.post("/predict?conf=0.25", files={"file": (ZERO_DET_TILE_PATH.name, f.read(), "image/png")})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["detections"], [])
        self.assertEqual(data["image_size"], [128, 128])
        self.assertEqual(data["coordinate_space"], "normalized")

    # 10. Missing model or geospatial assets
    def test_10_missing_assets_error_handling(self):
        with patch("src.server.model_ready", False):
            res_health = self.client.get("/health")
            self.assertEqual(res_health.status_code, 503)
            self.assertEqual(res_health.json()["status"], "degraded")

        with patch("src.server.REPORTS_DIR", Path("non_existent_reports_directory")):
            res_prio = self.client.get("/api/priorities")
            self.assertEqual(res_prio.status_code, 503)

            res_geo = self.client.get("/api/geojson")
            self.assertEqual(res_geo.status_code, 503)

    # 11. Statistics, priorities, and GeoJSON endpoint structures
    def test_11_dashboard_endpoints(self):
        # /api/stats
        res_stats = self.client.get("/api/stats")
        self.assertEqual(res_stats.status_code, 200)
        stats = res_stats.json()
        self.assertEqual(stats["total_active_kilns"], 15273)
        self.assertIn("technologies", stats)
        self.assertIn("proximity_analysis", stats)
        self.assertIn("candidate_conversions", stats)

        # /api/priorities
        res_prio = self.client.get("/api/priorities")
        self.assertEqual(res_prio.status_code, 200)
        prio = res_prio.json()
        self.assertEqual(prio["total_priorities"], 20)
        self.assertEqual(len(prio["records"]), 20)
        r0 = prio["records"][0]
        self.assertIn("rank", r0)
        self.assertIn("kiln_id", r0)
        self.assertIn("priority_score", r0)

        # /api/geojson
        res_geo = self.client.get("/api/geojson")
        self.assertEqual(res_geo.status_code, 200)
        geo = res_geo.json()
        self.assertEqual(geo["type"], "FeatureCollection")
        self.assertEqual(len(geo["features"]), 15273)

    # 12. CORS behavior for allowed and disallowed origins
    def test_12_cors_behavior(self):
        # Allowed origin: http://localhost:3000
        res_allowed = self.client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type"
            }
        )
        self.assertEqual(res_allowed.status_code, 200)
        self.assertEqual(res_allowed.headers.get("access-control-allow-origin"), "http://localhost:3000")

        # Disallowed external origin: https://malicious-site.com
        res_disallowed = self.client.options(
            "/predict",
            headers={
                "Origin": "https://malicious-site.com",
                "Access-Control-Request-Method": "POST"
            }
        )
        self.assertNotEqual(res_disallowed.headers.get("access-control-allow-origin"), "https://malicious-site.com")

    # 13. Concurrency test under thread lock
    def test_13_concurrency(self):
        with open(TEST_TILE_PATH, "rb") as f:
            img_bytes = f.read()

        def send_predict(i):
            return self.client.post(
                "/predict",
                files={"file": (f"concurrent_{i}.png", img_bytes, "image/png")}
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(send_predict, i) for i in range(5)]
            responses = [f.result() for f in futures]

        for res in responses:
            self.assertEqual(res.status_code, 200)
            self.assertGreater(len(res.json()["detections"]), 0)

    # 14. Operation without CUDA (CPU fallback verification)
    def test_14_cpu_fallback(self):
        # Create a 128x128 synthetic test image
        test_img = np.zeros((128, 128, 3), dtype=np.uint8)
        with patch("src.server.device", "cpu"):
            res = _run_model_inference(test_img, conf=0.10)
            self.assertIsNotNone(res)
            self.assertGreater(len(res), 0)

    # 15. Production startup verification without auto-reload
    def test_15_production_startup_command_validity(self):
        from src.server import app as server_app
        self.assertIsNotNone(server_app)
        self.assertEqual(server_app.title, "Chimney Census AI Backend")


if __name__ == "__main__":
    unittest.main(verbosity=2)
