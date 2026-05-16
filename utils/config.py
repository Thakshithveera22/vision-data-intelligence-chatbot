from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
UPLOAD_DIR = BASE_DIR / "uploads"
ANNOTATED_DIR = BASE_DIR / "outputs" / "annotated"
HEATMAP_DIR = BASE_DIR / "outputs" / "heatmaps"

YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8n.pt")
MAX_VIDEO_FRAMES = int(os.getenv("MAX_VIDEO_FRAMES", "180"))
FRAME_STRIDE = int(os.getenv("FRAME_STRIDE", "10"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

for directory in [UPLOAD_DIR, ANNOTATED_DIR, HEATMAP_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
