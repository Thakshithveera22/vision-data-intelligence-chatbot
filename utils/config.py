from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR)))
UPLOAD_DIR = DATA_DIR / "uploads"
ANNOTATED_DIR = DATA_DIR / "outputs" / "annotated"
HEATMAP_DIR = DATA_DIR / "outputs" / "heatmaps"
DATABASE_DIR = DATA_DIR / "database_files"

DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{DATABASE_DIR / 'vision_chatbot.db'}"
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolo26n.pt")
MAX_VIDEO_FRAMES = int(os.getenv("MAX_VIDEO_FRAMES", "180"))
FRAME_STRIDE = max(1, int(os.getenv("FRAME_STRIDE", "10")))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",") if o.strip()]
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

for directory in [UPLOAD_DIR, ANNOTATED_DIR, HEATMAP_DIR, DATABASE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
