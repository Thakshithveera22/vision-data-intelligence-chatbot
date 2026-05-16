from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from fastapi import UploadFile

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def infer_file_type(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_EXTS:
        return "image"
    if suffix in VIDEO_EXTS:
        return "video"
    return "dataset"


def safe_save_upload(file: UploadFile, upload_dir: Path) -> Path:
    suffix = Path(file.filename or "upload.bin").suffix.lower()
    safe_name = f"{uuid.uuid4().hex}{suffix}"
    destination = upload_dir / safe_name
    with destination.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return destination
