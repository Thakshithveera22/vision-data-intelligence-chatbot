from __future__ import annotations

import uuid
from pathlib import Path
from typing import BinaryIO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


class UploadTooLarge(ValueError):
    pass


def infer_file_type(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_EXTS:
        return "image"
    if suffix in VIDEO_EXTS:
        return "video"
    return "dataset"


def save_upload(stream: BinaryIO, filename: str, upload_dir: Path, max_bytes: int) -> Path:
    """Save under a random name and stop as soon as the size limit is exceeded."""
    destination = upload_dir / f"{uuid.uuid4().hex}{Path(filename).suffix.lower()}"
    written = 0
    try:
        with destination.open("wb") as buffer:
            while chunk := stream.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise UploadTooLarge("File is larger than the upload limit.")
                buffer.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination
