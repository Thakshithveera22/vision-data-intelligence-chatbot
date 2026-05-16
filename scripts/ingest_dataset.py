from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
from tqdm import tqdm

from ai_models import VisionPipeline
from database import DatasetRecord, SessionLocal, init_db
from utils.files import IMAGE_EXTS, VIDEO_EXTS


def iter_media(root: Path):
    for path in root.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTS:
            yield path, "image"
        elif path.suffix.lower() in VIDEO_EXTS:
            yield path, "video"


def ingest_folder(dataset_name: str, root: Path, split: str | None, limit: int | None, run_inference: bool) -> None:
    init_db()
    vision = VisionPipeline() if run_inference else None
    media = list(iter_media(root))
    if limit:
        media = media[:limit]
    print(f"Found {len(media):,} media files. 25k+ scale is supported by batching/indexing; set --limit for demos.")

    with SessionLocal() as db:
        for path, media_type in tqdm(media):
            width = height = None
            object_counts: dict[str, int] = {}
            metrics: dict[str, Any] = {"indexed_only": not run_inference}

            if media_type == "image":
                img = cv2.imread(str(path))
                if img is not None:
                    height, width = img.shape[:2]
            if run_inference and vision is not None:
                try:
                    result = vision.analyze(path, media_type)
                    object_counts = result.get("object_counts", {})
                    metrics = result.get("metrics", {})
                except Exception as exc:
                    metrics = {"error": str(exc)}

            db.add(DatasetRecord(
                dataset_name=dataset_name,
                split=split,
                source_path=str(path),
                media_type=media_type,
                width=width,
                height=height,
                object_counts_json=json.dumps(object_counts),
                metrics_json=json.dumps(metrics),
            ))
        db.commit()


def ingest_coco_annotations(dataset_name: str, annotations_json: Path, image_root: Path, split: str | None, limit: int | None) -> None:
    init_db()
    data = json.loads(annotations_json.read_text())
    categories = {c["id"]: c["name"] for c in data.get("categories", [])}
    image_meta = {img["id"]: img for img in data.get("images", [])}
    counts_by_image: dict[int, Counter[str]] = {img_id: Counter() for img_id in image_meta}
    for ann in data.get("annotations", []):
        label = categories.get(ann.get("category_id"), "unknown")
        counts_by_image[ann.get("image_id")][label] += 1

    rows = list(image_meta.items())
    if limit:
        rows = rows[:limit]
    print(f"Indexing {len(rows):,} COCO/Open Images style annotation records.")
    with SessionLocal() as db:
        for image_id, meta in tqdm(rows):
            path = image_root / meta.get("file_name", "")
            db.add(DatasetRecord(
                dataset_name=dataset_name,
                split=split,
                source_path=str(path),
                media_type="image",
                width=meta.get("width"),
                height=meta.get("height"),
                object_counts_json=json.dumps(dict(counts_by_image.get(image_id, Counter()))),
                metrics_json=json.dumps({"annotation_source": str(annotations_json)}),
            ))
        db.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Index large-scale vision datasets into the chatbot database.")
    parser.add_argument("--dataset-name", required=True, choices=["coco", "visdrone", "open_images", "custom"])
    parser.add_argument("--root", type=Path, required=True, help="Root folder containing images/videos")
    parser.add_argument("--split", default="train")
    parser.add_argument("--annotations-json", type=Path, help="COCO/Open Images style annotations json")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for quick demos")
    parser.add_argument("--run-inference", action="store_true", help="Run YOLO over each file instead of indexing metadata only")
    args = parser.parse_args()

    if args.annotations_json:
        ingest_coco_annotations(args.dataset_name, args.annotations_json, args.root, args.split, args.limit)
    else:
        ingest_folder(args.dataset_name, args.root, args.split, args.limit, args.run_inference)


if __name__ == "__main__":
    main()
