from __future__ import annotations

import logging
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utils.config import ANNOTATED_DIR, CONFIDENCE_THRESHOLD, FRAME_STRIDE, HEATMAP_DIR, MAX_VIDEO_FRAMES, YOLO_MODEL

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover
    YOLO = None

log = logging.getLogger(__name__)


class VisionPipeline:
    """YOLO + OpenCV inference layer for images and videos.

    This class intentionally stays lightweight enough for demos. It performs:
    object detection, count aggregation, simple motion/activity estimation,
    heatmap generation, and human-readable scene summarization.
    """

    def __init__(self, model_name: str = YOLO_MODEL, confidence: float = CONFIDENCE_THRESHOLD):
        self.model_name = model_name
        self.confidence = confidence
        self.model = None
        self.names: dict[int, str] = {}
        self._lock = threading.Lock()  # Ultralytics models are not thread safe
        if YOLO is not None:
            try:
                self.model = YOLO(model_name)
                self.names = self.model.names or {}
            except Exception as exc:
                log.warning("Could not load YOLO model %r, using the contour fallback: %s", model_name, exc)
                self.model = None

    @property
    def detector_name(self) -> str:
        return Path(self.model_name).name if self.model is not None else "contour_fallback"

    def analyze(self, media_path: str | Path, file_type: str) -> dict[str, Any]:
        media_path = Path(media_path)
        result = self.analyze_video(media_path) if file_type == "video" else self.analyze_image(media_path)
        result["metrics"]["detector"] = self.detector_name
        if self.model is None:
            result["summary"] = (
                "Object model unavailable, so only generic visual regions were detected. " + result["summary"]
            )
        return result

    def analyze_image(self, image_path: Path) -> dict[str, Any]:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        detections = self._detect(image)
        object_counts = Counter([d["label"] for d in detections])
        annotated = self._draw_detections(image.copy(), detections)
        annotated_path = ANNOTATED_DIR / f"{image_path.stem}_annotated.jpg"
        cv2.imwrite(str(annotated_path), annotated)

        heatmap_path = self._object_heatmap(image.shape[:2], detections, image_path.stem)
        metrics = {
            "media_type": "image",
            "num_detections": int(sum(object_counts.values())),
            "unique_objects": len(object_counts),
            "dominant_objects": object_counts.most_common(5),
            "motion_score": 0.0,
            "activity_score": min(100.0, float(sum(object_counts.values()) * 8)),
            "anomaly_score": self._image_anomaly_score(object_counts, detections, image.shape[:2]),
        }
        summary = self._scene_summary(object_counts, metrics)
        return {
            "summary": summary,
            "object_counts": dict(object_counts),
            "metrics": metrics,
            "detections": detections,
            "annotated_path": str(annotated_path),
            "heatmap_path": str(heatmap_path) if heatmap_path else None,
        }

    def analyze_video(self, video_path: Path) -> dict[str, Any]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        object_counts: Counter[str] = Counter()
        timeline: list[dict[str, Any]] = []
        motion_values: list[float] = []
        all_centers: list[tuple[int, int]] = []
        prev_gray = None
        processed = 0
        frame_index = 0
        sample_frame = None
        sample_detections: list[dict[str, Any]] = []

        while processed < MAX_VIDEO_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % FRAME_STRIDE != 0:
                frame_index += 1
                continue

            detections = self._detect(frame)
            object_counts.update([d["label"] for d in detections])
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                all_centers.append((int((x1 + x2) / 2), int((y1 + y2) / 2)))

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                diff = cv2.absdiff(prev_gray, gray)
                motion = float(np.mean(diff) / 255.0 * 100.0)
                motion_values.append(motion)
            prev_gray = gray

            timeline.append({
                "frame": frame_index,
                "time_sec": round(frame_index / fps, 2),
                "objects": dict(Counter([d["label"] for d in detections])),
                "detections": len(detections),
            })
            if sample_frame is None or len(detections) > len(sample_detections):
                sample_frame = frame.copy()
                sample_detections = detections
            processed += 1
            frame_index += 1

        cap.release()
        if processed == 0:
            raise ValueError("The video contains no readable frames.")

        annotated_path = None
        if sample_frame is not None:
            annotated = self._draw_detections(sample_frame, sample_detections)
            annotated_path = ANNOTATED_DIR / f"{video_path.stem}_keyframe.jpg"
            cv2.imwrite(str(annotated_path), annotated)

        heatmap_path = self._motion_heatmap((height, width), all_centers, video_path.stem) if width and height else None
        avg_motion = float(np.mean(motion_values)) if motion_values else 0.0
        peak_motion = float(np.max(motion_values)) if motion_values else 0.0
        metrics = {
            "media_type": "video",
            "fps": fps,
            "total_frames": total_frames,
            "sampled_frames": processed,
            "duration_sec": round(total_frames / fps, 2) if total_frames else None,
            "num_detections": int(sum(object_counts.values())),
            "unique_objects": len(object_counts),
            "dominant_objects": object_counts.most_common(8),
            "motion_score": round(avg_motion, 3),
            "peak_motion_score": round(peak_motion, 3),
            "activity_score": round(min(100.0, avg_motion * 4 + len(object_counts) * 5 + sum(object_counts.values()) / max(processed, 1)), 2),
            "anomaly_score": self._video_anomaly_score(avg_motion, peak_motion, object_counts, processed),
            "timeline": timeline[:80],
        }
        summary = self._scene_summary(object_counts, metrics)
        return {
            "summary": summary,
            "object_counts": dict(object_counts),
            "metrics": metrics,
            "detections": sample_detections,
            "annotated_path": str(annotated_path) if annotated_path else None,
            "heatmap_path": str(heatmap_path) if heatmap_path else None,
        }

    def _detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        if self.model is None:
            return self._fallback_detection(frame)
        with self._lock:
            results = self.model.predict(frame, conf=self.confidence, verbose=False)
        detections: list[dict[str, Any]] = []
        if not results:
            return detections
        result = results[0]
        if result.boxes is None:
            return detections
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = self.names.get(cls_id, str(cls_id))
            conf = float(box.conf[0])
            xyxy = [float(x) for x in box.xyxy[0].tolist()]
            detections.append({"label": label, "confidence": round(conf, 4), "bbox": xyxy})
        return detections

    def _fallback_detection(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """Very small backup detector so the app remains executable without model download.
        It detects large foreground-like contours and labels them as visual_region.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 60, 160)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        detections = []
        for c in contours[:20]:
            x, y, bw, bh = cv2.boundingRect(c)
            area = bw * bh
            if area > 0.01 * w * h:
                detections.append({"label": "visual_region", "confidence": 0.5, "bbox": [x, y, x + bw, y + bh]})
        return detections

    def _draw_detections(self, frame: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            label = f"{det['label']} {det['confidence']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 0), 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 0), 2)
        return frame

    def _object_heatmap(self, shape: tuple[int, int], detections: list[dict[str, Any]], stem: str) -> Path | None:
        if not detections:
            return None
        h, w = shape
        heat = np.zeros((h, w), dtype=np.float32)
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            cv2.rectangle(heat, (max(0, x1), max(0, y1)), (min(w - 1, x2), min(h - 1, y2)), 1, -1)
        heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=25, sigmaY=25)
        heat_norm = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
        path = HEATMAP_DIR / f"{stem}_object_heatmap.jpg"
        cv2.imwrite(str(path), heat_color)
        return path

    def _motion_heatmap(self, shape: tuple[int, int], centers: list[tuple[int, int]], stem: str) -> Path | None:
        if not centers:
            return None
        h, w = shape
        heat = np.zeros((h, w), dtype=np.float32)
        for x, y in centers:
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(heat, (x, y), 20, 1, -1)
        heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=30, sigmaY=30)
        heat_norm = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
        path = HEATMAP_DIR / f"{stem}_motion_heatmap.jpg"
        cv2.imwrite(str(path), heat_color)
        return path

    def _image_anomaly_score(self, counts: Counter[str], detections: list[dict[str, Any]], shape: tuple[int, int]) -> float:
        if not detections:
            return 10.0
        h, w = shape
        density = len(detections) / max(1, (w * h / 1_000_000))
        large_boxes = 0
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            if ((x2 - x1) * (y2 - y1)) / max(1, w * h) > 0.35:
                large_boxes += 1
        return round(min(100.0, density * 5 + large_boxes * 15), 2)

    def _video_anomaly_score(self, avg_motion: float, peak_motion: float, counts: Counter[str], frames: int) -> float:
        crowd_factor = sum(counts.values()) / max(frames, 1)
        spike_factor = max(0.0, peak_motion - avg_motion * 2)
        return round(min(100.0, avg_motion * 2.5 + spike_factor * 2 + crowd_factor * 3), 2)

    def _scene_summary(self, counts: Counter[str], metrics: dict[str, Any]) -> str:
        if not counts:
            return "No confident objects were detected. The scene may be empty, low-resolution, or outside the detector's known classes."
        top = ", ".join([f"{name} ({count})" for name, count in counts.most_common(5)])
        if metrics.get("media_type") == "video":
            return (
                f"The video contains frequent detections of {top}. "
                f"Average motion is {metrics.get('motion_score', 0)}, activity score is {metrics.get('activity_score', 0)}/100, "
                f"and anomaly score is {metrics.get('anomaly_score', 0)}/100."
            )
        return (
            f"The image mainly contains {top}. "
            f"The estimated visual activity score is {metrics.get('activity_score', 0)}/100 and anomaly score is {metrics.get('anomaly_score', 0)}/100."
        )
