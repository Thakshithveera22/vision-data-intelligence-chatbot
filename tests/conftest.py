import os
import tempfile

# Must be set before the application modules read their configuration.
os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["GEMINI_API_KEY"] = ""
os.environ.pop("DATABASE_URL", None)

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ai_models import VisionPipeline
from backend import main


class StubVision(VisionPipeline):
    """Real pipeline with a fixed detector, so tests need no model download."""

    def __init__(self):
        super().__init__(model_name="missing-model.pt")
        self.model = object()
        self.model_name = "stub"

    def _detect(self, frame):
        return [{"label": "person", "confidence": 0.9, "bbox": [5.0, 5.0, 40.0, 60.0]}]


@pytest.fixture
def client():
    main.app.dependency_overrides[main.get_vision] = StubVision
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


@pytest.fixture
def png_bytes():
    return cv2.imencode(".png", np.full((80, 100, 3), 200, np.uint8))[1].tobytes()


@pytest.fixture
def video_bytes(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    for i in range(30):
        frame = np.zeros((64, 64, 3), np.uint8)
        cv2.rectangle(frame, (i, 10), (i + 20, 40), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path.read_bytes()
