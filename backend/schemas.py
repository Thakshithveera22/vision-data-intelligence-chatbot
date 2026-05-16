from __future__ import annotations

from typing import Any
from pydantic import BaseModel


class ChatRequest(BaseModel):
    question: str
    file_id: int | None = None


class ChatResponse(BaseModel):
    intent: str
    answer: str
    visuals: dict[str, Any]
    data: dict[str, Any]


class AnalysisResponse(BaseModel):
    file_id: int
    analysis_id: int
    summary: str
    object_counts: dict[str, int]
    metrics: dict[str, Any]
    annotated_path: str | None = None
    heatmap_path: str | None = None
