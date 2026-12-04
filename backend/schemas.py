from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    file_id: int | None = None


class ChatResponse(BaseModel):
    intent: str
    answer: str
    visuals: dict[str, Any]
    data: dict[str, Any]
    source: str = "rules"


class AnalysisResponse(BaseModel):
    file_id: int
    analysis_id: int
    filename: str
    file_type: str
    summary: str
    object_counts: dict[str, int]
    metrics: dict[str, Any]
    annotated_url: str | None = None
    heatmap_url: str | None = None
    created_at: str
