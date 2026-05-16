from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from ai_models import VisionPipeline
from chatbot_logic import ChatbotRouter
from database import AnalysisResult, DatasetRecord, SessionLocal, UploadedFile, init_db
from utils.config import UPLOAD_DIR
from utils.files import infer_file_type, safe_save_upload
from backend.schemas import AnalysisResponse, ChatRequest, ChatResponse

app = FastAPI(title="Vision + Data Intelligence Chatbot API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()
vision = VisionPipeline()
router = ChatbotRouter()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "vision-data-chatbot"}


@app.post("/upload", response_model=AnalysisResponse)
def upload_and_analyze(file: UploadFile = File(...)) -> AnalysisResponse:
    saved_path = safe_save_upload(file, UPLOAD_DIR)
    file_type = infer_file_type(saved_path)
    if file_type not in {"image", "video"}:
        raise HTTPException(status_code=400, detail="Only image/video upload is supported here. Use dataset ingestion scripts for datasets.")

    try:
        result = vision.analyze(saved_path, file_type)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc

    with SessionLocal() as db:
        uploaded = UploadedFile(filename=file.filename or saved_path.name, file_type=file_type, path=str(saved_path))
        db.add(uploaded)
        db.flush()
        analysis = AnalysisResult(
            file_id=uploaded.id,
            summary=result["summary"],
            object_counts_json=json.dumps(result["object_counts"]),
            metrics_json=json.dumps(result["metrics"]),
            annotated_path=result.get("annotated_path"),
            heatmap_path=result.get("heatmap_path"),
        )
        db.add(analysis)
        db.commit()
        db.refresh(uploaded)
        db.refresh(analysis)
        return AnalysisResponse(
            file_id=uploaded.id,
            analysis_id=analysis.id,
            summary=result["summary"],
            object_counts=result["object_counts"],
            metrics=result["metrics"],
            annotated_path=result.get("annotated_path"),
            heatmap_path=result.get("heatmap_path"),
        )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    analysis_payload = None
    dataset_records: list[dict[str, Any]] = []
    with SessionLocal() as db:
        if req.file_id is not None:
            analysis = (
                db.query(AnalysisResult)
                .filter(AnalysisResult.file_id == req.file_id)
                .order_by(AnalysisResult.created_at.desc())
                .first()
            )
            if not analysis:
                raise HTTPException(status_code=404, detail="No analysis found for this file_id")
            analysis_payload = {
                "summary": analysis.summary,
                "object_counts": json.loads(analysis.object_counts_json or "{}"),
                "metrics": json.loads(analysis.metrics_json or "{}"),
                "annotated_path": analysis.annotated_path,
                "heatmap_path": analysis.heatmap_path,
            }
        else:
            for row in db.query(DatasetRecord).limit(5000).all():
                dataset_records.append({
                    "dataset_name": row.dataset_name,
                    "split": row.split,
                    "source_path": row.source_path,
                    "media_type": row.media_type,
                    "object_counts": json.loads(row.object_counts_json or "{}"),
                    "metrics": json.loads(row.metrics_json or "{}"),
                })
    routed = router.route(req.question, analysis=analysis_payload, dataset_records=dataset_records)
    return ChatResponse(**routed)


@app.get("/files/{kind}/{filename}")
def get_output_file(kind: str, filename: str):
    allowed = {
        "annotated": Path("outputs/annotated"),
        "heatmaps": Path("outputs/heatmaps"),
        "uploads": Path("uploads"),
    }
    if kind not in allowed:
        raise HTTPException(status_code=400, detail="Invalid file kind")
    path = allowed[kind] / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)


@app.get("/analyses")
def list_analyses() -> list[dict[str, Any]]:
    with SessionLocal() as db:
        rows = (
            db.query(UploadedFile, AnalysisResult)
            .join(AnalysisResult, UploadedFile.id == AnalysisResult.file_id)
            .order_by(AnalysisResult.created_at.desc())
            .limit(50)
            .all()
        )
        return [
            {
                "file_id": f.id,
                "filename": f.filename,
                "file_type": f.file_type,
                "summary": a.summary,
                "object_counts": json.loads(a.object_counts_json or "{}"),
                "metrics": json.loads(a.metrics_json or "{}"),
                "created_at": a.created_at.isoformat(),
            }
            for f, a in rows
        ]
