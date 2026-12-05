from __future__ import annotations

import json
import logging
import os
import secrets
from collections import Counter
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from ai_models import VisionPipeline
from backend.schemas import AnalysisResponse, ChatRequest, ChatResponse
from chatbot_logic import ChatbotRouter
from database import AnalysisResult, DatasetRecord, SessionLocal, UploadedFile, init_db
from utils.config import ANNOTATED_DIR, CORS_ORIGINS, HEATMAP_DIR, MAX_UPLOAD_MB, UPLOAD_DIR
from utils.files import UploadTooLarge, infer_file_type, save_upload

log = logging.getLogger(__name__)
FILE_DIRS = {"annotated": ANNOTATED_DIR, "heatmaps": HEATMAP_DIR}

app = FastAPI(title="Vision + Data Intelligence Chatbot API", version="2.0.0")
@app.middleware("http")
async def require_api_key(request: Request, call_next):
    """When API_KEY is set, every route except /health needs it in the X-API-Key header."""
    key = os.getenv("API_KEY", "")
    if key and request.url.path != "/health":
        sent = request.headers.get("x-api-key", "")
        if not secrets.compare_digest(sent.encode(), key.encode()):
            return JSONResponse({"detail": "Missing or invalid API key"}, status_code=401)
    return await call_next(request)


# Added after the key check so CORS stays outermost and preflight requests pass.
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])

init_db()
router = ChatbotRouter()
_vision: VisionPipeline | None = None


def get_vision() -> VisionPipeline:
    """Load the model on first use so startup and health checks stay fast."""
    global _vision
    if _vision is None:
        _vision = VisionPipeline()
    return _vision


def file_url(kind: str, path: str | None) -> str | None:
    return f"/files/{kind}/{Path(path).name}" if path else None


def to_response(uploaded: UploadedFile, analysis: AnalysisResult) -> AnalysisResponse:
    return AnalysisResponse(
        file_id=uploaded.id,
        analysis_id=analysis.id,
        filename=uploaded.filename,
        file_type=uploaded.file_type,
        summary=analysis.summary,
        object_counts=json.loads(analysis.object_counts_json or "{}"),
        metrics=json.loads(analysis.metrics_json or "{}"),
        annotated_url=file_url("annotated", analysis.annotated_path),
        heatmap_url=file_url("heatmaps", analysis.heatmap_path),
        created_at=analysis.created_at.isoformat(),
    )


def analysis_query(db):
    return (
        db.query(UploadedFile, AnalysisResult)
        .join(AnalysisResult, UploadedFile.id == AnalysisResult.file_id)
        .order_by(AnalysisResult.created_at.desc(), AnalysisResult.id.desc())
    )


def dataset_rows(db) -> list[dict[str, Any]]:
    query = db.query(DatasetRecord.object_counts_json).yield_per(1000)
    return [{"object_counts": json.loads(counts or "{}")} for (counts,) in query]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "vision-data-chatbot"}


@app.post("/upload", response_model=AnalysisResponse)
def upload_and_analyze(
    request: Request, file: UploadFile = File(...), vision: VisionPipeline = Depends(get_vision)
) -> AnalysisResponse:
    filename = Path(file.filename or "upload").name[:255]
    file_type = infer_file_type(filename)
    if file_type not in {"image", "video"}:
        raise HTTPException(415, "Upload an image or video. Use the ingestion script for datasets.")
    try:
        saved_path = save_upload(file.file, filename, UPLOAD_DIR, MAX_UPLOAD_MB * 1024 * 1024)
    except UploadTooLarge as exc:
        raise HTTPException(413, f"File exceeds the {MAX_UPLOAD_MB} MB limit.") from exc
    try:
        result = vision.analyze(saved_path, file_type)
    except ValueError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(422, "The file could not be read as media.") from exc
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        log.exception("Analysis failed")
        raise HTTPException(500, "Analysis failed. See the server log.") from exc

    with SessionLocal() as db:
        uploaded = UploadedFile(filename=filename, file_type=file_type, path=str(saved_path))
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
        return to_response(uploaded, analysis)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    analysis_payload = None
    with SessionLocal() as db:
        if req.file_id is not None:
            row = analysis_query(db).filter(UploadedFile.id == req.file_id).first()
            if not row:
                raise HTTPException(404, "No analysis found for this file_id")
            analysis_payload = to_response(*row).model_dump()
        records = dataset_rows(db) if req.file_id is None or "dataset" in req.question.lower() else []
    routed = router.route(req.question, analysis=analysis_payload, dataset_records=records)
    if analysis_payload and routed["intent"] != "dataset":
        routed["visuals"] = {k: analysis_payload[k] for k in ("annotated_url", "heatmap_url")}
    return ChatResponse(**routed)


@app.get("/analyses", response_model=list[AnalysisResponse])
def list_analyses(limit: int = 50) -> list[AnalysisResponse]:
    with SessionLocal() as db:
        return [to_response(f, a) for f, a in analysis_query(db).limit(max(1, min(limit, 200))).all()]


@app.get("/datasets/summary")
def dataset_summary() -> dict[str, Any]:
    with SessionLocal() as db:
        rows = dataset_rows(db)
        names = Counter(name for (name,) in db.query(DatasetRecord.dataset_name).yield_per(1000))
    return {**router.analytics.dataset_summary(rows), "num_records": len(rows), "datasets": dict(names)}


@app.get("/files/{kind}/{filename}")
def get_output_file(kind: str, filename: str):
    if kind not in FILE_DIRS:
        raise HTTPException(404, "File not found")
    base = FILE_DIRS[kind].resolve()
    path = (base / filename).resolve()
    if path.parent != base or not path.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(path)
