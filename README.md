# Vision + Data Intelligence Chatbot

Upload an image or video, run object detection and motion analysis, then ask questions about the results. A FastAPI service does the analysis and a Streamlit app provides the interface.

## Features
- Object detection with Ultralytics YOLO (YOLO26n by default)
- Video frame sampling, motion scoring, activity and anomaly heuristics, detections over time
- Annotated images, key frames and heatmaps
- Questions in plain language, routed to analytics functions by rules
- Optional Gemini answers that use only the computed analytics, with the rule based answer as fallback
- Folder or COCO style annotation ingestion for dataset level summaries
- Analysis history

## Architecture
```text
Streamlit UI  ->  FastAPI  ->  VisionPipeline (YOLO + OpenCV)
                          ->  ChatbotRouter -> AnalyticsEngine -> (optional) Gemini
                          ->  SQLAlchemy (SQLite by default)
```
`ai_models/` detection, `analytics_engine/` scores, `chatbot_logic/` intent routing and Gemini, `backend/` API, `frontend/` UI, `database/` models, `scripts/` ingestion, `tests/`.

## Run locally (Python 3.11 or 3.12)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt -c requirements.lock
uvicorn backend.main:app --port 8000
# second terminal
streamlit run frontend/streamlit_app.py
```
The YOLO weights download on first analysis. If they cannot be loaded, the app falls back to generic contour regions and says so in the result.

## Configuration
See `.env.example`. Variables are read from the process environment. Set `GEMINI_API_KEY` to enable generated answers; questions and analysis data are then sent to Google.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status |
| POST | `/upload` | analyze an image or video (`file` form field) |
| POST | `/chat` | `{"question": "...", "file_id": 1}`; omit `file_id` for dataset questions |
| GET | `/analyses` | recent results |
| GET | `/datasets/summary` | totals for indexed datasets |
| GET | `/files/{annotated,heatmaps}/{name}` | generated images |

Interactive docs are at `/docs`.

## Index a dataset
```bash
python -m scripts.ingest_dataset --dataset-name visdrone --root /path/to/images --limit 1000
python -m scripts.ingest_dataset --dataset-name coco --root /path/to/images --annotations-json instances.json
```
Without `--run-inference` or annotations only file metadata is indexed, so there are no object counts.

## Test
```bash
pip install -r requirements-dev.txt -c requirements.lock
ruff check . && pytest && pip-audit -r requirements.lock --no-deps --disable-pip
```
Tests use a fixed detector and need no model download or API key.

## Deploy
- Docker: `docker compose up --build`, then open http://localhost:8501
- Render: `render.yaml` defines the API. Free instances may not have enough memory for PyTorch. Their disk is not persistent.
- Set `API_KEY` to require it in the `X-API-Key` header on every route except `/health`. It is off by default. The Streamlit UI sends it but has no login of its own, so anyone who can open the UI can use the API through it. The Render blueprint generates a key for the API service.

## Verification status
| Area | Status |
|---|---|
| Image and video upload, chat with rule based answers, dataset ingestion, analytics and history pages | Run locally on a sample image and a short synthetic video |
| Docker image | Built and smoke tested in GitHub Actions |
| Gemini answers | **Not verified against the live API.** Needs your `GEMINI_API_KEY`. Tests use a fake client. |
| Full Compose stack (API and UI) with `API_KEY` | Verified in CI: health checks, rejected request without the key, upload with it, UI container reading the API |
| Render, Colab notebook | Not verified |
| Detection accuracy | Not measured in this project |

## Limitations
- Activity and anomaly scores are simple heuristics, not a trained anomaly model.
- Counts in video are detections across sampled frames, not unique tracked objects.
- Detection classes are limited to those of the selected model.

## Possible next steps
Object tracking for unique counts, and a background queue for long videos.

## Live Gemini check
Set `GEMINI_API_KEY` and run `python scripts/check_gemini.py`, or add the key as a repository secret and run the "Live Gemini check" workflow. Never commit the key.

## Dependency lock

`requirements.lock` pins the tested versions and is used by CI and Docker. After editing a requirements file, regenerate it with:

```bash
uv pip compile --universal --python-version 3.11 requirements-dev.txt -o requirements.lock
```
