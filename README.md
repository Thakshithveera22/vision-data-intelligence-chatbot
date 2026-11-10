# Vision + Data Intelligence Chatbot Platform

A research-prototype platform for asking questions about images, videos, and large-scale visual datasets. Questions are matched to analytics functions by a rule-based query router, not a language model. It combines a YOLOv8/OpenCV vision pipeline, analytics engine, FastAPI backend, SQLite database, and a Streamlit ChatGPT-style interface.

This is intentionally **chatbot-driven**, not a static dashboard. The user uploads visual data and asks flexible questions such as:

- What is happening in this video?
- How much motion is detected?
- Show unusual activity regions.
- Which objects are most frequent?
- Is there any abnormal behavior?
- Summarize patterns in this dataset.

## Core capabilities

| Layer | Implementation |
|---|---|
| Frontend | Streamlit chat UI with upload panel, conversation panel, live responses, charts, annotated images, heatmaps |
| Backend | FastAPI REST service for upload, inference, chat, analysis retrieval, and generated visual files |
| Vision AI | YOLOv8 object detection, OpenCV video sampling, frame differencing for motion, detection heatmaps |
| Analytics | Object frequency, activity score, motion summary, anomaly score, timeline snippets, dataset summary |
| Chat intelligence | Lightweight intent router maps open user text to analytics functions without fixed buttons |
| Database | SQLite by default; PostgreSQL-compatible SQLAlchemy models |
| Dataset scale | Supports COCO, VisDrone, Open Images, or custom folders with 25k+ media records |

## Project structure

```text
vision_data_chatbot_platform/
├── ai_models/              # YOLO/OpenCV inference pipeline
├── analytics_engine/       # Frequency, motion, anomaly, dataset analytics
├── backend/                # FastAPI app and schemas
├── chatbot_logic/          # Natural-language intent routing
├── database/               # SQLAlchemy models and SQLite setup
├── frontend/               # Streamlit ChatGPT-style UI
├── notebooks/              # Google Colab end-to-end notebook
├── outputs/                # Generated annotated images and heatmaps
├── scripts/                # Dataset ingestion and run scripts
├── uploads/                # Uploaded media
├── utils/                  # Config and file utilities
├── requirements.txt
├── Dockerfile
├── render.yaml
└── README.md
```

## Quick start: local demo

### 1. Create environment

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Check:

```bash
curl http://localhost:8000/health
```

### 3. Start frontend

Open a second terminal:

```bash
export BACKEND_URL=http://localhost:8000
streamlit run frontend/streamlit_app.py --server.port 8501
```

Open the browser URL shown by Streamlit, upload an image/video, and ask natural-language questions.

## Two-minute demo script

1. Start backend and frontend.
2. Upload an image or short video.
3. Ask: `What is happening here?`
4. Ask: `Which objects are most frequent?`
5. Ask: `How much motion is detected?`
6. Ask: `Show unusual activity regions.`
7. Ask: `Is there any abnormal behavior?`

The demo will show a conversational answer plus optional annotated detections, heatmaps, and charts.

## API endpoints

### Health

```http
GET /health
```

### Upload and analyze image/video

```http
POST /upload
Content-Type: multipart/form-data
file=<image_or_video>
```

Returns `file_id`, `analysis_id`, summary, object counts, metrics, and generated visual paths.

### Ask a natural-language question

```http
POST /chat
Content-Type: application/json

{
  "question": "Which objects are most frequent?",
  "file_id": 1
}
```

If `file_id` is omitted, the router answers dataset-level questions from indexed dataset records.

### List recent analyses

```http
GET /analyses
```

## Chat intelligence design

The chatbot does not rely on hardcoded buttons. It receives free-form user text, scores the query against intent families, and dynamically routes to analytics functions.

Current intent families:

- `summary`: scene explanation and insight synthesis
- `count`: object counts and frequency analysis
- `motion`: motion score, activity score, busiest sampled moments
- `anomaly`: statistical abnormality score and risk explanation
- `heatmap`: visual explanation and unusual region display
- `dataset`: large-scale dataset summary

This keeps the system lightweight and demo-friendly while still feeling conversational. You can later replace `chatbot_logic/intent_router.py` with an LLM planner without changing the API contract.

## Vision pipeline

`ai_models/vision_pipeline.py` performs:

- YOLOv8 detection with `ultralytics`
- Image annotation
- Video frame sampling
- Object count aggregation
- Motion estimation using grayscale frame differencing
- Activity scoring from motion + object density
- Simple anomaly scoring from dense objects, large regions, and motion spikes
- Heatmap generation for object/activity regions

The default model is `yolov8n.pt` for speed. Set another model with:

```bash
export YOLO_MODEL=yolov8s.pt
```

## Dataset support for 25k+ records

The platform supports large-scale dataset indexing for:

- Microsoft COCO
- VisDrone
- Open Images
- Custom image/video folders

### Folder-based ingestion

```bash
python scripts/ingest_dataset.py \
  --dataset-name visdrone \
  --root /path/to/VisDrone2019-DET-train/images \
  --split train \
  --limit 25000
```

This indexes metadata only. Add `--run-inference` to run YOLO over every file, but expect it to take much longer.

### COCO/Open Images annotation ingestion

```bash
python scripts/ingest_dataset.py \
  --dataset-name coco \
  --root /path/to/coco/train2017 \
  --annotations-json /path/to/annotations/instances_train2017.json \
  --split train \
  --limit 25000
```

After indexing, ask the chatbot: `Summarize patterns in this dataset`.

## Google Colab support

Open:

```text
notebooks/colab_end_to_end.ipynb
```

The notebook contains separate cells for:

1. Installing dependencies
2. Loading project files
3. Loading/indexing dataset records
4. Starting FastAPI backend
5. Running model inference
6. Asking chat questions through the API
7. Launching Streamlit frontend with ngrok

## Deployment

### Render backend

This repo includes `render.yaml`.

1. Push the project to GitHub.
2. Create a new Render web service from the repository.
3. Use:
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
4. Set environment variables if needed:
   - `DATABASE_URL`
   - `YOLO_MODEL`
   - `MAX_VIDEO_FRAMES`
   - `FRAME_STRIDE`

### Streamlit Cloud frontend

1. Deploy `frontend/streamlit_app.py`.
2. Add secret/environment variable:

```text
BACKEND_URL=https://your-render-api-url
```

3. The frontend will call the hosted backend.

### Docker

```bash
docker build -t vision-data-chatbot .
docker run -p 8000:8000 vision-data-chatbot
```

Run Streamlit separately or extend the Docker command with a process manager for a single-container demo.

## Database schema

### `uploaded_files`

Stores upload metadata:

- filename
- file type
- path
- timestamp

### `analysis_results`

Stores per-file analytics:

- text summary
- object counts JSON
- metrics JSON
- annotated path
- heatmap path
- timestamp

### `dataset_records`

Stores large-scale dataset index rows:

- dataset name
- split
- source path
- media type
- width/height
- object counts JSON
- metrics JSON

## Why this is resume-ready

**Resume description:**

> Built an end-to-end multimodal Vision + Data Intelligence Chatbot Platform using FastAPI, Streamlit, YOLOv8, OpenCV, SQLAlchemy, and SQLite/PostgreSQL. The system enables conversational natural-language Q&A over images, videos, and 25k+ scale datasets, supporting object detection, motion estimation, activity scoring, anomaly detection, heatmap visualization, and dataset-level analytics through a modular research-prototype architecture.

## Known limitations

- The anomaly detector is statistical and heuristic, not a trained abnormal-behavior model.
- DeepSORT is intentionally optional; this prototype uses lightweight frame differencing and object aggregation.
- YOLO class coverage depends on the selected model and dataset domain.
- Very long videos are sampled for speed. Tune `MAX_VIDEO_FRAMES` and `FRAME_STRIDE` for deeper analysis.

## Next upgrades

- Add DeepSORT tracking IDs for object trajectories.
- Add vector search over generated captions and metadata.
- Add a small local LLM or API-based planner for richer question decomposition.
- Add batch job queue for long dataset inference.
- Add PostgreSQL deployment with persistent object storage.
