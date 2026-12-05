import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "")


def configure_page(title: str):
    st.set_page_config(page_title=title, layout="wide")


def _request(method: str, path: str, **kwargs):
    if API_KEY:
        kwargs["headers"] = {**kwargs.get("headers", {}), "X-API-Key": API_KEY}
    try:
        response = requests.request(method, f"{BACKEND_URL}{path}", **kwargs)
    except requests.RequestException:
        st.error(f"Cannot reach the backend at {BACKEND_URL}. Start FastAPI first.")
        return None
    if not response.ok:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.reason
        st.error(f"Request failed ({response.status_code}): {detail}")
        return None
    return response


def backend_get(path: str):
    response = _request("GET", path, timeout=30)
    return None if response is None else response.json()


def backend_post(path: str, **kwargs):
    response = _request("POST", path, timeout=600, **kwargs)
    return None if response is None else response.json()


def show_images(visuals: dict):
    """Fetch through the Streamlit server so a private backend URL still works."""
    items = [("Detections", visuals.get("annotated_url")), ("Heatmap", visuals.get("heatmap_url"))]
    items = [(label, url) for label, url in items if url]
    if not items:
        return
    for column, (label, url) in zip(st.columns(2), items, strict=False):
        response = _request("GET", url, timeout=30)
        if response is not None:
            column.image(response.content, caption=label)


def show_analysis(analysis: dict):
    st.write(analysis["summary"])
    metrics = analysis["metrics"]
    columns = st.columns(4)
    columns[0].metric("Detections", metrics.get("num_detections", 0))
    columns[1].metric("Activity score", metrics.get("activity_score", 0))
    columns[2].metric("Anomaly score", metrics.get("anomaly_score", 0))
    columns[3].metric("Motion score", metrics.get("motion_score", 0))
    show_images(analysis)
    if analysis["object_counts"]:
        st.bar_chart(analysis["object_counts"])
    if metrics.get("timeline"):
        st.subheader("Detections over time")
        st.line_chart(metrics["timeline"], x="time_sec", y="detections")
    st.caption(f"Detector: {metrics.get('detector', 'unknown')}. Activity and anomaly scores are heuristics.")


def show_backend_status():
    data = backend_get("/health")
    if data:
        st.success("Backend is running")


def render_analysis_selector():
    analyses = backend_get("/analyses")
    if analyses is None:
        return None
    if not analyses:
        st.info("No analyses yet. Upload an image or video, or ask about an indexed dataset.")
    options = {"Indexed datasets (no file)": None}
    for item in analyses:
        options[f"{item['file_id']}. {item['filename']} ({item['file_type']})"] = item["file_id"]
    labels = list(options)
    selected = st.selectbox("Ask about", labels, index=1 if len(labels) > 1 else 0)
    return options[selected]
