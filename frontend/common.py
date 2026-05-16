import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

def configure_page(title: str):
    st.set_page_config(page_title=title, layout="wide")

def backend_get(path: str):
    try:
        response = requests.get(f"{BACKEND_URL}{path}", timeout=20)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.error(f"Backend request failed: {exc}")
        return None

def backend_post(path: str, **kwargs):
    try:
        response = requests.post(f"{BACKEND_URL}{path}", timeout=180, **kwargs)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.error(f"Backend request failed: {exc}")
        return None

def show_backend_status():
    data = backend_get("/health")
    if data:
        st.success("Backend is running")
        st.json(data)
    else:
        st.error("Backend is not reachable. Start FastAPI first on port 8000.")

def render_analysis_selector():
    analyses = backend_get("/analyses")
    if not analyses:
        st.info("No analyses found yet. Upload an image or video first.")
        return None

    options = {}
    for item in analyses:
        label = f"{item.get('id')} - {item.get('filename')} - {item.get('media_type')}"
        options[label] = item.get("id")

    selected = st.selectbox("Select analysis", list(options.keys()))
    return options[selected]
