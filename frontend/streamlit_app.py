import streamlit as st
from common import configure_page, show_backend_status

configure_page("Vision Data Intelligence Platform")

st.title("Vision Data Intelligence Platform")
st.subheader("Conversational computer vision and dataset analytics")

st.write(
    "This platform analyzes images, videos, and visual datasets using object detection, "
    "motion estimation, activity scoring, anomaly heuristics, and a chatbot-style analytics layer."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Interface", "Multi-page")
    st.write("Upload media, chat with analyses, inspect summaries, and review history.")

with col2:
    st.metric("Backend", "FastAPI")
    st.write("Inference, analytics, database access, and chatbot routing are exposed through APIs.")

with col3:
    st.metric("Vision Engine", "YOLOv8 + OpenCV")
    st.write("Object detection, video frame analysis, motion scoring, and heatmap generation.")

st.divider()

st.header("Demo flow")
st.write("1. Start the backend.")
st.write("2. Open Upload and Analysis.")
st.write("3. Upload an image or video.")
st.write("4. Open Chat Assistant.")
st.write("5. Ask questions about objects, motion, anomalies, and scene activity.")

st.divider()

st.header("Backend status")
show_backend_status()
