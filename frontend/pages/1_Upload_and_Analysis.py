import streamlit as st
from common import backend_post, configure_page, show_analysis

configure_page("Upload and Analysis")
st.title("Upload and Analysis")

uploaded_file = st.file_uploader(
    "Choose an image or video", type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "avi", "mov", "mkv", "webm"]
)

if uploaded_file is not None and st.button("Run analysis", type="primary"):
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
    with st.spinner("Analyzing"):
        result = backend_post("/upload", files=files)
    if result:
        st.session_state.last_result = result

if "last_result" in st.session_state:
    st.subheader(st.session_state.last_result["filename"])
    show_analysis(st.session_state.last_result)
elif uploaded_file is None:
    st.info("Upload a file to begin.")
