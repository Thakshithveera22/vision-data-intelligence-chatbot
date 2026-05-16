import streamlit as st
from common import configure_page, backend_post

configure_page("Upload and Analysis")

st.title("Upload and Analysis")
st.write("Upload an image or video. The backend will run object detection and analytics.")

uploaded_file = st.file_uploader(
    "Choose an image or video",
    type=["jpg", "jpeg", "png", "bmp", "mp4", "avi", "mov", "mkv"]
)

if uploaded_file is not None:
    st.write("Selected file:", uploaded_file.name)

    if st.button("Run analysis", type="primary"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        result = backend_post("/upload", files=files)

        if result:
            st.success("Analysis complete")
            st.json(result)

            annotated_path = result.get("annotated_media_path")
            heatmap_path = result.get("heatmap_path")

            if annotated_path:
                st.write("Annotated output path:", annotated_path)

            if heatmap_path:
                st.write("Heatmap output path:", heatmap_path)
else:
    st.info("Upload a file to begin.")
