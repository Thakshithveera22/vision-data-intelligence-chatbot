import streamlit as st
from common import configure_page, show_backend_status

configure_page("Vision Data Intelligence Platform")

st.title("Vision Data Intelligence Platform")
st.write("Analyze images and videos with object detection and motion estimation, then ask questions about the results.")
show_backend_status()
st.page_link("pages/1_Upload_and_Analysis.py", label="Upload media")
st.page_link("pages/2_Chat_Assistant.py", label="Ask questions")
st.page_link("pages/3_Dataset_Analytics.py", label="Explore indexed datasets")
st.page_link("pages/4_Analysis_History.py", label="Review past analyses")
