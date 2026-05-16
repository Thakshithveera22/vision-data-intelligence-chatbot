import streamlit as st
from common import configure_page, show_backend_status

configure_page("System Status")

st.title("System Status")
st.write("Check whether the frontend can communicate with the backend API.")

show_backend_status()
