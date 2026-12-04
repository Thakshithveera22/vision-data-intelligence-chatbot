import streamlit as st
from common import backend_get, configure_page

configure_page("Dataset Analytics")
st.title("Dataset Analytics")

summary = backend_get("/datasets/summary")
if summary and summary["num_records"]:
    st.write(summary["summary"])
    st.json(summary["datasets"])
    if summary["object_frequency"]:
        st.bar_chart(summary["object_frequency"], x="object", y="count")
elif summary:
    st.info("No dataset indexed yet. Run: python -m scripts.ingest_dataset --dataset-name custom --root <folder>")
