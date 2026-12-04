import streamlit as st
from common import backend_get, configure_page, show_analysis

configure_page("Analysis History")
st.title("Analysis History")

analyses = backend_get("/analyses")
if analyses:
    columns = ["file_id", "filename", "file_type", "created_at", "summary"]
    st.dataframe([{k: item[k] for k in columns} for item in analyses])
    options = {f"{a['file_id']}. {a['filename']}": a for a in analyses}
    show_analysis(options[st.selectbox("Open", list(options))])
elif analyses is not None:
    st.info("No analysis history yet.")
