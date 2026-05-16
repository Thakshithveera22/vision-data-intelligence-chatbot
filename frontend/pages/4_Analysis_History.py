import streamlit as st
import pandas as pd
from common import configure_page, backend_get

configure_page("Analysis History")

st.title("Analysis History")
st.write("Previously processed images and videos are listed here.")

analyses = backend_get("/analyses")

if analyses:
    df = pd.DataFrame(analyses)
    st.dataframe(df, use_container_width=True)
else:
    st.info("No analysis history available yet.")
