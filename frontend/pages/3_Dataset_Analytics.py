import streamlit as st
import pandas as pd
from common import configure_page, backend_get

configure_page("Dataset Analytics")

st.title("Dataset Analytics")
st.write("Review aggregate analysis records and object-frequency patterns.")

analyses = backend_get("/analyses")

if analyses:
    df = pd.DataFrame(analyses)
    st.dataframe(df, use_container_width=True)
else:
    st.info("No dataset or media analysis records found yet.")
