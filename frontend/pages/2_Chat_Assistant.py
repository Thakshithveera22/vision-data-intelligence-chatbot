import streamlit as st
from common import configure_page, backend_post, render_analysis_selector

configure_page("Chat Assistant")

st.title("Chat Assistant")
st.write("Ask natural language questions about the latest or selected visual analysis.")

if "messages" not in st.session_state:
    st.session_state.messages = []

analysis_id = render_analysis_selector()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

prompt = st.chat_input("Ask about the image, video, objects, motion, anomalies, or patterns")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.write(prompt)

    payload = {
        "question": prompt,
        "analysis_id": analysis_id
    }

    result = backend_post("/chat", json=payload)

    if result:
        answer = result.get("answer", "No answer returned.")
    else:
        answer = "Backend did not return a response."

    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        st.write(answer)
