import streamlit as st
from common import backend_post, configure_page, render_analysis_selector, show_images

configure_page("Chat Assistant")
st.title("Chat Assistant")

file_id = render_analysis_selector()
history = st.session_state.setdefault("chats", {}).setdefault(file_id, [])

for message in history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

prompt = st.chat_input("Ask about objects, motion, anomalies or patterns", max_chars=1000)

if prompt:
    history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    result = backend_post("/chat", json={"question": prompt, "file_id": file_id})
    if result:
        history.append({"role": "assistant", "content": result["answer"]})
        with st.chat_message("assistant"):
            st.write(result["answer"])
            st.caption("Answered by Gemini from the analysis data." if result["source"] == "gemini" else "Rule based answer.")
            if result["intent"] in {"heatmap", "anomaly"}:
                show_images(result["visuals"])
