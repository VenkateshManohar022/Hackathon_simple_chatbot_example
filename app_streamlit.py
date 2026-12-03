### streamlit run app_streamlit.py

import streamlit as st
from ollama import Client

MODEL_NAME = "llama3.2:latest"
SYSTEM_PROMPT = "You are a helpful, concise assistant."

st.set_page_config(page_title="Ollama Llama 3.2 Chatbot")
st.title("Ollama Llama 3.2 Chatbot")
st.caption(f"Local chat powered by `{MODEL_NAME}` via Ollama.")

client = Client(host="http://localhost:11434")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask something..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}, *st.session_state.messages]

    with st.chat_message("assistant"):
        def stream_tokens():
            stream = client.chat(
                model=MODEL_NAME,
                messages=api_messages,
                stream=True,
            )
            for chunk in stream:
                token = chunk.message.content or ""
                if token:
                    yield token

        reply = st.write_stream(stream_tokens())

    st.session_state.messages.append({"role": "assistant", "content": reply})