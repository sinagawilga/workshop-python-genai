import streamlit as st

st.set_page_config(page_title="GenAI RAG Playground", layout="wide")
st.title("GenAI RAG & Chat Playground")

with st.sidebar:
    model = st.selectbox("Model", ["gemini-2.5-flash", "gpt-4o-mini"])
    temperature = st.slider("Temperature", 0.0, 1.5, 0.3, 0.1)
    if st.button("Clear Chat"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Tanyakan sesuatu tentang materi Gen-AI..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    reply = f"[{model} | T={temperature}] Respons untuk: {prompt}"
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
