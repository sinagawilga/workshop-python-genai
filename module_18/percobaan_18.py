from dataclasses import dataclass, field


@dataclass
class StreamlitSessionState:
    """Simulasi st.session_state untuk riwayat chat, konfigurasi, dan metrik sesi."""

    model: str = "gemini-2.5-flash"
    temperature: float = 0.3
    top_k: int = 3
    messages: list[dict[str, str]] = field(default_factory=list)
    total_requests: int = 0

    def reset(self) -> None:
        self.messages.clear()
        self.total_requests = 0


class GenAIStreamlitController:
    def __init__(self, state: StreamlitSessionState):
        self.state = state
        self.knowledge_base = [
            "Streamlit memudahkan pembuatan UI interaktif untuk aplikasi LLM dan RAG.",
            "Session state menjaga riwayat chat serta parameter model antar interaksi pengguna.",
            "Streaming output meningkatkan pengalaman pengguna saat model menghasilkan respons panjang.",
        ]

    def retrieve_context(self, query: str) -> list[str]:
        q_words = set(query.lower().split())
        scored = []
        for doc in self.knowledge_base:
            overlap = len(q_words & set(doc.lower().split()))
            scored.append((overlap, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[: self.state.top_k]]

    def submit_prompt(self, user_prompt: str) -> dict:
        self.state.messages.append({"role": "user", "content": user_prompt})
        contexts = self.retrieve_context(user_prompt)
        assistant_reply = (
            f"[{self.state.model} | temp={self.state.temperature}] "
            f"Jawaban berbasis konteks ({len(contexts)} item): {contexts[0]}"
        )
        self.state.messages.append({"role": "assistant", "content": assistant_reply})
        self.state.total_requests += 1
        return {
            "reply": assistant_reply,
            "contexts": contexts,
            "turn_count": len(self.state.messages),
            "total_requests": self.state.total_requests,
        }


def render_streamlit_script_template() -> str:
    return """import streamlit as st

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
"""


if __name__ == "__main__":
    print("=== Module 18: Streamlit App Controller & UI Flow ===")
    state = StreamlitSessionState(model="gemini-2.5-flash", temperature=0.2, top_k=2)
    ctrl = GenAIStreamlitController(state)

    out1 = ctrl.submit_prompt("Bagaimana session state bekerja di Streamlit?")
    out2 = ctrl.submit_prompt("Mengapa streaming penting untuk aplikasi LLM?")

    print("Turn 1 Reply:", out1["reply"])
    print("Turn 2 Reply:", out2["reply"])
    print(f"Session Summary -> total_requests={state.total_requests}, messages={len(state.messages)}")

    app_file = "module_18/output/streamlit_app_preview.py"
    with open(app_file, "w", encoding="utf-8") as f:
        f.write(render_streamlit_script_template())
    print(f"Saved runnable Streamlit template to: {app_file}")