from dataclasses import dataclass, field
import json
import re
from string import Formatter
from typing import Any, Callable


@dataclass
class ChatPromptTemplate:
    system_template: str
    human_template: str

    def format_messages(self, **kwargs: Any) -> list[dict[str, str]]:
        fmt = Formatter()
        needed = {
            fname
            for tpl in (self.system_template, self.human_template)
            for _, fname, _, _ in fmt.parse(tpl)
            if fname is not None
        }
        missing = needed - set(kwargs)
        if missing:
            raise ValueError(f"Missing prompt variables: {missing}")
        return [
            {"role": "system", "content": self.system_template.format(**kwargs)},
            {"role": "user", "content": self.human_template.format(**kwargs)},
        ]


class Runnable:
    """Komposisi chain sederhana bergaya LCEL menggunakan operator '|'."""

    def __init__(self, fn: Callable[[Any], Any]):
        self.fn = fn

    def __or__(self, other: "Runnable") -> "Runnable":
        return Runnable(lambda x: other.fn(self.fn(x)))

    def invoke(self, x: Any) -> Any:
        return self.fn(x)


@dataclass
class StructuredAnswer:
    topic: str
    summary: str
    confidence: float


def recursive_character_split(text: str, chunk_size: int = 90, overlap: int = 15) -> list[str]:
    separators = ["\n\n", "\n", ". ", " "]
    clean = text.strip()
    if len(clean) <= chunk_size:
        return [clean] if clean else []

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        segment = clean[start:end]
        if end < len(clean):
            for sep in separators:
                pos = segment.rfind(sep)
                if pos > chunk_size // 2:
                    end = start + pos + len(sep)
                    segment = clean[start:end]
                    break
        chunks.append(segment.strip())
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return [c for c in chunks if c]


class MessageHistoryStore:
    def __init__(self):
        self.sessions: dict[str, list[dict[str, str]]] = {}

    def append(self, session_id: str, role: str, content: str) -> None:
        self.sessions.setdefault(session_id, []).append({"role": role, "content": content})

    def get(self, session_id: str) -> list[dict[str, str]]:
        return list(self.sessions.get(session_id, []))


def run_rag_chain(question: str, docs: list[str], history_store: MessageHistoryStore, session_id: str) -> StructuredAnswer:
    prompt = ChatPromptTemplate(
        system_template="Kamu adalah asisten {role} yang ringkas dan akurat.",
        human_template="Konteks: {context}\nPertanyaan: {question}",
    )
    selected_context = " | ".join(docs[:2])
    _msgs = prompt.format_messages(role="LangChain RAG", context=selected_context, question=question)

    route_chain = Runnable(lambda q: "teknis" if any(w in q.lower() for w in ["chain", "split", "rag", "lcel"]) else "umum")
    route = route_chain.invoke(question)

    ans = StructuredAnswer(
        topic=f"LangChain ({route})",
        summary=f"Menjawab '{question}' berdasarkan {len(docs)} dokumen konteks.",
        confidence=0.92,
    )
    history_store.append(session_id, "user", question)
    history_store.append(session_id, "assistant", ans.summary)
    return ans


if __name__ == "__main__":
    print("=== Module 09: LangChain Simulation ===")
    sample_text = (
        "LCEL menyusun komponen prompt, model, dan parser secara deklaratif.\n\n"
        "Recursive character text splitter memecah dokumen panjang dengan overlap agar konteks tetap terjaga."
    )
    splits = recursive_character_split(sample_text, chunk_size=85, overlap=15)
    print(f"Split count: {len(splits)} -> {splits}")

    store = MessageHistoryStore()
    result = run_rag_chain("Bagaimana LCEL dan text splitter bekerja?", splits, store, "sess_a")
    print("Structured Output:", json.dumps(result.__dict__, indent=2))
    print("Session history turns:", len(store.get("sess_a")))