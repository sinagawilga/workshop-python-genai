from dataclasses import dataclass, field
import hashlib
import numpy as np


@dataclass
class DocChunk:
    chunk_id: str
    text: str
    embedding: np.ndarray
    metadata: dict = field(default_factory=dict)


def embed_text(text: str, dim: int = 32) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in text.lower().split():
        for i, ch in enumerate(tok):
            slot = (abs(hash(f"t15:{tok}:{i}:{ch}")) + ord(ch)) % dim
            vec[slot] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def split_chunks(text: str, chunk_size: int, overlap: int = 15) -> list[str]:
    clean = " ".join(text.split())
    step = max(1, chunk_size - overlap)
    return [clean[i : i + chunk_size] for i in range(0, len(clean), step) if clean[i : i + chunk_size]]


class MiniRAGStore:
    def __init__(self, chunk_size: int = 100):
        self.chunk_size = chunk_size
        self.chunks: list[DocChunk] = []
        self._hashes: set[str] = set()

    def ingest(self, docs: list[tuple[str, str, dict]]) -> int:
        count = 0
        for doc_id, body, meta in docs:
            for idx, part in enumerate(split_chunks(body, self.chunk_size)):
                h = hashlib.sha256(part.lower().encode("utf-8")).hexdigest()
                if h in self._hashes:
                    continue
                self._hashes.add(h)
                self.chunks.append(
                    DocChunk(
                        chunk_id=f"{doc_id}_c{idx}",
                        text=part,
                        embedding=embed_text(part),
                        metadata={"doc_id": doc_id, **meta},
                    )
                )
                count += 1
        return count

    def search(self, query: str, top_k: int = 3, filters: dict | None = None) -> list[tuple[DocChunk, float]]:
        q_vec = embed_text(query)
        pool = [
            c for c in self.chunks
            if not filters or all(c.metadata.get(k) == v for k, v in filters.items())
        ]
        scored = [(c, float(np.dot(c.embedding, q_vec))) for c in pool]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def build_budgeted_context(results: list[tuple[DocChunk, float]], max_tokens: int = 45) -> str:
    """Tugas 3: Susun konteks tanpa melebihi estimasi max_tokens (~1 kata = 1.3 token)."""
    lines: list[str] = []
    used_tokens = 0
    for chunk, score in results:
        est_tokens = int(len(chunk.text.split()) * 1.3) + 4
        if used_tokens + est_tokens > max_tokens and lines:
            break
        lines.append(f"[{chunk.chunk_id} | score={score:.2f}] {chunk.text}")
        used_tokens += est_tokens
    return "\n".join(lines)


def answer_with_citations(store: MiniRAGStore, query: str, filters: dict | None = None) -> dict:
    """Tugas 4: Kembalikan jawaban lengkap dengan daftar sumber sitasi."""
    hits = store.search(query, top_k=2, filters=filters)
    context = build_budgeted_context(hits, max_tokens=60)
    citations = [c.chunk_id for c, _ in hits]
    summary = hits[0][0].text if hits else "Informasi tidak ditemukan."
    return {
        "query": query,
        "answer": f"{summary} (Sumber: {', '.join(citations)})",
        "citations": citations,
        "context_used": context,
    }


if __name__ == "__main__":
    corpus = [
        ("rag_intro", "RAG menghubungkan retrieval dokumen eksternal dengan LLM agar jawaban faktual dan terverifikasi.", {"topic": "rag", "year": 2025}),
        ("rag_chunk", "Ukuran chunk kecil meningkatkan presisi pencarian spesifik, sedangkan chunk besar menjaga konteks luas.", {"topic": "rag", "year": 2026}),
        ("mem_note", "Memori jangka panjang menyimpan preferensi pengguna lintas sesi percakapan.", {"topic": "memory", "year": 2026}),
    ]

    print("=== Tugas Module 15: RAG Fundamentals ===")
    # Tugas 1: Bandingkan chunk_size=60 vs chunk_size=140
    for size in (60, 140):
        st = MiniRAGStore(chunk_size=size)
        total = st.ingest(corpus)
        top_hit = st.search("presisi pencarian ukuran chunk", top_k=1)[0]
        print(f"Tugas 1 (chunk_size={size}) -> total_chunks={total} | top_id={top_hit[0].chunk_id} (sim={top_hit[1]:.4f})")

    # Tugas 2, 3, 4: Filter metadata, token budget, & sitasi
    main_store = MiniRAGStore(chunk_size=110)
    main_store.ingest(corpus)
    qa_out = answer_with_citations(
        main_store,
        "Bagaimana pengaruh ukuran chunk pada pencarian?",
        filters={"topic": "rag", "year": 2026},
    )
    print("\nTugas 2-4 Filtered QA Result:")
    print("  Answer   :", qa_out["answer"])
    print("  Citations:", qa_out["citations"])
    print("  Context  :\n" + qa_out["context_used"])