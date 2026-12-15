from dataclasses import dataclass
import numpy as np


# ==========================================
# MODULE 08: EMBEDDINGS & SEMANTIC SEARCH
# ==========================================
def sentence_chunk_with_overlap(text: str, max_chars: int = 120, overlap_chars: int = 25) -> list[str]:
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        candidate = f"{current} {sent}.".strip() if current else f"{sent}."
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap_chars:] if overlap_chars > 0 else ""
                current = f"{tail} {sent}.".strip()
            else:
                chunks.append(f"{sent}.")
                current = ""
    if current:
        chunks.append(current)
    return chunks


def embed_text(text: str, dim: int = 32) -> np.ndarray:
    """Embedding deterministik berbasis karakter/n-gram untuk uji lokal."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = text.lower().split()
    for tok in tokens:
        for idx, ch in enumerate(tok):
            slot = (abs(hash(f"{tok}:{idx}:{ch}")) + ord(ch)) % dim
            vec[slot] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


@dataclass
class DocRecord:
    doc_id: str
    text: str
    vector: np.ndarray
    metadata: dict


class InMemoryVectorStore:
    def __init__(self):
        self.records: list[DocRecord] = []

    def add_documents(self, docs: list[tuple[str, str, dict]]) -> None:
        for doc_id, text, meta in docs:
            self.records.append(
                DocRecord(
                    doc_id=doc_id,
                    text=text,
                    vector=embed_text(text),
                    metadata=meta,
                )
            )

    def search(self, query: str, k: int = 3, topic_filter: str | None = None) -> list[tuple[str, float, str]]:
        q_vec = embed_text(query)
        candidates = [
            r for r in self.records if topic_filter is None or r.metadata.get("topic") == topic_filter
        ]
        scored = []
        for rec in candidates:
            sim = float(np.dot(rec.vector, q_vec))
            scored.append((rec.doc_id, sim, rec.text))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]


def retrieval_metrics(retrieved_ids: list[str], relevant_ids: set[str], k: int = 3) -> dict[str, float]:
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    precision_at_k = hits / k if k > 0 else 0.0
    recall_at_k = hits / len(relevant_ids) if relevant_ids else 0.0
    mrr = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant_ids:
            mrr = 1.0 / rank
            break
    return {
        f"precision@{k}": round(precision_at_k, 4),
        f"recall@{k}": round(recall_at_k, 4),
        "mrr": round(mrr, 4),
    }


if __name__ == "__main__":
    long_text = (
        "Embeddings mengubah teks menjadi vektor numerik berdimensi tetap. "
        "Cosine similarity mengukur kemiripan arah antar vektor embedding. "
        "Chunking memecah dokumen panjang agar konteks pencarian lebih tepat. "
        "Metadata filtering membantu menyaring dokumen sesuai topik atau sumber."
    )
    chunks = sentence_chunk_with_overlap(long_text, max_chars=110, overlap_chars=20)
    print(f"=== 1. Chunking ({len(chunks)} chunks) ===")
    for i, c in enumerate(chunks, start=1):
        print(f"  Chunk {i}: {c}")

    store = InMemoryVectorStore()
    store.add_documents(
        [
            ("d1", "Cosine similarity menghitung kemiripan vektor embedding pada semantic search.", {"topic": "search"}),
            ("d2", "Chunking dengan overlap menjaga kesinambungan informasi antar potongan teks.", {"topic": "chunking"}),
            ("d3", "Temperature mengatur ketajaman distribusi probabilitas saat decoding token.", {"topic": "decoding"}),
        ]
    )

    print("\n=== 2. Semantic Search & Metadata Filter ===")
    hits = store.search("kemiripan vektor embedding", k=2)
    for doc_id, score, txt in hits:
        print(f"  {doc_id} (sim={score:.4f}): {txt}")

    filtered_hits = store.search("potongan teks", k=2, topic_filter="chunking")
    print("  Filtered (topic='chunking'):", [(d, round(s, 4)) for d, s, _ in filtered_hits])

    print("\n=== 3. Retrieval Evaluation Metrics ===")
    retrieved = [h[0] for h in hits]
    metrics = retrieval_metrics(retrieved, relevant_ids={"d1", "d2"}, k=2)
    print("  Metrics:", metrics)