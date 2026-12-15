from dataclasses import dataclass, field
import numpy as np


def text_to_vec(text: str, dim: int = 24) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for w in text.lower().split():
        for i, ch in enumerate(w):
            pos = (abs(hash(f"vdb:{w}:{i}:{ch}")) + ord(ch)) % dim
            v[pos] += 1.0
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


@dataclass
class VectorRecord:
    record_id: str
    text: str
    vector: np.ndarray
    metadata: dict = field(default_factory=dict)


class LocalVectorDB:
    """Simulasi koleksi Vector DB (ChromaDB / Pinecone / Weaviate) dengan CRUD & hybrid search."""

    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self._data: dict[str, VectorRecord] = {}

    def upsert(self, items: list[tuple[str, str, dict]]) -> int:
        for rec_id, text, meta in items:
            self._data[rec_id] = VectorRecord(
                record_id=rec_id,
                text=text,
                vector=text_to_vec(text),
                metadata=dict(meta),
            )
        return len(items)

    def update(self, rec_id: str, new_text: str | None = None, new_meta: dict | None = None) -> bool:
        if rec_id not in self._data:
            return False
        rec = self._data[rec_id]
        if new_text is not None:
            rec.text = new_text
            rec.vector = text_to_vec(new_text)
        if new_meta is not None:
            rec.metadata.update(new_meta)
        return True

    def delete(self, rec_id: str) -> bool:
        return self._data.pop(rec_id, None) is not None

    def hybrid_query(self, query_text: str, top_k: int = 3, where: dict | None = None, alpha: float = 0.7) -> list[tuple[str, float, str]]:
        q_vec = text_to_vec(query_text)
        q_terms = set(query_text.lower().split())
        candidates = [
            rec
            for rec in self._data.values()
            if not where or all(rec.metadata.get(k) == v for k, v in where.items())
        ]

        scored: list[tuple[str, float, str]] = []
        for rec in candidates:
            dense_sim = float(np.dot(rec.vector, q_vec))
            doc_terms = set(rec.text.lower().split())
            bm25_proxy = len(q_terms & doc_terms) / max(1, len(q_terms))
            score = alpha * dense_sim + (1.0 - alpha) * bm25_proxy
            scored.append((rec.record_id, score, rec.text))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


if __name__ == "__main__":
    print("=== Module 11: Vector Databases Simulation ===")
    db = LocalVectorDB(collection_name="genai_notes")
    db.upsert(
        [
            ("vec_1", "ChromaDB cocok untuk penyimpanan vektor lokal dan persisten.", {"db": "chroma", "tier": "local"}),
            ("vec_2", "Pinecone menawarkan indeks serverless terkelola untuk skala produksi.", {"db": "pinecone", "tier": "cloud"}),
            ("vec_3", "Weaviate mendukung hybrid search gabungan vektor dan BM25.", {"db": "weaviate", "tier": "hybrid"}),
        ]
    )
    print("Initial count:", len(db._data))

    res = db.hybrid_query("hybrid search vektor dan BM25", top_k=2)
    print("Hybrid query top-2:", [(rid, round(sc, 4)) for rid, sc, _ in res])

    filtered = db.hybrid_query("indeks produksi", top_k=2, where={"tier": "cloud"})
    print("Filtered (tier='cloud'):", [(rid, round(sc, 4)) for rid, sc, _ in filtered])

    db.update("vec_1", new_meta={"tier": "embedded"})
    db.delete("vec_2")
    print("After update & delete, count:", len(db._data), "| vec_1 meta:", db._data["vec_1"].metadata)