from dataclasses import dataclass, field
import numpy as np


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Node:
    node_id: str
    text: str
    doc_id: str
    embedding: np.ndarray
    metadata: dict = field(default_factory=dict)


def simple_embed(text: str, dim: int = 24) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in text.lower().split():
        for idx, ch in enumerate(tok):
            slot = (abs(hash(f"li:{tok}:{idx}:{ch}")) + ord(ch)) % dim
            vec[slot] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class VectorStoreIndex:
    def __init__(self, documents: list[Document], chunk_size: int = 90):
        self.nodes: list[Node] = []
        for doc in documents:
            parts = [doc.text[i : i + chunk_size].strip() for i in range(0, len(doc.text), chunk_size)]
            for idx, part in enumerate(parts):
                if part:
                    self.nodes.append(
                        Node(
                            node_id=f"{doc.doc_id}_n{idx}",
                            text=part,
                            doc_id=doc.doc_id,
                            embedding=simple_embed(part),
                            metadata=dict(doc.metadata),
                        )
                    )

    def as_retriever(self, similarity_top_k: int = 2):
        nodes = self.nodes

        class _Retriever:
            def retrieve(self, query: str) -> list[tuple[Node, float]]:
                q_vec = simple_embed(query)
                scored = [(n, float(np.dot(n.embedding, q_vec))) for n in nodes]
                scored.sort(key=lambda item: item[1], reverse=True)
                return scored[:similarity_top_k]

        return _Retriever()

    def as_query_engine(self, similarity_top_k: int = 2):
        retriever = self.as_retriever(similarity_top_k=similarity_top_k)

        class _QueryEngine:
            def query(self, question: str) -> dict:
                hits = retriever.retrieve(question)
                source_nodes = [{"node_id": n.node_id, "score": round(s, 4)} for n, s in hits]
                best_text = hits[0][0].text if hits else "Tidak ditemukan node relevan."
                return {
                    "response": f"[LlamaIndex QueryEngine] {best_text}",
                    "source_nodes": source_nodes,
                }

        return _QueryEngine()


class SummaryIndex:
    def __init__(self, documents: list[Document]):
        self.documents = documents

    def synthesize(self) -> str:
        combined = " ".join(d.text.strip() for d in self.documents)
        return f"[SummaryIndex] Ringkasan {len(self.documents)} dokumen (total {len(combined)} karakter)."


if __name__ == "__main__":
    print("=== Module 10: LlamaIndex Simulation ===")
    docs = [
        Document("d1", "VectorStoreIndex memecah dokumen menjadi Node dan melakukan pencarian berbasis embedding.", {"source": "index.md"}),
        Document("d2", "SummaryIndex membantu mensintesis informasi lintas seluruh dokumen dalam indeks.", {"source": "summary.md"}),
    ]

    vec_index = VectorStoreIndex(docs, chunk_size=85)
    print(f"Total Nodes created: {len(vec_index.nodes)}")

    retriever = vec_index.as_retriever(similarity_top_k=2)
    retrieved = retriever.retrieve("bagaimana Node dicari pada VectorStoreIndex?")
    print("Retrieved nodes:", [(n.node_id, round(sc, 4)) for n, sc in retrieved])

    engine = vec_index.as_query_engine(similarity_top_k=2)
    print("QueryEngine output:", engine.query("Apa fungsi VectorStoreIndex?"))

    sum_index = SummaryIndex(docs)
    print(sum_index.synthesize())