import numpy as np


def embed_dense(text: str, dim: int = 32) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for w in text.lower().split():
        for i, ch in enumerate(w):
            idx = (abs(hash(f"t16:{w}:{i}:{ch}")) + ord(ch)) % dim
            v[idx] += 1.0
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def score_lexical(query: str, text: str) -> float:
    q_set = {w.strip(".,?!") for w in query.lower().split() if len(w) > 2}
    d_list = [w.strip(".,?!") for w in text.lower().split()]
    if not q_set or not d_list:
        return 0.0
    return sum(1 for w in d_list if w in q_set) / len(d_list)


def decompose_query(complex_query: str) -> list[str]:
    """Tugas 1: Pecah kueri majemuk menjadi sub-kueri terfokus."""
    parts = [p.strip(" ?.") for p in complex_query.replace(" dan ", "|").split("|") if p.strip()]
    return parts if len(parts) > 1 else [complex_query]


def hybrid_rank(query: str, docs: list[dict], alpha: float = 0.5) -> list[tuple[str, float]]:
    """Tugas 2: Gabungkan skor dense (alpha) dan leksikal (1 - alpha)."""
    q_vec = embed_dense(query)
    ranked = []
    for d in docs:
        d_score = float(np.dot(embed_dense(d["text"]), q_vec))
        l_score = score_lexical(query, d["text"])
        ranked.append((d["id"], alpha * d_score + (1.0 - alpha) * l_score))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def rrf_fuse(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Tugas 3: Reciprocal Rank Fusion untuk menggabungkan beberapa daftar ranking."""
    fused: dict[str, float] = {}
    for r_list in ranked_lists:
        for rank, doc_id in enumerate(r_list, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def run_eval_harness(eval_cases: list[dict], docs: list[dict]) -> dict[str, float]:
    """Tugas 4: Hitung rata-rata Faithfulness, Answer Relevance, dan Context Recall."""
    doc_map = {d["id"]: d["text"] for d in docs}
    f_scores, r_scores, c_scores = [], [], []

    for case in eval_cases:
        sub_queries = decompose_query(case["query"])
        per_sub_rankings = [[doc_id for doc_id, _ in hybrid_rank(sq, docs, alpha=0.6)] for sq in sub_queries]
        fused = rrf_fuse(per_sub_rankings)
        top_ids = [doc_id for doc_id, _ in fused[:2]]

        contexts = [doc_map[i] for i in top_ids]
        generated_ans = " ".join(contexts)

        ctx_words = set(" ".join(contexts).lower().split())
        ans_words = [w for w in generated_ans.lower().split() if len(w) > 3]
        faithfulness = sum(1 for w in ans_words if w in ctx_words) / max(1, len(ans_words))

        q_words = {w.strip("?.,") for w in case["query"].lower().split() if len(w) > 3}
        a_words = {w.strip("?.,") for w in generated_ans.lower().split() if len(w) > 3}
        relevance = len(q_words & a_words) / max(1, len(q_words))

        gt = set(case["expected_ids"])
        recall = len(set(top_ids) & gt) / max(1, len(gt))

        f_scores.append(faithfulness)
        r_scores.append(relevance)
        c_scores.append(recall)

    return {
        "avg_faithfulness": round(float(np.mean(f_scores)), 4),
        "avg_answer_relevance": round(float(np.mean(r_scores)), 4),
        "avg_context_recall": round(float(np.mean(c_scores)), 4),
    }


if __name__ == "__main__":
    docs = [
        {"id": "d1", "text": "HyDE membuat dokumen jawaban hipotesis sebelum melakukan pencarian vektor."},
        {"id": "d2", "text": "Hybrid search memadukan pencarian semantik dense dan pencocokan kata kunci BM25."},
        {"id": "d3", "text": "RRF menggabungkan beberapa daftar hasil retrieval berdasarkan peringkat resiprokal."},
    ]

    print("=== Tugas Module 16: Advanced RAG Patterns ===")
    sub_q = decompose_query("Apa itu HyDE dan bagaimana cara kerja RRF?")
    print("Tugas 1 Decomposed sub-queries:", sub_q)

    print("\nTugas 2 Hybrid Alpha Comparison:")
    for alpha in (0.2, 0.5, 0.8):
        top = hybrid_rank("pencarian semantik BM25", docs, alpha=alpha)[0]
        print(f"  alpha={alpha} -> top={top[0]} (score={top[1]:.4f})")

    rankings = [[d for d, _ in hybrid_rank(sq, docs, alpha=0.6)] for sq in sub_q]
    fused_res = rrf_fuse(rankings)
    print("\nTugas 3 RRF Fused Results:", [(d, round(s, 4)) for d, s in fused_res])

    cases = [
        {"query": "Apa itu HyDE dan bagaimana cara kerja RRF?", "expected_ids": ["d1", "d3"]},
        {"query": "Bagaimana hybrid search memadukan BM25?", "expected_ids": ["d2"]},
    ]
    print("\nTugas 4 RAG Evaluation Harness:", run_eval_harness(cases, docs))