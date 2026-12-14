from dataclasses import dataclass, field
import pathlib
import numpy as np
import pandas as pd


# ==========================================
# BAGIAN A: PERCOBAAN MATERI MODULE 05
# ==========================================
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def top_k_similar(query: np.ndarray, corpus: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    norms = np.linalg.norm(corpus, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    normed = corpus / norms

    q_norm = np.linalg.norm(query)
    q_normed = query / (q_norm if q_norm > 0 else 1)

    sims = normed @ q_normed
    top_idx = np.argsort(sims)[::-1][:k]
    return [(int(i), float(sims[i])) for i in top_idx]


@dataclass
class EvalResult:
    prompt: str
    model: str
    response: str
    latency_ms: float
    score: float = field(default=0.0)


def demo_numpy_and_pandas() -> None:
    print("=== 1. NumPy Top-K Semantic Search ===")
    rng = np.random.default_rng(42)
    corpus = rng.standard_normal((10, 8))
    query = rng.standard_normal(8)
    for idx, score in top_k_similar(query, corpus, k=3):
        print(f"Doc {idx}: similarity = {score:.4f}")

    print("\n=== 2. Pandas GroupBy & Pivot Table ===")
    evals = pd.DataFrame(
        {
            "model": ["claude", "gpt-4o", "claude", "gpt-4o", "claude", "gpt-4o"],
            "task": ["qa", "qa", "summarise", "summarise", "code", "code"],
            "score": [0.91, 0.88, 0.85, 0.82, 0.93, 0.90],
            "latency_ms": [420, 380, 610, 550, 340, 300],
        }
    )
    summary = evals.groupby("model").agg(
        avg_score=("score", "mean"),
        avg_latency=("latency_ms", "mean"),
    )
    print(summary)
    print("\nPivot Table:")
    print(evals.pivot_table(values="score", index="model", columns="task", aggfunc="mean"))
    print()


# ==========================================
# BAGIAN B: LATIHAN 5.4 (MODULE 05 EXERCISES)
# ==========================================

# Latihan 1: Analisis CSV benchmark (20 baris, 4 model)
def exercise_1_benchmark_csv(work_dir: pathlib.Path) -> None:
    rng = np.random.default_rng(7)
    models = ["gpt-4o", "claude-sonnet-4-5", "gemini-2.5-flash", "llama-3.1-70b"]
    tasks = ["qa", "coding", "math", "summarization", "reasoning"]

    rows = []
    for i in range(20):
        rows.append(
            {
                "model": models[i % len(models)],
                "task": tasks[i % len(tasks)],
                "score": round(float(rng.uniform(0.75, 0.96)), 3),
                "latency_ms": round(float(rng.uniform(180, 650)), 1),
            }
        )
    csv_path = work_dir / "benchmark_20.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = pd.read_csv(csv_path)
    mean_per_model = df.groupby("model")["score"].mean().round(4)
    best_task = df.loc[df.groupby("model")["score"].idxmax()][["model", "task", "score"]]
    corr = df["score"].corr(df["latency_ms"])

    print("Ex 1 Mean score per model:\n", mean_per_model)
    print("Ex 1 Best task per model:\n", best_task.to_string(index=False))
    print(f"Ex 1 Score-Latency correlation: {corr:.4f}\n")


# Latihan 2: L2 normalisasi setiap baris matriks 2D
def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


# Latihan 3: Baca semua file .txt di folder menjadi DataFrame terurut
def read_txt_folder_to_df(folder: pathlib.Path) -> pd.DataFrame:
    records = []
    for file_path in folder.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        records.append(
            {
                "filename": file_path.name,
                "char_count": len(text),
                "word_count": len(text.split()),
            }
        )
    df = pd.DataFrame(records)
    return df.sort_values(by="word_count", ascending=False).reset_index(drop=True)


# Latihan 4: Pairwise cosine similarity matrix untuk 5 string
def pairwise_similarity_5_texts(texts: list[str], dim: int = 16) -> tuple[np.ndarray, tuple[int, int], float]:
    embeddings = []
    for text in texts:
        rng = np.random.default_rng(abs(hash(text)) % (2**31))
        embeddings.append(rng.standard_normal(dim))
    mat = l2_normalize_rows(np.array(embeddings))
    sim_matrix = mat @ mat.T

    # Cari pasangan berbeda dengan similarity tertinggi
    sim_no_diag = sim_matrix.copy()
    np.fill_diagonal(sim_no_diag, -np.inf)
    max_idx = np.unravel_index(np.argmax(sim_no_diag), sim_no_diag.shape)
    return sim_matrix, (int(max_idx[0]), int(max_idx[1])), float(sim_no_diag[max_idx])


if __name__ == "__main__":
    demo_numpy_and_pandas()

    print("=== 3. Module 05 Exercises (5.4) ===")
    work_dir = pathlib.Path("module_05/data_temp")
    work_dir.mkdir(parents=True, exist_ok=True)

    exercise_1_benchmark_csv(work_dir)

    raw_mat = np.array([[3.0, 4.0], [1.0, 2.0], [0.0, 5.0]])
    normed_mat = l2_normalize_rows(raw_mat)
    print("Ex 2 Row norms after L2 normalization:", np.linalg.norm(normed_mat, axis=1).round(6))

    (work_dir / "doc_a.txt").write_text("Transformer architecture uses self attention.", encoding="utf-8")
    (work_dir / "doc_b.txt").write_text("RAG combines retrieval and generation for accurate LLM answers.", encoding="utf-8")
    (work_dir / "doc_c.txt").write_text("Python is great.", encoding="utf-8")
    print("\nEx 3 Folder TXT summary:\n", read_txt_folder_to_df(work_dir))

    corpus_5 = [
        "Large language models predict next tokens.",
        "Neural networks learn via backpropagation.",
        "Vector databases store dense embeddings.",
        "Prompt engineering improves LLM outputs.",
        "Fine-tuning adapts pretrained models.",
    ]
    sim_mat, best_pair, best_score = pairwise_similarity_5_texts(corpus_5)
    print("\nEx 4 Pairwise Cosine Similarity Matrix:\n", np.round(sim_mat, 3))
    print(f"Highest similarity pair: Doc {best_pair[0]} & Doc {best_pair[1]} -> {best_score:.4f}")