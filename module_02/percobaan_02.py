from collections import defaultdict
from typing import Generator, Iterable, NamedTuple


# ==========================================
# BAGIAN A: PERCOBAAN MATERI MODULE 02
# ==========================================
class EmbeddingResult(NamedTuple):
    text: str
    vector: list[float]
    model: str


def chunk_text(
    text: str, chunk_size: int = 100, overlap: int = 20
) -> Generator[str, None, None]:
    """Yield overlapping text chunks lazily."""
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        yield text[start:end]
        start += max(1, chunk_size - overlap)


def demo_data_structures() -> None:
    print("=== 1. Lists, Dicts, Sets & NamedTuple ===")
    conversation = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi! How can I help?"},
        {"role": "user", "content": "Explain embeddings."},
    ]
    print("Messages count:", len(conversation), "| Last:", conversation[-1])

    usage: dict[str, dict[str, int]] = defaultdict(lambda: {"input": 0, "output": 0})
    usage["gemini-2.5-flash"]["input"] += 400
    usage["gemini-2.5-flash"]["output"] += 220
    for model, counts in usage.items():
        print(f"Usage {model}: {counts['input'] + counts['output']} total tokens")

    doc_ids = ["doc_3", "doc_1", "doc_3", "doc_7"]
    print("Unique doc IDs:", set(doc_ids))

    emb = EmbeddingResult(text="Hello world", vector=[0.12, -0.34, 0.89], model="text-embedding-3-small")
    print(f"EmbeddingResult -> text={emb.text!r}, model={emb.model}, dims={len(emb.vector)}")
    print()


def demo_comprehensions_and_generators() -> None:
    print("=== 2. Comprehensions & Generators ===")
    messages = [
        {"role": "user", "content": "What is RAG?"},
        {"role": "assistant", "content": "RAG stands for Retrieval-Augmented Generation."},
        {"role": "user", "content": "Give an example."},
    ]
    user_msgs = [m["content"] for m in messages if m["role"] == "user"]
    print("User messages:", user_msgs)

    models = ["gpt-4o", "claude-sonnet-4-5", "gemini-1.5-pro"]
    context_windows = [128_000, 200_000, 1_000_000]
    large_ctx = {m: c for m, c in zip(models, context_windows) if c > 150_000}
    print("Large context (>150K):", large_ctx)

    sample_doc = "Transformers use self-attention to process tokens in parallel across long sequences. " * 4
    chunks = list(chunk_text(sample_doc, chunk_size=80, overlap=15))
    print(f"Generated {len(chunks)} chunks | First chunk len={len(chunks[0])}")
    print()


# ==========================================
# BAGIAN B: LATIHAN 2.7 (MODULE 02 EXERCISES)
# ==========================================

# Latihan 1: Filter latency < 500ms & urutkan berdasarkan token count naik
def filter_fast_responses(responses: list[dict]) -> list[dict]:
    return sorted(
        [r for r in responses if r["latency"] < 500],
        key=lambda r: r["tokens"],
    )


# Latihan 2: Fungsi ringkasan teks dengan key 'word_count' dan 'char_count'
def summarize_text_stats(text: str) -> dict[str, int]:
    return {
        "word_count": len(text.split()),
        "char_count": len(text),
    }


# Latihan 3: Generator batch berukuran batch_size dari iterable apa pun
def batch_items(iterable: Iterable, batch_size: int) -> Generator[list, None, None]:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    batch: list = []
    for item in iterable:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


# Latihan 4: Operasi set untuk mencari model yang ada di fast_models sekaligus cheap_models
def fast_and_cheap_models(fast_models: list[str], cheap_models: list[str]) -> set[str]:
    return set(fast_models) & set(cheap_models)


if __name__ == "__main__":
    demo_data_structures()
    demo_comprehensions_and_generators()

    print("=== 3. Module 02 Exercises (2.7) ===")
    api_responses = [
        {"model": "gpt-4o", "tokens": 520, "latency": 410},
        {"model": "gemini-2.5-flash", "tokens": 210, "latency": 180},
        {"model": "claude-sonnet-4-5", "tokens": 310, "latency": 640},
        {"model": "gpt-4o-mini", "tokens": 150, "latency": 220},
    ]
    print("Ex 1 Fast (<500ms) sorted by tokens:", filter_fast_responses(api_responses))
    print("Ex 2 Text stats:", summarize_text_stats("Belajar Python untuk Generative AI"))
    print("Ex 3 Batches (size=3):", list(batch_items(range(1, 9), batch_size=3)))

    fast = ["gemini-2.5-flash", "gpt-4o-mini", "llama-3.1-8b"]
    cheap = ["gpt-4o-mini", "gemini-2.5-flash", "deepseek-chat"]
    print("Ex 4 Fast & cheap models:", fast_and_cheap_models(fast, cheap))