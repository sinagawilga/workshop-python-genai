from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass
import json
import os
import pathlib
import time
from dotenv import load_dotenv
import pandas as pd


# ==========================================
# BAGIAN A: PERCOBAAN MATERI MODULE 06
# ==========================================
@dataclass
class ChatMessage:
    role: str  # "user" or "assistant"
    content: str


@dataclass
class ChatResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


PRICING_PER_1M = {
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
}

CONTEXT_LIMITS = {
    "claude-sonnet-4-5": 200_000,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gemini-1.5-pro": 1_000_000,
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    if model not in PRICING_PER_1M:
        raise ValueError(f"Unknown model: {model}")
    p = PRICING_PER_1M[model]
    return (input_tokens * p["input"] + output_tokens * p["output"]) / 1_000_000


def fits_in_context(model: str, token_count: int, reserve_for_output: int = 2048) -> bool:
    limit = CONTEXT_LIMITS.get(model, 128_000)
    return (token_count + reserve_for_output) <= limit


class BaseLLMClient(ABC):
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    @abstractmethod
    def chat(
        self,
        messages: list[ChatMessage],
        system: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> ChatResponse:
        pass


class MockProviderClient(BaseLLMClient):
    """Klien simulasi agar percobaan berjalan tanpa kuota/kunci berbayar."""

    def chat(
        self,
        messages: list[ChatMessage],
        system: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> ChatResponse:
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        reply = f"[{self.model} | T={temperature}] Jawaban ringkas untuk: {last_user}"
        in_tok = max(1, len((system + " " + last_user).split()) * 2)
        out_tok = max(1, len(reply.split()) * 2)
        return ChatResponse(
            text=reply,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model=self.model,
        )


def get_model_info(model_name: str) -> dict:
    db = {
        "claude-sonnet-4-5": {"context_k": 200, "cost_input": 3.00, "cost_output": 15.00},
        "gpt-4o": {"context_k": 128, "cost_input": 2.50, "cost_output": 10.00},
        "gemini-1.5-pro": {"context_k": 1000, "cost_input": 1.25, "cost_output": 5.00},
    }
    return db.get(model_name, {"error": f"Unknown model: {model_name}"})


# ==========================================
# BAGIAN B: LATIHAN 6.8 (MODULE 06 EXERCISES)
# ==========================================

# Latihan 1: Retry dengan exponential backoff saat terjadi rate limit
class RateLimitError(Exception):
    pass


def retry_on_rate_limit(
    client: BaseLLMClient,
    messages: list[ChatMessage],
    max_retries: int = 5,
    base_delay: float = 0.05,
) -> ChatResponse:
    for attempt in range(1, max_retries + 1):
        try:
            if attempt < 3:
                raise RateLimitError("Simulated 429 rate limit")
            return client.chat(messages)
        except RateLimitError as err:
            if attempt >= max_retries:
                raise
            wait = base_delay * (2 ** (attempt - 1))
            print(f"[RateLimit] Attempt {attempt}/{max_retries} hit ({err}). Sleeping {wait:.2f}s...")
            time.sleep(wait)
    raise RuntimeError("Unreachable")


# Latihan 2: Pelacak akumulasi token dengan batas maksimum
class TokenBudgetExceededError(Exception):
    pass


class TokenUsageTracker:
    def __init__(self, max_total_tokens: int):
        self.max_total_tokens = max_total_tokens
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    def record(self, input_tokens: int, output_tokens: int) -> None:
        projected = self.total_tokens + input_tokens + output_tokens
        if projected > self.max_total_tokens:
            raise TokenBudgetExceededError(
                f"Budget exceeded: {projected} > {self.max_total_tokens} tokens"
            )
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens


# Latihan 3: Panggil beberapa model secara konkuren dan kembalikan DataFrame
async def query_models_concurrently(prompt: str, models: list[str]) -> pd.DataFrame:
    async def run_one(model_name: str) -> dict:
        t0 = time.perf_counter()
        await asyncio.sleep(0.03)
        client = MockProviderClient(api_key="demo-key", model=model_name)
        resp = client.chat([ChatMessage(role="user", content=prompt)])
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "model": model_name,
            "response_text": resp.text,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "latency_ms": round(elapsed_ms, 2),
        }

    rows = await asyncio.gather(*(run_one(m) for m in models))
    return pd.DataFrame(rows)


# Latihan 4: Stream token secara bertahap ke file
def stream_to_file(prompt: str, output_path: str) -> None:
    path = pathlib.Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    simulated_chunks = [
        f"Streaming response for: {prompt}\n",
        "1. Pisahkan instruksi sistem dan data pengguna.\n",
        "2. Pantau jumlah token agar tetap di dalam batas konteks.\n",
        "3. Gunakan retry dan logging untuk keandalan produksi.\n",
    ]
    with path.open("w", encoding="utf-8") as f:
        for chunk in simulated_chunks:
            f.write(chunk)
            f.flush()
            time.sleep(0.01)


async def main() -> None:
    load_dotenv()
    api_key_hint = "SET" if os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY") else "MOCK_MODE"
    print(f"=== 1. LLM API Client & Token Management (Env: {api_key_hint}) ===")

    client = MockProviderClient(api_key="test-key", model="claude-sonnet-4-5")
    history = [
        ChatMessage(role="user", content="Apa itu embeddings?"),
        ChatMessage(role="assistant", content="Representasi vektor padat dari teks."),
        ChatMessage(role="user", content="Bagaimana cara kerjanya di pencarian semantik?"),
    ]
    resp = client.chat(history, system="Jawab ringkas dalam Bahasa Indonesia.", temperature=0.3)
    cost = estimate_cost(resp.model, resp.input_tokens, resp.output_tokens)
    print("Reply:", resp.text)
    print(f"Tokens: {resp.input_tokens} in / {resp.output_tokens} out | Est. Cost: ${cost:.6f}")
    print("Fits in context (1200 tokens):", fits_in_context(resp.model, 1200))

    tool_call_sim = {"model_name": "gemini-1.5-pro"}
    print("Tool output:", json.dumps(get_model_info(**tool_call_sim)))

    print("\n=== 2. Module 06 Exercises (6.8) ===")
    retried = retry_on_rate_limit(client, [ChatMessage(role="user", content="Tes retry")])
    print("Ex 1 Retry success:", retried.text)

    tracker = TokenUsageTracker(max_total_tokens=200)
    tracker.record(40, 30)
    tracker.record(50, 40)
    print(f"Ex 2 Tracker total tokens: {tracker.total_tokens}/{tracker.max_total_tokens}")

    df_concurrent = await query_models_concurrently(
        "Jelaskan RAG secara singkat.",
        ["gpt-4o", "claude-sonnet-4-5", "gemini-2.5-flash"],
    )
    print("\nEx 3 Concurrent Models DataFrame:\n", df_concurrent[["model", "input_tokens", "output_tokens", "latency_ms"]])

    stream_file = pathlib.Path("module_06/output/streamed_reply.txt")
    stream_to_file("Prompt Engineering Basics", str(stream_file))
    print(f"\nEx 4 Streamed {stream_file.stat().st_size} bytes to {stream_file}")


if __name__ == "__main__":
    asyncio.run(main())