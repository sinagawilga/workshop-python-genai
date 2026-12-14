from functools import wraps
import time
from typing import Callable, Optional


# ==========================================
# BAGIAN A: PERCOBAAN MATERI MODULE 01
# ==========================================
def demo_variables_and_prompt() -> None:
    model_name: str = "gemini-2.5-flash"
    temperature: float = 0.7
    max_tokens: int = 1024
    is_streaming: bool = True
    response: Optional[str] = None

    system_prompt = "You are a concise AI tutor."
    user_input = "Explain self-attention in simple terms."
    full_prompt = f"[System]\n{system_prompt}\n\n[User]\n{user_input}"

    print("=== 1. Variables & Prompt Assembly ===")
    print(f"Model: {model_name} | Temp: {temperature} | MaxTokens: {max_tokens}")
    print(f"Streaming: {is_streaming} | Response is None: {response is None}")
    print(full_prompt)
    print()


def demo_control_flow() -> None:
    print("=== 2. Control Flow ===")
    token_counts = [80, 350, 3000]
    for idx, count in enumerate(token_counts, start=1):
        if count < 100:
            category = "short"
        elif count < 500:
            category = "medium"
        elif count < 2000:
            category = "long"
        else:
            category = "very long"
        print(f"Case {idx} ({count} tokens) -> {category}")

    max_retries = 3
    attempt = 0
    while attempt < max_retries:
        attempt += 1
        print(f"Retry attempt {attempt}/{max_retries}")
        if attempt == 2:
            print("Connection succeeded on attempt 2!")
            break
        time.sleep(0.01)
    else:
        print("All retries failed.")
    print()


def create_api_payload(model: str, **kwargs) -> dict:
    payload = {"model": model}
    payload.update(kwargs)
    return payload


def make_counter(start: int = 0) -> Callable[[], int]:
    count = [start]

    def increment() -> int:
        count[0] += 1
        return count[0]

    return increment


class APIError(Exception):
    """Raised when an AI API returns an error response."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def call_api_with_retry(
    prompt: str, max_retries: int = 3, backoff_seconds: float = 0.05
) -> str:
    for attempt in range(1, max_retries + 1):
        try:
            if attempt < 3:
                raise APIError("Rate limit exceeded", 429)
            return f"Success response for: '{prompt}'"
        except APIError as e:
            if e.status_code == 429 and attempt < max_retries:
                wait = backoff_seconds * attempt
                print(f"Rate limited (429). Retrying in {wait:.2f}s...")
                time.sleep(wait)
            else:
                raise


# ==========================================
# BAGIAN B: LATIHAN 1.7 (MODULE 01 EXERCISES)
# ==========================================

# Latihan 1: Estimasi biaya berdasarkan dict biaya per 1K tokens
def estimate_cost_per_1k(model: str, tokens: int) -> float:
    cost_per_1k: dict[str, float] = {
        "gpt-4o": 0.0025,
        "gpt-4o-mini": 0.00015,
        "claude-sonnet-4-5": 0.003,
        "gemini-2.5-flash": 0.0003,
    }
    if model not in cost_per_1k:
        raise ValueError(f"Unknown model: {model}")
    return (tokens / 1000) * cost_per_1k[model]


# Latihan 2: Decorator retry n kali dengan jeda tetap pada exception apa pun
def retry_fixed(n: int = 3, sleep_seconds: float = 0.05):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_err = None
            for attempt in range(1, n + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as err:
                    last_err = err
                    print(f"[retry_fixed] Attempt {attempt}/{n} failed: {err}")
                    if attempt < n:
                        time.sleep(sleep_seconds)
            raise last_err

        return wrapper

    return decorator


flaky_counter = {"calls": 0}


@retry_fixed(n=3, sleep_seconds=0.02)
def unstable_task() -> str:
    flaky_counter["calls"] += 1
    if flaky_counter["calls"] < 3:
        raise RuntimeError("Temporary network glitch")
    return "Task completed on 3rd try!"


# Latihan 3: Pemetaan nilai 0.0-1.0 ke kategori
def map_score_level(score: float) -> str:
    if not (0.0 <= score <= 1.0):
        raise ValueError(f"Score must be between 0.0 and 1.0, got {score}")
    if score <= 0.3:
        return "low"
    elif score <= 0.7:
        return "medium"
    else:
        return "high"


# Latihan 4: Parse string token & cost memakai metode string saja (tanpa regex)
def parse_usage_summary(summary: str) -> tuple[int, float]:
    # Contoh format: "Tokens: 1250 | Cost: $0.00375"
    parts = summary.split("|")
    token_part = parts[0].split(":")[1].strip()
    cost_part = parts[1].split("$")[1].strip()
    return int(token_part), float(cost_part)


if __name__ == "__main__":
    demo_variables_and_prompt()
    demo_control_flow()

    print("=== 3. Payload, Closure & Exception Retry ===")
    payload = create_api_payload("gpt-4o", max_tokens=512, temperature=0.2)
    print("Payload:", payload)

    counter = make_counter(start=10)
    print("Counter:", counter(), counter(), counter())
    print(call_api_with_retry("What is LLM?"))

    print("\n=== 4. Module 01 Exercises (1.7) ===")
    print("Ex 1 Cost:", f"${estimate_cost_per_1k('gpt-4o', 2500):.6f}")
    print("Ex 2 Retry:", unstable_task())
    print("Ex 3 Score mapping:", map_score_level(0.2), map_score_level(0.5), map_score_level(0.85))
    parsed_tokens, parsed_cost = parse_usage_summary("Tokens: 1250 | Cost: $0.00375")
    print(f"Ex 4 Parsed -> tokens={parsed_tokens} ({type(parsed_tokens).__name__}), cost={parsed_cost} ({type(parsed_cost).__name__})")