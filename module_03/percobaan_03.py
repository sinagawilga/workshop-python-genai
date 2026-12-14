from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
import functools
from string import Formatter
import time
from typing import Any, Optional


# ==========================================
# BAGIAN A: PERCOBAAN MATERI MODULE 03
# ==========================================
class ConversationHistory:
    def __init__(self, max_turns: int = 10, system_prompt: str = ""):
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self._messages: list[dict] = []

    def add(self, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(f"Invalid role: {role!r}")
        self._messages.append({"role": role, "content": content})
        if len(self._messages) > self.max_turns * 2:
            self._messages = self._messages[-(self.max_turns * 2) :]

    def __len__(self) -> int:
        return len(self._messages)

    def __repr__(self) -> str:
        return f"ConversationHistory(turns={len(self._messages)}, max={self.max_turns})"


class BaseLLMClient(ABC):
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    @abstractmethod
    def complete(self, messages: list[dict], **kwargs) -> str:
        pass


class MockGeminiClient(BaseLLMClient):
    def complete(self, messages: list[dict], **kwargs) -> str:
        last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        return f"[Mock Gemini ({self.model})] Echo: {last_user}"


def cache_result(func):
    _cache: dict = {}

    @functools.wraps(func)
    def wrapper(*args):
        if args not in _cache:
            _cache[args] = func(*args)
        return _cache[args]

    return wrapper


@cache_result
def get_mock_embedding(text: str) -> list[float]:
    time.sleep(0.01)
    return [round((hash(text) % 100) / 100.0, 2), 0.42, 0.87]


@dataclass
class LLMConfig:
    model: str
    temperature: float = 0.7
    max_tokens: int = 1024
    top_p: float = 1.0
    stop_sequences: list[str] = field(default_factory=list)
    system_prompt: Optional[str] = None

    def __post_init__(self):
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"temperature must be 0-2, got {self.temperature}")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

    @property
    def as_dict(self) -> dict:
        d = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
        }
        if self.stop_sequences:
            d["stop_sequences"] = self.stop_sequences
        if self.system_prompt:
            d["system"] = self.system_prompt
        return d


# ==========================================
# BAGIAN B: LATIHAN 3.6 (MODULE 03 EXERCISES)
# ==========================================

# Latihan 1: RateLimiter membatasi maksimal N panggilan per menit (atau jendela waktu)
class RateLimiter:
    def __init__(self, max_calls_per_minute: int, window_seconds: float = 60.0):
        self.max_calls = max_calls_per_minute
        self.window = window_seconds
        self.timestamps: deque[float] = deque()

    def acquire(self) -> None:
        now = time.monotonic()
        while self.timestamps and (now - self.timestamps[0]) >= self.window:
            self.timestamps.popleft()

        if len(self.timestamps) >= self.max_calls:
            sleep_time = self.window - (now - self.timestamps[0])
            if sleep_time > 0:
                print(f"[RateLimiter] Limit reached, sleeping {sleep_time:.2f}s...")
                time.sleep(sleep_time)
            now = time.monotonic()
            while self.timestamps and (now - self.timestamps[0]) >= self.window:
                self.timestamps.popleft()

        self.timestamps.append(time.monotonic())


# Latihan 2: PromptTemplate dataclass dengan validasi placeholder otomatis
@dataclass
class PromptTemplate:
    name: str
    template: str
    required_vars: list[str] = field(default_factory=list)

    def __post_init__(self):
        formatter = Formatter()
        self.required_vars = [
            fname for _, fname, _, _ in formatter.parse(self.template) if fname is not None
        ]

    def render(self, **kwargs: Any) -> str:
        missing = set(self.required_vars) - set(kwargs)
        if missing:
            raise ValueError(f"Missing placeholders: {missing}")
        return self.template.format(**kwargs)


# Latihan 3: Parametrised retry decorator @retry(max_attempts=..., delay=...)
def retry(max_attempts: int = 3, delay: float = 0.05):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    last_error = exc
                    print(f"[retry] Attempt {attempt}/{max_attempts} failed: {exc}")
                    if attempt < max_attempts:
                        time.sleep(delay)
            raise last_error

        return wrapper

    return decorator


attempt_state = {"count": 0}


@retry(max_attempts=3, delay=0.02)
def flaky_service() -> str:
    attempt_state["count"] += 1
    if attempt_state["count"] < 3:
        raise ConnectionError("Simulated transient failure")
    return "Flaky service succeeded on attempt 3!"


if __name__ == "__main__":
    print("=== 1. OOP, Inheritance, Cache & Dataclass ===")
    history = ConversationHistory(max_turns=5, system_prompt="Be concise.")
    history.add("user", "What is Transformer?")
    history.add("assistant", "An architecture based on self-attention.")
    print(history)

    client = MockGeminiClient("demo-key", "gemini-2.5-flash")
    print(client.complete([{"role": "user", "content": "Hello Gen AI"}]))

    e1 = get_mock_embedding("What is RAG?")
    e2 = get_mock_embedding("What is RAG?")
    print("Cached embedding equal:", e1 == e2, "| Value:", e1)

    cfg = LLMConfig(model="gemini-2.5-flash", temperature=0.3, system_prompt="Concise tutor")
    print("Config dict:", cfg.as_dict)

    print("\n=== 2. Module 03 Exercises (3.6) ===")
    # Gunakan window 1 detik agar demo 5 panggilan cepat selesai dalam ~1 detik
    limiter = RateLimiter(max_calls_per_minute=3, window_seconds=1.0)
    for i in range(1, 6):
        limiter.acquire()
        print(f"Ex 1 Call {i} executed at {time.strftime('%H:%M:%S')}")

    tpl = PromptTemplate(
        name="qa",
        template="Role: {role}\nQuestion: {question}",
    )
    print("Ex 2 Rendered Template:\n" + tpl.render(role="AI Tutor", question="What is LoRA?"))
    print("Ex 3 Retry Decorator:", flaky_service())