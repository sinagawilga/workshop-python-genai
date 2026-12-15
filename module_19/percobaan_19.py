from dataclasses import dataclass, field
import time
from typing import Any


class ValidationError(Exception):
    pass


@dataclass
class ChatRequest:
    prompt: str
    model: str = "gemini-2.5-flash"
    max_tokens: int = 512
    temperature: float = 0.7

    def validate(self) -> None:
        if not self.prompt or not self.prompt.strip():
            raise ValidationError("Field 'prompt' tidak boleh kosong.")
        if self.max_tokens < 1 or self.max_tokens > 8192:
            raise ValidationError("Field 'max_tokens' harus berada pada rentang 1..8192.")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValidationError("Field 'temperature' harus berada pada rentang 0.0..2.0.")


@dataclass
class ChatResponsePayload:
    status_code: int
    data: dict[str, Any]


@dataclass
class GenAIServiceRouter:
    """Simulasi endpoint router FastAPI untuk layanan Gen-AI."""

    docs: list[str] = field(
        default_factory=lambda: [
            "FastAPI menyediakan validasi data otomatis, dokumentasi OpenAPI, dan dukungan async.",
            "Endpoint /chat dan /rag/query umum dipakai untuk menyajikan layanan inferensi LLM.",
        ]
    )

    def health_endpoint(self) -> ChatResponsePayload:
        return ChatResponsePayload(status_code=200, data={"status": "ok", "service": "genai-api"})

    def chat_endpoint(self, req: ChatRequest) -> ChatResponsePayload:
        start = time.perf_counter()
        try:
            req.validate()
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            answer = f"[{req.model}] Respons untuk prompt '{req.prompt.strip()}'."
            return ChatResponsePayload(
                status_code=200,
                data={
                    "model": req.model,
                    "answer": answer,
                    "tokens_used": len(req.prompt.split()) + len(answer.split()),
                    "latency_ms": elapsed_ms,
                },
            )
        except ValidationError as err:
            return ChatResponsePayload(status_code=422, data={"error": str(err)})


if __name__ == "__main__":
    print("=== Module 19: FastAPI Service & Schema Validation ===")
    api = GenAIServiceRouter()

    print("GET /health ->", api.health_endpoint())

    valid_req = ChatRequest(prompt="Jelaskan keuntungan FastAPI untuk AI", model="gemini-2.5-flash", temperature=0.4)
    print("POST /chat (valid) ->", api.chat_endpoint(valid_req))

    invalid_req = ChatRequest(prompt="   ", temperature=3.5)
    print("POST /chat (invalid) ->", api.chat_endpoint(invalid_req))