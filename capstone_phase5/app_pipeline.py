from dataclasses import dataclass, field
import json
import pathlib
import time
import uuid


@dataclass
class PipelineRequest:
    session_id: str
    query: str
    top_k: int = 2


class EndToEndGenAIService:
    def __init__(self):
        self.knowledge_base = [
            "RAG mengambil potongan dokumen relevan sebelum model menyusun jawaban.",
            "Memori sesi menjaga konteks percakapan serta preferensi pengguna.",
            "Observability mencatat latensi, jumlah token, dan status evaluasi tiap permintaan.",
        ]
        self.sessions: dict[str, list[dict[str, str]]] = {}
        self.traces: list[dict] = []

    def _retrieve(self, query: str, top_k: int) -> list[str]:
        q_tokens = set(query.lower().split())
        ranked = sorted(
            self.knowledge_base,
            key=lambda doc: len(q_tokens & set(doc.lower().split())),
            reverse=True,
        )
        return ranked[:top_k]

    def handle_request(self, req: PipelineRequest) -> dict:
        t0 = time.perf_counter()
        if not req.query.strip():
            return {"status": "error", "message": "Query tidak boleh kosong."}

        history = self.sessions.setdefault(req.session_id, [])
        contexts = self._retrieve(req.query, req.top_k)
        answer = f"[Session {req.session_id}] {contexts[0]} (Konteks aktif: {len(contexts)} bagian)"

        history.append({"role": "user", "content": req.query})
        history.append({"role": "assistant", "content": answer})

        latency_ms = round((time.perf_counter() - t0) * 1000 + 8.5, 2)
        trace_id = str(uuid.uuid4())[:8]
        trace_record = {
            "trace_id": trace_id,
            "session_id": req.session_id,
            "query": req.query,
            "latency_ms": latency_ms,
            "history_turns": len(history),
        }
        self.traces.append(trace_record)

        return {
            "status": "ok",
            "trace_id": trace_id,
            "answer": answer,
            "latency_ms": latency_ms,
        }


if __name__ == "__main__":
    print("=== End-to-End Capstone (Post-Phase 5) ===")
    svc = EndToEndGenAIService()
    r1 = svc.handle_request(PipelineRequest("sess_capstone", "Bagaimana RAG dan memori bekerja bersama?"))
    r2 = svc.handle_request(PipelineRequest("sess_capstone", "Bagaimana observability memantau latensi?"))

    print("Result 1:", r1)
    print("Result 2:", r2)

    out_path = pathlib.Path("capstone_phase5/output/capstone_traces.json")
    out_path.write_text(json.dumps(svc.traces, indent=2), encoding="utf-8")
    print(f"Traces saved to: {out_path}")