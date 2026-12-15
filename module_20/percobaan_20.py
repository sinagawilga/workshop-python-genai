from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import pathlib
import time
import uuid


@dataclass
class TraceSpan:
    trace_id: str
    span_name: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ObservabilityTracer:
    def __init__(self):
        self.spans: list[TraceSpan] = []

    def record_span(
        self,
        span_name: str,
        model: str,
        prompt: str,
        completion: str,
        latency_ms: float,
        cost_per_1m_total: float = 1.50,
    ) -> TraceSpan:
        in_tok = max(1, int(len(prompt.split()) * 1.3))
        out_tok = max(1, int(len(completion.split()) * 1.3))
        cost = ((in_tok + out_tok) / 1_000_000) * cost_per_1m_total
        span = TraceSpan(
            trace_id=str(uuid.uuid4())[:8],
            span_name=span_name,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=round(latency_ms, 2),
            cost_usd=round(cost, 8),
        )
        self.spans.append(span)
        return span


@dataclass
class EvalSample:
    sample_id: str
    prompt: str
    required_keywords: list[str]
    max_latency_ms: float = 500.0
    expect_json: bool = False


def evaluate_suite(samples: list[EvalSample], tracer: ObservabilityTracer) -> dict:
    records = []
    for s in samples:
        t0 = time.perf_counter()
        if s.expect_json:
            output = json.dumps({"intent": "classification", "confidence": 0.95})
        else:
            output = f"Evaluasi {s.sample_id}: observability dan evaluation menjaga kualitas model."
        latency = (time.perf_counter() - t0) * 1000 + 12.0

        span = tracer.record_span(
            span_name=f"eval_{s.sample_id}",
            model="gemini-2.5-flash",
            prompt=s.prompt,
            completion=output,
            latency_ms=latency,
        )

        kw_ok = all(kw.lower() in output.lower() for kw in s.required_keywords)
        lat_ok = span.latency_ms <= s.max_latency_ms
        json_ok = True
        if s.expect_json:
            try:
                json.loads(output)
            except json.JSONDecodeError:
                json_ok = False

        passed = kw_ok and lat_ok and json_ok
        records.append(
            {
                "sample_id": s.sample_id,
                "trace_id": span.trace_id,
                "passed": passed,
                "latency_ms": span.latency_ms,
                "tokens": span.input_tokens + span.output_tokens,
            }
        )

    pass_rate = sum(1 for r in records if r["passed"]) / len(records) if records else 0.0
    avg_latency = sum(r["latency_ms"] for r in records) / len(records) if records else 0.0
    total_cost = sum(sp.cost_usd for sp in tracer.spans)

    return {
        "pass_rate": round(pass_rate, 4),
        "avg_latency_ms": round(avg_latency, 2),
        "total_cost_usd": round(total_cost, 8),
        "samples": records,
    }


if __name__ == "__main__":
    print("=== Module 20: Evaluation & Observability ===")
    tracer = ObservabilityTracer()
    eval_samples = [
        EvalSample("case_1", "Apa peran observability di sistem LLM?", ["observability", "kualitas"]),
        EvalSample("case_2", "Klasifikasikan teks ini ke JSON", ["classification"], expect_json=True),
        EvalSample("case_3", "Jelaskan evaluasi prompt dan latensi", ["evaluation", "latensi"]),
    ]

    report = evaluate_suite(eval_samples, tracer)
    print("Pass Rate:", f"{report['pass_rate']:.0%}")
    print("Avg Latency (ms):", report["avg_latency_ms"])
    print("Total Est. Cost (USD):", report["total_cost_usd"])
    for item in report["samples"]:
        print(" ", item)

    report_path = pathlib.Path("module_20/output/eval_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to: {report_path}")