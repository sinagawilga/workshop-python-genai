from dataclasses import dataclass, field
import json
import re
from string import Formatter
from typing import Any


# ==========================================
# BAGIAN A: PERCOBAAN MATERI MODULE 07
# ==========================================
STRONG_SYSTEM_PROMPT = """You are a senior Python engineer reviewing code for an AI pipeline.
Rules:
- Identify bugs or maintainability issues directly.
- Suggest concrete improvements.
Format:
Return a numbered list."""


def demo_few_shot_json_extraction(raw_inputs: list[str]) -> list[dict]:
    """Simulasi keluaran few-shot extractor berformat JSON murni."""
    extracted = []
    for item in raw_inputs:
        parts = item.split(":")
        model_part = parts[0].split("scored")[0].split("reached")[0].strip()
        score_match = re.search(r"(\d+(?:\.\d+)?)", item)
        task_match = re.search(r"(?:on|for)\s+(.+)$", item, re.IGNORECASE)
        payload = {
            "model": model_part,
            "task": task_match.group(1).strip() if task_match else "general",
            "score": float(score_match.group(1)) if score_match else None,
        }
        cleaned = json.dumps(payload)
        extracted.append(json.loads(cleaned))
    return extracted


def demo_xml_cot_parser(xml_response: str) -> tuple[str, str]:
    thinking = re.search(r"<thinking>(.*?)</thinking>", xml_response, re.DOTALL)
    answer = re.search(r"<answer>(.*?)</answer>", xml_response, re.DOTALL)
    reasoning_text = thinking.group(1).strip() if thinking else "not found"
    answer_text = answer.group(1).strip() if answer else "not found"
    return reasoning_text, answer_text


@dataclass
class PromptTemplate:
    name: str
    system: str
    user: str
    version: str = "1.0"
    required_vars: list[str] = field(default_factory=list)

    def __post_init__(self):
        formatter = Formatter()
        combined = self.system + " " + self.user
        self.required_vars = [
            fname for _, fname, _, _ in formatter.parse(combined) if fname is not None
        ]

    def render(self, **kwargs: Any) -> tuple[str, str]:
        missing = set(self.required_vars) - set(kwargs)
        if missing:
            raise ValueError(f"Missing template variables: {missing}")
        return self.system.format(**kwargs), self.user.format(**kwargs)


# ==========================================
# BAGIAN B: EVALUASI PROMPT TERSTRUKTUR (7.7)
# ==========================================
@dataclass
class EvalCase:
    input_text: str
    expected_keywords: list[str]
    must_be_json: bool = False


def mock_classifier_llm(prompt_text: str) -> str:
    lower = prompt_text.lower()
    if any(k in lower for k in ["spam", "review", "sentiment", "klasifikasi", "label"]):
        return "CLASSIFICATION"
    if any(k in lower for k in ["write", "summary", "buat", "ringkas", "generate"]):
        return "GENERATION"
    if any(k in lower for k in ["relevant", "document", "search", "cari", "retrieve"]):
        return "RETRIEVAL"
    if any(k in lower for k in ["vector", "embedding", "vektor"]):
        return "EMBEDDING"
    return "GENERATION"


def evaluate_prompt(system_prompt: str, cases: list[EvalCase]) -> dict:
    results = []
    for case in cases:
        raw_out = mock_classifier_llm(f"{system_prompt}\nInput: {case.input_text}").strip()
        keyword_hit = any(kw.lower() in raw_out.lower() for kw in case.expected_keywords)
        json_valid = True
        if case.must_be_json:
            try:
                json.loads(raw_out)
            except json.JSONDecodeError:
                json_valid = False
        passed = keyword_hit and json_valid
        results.append(
            {
                "input": case.input_text,
                "passed": passed,
                "output": raw_out,
            }
        )
    pass_rate = sum(r["passed"] for r in results) / len(results) if results else 0.0
    return {"pass_rate": pass_rate, "results": results}


if __name__ == "__main__":
    print("=== 1. System Prompt & Few-Shot JSON ===")
    print("System prompt preview:", STRONG_SYSTEM_PROMPT.splitlines()[0])
    few_shot_data = demo_few_shot_json_extraction(
        [
            "GPT-4o-mini reached 82.0% on MMLU",
            "Llama 3.1 70B: 86.4 on TruthfulQA",
        ]
    )
    for obj in few_shot_data:
        print("Extracted JSON:", json.dumps(obj))

    print("\n=== 2. XML Chain-of-Thought Parsing ===")
    sample_xml = """<thinking>
5 dokumen x 400 token = 2000 token + 50 token query = 2050 token.
Sisa dari 4096 token adalah 2046 token.
</thinking>
<answer>
2046 tokens
</answer>"""
    reasoning, final_ans = demo_xml_cot_parser(sample_xml)
    print("Reasoning:", reasoning)
    print("Answer:", final_ans)

    print("\n=== 3. PromptTemplate & Evaluation ===")
    qa_tpl = PromptTemplate(
        name="question_answering",
        version="1.2",
        system="You are a {domain} tutor. Answer concisely.",
        user="Question: {question}\nContext: {context}",
    )
    sys_out, usr_out = qa_tpl.render(
        domain="Gen AI",
        question="Apa fungsi system prompt?",
        context="Mengatur peran, aturan, dan format keluaran model.",
    )
    print("Rendered System:", sys_out)
    print("Rendered User:", usr_out.replace("\n", " | "))

    test_cases = [
        EvalCase("Predict whether an email is spam.", ["CLASSIFICATION"]),
        EvalCase("Write a product description for headphones.", ["GENERATION"]),
        EvalCase("Find the most relevant documents for a query.", ["RETRIEVAL"]),
        EvalCase("Convert this sentence to a vector.", ["EMBEDDING"]),
        EvalCase("Label customer reviews as positive or negative.", ["CLASSIFICATION"]),
    ]
    report = evaluate_prompt("Classify task into CLASSIFICATION, GENERATION, RETRIEVAL, EMBEDDING.", test_cases)
    print(f"\nEvaluation Pass Rate: {report['pass_rate']:.0%}")
    for r in report["results"]:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  [{status}] {r['input']} -> {r['output']}")