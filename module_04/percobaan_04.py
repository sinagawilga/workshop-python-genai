import asyncio
import csv
from datetime import datetime, timezone
import json
import os
import pathlib
import threading
import httpx
from dotenv import load_dotenv


# ==========================================
# BAGIAN A: PERCOBAAN MATERI MODULE 04
# ==========================================
def demo_file_io(base_dir: pathlib.Path) -> None:
    print("=== 1. Pathlib, Text, JSON & CSV ===")
    base_dir.mkdir(parents=True, exist_ok=True)

    # Text file
    tpl_path = base_dir / "qa_prompt.txt"
    tpl_path.write_text("You are a {role}.\nQuestion: {question}", encoding="utf-8")
    loaded_tpl = tpl_path.read_text(encoding="utf-8")
    print("Text template filled:", loaded_tpl.format(role="Python tutor", question="What is async?"))

    # JSON file
    results = {
        "model": "gemini-2.5-flash",
        "scores": {"math": 0.91, "coding": 0.94},
        "total_samples": 500,
    }
    json_path = base_dir / "results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
    print("JSON loaded model:", parsed_json["model"], "| Scores:", parsed_json["scores"])

    # CSV file
    rows = [
        {"prompt": "What is RAG?", "model": "gemini-2.5-flash", "tokens": 310, "latency_ms": 240},
        {"prompt": "Explain LLM", "model": "gpt-4o", "tokens": 420, "latency_ms": 380},
    ]
    csv_path = base_dir / "eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt", "model", "tokens", "latency_ms"])
        writer.writeheader()
        writer.writerows(rows)

    with csv_path.open(encoding="utf-8") as f:
        read_rows = list(csv.DictReader(f))
    print("CSV rows read:", len(read_rows), "| First row:", read_rows[0])
    print()


async def call_model_mock(model: str, prompt: str) -> dict:
    await asyncio.sleep(0.05)
    return {"model": model, "response": f"[{model}] Answer to: {prompt}", "tokens": 48}


async def compare_models_async(prompt: str, models: list[str]) -> list[dict]:
    tasks = [call_model_mock(m, prompt) for m in models]
    return list(await asyncio.gather(*tasks))


# ==========================================
# BAGIAN B: LATIHAN 4.4 (MODULE 04 EXERCISES)
# ==========================================

# Latihan 1: Serialisasi & deserialisasi conversation history ke/dari JSON
def save_conversation(history: list[dict], path: str) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(history, indent=2), encoding="utf-8")


def load_conversation(path: str) -> list[dict]:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


# Latihan 2: Async fetch URLs secara konkuren dengan httpx
async def fetch_all_urls(urls: list[str]) -> list[tuple[str, int]]:
    async def fetch_one(client: httpx.AsyncClient, url: str) -> tuple[str, int]:
        try:
            resp = await client.get(url, timeout=5.0)
            return (url, resp.status_code)
        except Exception:
            return (url, -1)

    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(*(fetch_one(client, u) for u in urls))
    return list(results)


# Latihan 3: Config loader dari JSON dengan override environment variables
def load_config_with_env(config_path: str, prefix: str = "APP_") -> dict:
    cfg = json.loads(pathlib.Path(config_path).read_text(encoding="utf-8"))
    for key in list(cfg.keys()):
        env_key = f"{prefix}{key.upper()}"
        if env_key in os.environ:
            cfg[key] = os.environ[env_key]
    return cfg


# Latihan 4: Thread-safe CSV log writer untuk setiap pemanggilan LLM
class ThreadSafeCSVLogger:
    def __init__(self, csv_path: str):
        self.path = pathlib.Path(csv_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.fieldnames = ["timestamp", "model", "input_tokens", "output_tokens", "latency_ms"]
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.fieldnames).writeheader()

    def log_call(self, model: str, input_tokens: int, output_tokens: int, latency_ms: float) -> None:
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": round(latency_ms, 2),
        }
        with self._lock:
            with self.path.open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)


async def main() -> None:
    load_dotenv()
    work_dir = pathlib.Path("module_04/data_temp")
    demo_file_io(work_dir)

    print("=== 2. Async/Await Model Comparison ===")
    async_res = await compare_models_async("What is Transformer?", ["gemini-2.5-flash", "gpt-4o"])
    for r in async_res:
        print(f"{r['model']} -> {r['response']}")

    print("\n=== 3. Module 04 Exercises (4.4) ===")
    conv_file = str(work_dir / "history.json")
    sample_conv = [{"role": "user", "content": "Halo"}, {"role": "assistant", "content": "Halo juga!"}]
    save_conversation(sample_conv, conv_file)
    print("Ex 1 Loaded conversation:", load_conversation(conv_file))

    urls = ["https://jsonplaceholder.typicode.com/posts/1", "https://jsonplaceholder.typicode.com/posts/2"]
    fetched = await fetch_all_urls(urls)
    print("Ex 2 Async URL statuses:", fetched)

    cfg_file = work_dir / "config.json"
    cfg_file.write_text(json.dumps({"model": "gpt-4o-mini", "env": "dev"}), encoding="utf-8")
    os.environ["APP_MODEL"] = "gemini-2.5-flash"
    print("Ex 3 Merged config:", load_config_with_env(str(cfg_file)))

    log_file = str(work_dir / "llm_calls.csv")
    logger = ThreadSafeCSVLogger(log_file)
    logger.log_call("gemini-2.5-flash", 120, 85, 215.4)
    logger.log_call("gpt-4o", 300, 140, 410.8)
    print("Ex 4 Logged CSV rows:", len(list(csv.DictReader(pathlib.Path(log_file).open(encoding="utf-8")))))


if __name__ == "__main__":
    asyncio.run(main())