from dataclasses import dataclass


class SimpleSubwordTokenizer:
    """Tokenizer subword/kata sederhana untuk simulasi AutoTokenizer."""

    def __init__(self):
        self.vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
        self.id_to_token = {v: k for k, v in self.vocab.items()}

    def encode(self, text: str) -> list[int]:
        ids = [self.vocab["<bos>"]]
        for raw in text.lower().split():
            tok = raw.strip(".,!?")
            if not tok:
                continue
            if tok not in self.vocab:
                new_id = len(self.vocab)
                self.vocab[tok] = new_id
                self.id_to_token[new_id] = tok
            ids.append(self.vocab[tok])
        ids.append(self.vocab["<eos>"])
        return ids

    def decode(self, ids: list[int]) -> str:
        words = [
            self.id_to_token.get(i, "<unk>")
            for i in ids
            if i not in (0, 2, 3)
        ]
        return " ".join(words)


class MockCausalLM:
    def __init__(self, model_name: str, tokenizer: SimpleSubwordTokenizer):
        self.model_name = model_name
        self.tokenizer = tokenizer

    def generate(self, input_ids: list[int], max_new_tokens: int = 5) -> list[int]:
        continuation_words = ["mempercepat", "adaptasi", "model", "dengan", "efisien"]
        extra_ids = self.tokenizer.encode(" ".join(continuation_words[:max_new_tokens]))[1:-1]
        return input_ids + extra_ids


@dataclass
class LoraConfig:
    r: int = 8
    lora_alpha: int = 16
    target_modules: list[str] = None
    lora_dropout: float = 0.05

    def __post_init__(self):
        if self.target_modules is None:
            self.target_modules = ["q_proj", "v_proj"]


def summarize_pipeline(text: str) -> str:
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    return sentences[0] + "." if sentences else text


if __name__ == "__main__":
    print("=== Module 12: Hugging Face Transformers Simulation ===")
    tok = SimpleSubwordTokenizer()
    prompt = "LoRA fine-tuning pada transformer"
    enc_ids = tok.encode(prompt)
    print("Encoded token IDs:", enc_ids, "| Count:", len(enc_ids))
    print("Decoded back:", tok.decode(enc_ids))

    print("Pipeline summary:", summarize_pipeline("Transformers memakai mekanisme attention. Ini menggantikan rekurensi pada urutan panjang."))

    model = MockCausalLM("meta-llama/Llama-3.1-8B", tok)
    gen_ids = model.generate(enc_ids, max_new_tokens=4)
    print("Generated text:", tok.decode(gen_ids))

    lora_cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj"])
    trainable_ratio = (lora_cfg.r * 2) / 4096
    print(f"LoRA Config: r={lora_cfg.r}, alpha={lora_cfg.lora_alpha}, targets={lora_cfg.target_modules} | Est. adapter ratio: {trainable_ratio:.4%}")