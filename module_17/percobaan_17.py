from dataclasses import dataclass
import pathlib
import sqlite3
import numpy as np


@dataclass
class ChatTurn:
    role: str
    content: str


class HybridMemoryManager:
    """Tugas 1-4: Menggabungkan Window, Entity, Vector Memory, dan persistensi SQLite."""

    def __init__(self, db_path: str, window_size: int = 2, dim: int = 24):
        self.window_size = window_size
        self.dim = dim
        self.recent_turns: list[ChatTurn] = []
        self.entities: dict[str, str] = {}
        self.vector_bank: list[tuple[str, np.ndarray]] = []

        path = pathlib.Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS session_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT)"
        )
        self.conn.commit()

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in text.lower().split():
            for i, ch in enumerate(tok):
                slot = (abs(hash(f"t17:{tok}:{i}:{ch}")) + ord(ch)) % self.dim
                vec[slot] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def _extract_entities(self, text: str) -> None:
        for word in text.split():
            if "=" in word:
                k, v = word.strip(".,!?").split("=", 1)
                if k and v:
                    self.entities[k] = v

    def record_turn(self, session_id: str, role: str, content: str) -> None:
        turn = ChatTurn(role=role, content=content)
        self.recent_turns.append(turn)
        if len(self.recent_turns) > self.window_size * 2:
            self.recent_turns = self.recent_turns[-(self.window_size * 2) :]

        self._extract_entities(content)
        self.vector_bank.append((f"{role}: {content}", self._embed(content)))

        self.conn.execute(
            "INSERT INTO session_logs (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, role, content),
        )
        self.conn.commit()

    def recall_relevant(self, query: str, top_k: int = 2) -> list[str]:
        q_vec = self._embed(query)
        scored = [(txt, float(np.dot(vec, q_vec))) for txt, vec in self.vector_bank]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [txt for txt, _ in scored[:top_k]]

    def assemble_prompt_context(self, current_query: str, max_words: int = 45) -> str:
        sections: list[str] = []
        if self.entities:
            sections.append(f"Entities: {self.entities}")
        recalled = self.recall_relevant(current_query, top_k=1)
        if recalled:
            sections.append(f"LongTermRecall: {recalled[0]}")
        window_str = " | ".join(f"{t.role}: {t.content}" for t in self.recent_turns)
        sections.append(f"RecentWindow: {window_str}")

        full_text = "\n".join(sections)
        words = full_text.split()
        if len(words) > max_words:
            full_text = " ".join(words[:max_words]) + " ..."
        return full_text

    def restore_session_count(self, session_id: str) -> int:
        cur = self.conn.execute("SELECT COUNT(*) FROM session_logs WHERE session_id = ?", (session_id,))
        return int(cur.fetchone()[0])


if __name__ == "__main__":
    print("=== Tugas Module 17: Memory & State ===")
    db_file = "module_17/data_temp/chat_state.db"
    if pathlib.Path(db_file).exists():
        pathlib.Path(db_file).unlink()

    mem = HybridMemoryManager(db_path=db_file, window_size=2)
    sid = "wilga_session_01"

    mem.record_turn(sid, "user", "Halo, nama=Wilga topik=RAG")
    mem.record_turn(sid, "assistant", "Halo Wilga! Siap membantu materi RAG.")
    mem.record_turn(sid, "user", "Simpan preferensi bahasa=Indonesia format=ringkas")
    mem.record_turn(sid, "assistant", "Preferensi bahasa Indonesia dan format ringkas dicatat.")
    mem.record_turn(sid, "user", "Apa topik yang tadi kita bahas?")

    print("Tugas 1-2 Extracted Entities:", mem.entities)
    print("Tugas 3 SQLite persisted rows:", mem.restore_session_count(sid))
    print("\nTugas 4 Assembled Token-Bounded Context:\n" + mem.assemble_prompt_context("topik RAG", max_words=40))