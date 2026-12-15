from dataclasses import dataclass, field
from typing import Callable


@dataclass
class BaseTool:
    name: str
    description: str
    func: Callable[[str], str]

    def run(self, payload: str) -> str:
        return self.func(payload)


@dataclass
class Agent:
    role: str
    goal: str
    backstory: str
    tools: list[BaseTool] = field(default_factory=list)
    allow_delegation: bool = False

    def perform(self, task_desc: str, context_data: str = "") -> str:
        tool_note = f" [via {self.tools[0].name}]" if self.tools else ""
        ctx_part = f" | Context: {context_data[:60]}" if context_data else ""
        return f"[{self.role}{tool_note}] Selesai: {task_desc}{ctx_part}"


@dataclass
class Task:
    description: str
    expected_output: str
    agent: Agent
    context_tasks: list["Task"] = field(default_factory=list)
    last_output: str = ""


class Crew:
    def __init__(self, agents: list[Agent], tasks: list[Task], process: str = "sequential", manager: Agent | None = None):
        self.agents = agents
        self.tasks = tasks
        self.process = process
        self.manager = manager

    def kickoff(self) -> list[str]:
        outputs: list[str] = []
        if self.process == "hierarchical" and self.manager:
            outputs.append(f"[Manager: {self.manager.role}] Mengkoordinasi {len(self.tasks)} task.")

        for task in self.tasks:
            prior_ctx = " ; ".join(t.last_output for t in task.context_tasks if t.last_output)
            res = task.agent.perform(task.description, context_data=prior_ctx)
            task.last_output = res
            outputs.append(res)
        return outputs


if __name__ == "__main__":
    print("=== Module 14: CrewAI Multi-Agent Simulation ===")
    word_count_tool = BaseTool(
        name="WordCountTool",
        description="Menghitung jumlah kata pada draf teks.",
        func=lambda s: f"{len(s.split())} words",
    )

    researcher = Agent(
        role="Researcher",
        goal="Mengumpulkan poin utama arsitektur multi-agent.",
        backstory="Peneliti sistem AI terdistribusi.",
    )
    writer = Agent(
        role="Writer",
        goal="Menyusun ringkasan teknis yang jelas.",
        backstory="Penulis teknis untuk dokumentasi AI.",
        tools=[word_count_tool],
    )
    manager = Agent(
        role="Editorial Manager",
        goal="Memastikan alur kerja dan kualitas hasil antar agen.",
        backstory="Editor senior.",
        allow_delegation=True,
    )

    t1 = Task(
        description="Rangkum peran Agent, Task, dan Process di CrewAI",
        expected_output="Poin ringkas multi-agent",
        agent=researcher,
    )
    t2 = Task(
        description="Tulis draf artikel singkat berdasarkan hasil riset",
        expected_output="Draf artikel siap baca",
        agent=writer,
        context_tasks=[t1],
    )

    seq_crew = Crew(agents=[researcher, writer], tasks=[t1, t2], process="sequential")
    print("--- Sequential Process ---")
    for line in seq_crew.kickoff():
        print(" ", line)

    hier_crew = Crew(agents=[researcher, writer], tasks=[t1, t2], process="hierarchical", manager=manager)
    print("\n--- Hierarchical Process ---")
    for line in hier_crew.kickoff():
        print(" ", line)