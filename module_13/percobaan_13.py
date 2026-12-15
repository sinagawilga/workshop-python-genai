from dataclasses import dataclass, field
from typing import Callable, TypedDict


class AgentState(TypedDict):
    query: str
    step: int
    max_steps: int
    tool_used: str
    tool_result: str
    needs_human_approval: bool
    final_answer: str


def calculator_tool(expression: str) -> str:
    allowed_chars = set("0123456789+-*/(). ")
    if not set(expression) <= allowed_chars:
        return "Invalid expression"
    return str(eval(expression, {"__builtins__": {}}, {}))


def cost_lookup_tool(model_name: str) -> str:
    table = {
        "gpt-4o": "$2.50 / 1M input tokens",
        "claude-sonnet-4-5": "$3.00 / 1M input tokens",
        "gemini-2.5-flash": "$0.30 / 1M input tokens",
    }
    return table.get(model_name, "Unknown model")


@dataclass
class StateGraph:
    nodes: dict[str, Callable[[AgentState], AgentState]] = field(default_factory=dict)
    edges: dict[str, str] = field(default_factory=dict)
    conditional_edges: dict[str, tuple[Callable[[AgentState], str], dict[str, str]]] = field(default_factory=dict)

    def add_node(self, name: str, fn: Callable[[AgentState], AgentState]) -> None:
        self.nodes[name] = fn

    def add_edge(self, src: str, dst: str) -> None:
        self.edges[src] = dst

    def add_conditional_edges(self, src: str, router: Callable[[AgentState], str], mapping: dict[str, str]) -> None:
        self.conditional_edges[src] = (router, mapping)

    def run(self, start_node: str, state: AgentState) -> AgentState:
        current = start_node
        while current != "END" and state["step"] < state["max_steps"]:
            state["step"] += 1
            state = self.nodes[current](state)
            if current in self.conditional_edges:
                router_fn, route_map = self.conditional_edges[current]
                key = router_fn(state)
                current = route_map.get(key, "END")
            elif current in self.edges:
                current = self.edges[current]
            else:
                break
        return state


def reason_node(state: AgentState) -> AgentState:
    q = state["query"].lower()
    if "biaya" in q or "cost" in q or "harga" in q:
        state["tool_used"] = "cost_lookup"
    else:
        state["tool_used"] = "calculator"
    return state


def tool_node(state: AgentState) -> AgentState:
    if state["tool_used"] == "cost_lookup":
        state["tool_result"] = cost_lookup_tool("gemini-2.5-flash")
    else:
        state["tool_result"] = calculator_tool("(1200 * 3) + 450")
    state["needs_human_approval"] = state["step"] >= 2
    return state


def respond_node(state: AgentState) -> AgentState:
    approval_note = " (Approved via HITL checkpoint)" if state["needs_human_approval"] else ""
    state["final_answer"] = f"Hasil [{state['tool_used']}]: {state['tool_result']}{approval_note}"
    return state


def route_after_tool(state: AgentState) -> str:
    if state["needs_human_approval"] and state["step"] < state["max_steps"]:
        return "hitl_check"
    return "respond"


if __name__ == "__main__":
    print("=== Module 13: LangGraph & ReAct Agent Simulation ===")
    graph = StateGraph()
    graph.add_node("reason", reason_node)
    graph.add_node("tool", tool_node)
    graph.add_node("hitl_check", lambda s: s)
    graph.add_node("respond", respond_node)

    graph.add_edge("reason", "tool")
    graph.add_conditional_edges("tool", route_after_tool, {"hitl_check": "respond", "respond": "respond"})
    graph.add_edge("respond", "END")

    initial_state: AgentState = {
        "query": "Hitung estimasi biaya token untuk eksperimen",
        "step": 0,
        "max_steps": 5,
        "tool_used": "",
        "tool_result": "",
        "needs_human_approval": False,
        "final_answer": "",
    }
    final_state = graph.run("reason", initial_state)
    print("Steps executed:", final_state["step"])
    print("Final Answer:", final_state["final_answer"])