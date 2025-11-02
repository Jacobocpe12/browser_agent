# src/graph.py
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from agents.planner import planner_node
from agents.playwright import agent_node
from typing_extensions import TypedDict

class GraphState(TypedDict):
    messages: list

memory = MemorySaver()
graph = StateGraph(GraphState)

# ──────────────────────────────────────────────
# Graph definition — clean and declarative
# ──────────────────────────────────────────────
graph.add_node("planner", planner_node)
graph.add_node("agent", agent_node)
graph.add_edge(START, "planner")
graph.add_edge("planner", "agent")
graph.add_edge("agent", END)

# compile once
app = graph.compile(checkpointer=memory)
