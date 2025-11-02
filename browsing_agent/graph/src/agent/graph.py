# src/agent/graph.py
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from agent.planner import planner_node
from typing_extensions import TypedDict
from langchain_core.messages import AIMessage
from agent.playwright_agent_core import browse_with_playwright_tool
# 🧠 Context + Reflection RAG imports
from agent.utils.rag_context import context_rag
from agent.utils.rag_reflections import reflection_rag
import asyncio


# ──────────────────────────────────────────────
# 🧠 Reset short-term memory for a new run
# ──────────────────────────────────────────────
context_rag.clear()
print("🧠 Context RAG cleared for new run.")
print(f"📊 Context RAG size after reset: {len(context_rag.vectorstore.docstore._dict)}")

# ──────────────────────────────────────────────
# Graph setup
# ──────────────────────────────────────────────
class GraphState(TypedDict):
    messages: list

memory = MemorySaver()
graph = StateGraph(GraphState)
async def agent_node(state: dict):
    plan_text = state["messages"][-1].content
    result = await browse_with_playwright_tool.ainvoke(plan_text)
    return {"messages": state["messages"] + [result]}
  
    state.setdefault("loop_count", 0)
    state["loop_count"] += 1
    if state["loop_count"] > 6:
        print("⚠️ Reached max loops — stopping.")
        return {"messages": new_messages, "__next__": END}


graph = StateGraph(dict)

graph.add_node("planner", planner_node)
graph.add_node("agent", agent_node)

# normal entry flow
graph.add_edge(START, "planner")

# main planning loop
graph.add_edge("planner", "agent")
graph.add_edge("agent", "planner")

# termination condition
graph.add_edge("agent", END)   # we'll control this in code dynamically

# compile once
app = graph.compile()


# ──────────────────────────────────────────────
# Optional: Reflection at end of run
# ──────────────────────────────────────────────
async def reflect_after_run():
    """Summarize final run context into persistent reflections."""
    final_context = context_rag.retrieve("error or failure", k=15)
    if final_context.strip():
        print("\n💡 Generating reflection on final context...")
        await reflection_rag.reflect(final_context)
        print("✅ Reflection stored successfully.\n")
    else:
        print("\nℹ️ No significant context to reflect on.\n")


# Optional helper you can call after app.astream()
# Example:
# await reflect_after_run()
