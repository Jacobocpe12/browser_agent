"""
Tool that allows the Planner agent to query the Context RAG memory
without directly accessing the Executor or its internals.
"""

from langchain_core.tools import StructuredTool
from agent.utils.rag_context import context_rag

async def query_context_memory(query: str, k: int = 5) -> str:
    """Return relevant agent context snippets from recent execution."""
    context = context_rag.retrieve(query, k=k)
    return context or "No relevant context found."

query_context_tool = StructuredTool.from_function(
    name="query_context_memory",
    description="Access recent execution history stored in Context RAG. Useful for recalling what happened or what failed.",
    coroutine=query_context_memory,
)
