# src/agent/agents/rag_tool.py
"""
High-level Playwright RAG reasoning tool.
Combines:
  - Static Playwright documentation
  - Dynamic runtime context (context_rag)
  - Persistent reflection memory (reflection_rag)
Acts as a callable LangChain StructuredTool for all agents.
"""

import asyncio
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import StructuredTool
from agent.utils.rag_playwright_retriever import PlaywrightRetriever
from agent.utils.rag_context import context_rag   # short-term
from agent.utils.rag_reflections import reflection_rag  # long-term 💡

load_dotenv()

# ─────────────────────────────────────────────
# Models and retrievers
# ─────────────────────────────────────────────
retriever = PlaywrightRetriever(docs_path="./playwright-docs")

llm = ChatOpenAI(
    model=os.getenv("MODEL_REASONING", "gpt-4o-mini"),
    base_url=os.getenv("OPENWEBUI_URL"),
    api_key=os.getenv("OPENWEBUI_KEY"),
    temperature=0.1,
)

# ─────────────────────────────────────────────
# Hybrid RAG Function
# ─────────────────────────────────────────────
async def rag_explain(query: str) -> str:
    """
    Given a Playwright error or question, this tool:
      1. Retrieves relevant Playwright documentation
      2. Includes short-term runtime memory (context_rag)
      3. Integrates long-term reflections (reflection_rag)
      4. Synthesizes a concise explanation or recovery plan
    """
    print(f"\n🔎 RAG QUERY: {query}\n")

    # Step 1: Retrieve static Playwright docs
    try:
        docs = retriever.query(query, k=5)
        static_context = "\n\n---\n\n".join([d.page_content[:1200] for d in docs])
    except Exception as e:
        static_context = f"[⚠️ Could not retrieve docs: {e}]"

    # Step 2: Retrieve dynamic runtime memory
    try:
        recent_msgs = context_rag.retrieve(query, k=6)
    except Exception as e:
        recent_msgs = f"[⚠️ Could not load context_rag: {e}]"

    # Step 3: Retrieve persistent reflections
    try:
        past_reflections = reflection_rag.retrieve(query, k=4)
    except Exception as e:
        past_reflections = f"[⚠️ Could not load reflection_rag: {e}]"

    # Step 4: Combine into final reasoning prompt
    prompt = f"""
You are a Playwright reflection assistant.

You have access to:
- 📚 **Static documentation** on Playwright APIs and errors
- 🧠 **Dynamic runtime memory** from the current session (context_rag)
- 💡 **Long-term reflections** (reflection_rag) containing known environment-specific fixes

Use all three sources to:
1. Identify the likely cause of the issue
2. Propose a concrete fix or alternative approach
3. Reference relevant Playwright API if possible

---

🔍 **Query / Error:**
{query}

📘 **Static Docs Context:**
{static_context}

🧩 **Dynamic Context (Recent Steps):**
{recent_msgs}

💡 **Relevant Past Reflections:**
{past_reflections}

---

Respond concisely and technically with:
1. **Likely Cause**
2. **Concrete Fix / Action**
3. (Optional) **Relevant API / Example**
"""

    # Step 5: Generate answer
    response = await llm.ainvoke(prompt)
    answer = response.content.strip()

    # Step 6: Store reflection for future learning
    reflection_rag.add("rag_reflection", answer)
    context_rag.add("rag_reflection", answer)

    print("\n💡 Reflection generated and stored in both reflection_rag + context_rag.\n")
    return answer


# ─────────────────────────────────────────────
# Expose as StructuredTool
# ─────────────────────────────────────────────
rag_explain_tool = StructuredTool.from_function(
    name="query_playwright_docs",
    description="Explains Playwright errors or usage using docs, runtime context, and stored reflections.",
    coroutine=rag_explain,
)
