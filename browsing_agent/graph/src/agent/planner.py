# src/agent/planner.py
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from agent.utils.env_loader import get_env
from agent.utils.rag_context import context_rag
from agent.utils.rag_reflections import reflection_rag  # 🧠 add long-term memory

env = get_env()

planner_llm = ChatOpenAI(
    model=env("MODEL_REASONING", "gpt-4o"),
    base_url=env("OPENWEBUI_URL"),
    api_key=env("OPENWEBUI_KEY"),
    temperature=0.5,
)

# ─────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────
planner_prompt = """
You are the high-level planner agent.
You break complex user goals into step-by-step actions for the executor.
Always output JSON strictly in this format:

{
  "next_step": "<specific imperative action for executor>",
  "success_criteria": "<what must happen to consider the step done>",
}

Rules:
- NEVER echo user text.
- Use previous failures (from Context RAG) to adjust next_step.
- If selector or element failed, try alternative strategies (e.g. .card:nth-child(1)).
- Keep `next_step` short and executable.
"""


# ─────────────────────────────────────────────
# Planner node
# ─────────────────────────────────────────────
async def planner_node(state: dict):
    """Planner uses Context RAG + Reflection RAG to inform its next step."""

    # 🧍 Get latest human message
    user_msg = next(
        (m for m in reversed(state["messages"])
         if getattr(m, "role", "human") == "human"),
        None
    )
    if not user_msg:
        print("⚠️ No human input found, skipping planning.")
        return {"messages": state["messages"]}

    # 🧠 Retrieve both memory types
    recent_context = context_rag.retrieve("executor or tool or summary or planner or unknown", k=6)
    reflections = reflection_rag.retrieve("Geoportal or selector or failure", k=4)

    # 🧩 Compose reasoning input
    plan_input = f"""
USER GOAL:
{user_msg.content}

RECENT EXECUTION MEMORY:
{recent_context or "No recent context."}

RELEVANT REFLECTIONS / LESSONS:
{reflections or "No stored reflections yet."}

Decide the next high-level action. Be extremly precise on what the agent needs to do and what are the success criteria. Break the task down in a simple action with a defined success criteria..

"""

    # 🤖 Generate plan
    plan = await planner_llm.ainvoke([
        SystemMessage(content=planner_prompt),
        HumanMessage(content=plan_input),
    ])

    # 🗃️ Store planner reasoning for traceability
    context_rag.add("planner", plan.content)

    # 🧩 Return updated message chain
    return {
        "messages": state["messages"] + [
            AIMessage(role="planner", content=plan.content.strip())
        ]
    }
