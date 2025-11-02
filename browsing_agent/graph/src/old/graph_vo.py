# src/agent/graph.py
from __future__ import annotations
import os, operator, asyncio, re, json
from types import SimpleNamespace
from typing import Literal, Optional
from typing_extensions import Annotated, TypedDict

from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import (
    AnyMessage,
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)
from langgraph.graph import StateGraph, START, END

# ── Your MCP helpers ─────────────────────────────────────────────────────────
from agent.utils.mcp_session_manager import start_mcp_session

# ── (A) Local retriever tool (wrap your existing function) ───────────────────
# tolerate both spellings: retriver.py / retriever.py
try:
    from agent.utils.retriver import retrieve_playwright_docs as _retrieve_playwright_docs
except ImportError:
    from agent.utils.retriever import retrieve_playwright_docs as _retrieve_playwright_docs

@tool("retrieve_playwright_docs")
def retrieve_playwright_docs_tool(query: str, k: int = 5) -> str:
    """Retrieve relevant documentation chunks from local Playwright docs."""
    return _retrieve_playwright_docs(query, k=k)


# ── (B) State for LangSmith Studio inputs ────────────────────────────────────
class State(TypedDict):
    input: Optional[str]  # Studio-friendly text input
    messages: Annotated[list[AnyMessage], operator.add]


# ── (C) Shared model factory ─────────────────────────────────────────────────
def _make_llm(tools=None, temperature: float = 0):
    model_name = os.getenv("MODEL_REASONING", "gpt-5")
    api_key = os.getenv("OPENWEBUI_KEY")
    base_url = os.getenv("OPENWEBUI_URL")
    if not api_key or not base_url:
        raise RuntimeError("Missing OPENWEBUI_KEY or OPENWEBUI_URL")
    llm = ChatOpenAI(model=model_name, api_key=api_key, base_url=base_url, temperature=temperature)
    return llm.bind_tools(tools) if tools else llm


# ── (D) Lazy async bootstrap: MCP tools + local tool ─────────────────────────
_bootstrapped = False
_bootstrap_lock = asyncio.Lock()
_ns: SimpleNamespace | None = None
_model_with_tools = None
_tools_by_name = {}

async def _ensure_bootstrap_async():
    """Start MCP, then bind MCP + local tools to the reasoning model (once)."""
    global _bootstrapped, _ns, _model_with_tools, _tools_by_name
    if _bootstrapped:
        return
    async with _bootstrap_lock:
        if _bootstrapped:
            return
        _ns = SimpleNamespace()
        await start_mcp_session(_ns)  # sets _ns.tools
        all_tools = list(_ns.tools) + [retrieve_playwright_docs_tool]
        _model_with_tools = _make_llm(all_tools, temperature=0)
        _tools_by_name = {t.name: t for t in all_tools}
        _bootstrapped = True


# ── (E) Schema-aware arg coercion (super small & generic) ────────────────────
def _snake(s: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", s).lower()

def _coerce_args(tool, args: dict) -> dict:
    """
    Make tool args match the tool's schema:
      - camelCase → snake_case
      - apply defaults from args_schema (if provided by the tool)
    No per-tool hardcoding needed.
    """
    if not isinstance(args, dict):
        return {}

    # read Pydantic schema if present
    props, defaults = {}, {}
    try:
        schema = getattr(tool, "args_schema", None)
        if schema and hasattr(schema, "schema"):
            sch = schema.schema()  # pydantic v1 style
            props = sch.get("properties", {}) or {}
            for k, v in props.items():
                if isinstance(v, dict) and "default" in v:
                    defaults[k] = v["default"]
    except Exception:
        pass

    # camelCase → snake_case unless key is explicitly present
    out = {}
    for k, v in args.items():
        kk = k if k in props else _snake(k)
        out[kk] = v

    # fill schema defaults
    for k, v in defaults.items():
        out.setdefault(k, v)

    return out


# ── (F) Nodes ────────────────────────────────────────────────────────────────
def ingest(state: State) -> dict:
    """Turn `input` string (from LangSmith Studio) into a HumanMessage once."""
    if state.get("input"):
        return {"messages": [HumanMessage(content=state["input"])]}
    return {}

async def planner(state: State) -> dict:
    """Lightweight planning step (no tools); appends a short plan as AIMessage."""
    planner_llm = _make_llm(tools=None, temperature=0)
    plan_sys = SystemMessage(
        content=(
            "You are a concise planning assistant. In 1–3 bullets, propose a plan for how to answer. "
            "If external knowledge is needed, suggest using 'retrieve_playwright_docs'. "
            "Do NOT execute tools in this step. When later calling tools, use the exact parameter names "
            "from the tool schema (usually snake_case)."
        )
    )
    human = HumanMessage(content="Create a brief plan for the user request above.")
    context = state["messages"][-4:] if len(state["messages"]) > 4 else state["messages"]
    plan_msg = await planner_llm.ainvoke([plan_sys] + context + [human])
    content = f"[PLAN]\n{plan_msg.content}"
    return {"messages": [AIMessage(content=content)]}

async def llm(state: State) -> dict:
    """Primary reasoning step with tools bound."""
    await _ensure_bootstrap_async()
    sys = SystemMessage(
        content=(
            "Be concise. Use tools only if needed; one tool per step. "
            "Use the exact parameter names from the tool schema (usually snake_case)."
        )
    )
    reply = await _model_with_tools.ainvoke([sys] + state["messages"])
    return {"messages": [reply]}

async def run_tools(state: State) -> dict:
    """Execute tool calls with schema-aware arg coercion, always returning ToolMessages."""
    await _ensure_bootstrap_async()
    last = state["messages"][-1]
    outs = []

    for tc in (getattr(last, "tool_calls", []) or []):
        name = tc.get("name")
        raw_args = tc.get("args", {}) or {}

        # Resolve id variants
        tool_call_id = (
            tc.get("id")
            or tc.get("tool_call_id")
            or tc.get("call_id")
            or getattr(tc, "id", None)
        )

        tool = _tools_by_name.get(name)
        if not tool:
            outs.append(
                ToolMessage(
                    content=f"Unknown tool: {name}. Available: {list(_tools_by_name)}",
                    tool_call_id=tool_call_id,
                )
            )
            continue

        # ←—— key change: coerce args to tool schema
        args = _coerce_args(tool, raw_args)

        try:
            if hasattr(tool, "ainvoke"):
                obs = await tool.ainvoke(args)
            else:
                obs = tool.invoke(args)   # many MCP tools are sync-only
        except NotImplementedError:
            obs = await tool.ainvoke(args)
        except Exception as e:
            obs = f"[tool_error] {name} failed with args={args}: {e}"

        if not isinstance(obs, (str, bytes)):
            try:
                obs = json.dumps(obs, ensure_ascii=False)
            except Exception:
                obs = str(obs)

        outs.append(ToolMessage(content=obs, tool_call_id=tool_call_id))

    return {"messages": outs}


def should_continue(state: State) -> Literal["run_tools", END]:
    last = state["messages"][-1]
    return "run_tools" if (getattr(last, "tool_calls", []) or []) else END


# ── (G) Build & export graph ─────────────────────────────────────────────────
builder = StateGraph(State)
builder.add_node(ingest)
builder.add_node(planner)
builder.add_node(llm)
builder.add_node(run_tools)

builder.add_edge(START, "ingest")
builder.add_edge("ingest", "planner")
builder.add_edge("planner", "llm")
builder.add_conditional_edges("llm", should_continue, ["run_tools", END])
builder.add_edge("run_tools", "llm")

graph = builder.compile()
