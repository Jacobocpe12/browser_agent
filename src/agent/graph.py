from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langgraph.graph import StateGraph
from langchain_core.messages import HumanMessage, SystemMessage

# ──────────────────────────────────────────────────────────────────────────────
# Shared state (travels through the graph and holds all context)
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class Todo:
    content: str
    status: str = "pending"  # pending | in_progress | done | failed
    retries: int = 0


@dataclass
class State:
    # --- INPUT ---
    user_input: str

    # --- PLANNING ---
    goals: Optional[str] = None
    plan: Optional[str] = None
    todos: List[Todo] = field(default_factory=list)
    current_index: int = 0

    # --- ARTIFACTS ---
    screenshots: List[str] = field(default_factory=list)
    validations: List[str] = field(default_factory=list)
    last_snapshot: Optional[str] = None

    # --- CONTROL / OUTCOME ---
    solved: bool = False
    summary: Optional[str] = None
    errors: List[str] = field(default_factory=list)

    # --- EMBEDDED CONTEXT (agents, session, llm, etc.) ---
    llm: Optional[Any] = None
    browser_agent: Optional[Any] = None
    vision_agent: Optional[Any] = None
    todo_agent: Optional[Any] = None
    browser_session: Optional[Any] = None


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def _failure_log_path() -> str:
    return "failures_log.jsonl"


def _persist_failure(todo: Todo, reason: str, screenshot: Optional[str] = None) -> None:
    """Append a compact failure record to JSONL for replanning context."""
    try:
        record = {
            "ts": time.time(),
            "todo": todo.content,
            "reason": reason,
            "screenshot": screenshot,
        }
        with open(_failure_log_path(), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass  # never crash


def _read_recent_failures(limit: int = 10) -> List[Dict[str, Any]]:
    path = _failure_log_path()
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = [json.loads(l) for l in f if l.strip()]
        return lines[-limit:]
    except Exception:
        return []


def _extract_screenshots(agent_result: Any) -> List[str]:
    """Extract screenshot file paths from an agent result dict."""
    paths: List[str] = []

    if isinstance(agent_result, dict):
        for k in ("screenshots", "files", "artifacts"):
            v = agent_result.get(k)
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item.endswith((".png", ".jpg")):
                        paths.append(item)

    msgs = agent_result.get("messages") if isinstance(agent_result, dict) else None
    if isinstance(msgs, list):
        for m in msgs:
            content = m.get("content", "")
            if isinstance(content, str):
                for token in content.split():
                    if token.startswith("/") and token.endswith((".png", ".jpg")):
                        paths.append(token)

    seen, dedup = set(), []
    for p in paths:
        if p not in seen:
            seen.add(p)
            dedup.append(p)
    return dedup


# ──────────────────────────────────────────────────────────────────────────────
# Nodes
# ──────────────────────────────────────────────────────────────────────────────
async def understand_goal(state: State) -> Dict[str, Any]:
    llm = state.llm
    prompt = (
        "You are a task analyst. Extract the core goal(s) from the user request "
        "in 2–4 concise bullet points.\n\n"
        f"User request:\n{state.user_input}\n"
    )
    if llm:
        msg = await llm.ainvoke([HumanMessage(content=prompt)])
        goals = msg.content if hasattr(msg, "content") else str(msg)
    else:
        goals = state.user_input
    return {"goals": goals}


async def create_plan(state: State) -> Dict[str, Any]:
    llm = state.llm
    failures = _read_recent_failures(limit=8)
    failure_context = "\n".join(
        f"- TODO: {f.get('todo')} | REASON: {f.get('reason')}" for f in failures
    )
    system = SystemMessage(content="Create a minimal, actionable plan of 2–6 steps.")
    user = HumanMessage(
        content=(
            f"Goals:\n{state.goals or state.user_input}\n\n"
            f"Recent known failures:\n{failure_context or 'None'}\n\n"
            "Return steps as a numbered list."
        )
    )

    if llm:
        msg = await llm.ainvoke([system, user])
        plan_text = msg.content if hasattr(msg, "content") else str(msg)
    else:
        plan_text = "1) Open site\n2) Locate layer\n3) Take screenshot"

    todos: List[Todo] = []
    for line in plan_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line[:2].isdigit() or line[:1].isdigit():
            line = line.lstrip("0123456789). ").strip()
        todos.append(Todo(content=line))

    return {"plan": plan_text, "todos": todos, "current_index": 0, "solved": False}


async def execute_step(state: State) -> Dict[str, Any]:
    print("CTX DEBUG:", bool(state.browser_agent))
    idx = state.current_index
    if idx >= len(state.todos):
        return {}

    todo = state.todos[idx]
    todo.status = "in_progress"

    browser_agent = state.browser_agent
    if not browser_agent:
        reason = "browser_agent missing"
        todo.status = "failed"
        _persist_failure(todo, reason)
        return {"errors": state.errors + [reason], "todos": state.todos}

    try:
        msg = {"role": "user", "content": f"Execute step: {todo.content}"}
        result = await browser_agent.ainvoke({"messages": [msg]})
        screenshots = _extract_screenshots(result)
        last = screenshots[-1] if screenshots else state.last_snapshot
        return {
            "screenshots": state.screenshots + screenshots,
            "last_snapshot": last,
            "todos": state.todos,
        }
    except Exception as e:
        reason = f"execute_step error: {e}"
        todo.status = "failed"
        _persist_failure(todo, reason)
        return {"errors": state.errors + [reason], "todos": state.todos}


async def validate_step(state: State) -> Dict[str, Any]:
    """
    The vision agent itself handles screenshots.
    We simply ask it to capture and analyze the result of the current step.
    """
    idx = state.current_index
    if idx >= len(state.todos):
        return {}

    todo = state.todos[idx]
    vision_agent = state.vision_agent

    if not vision_agent:
        # fallback if vision agent missing
        todo.status = "done"
        note = "✅ Skipped vision validation (no vision agent provided)"
        return {"validations": state.validations + [note], "todos": state.todos}

    try:
        # 🔹 Instead of reusing screenshots, tell vision agent to perform its own check
        msg = {
            "role": "user",
            "content": (
                f"Please visually verify whether the current step succeeded.\n\n"
                f"STEP: {todo.content}\n\n"
                f"Use your built-in vision tools (describe_element or similar) to capture and analyze "
                f"the relevant portion of the screen. Return 'YES' or 'NO' first, then describe what you saw."
            ),
        }

        result = await vision_agent.ainvoke({"messages": [msg]})

        # Extract textual result (the vision agent returns a structured dict)
        verdict = (
            result.get("messages", [{}])[-1].get("content", "")
            if isinstance(result, dict)
            else str(result)
        )

        ok = verdict.strip().lower().startswith("yes")
        todo.status = "done" if ok else "failed"

        if not ok:
            _persist_failure(todo, f"Vision validation failed: {verdict}")
        else:
            print(f"✅ Vision validated: {todo.content}")

        # Append the result to validations
        return {"validations": state.validations + [verdict], "todos": state.todos}

    except Exception as e:
        todo.status = "failed"
        _persist_failure(todo, f"validate_step error: {e}")
        return {"errors": state.errors + [str(e)], "todos": state.todos}


async def replan_step(state: State) -> Dict[str, Any]:
    idx = state.current_index
    if idx >= len(state.todos):
        return {}

    todo = state.todos[idx]
    todo.retries += 1

    if todo.retries >= 3:
        reason = f"Max retries reached for: {todo.content}"
        _persist_failure(todo, reason)
        return {"errors": state.errors + [reason], "todos": state.todos}

    llm = state.llm
    failures = _read_recent_failures(limit=8)
    failure_context = "\n".join(
        f"- TODO: {f.get('todo')} | REASON: {f.get('reason')}" for f in failures
    )

    if not llm:
        todo.content += " (try again with better selectors)"
        return {"todos": state.todos}

    system = SystemMessage(content="Revise failing step for better success.")
    user = HumanMessage(
        content=f"Failing step:\n{todo.content}\nFailures:\n{failure_context or 'None'}"
    )
    msg = await llm.ainvoke([system, user])
    revised = msg.content if hasattr(msg, "content") else str(msg)
    todo.content = revised.strip()
    todo.status = "pending"
    return {"todos": state.todos}


async def next_step_or_done(state: State) -> Dict[str, Any]:
    idx = state.current_index
    if idx < len(state.todos) and state.todos[idx].status == "done":
        idx += 1
    solved = idx >= len(state.todos) or all(t.status == "done" for t in state.todos)
    return {"current_index": idx, "solved": solved}


async def todo_update(state: State) -> Dict[str, Any]:
    todo_agent = state.todo_agent
    idx = state.current_index
    if idx == 0 or idx > len(state.todos):
        return {}

    last_done = state.todos[idx - 1]
    if last_done.status != "done" or not todo_agent:
        return {}

    try:
        await todo_agent.ainvoke(
            {"messages": [{"role": "user", "content": f"Mark completed: {last_done.content}"}]}
        )
    except Exception:
        pass
    return {}


async def summarize(state: State) -> Dict[str, Any]:
    llm = state.llm
    done = [t for t in state.todos if t.status == "done"]
    failed = [t for t in state.todos if t.status == "failed"]

    prompt = (
        f"Summarize result.\nRequest: {state.user_input}\nPlan: {state.plan}\n"
        f"Done: {len(done)}/{len(state.todos)}\nScreenshots: {state.screenshots}\n"
        f"Failures: {', '.join(t.content for t in failed)}"
    )

    if llm:
        msg = await llm.ainvoke([HumanMessage(content=prompt)])
        text = msg.content if hasattr(msg, "content") else str(msg)
    else:
        text = f"Completed {len(done)}/{len(state.todos)} steps."
    return {"summary": text}


async def cleanup(state: State) -> Dict[str, Any]:
    return {}


# ──────────────────────────────────────────────────────────────────────────────
# Graph definition
# ──────────────────────────────────────────────────────────────────────────────
graph = (
    StateGraph(State)
    .add_node(understand_goal)
    .add_node(create_plan)
    .add_node(execute_step)
    .add_node(validate_step)
    .add_node(replan_step)
    .add_node(next_step_or_done)
    .add_node(todo_update)
    .add_node(summarize)
    .add_node(cleanup)
    .add_edge("__start__", "understand_goal")
    .add_edge("understand_goal", "create_plan")
    .add_edge("create_plan", "execute_step")
    .add_edge("execute_step", "validate_step")
    .add_edge("validate_step", "todo_update")
    .add_edge("todo_update", "next_step_or_done")
    .add_conditional_edges(
        "next_step_or_done",
        lambda s: "summarize" if s.solved else "replan_step",
        {"summarize": "summarize", "replan_step": "replan_step"},
    )
    .add_edge("replan_step", "execute_step")
    .add_edge("summarize", "cleanup")
    .add_edge("cleanup", "__end__")
    .compile(name="MultiStepPlanExecutor")
)
