# src/agent/main.py
import os
import asyncio
import time
import datetime
import nest_asyncio
import json
from dataclasses import asdict
from dotenv import load_dotenv
from openai import OpenAI
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from deepagents import create_deep_agent
from langchain_core.tools.base import ToolException
from langchain_mcp_adapters import tools as mcp_tools_module

# ─────────────────────────────────────────────────────────────
# Local imports
# ─────────────────────────────────────────────────────────────
import agent.deep_agents_from_scratch.prompts as prompts
import agent.deep_agents_from_scratch.vision_tools as vision_tools
from agent.deep_agents_from_scratch.mcp_utils import safe_call_tool

# ─────────────────────────────────────────────────────────────
# Load compiled graph dynamically
# ─────────────────────────────────────────────────────────────
import sys
import importlib.util
from pathlib import Path

GRAPH_PATH = Path(__file__).parent / "graph.py"
print(f"Loading graph from: {GRAPH_PATH}")
spec = importlib.util.spec_from_file_location("my_local_graph", GRAPH_PATH)
graph_module = importlib.util.module_from_spec(spec)
sys.modules["my_local_graph"] = graph_module
spec.loader.exec_module(graph_module)

graph = graph_module.graph
State = graph_module.State
print("GRAPH IMPORT PATH:", graph.__module__)
print("GRAPH ID:", id(graph))

# ----------------------------------------------------------------
# Patch MCP adapter: ensure tuple return, never crash on tool errors
# ----------------------------------------------------------------
_orig_convert = mcp_tools_module._convert_call_tool_result
def safe_convert_call_tool_result(result):
    try:
        return _orig_convert(result)
    except ToolException as e:
        err = str(e).strip()
        ts = datetime.datetime.now().isoformat()
        return (f"⚠️ MCP tool failed but recovered.\n{err}", {"error": err, "timestamp": ts})
mcp_tools_module._convert_call_tool_result = safe_convert_call_tool_result

nest_asyncio.apply()
load_dotenv()

# ----------------------------------------------------------------
# Build all DeepAgents (independent, injected into State)
# ----------------------------------------------------------------
async def build_deep_agents(session):
    start = time.perf_counter()

    # Tiered models
    main_model    = init_chat_model(model="openai:gpt-5",       temperature=0.25)
    browser_model = init_chat_model(model="openai:gpt-5-mini",  temperature=0.05)
    vision_model  = init_chat_model(model="openai:gpt-4o-mini", temperature=0.15)
    todo_model    = init_chat_model(model="openai:gpt-4-mini",  temperature=0.35)
    vision_client = OpenAI()

    # Load MCP tools on this live session
    mcp_tools = await load_mcp_tools(session)
    vision_tools_list = await vision_tools.build_vision_tools(session, vision_client)

    # Patch Playwright calls safely
    if not hasattr(session, "_orig_call_tool"):
        session._orig_call_tool = session.call_tool
        async def patched_call_tool(name, params=None):
            if name.startswith("browser_"):
                return await safe_call_tool(session, name, params)
            return await session._orig_call_tool(name, params)
        session.call_tool = patched_call_tool

    # Standalone DeepAgents
    vision_agent = create_deep_agent(
        model=vision_model,
        system_prompt=prompts.VISION_AGENT_PROMPT,
        tools=vision_tools_list,
        subagents=[],
    )

    browser_agent = create_deep_agent(
        model=browser_model,
        system_prompt=prompts.BROWSER_AGENT,
        tools=mcp_tools,
        subagents=[],
    )

    todo_agent = create_deep_agent(
        model=todo_model,
        system_prompt="You are a planning and progress-tracking agent.",
        subagents=[],
    )

    print(f"✅ Agents ready in {time.perf_counter()-start:.2f}s")

    # Return the components (we’ll embed these in the graph State)
    return main_model, browser_agent, vision_agent, todo_agent


# ----------------------------------------------------------------
# Run graph with embedded context
# ----------------------------------------------------------------
async def main():
    client = MultiServerMCPClient({
        "playwright": {"url": "http://localhost:8930/mcp", "transport": "streamable_http"}
    })

    async with client.session("playwright") as session:
        main_model, browser_agent, vision_agent, todo_agent = await build_deep_agents(session)

        # 🧠 Embed agents and session directly into the initial State
        initial = State(
            user_input="go to geoportal.nrw and take a screenshot.",
            llm=main_model,
            browser_agent=browser_agent,
            vision_agent=vision_agent,
            todo_agent=todo_agent,
            browser_session=session,
        )

        # Run the graph — context is now part of the State itself
        result = await graph.ainvoke(initial)

        # Pretty print result
        as_dict = result if isinstance(result, dict) else asdict(result)
        print(json.dumps(as_dict, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
