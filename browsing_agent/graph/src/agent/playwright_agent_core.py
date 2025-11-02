import os, asyncio
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_core.tools import StructuredTool
from langchain_core.messages import AIMessage
from agent.utils.tool_wrappers import wrap_all_tools
from agent.utils.logging_utils import log_block
from agent.utils.rag_context import context_rag

load_dotenv()

# ───────────────────────────────────────────────────────────────
# MCP Client Configuration
# ───────────────────────────────────────────────────────────────
client = MultiServerMCPClient(
    {
        "playwright": {
            "transport": os.getenv("MCP_PUPPETEER_TRANSPORT", "sse"),
            "url": os.getenv("MCP_PUPPETEER_URL", "http://localhost:3001/sse"),
        }
    }
)

# ───────────────────────────────────────────────────────────────
# LLM Initialization
# ───────────────────────────────────────────────────────────────
llm = ChatOpenAI(
    model=os.getenv("MODEL_EXECUTOR", "gpt-4o-mini"),
    base_url=os.getenv("OPENWEBUI_URL"),
    api_key=os.getenv("OPENWEBUI_KEY")

)

# ───────────────────────────────────────────────────────────────
# System Prompt
# ───────────────────────────────────────────────────────────────
PLAYWRIGHT_PROMPT = """
You are the EXECUTOR agent using Playwright MCP tools.
Your ONLY focus is executing the given `next_step`.
Do not reason about the entire goal — just perform the action directly and verify its outcome.
Use at most 5 Playwright tool calls (navigate_url, get_content, browser_click, etc.).
Rely heavily on visual tools and full dom calls to find elements. Know every time the precise location and name of the element you interact with, before you do so.
Remember, using a visual tool requires a prompt always so it knows what you're trying to do.
Skip actions that clearly failed or were already tried.
After completing or failing the step, summarize concisely what happened.
When you analyze the imageor use an image analysis, make sure to do the entire webpage and not just a small part of it. Make sure to scroll down or change the viewport if needed. Make multiple screenshots and visual analysis if the entire viewport didn't fit and scroll down.
"""

# ───────────────────────────────────────────────────────────────
# Core Executor Logic (one step focus)
# ───────────────────────────────────────────────────────────────

# ───────────────────────────────────────────────────────────────
# Core Executor Logic (pure one-shot)
# ───────────────────────────────────────────────────────────────
async def browse_with_playwright(next_step: str):
    """Stateless, one-shot execution of a single step via Playwright MCP."""

    async with client.session("playwright") as session:
        tools = wrap_all_tools(await load_mcp_tools(session))

        executor_agent = create_agent(
            llm,
            tools=tools,
            system_prompt=PLAYWRIGHT_PROMPT,
        )

        log_block("EXECUTOR_START", f"Executing next_step:\n{next_step}")

        # 🔹 Single reactive call
        result = await executor_agent.ainvoke(
            {"messages": [{"role": "user", "content": next_step}]}
        )

        # Normalize result content (handle dicts or messages)
        if isinstance(result, dict):
            result_text = result.get("content") or str(result)
        elif hasattr(result, "content"):
            result_text = result.content
        else:
            result_text = str(result)

        log_block("EXECUTOR_RESULT", result_text)

        # Return clean summary message
        return AIMessage(
            role="executor",
            content=f"🧭 Executor completed next_step:\n{next_step}\n\n📋 Result:\n{result_text}",
        )

# ───────────────────────────────────────────────────────────────
# StructuredTool Export
# ───────────────────────────────────────────────────────────────
browse_with_playwright_tool = StructuredTool.from_function(
    name="browse_with_playwright",
    description="Executes a single `next_step` instruction via Playwright MCP tools and reports the result.",
    coroutine=browse_with_playwright,
)
