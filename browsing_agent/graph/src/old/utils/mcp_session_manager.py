# src/agent/utils/mcp_session_manager.py
import os
from typing import Any
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
import asyncio


async def start_mcp_session(state: Any):
    """Start and persist a Puppeteer MCP session."""
    mcp_url = os.getenv("MCP_PUPPETEER_URL", "http://localhost:3001/sse")
    mcp_transport = os.getenv("MCP_PUPPETEER_TRANSPORT", "sse")

    print(f"🌐 Connecting to Puppeteer MCP at {mcp_url} via {mcp_transport}...")

    client = MultiServerMCPClient({
        "puppeteer": {"url": mcp_url, "transport": mcp_transport},
    })

    session_ctx = client.session("puppeteer")
    session = await session_ctx.__aenter__()
    tools = await load_mcp_tools(session)

    # assign as attributes, not as dict keys
    state.client = client
    state.session_ctx = session_ctx
    state.tools = tools

    print(f"✅ Puppeteer MCP started with {len(tools)} tools.")
    return state


async def end_mcp_session(state: any):
    """Gracefully close the Puppeteer MCP session and client if possible."""
    print("🧹 Closing Puppeteer MCP session...")
    try:
        # close the session context
        if getattr(state, "session_ctx", None):
            await state.session_ctx.__aexit__(None, None, None)

        # close the client (supports both async + sync variants)
        client = getattr(state, "client", None)
        if client:
            close_fn = getattr(client, "aclose", None) or getattr(client, "close", None)
            if close_fn:
                result = close_fn()
                if asyncio.iscoroutine(result):
                    await result
            print("✅ MCP client closed.")

        print("✅ MCP Puppeteer session closed.")

    except Exception as e:
        print(f"⚠️ Error closing MCP session: {e}")

    return state
