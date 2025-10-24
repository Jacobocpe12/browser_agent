import datetime
from langchain_core.tools.base import ToolException

async def safe_call_tool(session, tool_name: str, params: dict | None = None, retries: int = 1):
    """
    Safely call MCP tools (used automatically by AI agents).
    Prevents recursion by using session._orig_call_tool for internal calls.
    Automatically retries on stale snapshot references.
    """
    params = params or {}

    # Always use the original call_tool to avoid recursive patching
    call_func = getattr(session, "_orig_call_tool", session.call_tool)

    try:
        return await call_func(tool_name, params)
    except ToolException as e:
        msg = str(e)
        if "not found in the current page snapshot" in msg.lower() and retries > 0:
            print(f"[{datetime.datetime.now().isoformat()}] ⚠️ {tool_name}: stale ref — refreshing snapshot…")
            await call_func("browser_snapshot", {})
            return await safe_call_tool(session, tool_name, params, retries - 1)

        print(f"[{datetime.datetime.now().isoformat()}] ❌ MCP ToolException ({tool_name}): {msg}")
        raise
