# src/agent/utils/tool_wrappers.py
import traceback
from langchain_core.tools import StructuredTool
from agent.utils.logging_utils import log_block

def safe_wrap_tool(tool):
    """Wraps a single MCP tool to log input/output/errors and never crash the agent."""
    async def safe_invoke(input_data):
        try:
            log_block(f"TOOL INPUT ({tool.name})", input_data, color="cyan")
            result = await tool.ainvoke(input_data)
            log_block(f"TOOL OUTPUT ({tool.name})", result, color="green")
            return result
        except Exception as e:
            log_block(f"TOOL ERROR ({tool.name})", traceback.format_exc(), color="red")
            return {
                "error": str(e),
                "tool": tool.name,
                "success": False,
                "data": None,
            }

    return StructuredTool.from_function(
        name=tool.name,
        description=tool.description,
        coroutine=safe_invoke,
    )

def wrap_all_tools(tools):
    """Apply safe_wrap_tool() to a list of tools."""
    return [safe_wrap_tool(t) for t in tools]
