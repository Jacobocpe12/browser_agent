# src/playwright_tool_agent.py
from __future__ import annotations
import os, asyncio
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import StructuredTool

load_dotenv()

# ───────────────────────────────────────────────────────────────
# 1. Setup LLM + MCP client
# ───────────────────────────────────────────────────────────────
client = MultiServerMCPClient(
    {
        "playwright": {
            "transport": os.getenv("MCP_PUPPETEER_TRANSPORT", "sse"),
            "url": os.getenv("MCP_PUPPETEER_URL", "http://localhost:3001/sse"),
        }
    }
)

PLAYWRIGHT_AGENT_PROMPT = (
    "You are an autonomous browsing agent that uses Playwright MCP tools "
    "to navigate and analyze websites. If a tool fails, try alternative "
    "paths. The navigate_url tool cannot be empty."
)

llm = ChatOpenAI(
    model=os.getenv("MODEL_PLANNER", "gpt-4o"),
    base_url=os.getenv("OPENWEBUI_URL"),
    api_key=os.getenv("OPENWEBUI_KEY"),
)

# ───────────────────────────────────────────────────────────────
# 2. Convert the browsing agent into a tool
# ───────────────────────────────────────────────────────────────

async def browse_with_playwright(query: str) -> str:
    """Navigate websites using the Playwright MCP agent and summarize the findings."""
    async with client.session("playwright") as session:
        tools = await load_mcp_tools(session)

        # 🩵 LOG PATCH — wrap each tool to show its input and output
        wrapped_tools = []
        for t in tools:
            async def make_wrapped(tool=t):
                async def wrapped_invoke(input_data):
                    print(f"\n—— TOOL INPUT ({tool.name}) ————————————————————————————")
                    print(input_data)
                    print("——————————————————————————————\n")
                    result = await tool.ainvoke(input_data)
                    print(f"\n—— TOOL OUTPUT ({tool.name}) ————————————————————————————")
                    print(result)
                    print("——————————————————————————————\n")
                    return result
                return StructuredTool.from_function(
                    name=tool.name,
                    description=tool.description,
                    coroutine=wrapped_invoke,
                )
            wrapped_tools.append(await make_wrapped())

        playwright_agent = create_agent(
            llm,
            tools=wrapped_tools,   # 🩵 use wrapped tools
            system_prompt=PLAYWRIGHT_AGENT_PROMPT,
        )

        output_chunks = []
        async for step in playwright_agent.astream(
            {"messages": [{"role": "user", "content": query}]}
        ):
            for update in step.values():
                for message in update.get("messages", []):
                    role = message.type.upper()
                    print(f"\n—— {role} ————————————————————————————")
                    print(message.content.strip())
                    print("——————————————————————————————\n")
                    if role == "AI":
                        output_chunks.append(message.content)

        return "\n".join(output_chunks)


# ✅ Convert it to a proper async tool object
browse_with_playwright_tool = StructuredTool.from_function(
    name="browse_with_playwright",
    description="Uses the Playwright MCP agent to navigate websites and collect data.",
    coroutine=browse_with_playwright,   # <── async version
)

# ───────────────────────────────────────────────────────────────
# 3. Add a simple Planner → Agent graph
# ───────────────────────────────────────────────────────────────
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()

planner_llm = ChatOpenAI(
    model=os.getenv("MODEL_REASONING", "gpt-4o"),
    base_url=os.getenv("OPENWEBUI_URL"),
    api_key=os.getenv("OPENWEBUI_KEY"),
    temperature=0.2,
)

planner_prompt = (
    "You are a high-level planner. Break user goals into steps "
    "and delegate browsing tasks to the browse_with_playwright tool if web navigation is needed."
)

# Graph State definition
from typing_extensions import TypedDict
class GraphState(TypedDict):
    messages: list

graph = StateGraph(GraphState)

async def planner_node(state: GraphState):
    """Planner node: decides what to do next."""
    user_msg = state["messages"][-1]
    planning_msg = f"Plan how to accomplish this goal:\n{user_msg.content}"
    plan = await planner_llm.ainvoke([SystemMessage(content=planner_prompt), HumanMessage(content=planning_msg)])
    return {"messages": state["messages"] + [plan]}

async def agent_node(state: GraphState):
    plan_text = state["messages"][-1].content
    if "browse" in plan_text.lower() or "website" in plan_text.lower():
        result = await browse_with_playwright_tool.ainvoke(plan_text)
        return {"messages": state["messages"] + [AIMessage(content=result)]}
    else:
        return {"messages": state["messages"] + [AIMessage(content=f"No browsing needed.\nPlan: {plan_text}")]}


graph.add_node("planner", planner_node)
graph.add_node("agent", agent_node)
graph.add_edge(START, "planner")
graph.add_edge("planner", "agent")
graph.add_edge("agent", END)
app = graph.compile()

# ───────────────────────────────────────────────────────────────
# 4. Entry point
# ───────────────────────────────────────────────────────────────
async def main():
    query = (
        "Go to geoportal.nrw.de and find the Bodenrichtwert for Templergraben 35, 52062 Aachen. "
        "Change the catalog to 'Adresse', search 'Templergraben 32, 52062', close pop-ups, "
        "and report the average Bodenrichtwert with a screenshot."
    )
    print("\n🧭  Starting Planner-Agent execution\n")

    async for event in app.astream({"messages": [HumanMessage(content=query)]}, stream_mode="values"):
        for m in event["messages"]:
            role = m.type.upper()
            print(f"\n—— {role} ————————————————————————————")
            print(m.content.strip())
            print("——————————————————————————————\n")

if __name__ == "__main__":
    asyncio.run(main())
