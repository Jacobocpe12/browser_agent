# src/agent/react_agent.py
import os
import asyncio
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_openai_functions_agent, AgentExecutor
from langchain.prompts import ChatPromptTemplate
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.messages import AIMessage
from agent.utils.mcp_session_manager import start_mcp_session, end_mcp_session
from langchain_core.runnables import Runnable

load_dotenv()

MAX_RETRIES = 100

async def main():
    # 1️⃣ Start MCP Puppeteer session
    class State:
        client = None
        session_ctx = None
        tools = None

    state = State()
    await start_mcp_session(state)
    tools = state.tools or []

    for t in tools:
        print(f"✅ Loaded MCP tool: {t.name}")

    # 2️⃣ Init LLM
    llm = ChatOpenAI(
        model=os.getenv("MODEL_REASONING", "gpt-4o"),
        base_url=os.getenv("OPENWEBUI_URL"),
        api_key=os.getenv("OPENWEBUI_KEY"),
        temperature=0.3,
    )

    # 3️⃣ Function-calling prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an autonomous browsing agent that can use Puppeteer MCP tools to navigate and analyze websites. If a tool fails, try another path."),
        ("human", "{input}"),
        ("ai", "{agent_scratchpad}")
    ])

    # 4️⃣ Create the agent and executor
    agent = create_openai_functions_agent(
        llm=llm,
        tools=tools,
        prompt=prompt
    )

    executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=15)

    # 5️⃣ Retry Loop
    query = "Open https://www.geoportal.nrw/ , click on the main page for the bodenrichtwerte, under häufig genutzte datensätze there is an image the first to the left that has a message clearly stating bodenrichtwerte NRW, click there. the website is in aachen always wait until the DOM has loaded. Then you will see a map, in this map look for templergraben 35,52062 with the suche and give me the bodenrichtwert for this address. If you fail use analyze image to see why you are failing and try again until you succeed. If there is a popup with Willkomen im map.apps use it to learn how to browse geoportal.nrw and click on next steps, dont be shy about using visual analysis and learning what to click and where to successfully use the portal."
    print(f"\n🤖 Agent task: {query}\n")

    attempt = 0
    while attempt < MAX_RETRIES:
        attempt += 1
        try:
            result = await executor.ainvoke({"input": query})
            print("\n✅ Final Answer:")
            print(result["output"])
            break
        except Exception as e:
            print(f"\n⚠️ Attempt {attempt} failed: {e}")
            if attempt == MAX_RETRIES:
                print("\n❌ Agent failed all attempts.")
            else:
                print("🔁 Retrying...")

    await end_mcp_session(state)

if __name__ == "__main__":
    asyncio.run(main())
