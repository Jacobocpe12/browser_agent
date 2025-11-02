# puppeteer_agent.py
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain.agents import create_openai_functions_agent
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
import os

# Load environment variables from .env file
load_dotenv()

# --------------------------------------------------------------------
# ✅ Initialize the model properly
# --------------------------------------------------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",   # or your custom model name
    base_url=os.getenv("OPENWEBUI_URL"),  # your Ollama or proxy endpoint
    api_key=os.getenv("OPENWEBUI_KEY"),  # your API key
)
# --------------------------------------------------------------------
# ✅ Main async function
# --------------------------------------------------------------------
async def main():
    # Connect to your Puppeteer MCP server
    client = MultiServerMCPClient({
        "browser": {
            "transport": "sse",  # use "http" unless you know it's streaming
            "url": "http://localhost:3001/sse"
        }
    })

    # Load all available tools from the MCP client
    tools = await client.get_tools()

    # Create an agent that can use those tools
    agent = create_openai_functions_agent(
        llm=llm,
        tools=tools,
        prompt="You are a web browsing agent that can open web pages and extract information using provided tools."
    )

    # Invoke the agent with a natural language task
    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Open https://example.com and extract the main heading text."
                }
            ]
        }
    )

    print("\n🔎 Final Result:\n", result)

# --------------------------------------------------------------------
# ✅ Run it
# --------------------------------------------------------------------
if __name__ == "__main__":
    asyncio.run(main())
