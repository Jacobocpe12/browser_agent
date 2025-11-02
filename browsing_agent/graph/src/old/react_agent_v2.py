from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()
import os
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient  

client = MultiServerMCPClient(  
    {
        
        "playwright": {
            "transport": os.getenv("MCP_PUPPETEER_TRANSPORT", "sse"),  # HTTP-based remote server
            # Ensure you start your weather server on port 8000
            "url": os.getenv("MCP_PUPPETEER_URL", "http://localhost:3001/sse"),
        }
    }
)

PLAYWRIGHT_AGENT_PROMPT = "You are an autonomous browsing agent that can use Playwright MCP tools to navigate and analyze websites. If a tool fails, try another path. You have access to vission tools to help you describe websites. The navigate_url tool can not be empty."
model = ChatOpenAI(
        model=os.getenv("MODEL_REASONING", "gpt-4o"),
        base_url=os.getenv("OPENWEBUI_URL"),
        api_key=os.getenv("OPENWEBUI_KEY"),
        temperature=0.1,
    )



async def main():
    async with client.session("playwright") as session:
        tools = await load_mcp_tools(session)

        playwright_agent = create_agent(
            model,
            tools=tools,
            system_prompt=PLAYWRIGHT_AGENT_PROMPT,
        )

        query = "Go to geoportal.nrw.de and find the bodenrichtwert for Templergraben 35, 52062 Aachen.If an image runs an onclick function, read the name of the image it most often than not gives you the description of it. Make sure to change the viewport such that it's possible to see the entire website when you take screenshots or visualize the image. For this follow my instructions: Go to geoportal.nrw and find the precise image with bodenrichtwerte NRW under häufig genutzte datensätze. Change on the top bar the catalog to adresse, give templergraben 32,52062 in the search bar and click enter. Then close the katalog pup-up, analyze the average bodenrichtwerte around that area and let me know that value and take a screenshot."

        async for step in playwright_agent.astream(
            {"messages": [{"role": "user", "content": query}]}
        ):
            for update in step.values():
                for message in update.get("messages", []):
                    message.pretty_print()

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())