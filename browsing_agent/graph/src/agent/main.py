# src/main.py
import asyncio
from langchain_core.messages import HumanMessage
from agent.graph import app, reflect_after_run
from agent.utils.rag_context import context_rag
from langchain_core.messages import HumanMessage
import os
from dotenv import load_dotenv
load_dotenv()
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ.setdefault("LANGCHAIN_PROJECT", "browsing-agent")
async def main():
    from agent.graph import app  # or your app reference
    query = (
        "Go to geoportal.nrw and search for the bodenrichtwerte nrw,"
    )



    async for event in app.astream(
        {"messages": [HumanMessage(content=query)]},
        stream_mode="values",
    ):
        for msg in event["messages"]:
            role = msg.type.upper()
            content = msg.content.strip()

            # 🖨️ Console output
            print(f"\n—— {role} ————————————————————————————")
            print(content)
            print("——————————————————————————————\n")

            # 🧠 Log every event to Context RAG
            try:
                tag = msg.type or "event"
                context_rag.add(tag, content)
            except Exception as e:
                print(f"⚠️ Failed to add message to Context RAG: {e}")
    await reflect_after_run()

asyncio.run(main())