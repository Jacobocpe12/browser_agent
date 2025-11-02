"""
Reflection RAG: stores distilled lessons or recurring error insights.
Built by a reflection LLM every few cycles, separate from step context.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from agent.utils.env_loader import get_env

load_dotenv()
get = get_env()


class ReflectionRAG:
    def __init__(self, index_path="../reflection.index"):
        self.index_path = index_path

        # ─── Embeddings ───────────────────────────────
        self.embeddings = OpenAIEmbeddings(
            model=get("MODEL_EMBEDDING", "text-embedding-3-small"),
            base_url=get("OPENWEBUI_URL_EMBEDDINGS", "https://api.openai.com/v1"),
            api_key=get("OPENWEBUI_KEY_EMBEDDINGS", get("OPENAI_API_KEY")),
        )

        # ─── Vectorstore ──────────────────────────────
        if os.path.exists(index_path):
            self.vectorstore = FAISS.load_local(
                index_path,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            # Initialize with a dummy doc to avoid IndexError
            bootstrap_doc = Document(page_content="[init] Reflection index bootstrap")
            self.vectorstore = FAISS.from_documents([bootstrap_doc], self.embeddings)
            self.vectorstore.save_local(self.index_path)

        # ─── Reasoning Model ───────────────────────────
        self.llm = ChatOpenAI(
            model=get("MODEL_REASONING", "gpt-4o"),
            base_url=get("OPENWEBUI_URL"),
            api_key=get("OPENWEBUI_KEY"),
            temperature=0.3,
        )

    async def reflect(self, context_text: str):
        """Generate and store high-level lessons learned."""
        prompt = f"""
Analyze the following agent steps and errors:

{context_text}

Summarize lessons learned as 3–5 actionable bullet points.
Focus on fixes, improved selectors, and recurring causes.
"""
        resp = await self.llm.ainvoke(prompt)
        self.add("reflection", resp.content)

    def add(self, tag: str, text: str):
        doc = Document(page_content=f"[{tag}] {text}")
        self.vectorstore.add_documents([doc])
        self.vectorstore.save_local(self.index_path)

    def retrieve(self, query: str, k: int = 5) -> str:
        results = self.vectorstore.similarity_search(query, k=k)
        return "\n".join([r.page_content for r in results])


# ✅ Singleton instance
reflection_rag = ReflectionRAG()
