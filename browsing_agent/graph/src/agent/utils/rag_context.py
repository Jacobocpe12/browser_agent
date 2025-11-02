"""
Episodic / short-term context RAG for ongoing executions.
Stores step-by-step summaries and retrieves recent relevant context.
Resets automatically or manually after each run to avoid cross-run pollution.
"""

import os
import shutil
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from agent.utils.env_loader import get_env
from langchain_openai import ChatOpenAI

get = get_env()


class ContextRAG:
    def __init__(self, index_path="../context.index"):
        self.index_path = index_path
        self.embeddings = OpenAIEmbeddings(
            model=get("MODEL_EMBEDDING", "text-embedding-3-small"),
            base_url=get("OPENWEBUI_URL_EMBEDDINGS", "https://api.openai.com/v1"),
            api_key=get("OPENWEBUI_KEY_EMBEDDINGS", get("OPENAI_API_KEY")),
        )

        self._init_index()

    # ─────────────────────────────────────────────
    def _init_index(self):
        """Initialize or reload FAISS index safely."""
        if os.path.exists(self.index_path):
            self.vectorstore = FAISS.load_local(
                self.index_path,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            bootstrap_doc = Document(page_content="[init] Context index bootstrap")
            self.vectorstore = FAISS.from_documents([bootstrap_doc], self.embeddings)
            self.vectorstore.save_local(self.index_path)

    # ─────────────────────────────────────────────
    def add(self, tag: str, text: str):
        """Add summarized step to the RAG."""
        doc = Document(page_content=f"[{tag}] {text}")
        self.vectorstore.add_documents([doc])
        self.vectorstore.save_local(self.index_path)

    def retrieve(self, query: str, k: int = 5) -> str:
        """Retrieve relevant step summaries."""
        results = self.vectorstore.similarity_search(query, k=k)
        return "\n".join([r.page_content for r in results])

    def clear(self):
        """Delete all context memory for a fresh run."""
        if os.path.exists(self.index_path):
            shutil.rmtree(self.index_path)
        self._init_index()
        print("🧹 Context RAG cleared — new run will start fresh.")
    async def summarize(self, summary_llm=None, max_docs: int = 20):
        """
        Summarize the most recent memory entries into a compact context block.
        Keeps essential insights while freeing up space.
        """
        # choose a default summarizer if not provided
        llm = summary_llm or ChatOpenAI(
            model="azure.gpt-4o-mini",
            temperature=0,
            base_url=os.getenv("OPENWEBUI_URL"),
            api_key=os.getenv("OPENWEBUI_KEY"),
        )

        docs = list(self.vectorstore.docstore._dict.values())[-max_docs:]
        if not docs:
            return "No context to summarize."

        combined_text = "\n".join([d.page_content for d in docs])

        prompt = f"""
        Summarize the following conversation or agent log into a concise,
        high-level narrative focusing on decisions, errors, and actions:

        {combined_text}

        Provide a brief summary of what has been done, key outcomes, and any issues encountered.
        """
        summary = await llm.ainvoke(prompt)
        summary_text = summary.content.strip()

        # store back into the RAG
        self.add("summary", summary_text)
        print(f"🧾 Context summarized ({len(docs)} → 1 entry).")
        return summary_text


# ✅ Singleton instance
context_rag = ContextRAG()
