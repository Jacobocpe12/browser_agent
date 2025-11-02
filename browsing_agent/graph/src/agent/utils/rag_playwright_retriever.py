# src/agent/utils/rag_playwright_retriever.py
"""
Playwright documentation retriever.
Builds/loads a FAISS index over local docs and provides semantic search.

➡ Run this file directly to (re)build the FAISS index:
    python -m agent.utils.rag_playwright_retriever
"""

import os
import glob
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from agent.utils.env_loader import get_env

get = get_env()  # ✅ shortcut to access env vars


class PlaywrightRetriever:
    """Handles embedding, indexing, and retrieval for local Playwright docs."""

    def __init__(
        self,
        docs_path: str = "./playwright-docs",
        index_path: str = "./playwright.index",
        embedding_model: str | None = None,
    ):
        self.docs_path = docs_path
        self.index_path = index_path

        # ─── Environment setup ─────────────────────────────────────────
        base_url = get("OPENWEBUI_URL_EMBEDDINGS", "https://api.openai.com/v1")
        api_key = get("OPENWEBUI_KEY_EMBEDDINGS", get("OPENAI_API_KEY"))
        model_name = embedding_model or get("MODEL_EMBEDDING", "text-embedding-3-small")

        # ─── Safety check ───────────────────────────────────────────────
        if not api_key:
            raise EnvironmentError(
                "❌ No API key found. Please set OPENWEBUI_KEY or OPENAI_API_KEY in your .env"
            )

        # ─── Ensure OpenAI client sees a key ────────────────────────────
        os.environ["OPENAI_API_KEY"] = api_key

        print(f"🔧 Using embedding model: {model_name}")
        print(f"🔗 Embedding API base: {base_url}")
        print(f"🔑 Key loaded: yes")

        # ─── Initialize embeddings AFTER env var is set ─────────────────
        self.embeddings = OpenAIEmbeddings(
            model=model_name,
            base_url=base_url,
            api_key=api_key,
        )

        self.vectorstore = None

    # ─────────────────────────────────────────────
    def _load_docs(self):
        """Load .md, .txt, or .mdx docs from the configured folder."""
        docs = []
        for file in glob.glob(os.path.join(self.docs_path, "**/*.*"), recursive=True):
            if file.endswith((".md", ".txt", ".mdx")):
                with open(file, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                    docs.append(Document(page_content=text, metadata={"source": file}))
        return docs

    # ─────────────────────────────────────────────
    def build_index(self):
        """Build and persist FAISS index from Playwright docs."""
        print("📚 Building Playwright FAISS index…")
        docs = self._load_docs()
        if not docs:
            raise ValueError(f"No documents found in {self.docs_path}")

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_documents(docs)

        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.vectorstore.save_local(self.index_path)
        print(f"✅ Index built and saved to {self.index_path}")

    # ─────────────────────────────────────────────
    def load_index(self):
        """Load existing FAISS index if available, or rebuild it."""
        if os.path.exists(self.index_path):
            self.vectorstore = FAISS.load_local(
                self.index_path,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            print(f"✅ Loaded index from {self.index_path}")
        else:
            self.build_index()

    # ─────────────────────────────────────────────
    def query(self, question: str, k: int = 5):
        """Retrieve top-k relevant document chunks for a given query."""
        if self.vectorstore is None:
            self.load_index()
        results = self.vectorstore.similarity_search(question, k=k)
        return results


# ─────────────────────────────────────────────
# Standalone runner — builds index when executed directly
# ─────────────────────────────────────────────
if __name__ == "__main__":
    retriever = PlaywrightRetriever()

    # 1️⃣ Build or rebuild the FAISS index
    retriever.build_index()

    # 2️⃣ (Optional) Quick retrieval test
    print("\n🔍 Testing retrieval:")
    results = retriever.query("how to launch browser in playwright", k=3)

    for i, doc in enumerate(results, 1):
        print(f"\n─── Result {i} ──────────────────────────────")
        print(f"📄 Source: {doc.metadata.get('source')}")
        print(f"{doc.page_content[:400]}...")
