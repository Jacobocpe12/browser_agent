import os
import sqlite3
from typing import List
from langchain_community.document_loaders import DirectoryLoader, UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
DOCS_PATH = os.path.abspath("./playwright-docs")
INDEX_PATH = os.path.abspath("./rag_index/playwright_fts.db")


# ─────────────────────────────────────────────
# Step 1: Load and chunk documents
# ─────────────────────────────────────────────
def load_and_chunk_docs():
    print(f"📂 Loading Playwright docs from: {DOCS_PATH}")
    loader = DirectoryLoader(
        path=DOCS_PATH,
        glob="**/*.md",
        loader_cls=UnstructuredMarkdownLoader,
        show_progress=True,
        use_multithreading=True,
    )
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    print(f"🧩 Loaded and split {len(chunks)} chunks.")
    return chunks


# ─────────────────────────────────────────────
# Step 2: Build / rebuild the SQLite FTS5 index
# ─────────────────────────────────────────────
def build_index(force_rebuild: bool = False):
    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    conn = sqlite3.connect(INDEX_PATH)

    if force_rebuild:
        conn.execute("DROP TABLE IF EXISTS docs")

    # Create an FTS5 table for fast keyword search
    conn.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS docs
        USING fts5(path, content, tokenize = 'porter');
    """)

    # Check whether it's empty
    count = conn.execute("SELECT count(*) FROM docs").fetchone()[0]
    if count > 0 and not force_rebuild:
        print(f"✅ Index already exists with {count} entries. Skipping rebuild.")
        conn.close()
        return

    print("🧱 Building SQLite FTS5 index …")
    docs = load_and_chunk_docs()

    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        conn.execute("INSERT INTO docs (path, content) VALUES (?, ?)", (src, doc.page_content))

    conn.commit()
    conn.close()
    print(f"✅ Keyword index built and saved to {INDEX_PATH}")


# ─────────────────────────────────────────────
# Step 3: Retrieve relevant docs
# ─────────────────────────────────────────────
def retrieve_playwright_docs(query: str, k: int = 5) -> str:
    if not os.path.exists(INDEX_PATH):
        print("⚠️ Index not found — building it now …")
        build_index()

    conn = sqlite3.connect(INDEX_PATH)
    rows = conn.execute(
        "SELECT content FROM docs WHERE docs MATCH ? LIMIT ?",
        (query, k)
    ).fetchall()
    conn.close()

    if not rows:
        return "No relevant results found in Playwright docs."

    return "\n\n---\n\n".join(row[0] for row in rows)


# ─────────────────────────────────────────────
# Optional: rebuild index on direct run
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print(retrieve_playwright_docs("browser context timeout"))
