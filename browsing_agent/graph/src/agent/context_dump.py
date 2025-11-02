from agent.utils.rag_context import context_rag

def dump_context_rag(limit: int = 50):
    """Dump all stored documents and metadata from FAISS-based ContextRAG."""
    print("🧠 Dumping Context RAG (FAISS backend)...\n")
    try:
        vs = context_rag.vectorstore
        if not hasattr(vs, "docstore"):
            print("❌ This vectorstore has no .docstore attribute.")
            return

        # The actual documents are stored here
        docs_dict = getattr(vs.docstore, "_dict", {})
        print(f"🧩 Found {len(docs_dict)} stored entries.\n")

        for i, (doc_id, doc) in enumerate(docs_dict.items()):
            print(f"─── [{i}] ──────────────────────────────────────────────")
            print(f"ID: {doc_id}")
            meta = getattr(doc, "metadata", {}) or {}
            print(f"Category: {meta.get('category', 'unknown')}")
            print(f"Timestamp: {meta.get('timestamp', '—')}")
            print("Content:\n", doc.page_content.strip()[:800], "\n")
            if i + 1 >= limit:
                break

    except Exception as e:
        print(f"❌ Failed to read Context RAG contents: {e}")

if __name__ == "__main__":
    dump_context_rag()
