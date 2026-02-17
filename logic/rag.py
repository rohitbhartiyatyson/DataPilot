"""
RAG pipeline for DataPilot: ChromaDB knowledge base and retrieval.
Uses raw chromadb client and OpenAI embeddings (no LangChain/LlamaIndex).
Falls back to in-memory chunk retrieval if ChromaDB fails to import (e.g. Python 3.14 + Pydantic).
"""
import os
import re
from pathlib import Path

CHROMADB_AVAILABLE = False
chromadb = None
OpenAIEmbeddingFunction = None

try:
    import chromadb as _chromadb
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction as _OpenAIEmbeddingFunction
    chromadb = _chromadb
    OpenAIEmbeddingFunction = _OpenAIEmbeddingFunction
    CHROMADB_AVAILABLE = True
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "docs" / "knowledge_base"
CHROMA_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "datapilot_kb"

# Fallback when ChromaDB is not available: in-memory chunks
_FALLBACK_CHUNKS: list[str] = []


def _load_fallback_chunks() -> None:
    """Load all .md chunks into _FALLBACK_CHUNKS for fallback retrieval."""
    global _FALLBACK_CHUNKS
    if _FALLBACK_CHUNKS:
        return
    if not KNOWLEDGE_BASE_DIR.exists():
        return
    for md_file in sorted(KNOWLEDGE_BASE_DIR.glob("*.md")):
        text = md_file.read_text(encoding="utf-8", errors="replace")
        chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
        _FALLBACK_CHUNKS.extend(chunks)


def _retrieve_fallback(question: str, n_results: int = 3) -> str:
    """Simple relevance: score chunks by word overlap with question, return top n."""
    _load_fallback_chunks()
    if not _FALLBACK_CHUNKS:
        return ""
    words = set(re.findall(r"\w+", question.lower()))
    if not words:
        return "\n\n".join(_FALLBACK_CHUNKS[:n_results])
    scored = []
    for chunk in _FALLBACK_CHUNKS:
        chunk_lower = chunk.lower()
        score = sum(1 for w in words if w in chunk_lower)
        scored.append((score, chunk))
    scored.sort(key=lambda x: -x[0])
    top = [chunk for _, chunk in scored[:n_results]]
    return "\n\n".join(top) if top else ""


def _get_client():
    """Return a persistent ChromaDB client."""
    return chromadb.PersistentClient(path=str(CHROMA_PATH))


def _get_embedding_function():
    """OpenAI embedding function using OPENAI_API_KEY and text-embedding-3-small."""
    api_key = os.environ.get("OPENAI_API_KEY")
    return OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-3-small",
    )


def _get_collection():
    """Get or create the datapilot_kb collection with OpenAI embeddings."""
    client = _get_client()
    ef = _get_embedding_function()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )


def ingest_knowledge_base() -> None:
    """
    Read all .md files in docs/knowledge_base/, split by double newlines into chunks,
    and upsert into the Chroma collection datapilot_kb (or update fallback in-memory store).
    """
    if not KNOWLEDGE_BASE_DIR.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {KNOWLEDGE_BASE_DIR}")
    if CHROMADB_AVAILABLE:
        collection = _get_collection()
        ids_list = []
        documents_list = []
        for md_file in sorted(KNOWLEDGE_BASE_DIR.glob("*.md")):
            text = md_file.read_text(encoding="utf-8", errors="replace")
            chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
            for i, chunk in enumerate(chunks):
                ids_list.append(f"{md_file.stem}_{i}")
                documents_list.append(chunk)
        if ids_list:
            collection.upsert(ids=ids_list, documents=documents_list)
    else:
        global _FALLBACK_CHUNKS
        _FALLBACK_CHUNKS.clear()
        _load_fallback_chunks()


def retrieve_context(question: str, n_results: int = 3) -> str:
    """
    Query the datapilot_kb collection with the user's question (or use fallback).
    Returns the retrieved documents joined as a single string.
    If the collection is empty, runs ingest_knowledge_base() first.
    """
    if not CHROMADB_AVAILABLE:
        return _retrieve_fallback(question, n_results)
    collection = _get_collection()
    if collection.count() == 0:
        ingest_knowledge_base()
    results = collection.query(query_texts=[question], n_results=n_results)
    if not results or not results.get("documents") or not results["documents"][0]:
        return ""
    return "\n\n".join(results["documents"][0])
