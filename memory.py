"""
memory.py
Local, persistent long-term memory for the agent using ChromaDB + sentence-transformers.
No cloud calls, no API keys. Everything is stored on disk in CHROMA_DB_DIR.
"""

import uuid
import time
import chromadb
from sentence_transformers import SentenceTransformer

import config


class MemoryStore:
    """
    Wraps a persistent ChromaDB collection and a local sentence-transformers
    embedding model to give the agent long-term memory across sessions.
    """

    def __init__(self):
        print("[memory] Loading embedding model (first run may download it once)...")
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)

        print(f"[memory] Opening persistent ChromaDB at: {config.CHROMA_DB_DIR}")
        self.client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)

        self.collection = self.client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def _embed(self, text: str):
        return self.embedder.encode(text).tolist()

    def add_turn(self, role: str, content: str):
        """
        Store a single conversation turn (user or assistant message) in memory.
        """
        if not content or not content.strip():
            return

        doc_id = str(uuid.uuid4())
        embedding = self._embed(content)

        self.collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[{"role": role, "timestamp": time.time()}],
        )

    def retrieve_relevant(self, query: str, top_k: int = None):
        """
        Return the top_k most relevant past messages for the given query.
        Returns a list of strings formatted as "[role]: content".
        """
        top_k = top_k or config.MEMORY_TOP_K

        # If the collection is empty, Chroma will error on query — guard against that.
        if self.collection.count() == 0:
            return []

        query_embedding = self._embed(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
        )

        memories = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]

        for doc, meta in zip(docs, metas):
            role = meta.get("role", "unknown")
            memories.append(f"[{role}]: {doc}")

        return memories

    def clear(self):
        """
        Wipe all stored memory (used by the /clear command).
        """
        # Delete and recreate the collection to fully reset it.
        self.client.delete_collection(config.CHROMA_COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        print("[memory] Memory cleared.")