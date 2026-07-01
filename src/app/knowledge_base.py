"""Clinical knowledge base with vector search for RAG."""

import json
from pathlib import Path

import chromadb

_COLLECTION_NAME = "clinical_guidelines"


class KnowledgeBase:
    """Vector-searchable clinical knowledge base.

    Uses ChromaDB to store and retrieve clinical guidelines
    based on semantic similarity.
    """

    def __init__(self, data_path: Path | None = None) -> None:
        self._client = chromadb.Client()
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION_NAME,
        )
        if data_path and self._collection.count() == 0:
            self._load_guidelines(data_path)

    def _load_guidelines(self, data_path: Path) -> None:
        """Load clinical guidelines from JSON file."""
        with open(data_path) as f:
            guidelines = json.load(f)

        self._collection.add(
            ids=[g["id"] for g in guidelines],
            documents=[g["content"] for g in guidelines],
            metadatas=[
                {"condition": g["condition"], "source": g["source"]}
                for g in guidelines
            ],
        )

    def search(self, query: str, n_results: int = 3) -> list[dict[str, str]]:
        """Find the most relevant guidelines for a clinical query.

        Args:
            query: Clinical text to search against.
            n_results: Number of results to return.

        Returns:
            List of dicts with 'content', 'condition', and 'source' keys.
        """
        results = self._collection.query(
            query_texts=[query],
            n_results=n_results,
        )

        documents = results["documents"][0] if results["documents"] else []
        metadatas = results["metadatas"][0] if results["metadatas"] else []

        return [
            {
                "content": doc,
                "condition": str(meta["condition"]),
                "source": str(meta["source"]),
            }
            for doc, meta in zip(documents, metadatas, strict=False)
        ]
