"""Cosine retrieval over the CarePilot Chroma knowledge base."""

from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma

import config
from rag.ingest import build_embeddings, build_vectorstore
from schemas import RetrievedChunk


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Open the persisted collection with the configured cosine space."""
    return build_vectorstore(build_embeddings())


def distance_to_relevance(distance: float) -> float:
    """Map a cosine distance in [0, 2] onto a relevance score in [0, 1]."""
    return max(0.0, min(1.0, 1.0 - float(distance)))


def retrieve_from(
    vectorstore: Chroma, query: str, top_k: int = config.TOP_K
) -> list[RetrievedChunk]:
    """Retrieve the top-k chunks from an already-open cosine collection."""
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    results = vectorstore.similarity_search_with_score(query, k=top_k)
    return [
        RetrievedChunk(
            chunk_id=str(document.metadata["chunk_id"]),
            source=str(document.metadata["source"]),
            text=document.page_content,
            relevance=distance_to_relevance(distance),
        )
        for document, distance in results
    ]


def retrieve(query: str, top_k: int = config.TOP_K) -> list[RetrievedChunk]:
    """Retrieve the top-k chunks for ``query`` from the persisted KB."""
    return retrieve_from(get_vectorstore(), query, top_k=top_k)
