"""Tests for deterministic ingestion and cosine retrieval."""

from __future__ import annotations

import hashlib
import math
import re

import chromadb
import pytest
from langchain_core.embeddings import Embeddings

import config
from rag import ingest, retriever

TEST_COLLECTION = "carepilot_test_kb"
TOKEN_RE = re.compile(r"[a-z0-9]+")


class HashingEmbeddings(Embeddings):
    """Deterministic, offline embedding: hashed bag of words, unit length.

    Identical text always maps to the identical vector, so an exact-text query
    must land at cosine distance 0. Unit length keeps L2 distance in [0, 2],
    the same range as cosine distance.
    """

    dims = 64

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        for token in TOKEN_RE.findall(text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            vector[int(digest, 16) % self.dims] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture()
def store(tmp_path):
    """A cosine-configured Chroma store holding the chunked fixtures."""
    persist_directory = tmp_path / "chroma"
    client = chromadb.PersistentClient(path=str(persist_directory))
    vectorstore = ingest.build_vectorstore(
        HashingEmbeddings(),
        persist_directory=persist_directory,
        collection_name=TEST_COLLECTION,
        client=client,
    )
    chunks = ingest.split_documents(ingest.load_documents(config.KB_DIR))
    vectorstore.add_documents(
        chunks, ids=[str(chunk.metadata["chunk_id"]) for chunk in chunks]
    )
    try:
        yield vectorstore, chunks
    finally:
        client.close()


def test_load_documents_reads_markdown_fixtures() -> None:
    documents = ingest.load_documents(config.KB_DIR)
    sources = sorted(document.metadata["source"] for document in documents)

    expected = sorted(path.name for path in config.KB_DIR.glob("*.md"))
    assert sources == expected
    assert "pneumonia_home_recovery.md" in sources
    assert "medication_safety_allergies.md" in sources
    for document in documents:
        assert "SYNTHETIC" in document.page_content


def test_chunking_and_ids_are_deterministic() -> None:
    documents = ingest.load_documents(config.KB_DIR)
    first = ingest.split_documents(documents)
    second = ingest.split_documents(ingest.load_documents(config.KB_DIR))

    assert len(first) > 2
    assert [chunk.metadata["chunk_id"] for chunk in first] == [
        chunk.metadata["chunk_id"] for chunk in second
    ]
    assert [chunk.page_content for chunk in first] == [
        chunk.page_content for chunk in second
    ]

    ids = [str(chunk.metadata["chunk_id"]) for chunk in first]
    assert len(ids) == len(set(ids))


def test_chunk_ids_use_per_source_contiguous_indexes() -> None:
    chunks = ingest.split_documents(ingest.load_documents(config.KB_DIR))
    per_source: dict[str, list[int]] = {}
    for chunk in chunks:
        source = str(chunk.metadata["source"])
        index = int(chunk.metadata["chunk_index"])
        assert chunk.metadata["chunk_id"] == f"{source}::chunk_{index}"
        per_source.setdefault(source, []).append(index)

    for source, indexes in per_source.items():
        assert indexes == list(range(len(indexes))), source


def test_discharge_text_is_never_indexed() -> None:
    chunks = ingest.split_documents(ingest.load_documents(config.KB_DIR))
    assert all("discharge_text" not in chunk.metadata for chunk in chunks)
    assert all(chunk.metadata["source"].endswith(".md") for chunk in chunks)


def test_build_embeddings_uses_config_embedding_model(monkeypatch) -> None:
    captured: dict = {}

    class Recorder:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(ingest, "GoogleGenerativeAIEmbeddings", Recorder)
    ingest.build_embeddings()
    assert captured == {"model": config.EMBED_MODEL}


def test_ingest_requires_a_google_api_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    # Keep a real .env on disk from re-supplying a key inside ingest().
    monkeypatch.setattr(ingest, "load_dotenv", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        ingest.ingest()


def test_collection_is_configured_for_cosine(store) -> None:
    vectorstore, _ = store
    configuration = vectorstore._collection.configuration

    assert configuration["hnsw"]["space"] == "cosine"
    ingest.assert_cosine_space(vectorstore)


def test_exact_chunk_text_ranks_first_with_relevance_near_one(store) -> None:
    vectorstore, chunks = store
    target = chunks[2]

    results = retriever.retrieve_from(
        vectorstore, target.page_content, top_k=config.TOP_K
    )

    assert results
    assert results[0].chunk_id == target.metadata["chunk_id"]
    assert results[0].text == target.page_content
    assert results[0].relevance >= 0.999
    relevances = [result.relevance for result in results]
    assert relevances == sorted(relevances, reverse=True)
    assert all(0.0 <= relevance <= 1.0 for relevance in relevances)


def test_retrieve_rejects_blank_query(store) -> None:
    vectorstore, _ = store
    with pytest.raises(ValueError):
        retriever.retrieve_from(vectorstore, "   ")


def test_relevance_is_clamped_from_cosine_distance() -> None:
    assert retriever.distance_to_relevance(0.0) == 1.0
    assert retriever.distance_to_relevance(0.25) == pytest.approx(0.75)
    assert retriever.distance_to_relevance(-0.2) == 1.0
    assert retriever.distance_to_relevance(1.7) == 0.0
