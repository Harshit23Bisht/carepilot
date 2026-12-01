"""Build the CarePilot Chroma knowledge base from markdown fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
COSINE_SPACE = "cosine"


def load_documents(kb_dir: Path = config.KB_DIR) -> list[Document]:
    """Load every markdown file in ``kb_dir`` as one document per file."""
    paths = sorted(kb_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"no markdown files found in {kb_dir}")
    return [
        Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": path.name},
        )
        for path in paths
    ]


def chunk_id(source: str, index: int) -> str:
    """Deterministic chunk identifier; stable across re-ingestion."""
    return f"{source}::chunk_{index}"


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents and stamp per-source chunk ids and indexes."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    counters: dict[str, int] = {}
    for chunk in chunks:
        source = str(chunk.metadata["source"])
        index = counters.get(source, 0)
        counters[source] = index + 1
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = chunk_id(source, index)
    return chunks


def build_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Create the embedding client from config (Gemini embedding model)."""
    return GoogleGenerativeAIEmbeddings(model=config.EMBED_MODEL)


def cosine_configuration() -> dict:
    """Collection configuration fixing the index space to cosine distance."""
    return {"hnsw": {"space": COSINE_SPACE}}


def assert_cosine_space(vectorstore: Chroma) -> None:
    """Fail loudly if the collection is not configured for cosine distance."""
    configuration = vectorstore._collection.configuration or {}
    space = (configuration.get("hnsw") or {}).get("space")
    if space != COSINE_SPACE:
        raise AssertionError(
            f"collection {vectorstore._collection.name!r} uses space {space!r}, "
            f"expected {COSINE_SPACE!r}"
        )


def build_vectorstore(
    embeddings: Embeddings,
    persist_directory: Path = config.CHROMA_DIR,
    collection_name: str = config.CHROMA_COLLECTION_NAME,
    client: chromadb.ClientAPI | None = None,
) -> Chroma:
    """Open (or create) the cosine-configured Chroma collection."""
    owns_client = client is None
    if client is None:
        persist_directory.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(persist_directory))
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        client=client,
        collection_configuration=cosine_configuration(),
    )
    try:
        assert_cosine_space(vectorstore)
    except AssertionError:
        if owns_client:
            client.close()
        raise
    return vectorstore


def reset_collection(
    client: chromadb.ClientAPI, collection_name: str = config.CHROMA_COLLECTION_NAME
) -> None:
    """Drop any previous collection so re-ingestion cannot leave stale chunks."""
    try:
        client.delete_collection(collection_name)
    except Exception:  # collection absent or never created
        pass


def ingest(
    kb_dir: Path = config.KB_DIR,
    persist_directory: Path = config.CHROMA_DIR,
    collection_name: str = config.CHROMA_COLLECTION_NAME,
) -> int:
    """Chunk, embed and persist the KB; returns the number of indexed chunks."""
    load_dotenv(config.BASE_DIR / ".env")
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise RuntimeError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is required to embed the "
            "knowledge base; set it in .env"
        )

    chunks = split_documents(load_documents(kb_dir))
    ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise AssertionError("chunk ids must be unique")
    if any("discharge" in chunk.metadata["source"].lower() for chunk in chunks):
        raise AssertionError("patient discharge text must never be indexed")

    embeddings = build_embeddings()
    client = chromadb.PersistentClient(path=str(persist_directory))
    try:
        reset_collection(client, collection_name)
        vectorstore = build_vectorstore(
            embeddings,
            persist_directory=persist_directory,
            collection_name=collection_name,
            client=client,
        )
        vectorstore.add_documents(chunks, ids=ids)
    finally:
        client.close()
    return len(chunks)


def main() -> None:
    count = ingest()
    print(f"indexed {count} chunks into {config.CHROMA_COLLECTION_NAME}")


if __name__ == "__main__":
    main()
