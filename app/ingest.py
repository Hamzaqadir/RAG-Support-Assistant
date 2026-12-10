"""Ingestion pipeline: PDF -> overlapping chunks -> embeddings -> Qdrant.

Usage:
    python -m app.ingest data/sample_handbook.pdf
"""
import argparse

from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config


def ingest(pdf_path: str) -> int:
    # 1. Load: one Document per PDF page (metadata keeps source file + page)
    pages = PyPDFLoader(pdf_path).load()

    # 2. Split into overlapping chunks so answers aren't cut at chunk borders
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(pages)

    # 3. Embed with nomic-embed-text and store in Qdrant (collection is rebuilt)
    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)
    QdrantVectorStore.from_documents(
        chunks,
        embeddings,
        **config.qdrant_kwargs(),
        collection_name=config.COLLECTION,
        force_recreate=True,
    )
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a handbook PDF into Qdrant")
    parser.add_argument("pdf", help="path to the PDF file")
    args = parser.parse_args()
    n = ingest(args.pdf)
    print(f"Ingested {n} chunks from {args.pdf} into '{config.COLLECTION}'")
