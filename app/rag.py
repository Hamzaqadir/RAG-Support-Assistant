"""Retrieval + generation. Answers ONLY from the handbook, or declines."""
import os
from functools import lru_cache

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

from app import config

DECLINE = "I'm sorry, the handbook doesn't cover that question."

PROMPT = """You are a helpful assistant that answers questions about a document.
{decline}

Context:
{context}

Question: {question}

Answer:"""


@lru_cache(maxsize=1)
def _store() -> QdrantVectorStore:
    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)
    return QdrantVectorStore.from_existing_collection(
        embedding=embeddings, **config.qdrant_kwargs(), collection_name=config.COLLECTION
    )


@lru_cache(maxsize=1)
def _llm() -> ChatOllama:
    return ChatOllama(model=config.LLM_MODEL, base_url=config.OLLAMA_URL, temperature=0)


def answer(question: str) -> dict:
    # Top-k similarity search; Qdrant cosine score: higher = more similar
    results = _store().similarity_search_with_score(question, k=config.TOP_K)
    relevant = [(doc, score) for doc, score in results if score >= config.MIN_SCORE]

    # Nothing relevant enough -> decline without calling the LLM
    if not relevant:
        return {"answer": DECLINE, "grounded": False, "sources": []}

    context = "\n\n".join(doc.page_content for doc, _ in relevant)
    prompt = PROMPT.format(decline=DECLINE, context=context, question=question)
    reply = _llm().invoke(prompt).content.strip()

    sources = [
        {
            "file": os.path.basename(doc.metadata.get("source", "unknown")),
            "page": int(doc.metadata.get("page", 0)) + 1,  # PyPDF pages are 0-based
            "score": round(float(score), 3),
        }
        for doc, score in relevant
    ]
    return {"answer": reply, "grounded": True, "sources": sources}
