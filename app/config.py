import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "handbook")

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma3:1b")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))

# Minimum cosine similarity for a chunk to count as relevant.
# If no chunk reaches it, the assistant declines instead of guessing.
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.5"))
# Set to a folder name to run Qdrant locally without Docker
QDRANT_PATH = os.getenv("QDRANT_PATH", "")


def qdrant_kwargs():
    return {"path": QDRANT_PATH} if QDRANT_PATH else {"url": QDRANT_URL}