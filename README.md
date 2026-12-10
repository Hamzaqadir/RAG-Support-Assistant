# RAG Support Assistant

A customer-support assistant that answers questions **only from a shop handbook PDF**.
Built with FastAPI, LangChain, Ollama and Qdrant. Every answer comes with its sources
(file, page number, relevance score), and questions the handbook doesn't cover are declined.

## How it works

```
PDF -> overlapping chunks -> nomic-embed-text embeddings -> Qdrant
Question -> embed -> top-k similarity search -> relevance threshold -> LLM (Ollama) -> answer + sources
```

- **Ingestion:** `PyPDFLoader` loads the PDF, `RecursiveCharacterTextSplitter` creates overlapping chunks, `nomic-embed-text` (via Ollama) embeds them, and they are stored in Qdrant.
- **Retrieval:** the question is embedded and the top-k most similar chunks are fetched.
- **Grounding:** chunks below a similarity threshold are discarded. If nothing is relevant, the API declines without calling the LLM.
- **Generation:** a local Ollama model answers using only the retrieved context.

## Setup

Requirements: Python 3.10+, [Ollama](https://ollama.com), [Docker Desktop](https://www.docker.com/products/docker-desktop/)

```bash
git clone https://github.com/Hamzaqadir/RAG-Support-Assistant.git
cd RAG-Support-Assistant
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull gemma3:1b

docker compose up -d            # starts Qdrant on :6333
python -m app.ingest data/sample_handbook.pdf
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs to try the API.

### Running without Docker
Qdrant can also store data in a local folder:
```powershell
$env:QDRANT_PATH = "qdrant_data"
python -m app.ingest data/sample_handbook.pdf
uvicorn app.main:app
```

## API

`POST /ask`

```json
{ "question": "What is the return policy?" }
```

Response:

```json
{
  "answer": "Items can be returned within 14 days of purchase...",
  "grounded": true,
  "sources": [{ "file": "sample_handbook.pdf", "page": 2, "score": 0.74 }]
}
```

A question outside the handbook returns `"grounded": false` and an empty `sources` list.

`GET /health` returns `{"status": "ok"}`.

## Configuration

Environment variables (defaults in `app/config.py`): `LLM_MODEL`, `EMBED_MODEL`, `CHUNK_SIZE`,
`CHUNK_OVERLAP`, `TOP_K`, `MIN_SCORE`, `QDRANT_URL`, `OLLAMA_URL`.

## Tech stack

Python, FastAPI, LangChain, Ollama, Qdrant, Docker
