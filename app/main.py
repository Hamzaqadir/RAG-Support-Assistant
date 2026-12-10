from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import rag

app = FastAPI(title="RAG Support Assistant", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["What is the return policy?"])


class Source(BaseModel):
    file: str
    page: int
    score: float


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    sources: list[Source]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        return rag.answer(req.question)
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Backend unavailable (is Ollama/Qdrant running and the PDF ingested?): {e}",
        )
