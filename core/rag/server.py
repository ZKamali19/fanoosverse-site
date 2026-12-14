"""
Module: server.py
Description: HTTP service (POST /answer) called by the chat API in core/api; maps results to the chat format and HTTP errors.
"""
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from core.rag.pipeline import answer_question
from core.rag.schemas import ErrorCode, HistoryItem, RAGRequest, RAGStatus

app = FastAPI(title="Fanoos RAG service")

# the chat API reads failures from the HTTP status code
ERROR_STATUS = {
    ErrorCode.LLM_TIMEOUT: 504,
    ErrorCode.RETRIEVAL_FAILED: 502,
    ErrorCode.LLM_UNAVAILABLE: 502,
    ErrorCode.LLM_BAD_RESPONSE: 502,
    ErrorCode.CONTEXT_TOO_LARGE: 502,
    ErrorCode.INTERNAL: 500,
}


class AnswerBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query: str
    session_id: str | None = None
    history: list[HistoryItem] = Field(default_factory=list)
    top_k: int = 5


def error_response(status_code, code, message):
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


@app.get("/health")
def health():
    return {"status": "ok"}


# a normal "def" route: FastAPI runs it in a thread, so a slow LLM call does not block others
@app.post("/answer")
def answer(body: AnswerBody):
    try:
        request = RAGRequest(**body.model_dump())
    except ValueError as e:
        return error_response(422, "invalid_request", str(e))

    result = answer_question(request)

    if result.status == RAGStatus.ERROR:
        code = result.error.code
        return error_response(ERROR_STATUS.get(code, 500), code.value, result.error.message)

    sources = [
        {
            "id": s.document_id,
            "title": s.role_title or "",
            "organization": s.organization or "",
            "location": s.location or "",
            "snippet": s.snippet or "",
            "score": s.score,
            "url": s.url,
        }
        for s in result.sources
    ]
    return {"answer": result.answer, "status": result.status.value, "sources": sources}
