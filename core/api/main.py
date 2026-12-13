"""
Chat API for the Fanoos RAG pipeline (core/api).

Endpoints (all under /api):
    GET    /api/health                      liveness check
    POST   /api/sessions                    create an empty session
    GET    /api/sessions/{id}/messages      conversation history
    DELETE /api/sessions/{id}               delete a session
    POST   /api/chat                        send a question, get answer + sources

Errors always have the same shape: {"error": {"code": str, "message": str}}.
If the frontend folder exists, it is also served at "/" so the whole MVP can
run with a single command; in production Nginx serves it instead.

Run from the repository root (asgi.py builds the app from the environment):
    uvicorn core.api.asgi:app --port 8000
"""

import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, Field, field_validator

from .db import ChatStore
from .rag_client import RagError, build_rag_client
from .settings import Settings


class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None

    @field_validator("message")
    @classmethod
    def not_blank(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class Source(BaseModel):
    id: Any = ""
    title: str = ""
    organization: str = ""
    location: str = ""
    snippet: str = ""
    score: float | None = None


class ChatResponse(BaseModel):
    session_id: str
    message_id: int
    answer: str
    sources: list[Source]
    latency_ms: float


RAG_ERRORS = {
    "timeout": (504, "rag_timeout", "The RAG service took too long to answer."),
    "unavailable": (502, "rag_unavailable", "The RAG service is not available."),
    "bad_response": (502, "rag_bad_response",
                     "The RAG service returned an invalid response."),
}


def create_app(settings=None, rag=None, store=None):
    settings = settings or Settings.from_env()
    rag = rag or build_rag_client(settings)
    store = store or ChatStore(settings.db_path)
    store.purge_older_than(settings.session_ttl_days)

    app = FastAPI(title="Fanoos Chat API", docs_url="/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware,
                           allow_origins=list(settings.cors_origins),
                           allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["Content-Type"])

    @app.exception_handler(ApiError)
    async def api_error_handler(request: Request, error: ApiError):
        return JSONResponse(status_code=error.status, content={
            "error": {"code": error.code, "message": error.message}})

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, error: RequestValidationError):
        return JSONResponse(status_code=422, content={"error": {
            "code": "invalid_request",
            "message": "The request body is invalid."}})

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, error: StarletteHTTPException):
        code = "not_found" if error.status_code == 404 else "http_error"
        return JSONResponse(status_code=error.status_code, content={"error": {
            "code": code, "message": str(error.detail)}})

    @app.exception_handler(Exception)
    async def unexpected_handler(request: Request, error: Exception):
        return JSONResponse(status_code=500, content={"error": {
            "code": "internal_error", "message": "Unexpected server error."}})

    @app.get("/api/health")
    def health():
        return {"status": "ok", "rag_mode": settings.rag_mode}

    @app.post("/api/sessions")
    def create_session():
        return {"session_id": store.create_session()}

    @app.get("/api/sessions/{session_id}/messages")
    def get_messages(session_id: str):
        if not store.session_exists(session_id):
            raise ApiError(404, "session_not_found", "Session not found.")
        return {"session_id": session_id,
                "messages": store.get_messages(session_id)}

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str):
        if not store.delete_session(session_id):
            raise ApiError(404, "session_not_found", "Session not found.")
        return {"deleted": True}

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        if len(request.message) > settings.max_message_chars:
            raise ApiError(422, "message_too_long",
                           f"The message is longer than "
                           f"{settings.max_message_chars} characters.")
        started = time.perf_counter()
        session_id = request.session_id
        if session_id is None:
            session_id = store.create_session()
        elif not store.session_exists(session_id):
            raise ApiError(404, "session_not_found", "Session not found.")

        history = [{"role": m["role"], "content": m["content"]}
                   for m in store.get_messages(session_id,
                                               limit=settings.history_turns)]
        try:
            result = rag.answer(request.message, history, session_id)
        except RagError as err:
            status, code, message = RAG_ERRORS.get(
                err.kind, RAG_ERRORS["unavailable"])
            raise ApiError(status, code, message) from err

        message_id = store.add_exchange(session_id, request.message,
                                        result.answer, result.sources)
        return ChatResponse(
            session_id=session_id, message_id=message_id,
            answer=result.answer,
            sources=[Source(**item) for item in result.sources],
            latency_ms=round((time.perf_counter() - started) * 1000, 1))

    frontend = Path(settings.frontend_dir)
    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend), html=True),
                  name="frontend")
    return app
