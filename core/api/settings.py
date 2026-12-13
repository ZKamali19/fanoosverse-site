"""
Settings of the chat API (core/api), read from environment variables.

Nothing is hardcoded: the RAG address, the key, timeouts and limits all come
from the environment (or from /core/.env when python-dotenv is installed).

Variables (all optional; defaults are suitable for local development):
    API_RAG_MODE            "mock" (built-in fake RAG) or "http" (real RAG service)
    API_RAG_BASE_URL        Base URL of the RAG service, e.g. http://127.0.0.1:9000
    API_RAG_ENDPOINT        Path of the RAG answer endpoint (default /answer)
    API_RAG_API_KEY         Optional bearer token for the RAG service
    API_RAG_TIMEOUT         Seconds to wait for the RAG service (default 60)
    API_DB_PATH             SQLite file for sessions and history
    API_HISTORY_TURNS       How many previous messages are sent to RAG (default 6)
    API_MAX_MESSAGE_CHARS   Longest accepted user message (default 2000)
    API_SESSION_TTL_DAYS    Sessions older than this are deleted at startup (default 7)
    API_CORS_ORIGINS        Comma-separated allowed origins (empty = none)
    API_FRONTEND_DIR        Folder served at "/" (default: <repo>/frontend)
    API_MOCK_ADS_PATH       Optional .jsonl of ads used by the mock RAG
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env",
                override=False)
except ImportError:  # python-dotenv is optional
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]


def _get(name, default=""):
    value = (os.getenv("API_" + name) or "").strip()
    return value if value else default


@dataclass(frozen=True)
class Settings:
    db_path: str = "chat_sessions.sqlite3"
    rag_mode: str = "mock"
    rag_base_url: str = ""
    rag_endpoint: str = "/answer"
    rag_api_key: str = field(default="", repr=False)  # never printed
    rag_timeout: float = 60.0
    history_turns: int = 6
    max_message_chars: int = 2000
    session_ttl_days: int = 7
    cors_origins: tuple = ()
    frontend_dir: str = str(REPO_ROOT / "frontend")
    mock_ads_path: str = ""

    @classmethod
    def from_env(cls):
        origins = tuple(o.strip() for o in _get("CORS_ORIGINS").split(",")
                        if o.strip())
        return cls(
            db_path=_get("DB_PATH", "chat_sessions.sqlite3"),
            rag_mode=_get("RAG_MODE", "mock").lower(),
            rag_base_url=_get("RAG_BASE_URL").rstrip("/"),
            rag_endpoint=_get("RAG_ENDPOINT", "/answer"),
            rag_api_key=_get("RAG_API_KEY"),
            rag_timeout=float(_get("RAG_TIMEOUT", "60")),
            history_turns=int(_get("HISTORY_TURNS", "6")),
            max_message_chars=int(_get("MAX_MESSAGE_CHARS", "2000")),
            session_ttl_days=int(_get("SESSION_TTL_DAYS", "7")),
            cors_origins=origins,
            frontend_dir=_get("FRONTEND_DIR", str(REPO_ROOT / "frontend")),
            mock_ads_path=_get("MOCK_ADS_PATH"),
        )
