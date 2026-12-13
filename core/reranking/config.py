"""
Configuration for the reranking module (core/reranking).

All settings come from environment variables (loaded from /core/.env), so
nothing is hardcoded. The API key and base URL are inherited from the
EXTRACTOR profile only when the base URL is the same, which prevents
sending a key to the wrong provider (same rule as llm_config.py).

The module is optional: RERANKER_ENABLED defaults to false, so merging it does
not change the Retrieval pipeline until someone turns it on.

Variables (all optional except the key and model name):
    RERANKER_ENABLED, RERANKER_API_KEY, RERANKER_BASE_URL, RERANKER_MODEL,
    RERANKER_ENDPOINT_PATH, RERANKER_TIMEOUT, RERANKER_MAX_RETRIES,
    RERANKER_BACKOFF_SECONDS, RERANKER_TOP_N_INPUT, RERANKER_TOP_N_OUTPUT,
    RERANKER_TEXT_FIELDS
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    CORE_DIR = Path(__file__).resolve().parent.parent
    load_dotenv(dotenv_path=CORE_DIR / ".env", override=False)
except ImportError:  # python-dotenv is optional for tests
    pass

# Structured fields first, long free text last: if the document is cut at the
# character limit, the free text is what gets shortened.
DEFAULT_TEXT_FIELDS = (
    "role_normalized",
    "seniority",
    "domain",
    "work_mode",
    "location",
    "skills_required",
    "skills_preferred",
    "tools",
    "text",
)


def _get(name: str, default: str = "") -> str:
    value = (os.getenv(f"RERANKER_{name}") or "").strip()
    return value if value else default


@dataclass(frozen=True)
class RerankerConfig:
    """Settings of the reranker, built once from the environment."""

    api_key: str = field(repr=False)  # never printed in logs
    base_url: str
    model: str
    endpoint_path: str = "/rerank"
    timeout: float = 30.0
    max_retries: int = 3
    backoff_seconds: float = 1.0
    top_n_input: int = 50
    top_n_output: int = 5
    text_fields: tuple[str, ...] = DEFAULT_TEXT_FIELDS
    enabled: bool = False  # off by default: the module is an optional component

    @classmethod
    def from_env(cls) -> "RerankerConfig":
        shared_url = (os.getenv("EXTRACTOR_BASE_URL") or "").strip().strip('"')
        shared_key = (os.getenv("EXTRACTOR_API_KEY") or "").strip().strip('"')

        base_url = _get("BASE_URL", shared_url).strip('"')
        inherited_key = shared_key if base_url == shared_url else ""
        fields = _get("TEXT_FIELDS", "")
        parsed_fields = tuple(f.strip() for f in fields.split(",") if f.strip())

        return cls(
            api_key=_get("API_KEY", inherited_key).strip('"'),
            base_url=base_url.rstrip("/"),
            model=_get("MODEL"),
            endpoint_path=_get("ENDPOINT_PATH", "/rerank"),
            timeout=float(_get("TIMEOUT", "30")),
            max_retries=int(_get("MAX_RETRIES", "3")),
            backoff_seconds=float(_get("BACKOFF_SECONDS", "1")),
            top_n_input=int(_get("TOP_N_INPUT", "50")),
            top_n_output=int(_get("TOP_N_OUTPUT", "5")),
            text_fields=parsed_fields or DEFAULT_TEXT_FIELDS,
            enabled=_get("ENABLED", "false").lower() in ("1", "true", "yes", "on"),
        )

    def missing(self) -> list[str]:
        """Names of required settings that are empty."""
        problems = []
        if not self.api_key:
            problems.append("RERANKER_API_KEY")
        if not self.base_url:
            problems.append("RERANKER_BASE_URL")
        if not self.model:
            problems.append("RERANKER_MODEL")
        return problems
