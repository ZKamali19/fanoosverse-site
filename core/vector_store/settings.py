"""Settings and secret loading for the vector_store module.

Secrets are read with strict precedence:

    real environment variable  >  pass.env file  >  built-in default

An existing ``os.environ`` value is NEVER overwritten by ``pass.env``. This
matches the behaviour the rest of the project expects and avoids accidentally
masking real production config with a stale local file.

The ``pass.env`` file is the same convention used by
``sandbox/data_engineering/ManiYahyazadeh_SupabaseLoader``: a libpq connection
string in ``DATABASE_URL``. Its location is configurable via ``PASS_ENV_FILE``
and defaults to ``pass.env`` at the repository root (already in ``.gitignore``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from dotenv import dotenv_values
except ImportError:  # pragma: no cover - dotenv is a declared dependency
    dotenv_values = None  # type: ignore[assignment]


_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_PASS_ENV = _REPO_ROOT / "pass.env"


def _load_pass_env(path: Path) -> dict[str, str]:
    """Load the pass.env file as a dict without touching os.environ."""
    if dotenv_values is None or not path.is_file():
        return {}
    # dotenv_values reads the file but does NOT mutate os.environ.
    loaded = dotenv_values(path)
    return {k: v for k, v in loaded.items() if v is not None and v != ""}


def _resolve(name: str, pass_env: dict[str, str], default: str | None = None) -> str | None:
    """Precedence: real env > pass.env > default."""
    real = os.environ.get(name)
    if real is not None and real != "":
        return real
    if name in pass_env:
        return pass_env[name]
    return default


def _resolve_int(name: str, pass_env: dict[str, str], default: int) -> int:
    raw = _resolve(name, pass_env)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got: {raw!r}")


def _resolve_bool(name: str, pass_env: dict[str, str], default: bool) -> bool:
    raw = _resolve(name, pass_env)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_float(name: str, pass_env: dict[str, str], default: float) -> float:
    raw = _resolve(name, pass_env)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a float, got: {raw!r}")


@dataclass(frozen=True)
class VectorStoreSettings:
    """All runtime configuration for the vector_store module.

    Fields are grouped logically but kept flat for simple env-driven loading.
    Every value is overridable through an environment variable so the same code
    runs on laptop and server with no source changes.
    """

    # --- environment identity ---
    env: str = "development"  # development | testing | production

    # --- Postgres / Supabase ---
    database_url: str | None = None
    postgres_dsn: str | None = None
    pg_pool_min: int = 1
    pg_pool_max: int = 4
    pg_connect_timeout: int = 20
    pg_query_timeout: int = 30

    # --- Qdrant ---
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "jobs"
    qdrant_timeout: int = 60
    # Dense vectors are stored on disk by default (server has only 60GB / 4GB RAM).
    dense_on_disk: bool = True
    embedding_dimension: int = 4096

    # --- Embedding service (reuses core/embedding) ---
    embedding_api_key: str | None = None

    # --- Sync behaviour ---
    batch_size: int = 32
    # The server has 2 cores; running multiple heavy syncs at once is harmful.
    max_concurrent_jobs: int = 1
    # Embedding client rate limit safety: minimum seconds between embedding calls.
    embedding_min_interval: float = 1.0
    retry_max_attempts: int = 5
    retry_backoff_base: float = 2.0
    retry_backoff_max: float = 60.0

    # --- State / checkpointing ---
    state_dir: str = str(_REPO_ROOT / ".vs_state")

    # --- Admin API ---
    admin_api_token: str | None = None
    # Per-token request budget for sensitive endpoints; 0 disables rate limiting.
    admin_rate_limit_per_minute: int = 60

    # --- Logging ---
    log_level: str = "INFO"
    log_dir: str = str(_REPO_ROOT / "logs" / "vector_store")

    # --- Misc ---
    pass_env_path: str = str(_DEFAULT_PASS_ENV)
    # When True, Qdrant points keep a full payload (matches current Hit.payload contract).
    # When False, a minimal payload is stored and details are fetched from Postgres on demand.
    # Default True: do NOT break the existing retrieval contract.
    minimal_payload: bool = False

    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def pg_dsn(self) -> str | None:
        """Effective Postgres DSN: DATABASE_URL wins, POSTGRES_DSN is fallback."""
        return self.database_url or self.postgres_dsn

    @property
    def is_production(self) -> bool:
        return self.env == "production"

    def validate(self) -> list[str]:
        """Return a list of human-readable problems; empty list means OK."""
        problems: list[str] = []
        if self.is_production:
            if not self.qdrant_url:
                problems.append(
                    "QDRANT_URL is required in production; refusing to silently "
                    "fall back to a local in-memory Qdrant."
                )
            if not self.qdrant_api_key:
                problems.append(
                    "QDRANT_API_KEY is required in production (Qdrant must be protected)."
                )
            if not self.admin_api_token:
                problems.append(
                    "ADMIN_API_TOKEN is required in production; admin endpoints "
                    "would otherwise be disabled."
                )
        if self.batch_size < 1:
            problems.append("VS_BATCH_SIZE must be at least 1.")
        if self.pg_pool_max < 1:
            problems.append("VS_PG_POOL_MAX must be at least 1.")
        return problems


def load_settings(pass_env: Path | str | None = None) -> VectorStoreSettings:
    """Build VectorStoreSettings from environment + pass.env + defaults.

    ``pass_env`` overrides the default ``pass.env`` path (useful for tests).
    """
    pass_env_path = Path(pass_env) if pass_env else _DEFAULT_PASS_ENV
    if pass_env_path.is_file():
        loaded = _load_pass_env(pass_env_path)
    else:
        loaded = {}

    # Re-resolve pass_env_path itself from env so PASS_ENV_FILE works.
    override_path = _resolve("PASS_ENV_FILE", loaded)
    if override_path and Path(override_path).is_file() and Path(override_path) != pass_env_path:
        loaded = {**loaded, **_load_pass_env(Path(override_path))}
        pass_env_path = Path(override_path)

    settings = VectorStoreSettings(
        env=_resolve("VS_ENV", loaded, "development") or "development",
        database_url=_resolve("DATABASE_URL", loaded),
        postgres_dsn=_resolve("POSTGRES_DSN", loaded),
        pg_pool_min=_resolve_int("VS_PG_POOL_MIN", loaded, 1),
        pg_pool_max=_resolve_int("VS_PG_POOL_MAX", loaded, 4),
        pg_connect_timeout=_resolve_int("VS_PG_CONNECT_TIMEOUT", loaded, 20),
        pg_query_timeout=_resolve_int("VS_PG_QUERY_TIMEOUT", loaded, 30),
        qdrant_url=_resolve("QDRANT_URL", loaded),
        qdrant_api_key=_resolve("QDRANT_API_KEY", loaded),
        qdrant_collection=_resolve("QDRANT_COLLECTION", loaded, "jobs") or "jobs",
        qdrant_timeout=_resolve_int("VS_QDRANT_TIMEOUT", loaded, 60),
        dense_on_disk=_resolve_bool("VS_DENSE_ON_DISK", loaded, True),
        embedding_dimension=_resolve_int("EMBEDDING_API_DIMENSION", loaded, 4096),
        embedding_api_key=_resolve("EMBEDDING_API_KEY", loaded),
        batch_size=_resolve_int("VS_BATCH_SIZE", loaded, 32),
        max_concurrent_jobs=_resolve_int("VS_MAX_CONCURRENT_JOBS", loaded, 1),
        embedding_min_interval=_resolve_float("VS_EMBEDDING_MIN_INTERVAL", loaded, 1.0),
        retry_max_attempts=_resolve_int("VS_RETRY_MAX_ATTEMPTS", loaded, 5),
        retry_backoff_base=_resolve_float("VS_RETRY_BACKOFF_BASE", loaded, 2.0),
        retry_backoff_max=_resolve_float("VS_RETRY_BACKOFF_MAX", loaded, 60.0),
        state_dir=_resolve("VS_STATE_DIR", loaded, str(_REPO_ROOT / ".vs_state")) or str(_REPO_ROOT / ".vs_state"),
        admin_api_token=_resolve("ADMIN_API_TOKEN", loaded),
        admin_rate_limit_per_minute=_resolve_int("VS_ADMIN_RATE_LIMIT", loaded, 60),
        log_level=_resolve("VS_LOG_LEVEL", loaded, "INFO") or "INFO",
        log_dir=_resolve("VS_LOG_DIR", loaded, str(_REPO_ROOT / "logs" / "vector_store")) or str(_REPO_ROOT / "logs" / "vector_store"),
        pass_env_path=str(pass_env_path),
        minimal_payload=_resolve_bool("VS_MINIMAL_PAYLOAD", loaded, False),
    )
    return settings
