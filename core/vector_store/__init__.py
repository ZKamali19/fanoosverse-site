"""Vector Store management and sync layer for Fanoos.

Coordinates the flow of job-ad data from Supabase PostgreSQL into the Qdrant
collection used by ``core/retrieval``. Reuses ``core/embedding`` and
``core/retrieval`` without duplicating them. See ``README.md`` for the
architecture diagram and deployment notes.

Lean layout (each file has one clear job):
- settings.py      — env + pass.env loading, production validation
- contracts.py     — dataclasses, enums, and the retry helper
- postgres_repo.py — read-only Supabase access (schema verify + mapping + repo)
- qdrant_repo.py   — collection verify/create + point operations
- embedding_adapter.py — reuses core/embedding + builds points (incl. sparse)
- sync_state.py    — atomic JSON checkpoint + job history + avgdl
- manager.py       — the orchestrator (full/incremental/reconcile/retry/rebuild)
- admin.py         — /api/admin/* router + logging + live dashboard
"""
from .contracts import (
    BatchResult, ChangeKind, JobStatus, JobSummary, PointRecord,
    SyncJob, SyncMode, SyncPreview,
)
from .settings import VectorStoreSettings, load_settings

__all__ = [
    "BatchResult", "ChangeKind", "JobStatus", "JobSummary", "PointRecord",
    "SyncJob", "SyncMode", "SyncPreview", "VectorStoreSettings", "load_settings",
]
