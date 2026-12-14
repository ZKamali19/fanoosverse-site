"""Data contracts shared across the vector_store module.

These are plain dataclasses (not Pydantic models) because they are internal to
the module. The retrieval-facing contract (``SearchRequest``, ``Hit``, ...) lives
in ``core/retrieval/contract.py`` and is intentionally NOT redefined here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class SyncMode(str, Enum):
    FULL = "full"
    INCREMENTAL = "incremental"
    RECONCILE = "reconcile"


class ChangeKind(str, Enum):
    NEW = "new"
    RE_EMBED = "re_embed"          # embedding text changed -> vectors must be recomputed
    PAYLOAD_ONLY = "payload_only"  # only non-embedding fields changed -> set_payload
    UNCHANGED = "unchanged"
    DELETE = "delete"


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class JobAdRow:
    """A standardized job-ad row read from Supabase.

    Fields are the union of what the retrieval filter/payload contract needs and
    what ``build_embedding_hash`` consumes. ``is_expired`` and ``updated_at`` are
    included because they drive sync and deletion policy even though the legacy
    ``build_vdb_payload`` omitted them.
    """

    document_id: str
    collector: str
    source_type: str
    organization: str | None
    role_title: str
    role_normalized: str
    domain: str
    seniority: list[str]
    skills_required: list[str]
    skills_preferred: list[str]
    ai_skills: list[str]
    tools: list[str]
    soft_skills: list[str]
    employment_type: list[str] | None
    work_mode: list[str]
    location: str | None
    experience_years_min: int | None
    language: list[str]
    salary_min: int | None
    salary_max: int | None
    salary_currency: str | None
    benefits: list[str]
    education: list[str]
    education_degree: list[str]
    education_field: list[str]
    military_service_requirement: list[str]
    gender_requirement: list[str]
    age_min: int | None
    age_max: int | None
    company_size_min: int | None
    company_size_max: int | None
    industry: str | None
    compensation_type: str | None
    internship_duration_months: int | None
    source_date: str | None      # ISO date string
    collected_at: str            # ISO date string
    text: str
    content_hash: str
    version: str
    # Sync-relevant fields NOT in the legacy build_vdb_payload:
    is_expired: bool
    source_url: str | None
    updated_at: str              # ISO timestamp string

    def as_payload(self) -> dict[str, Any]:
        """Build the Qdrant payload dict.

        Field names exactly match the retrieval contract (``filters.py`` and
        ``create_payload_indexes`` reference them by literal string):
        ``location, domain, seniority, work_mode, employment_type, salary_min,
        experience_years_min, collected_at, is_expired``. This is a superset of
        ``core/central_database_pipeline.build_vdb_payload`` that additionally
        carries ``is_expired`` and ``source_url`` so the sync layer can update
        them without re-embedding. Adding extra fields does NOT break
        ``Hit.payload`` (a plain dict) nor the filter contract.
        """
        d = asdict(self)
        return d


@dataclass
class PointRecord:
    """An intermediate point ready to be written to Qdrant."""

    point_id: str
    document_id: str
    embedding_hash: str
    structured_vector: list[float]
    text_vector: list[float]
    payload: dict[str, Any]


@dataclass
class BatchResult:
    batch_index: int
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    failed_document_ids: list[str] = field(default_factory=list)
    changes: dict[str, int] = field(default_factory=dict)  # ChangeKind -> count
    took_ms: float = 0.0
    error: str | None = None
    # Last processed (updated_at, document_id) — used as the resume cursor.
    last_cursor: tuple[str, str] | None = None


@dataclass
class SyncJob:
    job_id: str
    mode: SyncMode
    status: JobStatus
    started_at: str
    finished_at: str | None = None
    total: int = 0
    new: int = 0
    re_embedded: int = 0
    payload_updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    failed: int = 0
    failed_document_ids: list[str] = field(default_factory=list)
    checkpoint: tuple[str, str] | None = None  # (updated_at, document_id)
    error: str | None = None
    batches: list[BatchResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "job_id": self.job_id,
            "mode": self.mode.value,
            "status": self.status.value,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "total": self.total,
            "new": self.new,
            "re_embedded": self.re_embedded,
            "payload_updated": self.payload_updated,
            "unchanged": self.unchanged,
            "deleted": self.deleted,
            "failed": self.failed,
            "failed_document_ids": self.failed_document_ids,
            "checkpoint": list(self.checkpoint) if self.checkpoint else None,
            "error": self.error,
            "batches": [
                {
                    "batch_index": b.batch_index,
                    "processed": b.processed,
                    "succeeded": b.succeeded,
                    "failed": b.failed,
                    "failed_document_ids": b.failed_document_ids,
                    "changes": b.changes,
                    "took_ms": b.took_ms,
                    "error": b.error,
                    "last_cursor": list(b.last_cursor) if b.last_cursor else None,
                }
                for b in self.batches
            ],
        }
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SyncJob":
        checkpoint = d.get("checkpoint")
        return cls(
            job_id=d["job_id"],
            mode=SyncMode(d["mode"]),
            status=JobStatus(d["status"]),
            started_at=d["started_at"],
            finished_at=d.get("finished_at"),
            total=d.get("total", 0),
            new=d.get("new", 0),
            re_embedded=d.get("re_embedded", 0),
            payload_updated=d.get("payload_updated", 0),
            unchanged=d.get("unchanged", 0),
            deleted=d.get("deleted", 0),
            failed=d.get("failed", 0),
            failed_document_ids=d.get("failed_document_ids", []),
            checkpoint=tuple(checkpoint) if checkpoint else None,
            error=d.get("error"),
            batches=[
                BatchResult(
                    batch_index=b["batch_index"],
                    processed=b.get("processed", 0),
                    succeeded=b.get("succeeded", 0),
                    failed=b.get("failed", 0),
                    failed_document_ids=b.get("failed_document_ids", []),
                    changes=b.get("changes", {}),
                    took_ms=b.get("took_ms", 0.0),
                    error=b.get("error"),
                    last_cursor=tuple(b["last_cursor"]) if b.get("last_cursor") else None,
                )
                for b in d.get("batches", [])
            ],
        )


@dataclass
class SyncPreview:
    """Dry-run estimate of what a sync would do. Performs NO writes."""

    mode: SyncMode
    total_in_source: int
    total_in_qdrant: int
    new: int = 0
    re_embed: int = 0
    payload_only: int = 0
    unchanged: int = 0
    to_delete: int = 0
    estimated_embedding_calls: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "total_in_source": self.total_in_source,
            "total_in_qdrant": self.total_in_qdrant,
            "new": self.new,
            "re_embed": self.re_embed,
            "payload_only": self.payload_only,
            "unchanged": self.unchanged,
            "to_delete": self.to_delete,
            "estimated_embedding_calls": self.estimated_embedding_calls,
            "notes": self.notes,
        }


@dataclass
class JobSummary:
    """A short summary of a job for the admin history list."""

    job_id: str
    mode: str
    status: str
    started_at: str
    finished_at: str | None
    total: int
    succeeded: int
    failed: int

    @classmethod
    def from_job(cls, job: SyncJob) -> "JobSummary":
        return cls(
            job_id=job.job_id,
            mode=job.mode.value,
            status=job.status.value,
            started_at=job.started_at,
            finished_at=job.finished_at,
            total=job.total,
            succeeded=job.new + job.re_embedded + job.payload_updated + job.unchanged,
            failed=job.failed,
        )


def now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")
"""Retry helper with exponential backoff, jitter and Retry-After support.

The retry policy distinguishes transient errors (network blips, timeouts, HTTP
429 / 5xx) from permanent ones (4xx other than 429, malformed payloads). It
honours the ``Retry-After`` header when present (capped at the configured max)
and adds +/- 10% jitter to avoid thundering-herd retries against the embedding
API or Qdrant.
"""


import logging
import random
import time
from functools import wraps
from typing import Any, Callable, Sequence, Type

log = logging.getLogger(__name__)

# HTTP statuses that are always retryable. Matches core/embedding/client.py.
RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}


class RetryableError(Exception):
    """Raised by callers to signal a transient failure worth retrying."""


class PermanentError(Exception):
    """Raised by callers to signal a failure that will never succeed."""


def is_retryable_exception(exc: BaseException, extra: Sequence[Type[BaseException]] = ()) -> bool:
    if isinstance(exc, (RetryableError, *extra)):
        return True
    # Common network errors from requests / psycopg / qdrant-client.
    name = type(exc).__name__
    if name in {
        "ConnectionError",
        "ConnectTimeout",
        "ReadTimeout",
        "TimeoutError",
        "OperationalError",  # psycopg
        "InterfaceError",   # psycopg
        "PoolTimeout",
    }:
        return True
    # EmbeddingError carries a status_code attr (see core/embedding/client.py).
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status in RETRYABLE_HTTP_STATUS:
        return True
    return False


def retry(
    *,
    max_attempts: int = 5,
    backoff_base: float = 2.0,
    backoff_max: float = 60.0,
    retryable_extra: Sequence[Type[BaseException]] = (),
    on_retry: Callable[[BaseException, int, float], None] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator factory.

    Retries on transient errors with exponential backoff ``min(base * 2**(n-1),
    max)`` plus 10% jitter. If the exception carries a ``retry_after`` attribute
    (seconds) it is honoured and capped at ``backoff_max``.
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            attempt = 0
            while True:
                attempt += 1
                try:
                    return fn(*args, **kwargs)
                except PermanentError:
                    raise
                except Exception as exc:  # noqa: BLE001 - intentional broad catch
                    if not is_retryable_exception(exc, retryable_extra):
                        raise
                    if attempt >= max_attempts:
                        log.error(
                            "giving up on %s after %d attempts: %r",
                            getattr(fn, "__name__", "fn"),
                            attempt,
                            exc,
                        )
                        raise
                    delay = min(backoff_base * (2 ** (attempt - 1)), backoff_max)
                    retry_after = getattr(exc, "retry_after", None)
                    if isinstance(retry_after, (int, float)) and retry_after > 0:
                        delay = min(float(retry_after), backoff_max)
                    delay = delay * (0.9 + 0.2 * random.random())  # +/- 10% jitter
                    if on_retry:
                        on_retry(exc, attempt, delay)
                    else:
                        log.warning(
                            "%s attempt %d failed (%r); retrying in %.2fs",
                            getattr(fn, "__name__", "fn"),
                            attempt,
                            exc,
                            delay,
                        )
                    time.sleep(delay)

        return wrapper

    return decorator

