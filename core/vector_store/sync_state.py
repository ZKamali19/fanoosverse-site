"""Restart-recoverable sync state.

A single JSON file holds:
* the last successful incremental checkpoint ``(updated_at, document_id)``;
* the persisted corpus ``avgdl`` (used by incremental sparse vector builds);
* the list of document_ids that failed in the last sync (for retry);
* the recent job history (for the admin dashboard).

Writes are atomic (temp file + rename) so a crash mid-write cannot corrupt the
state. This is deliberately lightweight: no extra database, no Redis, no broker.
It is sufficient for a single-server deployment and survives process restarts.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from .contracts import JobStatus, SyncJob, SyncMode, now_iso

log = logging.getLogger(__name__)


class SyncStateStore:
    def __init__(self, state_dir: str | Path) -> None:
        self._path = Path(state_dir) / "sync_state.json"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._state: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if not self._path.is_file():
            return {"jobs": {}, "checkpoint": None, "avgdl": None,
                    "failed_docs": [], "last_success_at": None}
        try:
            with self._path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("state file %s unreadable (%s); starting fresh",
                        self._path, exc)
            return {"jobs": {}, "checkpoint": None, "avgdl": None,
                    "failed_docs": [], "last_success_at": None}
        data.setdefault("jobs", {})
        data.setdefault("checkpoint", None)
        data.setdefault("avgdl", None)
        data.setdefault("failed_docs", [])
        data.setdefault("last_success_at", None)
        return data

    def _save_locked(self) -> None:
        """Atomic write. Caller holds the lock."""
        tmp = self._path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(self._state, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self._path)

    # ----- checkpoint -----
    def get_checkpoint(self) -> tuple[str, str] | None:
        with self._lock:
            cp = self._state.get("checkpoint")
            return tuple(cp) if cp else None

    def set_checkpoint(self, cursor: tuple[str, str]) -> None:
        with self._lock:
            self._state["checkpoint"] = list(cursor)
            self._save_locked()

    def clear_checkpoint(self) -> None:
        with self._lock:
            self._state["checkpoint"] = None
            self._save_locked()

    # ----- avgdl -----
    def get_avgdl(self) -> float | None:
        with self._lock:
            v = self._state.get("avgdl")
            return float(v) if v is not None else None

    def set_avgdl(self, avgdl: float) -> None:
        with self._lock:
            self._state["avgdl"] = float(avgdl)
            self._save_locked()

    # ----- failed docs -----
    def get_failed_docs(self) -> list[str]:
        with self._lock:
            return list(self._state.get("failed_docs", []))

    def record_failed(self, document_ids: list[str]) -> None:
        with self._lock:
            existing = set(self._state.get("failed_docs", []))
            existing.update(document_ids)
            self._state["failed_docs"] = sorted(existing)
            self._save_locked()

    def clear_failed(self, document_ids: list[str] | None = None) -> None:
        with self._lock:
            if document_ids is None:
                self._state["failed_docs"] = []
            else:
                remove = set(document_ids)
                self._state["failed_docs"] = [
                    d for d in self._state.get("failed_docs", []) if d not in remove
                ]
            self._save_locked()

    # ----- jobs -----
    def new_job(self, mode: SyncMode) -> SyncJob:
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        job = SyncJob(
            job_id=job_id, mode=mode, status=JobStatus.RUNNING,
            started_at=now_iso(),
        )
        with self._lock:
            self._state["jobs"][job_id] = job.to_dict()
            self._save_locked()
        return job

    def update_job(self, job: SyncJob) -> None:
        with self._lock:
            self._state["jobs"][job.job_id] = job.to_dict()
            self._save_locked()

    def finish_job(self, job: SyncJob, status: JobStatus, error: str | None = None) -> None:
        job.status = status
        job.finished_at = now_iso()
        if error:
            job.error = error
        with self._lock:
            self._state["jobs"][job.job_id] = job.to_dict()
            if status == JobStatus.SUCCESS:
                self._state["last_success_at"] = job.finished_at
            self._save_locked()

    def get_job(self, job_id: str) -> SyncJob | None:
        with self._lock:
            d = self._state["jobs"].get(job_id)
        return SyncJob.from_dict(d) if d else None

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            jobs = list(self._state["jobs"].values())
        # newest first
        jobs.sort(key=lambda j: j.get("started_at", ""), reverse=True)
        return jobs[:limit]

    def last_success_at(self) -> str | None:
        with self._lock:
            return self._state.get("last_success_at")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))
