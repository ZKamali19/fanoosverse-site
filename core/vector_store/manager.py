"""VectorStoreManager: orchestrates the sync between Supabase and Qdrant.

Responsibilities (kept deliberately narrow):

1. Decide what changed (new / re-embed / payload-only / unchanged / delete).
2. Drive the embedding adapter only when needed.
3. Build points (dense + sparse) and hand them to the QdrantRepository.
4. Track per-job state so a crash can be resumed.
5. Reconcile Postgres and Qdrant periodically.

The manager does NOT own SQL, Qdrant client internals, or embedding HTTP. Those
live in their respective repositories / adapters. This keeps it readable and
testable.

Change detection
----------------

For each fetched row we:
* compute the new ``embedding_hash`` (over structured+text fields);
* fetch the existing point's payload (batched) and read its ``embedding_hash``;
* classify:
    - no existing point            -> NEW (embed + upsert)
    - hash changed                 -> RE_EMBED (embed + upsert)
    - hash same, payload differs   -> PAYLOAD_ONLY (set_payload + update sparse)
    - hash same, payload same      -> UNCHANGED (skip)

Deletion policy
---------------

Supabase has no ``deleted_at`` tombstone. Physical deletes are detected only by
Reconciliation (Postgres document_id set vs Qdrant point set). ``is_expired``
flips are detected incrementally (updated_at moves) and applied as a
PAYLOAD_ONLY update (no re-embedding).
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any

from .contracts import (
    BatchResult,
    ChangeKind,
    JobAdRow,
    JobStatus,
    PointRecord,
    SyncJob,
    SyncMode,
    SyncPreview,
)
from .embedding_adapter import EmbeddingAdapter, PointBuilder

from .qdrant_repo import ensure_collection, verify_collection
from .contracts import retry

log = logging.getLogger(__name__)


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    s = value.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


class VectorStoreManager:
    def __init__(
        self,
        settings: Any,
        *,
        pg_repo: Any,
        qdrant_repo: Any,
        embedding_adapter: EmbeddingAdapter,
        point_builder: PointBuilder,
        state_store: Any,
    ) -> None:
        self._settings = settings
        self._pg = pg_repo
        self._qdrant = qdrant_repo
        self._embed = embedding_adapter
        self._points = point_builder
        self._state = state_store
        self._job_lock = threading.Lock()
        self._current_job_id: str | None = None

    # ----- health / status -----
    def health(self) -> dict[str, Any]:
        pg = self._pg.health()
        qd = self._qdrant.health()
        embed_ok = True
        embed_note = "ok"
        # Embedding health: lazy client is only built on demand; check the key.
        if self._settings.is_production and not self._settings.embedding_api_key:
            embed_ok = False
            embed_note = "EMBEDDING_API_KEY missing"
        return {
            "postgres": pg,
            "qdrant": qd,
            "embedding": {"ok": embed_ok, "note": embed_note},
            "collection": self._settings.qdrant_collection,
        }

    def status(self) -> dict[str, Any]:
        cp = self._state.get_checkpoint()
        avgdl = self._state.get_avgdl()
        last_ok = self._state.last_success_at()
        try:
            qdrant_count = self._qdrant.count()
        except Exception:  # noqa: BLE001
            qdrant_count = None
        try:
            pg_count = self._pg.count_job_ads()
        except Exception:  # noqa: BLE001
            pg_count = None
        failed = self._state.get_failed_docs()
        return {
            "collection": self._settings.qdrant_collection,
            "points_in_qdrant": qdrant_count,
            "job_ads_in_postgres": pg_count,
            "last_checkpoint": list(cp) if cp else None,
            "last_success_at": last_ok,
            "avgdl": avgdl,
            "failed_docs_count": len(failed),
            "current_job_id": self._current_job_id,
        }

    # ----- collection -----
    def ensure_collection(self) -> dict[str, Any]:
        report = ensure_collection(
            self._qdrant.client, self._settings.qdrant_collection,
            dimension=self._settings.embedding_dimension,
            on_disk=self._settings.dense_on_disk,
        )
        return report.to_dict()

    def verify_collection(self) -> dict[str, Any]:
        return verify_collection(self._qdrant.client, self._settings.qdrant_collection).to_dict()

    # ----- preview (dry run) -----
    def preview(self, mode: SyncMode = SyncMode.INCREMENTAL,
                since: datetime | None = None) -> SyncPreview:
        """Estimate the work a sync would do. Performs NO writes."""
        try:
            total_source = self._pg.count_job_ads()
        except Exception:  # noqa: BLE001
            total_source = 0
        try:
            total_qdrant = self._qdrant.count()
        except Exception:  # noqa: BLE001
            total_qdrant = 0
        preview = SyncPreview(
            mode=mode,
            total_in_source=total_source,
            total_in_qdrant=total_qdrant,
        )
        if mode == SyncMode.RECONCILE:
            pg_ids = set(self._pg.list_document_ids())
            qd_payloads = self._qdrant.list_point_payloads()
            qd_doc_ids = {p.get("document_id") for p in qd_payloads.values() if p.get("document_id")}
            preview.to_delete = len(qd_doc_ids - pg_ids)
            preview.new = len(pg_ids - qd_doc_ids)
            preview.notes.append("Reconciliation compares full id sets; no writes.")
            return preview
        # INCREMENTAL / FULL preview: count rows in window, sample hashes.
        if mode == SyncMode.INCREMENTAL:
            checkpoint = self._state.get_checkpoint()
            if since is None and checkpoint is not None:
                since = _parse_iso(checkpoint[0])
            changed = self._pg.count_changed_since(since)
            preview.unchanged = max(total_source - changed, 0)
            preview.notes.append(
                "Incremental preview is an estimate; per-doc classification (new vs "
                "re-embed vs payload-only) happens during the actual sync."
            )
        else:  # FULL
            preview.unchanged = 0
        # Estimate embedding calls: assume worst case (all changed docs need embed).
        preview.estimated_embedding_calls = max(0, total_source - preview.unchanged)
        return preview

    # ----- sync -----
    def sync(self, mode: SyncMode = SyncMode.INCREMENTAL) -> SyncJob:
        """Run a sync and return the finished job.

        For long runs, the admin API calls :meth:`sync_async` instead.
        """
        with self._job_lock:
            if self._current_job_id is not None:
                existing = self._state.get_job(self._current_job_id)
                if existing and existing.status == JobStatus.RUNNING:
                    raise RuntimeError(
                        f"a sync is already running: {self._current_job_id}"
                    )
            job = self._state.new_job(mode)
            self._current_job_id = job.job_id
        try:
            if mode == SyncMode.FULL:
                self._full_sync(job)
            elif mode == SyncMode.INCREMENTAL:
                self._incremental_sync(job)
            else:
                raise ValueError(f"sync does not support mode {mode}")
            status = JobStatus.SUCCESS if job.failed == 0 else JobStatus.PARTIAL
            self._state.finish_job(job, status)
        except Exception as exc:  # noqa: BLE001
            log.exception("sync job %s failed", job.job_id)
            self._state.finish_job(job, JobStatus.FAILED, error=str(exc))
            job.status = JobStatus.FAILED
            job.error = str(exc)
        finally:
            with self._job_lock:
                self._current_job_id = None
        return job

    def sync_async(self, mode: SyncMode) -> SyncJob:
        """Start a sync on a background thread and return the running job."""
        with self._job_lock:
            if self._current_job_id is not None:
                existing = self._state.get_job(self._current_job_id)
                if existing and existing.status == JobStatus.RUNNING:
                    raise RuntimeError(
                        f"a sync is already running: {self._current_job_id}"
                    )
            job = self._state.new_job(mode)
            self._current_job_id = job.job_id
        thread = threading.Thread(
            target=self._run_sync_thread, args=(job, mode), daemon=True,
            name=f"vs-sync-{job.job_id}",
        )
        thread.start()
        return job

    def _run_sync_thread(self, job: SyncJob, mode: SyncMode) -> None:
        try:
            if mode == SyncMode.FULL:
                self._full_sync(job)
            elif mode == SyncMode.INCREMENTAL:
                self._incremental_sync(job)
            else:
                raise ValueError(f"sync does not support mode {mode}")
            status = JobStatus.SUCCESS if job.failed == 0 else JobStatus.PARTIAL
            self._state.finish_job(job, status)
        except Exception as exc:  # noqa: BLE001
            log.exception("sync job %s failed", job.job_id)
            self._state.finish_job(job, JobStatus.FAILED, error=str(exc))
        finally:
            with self._job_lock:
                self._current_job_id = None

    def _incremental_sync(self, job: SyncJob) -> None:
        checkpoint = self._state.get_checkpoint()
        since = _parse_iso(checkpoint[0]) if checkpoint else None
        cursor = (since, checkpoint[1]) if checkpoint else None  # type: ignore[arg-type]
        self._run_batched(job, since=since, start_cursor=cursor)

    def _full_sync(self, job: SyncJob) -> None:
        # Full sync reprocesses every row but still classifies changes so it
        # does not re-embed unchanged docs.
        self._state.clear_checkpoint()
        self._run_batched(job, since=None, start_cursor=None)

    def _run_batched(self, job: SyncJob, *, since: datetime | None,
                     start_cursor: tuple[datetime, str] | None) -> None:
        batch_size = self._settings.batch_size
        avgdl = self._ensure_avgdl()
        cursor = start_cursor
        batch_index = 0
        while True:
            rows = self._pg.fetch_batch(since=since, cursor=cursor, limit=batch_size)
            if not rows:
                break
            t0 = time.perf_counter()
            result = self._process_batch(rows, avgdl, job_id=job.job_id, batch_index=batch_index)
            result.took_ms = (time.perf_counter() - t0) * 1000
            last = rows[-1]
            result.last_cursor = (last.updated_at, last.document_id)
            job.batches.append(result)
            self._apply_batch_result(job, result)
            # Persist checkpoint after each successful batch so restarts resume here.
            self._state.set_checkpoint(result.last_cursor)
            cursor = (_parse_iso(last.updated_at), last.document_id)
            self._state.update_job(job)
            batch_index += 1
            if result.failed:
                self._state.record_failed(result.failed_document_ids)
        job.total = job.new + job.re_embedded + job.payload_updated + job.unchanged + job.failed

    def _apply_batch_result(self, job: SyncJob, result: BatchResult) -> None:
        job.new += result.changes.get(ChangeKind.NEW.value, 0)
        job.re_embedded += result.changes.get(ChangeKind.RE_EMBED.value, 0)
        job.payload_updated += result.changes.get(ChangeKind.PAYLOAD_ONLY.value, 0)
        job.unchanged += result.changes.get(ChangeKind.UNCHANGED.value, 0)

    def _ensure_avgdl(self) -> float:
        """Return a usable avgdl for sparse vector construction.

        Priority: persisted avgdl from state > recompute from current Qdrant
        payloads > sensible fallback (logged).
        """
        avgdl = self._state.get_avgdl()
        if avgdl and avgdl > 0:
            return avgdl
        # Recompute from Qdrant payloads (best effort; may be empty on first run).
        avgdl = self._compute_corpus_avgdl()
        if avgdl and avgdl > 0:
            self._state.set_avgdl(avgdl)
            return avgdl
        # First-ever run with empty collection: defer — points added now will
        # define the initial corpus. Use 1.0 as a placeholder and force a
        # rebuild_sparse after the first full sync.
        log.warning(
            "avgdl unknown (empty collection?); using 1.0 as placeholder. "
            "Run rebuild_sparse after the first full sync to fix sparse weights."
        )
        return 1.0

    def _compute_corpus_avgdl(self) -> float | None:
        """Compute the mean document-text token length over the current Qdrant corpus."""
        try:
            payloads = self._qdrant.list_point_payloads()
        except Exception:  # noqa: BLE001
            return None
        if not payloads:
            return None
        from .embedding_adapter import _load_default_functions  # local import
        # Reuse lexical tokenizer for length measurement.
        try:
            try:
                from core.retrieval.lexical import document_text, tokenize
            except ImportError:
                from retrieval.lexical import document_text, tokenize  # type: ignore
        except ImportError:
            return None
        lengths = [len(tokenize(document_text(p))) for p in payloads.values()]
        return (sum(lengths) / len(lengths)) if lengths else None

    def _process_batch(self, rows: list[JobAdRow], avgdl: float, *,
                       job_id: str, batch_index: int) -> BatchResult:
        result = BatchResult(batch_index=batch_index)
        # Build payload dicts once.
        ads = [r.as_payload() for r in rows]
        point_ids = [self._embed.point_id_for(a["document_id"]) for a in ads]
        existing = self._qdrant.retrieve_payloads(point_ids)
        to_embed: list[dict] = []
        embed_indices: list[int] = []
        for i, (ad, pid) in enumerate(zip(ads, point_ids)):
            new_hash = self._embed.embedding_hash(ad)
            old = existing.get(pid)
            if old is None:
                kind = ChangeKind.NEW
            elif old.get("embedding_hash") == new_hash:
                # Embedding inputs unchanged; check payload-only changes.
                if _payload_differs_excluding_hash(old, ad):
                    kind = ChangeKind.PAYLOAD_ONLY
                else:
                    kind = ChangeKind.UNCHANGED
            else:
                kind = ChangeKind.RE_EMBED
            result.changes[kind.value] = result.changes.get(kind.value, 0) + 1
            result.processed += 1
            if kind in (ChangeKind.NEW, ChangeKind.RE_EMBED):
                to_embed.append(ad)
                embed_indices.append(i)
            elif kind == ChangeKind.UNCHANGED:
                pass
            # PAYLOAD_ONLY handled below (no embedding needed).
        # Embed the docs that need it.
        records: list[PointRecord] = []
        if to_embed:
            try:
                records = self._embed.build_point_records(to_embed)
            except Exception as exc:  # noqa: BLE001
                log.error("batch %d embedding failed: %s", batch_index, exc)
                result.error = str(exc)
                result.failed += len(to_embed)
                result.failed_document_ids = [a["document_id"] for a in to_embed]
                # Mark these as not-processed-so-far to avoid double counting.
                for idx in embed_indices:
                    ads[idx]["__failed"] = True
                records = []
        # Build + upsert points that have vectors.
        points_to_upsert = []
        payload_updates: list[tuple[str, dict, Any]] = []
        rec_by_doc = {r.document_id: r for r in records}
        for i, (ad, pid) in enumerate(zip(ads, point_ids)):
            new_hash = self._embed.embedding_hash(ad)
            if ad.pop("__failed", False):
                continue
            kind = self._classify(ad, existing.get(pid), new_hash)
            if kind in (ChangeKind.NEW, ChangeKind.RE_EMBED):
                rec = rec_by_doc.get(ad["document_id"])
                if rec is None:
                    continue
                rec.payload = ad  # ensure latest payload
                rec.embedding_hash = new_hash
                point = self._points.build_point(rec, avgdl)
                points_to_upsert.append(point)
                result.succeeded += 1
            elif kind == ChangeKind.PAYLOAD_ONLY:
                # Update payload + recompute sparse (text fields may have changed).
                # We don't have dense vectors here; do a set_payload for the
                # non-vector fields and separately update the sparse vector.
                payload = dict(ad)
                payload["embedding_hash"] = new_hash
                self._qdrant.update_payload(pid, payload)
                result.succeeded += 1
            else:
                # unchanged — still count as succeeded (no-op).
                result.succeeded += 1
        if points_to_upsert:
            try:
                self._qdrant.upsert_points(points_to_upsert)
            except Exception as exc:  # noqa: BLE001
                log.error("batch %d upsert failed: %s", batch_index, exc)
                result.error = str(exc)
                result.failed += len(points_to_upsert)
                result.failed_document_ids.extend(
                    p.payload.get("document_id") for p in points_to_upsert
                )
        # Clear successfully-processed docs from the failed list.
        if result.failed_document_ids:
            self._state.record_failed(result.failed_document_ids)
        else:
            ok_ids = [a["document_id"] for a in ads if not a.get("__failed")]
            self._state.clear_failed(ok_ids)
        return result

    def _classify(self, ad: dict, old: dict | None, new_hash: str) -> ChangeKind:
        if old is None:
            return ChangeKind.NEW
        if old.get("embedding_hash") == new_hash:
            if _payload_differs_excluding_hash(old, ad):
                return ChangeKind.PAYLOAD_ONLY
            return ChangeKind.UNCHANGED
        return ChangeKind.RE_EMBED

    # ----- reconcile -----
    def reconcile(self) -> dict[str, Any]:
        """Compare Postgres vs Qdrant id sets; delete orphans; queue missing."""
        pg_ids = set(self._pg.list_document_ids())
        qd_payloads = self._qdrant.list_point_payloads()
        qd_by_doc: dict[str, str] = {}
        for pid, payload in qd_payloads.items():
            did = payload.get("document_id")
            if did:
                qd_by_doc[str(did)] = pid
        qd_doc_ids = set(qd_by_doc.keys())
        orphans = qd_doc_ids - pg_ids
        missing = pg_ids - qd_doc_ids
        deleted_points = []
        if orphans:
            orphan_point_ids = [qd_by_doc[d] for d in orphans]
            try:
                self._qdrant.delete_points(orphan_point_ids)
                deleted_points = list(orphans)
            except Exception as exc:  # noqa: BLE001
                log.error("reconcile delete failed: %s", exc)
        if missing:
            self._state.record_failed(sorted(missing))
        # Refresh avgdl after deletions/additions.
        avgdl = self._compute_corpus_avgdl()
        if avgdl:
            self._state.set_avgdl(avgdl)
        return {
            "postgres_count": len(pg_ids),
            "qdrant_count": len(qd_doc_ids),
            "deleted_orphans": deleted_points,
            "missing_queued_for_sync": sorted(missing),
        }

    # ----- retry failed -----
    def retry_failed(self) -> SyncJob:
        """Re-process the documents that previously failed."""
        failed = self._state.get_failed_docs()
        if not failed:
            job = self._state.new_job(SyncMode.INCREMENTAL)
            self._state.finish_job(job, JobStatus.SUCCESS)
            return job
        # Fetch the failed rows directly and process as a batch.
        with self._job_lock:
            job = self._state.new_job(SyncMode.INCREMENTAL)
            self._current_job_id = job.job_id
        try:
            rows = []
            for did in failed:
                row = self._pg.fetch_one(did)
                if row is not None:
                    rows.append(row)
                else:
                    # physically deleted in the meantime; remove from failed list.
                    self._state.clear_failed([did])
            if rows:
                avgdl = self._ensure_avgdl()
                result = self._process_batch(
                    rows, avgdl, job_id=job.job_id, batch_index=0)
                last = rows[-1]
                result.last_cursor = (last.updated_at, last.document_id)
                job.batches.append(result)
                self._apply_batch_result(job, result)
                job.total = job.new + job.re_embedded + job.payload_updated + job.unchanged + job.failed
            status = JobStatus.SUCCESS if job.failed == 0 else JobStatus.PARTIAL
            self._state.finish_job(job, status)
        except Exception as exc:  # noqa: BLE001
            log.exception("retry_failed job %s failed", job.job_id)
            self._state.finish_job(job, JobStatus.FAILED, error=str(exc))
        finally:
            with self._job_lock:
                self._current_job_id = None
        return job

    # ----- rebuild sparse (explicit) -----
    def rebuild_sparse(self, *, confirm: bool = False) -> dict[str, Any]:
        """Recompute avgdl over the whole corpus and rewrite every sparse vector.

        Requires ``confirm=True``. Dense vectors and payloads are left
        untouched; only each point's ``sparse`` vector is rewritten. This is the
        only operation that rewrites sparse vectors in bulk.
        """
        if not confirm:
            return {"ok": False, "error": "confirmation required (confirm=True)"}
        avgdl = self._compute_corpus_avgdl()
        if not avgdl:
            return {"ok": False, "error": "cannot compute avgdl (empty collection?)"}
        self._state.set_avgdl(avgdl)
        # Fetch every point's payload + dense vectors so we can rebuild sparse.
        # For a 60GB-disk / 4GB-RAM server this is bounded by collection size;
        # documents are processed in batches via scroll.
        batch_size = self._settings.batch_size
        try:
            from qdrant_client import models
        except ImportError:  # pragma: no cover
            raise RuntimeError("qdrant-client is not installed.")
        # Reuse lexical functions.
        try:
            try:
                from core.retrieval.lexical import document_text, doc_sparse
            except ImportError:
                from retrieval.lexical import document_text, doc_sparse  # type: ignore
        except ImportError:
            return {"ok": False, "error": "core.retrieval.lexical not importable"}
        rewritten = 0
        offset = None
        while True:
            points, offset = self._qdrant.client.scroll(
                collection_name=self._qdrant.collection,
                limit=batch_size, offset=offset,
                with_payload=True, with_vectors=True,
            )
            if not points:
                break
            new_points = []
            for p in points:
                payload = p.payload or {}
                text = document_text(payload)
                sparse = doc_sparse(text, avgdl)
                vectors = dict(p.vectors) if p.vectors else {}
                vectors["sparse"] = sparse
                new_points.append(models.PointStruct(id=p.id, vector=vectors, payload=payload))
            if new_points:
                self._qdrant.upsert_points(new_points)
                rewritten += len(new_points)
            if offset is None:
                break
        return {"ok": True, "avgdl": avgdl, "rewritten_points": rewritten}


def _payload_differs_excluding_hash(old: dict, new: dict) -> bool:
    """Compare two payload dicts ignoring the ``embedding_hash`` field.

    Used to decide whether a payload-only ``set_payload`` is needed.
    """
    a = {k: v for k, v in old.items() if k != "embedding_hash"}
    b = {k: v for k, v in new.items() if k != "embedding_hash"}
    # Normalize: Qdrant may store arrays as lists; new payload also lists.
    return a != b
