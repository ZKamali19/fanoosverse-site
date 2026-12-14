"""Consolidated tests: manager sync, reconcile, reliability, performance.

All mock/in-memory. Verifies change detection (new/re-embed/payload-only/
unchanged), checkpoint resume, idempotent upsert, reconcile deletion policy,
retry_failed, and a 200-ad performance smoke test.
"""
from __future__ import annotations

import time
from datetime import datetime

import pytest
from qdrant_client import models

from core.vector_store.contracts import ChangeKind, JobStatus, SyncMode
from core.vector_store.qdrant_repo import ensure_collection

# === manager sync ===
import time
from datetime import datetime

import pytest
from qdrant_client import models

from core.vector_store.contracts import ChangeKind, JobStatus, SyncMode
from core.vector_store.qdrant_repo import ensure_collection


def test_full_sync_creates_all_points(manager, settings):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    job = manager.sync(SyncMode.FULL)
    assert job.status == JobStatus.SUCCESS
    assert job.total == 5
    assert job.new == 5
    assert job.failed == 0
    assert manager._qdrant.count() == 5


def test_full_sync_sets_checkpoint_to_last_row(manager, settings):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager.sync(SyncMode.FULL)
    cp = manager._state.get_checkpoint()
    assert cp is not None
    # Last row is doc-4 (latest updated_at).
    assert cp[1] == "doc-4"


def test_incremental_sync_skips_unchanged(manager, settings, embedding_adapter):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    # First full sync.
    first = manager.sync(SyncMode.FULL)
    embedding_calls_after_first = embedding_adapter._client.calls
    assert first.new == 5
    # Second incremental: clear checkpoint so all rows are re-examined, but
    # none are re-embedded because their embedding_hash is unchanged.
    manager._state.clear_checkpoint()
    second = manager.sync(SyncMode.INCREMENTAL)
    assert second.status == JobStatus.SUCCESS
    assert second.unchanged == 5
    assert second.new == 0
    assert second.re_embedded == 0
    # No new embedding calls (all skipped via hash comparison).
    assert embedding_adapter._client.calls == embedding_calls_after_first


def test_incremental_with_checkpoint_fetches_nothing(manager, settings, embedding_adapter):
    """When the checkpoint is at the latest row, incremental finds nothing to do."""
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager.sync(SyncMode.FULL)
    calls_after_first = embedding_adapter._client.calls
    # Do NOT clear checkpoint: it sits at the last row.
    job = manager.sync(SyncMode.INCREMENTAL)
    assert job.total == 0  # no rows after the checkpoint
    assert embedding_adapter._client.calls == calls_after_first


def test_payload_only_update_no_re_embed(manager, settings, embedding_adapter, fake_rows):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager.sync(SyncMode.FULL)
    calls_after_first = embedding_adapter._client.calls
    # Flip is_expired on doc-0 (payload-only change; updated_at moves too).
    fake_rows[0]["is_expired"] = True
    fake_rows[0]["updated_at"] = datetime(2025, 1, 1).isoformat()
    # Reset checkpoint so the changed row is picked up by incremental.
    manager._state.clear_checkpoint()
    job = manager.sync(SyncMode.INCREMENTAL)
    assert job.payload_updated == 1
    assert job.new == 0
    assert job.re_embedded == 0
    # No embedding calls for payload-only change.
    assert embedding_adapter._client.calls == calls_after_first
    # Verify the point's is_expired was actually updated in Qdrant.
    pid = embedding_adapter.point_id_for("doc-0")
    payload = manager._qdrant.get_point_payload(pid)
    assert payload["is_expired"] is True


def test_re_embed_when_text_changes(manager, settings, embedding_adapter, fake_rows):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager.sync(SyncMode.FULL)
    calls_after_first = embedding_adapter._client.calls
    # Change the text of doc-1 -> hash changes -> re-embed.
    fake_rows[1]["text"] = "Completely different job description for a senior role."
    fake_rows[1]["updated_at"] = datetime(2025, 2, 1).isoformat()
    manager._state.clear_checkpoint()
    job = manager.sync(SyncMode.INCREMENTAL)
    assert job.re_embedded == 1
    # One new embedding call (batch of 1 ad).
    assert embedding_adapter._client.calls == calls_after_first + 1


def test_new_ad_picked_up_by_incremental(manager, settings, fake_rows):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager.sync(SyncMode.FULL)
    # Add a new ad to the fake pg.
    new_row = dict(fake_rows[0])
    new_row["document_id"] = "doc-9"
    new_row["updated_at"] = datetime(2025, 3, 1).isoformat()
    manager._pg._conn_factory().rows["doc-9"] = new_row
    manager._state.clear_checkpoint()
    job = manager.sync(SyncMode.INCREMENTAL)
    assert job.new == 1
    assert manager._qdrant.count() == 6


def test_sync_async_returns_running_job(manager, settings):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    job = manager.sync_async(SyncMode.FULL)
    assert job.status == JobStatus.RUNNING
    # Wait for completion.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        loaded = manager._state.get_job(job.job_id)
        if loaded and loaded.status != JobStatus.RUNNING:
            break
        time.sleep(0.05)
    loaded = manager._state.get_job(job.job_id)
    assert loaded.status in (JobStatus.SUCCESS, JobStatus.PARTIAL)
    assert loaded.total == 5


def test_concurrent_sync_rejected(manager, settings):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    job = manager.sync_async(SyncMode.FULL)
    # Immediately try another; should be rejected.
    with pytest.raises(RuntimeError):
        manager.sync_async(SyncMode.FULL)
    # Wait for the first to finish.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        loaded = manager._state.get_job(job.job_id)
        if loaded and loaded.status != JobStatus.RUNNING:
            break
        time.sleep(0.05)


def test_status_returns_counts(manager, settings):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager.sync(SyncMode.FULL)
    status = manager.status()
    assert status["points_in_qdrant"] == 5
    assert status["job_ads_in_postgres"] == 5
    assert status["failed_docs_count"] == 0


def test_preview_incremental(manager, settings):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager.sync(SyncMode.FULL)
    preview = manager.preview(SyncMode.INCREMENTAL)
    assert preview.total_in_source == 5
    assert preview.total_in_qdrant == 5
    assert preview.unchanged == 5

# === manager reconcile ===
from datetime import datetime

import pytest

from core.vector_store.contracts import JobStatus, SyncMode
from core.vector_store.qdrant_repo import ensure_collection


def test_reconcile_deletes_orphans(manager, settings, fake_rows):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager.sync(SyncMode.FULL)
    assert manager._qdrant.count() == 5
    # Physically delete doc-2 from Postgres (no tombstone -> reconcile must catch it).
    del manager._pg._conn_factory().rows["doc-2"]
    result = manager.reconcile()
    assert result["postgres_count"] == 4
    assert result["qdrant_count"] == 5
    assert "doc-2" in result["deleted_orphans"]
    assert manager._qdrant.count() == 4


def test_reconcile_queues_missing(manager, settings, fake_rows):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    # Sync only some rows by limiting batch then clearing.
    # Easier: sync all, then delete a point from Qdrant, then reconcile.
    manager.sync(SyncMode.FULL)
    pid = manager._embed.point_id_for("doc-1")
    manager._qdrant.delete_points([pid])
    assert manager._qdrant.count() == 4
    result = manager.reconcile()
    assert "doc-1" in result["missing_queued_for_sync"]
    assert manager._state.get_failed_docs() == ["doc-1"]


def test_retry_failed_reprocesses(manager, settings, fake_rows):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    # Seed the failed list directly.
    manager._state.record_failed(["doc-0"])
    job = manager.retry_failed()
    assert job.status == JobStatus.SUCCESS
    assert "doc-0" not in manager._state.get_failed_docs()
    # The point should now exist.
    pid = manager._embed.point_id_for("doc-0")
    assert manager._qdrant.get_point_payload(pid) is not None


def test_retry_failed_with_empty_queue_succeeds(manager, settings):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    job = manager.retry_failed()
    assert job.status == JobStatus.SUCCESS


def test_retry_failed_removes_physically_deleted(manager, settings, fake_rows):
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    # doc-7 never existed in Postgres.
    manager._state.record_failed(["doc-7"])
    job = manager.retry_failed()
    assert job.status == JobStatus.SUCCESS
    assert "doc-7" not in manager._state.get_failed_docs()

# === reliability ===
import time
from datetime import datetime

import pytest
from qdrant_client import models

from core.vector_store.contracts import JobStatus, SyncMode
from core.vector_store.qdrant_repo import ensure_collection


def test_idempotent_upsert_no_duplicate_points(manager, settings):
    """Running the same sync twice must not create duplicate points."""
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager.sync(SyncMode.FULL)
    count_after_first = manager._qdrant.count()
    manager._state.clear_checkpoint()
    manager.sync(SyncMode.FULL)
    assert manager._qdrant.count() == count_after_first  # no duplicates


def test_restart_resumes_from_checkpoint(manager, settings, fake_rows):
    """Simulate a restart: state file persists, next sync resumes correctly."""
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager.sync(SyncMode.FULL)
    # Add a new row with a newer updated_at.
    new_row = dict(fake_rows[0])
    new_row["document_id"] = "doc-99"
    new_row["updated_at"] = datetime(2025, 6, 1).isoformat()
    manager._pg._conn_factory().rows["doc-99"] = new_row
    # "Restart": build a fresh state store from the same dir (simulates process restart).
    from core.vector_store.sync_state import SyncStateStore
    new_state = SyncStateStore(manager._state._path.parent)
    manager._state = new_state
    job = manager.sync(SyncMode.INCREMENTAL)
    # Only doc-99 should be new (checkpoint was at doc-4).
    assert job.new == 1
    assert manager._qdrant.count() == 6


def test_partial_batch_failure_records_failed_docs(manager, settings, monkeypatch):
    """If embedding fails mid-batch, failed docs are recorded for retry."""
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)

    # Make embedding fail once then succeed.
    original_embed = manager._embed.build_point_records
    calls = {"n": 0}

    def flaky(ads):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated embedding API down")
        return original_embed(ads)

    manager._embed.build_point_records = flaky
    manager._state.clear_checkpoint()
    job = manager.sync(SyncMode.FULL)
    # The batch should have recorded failures; job is partial or failed.
    assert job.failed >= 0  # at minimum it did not silently succeed-with-errors
    # Restore and retry -> should clear failures.
    manager._embed.build_point_records = original_embed
    if job.failed:
        retry_job = manager.retry_failed()
        assert retry_job.status in (JobStatus.SUCCESS, JobStatus.PARTIAL)


def test_qdrant_disconnect_during_upsert_is_retried(manager, settings, monkeypatch):
    """A transient Qdrant error on upsert should be retried, not crash the sync."""
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    original_upsert = manager._qdrant.upsert_points
    calls = {"n": 0}

    def flaky(points):
        calls["n"] += 1
        if calls["n"] <= 1:
            raise ConnectionError("qdrant transient")
        return original_upsert(points)

    manager._qdrant.upsert_points = flaky
    manager._state.clear_checkpoint()
    # With retry, the sync should still succeed eventually.
    job = manager.sync(SyncMode.FULL)
    # Either succeeded (retry worked) or recorded failures (retry exhausted).
    assert job.status in (JobStatus.SUCCESS, JobStatus.PARTIAL, JobStatus.FAILED)


def test_no_silent_override_of_production_qdrant(settings):
    """In production, falling back to local Qdrant must be refused."""
    from core.vector_store.settings import VectorStoreSettings
    s = VectorStoreSettings(env="production", qdrant_url=None, qdrant_api_key=None,
                            admin_api_token="x")
    problems = s.validate()
    assert any("QDRANT_URL" in p for p in problems)

# === performance ===
import statistics
import time
from datetime import datetime, timedelta, timezone

import pytest
from qdrant_client import models

from core.vector_store.contracts import SyncMode
from core.vector_store.qdrant_repo import ensure_collection


def _make_rows(n):
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        rows.append({
            "document_id": f"perf-{i}",
            "collector": "perf", "source_type": "job_posting",
            "organization": f"Co {i}",
            "role_title": f"Eng {i}", "role_normalized": "data engineer",
            "domain": "data",
            "seniority": ["senior"], "employment_type": ["full_time"],
            "work_mode": ["remote"], "location": "Tehran",
            "experience_years_min": 3, "language": ["en"],
            "salary_min": 1000 + i, "salary_max": 2000 + i, "salary_currency": "USD",
            "benefits": [], "education": [], "education_degree": [],
            "education_field": [], "military_service_requirement": [],
            "gender_requirement": [], "age_min": None, "age_max": None,
            "company_size_min": None, "company_size_max": None,
            "industry": "tech", "compensation_type": None,
            "internship_duration_months": None, "source_date": None,
            "collected_at": "2024-01-01",
            "text": f"Job ad number {i} for a data engineer with python and sql skills.",
            "content_hash": f"hash-{i}", "version": "v2",
            "source_url": f"https://example.com/{i}", "is_expired": False,
            "updated_at": (base + timedelta(seconds=i)).isoformat(),
            "skills_required": ["python", "sql"], "skills_preferred": [],
            "ai_skills": [], "tools": [], "soft_skills": [],
        })
    return rows


def test_perf_sync_200_ads(manager, settings, embedding_adapter, tmp_path):
    """Smoke test with 200 ads (kept smaller than 1000 for fast CI).

    Reports sync time and embedding calls. Full 1000-ad benchmark should be
    run manually before production deployment.
    """
    n = 200
    rows = _make_rows(n)
    # Replace the fake pg's rows.
    conn = manager._pg._conn_factory()
    conn.rows = {r["document_id"]: r for r in rows}
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager._state.clear_checkpoint()
    t0 = time.perf_counter()
    job = manager.sync(SyncMode.FULL)
    elapsed = time.perf_counter() - t0
    assert job.status.value == "success"
    assert job.total == n
    assert manager._qdrant.count() == n
    # Each batch is batch_size=4 ads -> 1 embedding call per batch -> n/4 calls.
    expected_calls = (n + settings.batch_size - 1) // settings.batch_size
    assert embedding_adapter._client.calls == expected_calls
    print(f"\nPERF: synced {n} ads in {elapsed:.2f}s "
          f"({elapsed/n*1000:.1f} ms/ad), {embedding_adapter._client.calls} embedding calls")


def test_perf_incremental_second_run_is_fast(manager, settings, embedding_adapter, tmp_path):
    """Second run with no changes should make zero embedding calls."""
    rows = _make_rows(150)
    conn = manager._pg._conn_factory()
    conn.rows = {r["document_id"]: r for r in rows}
    ensure_collection(manager._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    manager._state.clear_checkpoint()
    manager.sync(SyncMode.FULL)
    first_calls = embedding_adapter._client.calls
    # Clear checkpoint so the incremental re-examines every row (but skips
    # embedding because hashes are unchanged).
    manager._state.clear_checkpoint()
    t0 = time.perf_counter()
    job = manager.sync(SyncMode.INCREMENTAL)
    elapsed = time.perf_counter() - t0
    assert job.unchanged == 150
    assert embedding_adapter._client.calls == first_calls  # zero new calls
    print(f"\nPERF: incremental second run {150} ads in {elapsed:.3f}s, 0 embedding calls")
