"""Consolidated tests: settings, postgres repo, qdrant repo, embedding, point builder, sync state.

All mock/in-memory: in-memory Qdrant, fake psycopg, fake embedding client.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from qdrant_client import models

from core.vector_store.contracts import JobStatus, PointRecord, SyncMode
from core.vector_store.qdrant_repo import ensure_collection, verify_collection, verify_collection as verify_collection_fn
from core.vector_store.settings import load_settings
from core.vector_store.postgres_repo import verify_schema
from core.vector_store.postgres_repo import _matches_expected_type

SECTION_HEADER = True

# === settings ===
import os
from pathlib import Path

import pytest

from core.vector_store.settings import load_settings


def test_defaults_when_no_env(monkeypatch):
    # Clear all VS_ and DB env vars so defaults apply.
    for k in list(os.environ):
        if k.startswith(("VS_", "DATABASE_URL", "POSTGRES_DSN", "QDRANT_", "ADMIN_API_TOKEN",
                         "EMBEDDING_API_KEY", "PASS_ENV_FILE")):
            monkeypatch.delenv(k, raising=False)
    s = load_settings(pass_env=Path("/nonexistent/pass.env"))
    assert s.env == "development"
    assert s.qdrant_collection == "jobs"
    assert s.batch_size == 32
    assert s.pg_dsn is None


def test_real_env_wins_over_pass_env(tmp_path, monkeypatch):
    pass_env = tmp_path / "pass.env"
    pass_env.write_text("DATABASE_URL=postgresql://from/file\n", encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL", "postgresql://from/env")
    s = load_settings(pass_env=pass_env)
    assert s.database_url == "postgresql://from/env"


def test_pass_env_used_when_no_real_env(tmp_path, monkeypatch):
    pass_env = tmp_path / "pass.env"
    pass_env.write_text("DATABASE_URL=postgresql://from/file\nQDRANT_URL=http://qdrant\n", encoding="utf-8")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    s = load_settings(pass_env=pass_env)
    assert s.database_url == "postgresql://from/file"
    assert s.qdrant_url == "http://qdrant"


def test_production_requires_qdrant_url_and_token(monkeypatch):
    monkeypatch.setenv("VS_ENV", "production")
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
    s = load_settings(pass_env=Path("/nonexistent"))
    problems = s.validate()
    assert any("QDRANT_URL" in p for p in problems)
    assert any("QDRANT_API_KEY" in p for p in problems)
    assert any("ADMIN_API_TOKEN" in p for p in problems)


def test_pg_dsn_precedence_database_url_first(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://db")
    monkeypatch.setenv("POSTGRES_DSN", "postgresql://dsn")
    s = load_settings(pass_env=Path("/nonexistent"))
    assert s.pg_dsn == "postgresql://db"


def test_invalid_int_raises(monkeypatch):
    monkeypatch.setenv("VS_BATCH_SIZE", "not-a-number")
    with pytest.raises(ValueError):
        load_settings(pass_env=Path("/nonexistent"))

# === postgres repository + schema ===
from datetime import datetime, timedelta, timezone

import pytest

from core.vector_store.postgres_repo import verify_schema


def test_count_job_ads(fake_pg):
    assert fake_pg.count_job_ads() == 5


def test_count_changed_since(fake_pg, fake_rows):
    # All rows are after 2023-12-31.
    since = datetime(2023, 12, 31, tzinfo=timezone.utc)
    assert fake_pg.count_changed_since(since) == 5
    # Nothing after the latest row.
    latest = max(r["updated_at"] for r in fake_rows)
    assert fake_pg.count_changed_since(datetime.fromisoformat(latest)) == 0


def test_fetch_batch_returns_rows_in_order(fake_pg):
    rows = fake_pg.fetch_batch(since=None, cursor=None, limit=3)
    assert len(rows) == 3
    assert [r.document_id for r in rows] == ["doc-0", "doc-1", "doc-2"]
    # Skill lists reconstructed.
    assert rows[0].skills_required == ["python", "sql"]
    assert rows[0].tools == ["git"]


def test_fetch_batch_pagination_no_skip_no_dup(fake_pg):
    seen = []
    cursor = None
    while True:
        batch = fake_pg.fetch_batch(since=None, cursor=cursor, limit=2)
        if not batch:
            break
        for r in batch:
            seen.append(r.document_id)
        last = batch[-1]
        cursor = (datetime.fromisoformat(last.updated_at), last.document_id)
    assert seen == ["doc-0", "doc-1", "doc-2", "doc-3", "doc-4"]


def test_fetch_batch_incremental_since(fake_pg):
    since = datetime(2024, 1, 1, 2, tzinfo=timezone.utc)  # after doc-2
    rows = fake_pg.fetch_batch(since=since, cursor=None, limit=10)
    assert [r.document_id for r in rows] == ["doc-3", "doc-4"]


def test_fetch_one(fake_pg):
    r = fake_pg.fetch_one("doc-2")
    assert r is not None
    assert r.document_id == "doc-2"
    assert r.is_expired is False
    assert r.text.startswith("This is job ad number 2")


def test_fetch_one_missing_returns_none(fake_pg):
    assert fake_pg.fetch_one("nope") is None


def test_list_document_ids(fake_pg):
    ids = list(fake_pg.list_document_ids(page_size=2))
    assert ids == ["doc-0", "doc-1", "doc-2", "doc-3", "doc-4"]


def test_health_ok(fake_pg):
    h = fake_pg.health()
    assert h["ok"] is True
    assert h["reachable"] is True
    assert h["total_job_ads"] == 5


def test_verify_schema_ok(fake_pg, fake_rows):
    with fake_pg._conn() as conn:
        report = verify_schema(conn)
    assert report.ok is True
    assert set(report.tables_found) == {"job_ads", "companies", "skills", "job_skills"}
    assert report.tables_missing == []


def test_verify_schema_reports_missing_table(fake_pg):
    with fake_pg._conn() as conn:
        original_execute = conn._execute

        def patched(sql, params=()):
            if "to_regclass" in sql and params and params[0] == "public.job_skills":
                return [(None,)], [type("D", (), {"name": "regclass"})()]
            return original_execute(sql, params)
        conn._execute = patched
        report = verify_schema(conn)
    assert report.ok is False
    assert "job_skills" in report.tables_missing

# === qdrant repository ===
import pytest
from qdrant_client import models

from core.vector_store.qdrant_repo import ensure_collection, verify_collection


def test_verify_collection_missing(qdrant_repo):
    rep = qdrant_repo.verify_collection()
    assert rep["exists"] is False
    assert rep["ok"] is True  # missing is not an error


def test_ensure_collection_creates_with_expected_layout(qdrant_repo, settings):
    rep = ensure_collection(qdrant_repo.client, settings.qdrant_collection,
                            dimension=settings.embedding_dimension, on_disk=True)
    assert rep.exists is True
    assert rep.ok is True
    assert set(rep.dense_vectors) == {"structured", "text"}
    assert "sparse" in rep.sparse_vectors


def test_ensure_collection_idempotent(qdrant_repo, settings):
    ensure_collection(qdrant_repo.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    rep2 = ensure_collection(qdrant_repo.client, settings.qdrant_collection,
                             dimension=settings.embedding_dimension, on_disk=True)
    assert rep2.exists is True
    assert rep2.ok is True


def test_upsert_and_count(qdrant_repo, settings):
    ensure_collection(qdrant_repo.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    points = [
        models.PointStruct(
            id="00000000-0000-0000-0000-000000000001",
            vector={"structured": [0.1] * 8, "text": [0.2] * 8,
                    "sparse": models.SparseVector(indices=[1, 2], values=[0.5, 0.5])},
            payload={"document_id": "doc-a", "embedding_hash": "h1"},
        ),
        models.PointStruct(
            id="00000000-0000-0000-0000-000000000002",
            vector={"structured": [0.3] * 8, "text": [0.4] * 8,
                    "sparse": models.SparseVector(indices=[3], values=[1.0])},
            payload={"document_id": "doc-b", "embedding_hash": "h2"},
        ),
    ]
    qdrant_repo.upsert_points(points)
    assert qdrant_repo.count() == 2


def test_update_payload(qdrant_repo, settings):
    ensure_collection(qdrant_repo.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    pid = "00000000-0000-0000-0000-000000000010"
    qdrant_repo.upsert_points([models.PointStruct(
        id=pid, vector={"structured": [0.1]*8, "text": [0.2]*8,
                        "sparse": models.SparseVector(indices=[1], values=[1.0])},
        payload={"document_id": "doc-x", "embedding_hash": "h", "is_expired": False},
    )])
    qdrant_repo.update_payload(pid, {"is_expired": True, "salary_min": 5000})
    payload = qdrant_repo.get_point_payload(pid)
    assert payload["is_expired"] is True
    assert payload["salary_min"] == 5000


def test_delete_points(qdrant_repo, settings):
    ensure_collection(qdrant_repo.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    pid = "00000000-0000-0000-0000-000000000020"
    qdrant_repo.upsert_points([models.PointStruct(
        id=pid, vector={"structured": [0.1]*8, "text": [0.2]*8,
                        "sparse": models.SparseVector(indices=[1], values=[1.0])},
        payload={"document_id": "doc-d"},
    )])
    assert qdrant_repo.count() == 1
    qdrant_repo.delete_points([pid])
    assert qdrant_repo.count() == 0


def test_retrieve_payloads_batch(qdrant_repo, settings):
    ensure_collection(qdrant_repo.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    ids = [
        "00000000-0000-0000-0000-000000000030",
        "00000000-0000-0000-0000-000000000031",
    ]
    points = [
        models.PointStruct(id=ids[0],
                           vector={"structured": [0.1]*8, "text": [0.1]*8,
                                   "sparse": models.SparseVector(indices=[1], values=[1.0])},
                           payload={"document_id": "doc-30"}),
        models.PointStruct(id=ids[1],
                           vector={"structured": [0.2]*8, "text": [0.2]*8,
                                   "sparse": models.SparseVector(indices=[2], values=[1.0])},
                           payload={"document_id": "doc-31"}),
    ]
    qdrant_repo.upsert_points(points)
    out = qdrant_repo.retrieve_payloads(ids)
    assert out[ids[0]]["document_id"] == "doc-30"
    assert out[ids[1]]["document_id"] == "doc-31"


def test_list_point_ids_and_payloads(qdrant_repo, settings):
    ensure_collection(qdrant_repo.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    ids = [
        "00000000-0000-0000-0000-000000000040",
        "00000000-0000-0000-0000-000000000041",
    ]
    qdrant_repo.upsert_points([
        models.PointStruct(id=ids[0],
                           vector={"structured": [0.1]*8, "text": [0.1]*8,
                                   "sparse": models.SparseVector(indices=[1], values=[1.0])},
                           payload={"document_id": "a"}),
        models.PointStruct(id=ids[1],
                           vector={"structured": [0.2]*8, "text": [0.2]*8,
                                   "sparse": models.SparseVector(indices=[2], values=[1.0])},
                           payload={"document_id": "b"}),
    ])
    assert set(qdrant_repo.list_point_ids()) == set(ids)
    payloads = qdrant_repo.list_point_payloads()
    assert {p["document_id"] for p in payloads.values()} == {"a", "b"}


def test_health_reports_collection(qdrant_repo, settings):
    ensure_collection(qdrant_repo.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    h = qdrant_repo.health()
    assert h["ok"] is True
    assert h["collection_exists"] is True

# === embedding adapter + point builder ===
import pytest
from qdrant_client import models

from core.vector_store.contracts import PointRecord


def test_point_id_for_stable(embedding_adapter):
    a = embedding_adapter.point_id_for("doc-1")
    b = embedding_adapter.point_id_for("doc-1")
    assert a == b
    c = embedding_adapter.point_id_for("doc-2")
    assert a != c


def test_embedding_hash_changes_only_on_structured_or_text(embedding_adapter):
    ad = {"role_normalized": "eng", "text": "hello", "skills_required": ["py"]}
    h1 = embedding_adapter.embedding_hash(ad)
    # Changing salary (not in hash inputs) does not change hash.
    ad2 = dict(ad)
    ad2["salary_min"] = 999
    assert embedding_adapter.embedding_hash(ad2) == h1
    # Changing text changes hash.
    ad3 = dict(ad)
    ad3["text"] = "hello world"
    assert embedding_adapter.embedding_hash(ad3) != h1


def test_embed_ads_interleaved_and_paired(embedding_adapter):
    ads = [
        {"document_id": "d1", "role_normalized": "eng", "text": "hello",
         "skills_required": [], "skills_preferred": [], "tools": [], "ai_skills": []},
        {"document_id": "d2", "role_normalized": "dev", "text": "world",
         "skills_required": [], "skills_preferred": [], "tools": [], "ai_skills": []},
    ]
    pairs = embedding_adapter.embed_ads(ads)
    assert len(pairs) == 2
    s1, t1 = pairs[0]
    s2, t2 = pairs[1]
    assert len(s1) == 8 and len(t1) == 8
    assert len(s2) == 8 and len(t2) == 8
    # structured and text differ (different input text).
    assert s1 != t1
    # Different ads produce different vectors.
    assert s1 != s2


def test_embed_ads_empty_input_returns_empty(embedding_adapter):
    assert embedding_adapter.embed_ads([]) == []


def test_build_point_records_assigns_point_ids(embedding_adapter):
    ads = [
        {"document_id": "d1", "role_normalized": "eng", "text": "hello",
         "skills_required": [], "skills_preferred": [], "tools": [], "ai_skills": []},
    ]
    records = embedding_adapter.build_point_records(ads)
    assert len(records) == 1
    r = records[0]
    assert isinstance(r, PointRecord)
    assert r.point_id == embedding_adapter.point_id_for("d1")
    assert r.embedding_hash == embedding_adapter.embedding_hash(ads[0])


def test_point_builder_builds_point_with_sparse(point_builder):
    rec = PointRecord(
        point_id="00000000-0000-0000-0000-000000000001",
        document_id="d1",
        embedding_hash="h",
        structured_vector=[0.1] * 8,
        text_vector=[0.2] * 8,
        payload={"document_id": "d1", "role_normalized": "eng", "text": "hello world",
                 "skills_required": ["py"], "skills_preferred": [], "tools": [],
                 "ai_skills": [], "soft_skills": []},
    )
    point = point_builder.build_point(rec, avgdl=5.0)
    assert isinstance(point, models.PointStruct)
    assert set(point.vector.keys()) == {"structured", "text", "sparse"}
    assert point.payload["embedding_hash"] == "h"
    assert point.payload["document_id"] == "d1"
    # Sparse vector has indices/values from tokenization.
    assert len(point.vector["sparse"].indices) > 0


def test_point_builder_payload_only_returns_triplet(point_builder):
    rec = PointRecord(
        point_id="00000000-0000-0000-0000-000000000002",
        document_id="d2",
        embedding_hash="h2",
        structured_vector=[0.1] * 8,
        text_vector=[0.2] * 8,
        payload={"document_id": "d2", "role_normalized": "eng", "text": "hello",
                 "skills_required": [], "skills_preferred": [], "tools": [],
                 "ai_skills": [], "soft_skills": []},
    )
    pid, sparse, payload = point_builder.build_payload_only(rec, avgdl=3.0)
    assert pid == rec.point_id
    assert len(sparse.indices) > 0
    assert payload["embedding_hash"] == "h2"

# === sync state ===
import json

from core.vector_store.contracts import JobStatus, SyncMode
from core.vector_store.sync_state import SyncStateStore


def test_checkpoint_persists_and_loads(tmp_state_dir):
    s = SyncStateStore(tmp_state_dir)
    assert s.get_checkpoint() is None
    s.set_checkpoint(("2024-01-01T00:00:00Z", "doc-1"))
    # Reload from disk.
    s2 = SyncStateStore(tmp_state_dir)
    assert s2.get_checkpoint() == ("2024-01-01T00:00:00Z", "doc-1")


def test_clear_checkpoint(tmp_state_dir):
    s = SyncStateStore(tmp_state_dir)
    s.set_checkpoint(("2024-01-01T00:00:00Z", "doc-1"))
    s.clear_checkpoint()
    assert s.get_checkpoint() is None


def test_avgdl_persists(tmp_state_dir):
    s = SyncStateStore(tmp_state_dir)
    s.set_avgdl(12.5)
    assert SyncStateStore(tmp_state_dir).get_avgdl() == 12.5


def test_failed_docs_record_and_clear(tmp_state_dir):
    s = SyncStateStore(tmp_state_dir)
    s.record_failed(["doc-1", "doc-2"])
    s.record_failed(["doc-2", "doc-3"])
    assert set(s.get_failed_docs()) == {"doc-1", "doc-2", "doc-3"}
    s.clear_failed(["doc-2"])
    assert set(s.get_failed_docs()) == {"doc-1", "doc-3"}
    s.clear_failed()
    assert s.get_failed_docs() == []


def test_job_lifecycle(tmp_state_dir):
    s = SyncStateStore(tmp_state_dir)
    job = s.new_job(SyncMode.INCREMENTAL)
    assert job.status == JobStatus.RUNNING
    job.new = 5
    s.update_job(job)
    s.finish_job(job, JobStatus.SUCCESS)
    # Reload.
    s2 = SyncStateStore(tmp_state_dir)
    loaded = s2.get_job(job.job_id)
    assert loaded is not None
    assert loaded.status == JobStatus.SUCCESS
    assert loaded.new == 5
    assert loaded.finished_at is not None
    assert s2.last_success_at() == loaded.finished_at


def test_list_jobs_newest_first(tmp_state_dir):
    s = SyncStateStore(tmp_state_dir)
    j1 = s.new_job(SyncMode.INCREMENTAL)
    s.finish_job(j1, JobStatus.SUCCESS)
    j2 = s.new_job(SyncMode.FULL)
    s.finish_job(j2, JobStatus.PARTIAL)
    jobs = s.list_jobs(limit=10)
    assert jobs[0]["job_id"] == j2.job_id
    assert jobs[1]["job_id"] == j1.job_id


def test_corrupt_state_starts_fresh(tmp_state_dir):
    import os
    path = os.path.join(tmp_state_dir, "sync_state.json")
    with open(path, "w") as f:
        f.write("{not valid json")
    s = SyncStateStore(tmp_state_dir)
    assert s.get_checkpoint() is None
    assert s.get_failed_docs() == []

@pytest.mark.parametrize(
    "expected, actual, result",
    [
        ("ARRAY", "ARRAY", True),
        ("ARRAY", "jsonb", True),
        ("text", "text", True),
        ("bigint", "bigint", True),
        ("ARRAY", "text", False),
        ("jsonb", "ARRAY", False),
    ],
)
def test_matches_expected_type(expected, actual, result):
    assert _matches_expected_type(expected, actual) is result