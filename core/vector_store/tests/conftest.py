"""Shared test fixtures: in-memory Qdrant, fake psycopg, fake embedding adapter.

Everything is mock/in-memory per the project decision: no real Supabase,
Qdrant server, or embedding API is contacted.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

# Make the repo-style import path work in the sandbox.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# ---------------------------------------------------------------------------
# Deterministic fake embedding functions (mirror core/embedding contract).
# ---------------------------------------------------------------------------
ID_PREFIX = "fanoos/job/"
STRUCTURED_FIELDS = (
    ("Role", "role_normalized"),
    ("Seniority", "seniority"),
    ("Domain", "domain"),
    ("Required skills", "skills_required"),
    ("Preferred skills", "skills_preferred"),
    ("Tools", "tools"),
    ("AI skills", "ai_skills"),
)


def fake_point_id_for(document_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, ID_PREFIX + document_id))


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v).strip() for v in value if str(v).strip())
    return str(value).strip()


def fake_structured_text(ad: dict) -> str:
    lines = []
    for label, field in STRUCTURED_FIELDS:
        v = _as_text(ad.get(field))
        if v:
            lines.append(f"{label}: {v}")
    return "\n".join(lines)


def fake_full_text(ad: dict) -> str:
    return _as_text(ad.get("text"))


def fake_embedding_hash(ad: dict) -> str:
    data = json.dumps([fake_structured_text(ad), fake_full_text(ad)], ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Fake embedding client + functions bundle usable by EmbeddingAdapter.
# ---------------------------------------------------------------------------
class FakeEmbeddingClient:
    """Returns deterministic 8-dim vectors so tests are fast and stable."""

    dimension = 8

    def __init__(self) -> None:
        self.calls: int = 0
        self.sleeps: list[float] = []

    def embed(self, texts: list[str]) -> Any:
        self.calls += 1
        vectors = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            vec = [(b - 128) / 128.0 for b in h[: self.dimension]]
            vectors.append(vec)
        return type("R", (), {"vectors": vectors, "prompt_tokens": 10, "total_tokens": 10})()


class FakeFunctionsBundle:
    point_id_for = staticmethod(fake_point_id_for)
    build_embedding_hash = staticmethod(fake_embedding_hash)
    build_structured_text = staticmethod(fake_structured_text)
    build_full_text = staticmethod(fake_full_text)


# ---------------------------------------------------------------------------
# Fake sparse functions (mirror core/retrieval/lexical contract minimal).
# ---------------------------------------------------------------------------
import re
import zlib

_TOKEN = re.compile(r"\w+")


def fake_tokenize(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def fake_token_id(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF


def fake_document_text(payload: dict) -> str:
    parts = [payload.get("role_normalized") or "", payload.get("text") or ""]
    for key in ("skills_required", "skills_preferred", "tools", "ai_skills", "soft_skills"):
        v = payload.get(key) or []
        parts.append(" ".join(v) if isinstance(v, list) else str(v))
    return "\n".join(parts)


def fake_avg_doc_len(texts: list[str]) -> float:
    lengths = [len(fake_tokenize(t)) for t in texts]
    return (sum(lengths) / len(lengths)) if lengths else 1.0


K1 = 1.2
B = 0.75


def fake_doc_sparse(text: str, avgdl: float) -> models.SparseVector:
    tokens = fake_tokenize(text)
    norm = K1 * (1 - B + B * len(tokens) / max(avgdl, 1.0))
    weights: dict[int, float] = {}
    for tok, f in Counter(tokens).items():
        idx = fake_token_id(tok)
        weights[idx] = weights.get(idx, 0.0) + f * (K1 + 1) / (f + norm)
    return models.SparseVector(
        indices=list(weights), values=list(weights.values()),
    )


def fake_query_sparse(text: str) -> models.SparseVector:
    idx = sorted({fake_token_id(t) for t in fake_tokenize(text)})
    return models.SparseVector(indices=idx, values=[1.0] * len(idx))


class FakeSparseBundle:
    doc_sparse = staticmethod(fake_doc_sparse)
    document_text = staticmethod(fake_document_text)


# ---------------------------------------------------------------------------
# Fake psycopg connection backed by an in-memory dict of job_ads rows.
# ---------------------------------------------------------------------------
class _FakeCursor:
    def __init__(self, conn) -> None:
        self._conn = conn
        self.description: list[Any] = []
        self._rows: list[tuple] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self._rows, self.description = self._conn._execute(sql, params or ())

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows


class FakePgConn:
    """A minimal in-memory psycopg-like connection.

    Stores job_ads rows as dicts; understands the few SQL statements the
    repository issues (count, list ids, fetch batch, fetch one, health, schema).
    """

    def __init__(self, rows: list[dict] | None = None) -> None:
        # Store references (not copies) so tests can mutate fake_rows[i] and
        # have the change visible to the repository.
        self.rows: dict[str, dict] = {}
        for r in rows or []:
            self.rows[r["document_id"]] = r
        self.closed = False

    def cursor(self):
        return _FakeCursor(self)

    def close(self):
        self.closed = True

    def commit(self):
        pass

    def _execute(self, sql: str, params: tuple):
        sql_u = " ".join(sql.split())
        if sql_u.startswith("SELECT 1, count(*) FROM job_ads"):
            return [(1, len(self.rows))], [self._desc("ok", "count")]
        if sql_u.startswith("SELECT count(*) FROM job_ads WHERE updated_at >"):
            since = params[0]
            n = sum(1 for r in self.rows.values()
                    if _gt_iso(r.get("updated_at"), since))
            return [(n,)], [self._desc("count")]
        if sql_u.startswith("SELECT count(*) FROM job_ads"):
            return [(len(self.rows),)], [self._desc("count")]
        if sql_u.startswith("SELECT document_id FROM job_ads"):
            limit = params[0]
            offset = params[1]
            ordered = sorted(self.rows.values(), key=lambda r: (r["updated_at"], r["document_id"]))
            page = ordered[offset:offset + limit]
            return [(r["document_id"],) for r in page], [self._desc("document_id")]
        if sql_u.startswith("SELECT to_regclass"):
            return [("job_ads",)], [self._desc("regclass")]
        if sql_u.startswith("SELECT column_name, data_type, is_nullable"):
            # Return a fake but plausible schema for the four tables.
            table = params[0]
            cols = _FAKE_SCHEMA_COLUMNS.get(table, [])
            # Third element is is_nullable (True = nullable). information_schema
            # returns "YES"/"NO".
            return [(c, t, "YES" if nn else "NO") for c, t, nn in cols], \
                [self._desc("column_name"), self._desc("data_type"), self._desc("is_nullable")]
        # Fetch batch / fetch one — both use the big SELECT with skill subselects.
        if sql_u.startswith("SELECT"):
            return self._fetch(sql_u, params)
        return [], []

    def _fetch(self, sql: str, params: tuple):
        if "WHERE ja.document_id = %s" in sql:
            did = params[0]
            r = self.rows.get(did)
            if not r:
                return [], []
            row, desc = self._materialize(r)
            return [row], desc
        # fetch_batch: params = (since, since, cursor_ua, cursor_ua, cursor_did, limit)
        since = params[0]
        cursor_ua = params[2]
        cursor_did = params[4]
        limit = params[5]
        cur_dt = _parse_dt(cursor_ua) if cursor_ua is not None else None
        ordered = sorted(self.rows.values(), key=lambda r: (r["updated_at"], r["document_id"]))
        out = []
        for r in ordered:
            ua = r["updated_at"]
            if since is not None and not _gt_iso(ua, since):
                continue
            if cur_dt is not None:
                row_dt = _parse_dt(ua)
                # Advance: keep row only if (row_dt, did) > (cur_dt, cursor_did)
                if row_dt is not None:
                    if row_dt < cur_dt:
                        continue
                    if row_dt == cur_dt and r["document_id"] <= cursor_did:
                        continue
                else:
                    # Fall back to string compare if parsing failed.
                    if (ua, r["document_id"]) <= (str(cursor_ua), cursor_did):
                        continue
            out.append(r)
            if len(out) >= limit:
                break
        rows = []
        desc = None
        for r in out:
            row, d = self._materialize(r)
            if desc is None:
                desc = d
            rows.append(row)
        return rows, desc or []

    def _materialize(self, r: dict):
        # Return a tuple matching the SELECT column order, with skill arrays
        # reconstructed from the row's skill fields (already present as lists).
        cols = list(_JOB_AD_COLUMNS) + ["skills_required", "skills_preferred",
                                         "ai_skills", "tools", "soft_skills"]
        row = []
        for c in _JOB_AD_COLUMNS:
            row.append(r.get(c))
        row += [r.get("skills_required", []), r.get("skills_preferred", []),
                r.get("ai_skills", []), r.get("tools", []), r.get("soft_skills", [])]
        desc = [self._desc(c) for c in cols]
        return tuple(row), desc

    @staticmethod
    def _desc(name: str, _: str = "text"):
        class D:
            pass
        d = D()
        d.name = name
        return d


_FAKE_SCHEMA_COLUMNS = {
    "job_ads": [
        ("document_id", "character varying", False),
        ("collector", "character varying", False),
        ("source_type", "character varying", False),
        ("organization", "text", True),
        ("company_id", "bigint", True),
        ("role_title", "text", False),
        ("role_normalized", "text", False),
        ("domain", "text", False),
        ("seniority", "ARRAY", False),
        ("employment_type", "ARRAY", True),
        ("work_mode", "ARRAY", False),
        ("location", "text", True),
        ("experience_years_min", "integer", True),
        ("language", "ARRAY", False),
        ("salary_min", "bigint", True),
        ("salary_max", "bigint", True),
        ("salary_currency", "character varying", True),
        ("benefits", "ARRAY", False),
        ("education", "ARRAY", False),
        ("education_degree", "ARRAY", False),
        ("education_field", "ARRAY", False),
        ("military_service_requirement", "ARRAY", False),
        ("gender_requirement", "ARRAY", False),
        ("age_min", "integer", True),
        ("age_max", "integer", True),
        ("company_size_min", "integer", True),
        ("company_size_max", "integer", True),
        ("industry", "text", True),
        ("compensation_type", "text", True),
        ("internship_duration_months", "integer", True),
        ("source_date", "date", True),
        ("collected_at", "date", False),
        ("text", "text", False),
        ("content_hash", "character varying", False),
        ("evidence_notes", "ARRAY", False),
        ("candidate_new_skill", "ARRAY", False),
        ("version", "character varying", False),
        ("source_url", "text", True),
        ("is_expired", "boolean", False),
        ("updated_at", "timestamp with time zone", False),
    ],
    "companies": [("id", "bigint", False), ("canonical_name", "text", False)],
    "skills": [("id", "bigint", False), ("canonical_name", "text", False)],
    "job_skills": [
        ("job_id", "character varying", False),
        ("skill_id", "bigint", False),
        ("relation_type", "character varying", False),
    ],
}

_JOB_AD_COLUMNS = (
    "document_id", "collector", "source_type", "organization",
    "role_title", "role_normalized", "domain",
    "seniority", "employment_type", "work_mode", "location",
    "experience_years_min", "language",
    "salary_min", "salary_max", "salary_currency",
    "benefits", "education", "education_degree", "education_field",
    "military_service_requirement", "gender_requirement",
    "age_min", "age_max", "company_size_min", "company_size_max",
    "industry", "compensation_type", "internship_duration_months",
    "source_date", "collected_at", "text", "content_hash",
    "version", "source_url", "is_expired", "updated_at",
)


def _gt_iso(a: str | None, b: Any) -> bool:
    if a is None:
        return False
    if b is None:
        return True
    a_dt = _parse_dt(a)
    b_dt = _parse_dt(b)
    if a_dt is not None and b_dt is not None:
        return a_dt > b_dt
    return str(a) > str(b)


def _parse_dt(v: Any):
    if v is None:
        return None
    if isinstance(v, datetime):
        dt = v
    else:
        try:
            dt = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def tmp_state_dir(tmp_path):
    d = tmp_path / "vs_state"
    d.mkdir()
    return str(d)


@pytest.fixture
def settings(tmp_state_dir):
    from core.vector_store.settings import VectorStoreSettings
    return VectorStoreSettings(
        env="testing",
        database_url="postgresql://fake",
        qdrant_collection="jobs_test",
        embedding_dimension=8,
        batch_size=4,
        state_dir=tmp_state_dir,
        log_dir=str(Path(tmp_state_dir) / "logs"),
        admin_api_token="test-token",
    )


@pytest.fixture
def fake_rows():
    """Five synthetic job_ads rows with different update times."""
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(5):
        rows.append({
            "document_id": f"doc-{i}",
            "collector": "test",
            "source_type": "job_posting",
            "organization": f"Company {i}",
            "role_title": f"Engineer {i}",
            "role_normalized": "data engineer",
            "domain": "data",
            "seniority": ["senior"] if i % 2 else ["mid"],
            "employment_type": ["full_time"],
            "work_mode": ["remote"],
            "location": "Tehran",
            "experience_years_min": 3,
            "language": ["en"],
            "salary_min": 1000 + i,
            "salary_max": 2000 + i,
            "salary_currency": "USD",
            "benefits": [],
            "education": [],
            "education_degree": [],
            "education_field": [],
            "military_service_requirement": [],
            "gender_requirement": [],
            "age_min": None,
            "age_max": None,
            "company_size_min": None,
            "company_size_max": None,
            "industry": "tech",
            "compensation_type": None,
            "internship_duration_months": None,
            "source_date": None,
            "collected_at": "2024-01-01",
            "text": f"This is job ad number {i} for a data engineer role.",
            "content_hash": hashlib.sha256(f"hash-{i}".encode()).hexdigest(),
            "version": "v2",
            "source_url": f"https://example.com/{i}",
            "is_expired": i == 4,  # last one expired
            "updated_at": (base + timedelta(hours=i)).isoformat(),
            "skills_required": ["python", "sql"],
            "skills_preferred": ["spark"],
            "ai_skills": [],
            "tools": ["git"],
            "soft_skills": ["communication"],
        })
    return rows


@pytest.fixture
def fake_pg(settings, fake_rows):
    """A PostgresRepository backed by an in-memory fake connection."""
    from core.vector_store.postgres_repo import PostgresRepository
    conn_holder = {"conn": FakePgConn(fake_rows)}
    def factory():
        return conn_holder["conn"]
    repo = PostgresRepository(settings, conn_factory=factory)
    repo._conn_factory = factory  # type: ignore[attr-defined]
    # Patch the _conn context manager to use the factory.
    return repo


@pytest.fixture
def qdrant_client(settings):
    client = QdrantClient(location=":memory:")
    yield client
    try:
        client.close()
    except Exception:
        pass


@pytest.fixture
def qdrant_repo(settings, qdrant_client):
    from core.vector_store.qdrant_repo import QdrantRepository
    return QdrantRepository(settings, client=qdrant_client)


@pytest.fixture
def embedding_adapter(settings):
    from core.vector_store.embedding_adapter import EmbeddingAdapter
    client = FakeEmbeddingClient()
    fns = FakeFunctionsBundle()
    return EmbeddingAdapter(settings, client=client, functions=fns)


@pytest.fixture
def point_builder():
    from core.vector_store.embedding_adapter import PointBuilder
    return PointBuilder(sparse_functions=FakeSparseBundle())


@pytest.fixture
def state_store(settings):
    from core.vector_store.sync_state import SyncStateStore
    return SyncStateStore(settings.state_dir)


@pytest.fixture
def manager(settings, fake_pg, qdrant_repo, embedding_adapter, point_builder, state_store):
    from core.vector_store.manager import VectorStoreManager
    return VectorStoreManager(
        settings, pg_repo=fake_pg, qdrant_repo=qdrant_repo,
        embedding_adapter=embedding_adapter, point_builder=point_builder,
        state_store=state_store,
    )
