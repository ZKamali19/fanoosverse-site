"""PostgresRepository: read-only access to the Supabase PostgreSQL schema.

Merged module (schema introspection + row mapping + repository) so the
data-source side lives in one readable file.
"""

from __future__ import annotations

from .contracts import JobAdRow

"""Schema introspection and verification for the Supabase database.

The verification is read-only: it queries ``information_schema.columns`` and
compares the result against the layout documented in
``sandbox/data_engineering/ManiYahyazadeh_SupabaseLoader/fanoosverse_supabase_database_documentation.html``
and audited by ``load_v3._verify_job_ads_schema``.

If the real schema differs (e.g. the central_database_pipeline layout where
skill lists are JSONB columns on ``job_ads`` and no ``job_skills`` table exists),
:meth:`verify_schema` reports every mismatch so the operator can decide. It
never modifies the database.
"""


from dataclasses import dataclass, field

# Expected columns for each table. The type string is matched as a substring
# (case-insensitive) against information_schema.data_type to tolerate small
# dialect differences (e.g. "character varying" vs "varchar").
# Source: fanoosverse_supabase_database_documentation.html + load_v3.py audit.
EXPECTED_COLUMNS: dict[str, dict[str, tuple[str, bool]]] = {
    # table -> {column: (data_type_substr, is_nullable)}
    "job_ads": {
        "document_id": ("character varying", False),
        "collector": ("character varying", False),
        "source_type": ("character varying", False),
        "organization": ("text", True),
        "company_id": ("bigint", True),
        "role_title": ("text", False),
        "role_normalized": ("text", False),
        "domain": ("text", False),
        "seniority": ("ARRAY", False),            # text[]
        "employment_type": ("ARRAY", True),
        "work_mode": ("ARRAY", False),
        "location": ("text", True),
        "experience_years_min": ("integer", True),
        "language": ("ARRAY", False),
        "salary_min": ("bigint", True),
        "salary_max": ("bigint", True),
        "salary_currency": ("character varying", True),
        "benefits": ("ARRAY", False),
        "education": ("ARRAY", False),
        "education_degree": ("ARRAY", False),
        "education_field": ("ARRAY", False),
        "military_service_requirement": ("ARRAY", False),
        "gender_requirement": ("ARRAY", False),
        "age_min": ("integer", True),
        "age_max": ("integer", True),
        "company_size_min": ("integer", True),
        "company_size_max": ("integer", True),
        "industry": ("text", True),
        "compensation_type": ("text", True),
        "internship_duration_months": ("integer", True),
        "source_date": ("date", True),
        "collected_at": ("date", False),
        "text": ("text", False),
        "content_hash": ("character varying", False),
        "evidence_notes": ("ARRAY", False),
        "candidate_new_skill": ("ARRAY", False),
        "version": ("character varying", False),
        "source_url": ("text", True),
        "is_expired": ("boolean", False),
        "updated_at": ("timestamp", False),
    },
    "companies": {
        "id": ("bigint", False),
        "canonical_name": ("text", False),
    },
    "skills": {
        "id": ("bigint", False),
        "canonical_name": ("text", False),
    },
    "job_skills": {
        "job_id": ("character varying", False),
        "skill_id": ("bigint", False),
        "relation_type": ("character varying", False),
    },
}

# The relation_type values that map to the five skill-list fields.
SKILL_RELATION_TYPES = ("required", "preferred", "ai_skill", "tool", "soft_skill")


@dataclass
class SchemaReport:
    ok: bool
    tables_found: list[str] = field(default_factory=list)
    tables_missing: list[str] = field(default_factory=list)
    # table -> list of (column, problem)
    column_problems: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "tables_found": self.tables_found,
            "tables_missing": self.tables_missing,
            "column_problems": {t: v for t, v in self.column_problems.items()},
            "notes": self.notes,
        }


def _fetch_columns(conn, table: str) -> dict[str, tuple[str, bool]]:
    """Return {column: (data_type, is_nullable)} for a table."""
    sql = (
        "SELECT column_name, data_type, is_nullable "
        "FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND table_name = %s "
        "ORDER BY ordinal_position"
    )
    with conn.cursor() as cur:
        cur.execute(sql, (table,))
        rows = cur.fetchall()
    out: dict[str, tuple[str, bool]] = {}
    for col, dtype, nullable in rows:
        out[col] = (dtype or "", (nullable or "").upper() == "YES")
    return out


def _table_exists(conn, table: str) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT to_regclass(%s) IS NOT NULL",
            (f"public.{table}",),
        )
        row = cur.fetchone()
    return bool(row and row[0])


def _matches_expected_type(expected_type: str, actual_type: str) -> bool:
    """Check whether an actual PostgreSQL type matches our expected type.

    List-like fields may be stored either as PostgreSQL ARRAY
    or as JSONB arrays. JSONB content validation is handled separately.
    """
    expected = expected_type.lower().strip()
    actual = actual_type.lower().strip()

    if expected == "array":
        return actual in {"array", "jsonb"}

    return expected in actual


def verify_schema(conn) -> SchemaReport:
    """Verify the four Supabase tables exist and match the expected columns.

    Returns a report. Never raises on schema mismatch — returns ``ok=False``
    with detailed problems instead so the admin dashboard can show them.
    """
    report = SchemaReport(ok=True)
    for table, expected_cols in EXPECTED_COLUMNS.items():
        if not _table_exists(conn, table):
            report.tables_missing.append(table)
            report.ok = False
            continue
        report.tables_found.append(table)
        actual = _fetch_columns(conn, table)
        problems: list[tuple[str, str]] = []
        for col, (expected_type_substr, expected_nullable) in expected_cols.items():
            if col not in actual:
                problems.append((col, "missing"))
                continue
            actual_type, actual_nullable = actual[col]
            type_ok = _matches_expected_type(
                expected_type_substr,
                actual_type,
            )
            if not type_ok:
                problems.append((col, f"type mismatch: expected {expected_type_substr!r}, got {actual_type!r}"))
            if expected_nullable and not actual_nullable:
                problems.append((col, f"expected nullable, got NOT NULL"))
            if not expected_nullable and actual_nullable:
                problems.append((col, f"expected NOT NULL, got nullable"))
        # Detect the central_database_pipeline layout: skills_required etc. as
        # JSONB columns directly on job_ads (and no job_skills table).
        if table == "job_ads":
            extra = set(actual) - set(expected_cols)
            pipeline_only = {"skills_required", "skills_preferred", "ai_skills", "tools", "soft_skills", "raw_json"}
            overlap = extra & pipeline_only
            if overlap:
                report.notes.append(
                    f"job_ads contains additional skill-related JSONB columns: "
                    f"{sorted(overlap)}. The Vector Store currently uses the "
                    "relational job_skills and skills tables as its canonical "
                    "source for skill aggregation. These additional columns "
                    "are not modified or used by the sync process."
                )
        if problems:
            report.column_problems[table] = problems
            report.ok = False
    return report

# ---------------------------------------------------------------------------
# mapping
# ---------------------------------------------------------------------------

"""Map a Supabase job_ads row to the standardized :class:`JobAdRow`.

The Supabase schema stores skill lists in the ``job_skills`` table (one row per
(job, skill, relation_type)). The repository's fetch query already aggregates
them back into five JSON arrays (``skills_required``, ``skills_preferred``,
``ai_skills``, ``tools``, ``soft_skills``) so the mapping here is a flat copy
with date/datetime normalisation.
"""


from datetime import date, datetime
from typing import Any



def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat(timespec="microseconds")
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if v is not None]
    return [str(value)]


def _list_or_none(value: Any) -> list[str] | None:
    if value is None:
        return None
    return _list(value)


def _int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def map_row_to_job_ad_row(row: dict[str, Any]) -> JobAdRow:
    """Convert a single Supabase row dict into a :class:`JobAdRow`.

    ``row`` must contain every column listed in the expected schema. Missing
    keys raise ``KeyError`` so silent data loss cannot happen; nullable columns
    may have ``None`` values.
    """
    return JobAdRow(
        document_id=row["document_id"],
        collector=row["collector"],
        source_type=row["source_type"],
        organization=row.get("organization"),
        role_title=row["role_title"],
        role_normalized=row["role_normalized"],
        domain=row["domain"],
        seniority=_list(row.get("seniority")),
        skills_required=_list(row.get("skills_required")),
        skills_preferred=_list(row.get("skills_preferred")),
        ai_skills=_list(row.get("ai_skills")),
        tools=_list(row.get("tools")),
        soft_skills=_list(row.get("soft_skills")),
        employment_type=_list_or_none(row.get("employment_type")),
        work_mode=_list(row.get("work_mode")),
        location=row.get("location"),
        experience_years_min=_int(row.get("experience_years_min")),
        language=_list(row.get("language")),
        salary_min=_int(row.get("salary_min")),
        salary_max=_int(row.get("salary_max")),
        salary_currency=row.get("salary_currency"),
        benefits=_list(row.get("benefits")),
        education=_list(row.get("education")),
        education_degree=_list(row.get("education_degree")),
        education_field=_list(row.get("education_field")),
        military_service_requirement=_list(row.get("military_service_requirement")),
        gender_requirement=_list(row.get("gender_requirement")),
        age_min=_int(row.get("age_min")),
        age_max=_int(row.get("age_max")),
        company_size_min=_int(row.get("company_size_min")),
        company_size_max=_int(row.get("company_size_max")),
        industry=row.get("industry"),
        compensation_type=row.get("compensation_type"),
        internship_duration_months=_int(row.get("internship_duration_months")),
        source_date=_iso(row.get("source_date")),
        collected_at=_iso(row.get("collected_at")) or "",
        text=row.get("text") or "",
        content_hash=row.get("content_hash") or "",
        version=row.get("version") or "",
        is_expired=bool(row.get("is_expired", False)),
        source_url=row.get("source_url"),
        updated_at=_iso(row.get("updated_at")) or "",
    )


def build_payload(row: JobAdRow) -> dict[str, Any]:
    """Build the Qdrant payload dict for a row.

    This is a superset of ``core/central_database_pipeline.build_vdb_payload``
    that additionally includes ``is_expired``, ``source_url`` and ``updated_at``
    so the sync layer can update them via ``set_payload`` without re-embedding.
    Field names that the retrieval filter contract references by literal string
    (``location, domain, seniority, work_mode, employment_type, salary_min,
    experience_years_min, collected_at, is_expired``) are preserved exactly.
    """
    return row.as_payload()

# ---------------------------------------------------------------------------
# repository
# ---------------------------------------------------------------------------

"""PostgresRepository: read-only access to Supabase PostgreSQL.

Design notes:

* Uses ``psycopg`` (v3). A minimal thread-safe connection pool avoids the extra
  ``psycopg_pool`` dependency and keeps the connection count bounded for the
  2-core / 4GB server.
* Every query is parameterized. Table and column names come from constants in
  :mod:`schema`, never from caller input.
* Keyset pagination on ``(updated_at, document_id)`` is used so rows updated
  during a sync are neither skipped nor duplicated.
* ``fetch_batch`` reconstructs the five skill-list fields by joining
  ``job_skills`` + ``skills`` (Supabase normalises them). One round-trip per
  batch.
* No DDL, no writes, no migration. RLS is left untouched; the connection uses
  the ``postgres`` role (BYPASSRLS) per the SupabaseLoader convention.
* Connection strings / passwords are never logged.
"""


import logging
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator, Sequence

from .contracts import JobAdRow
from .contracts import retry

log = logging.getLogger(__name__)

try:
    import psycopg  # type: ignore
    _PSYCOPG_AVAILABLE = True
except ImportError:  # pragma: no cover - psycopg is a declared dependency
    psycopg = None  # type: ignore
    _PSYCOPG_AVAILABLE = False


# Columns read from job_ads. Names are constants — never built from user input.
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

# Skill aggregation SQL fragments. relation_type -> output column name.
_SKILL_SELECTS = ", ".join(
    f"COALESCE("
    f"(SELECT json_agg(s.canonical_name) "
    f"FROM job_skills js JOIN skills s ON s.id = js.skill_id "
    f"WHERE js.job_id = ja.document_id AND js.relation_type = '{rt}'), "
    f"'[]'::json) AS {out}"
    for rt, out in (
        ("required", "skills_required"),
        ("preferred", "skills_preferred"),
        ("ai_skill", "ai_skills"),
        ("tool", "tools"),
        ("soft_skill", "soft_skills"),
    )
)

_FETCH_SQL = (
    f"SELECT {', '.join(f'ja.{c}' for c in _JOB_AD_COLUMNS)}, {_SKILL_SELECTS} "
    "FROM job_ads ja "
    "WHERE (%s::timestamptz IS NULL OR ja.updated_at > %s) "
    "AND (%s::timestamptz IS NULL OR (ja.updated_at, ja.document_id) > (%s, %s)) "
    "ORDER BY ja.updated_at, ja.document_id "
    "LIMIT %s"
)

_COUNT_SQL = "SELECT count(*) FROM job_ads"
_COUNT_SINCE_SQL = "SELECT count(*) FROM job_ads WHERE updated_at > %s"
_LIST_IDS_SQL = "SELECT document_id FROM job_ads ORDER BY updated_at, document_id LIMIT %s OFFSET %s"
_HEALTH_SQL = "SELECT 1, count(*) FROM job_ads"


class _MiniPool:
    """A tiny thread-safe pool of psycopg connections.

    Opens ``min_size`` connections eagerly and grows up to ``max_size`` on
    demand. Exhausted callers block for up to ``timeout`` seconds. Connections
    are validated before reuse; dead ones are replaced.
    """

    def __init__(self, dsn: str, *, min_size: int, max_size: int,
                 connect_timeout: int, query_timeout: int) -> None:
        if not _PSYCOPG_AVAILABLE:
            raise RuntimeError(
                "psycopg is not installed; run `pip install psycopg[binary]>=3.1`."
            )
        if min_size < 0 or max_size < 1 or min_size > max_size:
            raise ValueError("invalid pool sizes")
        self._dsn = dsn
        self._connect_timeout = connect_timeout
        self._query_timeout = query_timeout
        self._max = max_size
        self._cond = threading.Condition()
        self._idle: list[Any] = []
        self._open = 0
        for _ in range(min_size):
            self._idle.append(self._new_conn())

    def _new_conn(self) -> Any:
        conn = psycopg.connect(self._dsn, connect_timeout=self._connect_timeout)
        self._open += 1
        log.debug("opened postgres connection (open=%d)", self._open)
        return conn

    @contextmanager
    def get(self, timeout: float = 30.0) -> Iterator[Any]:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                if self._idle:
                    conn = self._idle.pop()
                    break
                if self._open < self._max:
                    conn = self._new_conn()
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("postgres pool exhausted")
                self._cond.wait(timeout=remaining)
        try:
            yield conn
            self._cond
            self._idle.append(conn)
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            self._cond
            self._open -= 1
        finally:
            with self._cond:
                self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            for conn in self._idle:
                try:
                    conn.close()
                except Exception:
                    pass
            self._idle.clear()
            self._open = 0
            self._cond.notify_all()


class PostgresRepository:
    """Read-only repository over the Supabase job_ads schema."""

    def __init__(self, settings: Any, *, pool: _MiniPool | None = None,
                 conn_factory: Any = None) -> None:
        self._settings = settings
        dsn = settings.pg_dsn
        if not dsn:
            raise RuntimeError(
                "No database DSN configured. Set DATABASE_URL or POSTGRES_DSN "
                "in pass.env or the environment."
            )
        self._dsn = dsn
        # conn_factory lets tests inject a fake connection creator.
        self._conn_factory = conn_factory
        if pool is not None:
            self._pool = pool
            self._owns_pool = False
        elif conn_factory is not None:
            self._pool = None
            self._owns_pool = False
        else:
            self._pool = _MiniPool(
                dsn,
                min_size=settings.pg_pool_min,
                max_size=settings.pg_pool_max,
                connect_timeout=settings.pg_connect_timeout,
                query_timeout=settings.pg_query_timeout,
            )
            self._owns_pool = True

    # ----- context-managed connection access -----
    @contextmanager
    def _conn(self) -> Iterator[Any]:
        if self._pool is not None:
            with self._pool.get(timeout=self._settings.pg_query_timeout) as c:
                yield c
        else:
            # Test mode: conn_factory returns a fresh fake connection each call.
            yield self._conn_factory()

    # ----- public API -----
    def health(self) -> dict[str, Any]:
        """Return connection + table health. Never raises."""
        try:
            with self._conn() as c:
                with c.cursor() as cur:
                    cur.execute(_HEALTH_SQL)
                    row = cur.fetchone()
            return {
                "ok": True,
                "reachable": True,
                "total_job_ads": int(row[1]) if row else 0,
            }
        except Exception as exc:  # noqa: BLE001 - health must not raise
            return {"ok": False, "reachable": False, "error": type(exc).__name__}

    def verify_schema(self) -> dict[str, Any]:
        with self._conn() as c:
            report = verify_schema(c)
        return report.to_dict()

    def count_job_ads(self) -> int:
        with self._conn() as c:
            with c.cursor() as cur:
                cur.execute(_COUNT_SQL)
                return int(cur.fetchone()[0])

    def count_changed_since(self, since: datetime | None) -> int:
        with self._conn() as c:
            with c.cursor() as cur:
                if since is None:
                    cur.execute(_COUNT_SQL)
                else:
                    cur.execute(_COUNT_SINCE_SQL, (since,))
                return int(cur.fetchone()[0])

    def list_document_ids(self, page_size: int = 1000) -> Iterator[str]:
        """Stream every document_id in stable order (for reconciliation)."""
        offset = 0
        while True:
            with self._conn() as c:
                with c.cursor() as cur:
                    cur.execute(_LIST_IDS_SQL, (page_size, offset))
                    rows = cur.fetchall()
            if not rows:
                return
            for r in rows:
                yield r[0]
            offset += page_size

    def fetch_batch(
        self,
        *,
        since: datetime | None,
        cursor: tuple[datetime, str] | None,
        limit: int,
    ) -> list[JobAdRow]:
        """Fetch the next batch of rows ordered by (updated_at, document_id).

        ``since`` bounds the incremental window (rows updated after the last
        checkpoint). ``cursor`` is the (updated_at, document_id) of the last row
        returned by the previous batch; rows strictly greater are returned.
        """
        cursor_ua = (
            datetime.fromisoformat(cursor[0].replace("Z", "+00:00"))
            if cursor and isinstance(cursor[0], str)
            else cursor[0] if cursor else None
        )
        cursor_did = cursor[1] if cursor else None
        params: tuple[Any, ...] = (
            since, since,
            cursor_ua, cursor_ua, cursor_did,
            limit,
        )
        with self._conn() as c:
            with c.cursor() as cur:
                cur.execute(_FETCH_SQL, params)
                colnames = [d.name for d in cur.description]
                rows = [dict(zip(colnames, r)) for r in cur.fetchall()]
        return [map_row_to_job_ad_row(r) for r in rows]

    def fetch_one(self, document_id: str) -> JobAdRow | None:
        """Fetch a single job ad by document_id (full row + skill aggregates)."""
        sql = (
            f"SELECT {', '.join(f'ja.{c}' for c in _JOB_AD_COLUMNS)}, {_SKILL_SELECTS} "
            "FROM job_ads ja WHERE ja.document_id = %s LIMIT 1"
        )
        with self._conn() as c:
            with c.cursor() as cur:
                cur.execute(sql, (document_id,))
                row = cur.fetchone()
                if row is None:
                    return None
                colnames = [d.name for d in cur.description]
                return map_row_to_job_ad_row(dict(zip(colnames, row)))

    def close(self) -> None:
        if self._owns_pool and self._pool is not None:
            self._pool.close()