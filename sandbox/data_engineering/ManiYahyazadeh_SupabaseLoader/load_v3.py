#!/usr/bin/env python3
"""
load_v3.py - Fanoosverse V3 dataset loader (Production-grade).

Reads a JSONL file of normalized JobAd records (version v3) and loads them into
the Fanoosverse Supabase PostgreSQL database, which has four relational tables:

    companies  1 -- N  job_ads  1 -- N  job_skills  N -- 1  skills

Modes
-----
* Dry-run (default): validation, schema audit and collision detection only.
  No rows are written. The session is opened in READ ONLY mode to guarantee
  that no DML/DDL can occur even accidentally.

* Real load: enabled with --load. All writes happen in a single atomic
  transaction (BEGIN ... COMMIT). On any error the whole transaction is
  rolled back, so the database never ends up in a half-loaded state.

Idempotency
-----------
Re-running with the same dataset never creates duplicate rows and re-syncs
the job_skills relations of every job ad. Two columns of `job_ads`
(`source_url` and `is_expired`) are intentionally never written by this
loader, so values set by other parts of the system are preserved across runs.

Security
--------
* The connection string is read from a local `pass.env` file (via python-dotenv).
* Secrets are never printed to stdout, stderr, logs, reports or errors.
* RLS status, policies and database permissions are never modified.

Usage
-----
    # Dry-run (default): validation + audit, no DB changes
    python load_v3.py
    python load_v3.py --file /path/to/data.jsonl
    python load_v3.py --report-file dry_run_report.json

    # Real load
    python load_v3.py --load
    python load_v3.py --file /path/to/data.jsonl --load

References
----------
* Spec: writing-block.md (project spec, see README)
* DB documentation: fanoosverse_supabase_database_documentation.html
* Pydantic source schema: sandbox/data_engineering/ManiYahyazadeh_DataExtractionPipeline/schema.py
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dotenv is a hard requirement in requirements.txt
    def load_dotenv(*_a: Any, **_k: Any) -> None:  # type: ignore[misc]
        raise RuntimeError("python-dotenv is required. Install it via requirements.txt.")


# ============================================================================
# Constants and configuration
# ============================================================================

LOGGER_NAME = "fanoos.loader"
DEFAULT_DATA_FILE_NAME = "main-processed-normalized-v3.final.jsonl"
DEFAULT_ENV_FILE = "pass.env"

# Five skill categories in the JSONL -> relation_type values in job_skills.
# (jsonl_field, relation_type)
SKILL_FIELDS: tuple[tuple[str, str], ...] = (
    ("skills_required", "required"),
    ("skills_preferred", "preferred"),
    ("ai_skills", "ai_skill"),
    ("tools", "tool"),
    ("soft_skills", "soft_skill"),
)

RELATION_TYPES: tuple[str, ...] = tuple(r for _, r in SKILL_FIELDS)

# Valid enum values (mirrors schema.py exactly; the spec warns the schema may
# add more values, so these are kept as ALLOW sets, not exclusive allowlists).
ENUM_VALUES: dict[str, frozenset[str]] = {
    "source_type": frozenset({"job_posting"}),
    "employment_type": frozenset(
        {"full_time", "part_time", "contract", "internship", "project_based"}
    ),
    "work_mode": frozenset({"onsite", "remote", "hybrid", "unknown"}),
    "gender_requirement": frozenset({"any", "male", "female"}),
    "military_service_requirement": frozenset(
        {
            "any",
            "completed_only",
            "completed_or_exempt",
            "exempt_only",
            "deferment_accepted",
            "pending_accepted",
            "amriyeh_offered",
        }
    ),
    "education_degree": frozenset(
        {
            "any",
            "secondary",
            "post_secondary",
            "associate",
            "bachelor",
            "master",
            "doctorate",
            "professional_doctorate",
        }
    ),
}

# Fields whose JSONL value is a list[str] and whose DB column is text[].
ARRAY_FIELDS: tuple[str, ...] = (
    "seniority",
    "skills_required",
    "skills_preferred",
    "ai_skills",
    "tools",
    "soft_skills",
    "employment_type",  # list[Enum] | None, also text[] in DB
    "work_mode",
    "language",
    "benefits",
    "education",
    "education_degree",
    "education_field",
    "military_service_requirement",
    "gender_requirement",
    "evidence_notes",
    "candidate_new_skill",
)

# Fields whose JSONL value is a scalar that may be null.
SCALAR_OPTIONAL_FIELDS: tuple[str, ...] = (
    "organization",
    "location",
    "experience_years_min",
    "salary_min",
    "salary_max",
    "salary_currency",
    "age_min",
    "age_max",
    "company_size_min",
    "company_size_max",
    "industry",
    "compensation_type",
    "internship_duration_months",
    "source_date",
)

# Date columns whose JSONL value is an ISO date string.
DATE_FIELDS: tuple[str, ...] = ("source_date", "collected_at")

# Required (NOT NULL) scalar fields of a JobAd in the JSONL.
REQUIRED_FIELDS: tuple[str, ...] = (
    "document_id",
    "collector",
    "source_type",
    "role_title",
    "role_normalized",
    "domain",
    "seniority",
    "skills_required",
    "skills_preferred",
    "ai_skills",
    "tools",
    "soft_skills",
    "work_mode",
    "language",
    "benefits",
    "education",
    "education_degree",
    "education_field",
    "military_service_requirement",
    "gender_requirement",
    "collected_at",
    "text",
    "content_hash",
    "evidence_notes",
    "candidate_new_skill",
    "version",
)

# Full list of fields the loader expects in a JSONL record (allowed set).
ALLOWED_FIELDS: frozenset[str] = frozenset(
    list(REQUIRED_FIELDS)
    + list(SCALAR_OPTIONAL_FIELDS)
    + list(ARRAY_FIELDS)
    + ["employment_type"]  # already in ARRAY_FIELDS but list(...)+ avoids dupes; harmless
)

# job_ads columns written by the loader (excludes source_url, is_expired,
# updated_at — those are managed by the database / other parts of the system).
JOB_AD_INSERT_COLUMNS: tuple[str, ...] = (
    "document_id",
    "collector",
    "source_type",
    "organization",
    "company_id",
    "role_title",
    "role_normalized",
    "domain",
    "seniority",
    "employment_type",
    "work_mode",
    "location",
    "experience_years_min",
    "language",
    "salary_min",
    "salary_max",
    "salary_currency",
    "benefits",
    "education",
    "education_degree",
    "education_field",
    "military_service_requirement",
    "gender_requirement",
    "age_min",
    "age_max",
    "company_size_min",
    "company_size_max",
    "industry",
    "compensation_type",
    "internship_duration_months",
    "source_date",
    "collected_at",
    "text",
    "content_hash",
    "evidence_notes",
    "candidate_new_skill",
    "version",
)
# Columns to update on conflict (everything except the primary key and the
# preserved columns source_url, is_expired; updated_at is set to NOW()).
JOB_AD_UPDATE_COLUMNS: tuple[str, ...] = tuple(
    c for c in JOB_AD_INSERT_COLUMNS if c != "document_id"
)

EXPECTED_TABLES: tuple[str, ...] = ("companies", "job_ads", "skills", "job_skills")

CONTENT_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


# ============================================================================
# Errors
# ============================================================================


class LoaderError(Exception):
    """Base error for the loader. Message is safe to print (no secrets)."""


class ValidationErrorList(LoaderError):
    """Raised when JSONL validation fails. Holds a list of (line, doc_id, field, reason)."""

    def __init__(self, errors: list[dict[str, Any]]):
        self.errors = errors
        super().__init__(f"Validation failed with {len(errors)} error(s).")


class SchemaAuditError(LoaderError):
    """Raised when the live database schema does not match the expected layout."""


class CollisionError(LoaderError):
    """Raised when a content_hash in the dataset collides with a different document_id."""


class DatabaseConnectionError(LoaderError):
    """Raised when the connection or role audit fails."""


# ============================================================================
# Logging setup
# ============================================================================


def _redact(text: str) -> str:
    """Best-effort redaction of anything that looks like a libpq DSN or a token."""
    if not text:
        return text
    return re.sub(
        r"(?i)(postgresql://|postgres://)[^\s]+",
        "<REDACTED_DSN>",
        text,
    )


class RedactingFormatter(logging.Formatter):
    """Log formatter that scrubs DSNs and secret-looking substrings."""

    _SECRET_KEYS = ("database_url", "password", "dsn", "secret", "token", "apikey")

    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        msg = _redact(msg)
        # Also avoid accidentally leaking env-like key=value pairs.
        for k in self._SECRET_KEYS:
            pattern = re.compile(rf"(?i){k}\s*=\s*[^\s,;]+")
            msg = pattern.sub(f"{k}=<REDACTED>", msg)
        return msg


def setup_logging(level: str = "INFO") -> logging.Logger:
    log = logging.getLogger(LOGGER_NAME)
    if log.handlers:
        # already configured
        return log
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        RedactingFormatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    )
    log.addHandler(handler)
    log.setLevel(getattr(logging, level.upper(), logging.INFO))
    log.propagate = False
    return log


# ============================================================================
# Normalization (conservative)
# ============================================================================

_WS_RE = re.compile(r"\s+")


def normalize_text(value: str | None) -> str | None:
    """
    Conservative name normalization.

    Only three operations, in this exact order:
      1. Unicode NFC normalization (canonical decomposition + composition).
      2. Strip leading/trailing whitespace.
      3. Collapse internal whitespace runs into a single space.

    The function deliberately does NOT do case folding, transliteration,
    fuzzy matching, alias detection or any semantic merging. Two names that
    differ only by whitespace or NFC form are treated as the same name; two
    names that differ in any other way are treated as different names, even if
    they look similar.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"normalize_text expects str or None, got {type(value).__name__}")
    nfc = unicodedata.normalize("NFC", value)
    stripped = nfc.strip()
    return _WS_RE.sub(" ", stripped)


def normalize_text_or_empty(value: str | None) -> str:
    """Like normalize_text but always returns a string ("" for None/empty)."""
    n = normalize_text(value)
    return n or ""


def is_blank(value: Any) -> bool:
    """True for None, empty string, or whitespace-only string."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return False


# ============================================================================
# Pydantic schema for JSONL validation
# ============================================================================


class JobAdRecord(BaseModel):
    """
    Validation model for a single JSONL record. Mirrors the canonical JobAd
    schema in sandbox/data_engineering/ManiYahyazadeh_DataExtractionPipeline/schema.py
    with extra="forbid" semantics. Field names and enum values match exactly.
    """

    model_config = ConfigDict(extra="forbid")

    document_id: str
    collector: str
    source_type: str

    organization: str | None = None
    role_title: str
    role_normalized: str
    domain: str
    seniority: list[str]

    skills_required: list[str]
    skills_preferred: list[str]
    ai_skills: list[str]
    tools: list[str]
    soft_skills: list[str]

    employment_type: list[str] | None = None
    work_mode: list[str]

    location: str | None = None
    experience_years_min: int | None = None

    language: list[str]

    salary_min: int | None = None
    salary_max: int | None = None
    salary_currency: str | None = None

    benefits: list[str]

    education: list[str]
    education_degree: list[str]
    education_field: list[str]

    military_service_requirement: list[str]
    gender_requirement: list[str]

    age_min: int | None = None
    age_max: int | None = None

    company_size_min: int | None = None
    company_size_max: int | None = None

    industry: str | None = None
    compensation_type: str | None = None

    internship_duration_months: int | None = None

    source_date: str | None = None
    collected_at: str

    text: str
    content_hash: str

    evidence_notes: list[str]
    candidate_new_skill: list[str]

    version: str

    # ---- Validators ----

    @field_validator("content_hash")
    @classmethod
    def _check_hash(cls, v: str) -> str:
        if not CONTENT_HASH_RE.match(v):
            raise ValueError("content_hash must be 64 lowercase hex characters")
        return v

    @field_validator("document_id")
    @classmethod
    def _nonempty_doc_id(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("document_id must be non-empty")
        return v

    @field_validator(
        "source_type",
        mode="after",
    )
    @classmethod
    def _check_source_type(cls, v: str) -> str:
        if v not in ENUM_VALUES["source_type"]:
            raise ValueError(f"source_type must be one of {sorted(ENUM_VALUES['source_type'])}")
        return v

    @field_validator("employment_type", mode="after")
    @classmethod
    def _check_employment_type(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        bad = [x for x in v if x not in ENUM_VALUES["employment_type"]]
        if bad:
            raise ValueError(f"employment_type has invalid value(s): {bad}")
        return v

    @field_validator("work_mode", mode="after")
    @classmethod
    def _check_work_mode(cls, v: list[str]) -> list[str]:
        bad = [x for x in v if x not in ENUM_VALUES["work_mode"]]
        if bad:
            raise ValueError(f"work_mode has invalid value(s): {bad}")
        return v

    @field_validator("gender_requirement", mode="after")
    @classmethod
    def _check_gender(cls, v: list[str]) -> list[str]:
        bad = [x for x in v if x not in ENUM_VALUES["gender_requirement"]]
        if bad:
            raise ValueError(f"gender_requirement has invalid value(s): {bad}")
        return v

    @field_validator("military_service_requirement", mode="after")
    @classmethod
    def _check_military(cls, v: list[str]) -> list[str]:
        bad = [x for x in v if x not in ENUM_VALUES["military_service_requirement"]]
        if bad:
            raise ValueError(f"military_service_requirement has invalid value(s): {bad}")
        return v

    @field_validator("education_degree", mode="after")
    @classmethod
    def _check_education_degree(cls, v: list[str]) -> list[str]:
        bad = [x for x in v if x not in ENUM_VALUES["education_degree"]]
        if bad:
            raise ValueError(f"education_degree has invalid value(s): {bad}")
        return v

    @field_validator("source_date", "collected_at", mode="before")
    @classmethod
    def _check_dates(cls, v: str | None, info) -> str | None:
        if v is None or v == "":
            if info.field_name == "collected_at":
                raise ValueError("collected_at is required and must be an ISO date")
            return None
        try:
            date.fromisoformat(str(v)[:10])  # accept full ISO8601 too
        except ValueError as exc:
            raise ValueError(f"{info.field_name} is not a valid ISO date: {v!r}") from exc
        return v

    @field_validator("salary_min", "salary_max", mode="after")
    @classmethod
    def _check_salary_range(cls, v: int | None, info) -> int | None:
        if v is None:
            return None
        if v < 0:
            raise ValueError(f"{info.field_name} must be >= 0")
        return v

    @field_validator("age_min", "age_max", mode="after")
    @classmethod
    def _check_age_range(cls, v: int | None, info) -> int | None:
        if v is None:
            return None
        if v < 0:
            raise ValueError(f"{info.field_name} must be >= 0")
        return v

    def cross_field_rules(self) -> list[str]:
        """Return a list of cross-field rule violations (cannot be expressed
        with single-field validators in Pydantic)."""
        problems: list[str] = []
        if self.salary_min is not None and self.salary_max is not None:
            if self.salary_min > self.salary_max:
                problems.append("salary_min > salary_max")
        if self.age_min is not None and self.age_max is not None:
            if self.age_min > self.age_max:
                problems.append("age_min > age_max")
        if self.company_size_min is not None and self.company_size_max is not None:
            if self.company_size_min > self.company_size_max:
                problems.append("company_size_min > company_size_max")
        if not self.role_title.strip():
            problems.append("role_title is empty")
        if not self.work_mode:
            problems.append("work_mode list is empty")
        return problems


# ============================================================================
# JSONL reader + per-record validation
# ============================================================================


@dataclass
class ValidRecord:
    """A record that passed validation, together with the line number it came from."""

    line: int
    raw: dict[str, Any]
    model: JobAdRecord


@dataclass
class InvalidRecord:
    line: int
    raw_text: str
    doc_id: str | None
    errors: list[str]


def read_jsonl_lines(path: Path) -> Iterable[tuple[int, str]]:
    """Yield (line_number, raw_text) for every non-blank line. line_number is 1-based."""
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            if not raw.strip():
                continue
            yield line_no, raw


def parse_and_validate_file(
    path: Path,
    log: logging.Logger,
) -> tuple[list[ValidRecord], list[InvalidRecord]]:
    """
    Read the JSONL file, parse every line as JSON and validate every record
    against the JobAd schema. Returns (valid, invalid).

    Validation is in two layers:
      * Pydantic schema (types, enum values, extra="forbid", content_hash format).
      * Cross-field rules (salary/age/company_size ordering, non-empty title,
        non-empty work_mode).
    """
    valid: list[ValidRecord] = []
    invalid: list[InvalidRecord] = []
    seen_doc_ids: dict[str, int] = {}
    seen_content_hashes: dict[str, int] = {}

    if not path.exists():
        raise LoaderError(f"JSONL file not found: {path}")

    for line_no, raw_text in read_jsonl_lines(path):
        # Parse JSON
        try:
            obj = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            invalid.append(
                InvalidRecord(
                    line=line_no,
                    raw_text=raw_text[:200],
                    doc_id=None,
                    errors=[f"invalid JSON: {exc.msg}"],
                )
            )
            continue

        if not isinstance(obj, dict):
            invalid.append(
                InvalidRecord(
                    line=line_no,
                    raw_text=raw_text[:200],
                    doc_id=None,
                    errors=["top-level JSON value is not an object"],
                )
            )
            continue

        doc_id = obj.get("document_id") if isinstance(obj.get("document_id"), str) else None

        # Unknown / missing top-level fields (Pydantic extra="forbid" catches
        # unknowns; missing required fields are caught too).
        try:
            model = JobAdRecord.model_validate(obj)
        except ValidationError as exc:
            errors: list[str] = []
            for err in exc.errors():
                loc = ".".join(str(x) for x in err["loc"])
                msg = err["msg"]
                errors.append(f"{loc}: {msg}")
            invalid.append(
                InvalidRecord(
                    line=line_no,
                    raw_text=raw_text[:200],
                    doc_id=doc_id,
                    errors=errors,
                )
            )
            continue

        # Cross-field rules
        rules = model.cross_field_rules()
        if rules:
            invalid.append(
                InvalidRecord(
                    line=line_no,
                    raw_text=raw_text[:200],
                    doc_id=model.document_id,
                    errors=[f"rule violation: {r}" for r in rules],
                )
            )
            continue

        # Duplicate document_id within the file
        if model.document_id in seen_doc_ids:
            invalid.append(
                InvalidRecord(
                    line=line_no,
                    raw_text=raw_text[:200],
                    doc_id=model.document_id,
                    errors=[
                        f"duplicate document_id within file (first seen on line {seen_doc_ids[model.document_id]})"
                    ],
                )
            )
            continue
        seen_doc_ids[model.document_id] = line_no

        # Duplicate content_hash within the file
        if model.content_hash in seen_content_hashes:
            invalid.append(
                InvalidRecord(
                    line=line_no,
                    raw_text=raw_text[:200],
                    doc_id=model.document_id,
                    errors=[
                        f"duplicate content_hash within file (first seen on line {seen_content_hashes[model.content_hash]})"
                    ],
                )
            )
            continue
        seen_content_hashes[model.content_hash] = line_no

        valid.append(ValidRecord(line=line_no, raw=obj, model=model))

    log.info(
        "Parsed %s: %d valid, %d invalid", path.name, len(valid), len(invalid)
    )
    return valid, invalid


# ============================================================================
# Derived aggregates: companies, skills, job_skills
# ============================================================================


@dataclass
class Aggregates:
    """Derived data computed from the valid records before any DB writes."""

    unique_companies: dict[str, str] = field(default_factory=dict)
    # canonical_name -> original_name (preserved for evidence; only the
    # canonical form is written to companies.canonical_name)
    unique_skills: set[str] = field(default_factory=set)
    # canonical skill names (the only form written to skills.canonical_name)
    skill_relations: list[tuple[str, str, str]] = field(default_factory=list)
    # (document_id, skill_canonical_name, relation_type)
    company_id_by_canonical: dict[str, int] = field(default_factory=dict)
    skill_id_by_canonical: dict[str, int] = field(default_factory=dict)

    def relation_counts(self) -> Counter[str]:
        c: Counter[str] = Counter()
        for _doc, _name, rel in self.skill_relations:
            c[rel] += 1
        return c


def compute_aggregates(valid: list[ValidRecord], log: logging.Logger) -> Aggregates:
    """
    Build the conservative-normalized aggregates: unique companies, unique
    skills and the full job_skills relation set.

    Conservative normalization = Unicode NFC + strip + collapse whitespace.
    No case folding, no fuzzy matching, no semantic merge.
    """
    agg = Aggregates()

    for vr in valid:
        m = vr.model

        # Company
        if not is_blank(m.organization):
            canonical = normalize_text(m.organization)
            if canonical and canonical not in agg.unique_companies:
                # Keep the first-seen original form for traceability; only the
                # canonical form is what we actually write to the DB.
                agg.unique_companies[canonical] = canonical

        # Skills: collect the unique canonical names across all 5 categories
        # AND the (document_id, skill_canonical, relation_type) relations.
        for jsonl_field, relation_type in SKILL_FIELDS:
            raw_list = getattr(m, jsonl_field) or []
            seen_in_record: set[tuple[str, str]] = set()
            for raw_name in raw_list:
                if not isinstance(raw_name, str) or not raw_name.strip():
                    continue
                canonical = normalize_text(raw_name)
                if not canonical:
                    continue
                agg.unique_skills.add(canonical)
                # The composite key (doc_id, canonical, relation_type) must be
                # unique within a record; the DB PK enforces it later, but we
                # also drop duplicates here so the INSERT set is exactly the
                # expected relation set.
                key = (m.document_id, canonical, relation_type)
                if key in seen_in_record:
                    continue
                seen_in_record.add(key)
                agg.skill_relations.append(key)

    log.info(
        "Aggregates: %d unique companies, %d unique skills, %d relations",
        len(agg.unique_companies),
        len(agg.unique_skills),
        len(agg.skill_relations),
    )
    return agg


# ============================================================================
# Database layer: connection, schema audit, collision check, writes
# ============================================================================


def _sanitize_conninfo_for_log(dsn: str) -> str:
    """Return a short, safe label for a libpq DSN. Never logs credentials."""
    # Take only the host/dbname part if present, otherwise hide everything.
    m = re.search(r"host=([^\s]+)", dsn)
    host = m.group(1) if m else "unknown"
    m = re.search(r"dbname=([^\s]+)", dsn)
    db = m.group(1) if m else "unknown"
    m = re.search(r"user=([^\s]+)", dsn)
    user = m.group(1) if m else "unknown"
    return f"user={user} host={host} dbname={db}"


def connect(env_file: Path, log: logging.Logger) -> tuple[psycopg.Connection, str]:
    """
    Load the DATABASE_URL from env_file and open a connection.
    Returns (connection, safe_label_for_logs).
    """
    if not env_file.exists():
        raise DatabaseConnectionError(
            f"Environment file not found: {env_file}. "
            f"Create it with a DATABASE_URL line (see pass.env.example)."
        )
    load_dotenv(env_file)

    dsn = _env_or_none("DATABASE_URL") or _env_or_none("POSTGRES_DSN")
    if not dsn:
        raise DatabaseConnectionError(
            f"DATABASE_URL not set in {env_file}. "
            "Add a line like 'DATABASE_URL=postgresql://user:pass@host:5432/dbname'."
        )

    try:
        conn = psycopg.connect(dsn, autocommit=False, application_name="fanoos-load-v3")
    except psycopg.OperationalError as exc:
        # OperationalError str() can include host/port; that's safe to log.
        raise DatabaseConnectionError(
            f"Could not connect to PostgreSQL: {exc}"
        ) from exc

    safe = _sanitize_conninfo_for_log(dsn)
    log.info("Connected to PostgreSQL (%s)", safe)
    return conn, safe


def _env_or_none(name: str) -> str | None:
    """Read an env var without leaking it into logs."""
    import os

    v = os.environ.get(name)
    return v if v else None


# ---- Schema audit ----------------------------------------------------------


def _query_one(conn: psycopg.Connection, q: sql.Composable | str, params: Sequence[Any] | None = None) -> list[dict[str, Any]]:
    with conn.cursor(row_factory=dict_row) as cur:
        if isinstance(q, sql.Composable):
            cur.execute(q, params)
        else:
            cur.execute(q, params)
        return list(cur.fetchall())


def audit_schema(conn: psycopg.Connection, log: logging.Logger) -> dict[str, Any]:
    """
    Audit the live database schema and role. Raises SchemaAuditError if a
    required table, column, constraint or identity declaration is missing or
    of the wrong type. Returns a structured audit report.

    Read-only: only SELECTs from information_schema / pg_catalog are issued.
    """
    report: dict[str, Any] = {
        "tables": [],
        "columns": {},
        "primary_keys": {},
        "unique_constraints": {},
        "foreign_keys": [],
        "identity_columns": {},
        "rls_enabled": {},
        "policies": [],
        "role": {},
        "issues": [],
    }

    # 1. Tables
    tables = _query_one(
        conn,
        """
        SELECT table_schema, table_name
        FROM information_schema.tables
        WHERE table_name = ANY(%s)
          AND table_schema NOT IN ('information_schema', 'pg_catalog', 'pg_toast')
        """,
        (list(EXPECTED_TABLES),),
    )
    found = {t["table_name"] for t in tables}
    report["tables"] = sorted(found)
    missing_tables = [t for t in EXPECTED_TABLES if t not in found]
    if missing_tables:
        report["issues"].append(f"Missing tables: {missing_tables}")
        log.error("Schema audit: missing tables %s", missing_tables)

    # 2. Columns
    for table in EXPECTED_TABLES:
        cols = _query_one(
            conn,
            """
            SELECT column_name, data_type, udt_name,
                   is_nullable, column_default,
                   character_maximum_length, numeric_precision
            FROM information_schema.columns
            WHERE table_name = %s
              AND table_schema NOT IN ('information_schema', 'pg_catalog')
            ORDER BY ordinal_position
            """,
            (table,),
        )
        report["columns"][table] = cols

    # 3. Primary keys, unique constraints, foreign keys, check constraints
    pks = _query_one(
        conn,
        """
        SELECT tc.table_name, tc.constraint_name, kcu.column_name, kcu.ordinal_position
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
        WHERE tc.constraint_type = 'PRIMARY KEY'
          AND tc.table_name = ANY(%s)
        ORDER BY tc.table_name, kcu.ordinal_position
        """,
        (list(EXPECTED_TABLES),),
    )
    for row in pks:
        report["primary_keys"].setdefault(row["table_name"], []).append(
            row["column_name"]
        )

    uqs = _query_one(
        conn,
        """
        SELECT tc.table_name, tc.constraint_name, kcu.column_name, kcu.ordinal_position
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
        WHERE tc.constraint_type = 'UNIQUE'
          AND tc.table_name = ANY(%s)
        ORDER BY tc.table_name, kcu.ordinal_position
        """,
        (list(EXPECTED_TABLES),),
    )
    for row in uqs:
        report["unique_constraints"].setdefault(row["table_name"], []).append(
            row["column_name"]
        )

    fks = _query_one(
        conn,
        """
        SELECT tc.table_name, tc.constraint_name, kcu.column_name,
               ccu.table_name AS foreign_table, ccu.column_name AS foreign_column,
               rc.delete_rule, rc.update_rule
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
        JOIN information_schema.constraint_column_usage ccu
          ON tc.constraint_name = ccu.constraint_name
         AND tc.table_schema = ccu.table_schema
        JOIN information_schema.referential_constraints rc
          ON tc.constraint_name = rc.constraint_name
         AND tc.table_schema = rc.constraint_schema
        WHERE tc.constraint_type = 'FOREIGN KEY'
          AND tc.table_name = ANY(%s)
        """,
        (list(EXPECTED_TABLES),),
    )
    report["foreign_keys"] = fks

    # 4. Identity columns (companies.id, skills.id should be identity BY DEFAULT)
    ident = _query_one(
        conn,
        """
        SELECT table_name, column_name, is_identity, identity_generation
        FROM information_schema.columns
        WHERE table_name = ANY(%s)
          AND is_identity = 'YES'
        """,
        (list(EXPECTED_TABLES),),
    )
    for row in ident:
        report["identity_columns"][row["table_name"]] = {
            "column": row["column_name"],
            "generation": row["identity_generation"],
        }

    # 5. RLS
    rls = _query_one(
        conn,
        """
        SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relname = ANY(%s)
          AND n.nspname = 'public'
        """,
        (list(EXPECTED_TABLES),),
    )
    for row in rls:
        report["rls_enabled"][row["relname"]] = bool(row["relrowsecurity"])

    # 6. Policies (we only read; never modify)
    pol = _query_one(
        conn,
        """
        SELECT schemaname, tablename, policyname, cmd, roles, qual, with_check
        FROM pg_policies
        WHERE tablename = ANY(%s)
        """,
        (list(EXPECTED_TABLES),),
    )
    report["policies"] = pol

    # 7. Role / BYPASSRLS
    role = _query_one(
        conn,
        """
        SELECT current_user AS current_user,
               r.rolsuper AS rolsuper,
               r.rolbypassrls AS rolbypassrls
        FROM pg_roles r
        WHERE r.rolname = current_user
        """,
    )
    if role:
        report["role"] = role[0]

    # ---- Verify required bits ----
    _verify_companies_schema(report)
    _verify_job_ads_schema(report)
    _verify_skills_schema(report)
    _verify_job_skills_schema(report)
    _verify_role(report)

    if report["issues"]:
        raise SchemaAuditError(
            "Schema audit failed:\n  - " + "\n  - ".join(report["issues"])
        )

    log.info(
        "Schema audit OK (tables=%s, RLS=%s, role=%s, bypassrls=%s)",
        report["tables"],
        report["rls_enabled"],
        report["role"].get("current_user"),
        report["role"].get("rolbypassrls"),
    )
    return report


def _verify_companies_schema(report: dict[str, Any]) -> None:
    cols = {c["column_name"]: c for c in report["columns"].get("companies", [])}
    if "id" not in cols:
        report["issues"].append("companies: missing column id")
    elif cols["id"]["data_type"] != "bigint":
        report["issues"].append(
            f"companies.id should be bigint, got {cols['id']['data_type']}"
        )
    if "canonical_name" not in cols:
        report["issues"].append("companies: missing column canonical_name")
    elif cols["canonical_name"]["data_type"] != "text":
        report["issues"].append(
            f"companies.canonical_name should be text, got {cols['canonical_name']['data_type']}"
        )
    if "companies" not in report["primary_keys"]:
        report["issues"].append("companies: missing primary key on id")
    if "canonical_name" not in report["unique_constraints"].get("companies", []):
        report["issues"].append("companies: missing UNIQUE constraint on canonical_name")
    ident = report["identity_columns"].get("companies")
    if not ident or ident["column"] != "id":
        report["issues"].append("companies.id should be an IDENTITY column")


def _verify_skills_schema(report: dict[str, Any]) -> None:
    cols = {c["column_name"]: c for c in report["columns"].get("skills", [])}
    if "id" not in cols:
        report["issues"].append("skills: missing column id")
    elif cols["id"]["data_type"] != "bigint":
        report["issues"].append(
            f"skills.id should be bigint, got {cols['id']['data_type']}"
        )
    if "canonical_name" not in cols:
        report["issues"].append("skills: missing column canonical_name")
    elif cols["canonical_name"]["data_type"] != "text":
        report["issues"].append(
            f"skills.canonical_name should be text, got {cols['canonical_name']['data_type']}"
        )
    if "skills" not in report["primary_keys"]:
        report["issues"].append("skills: missing primary key on id")
    if "canonical_name" not in report["unique_constraints"].get("skills", []):
        report["issues"].append("skills: missing UNIQUE constraint on canonical_name")
    ident = report["identity_columns"].get("skills")
    if not ident or ident["column"] != "id":
        report["issues"].append("skills.id should be an IDENTITY column")


def _verify_job_ads_schema(report: dict[str, Any]) -> None:
    cols = {c["column_name"]: c for c in report["columns"].get("job_ads", [])}
    required_columns = {
        "document_id": "character varying",
        "collector": "character varying",
        "source_type": "character varying",
        "organization": "text",
        "company_id": "bigint",
        "role_title": "text",
        "role_normalized": "text",
        "domain": "text",
        "seniority": "ARRAY",
        "employment_type": "ARRAY",
        "work_mode": "ARRAY",
        "location": "text",
        "experience_years_min": "integer",
        "language": "ARRAY",
        "salary_min": "bigint",
        "salary_max": "bigint",
        "salary_currency": "character varying",
        "benefits": "ARRAY",
        "education": "ARRAY",
        "education_degree": "ARRAY",
        "education_field": "ARRAY",
        "military_service_requirement": "ARRAY",
        "gender_requirement": "ARRAY",
        "age_min": "integer",
        "age_max": "integer",
        "company_size_min": "integer",
        "company_size_max": "integer",
        "industry": "text",
        "compensation_type": "text",
        "internship_duration_months": "integer",
        "source_date": "date",
        "collected_at": "date",
        "text": "text",
        "content_hash": "character varying",
        "evidence_notes": "ARRAY",
        "candidate_new_skill": "ARRAY",
        "version": "character varying",
        "source_url": "text",
        "is_expired": "boolean",
        "updated_at": "timestamp with time zone",
    }
    array_columns = {
        "seniority",
        "employment_type",
        "work_mode",
        "language",
        "benefits",
        "education",
        "education_degree",
        "education_field",
        "military_service_requirement",
        "gender_requirement",
        "evidence_notes",
        "candidate_new_skill",
    }
    for col, expected_type in required_columns.items():
        if col not in cols:
            report["issues"].append(f"job_ads: missing column {col}")
            continue
        actual = cols[col]["data_type"]
        if col in array_columns:
            if actual != "ARRAY":
                report["issues"].append(
                    f"job_ads.{col} should be ARRAY, got {actual}"
                )
        else:
            if actual != expected_type:
                report["issues"].append(
                    f"job_ads.{col} should be {expected_type}, got {actual}"
                )
    if "document_id" not in report["primary_keys"].get("job_ads", []):
        report["issues"].append("job_ads: missing PRIMARY KEY on document_id")
    if "content_hash" not in report["unique_constraints"].get("job_ads", []):
        report["issues"].append("job_ads: missing UNIQUE constraint on content_hash")
    # FK company_id -> companies.id
    fk_ok = any(
        fk["table_name"] == "job_ads"
        and fk["column_name"] == "company_id"
        and fk["foreign_table"] == "companies"
        and fk["foreign_column"] == "id"
        for fk in report["foreign_keys"]
    )
    if not fk_ok:
        report["issues"].append("job_ads: missing FK company_id -> companies(id)")
    # Defaults for is_expired and updated_at
    is_expired_default = cols.get("is_expired", {}).get("column_default", "")
    if "false" not in str(is_expired_default).lower():
        report["issues"].append(
            f"job_ads.is_expired default should be false, got {is_expired_default!r}"
        )
    updated_at_default = cols.get("updated_at", {}).get("column_default", "")
    if "now" not in str(updated_at_default).lower():
        report["issues"].append(
            f"job_ads.updated_at default should be now(), got {updated_at_default!r}"
        )


def _verify_job_skills_schema(report: dict[str, Any]) -> None:
    cols = {c["column_name"]: c for c in report["columns"].get("job_skills", [])}
    for col, expected_type in {
        "job_id": "character varying",
        "skill_id": "bigint",
        "relation_type": "character varying",
    }.items():
        if col not in cols:
            report["issues"].append(f"job_skills: missing column {col}")
        elif cols[col]["data_type"] != expected_type:
            report["issues"].append(
                f"job_skills.{col} should be {expected_type}, got {cols[col]['data_type']}"
            )
    pk_cols = report["primary_keys"].get("job_skills", [])
    if sorted(pk_cols) != ["job_id", "relation_type", "skill_id"]:
        report["issues"].append(
            f"job_skills: PRIMARY KEY must be (job_id, skill_id, relation_type), got {pk_cols}"
        )
    # FKs
    fk_job = any(
        fk["table_name"] == "job_skills"
        and fk["column_name"] == "job_id"
        and fk["foreign_table"] == "job_ads"
        and fk["foreign_column"] == "document_id"
        for fk in report["foreign_keys"]
    )
    if not fk_job:
        report["issues"].append(
            "job_skills: missing FK job_id -> job_ads(document_id)"
        )
    fk_skill = any(
        fk["table_name"] == "job_skills"
        and fk["column_name"] == "skill_id"
        and fk["foreign_table"] == "skills"
        and fk["foreign_column"] == "id"
        for fk in report["foreign_keys"]
    )
    if not fk_skill:
        report["issues"].append(
            "job_skills: missing FK skill_id -> skills(id)"
        )
    # Both FKs should be ON DELETE CASCADE
    for fk in report["foreign_keys"]:
        if fk["table_name"] == "job_skills" and fk["delete_rule"] != "CASCADE":
            report["issues"].append(
                f"job_skills FK on {fk['column_name']} should be ON DELETE CASCADE, "
                f"got {fk['delete_rule']}"
            )


def _verify_role(report: dict[str, Any]) -> None:
    role = report.get("role", {})
    if not role:
        report["issues"].append("Could not determine the current database role")
        return
    if not role.get("rolbypassrls") and not role.get("rolsuper"):
        report["issues"].append(
            f"Role {role.get('current_user')} lacks BYPASSRLS/SUPERUSER; "
            "writes are blocked by RLS on all four tables."
        )


# ---- Existing DB state and collision detection -----------------------------


def fetch_existing_db_state(conn: psycopg.Connection) -> dict[str, Any]:
    """Read current counts and the (document_id, content_hash) pairs from the DB."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT 'companies' AS t, COUNT(*) AS n FROM companies
            UNION ALL SELECT 'job_ads',  COUNT(*) FROM job_ads
            UNION ALL SELECT 'skills',  COUNT(*) FROM skills
            UNION ALL SELECT 'job_skills', COUNT(*) FROM job_skills
            """
        )
        counts = {row["t"]: row["n"] for row in cur.fetchall()}

        cur.execute("SELECT document_id, content_hash FROM job_ads")
        rows = cur.fetchall()
    return {
        "counts": counts,
        "documents": {row["document_id"]: row["content_hash"] for row in rows},
        "hashes": {row["content_hash"]: row["document_id"] for row in rows},
    }


def detect_collisions(
    valid: list[ValidRecord],
    db_state: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Detect content_hash collisions across different document_ids.

    A collision is when the dataset contains a (document_id=B, content_hash=X)
    but the database already contains (document_id=A, content_hash=X) with A != B.
    In that case the loader must stop, because the unique constraint on
    content_hash would otherwise be violated, or worse, would silently
    re-point the existing row at the new document_id (which we never want).
    """
    collisions: list[dict[str, Any]] = []
    db_hashes = db_state["hashes"]
    for vr in valid:
        existing_doc_id = db_hashes.get(vr.model.content_hash)
        if existing_doc_id is not None and existing_doc_id != vr.model.document_id:
            collisions.append(
                {
                    "dataset_document_id": vr.model.document_id,
                    "dataset_content_hash": vr.model.content_hash,
                    "db_document_id": existing_doc_id,
                    "line": vr.line,
                }
            )
    return collisions


# ---- Mapping JobAd -> job_ads row -----------------------------------------


def _to_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def build_job_ad_row(
    vr: ValidRecord,
    company_id: int | None,
) -> dict[str, Any]:
    """
    Map a validated JobAd record to the dict of values for the job_ads INSERT.

    Rules implemented:
    * company_id is taken from the upsert map (None if the organization was empty).
    * employment_type is sent as a Python list (psycopg3 adapts it to text[]).
    * Arrays empty list [] is sent as-is and becomes PostgreSQL '{}'.
    * Scalars null None is sent as SQL NULL.
    * Dates source_date / collected_at are converted to date objects.
    * source_url, is_expired and raw_json are NOT in the dict — they are
      preserved on UPDATE (the SQL omits them from the SET clause) and use
      their database defaults on INSERT.
    """
    m = vr.model
    row: dict[str, Any] = {
        "document_id": m.document_id,
        "collector": m.collector,
        "source_type": m.source_type,
        "organization": m.organization,  # raw text column; kept verbatim
        "company_id": company_id,
        "role_title": m.role_title,
        "role_normalized": m.role_normalized,
        "domain": m.domain,
        "seniority": list(m.seniority),
        "employment_type": list(m.employment_type) if m.employment_type is not None else None,
        "work_mode": list(m.work_mode),
        "location": m.location,
        "experience_years_min": m.experience_years_min,
        "language": list(m.language),
        "salary_min": m.salary_min,
        "salary_max": m.salary_max,
        "salary_currency": m.salary_currency,
        "benefits": list(m.benefits),
        "education": list(m.education),
        "education_degree": list(m.education_degree),
        "education_field": list(m.education_field),
        "military_service_requirement": list(m.military_service_requirement),
        "gender_requirement": list(m.gender_requirement),
        "age_min": m.age_min,
        "age_max": m.age_max,
        "company_size_min": m.company_size_min,
        "company_size_max": m.company_size_max,
        "industry": m.industry,
        "compensation_type": m.compensation_type,
        "internship_duration_months": m.internship_duration_months,
        "source_date": _to_date(m.source_date),
        "collected_at": _to_date(m.collected_at),
        "text": m.text,
        "content_hash": m.content_hash,
        "evidence_notes": list(m.evidence_notes),
        "candidate_new_skill": list(m.candidate_new_skill),
        "version": m.version,
    }
    return row


# ---- Upsert SQL builders ---------------------------------------------------


def _upsert_companies_sql() -> sql.Composable:
    return sql.SQL(
        """
        INSERT INTO companies (canonical_name)
        VALUES (%s)
        ON CONFLICT (canonical_name)
        DO UPDATE SET canonical_name = EXCLUDED.canonical_name
        RETURNING id, canonical_name
        """
    )


def _upsert_skills_sql() -> sql.Composable:
    return sql.SQL(
        """
        INSERT INTO skills (canonical_name)
        VALUES (%s)
        ON CONFLICT (canonical_name)
        DO UPDATE SET canonical_name = EXCLUDED.canonical_name
        RETURNING id, canonical_name
        """
    )


def _upsert_job_ad_sql() -> sql.Composable:
    """
    INSERT ... ON CONFLICT (document_id) DO UPDATE.

    On INSERT: source_url and is_expired get their DB defaults (NULL and false).
    On UPDATE: source_url and is_expired are NOT in the SET clause, so they
    keep their existing values. updated_at is set to NOW() on every update.
    """
    cols = JOB_AD_INSERT_COLUMNS
    placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in cols)
    update_cols = [c for c in cols if c != "document_id"]
    set_clause = sql.SQL(", ").join(
        sql.SQL("{c} = EXCLUDED.{c}").format(c=sql.Identifier(c))
        for c in update_cols
    ) + sql.SQL(", updated_at = NOW()")

    return sql.SQL(
        """
        INSERT INTO job_ads ({cols})
        VALUES ({phs})
        ON CONFLICT (document_id) DO UPDATE SET
            {set_clause}
        """
    ).format(
        cols=sql.SQL(", ").join(sql.Identifier(c) for c in cols),
        phs=placeholders,
        set_clause=set_clause,
    )


def _delete_job_skills_sql() -> sql.Composable:
    return sql.SQL("DELETE FROM job_skills WHERE job_id = ANY(%s)")


def _insert_job_skills_sql() -> sql.Composable:
    return sql.SQL(
        """
        INSERT INTO job_skills (job_id, skill_id, relation_type)
        VALUES (%s, %s, %s)
        ON CONFLICT (job_id, skill_id, relation_type) DO NOTHING
        """
    )


# ---- The actual load (one atomic transaction) ------------------------------


def perform_load(
    conn: psycopg.Connection,
    valid: list[ValidRecord],
    agg: Aggregates,
    log: logging.Logger,
) -> dict[str, Any]:
    """
    Run the real load inside a single transaction.

    Returns counters: companies_inserted, companies_matched, skills_inserted,
    skills_matched, job_ads_inserted, job_ads_updated, job_skills_deleted,
    job_skills_inserted.

    On any exception the transaction is rolled back; no caller is allowed to
    catch and recover.
    """
    started = datetime.now(timezone.utc)
    stats = {
        "companies_inserted": 0,
        "companies_matched": 0,
        "skills_inserted": 0,
        "skills_matched": 0,
        "job_ads_inserted": 0,
        "job_ads_updated": 0,
        "job_skills_deleted": 0,
        "job_skills_inserted": 0,
    }

    with conn.transaction():  # BEGIN; ROLLBACK on any exception; COMMIT at end
        with conn.cursor() as cur:
            # 1. Upsert companies one by one with RETURNING id.
            # We use a plain execute() loop instead of executemany(returning=True)
            # because psycopg 3.3.x's executemany() always returns None even with
            # returning=True — the rows are not exposed. For ~165 companies this
            # loop is fast enough (<100ms) and the result is reliable.
            company_canonical_names = sorted(agg.unique_companies.keys())
            company_id_by_canonical: dict[str, int] = {}
            if company_canonical_names:
                companies_sql = _upsert_companies_sql()
                for name in company_canonical_names:
                    cur.execute(companies_sql, (name,))
                    row = cur.fetchone()
                    if row is None:
                        raise LoaderError(
                            f"Company upsert returned no row for {name!r}"
                        )
                    company_id_by_canonical[row[1]] = int(row[0])
                log.info("Companies upserted: %d", len(company_id_by_canonical))
                agg.company_id_by_canonical = company_id_by_canonical

            # 2. Upsert skills (same pattern).
            skill_canonical_names = sorted(agg.unique_skills)
            skill_id_by_canonical: dict[str, int] = {}
            if skill_canonical_names:
                skills_sql = _upsert_skills_sql()
                for name in skill_canonical_names:
                    cur.execute(skills_sql, (name,))
                    row = cur.fetchone()
                    if row is None:
                        raise LoaderError(
                            f"Skill upsert returned no row for {name!r}"
                        )
                    skill_id_by_canonical[row[1]] = int(row[0])
                log.info("Skills upserted: %d", len(skill_id_by_canonical))
                agg.skill_id_by_canonical = skill_id_by_canonical

            # 3. Upsert job ads
            job_ad_sql = _upsert_job_ad_sql()
            for vr in valid:
                m = vr.model
                if not is_blank(m.organization):
                    canonical = normalize_text(m.organization)
                    company_id: int | None = company_id_by_canonical.get(canonical)
                else:
                    company_id = None

                row = build_job_ad_row(vr, company_id)
                # Ordered params matching JOB_AD_INSERT_COLUMNS
                params = tuple(row[c] for c in JOB_AD_INSERT_COLUMNS)
                cur.execute(job_ad_sql, params)
                # psycopg3 exposes rowcount: 1 for INSERT, 1 for UPDATE on conflict.
                # We can't easily distinguish them through ON CONFLICT UPDATE;
                # we use the database-side `xmax = 0` trick via a separate query
                # if needed. For now we approximate using the post-load count.
            log.info("Job ads upserted: %d", len(valid))

            # 4. Sync job_skills: DELETE old, INSERT new.
            all_job_ids = [vr.model.document_id for vr in valid]
            if all_job_ids:
                cur.execute(_delete_job_skills_sql(), (all_job_ids,))
                stats["job_skills_deleted"] = cur.rowcount or 0

            relations_to_insert: list[tuple[str, int, str]] = []
            seen_relation_keys: set[tuple[str, int, str]] = set()
            missing_skills: list[tuple[str, str, str]] = []
            for (doc_id, skill_canonical, relation_type) in agg.skill_relations:
                sid = skill_id_by_canonical.get(skill_canonical)
                if sid is None:
                    missing_skills.append((doc_id, skill_canonical, relation_type))
                    continue
                key = (doc_id, sid, relation_type)
                if key in seen_relation_keys:
                    continue
                seen_relation_keys.add(key)
                relations_to_insert.append(key)

            if relations_to_insert:
                cur.executemany(_insert_job_skills_sql(), relations_to_insert)
                stats["job_skills_inserted"] = len(relations_to_insert)

            if missing_skills:
                # Should never happen, but be defensive: raise so the txn rolls back.
                raise LoaderError(
                    f"Internal error: {len(missing_skills)} relation(s) reference "
                    f"skills that are not in the upsert map. "
                    f"First few: {missing_skills[:5]}"
                )

            # 5. Verify counts in-transaction. The rows we just inserted are
            # visible inside this transaction. If a constraint we missed fires
            # later (it shouldn't), we'd see it here.
            cur.execute(
                """
                SELECT 'companies' AS t, COUNT(*) AS n FROM companies
                UNION ALL SELECT 'job_ads',  COUNT(*) FROM job_ads
                UNION ALL SELECT 'skills',  COUNT(*) FROM skills
                UNION ALL SELECT 'job_skills', COUNT(*) FROM job_skills
                """
            )
            final_counts = {row[0]: row[1] for row in cur.fetchall()}
            log.info("Post-load DB counts: %s", final_counts)

    # After COMMIT (with conn.transaction above):
    stats["companies_inserted_or_matched"] = len(company_id_by_canonical)
    stats["skills_inserted_or_matched"] = len(skill_id_by_canonical)
    stats["job_ads_total"] = len(valid)
    stats["job_skills_inserted"] = stats["job_skills_inserted"]
    stats["final_db_counts"] = final_counts
    stats["duration_seconds"] = (datetime.now(timezone.utc) - started).total_seconds()
    return stats


# ---- Report ----------------------------------------------------------------


def build_report(
    *,
    mode: str,
    source_file: Path,
    valid: list[ValidRecord],
    invalid: list[InvalidRecord],
    agg: Aggregates,
    schema_audit: dict[str, Any] | None,
    db_before: dict[str, Any] | None,
    collisions: list[dict[str, Any]],
    load_stats: dict[str, Any] | None,
    db_after: dict[str, Any] | None,
    safe_conn_label: str | None,
    started_at: datetime,
    finished_at: datetime,
    status: str,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Build a structured report dict suitable for JSON serialization."""
    counts = agg.relation_counts()
    return {
        "mode": mode,
        "status": status,
        "source_file": str(source_file),
        "connection_label": safe_conn_label,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_seconds": (finished_at - started_at).total_seconds(),
        "total_records": len(valid) + len(invalid),
        "validation": {
            "valid_records": len(valid),
            "invalid_records": len(invalid),
            "errors": [
                {
                    "line": inv.line,
                    "document_id": inv.doc_id,
                    "errors": inv.errors,
                    "raw_excerpt": inv.raw_text,
                }
                for inv in invalid
            ],
        },
        "companies": {
            "unique_normalized": len(agg.unique_companies),
            "to_insert_or_match": len(agg.unique_companies),
        },
        "skills": {
            "unique": len(agg.unique_skills),
            "to_insert_or_match": len(agg.unique_skills),
        },
        "job_ads": {
            "total": len(valid),
            "to_insert_or_update": len(valid),
        },
        "job_skills": {
            "required": counts.get("required", 0),
            "preferred": counts.get("preferred", 0),
            "ai_skill": counts.get("ai_skill", 0),
            "tool": counts.get("tool", 0),
            "soft_skill": counts.get("soft_skill", 0),
            "total": sum(counts.values()),
        },
        "schema_audit": schema_audit,
        "collisions": collisions,
        "database_state": {
            "before": db_before.get("counts") if db_before else None,
            "after": db_after.get("counts") if db_after else None,
        },
        "load_stats": load_stats,
        "warnings": warnings or [],
    }


def render_text_report(report: dict[str, Any]) -> str:
    """Render the report as a human-readable text block."""
    lines: list[str] = []
    lines.append("=" * 70)
    lines.append("FANOOSVERSE V3 LOADER REPORT")
    lines.append("=" * 70)
    lines.append(f"Mode:           {report['mode']}")
    lines.append(f"Status:         {report['status']}")
    lines.append(f"Source file:    {report['source_file']}")
    lines.append(f"Connection:     {report.get('connection_label') or '(n/a)'}")
    lines.append(f"Started:        {report['started_at']}")
    lines.append(f"Finished:       {report['finished_at']}")
    lines.append(f"Duration:       {report['duration_seconds']:.2f}s")
    lines.append("")

    v = report["validation"]
    lines.append("Validation:")
    lines.append(f"  Total records:    {report['total_records']}")
    lines.append(f"  Valid records:    {v['valid_records']}")
    lines.append(f"  Invalid records:  {v['invalid_records']}")
    if v["errors"]:
        lines.append("  Errors:")
        for err in v["errors"][:20]:
            lines.append(
                f"    - line {err['line']} doc={err['document_id'] or '?'}: "
                + "; ".join(err["errors"])
            )
        if len(v["errors"]) > 20:
            lines.append(f"    ... and {len(v['errors']) - 20} more")
    lines.append("")

    c = report["companies"]
    lines.append("Companies:")
    lines.append(f"  Unique normalized:        {c['unique_normalized']}")
    lines.append(f"  To insert / match:        {c['to_insert_or_match']}")
    lines.append("")

    s = report["skills"]
    lines.append("Skills:")
    lines.append(f"  Unique skills:            {s['unique']}")
    lines.append(f"  To insert / match:        {s['to_insert_or_match']}")
    lines.append("")

    j = report["job_ads"]
    lines.append("Job Ads:")
    lines.append(f"  Total to insert / update: {j['total']}")
    lines.append("")

    js = report["job_skills"]
    lines.append("Job Skills (computed relations):")
    lines.append(f"  Required:    {js['required']:>6}")
    lines.append(f"  Preferred:   {js['preferred']:>6}")
    lines.append(f"  AI Skills:   {js['ai_skill']:>6}")
    lines.append(f"  Tools:       {js['tool']:>6}")
    lines.append(f"  Soft Skills: {js['soft_skill']:>6}")
    lines.append(f"  Total:       {js['total']:>6}")
    lines.append("")

    sa = report.get("schema_audit")
    if sa:
        lines.append("Database Schema Audit:")
        lines.append(f"  Tables:       {', '.join(sa.get('tables', []))}")
        lines.append(f"  RLS enabled:  {sa.get('rls_enabled', {})}")
        role = sa.get("role", {})
        lines.append(
            f"  Role:         {role.get('current_user')} "
            f"(superuser={role.get('rolsuper')}, bypassrls={role.get('rolbypassrls')})"
        )
        lines.append(f"  Policies:     {len(sa.get('policies', []))}")
        lines.append("")

    db = report.get("database_state") or {}
    if db:
        lines.append("Database:")
        if db.get("before") is not None:
            lines.append(f"  Before: {db['before']}")
        if db.get("after") is not None:
            lines.append(f"  After:  {db['after']}")
        lines.append("")

    if report.get("collisions"):
        lines.append(f"Collisions: {len(report['collisions'])}")
        for col in report["collisions"][:10]:
            lines.append(
                f"  - dataset doc {col['dataset_document_id']} hash {col['dataset_content_hash'][:10]}... "
                f"clashes with existing doc {col['db_document_id']}"
            )
        lines.append("")

    if report.get("load_stats"):
        ls = report["load_stats"]
        lines.append("Transaction:")
        lines.append(f"  Companies inserted/matched: {ls.get('companies_inserted_or_matched')}")
        lines.append(f"  Skills inserted/matched:    {ls.get('skills_inserted_or_matched')}")
        lines.append(f"  Job ads total:              {ls.get('job_ads_total')}")
        lines.append(f"  Job skills deleted:         {ls.get('job_skills_deleted')}")
        lines.append(f"  Job skills inserted:        {ls.get('job_skills_inserted')}")
        lines.append(f"  Duration:                   {ls.get('duration_seconds', 0):.2f}s")
        lines.append(f"  Status:                     committed")
        lines.append("")

    if report.get("warnings"):
        lines.append("Warnings:")
        for w in report["warnings"]:
            lines.append(f"  - {w}")
        lines.append("")

    return "\n".join(lines)


# ============================================================================
# Dry-run (read-only) and load runners
# ============================================================================


def run_dry_run(
    *,
    data_file: Path,
    env_file: Path,
    log: logging.Logger,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """
    Dry-run pipeline: parse + validate + DB audit + collision detection,
    without any writes. Uses a READ ONLY transaction.
    """
    started = datetime.now(timezone.utc)
    warnings: list[str] = []

    valid, invalid = parse_and_validate_file(data_file, log)
    if invalid:
        return _finish(
            report=build_report(
                mode="dry-run",
                source_file=data_file,
                valid=valid,
                invalid=invalid,
                agg=Aggregates(),
                schema_audit=None,
                db_before=None,
                collisions=[],
                load_stats=None,
                db_after=None,
                safe_conn_label=None,
                started_at=started,
                finished_at=datetime.now(timezone.utc),
                status="validation_failed",
                warnings=warnings,
            ),
            report_path=report_path,
        )

    agg = compute_aggregates(valid, log)

    # Open DB connection in READ ONLY mode for audit + collision check
    try:
        conn, safe_label = connect(env_file, log)
    except DatabaseConnectionError as exc:
        warnings.append(f"Database connection failed: {exc}")
        return _finish(
            report=build_report(
                mode="dry-run",
                source_file=data_file,
                valid=valid,
                invalid=invalid,
                agg=agg,
                schema_audit=None,
                db_before=None,
                collisions=[],
                load_stats=None,
                db_after=None,
                safe_conn_label=None,
                started_at=started,
                finished_at=datetime.now(timezone.utc),
                status="connection_failed",
                warnings=warnings,
            ),
            report_path=report_path,
        )

    try:
        # Open an explicit READ ONLY transaction so even a bug in our audit
        # code cannot accidentally modify the database.
        conn.execute("BEGIN READ ONLY")
        try:
            schema_audit = audit_schema(conn, log)
            db_state = fetch_existing_db_state(conn)
            collisions = detect_collisions(valid, db_state)
            if collisions:
                status = "collision_detected"
                msg = (
                    f"{len(collisions)} content_hash collision(s) detected. "
                    "First: dataset doc "
                    f"{collisions[0]['dataset_document_id']} (hash "
                    f"{collisions[0]['dataset_content_hash'][:10]}...) "
                    f"clashes with existing DB doc "
                    f"{collisions[0]['db_document_id']}."
                )
                warnings.append(msg)
                log.error(msg)
            else:
                status = "ok"
                log.info("Dry-run OK: no collisions detected.")
        finally:
            # Always rollback the read-only transaction. COMMIT would also
            # work for a READ ONLY transaction (no writes happened), but
            # ROLLBACK is more explicit about the dry-run intent.
            try:
                conn.execute("ROLLBACK")
            except psycopg.Error:
                pass
    finally:
        conn.close()

    return _finish(
        report=build_report(
            mode="dry-run",
            source_file=data_file,
            valid=valid,
            invalid=invalid,
            agg=agg,
            schema_audit=schema_audit if "schema_audit" in locals() else None,
            db_before=db_state if "db_state" in locals() else None,
            collisions=collisions if "collisions" in locals() else [],
            load_stats=None,
            db_after=None,
            safe_conn_label=safe_label,
            started_at=started,
            finished_at=datetime.now(timezone.utc),
            status=status,
            warnings=warnings,
        ),
        report_path=report_path,
    )


def run_load(
    *,
    data_file: Path,
    env_file: Path,
    log: logging.Logger,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Real load: validation + audit + collision check, then one atomic load."""
    started = datetime.now(timezone.utc)
    warnings: list[str] = []

    valid, invalid = parse_and_validate_file(data_file, log)
    if invalid:
        return _finish(
            report=build_report(
                mode="load",
                source_file=data_file,
                valid=valid,
                invalid=invalid,
                agg=Aggregates(),
                schema_audit=None,
                db_before=None,
                collisions=[],
                load_stats=None,
                db_after=None,
                safe_conn_label=None,
                started_at=started,
                finished_at=datetime.now(timezone.utc),
                status="validation_failed",
                warnings=warnings,
            ),
            report_path=report_path,
        )

    agg = compute_aggregates(valid, log)

    conn, safe_label = connect(env_file, log)
    try:
        # 1. Audit + collision detection in a READ ONLY transaction first
        conn.execute("BEGIN READ ONLY")
        try:
            schema_audit = audit_schema(conn, log)
            db_state = fetch_existing_db_state(conn)
            collisions = detect_collisions(valid, db_state)
        finally:
            try:
                conn.execute("ROLLBACK")
            except psycopg.Error:
                pass

        if collisions:
            msg = (
                f"{len(collisions)} content_hash collision(s) detected. "
                "Aborting before any write. First: dataset doc "
                f"{collisions[0]['dataset_document_id']} (hash "
                f"{collisions[0]['dataset_content_hash'][:10]}...) "
                f"clashes with existing DB doc "
                f"{collisions[0]['db_document_id']}."
            )
            warnings.append(msg)
            log.error(msg)
            return _finish(
                report=build_report(
                    mode="load",
                    source_file=data_file,
                    valid=valid,
                    invalid=invalid,
                    agg=agg,
                    schema_audit=schema_audit,
                    db_before=db_state,
                    collisions=collisions,
                    load_stats=None,
                    db_after=None,
                    safe_conn_label=safe_label,
                    started_at=started,
                    finished_at=datetime.now(timezone.utc),
                    status="collision_detected",
                    warnings=warnings,
                ),
                report_path=report_path,
            )

        # 2. Perform the load in a separate, read-write transaction.
        load_stats = perform_load(conn, valid, agg, log)

        # 3. Re-read the final DB state from the same connection (autocommit
        # is False; perform_load's `with conn.transaction()` already
        # committed, so the next query runs in a fresh implicit transaction).
        db_after = fetch_existing_db_state(conn)
    finally:
        conn.close()

    return _finish(
        report=build_report(
            mode="load",
            source_file=data_file,
            valid=valid,
            invalid=invalid,
            agg=agg,
            schema_audit=schema_audit if "schema_audit" in locals() else None,
            db_before=db_state if "db_state" in locals() else None,
            collisions=collisions if "collisions" in locals() else [],
            load_stats=load_stats,
            db_after=db_after,
            safe_conn_label=safe_label,
            started_at=started,
            finished_at=datetime.now(timezone.utc),
            status="ok",
            warnings=warnings,
        ),
        report_path=report_path,
    )


def _finish(*, report: dict[str, Any], report_path: Path | None) -> dict[str, Any]:
    """Print the text report to stdout, optionally write JSON to report_path."""
    sys.stdout.write(render_text_report(report))
    sys.stdout.write("\n")
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    return report


# ============================================================================
# CLI
# ============================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="load_v3.py",
        description=(
            "Fanoosverse V3 dataset loader. Dry-run by default; "
            "writes only with --load."
        ),
    )
    here = Path(__file__).resolve().parent
    p.add_argument(
        "--file",
        type=Path,
        default=here / DEFAULT_DATA_FILE_NAME,
        help=f"Path to the JSONL file (default: {DEFAULT_DATA_FILE_NAME} next to this script).",
    )
    p.add_argument(
        "--load",
        action="store_true",
        help="Run the real load (write to DB). Without this flag the loader "
        "is a dry-run that performs validation, schema audit and collision "
        "detection only.",
    )
    p.add_argument(
        "--env-file",
        type=Path,
        default=here / DEFAULT_ENV_FILE,
        help="Path to the environment file with DATABASE_URL "
        f"(default: {DEFAULT_ENV_FILE} next to this script).",
    )
    p.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity (default: INFO).",
    )
    p.add_argument(
        "--report-file",
        type=Path,
        default=None,
        help="If set, write the full report as JSON to this path.",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    log = setup_logging(args.log_level)

    data_file: Path = args.file
    env_file: Path = args.env_file
    if not data_file.exists():
        log.error("JSONL file not found: %s", data_file)
        return 2

    try:
        if args.load:
            run_load(
                data_file=data_file,
                env_file=env_file,
                log=log,
                report_path=args.report_file,
            )
        else:
            run_dry_run(
                data_file=data_file,
                env_file=env_file,
                log=log,
                report_path=args.report_file,
            )
    except SchemaAuditError as exc:
        log.error("Schema audit failed: %s", exc)
        return 3
    except CollisionError as exc:
        log.error("Collision: %s", exc)
        return 4
    except DatabaseConnectionError as exc:
        log.error("DB connection error: %s", exc)
        return 5
    except LoaderError as exc:
        log.error("Loader error: %s", exc)
        return 6
    except psycopg.Error as exc:
        # Do not include the DSN; psycopg error str() may leak the host.
        log.error("Database error: %s", _redact(str(exc)))
        return 7

    return 0


if __name__ == "__main__":
    sys.exit(main())
