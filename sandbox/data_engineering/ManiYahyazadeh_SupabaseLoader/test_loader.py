"""
Unit tests for load_v3.py.

All tests are offline — no live PostgreSQL connection is required. DB
behaviour (transaction, rollback, idempotency, "no writes in dry-run",
preservation of source_url / is_expired on update) is verified through a
small in-memory fake connection.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

# Make load_v3 importable when pytest is run from any cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import load_v3 as L  # noqa: E402


# ----------------------------------------------------------------------------
# Fixtures and helpers
# ----------------------------------------------------------------------------


def make_hash(s: str = "default") -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def make_record(**overrides: Any) -> dict[str, Any]:
    """Return a fully valid JobAd dict; overrides apply on top."""
    base: dict[str, Any] = {
        "document_id": "job_test_0001",
        "collector": "test",
        "source_type": "job_posting",
        "organization": "Test Co.",
        "role_title": "Backend Developer",
        "role_normalized": "backend_developer",
        "domain": "engineering",
        "seniority": ["mid"],
        "skills_required": ["Python", "SQL"],
        "skills_preferred": ["Docker"],
        "ai_skills": ["Deep Learning"],
        "tools": ["Git"],
        "soft_skills": ["Communication"],
        "employment_type": ["full_time"],
        "work_mode": ["onsite"],
        "location": "Tehran",
        "experience_years_min": 3,
        "language": ["Persian", "English"],
        "salary_min": 100_000_000,
        "salary_max": 200_000_000,
        "salary_currency": "IRR",
        "benefits": ["lunch"],
        "education": ["Bachelor"],
        "education_degree": ["bachelor"],
        "education_field": ["Computer Science"],
        "military_service_requirement": ["completed_only"],
        "gender_requirement": ["any"],
        "age_min": 25,
        "age_max": 40,
        "company_size_min": 50,
        "company_size_max": 200,
        "industry": "Tech",
        "compensation_type": "salary",
        "internship_duration_months": None,
        "source_date": "2026-01-15",
        "collected_at": "2026-01-20",
        "text": "Sample job description text",
        "content_hash": make_hash("0001"),
        "evidence_notes": ["note1"],
        "candidate_new_skill": ["new_skill"],
        "version": "v3",
    }
    base.update(overrides)
    return base


def write_jsonl(path: Path, records: list[dict[str, Any] | str]) -> None:
    """Write records as a JSONL file. Strings are written verbatim (allows
    writing invalid JSON lines for negative tests)."""
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            if isinstance(r, str):
                fh.write(r + "\n")
            else:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")


@pytest.fixture()
def log() -> logging.Logger:
    return logging.getLogger("fanoos.test")


# ----------------------------------------------------------------------------
# 1. JSONL reading and parsing
# ----------------------------------------------------------------------------


class TestJsonlReading:
    def test_reads_valid_jsonl(self, tmp_path: Path, log):
        f = tmp_path / "data.jsonl"
        write_jsonl(f, [make_record(), make_record(document_id="job_test_0002", content_hash=make_hash("0002"))])
        valid, invalid = L.parse_and_validate_file(f, log)
        assert len(valid) == 2
        assert len(invalid) == 0

    def test_skips_blank_lines(self, tmp_path: Path, log):
        f = tmp_path / "data.jsonl"
        f.write_text(
            json.dumps(make_record()) + "\n\n\n"
            + json.dumps(make_record(document_id="job_test_0002", content_hash=make_hash("0002"))) + "\n",
            encoding="utf-8",
        )
        valid, invalid = L.parse_and_validate_file(f, log)
        assert len(valid) == 2
        assert len(invalid) == 0

    def test_invalid_json_line_is_reported(self, tmp_path: Path, log):
        f = tmp_path / "data.jsonl"
        write_jsonl(f, ["this is not json {"])
        valid, invalid = L.parse_and_validate_file(f, log)
        assert valid == []
        assert len(invalid) == 1
        assert invalid[0].line == 1
        assert "invalid JSON" in invalid[0].errors[0]

    def test_non_object_top_level_is_reported(self, tmp_path: Path, log):
        f = tmp_path / "data.jsonl"
        write_jsonl(f, ["[1, 2, 3]", '"a string"', "42"])
        valid, invalid = L.parse_and_validate_file(f, log)
        assert valid == []
        assert len(invalid) == 3
        assert all("not an object" in inv.errors[0] for inv in invalid)

    def test_missing_file_raises(self, tmp_path: Path, log):
        with pytest.raises(L.LoaderError):
            L.parse_and_validate_file(tmp_path / "nope.jsonl", log)


# ----------------------------------------------------------------------------
# 2. Validation (Pydantic + cross-field rules)
# ----------------------------------------------------------------------------


class TestValidation:
    def test_valid_record_passes(self):
        m = L.JobAdRecord.model_validate(make_record())
        assert m.document_id == "job_test_0001"

    def test_unknown_field_rejected(self):
        r = make_record(bogus_field="nope")
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(r)

    def test_missing_required_field_rejected(self):
        r = make_record()
        del r["role_title"]
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(r)

    def test_document_id_must_be_nonempty(self):
        r = make_record(document_id="   ")
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(r)

    def test_content_hash_must_be_64_hex(self):
        # 63 chars -> fail
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(make_record(content_hash="a" * 63))
        # not hex -> fail
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(make_record(content_hash="z" * 64))
        # uppercase also rejected (lowercase only by spec)
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(make_record(content_hash="A" * 64))

    def test_invalid_employment_type_enum_rejected(self):
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(make_record(employment_type=["moonlight"]))

    def test_invalid_work_mode_enum_rejected(self):
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(make_record(work_mode=["teleport"]))

    def test_invalid_education_degree_rejected(self):
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(make_record(education_degree=["kindergarten"]))

    def test_invalid_military_service_rejected(self):
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(make_record(military_service_requirement=["nope"]))

    def test_invalid_gender_rejected(self):
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(make_record(gender_requirement=["robots"]))

    def test_extended_military_enum_accepted(self):
        # These were missing from the spec list but are valid per schema.py.
        m = L.JobAdRecord.model_validate(
            make_record(military_service_requirement=["exempt_only", "pending_accepted"])
        )
        assert "exempt_only" in m.military_service_requirement

    def test_extended_education_degree_enum_accepted(self):
        m = L.JobAdRecord.model_validate(
            make_record(education_degree=["secondary", "post_secondary", "professional_doctorate"])
        )
        assert "professional_doctorate" in m.education_degree

    def test_invalid_date_rejected(self):
        with pytest.raises(Exception):
            L.JobAdRecord.model_validate(make_record(collected_at="not-a-date"))

    def test_salary_min_gt_max_rejected_in_file(self, tmp_path: Path, log):
        f = tmp_path / "data.jsonl"
        write_jsonl(f, [make_record(salary_min=300, salary_max=200)])
        valid, invalid = L.parse_and_validate_file(f, log)
        assert len(valid) == 0
        assert len(invalid) == 1
        assert any("salary_min > salary_max" in e for e in invalid[0].errors)

    def test_age_min_gt_max_rejected_in_file(self, tmp_path: Path, log):
        f = tmp_path / "data.jsonl"
        write_jsonl(f, [make_record(age_min=50, age_max=40)])
        valid, invalid = L.parse_and_validate_file(f, log)
        assert len(invalid) == 1
        assert any("age_min > age_max" in e for e in invalid[0].errors)

    def test_company_size_min_gt_max_rejected(self, tmp_path: Path, log):
        f = tmp_path / "data.jsonl"
        write_jsonl(f, [make_record(company_size_min=500, company_size_max=200)])
        valid, invalid = L.parse_and_validate_file(f, log)
        assert len(invalid) == 1
        assert any("company_size_min > company_size_max" in e for e in invalid[0].errors)


# ----------------------------------------------------------------------------
# 3. Duplicate detection within the file
# ----------------------------------------------------------------------------


class TestIntraFileDuplicates:
    def test_duplicate_document_id_within_file(self, tmp_path: Path, log):
        f = tmp_path / "data.jsonl"
        write_jsonl(
            f,
            [
                make_record(),
                make_record(content_hash=make_hash("0002")),  # same document_id
            ],
        )
        valid, invalid = L.parse_and_validate_file(f, log)
        assert len(valid) == 1
        assert len(invalid) == 1
        assert "duplicate document_id" in invalid[0].errors[0]

    def test_duplicate_content_hash_within_file(self, tmp_path: Path, log):
        f = tmp_path / "data.jsonl"
        write_jsonl(
            f,
            [
                make_record(),
                make_record(document_id="job_test_0002", content_hash=make_hash("0001")),  # same hash
            ],
        )
        valid, invalid = L.parse_and_validate_file(f, log)
        assert len(valid) == 1
        assert len(invalid) == 1
        assert "duplicate content_hash" in invalid[0].errors[0]


# ----------------------------------------------------------------------------
# 4. Conservative name normalization
# ----------------------------------------------------------------------------


class TestNormalization:
    def test_strip(self):
        assert L.normalize_text("  hello  ") == "hello"

    def test_collapse_internal_whitespace(self):
        assert L.normalize_text("hello    world") == "hello world"
        assert L.normalize_text("a\t b\n c") == "a b c"

    def test_nfc_normalization(self):
        # NFKC and composed characters. NFC normalizes the canonical
        # composition. The string with U+0041 U+0301 (A + combining acute)
        # should equal the precomposed U+00C1 (Á).
        a_decomposed = "A\u0301"
        a_precomposed = "\u00C1"
        assert L.normalize_text(a_decomposed) == L.normalize_text(a_precomposed)

    def test_none_passes_through(self):
        assert L.normalize_text(None) is None

    def test_empty_string_to_empty(self):
        assert L.normalize_text("") == ""

    def test_whitespace_only_to_empty(self):
        assert L.normalize_text("   ") == ""

    def test_no_case_folding(self):
        # Conservative normalization MUST NOT lowercase.
        assert L.normalize_text("Python") == "Python"
        assert L.normalize_text("python") == "python"
        # Different canonical forms stay different.
        assert L.normalize_text("Python") != L.normalize_text("python")

    def test_no_semantic_merge(self):
        # Even visually similar names are NOT merged.
        assert L.normalize_text("Google") != L.normalize_text("Google LLC")
        assert L.normalize_text("Microsoft") != L.normalize_text("MicroSoft")

    def test_is_blank(self):
        assert L.is_blank(None) is True
        assert L.is_blank("") is True
        assert L.is_blank("   ") is True
        assert L.is_blank([]) is False
        assert L.is_blank("x") is False


# ----------------------------------------------------------------------------
# 5. Skill extraction across all 5 categories
# ----------------------------------------------------------------------------


class TestSkillExtraction:
    def test_extracts_all_five_categories(self, log):
        rec = L.ValidRecord(
            line=1,
            raw={},
            model=L.JobAdRecord.model_validate(make_record()),
        )
        agg = L.compute_aggregates([rec], log)
        # All five canonical skill names should be in the unique set.
        assert "Python" in agg.unique_skills
        assert "SQL" in agg.unique_skills
        assert "Docker" in agg.unique_skills
        assert "Deep Learning" in agg.unique_skills
        assert "Git" in agg.unique_skills
        assert "Communication" in agg.unique_skills

        # All five relation types should be present.
        counts = agg.relation_counts()
        assert counts["required"] == 2  # Python, SQL
        assert counts["preferred"] == 1
        assert counts["ai_skill"] == 1
        assert counts["tool"] == 1
        assert counts["soft_skill"] == 1

    def test_no_duplicate_skill_in_unique_set(self, log):
        rec = L.ValidRecord(
            line=1,
            raw={},
            model=L.JobAdRecord.model_validate(
                make_record(
                    skills_required=["Python", "SQL"],
                    skills_preferred=["Python"],  # Python also appears in preferred
                    ai_skills=["SQL"],  # SQL also appears in ai_skills
                    tools=[],
                    soft_skills=[],
                )
            ),
        )
        agg = L.compute_aggregates([rec], log)
        # The unique skill set should have 2 entries (Python, SQL), not 4.
        assert agg.unique_skills == {"Python", "SQL"}
        # The relations set should have 4 entries:
        # (doc, Python, required), (doc, SQL, required),
        # (doc, Python, preferred), (doc, SQL, ai_skill)
        assert len(agg.skill_relations) == 4
        # Verify the same skill can have multiple relation_types for one ad.
        types_for_python = {r[2] for r in agg.skill_relations if r[1] == "Python"}
        assert types_for_python == {"required", "preferred"}

    def test_skill_can_have_multiple_relation_types_for_one_ad(self, log):
        rec = L.ValidRecord(
            line=1,
            raw={},
            model=L.JobAdRecord.model_validate(
                make_record(
                    skills_required=["Python"],
                    skills_preferred=["Python"],
                    ai_skills=["Python"],
                    tools=["Python"],
                    soft_skills=["Python"],
                )
            ),
        )
        agg = L.compute_aggregates([rec], log)
        assert agg.unique_skills == {"Python"}
        assert len(agg.skill_relations) == 5
        relation_types = {r[2] for r in agg.skill_relations}
        assert relation_types == {"required", "preferred", "ai_skill", "tool", "soft_skill"}

    def test_empty_skill_lists_are_ignored(self, log):
        rec = L.ValidRecord(
            line=1,
            raw={},
            model=L.JobAdRecord.model_validate(
                make_record(
                    skills_required=[],
                    skills_preferred=[],
                    ai_skills=[],
                    tools=[],
                    soft_skills=[],
                )
            ),
        )
        agg = L.compute_aggregates([rec], log)
        assert agg.unique_skills == set()
        assert agg.skill_relations == []

    def test_whitespace_only_skill_names_are_dropped(self, log):
        rec = L.ValidRecord(
            line=1,
            raw={},
            model=L.JobAdRecord.model_validate(
                make_record(
                    skills_required=["Python", "  ", ""],
                    skills_preferred=[],
                    ai_skills=[],
                    tools=[],
                    soft_skills=[],
                )
            ),
        )
        agg = L.compute_aggregates([rec], log)
        assert agg.unique_skills == {"Python"}

    def test_skills_normalized_conservatively(self, log):
        rec = L.ValidRecord(
            line=1,
            raw={},
            model=L.JobAdRecord.model_validate(
                make_record(
                    skills_required=["   Python   ", "  SQL    Server  "],
                )
            ),
        )
        agg = L.compute_aggregates([rec], log)
        assert "Python" in agg.unique_skills
        assert "SQL Server" in agg.unique_skills
        # The original spaces were stripped / collapsed, not preserved.
        assert "   Python   " not in agg.unique_skills


# ----------------------------------------------------------------------------
# 6. Company extraction and normalization
# ----------------------------------------------------------------------------


class TestCompanies:
    def test_organization_empty_yields_no_company(self, log):
        rec = L.ValidRecord(
            line=1,
            raw={},
            model=L.JobAdRecord.model_validate(make_record(organization=None)),
        )
        agg = L.compute_aggregates([rec], log)
        assert agg.unique_companies == {}

    def test_organization_whitespace_only_yields_no_company(self, log):
        rec = L.ValidRecord(
            line=1,
            raw={},
            model=L.JobAdRecord.model_validate(make_record(organization="   ")),
        )
        agg = L.compute_aggregates([rec], log)
        assert agg.unique_companies == {}

    def test_two_companies_with_extra_whitespace_collapse_to_one(self, log):
        r1 = L.ValidRecord(
            line=1, raw={},
            model=L.JobAdRecord.model_validate(make_record(organization="  Test   Co  ")),
        )
        r2 = L.ValidRecord(
            line=2, raw={},
            model=L.JobAdRecord.model_validate(
                make_record(document_id="job_test_0002", content_hash=make_hash("0002"), organization="Test Co")
            ),
        )
        agg = L.compute_aggregates([r1, r2], log)
        assert list(agg.unique_companies.keys()) == ["Test Co"]

    def test_two_visually_similar_companies_stay_separate(self, log):
        r1 = L.ValidRecord(
            line=1, raw={},
            model=L.JobAdRecord.model_validate(make_record(organization="Google")),
        )
        r2 = L.ValidRecord(
            line=2, raw={},
            model=L.JobAdRecord.model_validate(
                make_record(document_id="job_test_0002", content_hash=make_hash("0002"), organization="Google LLC")
            ),
        )
        agg = L.compute_aggregates([r1, r2], log)
        assert len(agg.unique_companies) == 2
        assert "Google" in agg.unique_companies
        assert "Google LLC" in agg.unique_companies


# ----------------------------------------------------------------------------
# 7. content_hash collision detection against the DB
# ----------------------------------------------------------------------------


class TestCollisions:
    def test_no_collision_when_doc_id_matches(self):
        h = make_hash("0001")
        valid = [L.ValidRecord(
            line=1, raw={},
            model=L.JobAdRecord.model_validate(make_record(content_hash=h)),
        )]
        db_state = {
            "counts": {},
            "documents": {"job_test_0001": h},
            "hashes": {h: "job_test_0001"},
        }
        collisions = L.detect_collisions(valid, db_state)
        assert collisions == []

    def test_collision_when_same_hash_has_different_doc_id(self):
        h = make_hash("0001")
        valid = [L.ValidRecord(
            line=1, raw={},
            model=L.JobAdRecord.model_validate(
                make_record(document_id="job_test_0002", content_hash=h)
            ),
        )]
        db_state = {
            "counts": {},
            "documents": {"job_test_0001": h},
            "hashes": {h: "job_test_0001"},  # DB has hash h -> job_test_0001
        }
        collisions = L.detect_collisions(valid, db_state)
        assert len(collisions) == 1
        assert collisions[0]["dataset_document_id"] == "job_test_0002"
        assert collisions[0]["db_document_id"] == "job_test_0001"
        assert collisions[0]["dataset_content_hash"] == h

    def test_no_collision_when_hash_is_brand_new(self):
        valid = [L.ValidRecord(
            line=1, raw={},
            model=L.JobAdRecord.model_validate(
                make_record(document_id="job_test_0001", content_hash=make_hash("new"))
            ),
        )]
        db_state = {"counts": {}, "documents": {}, "hashes": {}}
        assert L.detect_collisions(valid, db_state) == []


# ----------------------------------------------------------------------------
# 8. Job ad row builder
# ----------------------------------------------------------------------------


class TestBuildJobAdRow:
    def test_returns_all_columns(self):
        vr = L.ValidRecord(
            line=1, raw={},
            model=L.JobAdRecord.model_validate(make_record()),
        )
        row = L.build_job_ad_row(vr, company_id=42)
        # Every column we expect is present.
        for col in L.JOB_AD_INSERT_COLUMNS:
            assert col in row, f"missing column {col}"
        assert row["company_id"] == 42
        assert row["seniority"] == ["mid"]
        assert row["employment_type"] == ["full_time"]
        assert row["collected_at"] == date(2026, 1, 20)
        assert row["source_date"] == date(2026, 1, 15)

    def test_company_id_none_when_organization_empty(self):
        vr = L.ValidRecord(
            line=1, raw={},
            model=L.JobAdRecord.model_validate(make_record(organization=None)),
        )
        row = L.build_job_ad_row(vr, company_id=None)
        assert row["company_id"] is None
        assert row["organization"] is None

    def test_dates_become_date_objects(self):
        vr = L.ValidRecord(
            line=1, raw={},
            model=L.JobAdRecord.model_validate(make_record(source_date=None)),
        )
        row = L.build_job_ad_row(vr, company_id=None)
        assert row["source_date"] is None
        assert isinstance(row["collected_at"], date)

    def test_preserves_raw_organization_text(self):
        # The raw organization text is written verbatim to the organization
        # column. Only the canonical form is used for the FK lookup.
        vr = L.ValidRecord(
            line=1, raw={},
            model=L.JobAdRecord.model_validate(make_record(organization="  Test   Co.  ")),
        )
        row = L.build_job_ad_row(vr, company_id=1)
        # organization is the raw text (not normalized)
        assert row["organization"] == "  Test   Co.  "

    def test_source_url_and_is_expired_not_in_row(self):
        vr = L.ValidRecord(
            line=1, raw={},
            model=L.JobAdRecord.model_validate(make_record()),
        )
        row = L.build_job_ad_row(vr, company_id=1)
        assert "source_url" not in row
        assert "is_expired" not in row
        assert "raw_json" not in row


# ----------------------------------------------------------------------------
# 9. SQL builders — preservation of source_url and is_expired
# ----------------------------------------------------------------------------


class TestSqlBuilders:
    def _str(self, sql_obj: Any) -> str:
        # psycopg3 sql.Composable exposes as_string(context); we use a
        # placeholder context that returns str() form.
        try:
            return sql_obj.as_string(None)
        except Exception:
            return str(sql_obj)

    def test_companies_upsert_has_on_conflict_returning_id(self):
        s = self._str(L._upsert_companies_sql())
        assert "INSERT INTO companies" in s
        assert "ON CONFLICT (canonical_name)" in s
        assert "RETURNING id" in s

    def test_skills_upsert_has_on_conflict_returning_id(self):
        s = self._str(L._upsert_skills_sql())
        assert "INSERT INTO skills" in s
        assert "ON CONFLICT (canonical_name)" in s
        assert "RETURNING id" in s

    def test_job_ad_upsert_omits_source_url_and_is_expired(self):
        s = self._str(L._upsert_job_ad_sql())
        assert "ON CONFLICT (document_id) DO UPDATE" in s
        # The INSERT column list must NOT contain source_url or is_expired.
        assert "source_url" not in s
        assert "is_expired" not in s
        # raw_json (legacy) must also be absent.
        assert "raw_json" not in s
        # The SET clause must include updated_at = NOW()
        assert "updated_at = NOW()" in s

    def test_delete_job_skills_uses_any(self):
        s = self._str(L._delete_job_skills_sql())
        assert "DELETE FROM job_skills" in s
        assert "job_id = ANY" in s

    def test_insert_job_skills_has_on_conflict_do_nothing(self):
        s = self._str(L._insert_job_skills_sql())
        assert "INSERT INTO job_skills" in s
        assert "ON CONFLICT (job_id, skill_id, relation_type) DO NOTHING" in s


# ----------------------------------------------------------------------------
# 10. Fake DB connection for transaction / dry-run / rollback tests
# ----------------------------------------------------------------------------


class _FakeReturningRows:
    """Iterable returned by FakeCursor.executemany(returning=True)."""

    def __init__(self, rows: list[tuple]):
        self._rows = rows

    def __enter__(self):
        return iter(self._rows)

    def __exit__(self, *a):
        return False


class FakeCursor:
    """In-memory cursor that records every SQL statement."""

    def __init__(self, conn: "FakeConn"):
        self.conn = conn
        self.rowcount: int | None = 0
        self._next_fetchall: list[tuple] = []
        self._next_fetchone: tuple | None = None
        # Stable id assignment for canonical names so upserts round-trip.
        self._company_id_seq = 1
        self._skill_id_seq = 1

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        sql_str = sql.as_string(None) if hasattr(sql, "as_string") else str(sql)
        self.conn.executed.append((sql_str, params))
        if self.conn.fail_on_sql_substr and self.conn.fail_on_sql_substr in sql_str:
            raise RuntimeError(f"injected failure on SQL containing {self.conn.fail_on_sql_substr!r}")
        # Respond to known queries with sensible fake data.
        if "COUNT(*)" in sql_str and "UNION" in sql_str:
            self._next_fetchall = [
                ("companies", 0), ("job_ads", 0), ("skills", 0), ("job_skills", 0),
            ]
        elif "document_id, content_hash FROM job_ads" in sql_str:
            # Returning existing (document_id, content_hash) pairs.
            self._next_fetchall = list(self.conn.existing_ads)
        elif "INSERT INTO companies" in sql_str and "RETURNING id" in sql_str:
            # Upsert company: return (id, canonical_name).
            canonical = params[0] if params else None
            self._next_fetchone = (self._company_id_seq, canonical)
            self._company_id_seq += 1
        elif "INSERT INTO skills" in sql_str and "RETURNING id" in sql_str:
            # Upsert skill: return (id, canonical_name).
            canonical = params[0] if params else None
            self._next_fetchone = (self._skill_id_seq, canonical)
            self._skill_id_seq += 1
        self.rowcount = 1

    def executemany(self, sql, params, returning=False):
        sql_str = sql.as_string(None) if hasattr(sql, "as_string") else str(sql)
        self.conn.executed.append((sql_str, list(params)))
        # Generate fake returning rows: (id, canonical_name) pairs.
        rows = [(i + 1, p[0]) for i, p in enumerate(params)]
        return _FakeReturningRows(rows)

    def fetchall(self):
        rows = self._next_fetchall
        self._next_fetchall = []
        return rows

    def fetchone(self):
        if self._next_fetchone is not None:
            row = self._next_fetchone
            self._next_fetchone = None
            return row
        rows = self._next_fetchall
        self._next_fetchall = []
        return rows[0] if rows else None


class _TxnCtx:
    def __init__(self, conn: "FakeConn"):
        self.conn = conn

    def __enter__(self):
        self.conn.transactions_started += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            self.conn.commits += 1
        else:
            self.conn.rollbacks += 1
        return False  # propagate exceptions


class FakeConn:
    def __init__(self, *, existing_ads: list[tuple[str, str]] | None = None,
                 fail_on_sql_substr: str | None = None):
        self.executed: list[tuple[str, Any]] = []
        self.existing_ads = existing_ads or []
        self.commits = 0
        self.rollbacks = 0
        self.transactions_started = 0
        self.closed = False
        self.fail_on_sql_substr = fail_on_sql_substr

    def transaction(self):
        return _TxnCtx(self)

    def cursor(self):
        return FakeCursor(self)

    def execute(self, sql, params=None):
        sql_str = sql.as_string(None) if hasattr(sql, "as_string") else str(sql)
        self.executed.append((sql_str, params))
        if self.fail_on_sql_substr and self.fail_on_sql_substr in sql_str:
            raise RuntimeError(f"injected failure on SQL containing {self.fail_on_sql_substr!r}")

    def close(self):
        self.closed = True


def _make_valid_records(n: int = 1) -> list[L.ValidRecord]:
    out = []
    for i in range(1, n + 1):
        rec = make_record(
            document_id=f"job_test_{i:04d}",
            content_hash=make_hash(f"{i:04d}"),
            organization=f"Company {i}",
        )
        out.append(L.ValidRecord(line=i, raw=rec, model=L.JobAdRecord.model_validate(rec)))
    return out


# ----------------------------------------------------------------------------
# 11. perform_load — transaction + rollback + idempotency
# ----------------------------------------------------------------------------


class TestPerformLoad:
    def test_perform_load_runs_upserts_in_order(self, log):
        valid = _make_valid_records(2)
        agg = L.compute_aggregates(valid, log)
        conn = FakeConn()

        stats = L.perform_load(conn, valid, agg, log)

        # We should see exactly one transaction, committed.
        assert conn.commits == 1
        assert conn.rollbacks == 0

        sqls = [s for s, _ in conn.executed]
        # Companies upsert
        assert any("INSERT INTO companies" in s for s in sqls)
        # Skills upsert
        assert any("INSERT INTO skills" in s for s in sqls)
        # Job ads upsert
        assert any("INSERT INTO job_ads" in s and "ON CONFLICT (document_id)" in s for s in sqls)
        # Job skills delete + insert
        assert any("DELETE FROM job_skills" in s for s in sqls)
        assert any("INSERT INTO job_skills" in s and "ON CONFLICT" in s for s in sqls)

    def test_perform_load_rolls_back_on_error(self, log):
        valid = _make_valid_records(2)
        agg = L.compute_aggregates(valid, log)
        conn = FakeConn(fail_on_sql_substr="INSERT INTO job_ads")

        with pytest.raises(RuntimeError):
            L.perform_load(conn, valid, agg, log)
        # The transaction must have been rolled back, not committed.
        assert conn.rollbacks == 1
        assert conn.commits == 0

    def test_perform_load_idempotent_across_two_runs(self, log):
        valid = _make_valid_records(2)
        agg = L.compute_aggregates(valid, log)

        conn1 = FakeConn()
        L.perform_load(conn1, valid, agg, log)
        conn2 = FakeConn()
        L.perform_load(conn2, valid, agg, log)
        # Both runs should execute the same sequence of SQL statements.
        assert [s for s, _ in conn1.executed] == [s for s, _ in conn2.executed]

    def test_perform_load_builds_skill_id_mapping(self, log):
        valid = _make_valid_records(1)
        # Add extra skills
        valid[0].model.skills_required = ["Python", "SQL"]
        agg = L.compute_aggregates(valid, log)
        conn = FakeConn()
        L.perform_load(conn, valid, agg, log)
        # The skill_id mapping should contain every unique skill.
        assert set(agg.skill_id_by_canonical.keys()) == agg.unique_skills
        # All relations should have been queued for insert.
        assert len([s for s, _ in conn.executed if "INSERT INTO job_skills" in s]) == 1

    def test_perform_load_omits_source_url_and_is_expired(self, log):
        valid = _make_valid_records(1)
        agg = L.compute_aggregates(valid, log)
        conn = FakeConn()
        L.perform_load(conn, valid, agg, log)
        # The job_ads INSERT SQL must not mention source_url or is_expired.
        for s, _ in conn.executed:
            if "INSERT INTO job_ads" in s:
                assert "source_url" not in s
                assert "is_expired" not in s
                assert "raw_json" not in s


# ----------------------------------------------------------------------------
# 12. Dry-run writes nothing
# ----------------------------------------------------------------------------


class TestDryRunWritesNothing:
    def test_dry_run_does_not_modify_db(self, tmp_path: Path, log):
        f = tmp_path / "data.jsonl"
        write_jsonl(f, [make_record()])
        env_file = tmp_path / "pass.env"

        conn = FakeConn()
        # Patch connect() to return our fake, and patch audit_schema to skip
        # the live information_schema queries by returning a minimal OK report.
        fake_audit_report = {
            "tables": list(L.EXPECTED_TABLES),
            "columns": {t: [] for t in L.EXPECTED_TABLES},
            "primary_keys": {"companies": ["id"], "job_ads": ["document_id"], "skills": ["id"], "job_skills": ["job_id", "skill_id", "relation_type"]},
            "unique_constraints": {"companies": ["canonical_name"], "job_ads": ["content_hash"], "skills": ["canonical_name"]},
            "foreign_keys": [
                {"table_name": "job_ads", "column_name": "company_id", "foreign_table": "companies", "foreign_column": "id", "delete_rule": "NO ACTION", "update_rule": "NO ACTION"},
                {"table_name": "job_skills", "column_name": "job_id", "foreign_table": "job_ads", "foreign_column": "document_id", "delete_rule": "CASCADE", "update_rule": "NO ACTION"},
                {"table_name": "job_skills", "column_name": "skill_id", "foreign_table": "skills", "foreign_column": "id", "delete_rule": "CASCADE", "update_rule": "NO ACTION"},
            ],
            "identity_columns": {"companies": {"column": "id", "generation": "BY DEFAULT"}, "skills": {"column": "id", "generation": "BY DEFAULT"}},
            "rls_enabled": {t: True for t in L.EXPECTED_TABLES},
            "policies": [],
            "role": {"current_user": "postgres", "rolsuper": False, "rolbypassrls": True},
            "issues": [],
        }

        with patch.object(L, "connect", return_value=(conn, "user=postgres host=fake dbname=fake")), \
             patch.object(L, "audit_schema", return_value=fake_audit_report), \
             patch.object(L, "fetch_existing_db_state", return_value={"counts": {}, "documents": {}, "hashes": {}}):
            report = L.run_dry_run(
                data_file=f,
                env_file=env_file,
                log=log,
                report_path=None,
            )

        # No INSERT/UPDATE/DELETE may have been issued.
        for s, _ in conn.executed:
            assert "INSERT" not in s, f"unexpected INSERT in dry-run: {s}"
            assert "UPDATE" not in s, f"unexpected UPDATE in dry-run: {s}"
            assert "DELETE" not in s, f"unexpected DELETE in dry-run: {s}"
        # No transaction was COMMITTED (only a READ ONLY BEGIN/ROLLBACK pair).
        assert conn.commits == 0
        assert report["mode"] == "dry-run"
        assert report["status"] == "ok"


# ----------------------------------------------------------------------------
# 13. Reporting
# ----------------------------------------------------------------------------


class TestReport:
    def test_build_report_contains_all_required_sections(self):
        started = L.datetime.now(L.timezone.utc)
        finished = started
        report = L.build_report(
            mode="dry-run",
            source_file=Path("/tmp/x.jsonl"),
            valid=[],
            invalid=[],
            agg=L.Aggregates(),
            schema_audit={"tables": list(L.EXPECTED_TABLES)},
            db_before={"counts": {"companies": 0}},
            collisions=[],
            load_stats=None,
            db_after=None,
            safe_conn_label="user=postgres host=fake",
            started_at=started,
            finished_at=finished,
            status="ok",
        )
        for key in ("mode", "source_file", "validation", "companies", "skills",
                    "job_ads", "job_skills", "schema_audit", "collisions",
                    "database_state", "load_stats"):
            assert key in report, f"missing key {key}"
        assert report["job_skills"]["total"] == 0

    def test_render_text_report_has_header(self):
        started = L.datetime.now(L.timezone.utc)
        report = L.build_report(
            mode="dry-run",
            source_file=Path("/tmp/x.jsonl"),
            valid=[], invalid=[],
            agg=L.Aggregates(),
            schema_audit=None, db_before=None, collisions=[],
            load_stats=None, db_after=None, safe_conn_label=None,
            started_at=started, finished_at=started, status="ok",
        )
        text = L.render_text_report(report)
        assert "FANOOSVERSE V3 LOADER REPORT" in text
        assert "Mode:           dry-run" in text


# ----------------------------------------------------------------------------
# 14. CLI
# ----------------------------------------------------------------------------


class TestCli:
    def test_default_mode_is_dry_run(self):
        args = L.parse_args([])
        assert args.load is False

    def test_load_flag_enables_load_mode(self):
        args = L.parse_args(["--load"])
        assert args.load is True

    def test_file_argument_overrides_default(self, tmp_path: Path):
        custom = tmp_path / "custom.jsonl"
        args = L.parse_args(["--file", str(custom)])
        assert args.file == custom

    def test_report_file_argument(self, tmp_path: Path):
        args = L.parse_args(["--report-file", str(tmp_path / "r.json")])
        assert args.report_file == tmp_path / "r.json"

    def test_log_level_choices(self):
        args = L.parse_args(["--log-level", "DEBUG"])
        assert args.log_level == "DEBUG"
        with pytest.raises(SystemExit):
            L.parse_args(["--log-level", "TRACE"])

    def test_main_returns_2_when_file_missing(self, tmp_path: Path, log):
        rc = L.main(["--file", str(tmp_path / "nope.jsonl")])
        assert rc == 2

    def test_main_runs_dry_run_on_valid_file(self, tmp_path: Path, monkeypatch):
        f = tmp_path / "data.jsonl"
        write_jsonl(f, [make_record()])
        # Patch connect so we don't actually try to open pass.env.
        fake_conn = FakeConn()
        fake_audit = {
            "tables": list(L.EXPECTED_TABLES),
            "columns": {t: [] for t in L.EXPECTED_TABLES},
            "primary_keys": {"companies": ["id"], "job_ads": ["document_id"],
                              "skills": ["id"],
                              "job_skills": ["job_id", "skill_id", "relation_type"]},
            "unique_constraints": {"companies": ["canonical_name"],
                                    "job_ads": ["content_hash"],
                                    "skills": ["canonical_name"]},
            "foreign_keys": [],
            "identity_columns": {"companies": {"column": "id", "generation": "BY DEFAULT"},
                                  "skills": {"column": "id", "generation": "BY DEFAULT"}},
            "rls_enabled": {t: True for t in L.EXPECTED_TABLES},
            "policies": [],
            "role": {"current_user": "postgres", "rolsuper": False, "rolbypassrls": True},
            "issues": [],
        }
        monkeypatch.setattr(L, "connect", lambda *a, **k: (fake_conn, "fake"))
        monkeypatch.setattr(L, "audit_schema", lambda *a, **k: fake_audit)
        monkeypatch.setattr(L, "fetch_existing_db_state", lambda *a, **k: {"counts": {}, "documents": {}, "hashes": {}})
        rc = L.main(["--file", str(f), "--env-file", str(tmp_path / "pass.env")])
        assert rc == 0


# ----------------------------------------------------------------------------
# 15. Full pipeline smoke test (offline): valid file -> aggregates -> report
# ----------------------------------------------------------------------------


class TestEndToEndOffline:
    def test_three_record_dataset_produces_expected_counts(self, tmp_path: Path, log):
        f = tmp_path / "data.jsonl"
        records = [
            make_record(
                document_id=f"job_test_{i:04d}",
                content_hash=make_hash(f"{i:04d}"),
                organization=f"Company {i}",
                skills_required=["Python"],
                skills_preferred=["Docker"],
                ai_skills=["Deep Learning"],
                tools=["Git"],
                soft_skills=["Communication"],
            )
            for i in range(1, 4)
        ]
        write_jsonl(f, records)

        valid, invalid = L.parse_and_validate_file(f, log)
        assert len(valid) == 3
        assert len(invalid) == 0
        agg = L.compute_aggregates(valid, log)

        # 3 companies, 5 unique skills, 5 relations per record * 3 = 15
        assert len(agg.unique_companies) == 3
        assert agg.unique_skills == {"Python", "Docker", "Deep Learning", "Git", "Communication"}
        assert len(agg.skill_relations) == 15
        counts = agg.relation_counts()
        assert counts["required"] == 3
        assert counts["preferred"] == 3
        assert counts["ai_skill"] == 3
        assert counts["tool"] == 3
        assert counts["soft_skill"] == 3

    def test_validation_failures_short_circuit_before_db(self, tmp_path: Path, log, monkeypatch):
        # If validation fails, the loader must NOT touch the database.
        f = tmp_path / "data.jsonl"
        write_jsonl(f, [make_record(salary_min=999, salary_max=1)])

        connect_called = {"v": False}
        def _fail(*a, **k):
            connect_called["v"] = True
            raise AssertionError("connect must not be called when validation fails")

        monkeypatch.setattr(L, "connect", _fail)
        report = L.run_dry_run(
            data_file=f,
            env_file=tmp_path / "pass.env",
            log=log,
            report_path=None,
        )
        assert report["status"] == "validation_failed"
        assert connect_called["v"] is False
