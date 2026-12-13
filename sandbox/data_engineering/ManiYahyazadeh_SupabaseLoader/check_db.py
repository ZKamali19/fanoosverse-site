#!/usr/bin/env python3
"""
check_db.py - Connectivity and state check for the Fanoosverse Supabase DB.

This is a one-shot diagnostic. It prints:
  * the connection label (no DSN, no password);
  * the current role, superuser and BYPASSRLS flags;
  * row counts for the four main tables;
  * whether RLS is enabled on each table;
  * the number of policies per table.

It performs NO writes and is safe to run anytime. For the actual data load,
use load_v3.py (which performs a much deeper schema audit before any write).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    sys.exit("python-dotenv is required (see requirements.txt).")

ENV_FILE = Path(__file__).resolve().parent / "pass.env"
TABLES = ("companies", "job_ads", "skills", "job_skills")


def _redact(text: str) -> str:
    return re.sub(r"(?i)(postgresql://|postgres://)[^\s]+", "<REDACTED_DSN>", text or "")


def _safe_label(dsn: str) -> str:
    host = re.search(r"host=([^\s]+)", dsn)
    db = re.search(r"dbname=([^\s]+)", dsn)
    user = re.search(r"user=([^\s]+)", dsn)
    return f"user={user.group(1) if user else '?'} host={host.group(1) if host else '?'} dbname={db.group(1) if db else '?'}"


def main() -> int:
    if not ENV_FILE.exists():
        sys.exit(f"pass.env not found at {ENV_FILE}. See pass.env.example.")
    load_dotenv(ENV_FILE)
    import os

    dsn = os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_DSN")
    if not dsn:
        sys.exit("DATABASE_URL not set in pass.env.")

    try:
        conn = psycopg.connect(dsn, application_name="fanoos-check-db")
    except psycopg.OperationalError as exc:
        # OperationalError str() leaks host but NOT password. Still redact.
        sys.exit(f"Connection failed: {_redact(str(exc))}")

    print(f"Connected as: {_safe_label(dsn)}")
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT current_user AS current_user,
                       r.rolsuper AS rolsuper,
                       r.rolbypassrls AS rolbypassrls
                FROM pg_roles r WHERE r.rolname = current_user
                """
            )
            role = cur.fetchone() or {}
            print("Role:", role)

            cur.execute(
                """
                SELECT c.relname, c.relrowsecurity, count(p.*) AS policies
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                LEFT JOIN pg_policies p
                  ON p.tablename = c.relname AND p.schemaname = n.nspname
                WHERE c.relname = ANY(%s) AND n.nspname = 'public'
                GROUP BY c.relname, c.relrowsecurity
                ORDER BY c.relname
                """,
                (list(TABLES),),
            )
            rls_rows = {row["relname"]: row for row in cur.fetchall()}

            cur.execute(
                """
                SELECT 'companies' AS t, COUNT(*) AS n FROM companies
                UNION ALL SELECT 'job_ads', COUNT(*) FROM job_ads
                UNION ALL SELECT 'skills', COUNT(*) FROM skills
                UNION ALL SELECT 'job_skills', COUNT(*) FROM job_skills
                """
            )
            counts = {row["t"]: row["n"] for row in cur.fetchall()}

        print("\nTable counts:")
        for t in TABLES:
            rls_row = rls_rows.get(t, {})
            print(
                f"  {t:<12} rows={counts.get(t, '?'):>6}  "
                f"rls={'yes' if rls_row.get('relrowsecurity') else 'no':<3}  "
                f"policies={rls_row.get('policies', 0)}"
            )
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
