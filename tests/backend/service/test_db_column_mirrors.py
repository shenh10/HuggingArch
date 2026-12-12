"""Schema reconciliation gates for Python-side DB column mirror tuples.

Python keeps small column-name tuples where it degrades gracefully against
older schemas (`spec_generation_logs._DURABILITY_FIELDS` / `_RUN_FIELDS`) or
mirrors a hosted Postgres trigger locally (`spec_worker.records._CONTENT`).
These tests reconcile those tuples directly against the SQL schema and
migration files so a renamed or removed column fails fast.
"""
from __future__ import annotations

import re
from pathlib import Path

from backend.service.spec_generation_logs import _DURABILITY_FIELDS, _RUN_FIELDS
from backend.spec_worker.records import _CONTENT

ROOT = Path(__file__).resolve().parents[3]
INIT_SQL = ROOT / "supabase" / "init.sql"
MIGRATION_0028 = ROOT / "supabase" / "migrations" / "0028_spec_generation_versions.sql"


def _parse_table_columns(sql: str, table: str) -> set[str]:
    m = re.search(
        rf"CREATE TABLE\s+(?:public\.)?{re.escape(table)}\s*\((.*?)\n\);",
        sql,
        re.DOTALL,
    )
    assert m is not None, f"CREATE TABLE {table} not found in {INIT_SQL}"
    cols: set[str] = set()
    for line in m.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        head = stripped.split()[0].strip('"')
        if head.upper() in {"CONSTRAINT", "PRIMARY", "UNIQUE", "CHECK", "FOREIGN"}:
            continue
        cols.add(head)
    return cols


def _parse_version_trigger_columns(sql: str) -> set[str]:
    m = re.search(
        r"CREATE FUNCTION public\.spec_generations_keep_version\(\).*?\$\$(.*?)\$\$;",
        sql,
        re.DOTALL,
    )
    assert m is not None, f"spec_generations_keep_version() not found in {MIGRATION_0028}"
    body = m.group(1)
    return set(
        re.findall(
            r"NEW\.([a-z_][a-z0-9_]*)\s+IS\s+NOT\s+DISTINCT\s+FROM\s+OLD\.\1\b",
            body,
        )
    )


def test_spec_generation_log_column_mirrors_match_schema():
    log_cols = _parse_table_columns(INIT_SQL.read_text(encoding="utf-8"), "spec_generation_logs")
    durability = set(_DURABILITY_FIELDS)
    run_fields = set(_RUN_FIELDS)

    assert durability <= log_cols, f"unknown durability columns: {sorted(durability - log_cols)}"
    assert run_fields <= log_cols, f"unknown run columns: {sorted(run_fields - log_cols)}"
    assert durability.isdisjoint(run_fields), (
        f"overlap between _DURABILITY_FIELDS and _RUN_FIELDS: {sorted(durability & run_fields)}"
    )


def test_spec_worker_content_columns_match_version_trigger():
    trigger_cols = _parse_version_trigger_columns(MIGRATION_0028.read_text(encoding="utf-8"))
    assert set(_CONTENT) == trigger_cols, (
        f"records._CONTENT={sorted(_CONTENT)} diverged from 0028 trigger={sorted(trigger_cols)}"
    )
