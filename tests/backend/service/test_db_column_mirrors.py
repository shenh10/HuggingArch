"""Schema reconciliation gates for Python-side DB column mirror tuples.

Python keeps small column-name tuples where it degrades gracefully against
older schemas (`spec_generation_logs._DURABILITY_FIELDS` / `_RUN_FIELDS`) or
mirrors a hosted Postgres trigger locally (`spec_worker.records._CONTENT`).
These tests reconcile those tuples bidirectionally against the ordered SQL
schema (`init.sql` overlaid with `migrations/*.sql`) and the runtime writers /
fallback paths so a renamed, dropped, omitted, or misclassified column fails
fast.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

from backend.service import spec_generation_logs
from backend.spec_worker import records

ROOT = Path(__file__).resolve().parents[3]
INIT_SQL = ROOT / "supabase" / "init.sql"
MIGRATIONS_DIR = ROOT / "supabase" / "migrations"

_TABLE_CONSTRAINT_KEYWORDS = frozenset({
    "CONSTRAINT", "PRIMARY", "UNIQUE", "CHECK", "FOREIGN", "EXCLUDE", "LIKE",
})


def _schema_sql_paths() -> list[Path]:
    """Schema files in exact application order per supabase/README.md."""
    return [INIT_SQL, *sorted(MIGRATIONS_DIR.glob("*.sql"))]


def _strip_sql_comments(sql: str) -> str:
    """Remove `--` and `/* ... */` comments while preserving string literals."""
    return re.sub(
        r"'(?:''|[^'])*'|--[^\n]*|/\*.*?\*/",
        lambda m: m.group(0) if m.group(0).startswith("'") else " ",
        sql,
        flags=re.DOTALL,
    )


def _split_top_level(text: str, delimiter: str) -> list[str]:
    """Split SQL text on `delimiter` outside quotes, parens, and dollar-quotes."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_single = False
    dollar_tag: str | None = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if dollar_tag is not None:
            if text.startswith(dollar_tag, i):
                buf.append(dollar_tag)
                i += len(dollar_tag)
                dollar_tag = None
                continue
            buf.append(ch)
            i += 1
            continue
        if in_single:
            buf.append(ch)
            if ch == "'" and i + 1 < n and text[i + 1] == "'":
                buf.append("'")
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue
        if ch == "$":
            m = re.match(r"\$[A-Za-z0-9_]*\$", text[i:])
            if m:
                dollar_tag = m.group(0)
                buf.append(dollar_tag)
                i += len(dollar_tag)
                continue
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch == delimiter and depth == 0:
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    if buf:
        parts.append("".join(buf))
    return parts


def _unquote_ident(token: str) -> str:
    return token.strip().strip('"')


def _resolve_table_columns(sql_texts: Sequence[str], table: str) -> set[str]:
    """Resolve effective columns of `table` by overlaying `CREATE TABLE` and
    subsequent `ALTER TABLE ... ADD/DROP/RENAME COLUMN` statements in order."""
    cols: set[str] = set()
    found_table = False
    create_re = re.compile(
        rf"^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:public\.)?\"?{re.escape(table)}\"?\s*\((.*)\)\s*$",
        re.IGNORECASE | re.DOTALL,
    )
    alter_re = re.compile(
        rf"^\s*ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?(?:public\.)?\"?{re.escape(table)}\"?\s+(.+)$",
        re.IGNORECASE | re.DOTALL,
    )
    add_col_re = re.compile(
        r"^ADD\s+(?:(COLUMN)\s+)?(?:IF\s+NOT\s+EXISTS\s+)?(\"[A-Za-z_][A-Za-z0-9_]*\"|[A-Za-z_][A-Za-z0-9_]*)\b",
        re.IGNORECASE,
    )
    drop_col_re = re.compile(
        r"^DROP\s+(?:(COLUMN)\s+)?(?:IF\s+EXISTS\s+)?(\"[A-Za-z_][A-Za-z0-9_]*\"|[A-Za-z_][A-Za-z0-9_]*)\b",
        re.IGNORECASE,
    )
    rename_col_re = re.compile(
        r"^RENAME\s+(?:COLUMN\s+)?(\"[A-Za-z_][A-Za-z0-9_]*\"|[A-Za-z_][A-Za-z0-9_]*)\s+TO\s+(\"[A-Za-z_][A-Za-z0-9_]*\"|[A-Za-z_][A-Za-z0-9_]*)\b",
        re.IGNORECASE,
    )

    for raw_sql in sql_texts:
        cleaned = _strip_sql_comments(raw_sql)
        for stmt in _split_top_level(cleaned, ";"):
            s = stmt.strip()
            if not s:
                continue
            cm = create_re.match(s)
            if cm:
                found_table = True
                cols = set()
                for item in _split_top_level(cm.group(1), ","):
                    entry = item.strip()
                    if not entry:
                        continue
                    head = _unquote_ident(entry.split()[0])
                    if head.upper() in _TABLE_CONSTRAINT_KEYWORDS:
                        continue
                    cols.add(head)
                continue
            am = alter_re.match(s)
            if am:
                for action in _split_top_level(am.group(1), ","):
                    act = action.strip()
                    if not act:
                        continue
                    rm = rename_col_re.match(act)
                    if rm:
                        old_name = _unquote_ident(rm.group(1))
                        new_name = _unquote_ident(rm.group(2))
                        if old_name.upper() not in {"TO", "CONSTRAINT"} and old_name in cols:
                            cols.remove(old_name)
                            cols.add(new_name)
                        continue
                    addm = add_col_re.match(act)
                    if addm:
                        explicit_col, ident = addm.group(1), _unquote_ident(addm.group(2))
                        if explicit_col or ident.upper() not in _TABLE_CONSTRAINT_KEYWORDS:
                            cols.add(ident)
                        continue
                    dropm = drop_col_re.match(act)
                    if dropm:
                        explicit_col, ident = dropm.group(1), _unquote_ident(dropm.group(2))
                        if explicit_col or ident.upper() != "CONSTRAINT":
                            cols.discard(ident)

    assert found_table, f"CREATE TABLE {table} not found in schema SQL files"
    return cols


def _parse_version_trigger_columns(sql_texts: Sequence[str]) -> tuple[set[str], set[str]]:
    """Scan ordered SQL files for the last effective definition of
    `public.spec_generations_keep_version()` and return `(guard_cols, insert_cols)`."""
    fn_re = re.compile(
        r"CREATE(?:\s+OR\s+REPLACE)?\s+FUNCTION\s+(?:public\.)?spec_generations_keep_version\s*\(\s*\)"
        r".*?AS\s+(\$[A-Za-z0-9_]*\$)(.*?)\1",
        re.IGNORECASE | re.DOTALL,
    )
    last_body: str | None = None
    for raw_sql in sql_texts:
        cleaned = _strip_sql_comments(raw_sql)
        for m in fn_re.finditer(cleaned):
            last_body = m.group(2)

    assert last_body is not None, (
        "spec_generations_keep_version() not found in init.sql or supabase/migrations/*.sql"
    )
    guard_cols = {
        col.lower()
        for col in re.findall(
            r"NEW\.([a-z_][a-z0-9_]*)\s+IS\s+NOT\s+DISTINCT\s+FROM\s+OLD\.\1\b",
            last_body,
            re.IGNORECASE,
        )
    }
    insert_m = re.search(
        r"INSERT\s+INTO\s+(?:public\.)?spec_generation_versions\s*\(([^)]+)\)",
        last_body,
        re.IGNORECASE | re.DOTALL,
    )
    assert insert_m is not None, (
        "INSERT INTO public.spec_generation_versions (...) not found in spec_generations_keep_version()"
    )
    insert_cols = {
        _unquote_ident(col).lower()
        for col in insert_m.group(1).split(",")
        if col.strip()
    }
    return guard_cols, insert_cols


def test_spec_generation_log_column_mirrors_match_schema():
    sql_texts = [p.read_text(encoding="utf-8") for p in _schema_sql_paths()]
    log_cols = _resolve_table_columns(sql_texts, "spec_generation_logs")
    durability = set(spec_generation_logs._DURABILITY_FIELDS)
    run_fields = set(spec_generation_logs._RUN_FIELDS)
    legacy_cols = set(
        spec_generation_logs._legacy_record_payload(
            user_id="u1", model_id="m1", log="hi", run_key="u1|m1", success=True,
        )
    )
    auto_cols = {"id", "created_at"}
    terminal_cols = {"error_kind", "engine_gaps"}

    assert durability, "_DURABILITY_FIELDS must not be empty"
    assert run_fields, "_RUN_FIELDS must not be empty"
    assert durability <= log_cols, f"unknown durability columns: {sorted(durability - log_cols)}"
    assert run_fields <= log_cols, f"unknown run columns: {sorted(run_fields - log_cols)}"
    assert durability.isdisjoint(run_fields), (
        f"overlap between _DURABILITY_FIELDS and _RUN_FIELDS: {sorted(durability & run_fields)}"
    )
    assert durability.isdisjoint(legacy_cols | auto_cols), (
        f"_DURABILITY_FIELDS collides with core/auto columns: {sorted(durability & (legacy_cols | auto_cols))}"
    )
    assert run_fields.isdisjoint(legacy_cols | auto_cols), (
        f"_RUN_FIELDS collides with core/auto columns: {sorted(run_fields & (legacy_cols | auto_cols))}"
    )
    # Full-table bidirectional partition: every non-auto, non-legacy, non-terminal
    # column of spec_generation_logs belongs to either _DURABILITY_FIELDS or _RUN_FIELDS.
    expected_optional = log_cols - auto_cols - legacy_cols - terminal_cols
    assert durability | run_fields == expected_optional, (
        f"spec_generation_logs optional columns diverged: "
        f"missing={sorted(expected_optional - (durability | run_fields))}, "
        f"extra={sorted((durability | run_fields) - expected_optional)}"
    )


def test_durability_fields_match_runtime_writers_and_post_fallback(monkeypatch):
    legacy_payload = spec_generation_logs._legacy_record_payload(
        user_id="u1", model_id="m1", log="hi", run_key="u1|m1", success=True,
    )
    legacy_cols = set(legacy_payload)
    monkeypatch.setattr(spec_generation_logs.supabase_env, "configured", lambda: True)
    monkeypatch.setattr(
        spec_generation_logs.supabase_env, "service_role", lambda: ("https://example.invalid", "k")
    )
    spec_generation_logs._reset_schema_compat_for_tests()
    try:
        captured: list[tuple[str, dict]] = []

        def fake_request(method, _url, **kwargs):
            captured.append((method, dict(kwargs.get("json") or {})))
            if method == "post":
                return SimpleNamespace(status_code=201, text="", json=lambda: [{"id": "row-1"}])
            return SimpleNamespace(status_code=200, text="", json=list)

        monkeypatch.setattr(spec_generation_logs, "_log_request", fake_request)
        row_id = spec_generation_logs.begin_run(
            run_key="u1|m1", model_id="m1", host_id="h1", boot_id="b1",
            user_id="u1", kind="fix",
        )
        assert row_id == "row-1"
        assert spec_generation_logs.finish_run(
            run_key="u1|m1", success=True, message="ok", state="done", row_id=row_id,
        )
        # Non-legacy keys written by begin_run + finish_run (without terminal error_kind/engine_gaps)
        # must match _DURABILITY_FIELDS bidirectionally.
        written_durability = (set().union(*(set(p) for _, p in captured))) - legacy_cols
        durability_fields = set(spec_generation_logs._DURABILITY_FIELDS)
        assert written_durability == durability_fields, (
            f"runtime durability writes {sorted(written_durability)} != "
            f"_DURABILITY_FIELDS {sorted(durability_fields)}"
        )

        # _post_log 400 fallback strips exactly _DURABILITY_FIELDS and keeps all legacy columns.
        post_attempts: list[dict] = []

        def fake_post_fallback(method, _url, **kwargs):
            assert method == "post"
            post_attempts.append(dict(kwargs.get("json") or {}))
            if len(post_attempts) == 1:
                return SimpleNamespace(
                    status_code=400,
                    text="Could not find the 'state' column of 'spec_generation_logs' in the schema cache",
                )
            return SimpleNamespace(status_code=201, text="")

        monkeypatch.setattr(spec_generation_logs, "_log_request", fake_post_fallback)
        combined = {**legacy_payload, **{col: "v" for col in durability_fields}}
        assert spec_generation_logs._post_log("https://example.invalid", "k", combined) is True
        assert len(post_attempts) == 2
        assert set(post_attempts[0]) - set(post_attempts[1]) == durability_fields
        assert legacy_cols <= set(post_attempts[1])
    finally:
        spec_generation_logs._reset_schema_compat_for_tests()


def test_run_fields_match_record_writes_and_degraded_retry(monkeypatch):
    legacy_cols = set(
        spec_generation_logs._legacy_record_payload(
            user_id="u1", model_id="m1", log="hi", run_key="u1|m1", success=True,
        )
    )
    monkeypatch.setattr(spec_generation_logs.supabase_env, "configured", lambda: True)
    monkeypatch.setattr(
        spec_generation_logs.supabase_env, "service_role", lambda: ("https://example.invalid", "k")
    )
    prev_bound = spec_generation_logs.bound_run_row()
    spec_generation_logs.bind_run_row(None)
    spec_generation_logs._reset_schema_compat_for_tests()
    try:
        sent: list[dict] = []

        def fake_ok(_method, _url, **kwargs):
            sent.append(dict(kwargs.get("json") or {}))
            return SimpleNamespace(status_code=201, text="")

        monkeypatch.setattr(spec_generation_logs, "_log_request", fake_ok)
        assert spec_generation_logs.record(
            user_id="u1", model_id="m1", log="hi", run_key="u1|m1", success=True,
        ) is True
        assert spec_generation_logs.record(
            user_id="u1", model_id="m1", log="hi", run_key="u1|m1", success=True,
            agent_cli="claude", agent_model="opus", record_id="rec-1",
        ) is True
        assert len(sent) == 2
        run_written = set(sent[1]) - set(sent[0])
        run_fields = set(spec_generation_logs._RUN_FIELDS)
        assert run_written == run_fields, (
            f"record() run-metadata keys {sorted(run_written)} != _RUN_FIELDS {sorted(run_fields)}"
        )

        # On 400 missing-column for any run column, record() retries stripping
        # exactly _RUN_FIELDS while preserving all core legacy columns.
        for missing_col in sorted(run_written):
            spec_generation_logs._reset_schema_compat_for_tests()
            attempts: list[dict] = []

            def fake_missing(_method, _url, _col=missing_col, **kwargs):
                attempts.append(dict(kwargs.get("json") or {}))
                if len(attempts) == 1:
                    return SimpleNamespace(
                        status_code=400,
                        text=(
                            f"Could not find the '{_col}' column of "
                            "'spec_generation_logs' in the schema cache"
                        ),
                    )
                return SimpleNamespace(status_code=201, text="")

            monkeypatch.setattr(spec_generation_logs, "_log_request", fake_missing)
            assert spec_generation_logs.record(
                user_id="u1", model_id="m1", log="hi", run_key="u1|m1", success=True,
                agent_cli="claude", agent_model="opus", record_id="rec-1",
            ) is True
            assert len(attempts) == 2
            assert set(attempts[0]) - set(attempts[1]) == run_fields
            assert legacy_cols <= set(attempts[1])
    finally:
        spec_generation_logs.bind_run_row(prev_bound)
        spec_generation_logs._reset_schema_compat_for_tests()


def test_spec_worker_content_columns_match_version_trigger():
    sql_texts = [p.read_text(encoding="utf-8") for p in _schema_sql_paths()]
    trigger_cols, insert_cols = _parse_version_trigger_columns(sql_texts)
    content = set(records._CONTENT)
    assert content == trigger_cols, (
        f"records._CONTENT={sorted(content)} diverged from trigger={sorted(trigger_cols)}"
    )
    assert content <= insert_cols, (
        f"records._CONTENT={sorted(content)} missing from trigger INSERT={sorted(insert_cols)}"
    )


def test_table_column_resolver_overlays_alter_table_migrations():
    base_sql = """
        CREATE TABLE public.spec_generation_logs (
            id uuid NOT NULL,
            user_id uuid,
            old_col text,
            drop_me text,
            CONSTRAINT c1 CHECK (old_col IS NOT NULL)
        );
    """
    migration_sql = """
        -- ALTER TABLE public.spec_generation_logs DROP COLUMN user_id;
        ALTER TABLE public.spec_generation_logs
            DROP CONSTRAINT IF EXISTS c1;
        ALTER TABLE public.spec_generation_logs
            ADD CONSTRAINT c1 CHECK (old_col = ANY (ARRAY['a'::text, 'b'::text]));
        ALTER TABLE public.spec_generation_logs
            ADD COLUMN IF NOT EXISTS added_col jsonb,
            DROP COLUMN IF EXISTS drop_me;
        ALTER TABLE public.spec_generation_logs
            RENAME COLUMN old_col TO renamed_col;
    """
    cols = _resolve_table_columns([base_sql, migration_sql], "spec_generation_logs")
    assert cols == {"id", "user_id", "renamed_col", "added_col"}


def test_version_trigger_parser_tracks_later_create_or_replace_and_refold():
    v1_sql = """
        CREATE FUNCTION public.spec_generations_keep_version() RETURNS trigger
            LANGUAGE plpgsql AS $$
        BEGIN
          IF TG_OP = 'UPDATE'
             AND NEW.spec_yaml IS NOT DISTINCT FROM OLD.spec_yaml
             AND NEW.snapshot_json IS NOT DISTINCT FROM OLD.snapshot_json THEN
            RETURN NEW;
          END IF;
          INSERT INTO public.spec_generation_versions (
            generation_id, spec_yaml, snapshot_json)
          VALUES (NEW.id, NEW.spec_yaml, NEW.snapshot_json);
          RETURN NEW;
        END;
        $$;
    """
    v2_replace_sql = """
        CREATE OR REPLACE FUNCTION public.spec_generations_keep_version() RETURNS trigger
            LANGUAGE plpgsql AS $$
        BEGIN
          IF TG_OP = 'UPDATE'
             AND NEW.spec_yaml IS NOT DISTINCT FROM OLD.spec_yaml
             AND NEW.snapshot_json IS NOT DISTINCT FROM OLD.snapshot_json
             AND NEW.extra_blob IS NOT DISTINCT FROM OLD.extra_blob THEN
            RETURN NEW;
          END IF;
          INSERT INTO public.spec_generation_versions (
            generation_id, spec_yaml, snapshot_json, extra_blob)
          VALUES (NEW.id, NEW.spec_yaml, NEW.snapshot_json, NEW.extra_blob);
          RETURN NEW;
        END;
        $$;
    """
    # Later CREATE OR REPLACE migration overrides earlier definition.
    guard_cols, insert_cols = _parse_version_trigger_columns([v1_sql, v2_replace_sql])
    assert guard_cols == {"spec_yaml", "snapshot_json", "extra_blob"}
    assert insert_cols == {"generation_id", "spec_yaml", "snapshot_json", "extra_blob"}

    # Single-file refold (after migration is folded into init.sql and deleted) still works.
    folded_guard, folded_insert = _parse_version_trigger_columns([v2_replace_sql])
    assert folded_guard == {"spec_yaml", "snapshot_json", "extra_blob"}
    assert folded_insert == {"generation_id", "spec_yaml", "snapshot_json", "extra_blob"}
