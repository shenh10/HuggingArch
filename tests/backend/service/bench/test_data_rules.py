"""The authoritative lake's registered data-format migrations."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from backend.service.bench import data_rules, store


def test_the_registered_chain_reaches_the_live_rule_code():
    """A key or validator edit must be registered, not left to fork a lake."""
    from backend.service.bench.rules_revision import rules_rev

    manifest = json.loads(
        (Path(data_rules.__file__).parent / "data_rules_version.json").read_text())
    chain = manifest["migrations"]
    assert chain
    assert [step["from"] for step in chain[1:]] == [step["to"] for step in chain[:-1]]
    assert data_rules.registered_version() == chain[-1]["to"] == rules_rev()
    for step in chain:
        if step.get("rekey_plan"):
            assert (Path(data_rules.__file__).parent / "migrations"
                    / step["rekey_plan"]).is_file()


def test_rules_rev_is_invariant_to_unnormalized_sys_path():
    """`rules_rev()` must resolve module paths so unnormalized `sys.path`
    entries (like `tests/kernel_bench/../..`) cannot change the hash."""
    from backend.service.bench.rules_revision import rules_rev

    repo = Path(__file__).resolve().parents[4]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    clean_code = (
        "import sys; "
        f"sys.path.insert(0, {str(repo)!r}); "
        "from backend.service.bench.rules_revision import rules_rev; "
        "print(rules_rev())"
    )
    polluted_code = (
        "import os, sys; "
        f"repo = {str(repo)!r}; "
        "sys.path.insert(0, repo); "
        "import backend.inference.op_signatures; "
        "sys.path.insert(0, os.path.join(repo, 'tests', 'kernel_bench', '..', '..')); "
        "import kernel_bench.providers, kernel_bench.refs; "
        "assert '..' in (kernel_bench.providers.__file__ or ''), kernel_bench.providers.__file__; "
        "from backend.service.bench.rules_revision import rules_rev; "
        "print(rules_rev())"
    )
    clean = subprocess.run(
        [sys.executable, "-c", clean_code],
        cwd=repo, env=env, check=True, capture_output=True, text=True,
    ).stdout.strip()
    polluted = subprocess.run(
        [sys.executable, "-c", polluted_code],
        cwd=repo, env=env, check=True, capture_output=True, text=True,
    ).stdout.strip()
    assert clean == polluted == rules_rev()


def test_an_unknown_data_rules_version_refuses_to_migrate(lake):
    store.set_meta(lake, data_rules="from-the-future")
    assert not data_rules.known_version("from-the-future")
    with pytest.raises(data_rules.DataRulesError, match="outside"):
        data_rules.migrate(lake)
    assert store.meta(lake)["data_rules"] == "from-the-future"


def test_the_legacy_migration_is_idempotent_and_removes_refused_shared_rows(
        lake, make_rows, annotate, new_owner):
    rows = make_rows(2)
    rows[0]["op"] = "removed_op"
    owner = new_owner()
    store.upload(lake, owner=owner, upload_id=str(uuid.uuid4()),
                 run_id="r", label=None, rows=rows,
                 status="shared")
    store.upload(lake, owner=new_owner(), upload_id=str(uuid.uuid4()),
                 run_id="r", label=None, rows=[rows[1]],
                 status="shared")
    rows_now = lake.read("SELECT id, op FROM lake.measurements")
    kept_id = next(row["id"] for row in rows_now if row["op"] != "removed_op")

    result = data_rules.migrate(lake)
    meta = store.meta(lake)
    assert result.version == data_rules.registered_version()
    assert meta["data_rules"] == data_rules.registered_version()
    assert json.loads(meta["data_rules_migration"]) == result.report()
    assert result.dropped_shared_rows == 2
    assert result.reasons["duplicate shared row identity"] == 1
    assert sum(result.reasons.values()) == 2
    kept = lake.read("SELECT id FROM lake.measurements ORDER BY id")
    assert [row["id"] for row in kept] == [kept_id]
    assert lake.read("SELECT count(*) AS n FROM lake.batches")[0]["n"] == 1

    again = data_rules.migrate(lake)
    assert (again.rekeyed_rows, again.env_rekeyed_rows,
            again.dropped_shared_rows) == (0, 0, 0)
    assert len(lake.read("SELECT id FROM lake.measurements")) == 1


def test_c375c206bbcd7050_migration_removes_retired_split_gain_op_and_is_idempotent(
        lake, make_rows, new_owner):
    retired_op = "fused_qk_rmsnorm_rope_gate_split_gain"
    rows = make_rows(2)
    rows[0]["op"] = retired_op
    store.upload(lake, owner=new_owner(), upload_id=str(uuid.uuid4()),
                 run_id="r", label=None, rows=rows,
                 status="shared")
    store.set_meta(lake, data_rules="c375c206bbcd7050")
    rows_now = lake.read("SELECT id, op FROM lake.measurements")
    kept_id = next(row["id"] for row in rows_now if row["op"] != retired_op)

    result = data_rules.migrate(lake)
    meta = store.meta(lake)
    assert result.version == data_rules.registered_version()
    assert meta["data_rules"] == data_rules.registered_version()
    assert json.loads(meta["data_rules_migration"]) == result.report()
    assert (result.rekeyed_rows, result.env_rekeyed_rows,
            result.dropped_shared_rows) == (0, 0, 1)
    assert sum(result.reasons.values()) == 1
    assert any(retired_op in reason for reason in result.reasons)
    kept = lake.read("SELECT id, op FROM lake.measurements ORDER BY id")
    assert [(row["id"], row["op"]) for row in kept] == [(kept_id, rows[1]["op"])]
    assert lake.read("SELECT count(*) AS n FROM lake.batches")[0]["n"] == 1

    again = data_rules.migrate(lake)
    assert again.version == data_rules.registered_version()
    assert (again.rekeyed_rows, again.env_rekeyed_rows,
            again.dropped_shared_rows) == (0, 0, 0)
    assert not again.reasons
    assert [row["id"] for row in lake.read("SELECT id FROM lake.measurements")] == [kept_id]


def test_a_current_lake_is_not_rewritten(lake):
    data_rules.initialize(lake)
    before = lake.read("SELECT * FROM lake.measurements")
    result = data_rules.migrate(lake)
    assert result.version == data_rules.registered_version()
    assert result.report()["rekeyed_rows"] == 0
    assert lake.read("SELECT * FROM lake.measurements") == before


def test_254a1d97a256b55e_migration_removes_retired_per_channel_op_and_is_idempotent(
        lake, make_rows, new_owner):
    retired_op = "fused_recurrent_kda_per_channel"
    rows = make_rows(2)
    rows[0]["op"] = retired_op
    store.upload(lake, owner=new_owner(), upload_id=str(uuid.uuid4()),
                 run_id="r", label=None, rows=rows,
                 status="shared")
    store.set_meta(lake, data_rules="254a1d97a256b55e")
    rows_now = lake.read("SELECT id, op FROM lake.measurements")
    kept_id = next(row["id"] for row in rows_now if row["op"] != retired_op)

    result = data_rules.migrate(lake)
    meta = store.meta(lake)
    assert result.version == data_rules.registered_version()
    assert meta["data_rules"] == data_rules.registered_version()
    assert json.loads(meta["data_rules_migration"]) == result.report()
    assert (result.rekeyed_rows, result.env_rekeyed_rows,
            result.dropped_shared_rows) == (0, 0, 1)
    assert sum(result.reasons.values()) == 1
    assert any(retired_op in reason for reason in result.reasons)
    kept = lake.read("SELECT id, op FROM lake.measurements ORDER BY id")
    assert [(row["id"], row["op"]) for row in kept] == [(kept_id, rows[1]["op"])]
    assert lake.read("SELECT count(*) AS n FROM lake.batches")[0]["n"] == 1

    again = data_rules.migrate(lake)
    assert again.version == data_rules.registered_version()
    assert (again.rekeyed_rows, again.env_rekeyed_rows,
            again.dropped_shared_rows) == (0, 0, 0)
    assert not again.reasons
    assert [row["id"] for row in lake.read("SELECT id FROM lake.measurements")] == [kept_id]
