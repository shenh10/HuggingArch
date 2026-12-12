"""Default push/PR gate for module-level `UPPER_SNAKE` name-list constants.

Historical `name_lists` debt has been cleared to zero
(`tests/meta/scoreboard_baseline.json`: `start=136 -> baseline=0`). Unlike
`tests/meta/test_scoreboard.py` — which runs the full `tools.scoreboard.measure()`
walk under the `regression` marker as a report — this module has NO `regression`
marker and runs on every default pytest / push / PR gate (`scripts/ci_gates.sh full`).

Rule (`CLAUDE.md §1.4`): a module-level `UPPER_SNAKE` string collection in
`backend/` or `kernel_bench/` is a second table unless it is the sole
authoritative declaration of a vocabulary backed by an owner / load-time or
derived gate and registered in `tools/scoreboard.py:NAME_LIST_EXEMPT`.

Scope note: `tools.scoreboard.name_list_sites()` inspects module-level AST
literals; function-local or dynamically assembled restatements remain guarded
by domain/fact gates and code review.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tools import scoreboard as sb


def test_no_unexempted_name_list_sites() -> None:
    """Zero unexempted module-level `UPPER_SNAKE` string collections."""
    scanned = list(sb._py_files(sb.BACKEND, sb.KERNEL_BENCH))
    assert scanned, "scanned nothing under backend/ or kernel_bench/"
    sites = sb.name_list_sites()
    assert sites == [], (
        f"found {len(sites)} unexempted module-level name-list site(s):\n  "
        + "\n  ".join(sites)
        + "\nA module-level UPPER_SNAKE string collection is a second table "
        "(CLAUDE.md §1.4) and must not merely restate strings.\n"
        "Resolve each site by one of:\n"
        "  1. Derive it from its authoritative owner (e.g. OP_REGISTRY / "
        "op_names, dims.yaml, roles.yaml, TypedDict / dataclass / Pydantic "
        "fields, Enum, or schema declaration) instead of restating string "
        "literals.\n"
        "  2. If the table IS the sole authoritative vocabulary owner, pair "
        "it with a falsifiable owner / load-time or derived test gate and "
        "register `(rel_path, NAME)` with its gate reason in "
        "`tools/scoreboard.py:NAME_LIST_EXEMPT`."
    )


def test_name_lists_baseline_is_zero() -> None:
    """Keep `scoreboard_baseline.json`'s `name_lists` floor pinned at zero."""
    baseline = sb.load_baseline()["name_lists"]
    assert baseline["baseline"] == 0, (
        f"name_lists baseline is {baseline['baseline']}, expected 0. "
        "Historical name_lists debt is cleared; do not raise the floor to "
        "absorb new string-list restatements — declare an owner / derived "
        "gate or register a gated owner in `tools/scoreboard.py:NAME_LIST_EXEMPT`."
    )


def test_every_name_list_exemption_declares_a_reason() -> None:
    """Every `NAME_LIST_EXEMPT` entry must state its owner / gate reason."""
    assert sb.NAME_LIST_EXEMPT, "NAME_LIST_EXEMPT unexpectedly empty"
    missing_reason = sorted(
        f"{rel}:{name}"
        for (rel, name), reason in sb.NAME_LIST_EXEMPT.items()
        if not isinstance(reason, str) or not reason.strip()
    )
    assert missing_reason == [], (
        "NAME_LIST_EXEMPT entries must declare a non-empty owner/gate reason: "
        f"{missing_reason}"
    )


def test_name_list_sites_catches_new_sites_and_honors_exemptions(
    tmp_path: Path, monkeypatch
) -> None:
    """Falsifiability check on the live `name_list_sites()` scanner.

    The repo-wide check above only exercises the empty-output path once debt
    is zero; verify the scanner still catches new unexempted constants across
    both `backend/` and `kernel_bench/`, ignores non-string / non-UPPER_SNAKE
    bindings, and skips explicitly exempted declarations.
    """
    backend_dir = tmp_path / "backend"
    kb_dir = tmp_path / "kernel_bench"
    backend_dir.mkdir()
    kb_dir.mkdir()

    (backend_dir / "sample.py").write_text(
        textwrap.dedent("""\
            UNEXEMPT_TUPLE = ("alpha", "beta")
            UNEXEMPT_MAP: dict[str, int] = {"k": 1}
            _UNEXEMPT_SET = frozenset({"x"})
            EXEMPT_OWNER = ("declared",)
            NUMBERS = (1, 2, 3)
            lowercase_names = ("a", "b")
        """),
        encoding="utf-8",
    )
    (kb_dir / "probe.py").write_text(
        'KB_RESTATEMENT = ["linear", "rmsnorm"]\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(sb, "REPO", tmp_path)
    monkeypatch.setattr(sb, "BACKEND", backend_dir)
    monkeypatch.setattr(sb, "KERNEL_BENCH", kb_dir)
    monkeypatch.setitem(
        sb.NAME_LIST_EXEMPT,
        ("backend/sample.py", "EXEMPT_OWNER"),
        "synthetic sole owner with load-time gate",
    )

    found = sb.name_list_sites()
    assert found == [
        "backend/sample.py:1 UNEXEMPT_TUPLE",
        "backend/sample.py:2 UNEXEMPT_MAP",
        "backend/sample.py:3 _UNEXEMPT_SET",
        "kernel_bench/probe.py:1 KB_RESTATEMENT",
    ]
