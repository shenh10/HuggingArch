"""A gate's set is defined in `scripts/ci_gates.sh`, not inside a workflow.

Each gate's set — which tests, which exclusions, which marker — is a fact
with one owner and several readers: the workflow that runs it in CI, and the
person who wants to run it on a merge result before pushing. While the only
statement of it was the workflow step itself, the person's only route was to
read the YAML and retype the command, so "did the gate pass on what I am
about to push?" had no answer anyone could produce; on 2026-12-10 a batch of
26 reviewed commits landed with three reds nobody had run, and the release
gate stopped the deploy. A workflow that spells the command out again puts
the fact back in the place only CI can read.

A set is a list of paths under `tests/`, so a workflow step that names one
is stating a set. Reading the paths sees the gates that do not run pytest —
the golden surface diff in `update-transformers.yml` named `tests/golden/*.txt`
and no command of its own — and it sees `py.test`, `uv run py""test` and a
wrapper script invoked with the paths, all of which the word `pytest` missed.
It does not see the set a runner is left to default or expand: `pytest tests`,
`pytest 'tests'`, `pytest "$T"`, `pytest $(git ls-files '*test_*.py')`. So the
test asks for both, the path and the runner — either one alone gives up cases
the other catches, and both are spellings rather than the fact, which no
workflow file states anywhere a reader could ask.

Out of range: a `run:` body inside a composite action (`.github/actions/*/
action.yml`) — only the workflows' own job steps are read.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted(p for p in (ROOT / ".github" / "workflows").iterdir()
                   if p.suffix in (".yml", ".yaml"))
ENTRY = ROOT / "scripts" / "ci_gates.sh"


def _shell_steps() -> list[tuple[str, str]]:
    """(workflow name, shell body) for every `run:` step in every workflow."""
    steps: list[tuple[str, str]] = []
    for path in WORKFLOWS:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for job in (document.get("jobs") or {}).values():
            for step in job.get("steps") or []:
                body = step.get("run")
                if body:
                    steps.append((path.name, body))
    return steps


NAMES_A_SET = re.compile(r"(?<![\w.-])tests/[\w./*-]*|\bpytest\b")


def test_no_workflow_step_names_what_to_run() -> None:
    """A step naming a path under `tests/`, or a runner, states its own set."""
    assert WORKFLOWS, "no workflows found"
    offenders = sorted({
        f"{name}: {match.group(0)}"
        for name, body in _shell_steps()
        for match in NAMES_A_SET.finditer("\n".join(
            line.split("#", 1)[0] for line in body.splitlines()))
    })
    assert offenders == [], (
        f"{offenders} name what to run. A gate's set belongs in "
        "scripts/ci_gates.sh, where a person can run the same set the gate "
        "runs; add a gate there and call it by name."
    )


def test_every_gate_a_workflow_calls_is_one_the_entry_defines() -> None:
    defined = set(subprocess.run(
        [str(ENTRY), "list"], capture_output=True, text=True, check=True,
    ).stdout.split())
    called = {
        match.group(1)
        for _, body in _shell_steps()
        for match in re.finditer(r"ci_gates\.sh\s+(\S+)", body)
    }
    assert called, "no workflow calls scripts/ci_gates.sh"
    assert called <= defined, (
        f"workflows call gates the entry does not define: "
        f"{sorted(called - defined)}; defined: {sorted(defined)}"
    )


def _push_gate_workflows() -> list[Path]:
    """Workflows that run on every push *and* every pull request.

    That pair is what makes a workflow the push gate: `deploy.yml` runs on
    push alone and `kimi-review.yml` on pull requests alone, and neither owes
    the full set. Derived from the triggers rather than from the file name so
    that renaming or splitting the workflow cannot quietly drop the gate.
    """
    found = []
    for path in WORKFLOWS:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        # PyYAML reads an unquoted `on:` key as the boolean True.
        triggers = document.get(True, document.get("on")) or {}
        names = set(triggers if isinstance(triggers, (dict, list))
                    else [triggers])
        if {"push", "pull_request"} <= names:
            found.append(path)
    return found


def test_the_push_gate_calls_the_full_gate() -> None:
    """Calling *some* gate is not the fact; the push lane runs `full`.

    Without this, deleting the step that runs `full` leaves `boundary` called
    and every test here green — the push lane would run no gate at all, which
    is the shape this entry exists to end.
    """
    gates = _push_gate_workflows()
    assert gates, "no workflow runs on both push and pull_request"
    for path in gates:
        body = "\n".join(text for name, text in _shell_steps()
                         if name == path.name)
        assert re.search(r"ci_gates\.sh\s+full\b", body), (
            f"{path.name} runs on every push and pull request but never calls "
            "`scripts/ci_gates.sh full`"
        )
