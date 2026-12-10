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
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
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


def test_no_workflow_spells_out_a_pytest_run() -> None:
    assert WORKFLOWS, "no workflows found"
    offenders = [
        name
        for name, body in _shell_steps()
        if re.search(r"\bpytest\b", "\n".join(
            line.split("#", 1)[0] for line in body.splitlines()))
    ]
    assert offenders == [], (
        f"{offenders} invoke pytest directly. A gate's set belongs in "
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
