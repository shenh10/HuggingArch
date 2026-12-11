"""Versioned CLI parameter contracts for Codex/Kimi spawn and resume.

Workspace is Popen cwd (and HOME/TMPDIR/HA_SPEC_OVERLAY_DIR). Resume argv
must only use flags the installed CLI's `--help` actually lists.
Dockerfile pins (`CODEX_VERSION`, `KIMI_VERSION`) are the production
target; the live `--help` check runs against whatever binary is on PATH.

Every live call here asks the CLI's own help or argument validation, so it
answers from the installed binary without sending a prompt. The one check
that needs the prompt path is marked `regression` and says why where it
stands: its subject moves only when the version pin moves, and it is slow
enough that machine load decided whether it passed.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from backend.agents.codex import CodexBackend
from backend.agents.kimi import KimiBackend


ROOT = Path(__file__).resolve().parents[3]
DOCKERFILE = ROOT / "Dockerfile"
FLAG_RE = re.compile(r"(?<![\w-])(-{1,2}[A-Za-z][\w-]*)")


def _dockerfile_pin(name: str) -> str:
    match = re.search(rf"^ARG {name}=(\S+)", DOCKERFILE.read_text(), re.M)
    assert match, f"Dockerfile missing ARG {name}"
    return match.group(1)


def _run_cli(argv, timeout=25):
    return subprocess.run(
        argv, capture_output=True, text=True, timeout=timeout, check=False,
    )


def _help_flags(help_text: str) -> set[str]:
    return set(FLAG_RE.findall(help_text))


def _argv_flags(argv) -> list[str]:
    return [a for a in argv if a.startswith("-") and a != "-"]


def _codex_resume_argv(session_id="thr-1"):
    return [
        "codex", "exec", "resume", "--json",
        "--dangerously-bypass-approvals-and-sandbox",
        session_id, "-",
    ]


def _kimi_resume_flags():
    return ["-p", "--output-format", "--session"]


def test_dockerfile_pins_agent_cli_versions():
    assert re.fullmatch(r"\d+\.\d+\.\d+", _dockerfile_pin("CODEX_VERSION"))
    assert re.fullmatch(r"\d+\.\d+\.\d+", _dockerfile_pin("KIMI_VERSION"))


def test_codex_resume_argv_shape_has_no_directory_flag():
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        proc = mock.Mock()
        proc.stdin = mock.Mock()
        return proc

    with mock.patch("backend.agents.codex.subprocess.Popen", side_effect=fake_popen):
        CodexBackend().spawn_resume("thr-1", "prompt", env={})
    argv = captured["cmd"]
    assert argv[:3] == ["codex", "exec", "resume"]
    assert "-C" not in argv
    assert "--cd" not in argv
    assert argv == _codex_resume_argv()
    flags = _argv_flags(argv)
    assert flags == ["--json", "--dangerously-bypass-approvals-and-sandbox"]


def test_kimi_resume_argv_uses_session_long_option():
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return mock.Mock()

    with mock.patch("backend.agents.kimi.subprocess.Popen", side_effect=fake_popen):
        KimiBackend().spawn_resume("k-1", "prompt", env={})
    cmd = captured["cmd"]
    assert cmd[0] == "kimi"
    assert "--session" in cmd and cmd[cmd.index("--session") + 1] == "k-1"
    assert "-r" not in cmd
    assert "--work-dir" not in cmd
    assert set(_argv_flags(cmd)) >= set(_kimi_resume_flags())


@pytest.mark.skipif(shutil.which("codex") is None, reason="codex CLI not installed")
def test_installed_codex_resume_help_matches_spawn_resume_argv():
    pin = _dockerfile_pin("CODEX_VERSION")
    version = _run_cli(["codex", "--version"])
    version_text = (version.stdout + version.stderr).strip()

    help_run = _run_cli([
        "codex", "exec", "resume", "--json",
        "--dangerously-bypass-approvals-and-sandbox", "--help",
    ])
    help_text = help_run.stdout + help_run.stderr
    assert help_run.returncode == 0, (
        f"codex exec resume flags rejected ({version_text}; "
        f"Dockerfile pin {pin}): {help_text[-500:]}"
    )
    flags = _help_flags(help_text)
    for flag in _argv_flags(_codex_resume_argv()):
        assert flag in flags, (
            f"{flag} missing from `codex exec resume --help` "
            f"({version_text}; pin {pin})"
        )
    assert "-C" not in flags
    assert "--cd" not in flags

    rejected = _run_cli([
        "codex", "exec", "resume", "--json",
        "--dangerously-bypass-approvals-and-sandbox",
        "-C", "/tmp", "--help",
    ])
    rejected_text = rejected.stdout + rejected.stderr
    assert rejected.returncode == 2, (
        f"expected exit 2 for resume -C ({version_text}; pin {pin}), "
        f"got {rejected.returncode}: {rejected_text[-500:]}"
    )
    assert "unexpected argument '-C'" in rejected_text

    exec_help = _run_cli(["codex", "exec", "--help"])
    exec_flags = _help_flags(exec_help.stdout + exec_help.stderr)
    assert "-C" in exec_flags or "--cd" in exec_flags


@pytest.mark.skipif(shutil.which("kimi") is None, reason="kimi CLI not installed")
def test_installed_kimi_help_matches_spawn_resume_argv():
    pin = _dockerfile_pin("KIMI_VERSION")
    version = _run_cli(["kimi", "--version"])
    version_text = (version.stdout + version.stderr).strip().splitlines()[-1]

    help_run = _run_cli(["kimi", "--help"])
    help_text = help_run.stdout + help_run.stderr
    assert help_run.returncode == 0, (
        f"kimi --help failed ({version_text}; Dockerfile pin {pin}): "
        f"{help_text[-500:]}"
    )
    flags = _help_flags(help_text)
    for flag in _kimi_resume_flags():
        assert flag in flags, (
            f"{flag} missing from `kimi --help` ({version_text}; pin {pin})"
        )
    assert "--work-dir" not in flags
    assert "-r" not in flags

    # `--session` names a session to RESUME rather than one to create, which
    # is what `spawn_resume` leans on. Asked of the CLI's own argument
    # validation, which refuses to combine the resume selector with the
    # new-session options: it answers before any prompt is sent, so this
    # costs one startup and no model call.
    combined = _run_cli([
        "kimi", "--agent", "ha-contract-no-such-agent",
        "--session", "ha-contract-missing-session",
        "-p", "hi", "--output-format", "text",
    ])
    combined_text = combined.stdout + combined.stderr
    assert combined.returncode != 0, (
        f"kimi combined --agent with --session ({version_text}; pin {pin}): "
        f"{combined_text[-500:]}"
    )
    assert "--session" in combined_text and "--agent" in combined_text, (
        f"--session is not the resume selector `--agent` excludes "
        f"({version_text}; pin {pin}): {combined_text[-500:]}"
    )


@pytest.mark.regression
@pytest.mark.skipif(shutil.which("kimi") is None, reason="kimi CLI not installed")
def test_installed_kimi_refuses_an_unknown_session() -> None:
    """A session id the CLI does not know is refused, not quietly created.

    This is the half of the resume contract that only the prompt path can
    answer, and the prompt path costs a full CLI startup — 22 s unloaded,
    82 s on a box running a parallel suite, against a 60 s timeout. In the
    push gate that made every push depend on how busy the machine was, while
    the fact under test changes only when `KIMI_VERSION` moves. So it lives
    with the version pin instead: run it with `-m regression` when the pin
    changes. The flag-level half above stays in the push set, where it is
    local, deterministic and quick.
    """
    pin = _dockerfile_pin("KIMI_VERSION")
    version = _run_cli(["kimi", "--version"])
    version_text = (version.stdout + version.stderr).strip().splitlines()[-1]

    missing = _run_cli([
        "kimi", "-p", "hi", "--output-format", "text",
        "--session", "ha-contract-missing-session",
    ], timeout=180)
    missing_text = missing.stdout + missing.stderr
    assert missing.returncode != 0, (
        f"an unknown session id was accepted ({version_text}; pin {pin}): "
        f"{missing_text[-500:]}"
    )
    assert "not found" in missing_text.lower(), (
        f"an unknown session id was not refused as missing ({version_text}; "
        f"pin {pin}): {missing_text[-500:]}"
    )
