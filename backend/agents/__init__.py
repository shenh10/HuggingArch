"""Coding-agent backends for spec generation / refinement.

Each backend wraps a local CLI tool (Codex, Claude Code, Kimi Code, ...)
behind a uniform interface so `spec_worker.stream_agent` doesn't need to
know about CLI-specific args or event schemas. Adding a new agent =
drop a new file in this package and register it below.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Dict
from urllib.parse import urlparse

from .base import AGENT_ENV_VARS, AgentBackend, AgentEnvVars
from .claude import ClaudeBackend
from .codex import CodexBackend
from .kimi import KimiBackend


def _validate_env_vars(cli_name: str, spec: object) -> AgentEnvVars:
    if not isinstance(spec, AgentEnvVars):
        raise ValueError(
            f"Agent backend {cli_name!r} must declare env_vars as AgentEnvVars, "
            f"got {spec!r}"
        )
    if (
        not isinstance(spec.credentials, tuple)
        or not spec.credentials
        or not all(isinstance(c, str) and c.strip() and c == c.strip() for c in spec.credentials)
    ):
        raise ValueError(
            f"Agent backend {cli_name!r} env_vars.credentials must be a non-empty "
            f"tuple of non-empty env var names, got {spec.credentials!r}"
        )
    if not isinstance(spec.base_url, str) or not spec.base_url.strip() or spec.base_url != spec.base_url.strip():
        raise ValueError(f"Agent backend {cli_name!r} env_vars.base_url must be non-empty")
    if not isinstance(spec.model, str) or not spec.model.strip() or spec.model != spec.model.strip():
        raise ValueError(f"Agent backend {cli_name!r} env_vars.model must be non-empty")
    url = spec.default_base_url
    parsed = urlparse(url) if isinstance(url, str) else None
    if (
        not isinstance(url, str)
        or url != url.strip()
        or not url.startswith("https://")
        or url.endswith("/")
        or parsed is None
        or parsed.scheme != "https"
        or not parsed.netloc
    ):
        raise ValueError(
            f"Agent backend {cli_name!r} env_vars.default_base_url must be an "
            f"https:// URL without trailing slash, got {url!r}"
        )
    return spec


def _build_registry(
    backends: Sequence[AgentBackend],
) -> tuple[Dict[str, AgentBackend], Dict[str, AgentEnvVars]]:
    registry: Dict[str, AgentBackend] = {}
    env_vars: Dict[str, AgentEnvVars] = {}
    for backend in backends:
        cli = backend.cli_name
        if not isinstance(cli, str) or not cli.strip() or cli != cli.strip():
            raise ValueError(
                f"Agent backend {type(backend).__name__} must declare a non-empty cli_name"
            )
        if cli in registry:
            raise ValueError(f"Duplicate agent backend cli_name: {cli!r}")
        env_vars[cli] = _validate_env_vars(cli, backend.env_vars)
        registry[cli] = backend
    return registry, env_vars


_BACKENDS, _env_vars = _build_registry(
    (CodexBackend(), ClaudeBackend(), KimiBackend())
)
AGENT_ENV_VARS.clear()
AGENT_ENV_VARS.update(_env_vars)
del _env_vars


def available_clis() -> tuple[str, ...]:
    return tuple(_BACKENDS.keys())


def get_backend(agent_cli: str) -> AgentBackend:
    try:
        return _BACKENDS[agent_cli]
    except KeyError:
        raise ValueError(f"Unknown agent CLI {agent_cli!r}. Expected one of: {', '.join(_BACKENDS)}") from None
