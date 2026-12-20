"""Environment and pending-patch configuration for the op registry.

This module computes configured registry state, but does not own snapshots
or op declaration data. `load_*` returns an explicit `RegistryConfiguration`;
installation happens only through `RegistrySnapshot.install` or the bounded
context below.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from typing import Iterator

import sympy as sp

from .dims import overlay_pending
from .ops_base import (
    OP_REGISTRY,
    OpSpec,
    _CANONICAL_DIMS,
)
from .registry_projection import register_op
from .ops_declarations import op_declaration_environment
from .ops_patch_eval import evaluate_registration
from .promote_op_proposal import read_artifacts
from .registry_context import (
    RegistryConfiguration,
    registry_context,
    registry_snapshot,
)
from .registry_lock import REGISTRY_LOCK
from .yaml_load import load_yaml


# --- Guard-ablation experiment hook: HA_STRIP_OPS ---------------------------
# Comma-separated op names to remove from OP_REGISTRY in the process the
# spec-gen runner starts, so the agent's `validate` subprocess cannot use a
# model-specific primitive and must re-declare it as an in-spec custom_op
# from the forward source. Inert when unset. The oracle re-validates in a
# process WITHOUT this env set, so grading uses the full registry.
def stripped_op_names() -> frozenset:
    """Op names `HA_STRIP_OPS` removes from the registry, parsed once.

    The spec-gen prompt hides the same names from the agent, and read the
    variable itself until this existed — two splits of one comma-separated
    list, which is one spelling change away from an experiment where the
    registry and the prompt disagree about what was withheld."""
    raw = os.environ.get("HA_STRIP_OPS", "")
    return frozenset(x.strip() for x in raw.split(",") if x.strip())


def strip_ops_from_env() -> tuple[str, ...]:
    """Remove the names `HA_STRIP_OPS` names from this process's registry.

    The registry is no longer mutated at import: the experiment is a property
    of the process the spec-gen runner starts, not of every import. The CLI
    that the runner invokes configures itself with this function first.
    """
    with REGISTRY_LOCK:
        removed = tuple(sorted(
            name for name in stripped_op_names() if name in OP_REGISTRY))
        for name in removed:
            OP_REGISTRY.pop(name, None)
        return removed


#: A spec-gen continuation subprocess (never the long-lived API process)
#: points this at a proposal `patch.py` so `validate` sees the pending
#: primitive without splicing `ops_declarations.py` on the serving tree.
PENDING_OP_PATCH_ENV = "HA_PENDING_OP_PATCH"


def load_pending_op_patch(path: str) -> RegistryConfiguration:
    """Evaluate a proposal patch without changing the shared live registry.

    The patch is applied inside a restore context, then copied into a
    `RegistrySnapshot`. The caller must call `snapshot.install()` (or use a
    context) to make it visible. Loading is therefore safe beside other
    consumers in the same process.
    """
    patch_path = Path(path)
    if not patch_path.is_file():
        raise FileNotFoundError(f"pending op patch not found: {patch_path}")
    with registry_context():
        artifacts = read_artifacts(patch_path.parent)
        src = artifacts["registration"] or ""
        fragment = artifacts["registry_entries"]
        overlay_pending(load_yaml(fragment) if fragment.strip() else None)
        if not str(src).strip():
            return RegistryConfiguration((), registry_snapshot())

        before = set(OP_REGISTRY)
        for name in artifacts["symbols"]:
            key = str(name)
            if key not in _CANONICAL_DIMS:
                _CANONICAL_DIMS[key] = sp.Symbol(key)

        def register_pending_op(spec: OpSpec) -> None:
            """A proposal adds an op; it may not replace a primitive."""
            if spec.name in before:
                raise ValueError(
                    f"pending op patch registers {spec.name!r}, which is "
                    "already in OP_REGISTRY; proposal ops must be novel")
            register_op(spec)

        declarations = op_declaration_environment()
        allowed = {**declarations, "register_op": register_pending_op}
        evaluate_registration(src, allowed, declarations)
        names = tuple(sorted(set(OP_REGISTRY) - before))
        return RegistryConfiguration(names, registry_snapshot())


def apply_pending_op_patch(path: str) -> tuple[str, ...]:
    """Explicitly install a pending patch into the process-global registry.

    This is the compatibility writer for a process whose whole lifetime is
    one experiment. Code that shares a process with other consumers must use
    `load_pending_op_patch` or a registry context instead.
    """
    pending = load_pending_op_patch(path)
    pending.snapshot.install()
    return pending.names


def load_registry_from_env() -> RegistryConfiguration:
    """Compute env-driven registry changes without installing them globally."""
    with registry_context():
        removed = strip_ops_from_env()
        patch = os.environ.get(PENDING_OP_PATCH_ENV)
        pending = load_pending_op_patch(patch) if patch else RegistryConfiguration(
            (), registry_snapshot())
        pending.snapshot.install()
        return RegistryConfiguration((*removed, *pending.names),
                                     registry_snapshot())


@contextmanager
def configured_registry_from_env() -> Iterator[RegistryConfiguration]:
    """Install env-driven registry state for one bounded validation body.

    The context restores the exact pre-existing snapshot on exit. It holds the
    registry lock for the whole body, so a concurrent thread cannot install
    another experiment into the mappings this body reads.
    """
    configured = load_registry_from_env()
    with registry_context():
        configured.snapshot.install()
        yield configured
