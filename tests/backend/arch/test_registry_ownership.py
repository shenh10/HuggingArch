"""Focused contracts for the op-registry ownership split."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch import ops_registry
from backend.arch import registry_config
from backend.arch import registry_context as registry_context_module
from backend.arch import ops_declarations


def test_legacy_ops_registry_facade_reexports_the_split_owners() -> None:
    """The old import path remains a migration entry, not a second owner."""
    assert ops_registry.OP_REGISTRY is ops_declarations.OP_REGISTRY
    assert ops_registry.registry_context is registry_context_module.registry_context
    assert ops_registry.registry_snapshot is registry_context_module.registry_snapshot
    assert ops_registry.PENDING_OP_PATCH_ENV is registry_config.PENDING_OP_PATCH_ENV
    assert ops_registry.load_pending_op_patch is registry_config.load_pending_op_patch
    assert ops_registry.load_registry_from_env is registry_config.load_registry_from_env
    assert ops_registry.configured_registry_from_env is registry_config.configured_registry_from_env


def test_declarations_do_not_load_environment_configuration() -> None:
    """Declaration import is data population, not experiment configuration."""
    code = """\
import sys
from backend.arch.ops_declarations import OP_REGISTRY
assert "linear" in OP_REGISTRY
assert "backend.arch.registry_config" not in sys.modules
"""
    env = {
        **os.environ,
        "HA_STRIP_OPS": "linear",
        registry_config.PENDING_OP_PATCH_ENV: str(
            Path("/definitely/not/a/pending-op-patch.py")),
    }
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
    )


def test_pending_registration_vocabulary_is_explicit_and_fresh() -> None:
    """The loader consumes a declaration-owned vocabulary, not a module."""
    environment = ops_declarations.op_declaration_environment()

    assert environment["_zero"] is ops_declarations._zero
    assert environment["_dim"] is ops_declarations._DIM_HELPERS
    assert environment["OpSpec"] is ops_declarations.OpSpec
    assert "register_op" not in environment

    environment["mutated_by_one_caller"] = None
    assert "mutated_by_one_caller" not in (
        ops_declarations.op_declaration_environment())
