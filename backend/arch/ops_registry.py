"""Compatibility facade for the split op-registry owners.

New code should import declarations from `ops_declarations`, configuration
from `registry_config`, snapshots/contexts from `registry_context`, custom-op
compilation from `custom_op_projection`, and registry writes from
`registry_projection`.
This module remains the migration entry for the public names that used to
live together in one file.
"""
from __future__ import annotations

from .ops_declarations import (
    _DIM_HELPERS,
    _attended_pairs,
    _window_key0_queries,
    _window_pairs,
    _zero,
    OP_REGISTRY,
    OpSpec,
    op_declaration_environment,
)
from .registry_projection import (
    CONFIG_NAME_TO_OP,
    op_for_config_name,
    register_op,
)
from .registry_config import (
    PENDING_OP_PATCH_ENV,
    apply_pending_op_patch,
    configured_registry_from_env,
    load_pending_op_patch,
    load_registry_from_env,
    strip_ops_from_env,
    stripped_op_names,
)
from .registry_context import (
    RegistryConfiguration,
    registry_context,
    registry_snapshot,
)

__all__ = [
    "CONFIG_NAME_TO_OP",
    "OP_REGISTRY",
    "PENDING_OP_PATCH_ENV",
    "_DIM_HELPERS",
    "OpSpec",
    "RegistryConfiguration",
    "_attended_pairs",
    "_window_key0_queries",
    "_window_pairs",
    "_zero",
    "apply_pending_op_patch",
    "configured_registry_from_env",
    "load_pending_op_patch",
    "load_registry_from_env",
    "op_declaration_environment",
    "op_for_config_name",
    "register_op",
    "registry_context",
    "registry_snapshot",
    "strip_ops_from_env",
    "stripped_op_names",
]
