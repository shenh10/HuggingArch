"""Registry snapshot restore and projection mutation contracts."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import MappingProxyType

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.dims import overlay_pending, pending_overlay_entries, symbols
from backend.arch.ops_base import _CANONICAL_DIMS, OP_REGISTRY
from backend.arch.registry_context import registry_context, registry_snapshot
from backend.arch.registry_projection import CONFIG_NAME_TO_OP, register_op

from .helpers import primitive


PROBE_SYMBOL = {
    "property_probe_axis": {
        "kind": "whole",
        "group": "backbone",
        "meaning": "test-only property-layer symbol",
    }
}


def test_registry_snapshot_restores_all_global_tables():
    before_ops = dict(OP_REGISTRY)
    before_config = dict(CONFIG_NAME_TO_OP)
    before_canonical = dict(_CANONICAL_DIMS)
    before_pending = dict(pending_overlay_entries())

    with registry_context() as before:
        assert dict(before.ops) == before_ops
        assert dict(before.config_names) == before_config

        register_op(primitive(
            name="property_probe_op",
            config_names=("property_probe_activation",),
        ))
        OP_REGISTRY.pop("identity")
        _CANONICAL_DIMS["property_probe_dim"] = 1
        overlay_pending(PROBE_SYMBOL)

        assert "property_probe_op" in OP_REGISTRY
        assert "identity" not in OP_REGISTRY
        assert "property_probe_activation" in CONFIG_NAME_TO_OP
        assert "property_probe_axis" in symbols()

    assert dict(OP_REGISTRY) == before_ops
    assert dict(CONFIG_NAME_TO_OP) == before_config
    assert dict(_CANONICAL_DIMS) == before_canonical
    assert dict(pending_overlay_entries()) == before_pending
    assert "property_probe_axis" not in symbols()


def test_snapshot_dataclass_and_top_level_projections_refuse_mutation():
    with registry_context() as snapshot:
        with pytest.raises(dataclasses.FrozenInstanceError):
            snapshot.ops = MappingProxyType({})
        for projection in (
            snapshot.ops,
            snapshot.config_names,
            snapshot.canonical_dims,
        ):
            with pytest.raises(TypeError):
                projection["property_probe"] = object


def test_pending_overlay_projection_is_nested_read_only():
    with registry_context():
        overlay_pending(PROBE_SYMBOL)
        snapshot = registry_snapshot()

        with pytest.raises(TypeError):
            snapshot.pending_dims["another_probe"] = {}
        with pytest.raises(TypeError):
            snapshot.pending_dims["property_probe_axis"]["kind"] = "constant"
