"""F6: OP_REGISTRY is the unique authority for primitive names, and custom_ops
name collisions must surface before downstream BlockGraph dim-binding errors."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.arch.document import SpecDocument
from backend.arch.eval.op_ref import OpRef
from backend.arch.ops import OP_REGISTRY
from backend.arch.schema import (
    ArchSpec,
    CustomOpSpec,
    check_custom_op_collisions,
    resolve_op_declaration,
)
from backend.arch.spec_parsing import _parse_component_document, parse_document


def _colliding_custom_op_raw() -> dict:
    return {
        "flops": "B * S * D",
        "params": "0",
        "signature": {"x": ["B", "S", "D"]},
        "shape_kind": "preserve",
        "couples_on": [],
        "formula": "y = x",
        "description": "shadows registered primitive",
    }


def _block_graph_missing_dim_binding(op_name: str = "linear") -> dict:
    """A BlockGraph node invoking `op_name` without its required dim bindings."""
    return {
        "graph": {
            "proj": {
                "op": op_name,
                "in": ["x"],
            },
        },
        "outputs": ["proj"],
    }


def test_negative_control_missing_dim_binding_errors_without_collision():
    """Without a colliding custom_ops entry, BlockGraph reports the missing
    dim binding error on the registered primitive."""
    raw_component = _block_graph_missing_dim_binding("linear")
    with pytest.raises(ValueError, match="dim"):
        _parse_component_document(raw_component, "/tmp/arch/components/library/demo.yaml")


def test_component_custom_op_collision_preempts_block_graph_dim_error():
    """Component-level custom_ops collision must raise the authoritative
    collision error before BlockGraph's missing-dim-binding error."""
    raw_component = {
        "custom_ops": {"linear": _colliding_custom_op_raw()},
        **_block_graph_missing_dim_binding("linear"),
    }
    with pytest.raises(ValueError, match="custom_ops shadows registered primitive"):
        _parse_component_document(raw_component, "/tmp/arch/components/library/demo.yaml")


def test_parse_document_custom_op_collision_preempts_block_graph_dim_error():
    """Model-level parse_document must raise the authoritative collision error
    before parsing inline `blocks:` into BlockGraph."""
    raw_doc = {
        "name": "collision-demo",
        "model_types": ["collision_demo"],
        "dims": {"D": "config.hidden_size"},
        "custom_ops": {"linear": _colliding_custom_op_raw()},
        "blocks": {"block": _block_graph_missing_dim_binding("linear")},
        "model": [{"name": "layers", "template": "block", "repeat": "1"}],
    }
    with pytest.raises(ValueError, match="custom_ops shadows registered primitive"):
        parse_document(raw_doc, "/tmp/arch/models/collision_demo.yaml")


def test_spec_document_custom_op_collision_preempts_block_graph_dim_error():
    """Direct SpecDocument validation must raise the authoritative collision
    error before validating `blocks`."""
    raw_doc = {
        "name": "collision-demo",
        "model_types": ["collision_demo"],
        "dims": {"D": "config.hidden_size"},
        "custom_ops": {"linear": _colliding_custom_op_raw()},
        "blocks": {"block": _block_graph_missing_dim_binding("linear")},
        "model": [{"name": "layers", "template": "block", "repeat": "1"}],
    }
    with pytest.raises(ValueError, match="custom_ops shadows registered primitive"):
        SpecDocument.model_validate(raw_doc)


def test_arch_spec_custom_op_collision_preempts_block_graph_dim_error():
    """Direct ArchSpec validation must raise the authoritative collision error
    before validating `blocks` / `components`."""
    raw_spec = {
        "name": "collision-demo",
        "model_types": ["collision_demo"],
        "dims": {"D": "config.hidden_size"},
        "custom_ops": {"linear": _colliding_custom_op_raw()},
        "blocks": {"block": _block_graph_missing_dim_binding("linear")},
        "model": [{"name": "layers", "template": "block", "repeat": "1"}],
    }
    with pytest.raises(ValueError, match="custom_ops shadows registered primitive"):
        ArchSpec.model_validate(raw_spec)


def test_op_registry_is_unique_authority_in_resolve_helpers():
    """resolve_op_declaration and OpRef.resolve always prefer OP_REGISTRY."""
    shadow = CustomOpSpec(**_colliding_custom_op_raw())
    custom_ops = {"linear": shadow, "novel_test_op": shadow}

    assert resolve_op_declaration("linear", custom_ops) is OP_REGISTRY["linear"]
    assert resolve_op_declaration("novel_test_op", custom_ops) is shadow
    assert resolve_op_declaration("nonexistent_op", custom_ops) is None

    fake_program = SimpleNamespace(custom_op=lambda name: custom_ops.get(name))
    ref_prim = OpRef.resolve("linear", fake_program)
    assert ref_prim is not None
    assert ref_prim._custom is False
    assert ref_prim._spec is OP_REGISTRY["linear"]

    ref_custom = OpRef.resolve("novel_test_op", fake_program)
    assert ref_custom is not None
    assert ref_custom._custom is True
    assert ref_custom._spec is shadow


def test_check_custom_op_collisions_allows_novel_and_empty():
    check_custom_op_collisions(None)
    check_custom_op_collisions({})
    check_custom_op_collisions({"novel_test_op": _colliding_custom_op_raw()})
