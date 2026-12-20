"""Small synthetic declarations and graphs for the fast property layer.

Nothing here resolves a snapshot or walks a real model. Each helper states the
minimum declaration needed to ask one contract question.
"""
from __future__ import annotations

from types import SimpleNamespace

from backend.arch.custom_op_projection import build_custom_op_spec
from backend.arch.op_contract import EDGE_KIND_VOCABULARY, ShapeKind
from backend.arch.ops import OpSpec
from backend.arch.schema.custom_ops import CustomOpSpec
from backend.arch.spec_tree.nodes import InputRef, SpecIRNode


EDGE_KINDS: tuple[str, ...] = tuple(sorted(EDGE_KIND_VOCABULARY))


def primitive(**changes: object) -> OpSpec:
    """A two-operand primitive declaration with safe test defaults."""
    fields: dict[str, object] = {
        "name": "property_probe",
        "flops_fn": lambda _dims: 0,
        "params_fn": lambda _dims: 0,
        "shape_in": (("B", "S"), ("B", "S")),
        "shape_kind": ShapeKind.PRESERVE,
    }
    fields.update(changes)
    return OpSpec(**fields)


def custom(**changes: object) -> CustomOpSpec:
    """The custom-op twin of :func:`primitive`."""
    fields: dict[str, object] = {
        "signature": {"x": ["B", "S"], "rows": ["B", "S"]},
        "couples_on": [],
        "shape_kind": "preserve",
        "description": "test-only property probe",
    }
    fields.update(changes)
    return CustomOpSpec(**fields)


def compiled_custom(name: str = "property_probe", **changes: object) -> OpSpec:
    return build_custom_op_spec(name, custom(**changes))


def preserving_view() -> OpSpec:
    return compiled_custom(
        "property_view",
        signature={"x": ["B", "S"]},
        preserving_sources=[0],
        preserves_input_kind=True,
    )


def preserving_chain(kind: str | None) -> SpecIRNode:
    """A two-view IR chain whose source edge carries ``kind``.

    ``kind=None`` leaves the model input unstated, which must remain an
    unstated answer rather than defaulting to an activation.
    """
    declaration = preserving_view()
    source = SpecIRNode(
        name="source",
        op="property_view",
        is_component=False,
        declaration=declaration,
        inputs_obj=(InputRef(src=None, external_sid="source"),),
    )
    return SpecIRNode(
        name="view",
        op="property_view",
        is_component=False,
        declaration=declaration,
        inputs_obj=(InputRef(src=source),),
    )


def model_input(kind: str | None) -> object | None:
    return None if kind is None else SimpleNamespace(edge_kind=kind)
