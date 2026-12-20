"""Focused contracts for the shared primitive/custom op declaration owner."""
from __future__ import annotations

import inspect
from importlib import import_module

import pytest

from backend.arch import ops_registry
from backend.arch import ops_base
from backend.arch.custom_op_projection import build_custom_op_spec
from backend.arch.op_contract import (
    INPUT_ROLES,
    INPUT_SELECTION_ROLES,
    ShapeKind,
    declared_secondary_output_kind,
    declaration_contract_gap,
)
from backend.arch.ops import OpSpec
from backend.arch.ops_base import build_custom_op_spec as legacy_custom_projection
from backend.arch.registry_projection import register_op
from backend.arch.schema.custom_ops import CustomOpSpec


def _primitive_view() -> OpSpec:
    return OpSpec(
        name="contract_view",
        flops_fn=lambda dims: 0,
        params_fn=lambda dims: 0,
        shape_in=(("B", "S"), ("B", "S")),
        shape_kind=ShapeKind.PRESERVE,
        input_usages=("shape", "value"),
        preserving_sources=(1,),
        preserves_input_kind=True,
    )


def _custom_view() -> CustomOpSpec:
    return CustomOpSpec(
        signature={"x": ["B", "S"], "rows": ["B", "S"]},
        couples_on=[],
        shape_kind="preserve",
        description="test-only novel view",
        input_usages=["shape", "value"],
        preserving_sources=[1],
        preserves_input_kind=True,
    )


def _primitive(**changes) -> OpSpec:
    base = dict(
        name="contract_probe",
        flops_fn=lambda dims: 0,
        params_fn=lambda dims: 0,
        shape_in=(("B", "S"), ("B", "S")),
        shape_kind=ShapeKind.PRESERVE,
    )
    base.update(changes)
    return OpSpec(**base)


def _custom(**changes) -> CustomOpSpec:
    base = dict(
        signature={"x": ["B", "S"], "rows": ["B", "S"]},
        couples_on=[],
        shape_kind="preserve",
        description="test-only novel primitive",
    )
    base.update(changes)
    return CustomOpSpec(**base)


def test_primitive_and_custom_views_answer_one_contract() -> None:
    primitive = _primitive_view()
    custom = _custom_view()
    compiled = build_custom_op_spec("custom_view", custom)

    assert primitive.input_kind(1) == custom.input_kind(1) == "activation"
    assert primitive.input_usage(0) == custom.input_usage(0) == "shape"
    assert (primitive.produced_kind("tokens")
            == custom.produced_kind("tokens")
            == compiled.produced_kind("tokens")
            == "tokens")
    assert (primitive.preserving_sources
            == tuple(custom.preserving_sources)
            == compiled.preserving_sources)


def test_secondary_port_kinds_have_one_reader() -> None:
    primitive = _primitive(
        secondary_outputs={"post": ("B", "S")},
        secondary_output_kinds={"post": "mask"},
    )
    custom = _custom(
        secondary_outputs={"post": ["B", "S"]},
        secondary_output_kinds={"post": "mask"},
    )
    compiled = build_custom_op_spec("custom_multi", custom)

    assert (declared_secondary_output_kind(primitive, "post")
            == declared_secondary_output_kind(custom, "post")
            == declared_secondary_output_kind(compiled, "post")
            == "mask")


@pytest.mark.parametrize("primitive_changes,custom_changes,match", [
    ({"input_kinds": ("sparkle", "activation")},
     {"input_kinds": ["sparkle", "activation"]},
     "sparkle"),
    ({"input_usages": ("metadata", "value")},
     {"input_usages": ["metadata", "value"]},
     "metadata"),
    ({"input_roles": ("q", None), "input_kinds": ("mask", "activation")},
     {"input_roles": ["q", None], "input_kinds": ["mask", "activation"]},
     "not 'select'"),
    ({"preserving_sources": (1,), "preserves_input_kind": True,
      "output_kind": "activation"},
     {"preserving_sources": [1], "preserves_input_kind": True,
      "output_kind": "activation"},
     "leave output_kind unset"),
    ({"secondary_outputs": {"post": ("B", "S")}},
     {"secondary_outputs": {"post": ["B", "S"]}},
     "do not match"),
])
def test_primitive_and_custom_reject_the_same_declaration_gaps(
        primitive_changes: dict,
        custom_changes: dict,
        match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _primitive(**primitive_changes)

    with pytest.raises(ValueError, match=match):
        _custom(**custom_changes)


def test_declaration_contract_gap_is_the_shared_validator() -> None:
    primitive_source = inspect.getsource(OpSpec.__post_init__)
    custom_source = inspect.getsource(CustomOpSpec._validate_signature)

    assert "declaration_contract_gap" in primitive_source
    assert "declaration_contract_gap" in custom_source
    assert "EDGE_KIND_VOCABULARY" not in primitive_source
    assert "EDGE_KIND_VOCABULARY" not in custom_source


def test_projection_owners_have_one_public_entry() -> None:
    assert legacy_custom_projection is build_custom_op_spec
    assert ops_registry.register_op is register_op


def test_selection_roles_come_from_the_role_declarations() -> None:
    assert {"select", "routing"} == INPUT_SELECTION_ROLES
    assert all(
        role.selects == (role.key in INPUT_SELECTION_ROLES)
        for role in INPUT_ROLES
    )


def test_legacy_projection_exports_resolve_their_owners() -> None:
    expected = {
        "build_custom_op_spec": "backend.arch.custom_op_projection",
        "reject_divisible_parameter_names": "backend.arch.custom_op_projection",
        "CONFIG_NAME_TO_OP": "backend.arch.registry_projection",
        "register_op": "backend.arch.registry_projection",
        "op_for_config_name": "backend.arch.registry_projection",
    }
    assert expected == ops_base._COMPAT_PROJECTION_EXPORTS
    for name, module_name in expected.items():
        owner = import_module(module_name)
        assert getattr(ops_base, name) is getattr(owner, name)


def test_contract_gap_reports_the_shared_rule() -> None:
    declaration = _custom()
    # A model_copy update is a new declaration and therefore validates; an
    # intentionally invalid declaration for this gap test is constructed,
    # not copied, so the shared contract remains the thing under test.
    invalid = type(declaration).model_construct(
        **declaration.model_dump(mode="python"),
        input_kinds=("sparkle",),
    )
    gap = declaration_contract_gap(
        invalid,
        where="declaration: ",
        field_prefix="declaration.",
    )

    assert gap is not None
    assert "sparkle" in gap
