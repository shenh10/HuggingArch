"""Declaration-contract properties shared by primitives and custom ops."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.op_contract import (
    declared_secondary_output_kind,
    declaration_contract_gap,
)
from backend.arch.ops import OP_REGISTRY

from .helpers import EDGE_KINDS, compiled_custom, custom, primitive


@pytest.mark.parametrize("kind", EDGE_KINDS)
def test_primitive_and_custom_accept_every_declared_input_kind(kind: str):
    roles = ("select",) if kind == "mask" else ()
    declaration = primitive(input_kinds=(kind,), input_roles=roles)
    twin = custom(input_kinds=[kind], input_roles=list(roles))

    assert declaration.input_kind(0) == twin.input_kind(0) == kind


@pytest.mark.parametrize("kind", EDGE_KINDS)
def test_primitive_and_custom_answer_every_static_output_kind(kind: str):
    declaration = primitive(output_kind=kind)
    twin = custom(output_kind=kind)
    compiled = compiled_custom(output_kind=kind)

    assert declaration.produced_kind("activation") == kind
    assert twin.produced_kind("activation") == kind
    assert compiled.produced_kind("activation") == kind


@pytest.mark.parametrize("kind", EDGE_KINDS)
def test_secondary_ports_answer_their_declared_kind(kind: str):
    declaration = primitive(
        secondary_outputs={"post": ("B", "S")},
        secondary_output_kinds={"post": kind},
    )
    twin = custom(
        secondary_outputs={"post": ["B", "S"]},
        secondary_output_kinds={"post": kind},
    )
    compiled = compiled_custom(
        secondary_outputs={"post": ["B", "S"]},
        secondary_output_kinds={"post": kind},
    )

    assert declared_secondary_output_kind(declaration, "post") == kind
    assert declared_secondary_output_kind(twin, "post") == kind
    assert declared_secondary_output_kind(compiled, "post") == kind


def test_a_preserving_view_follows_its_declared_source_kind():
    declaration = primitive(
        input_usages=("shape", "value"),
        preserving_sources=(1,),
        preserves_input_kind=True,
    )
    twin = custom(
        input_usages=["shape", "value"],
        preserving_sources=[1],
        preserves_input_kind=True,
    )
    compiled = compiled_custom(
        input_usages=["shape", "value"],
        preserving_sources=[1],
        preserves_input_kind=True,
    )

    for source_kind in EDGE_KINDS:
        assert declaration.produced_kind(source_kind) == source_kind
        assert twin.produced_kind(source_kind) == source_kind
        assert compiled.produced_kind(source_kind) == source_kind


INVALID_DECLARATIONS = [
    (
        "unknown input kind",
        {"input_kinds": ("sparkle",)},
        {"input_kinds": ["sparkle"]},
        "sparkle",
    ),
    (
        "unknown output kind",
        {"output_kind": "sparkle"},
        {"output_kind": "sparkle"},
        "sparkle",
    ),
    (
        "mask without select role",
        {"input_kinds": ("mask",), "input_roles": ("q",)},
        {"input_kinds": ["mask"], "input_roles": ["q"]},
        "mask edge but its role is 'q'",
    ),
    (
        "secondary kind omitted",
        {"secondary_outputs": {"post": ("B", "S")}},
        {"secondary_outputs": {"post": ["B", "S"]}},
        "do not match",
    ),
    (
        "secondary kind outside vocabulary",
        {
            "secondary_outputs": {"post": ("B", "S")},
            "secondary_output_kinds": {"post": "sparkle"},
        },
        {
            "secondary_outputs": {"post": ["B", "S"]},
            "secondary_output_kinds": {"post": "sparkle"},
        },
        "unknown kind",
    ),
    (
        "reserved secondary port",
        {
            "secondary_outputs": {"out": ("B", "S")},
            "secondary_output_kinds": {"out": "activation"},
        },
        {
            "secondary_outputs": {"out": ["B", "S"]},
            "secondary_output_kinds": {"out": "activation"},
        },
        "`out` is the reserved main-output port",
    ),
    (
        "preserving source is shape metadata",
        {
            "input_usages": ("shape", "value"),
            "preserving_sources": (0,),
            "preserves_input_kind": True,
        },
        {
            "input_usages": ["shape", "value"],
            "preserving_sources": [0],
            "preserves_input_kind": True,
        },
        "shape metadata",
    ),
    (
        "preserving source is a selection",
        {
            "input_roles": (None, "select"),
            "preserving_sources": (1,),
            "preserves_input_kind": True,
        },
        {
            "input_roles": [None, "select"],
            "preserving_sources": [1],
            "preserves_input_kind": True,
        },
        "selection",
    ),
    (
        "preserving view names no single source",
        {"preserving_sources": (0, 1), "preserves_input_kind": True},
        {"preserving_sources": [0, 1], "preserves_input_kind": True},
        "exactly one",
    ),
    (
        "preserving view restates a static output",
        {
            "preserving_sources": (1,),
            "preserves_input_kind": True,
            "output_kind": "activation",
        },
        {
            "preserving_sources": [1],
            "preserves_input_kind": True,
            "output_kind": "activation",
        },
        "leave output_kind unset",
    ),
]


@pytest.mark.parametrize(
    ("reason", "primitive_changes", "custom_changes", "match"),
    INVALID_DECLARATIONS,
    ids=[case[0] for case in INVALID_DECLARATIONS],
)
def test_primitive_and_custom_reject_the_same_declaration_gaps(
    reason: str,
    primitive_changes: dict,
    custom_changes: dict,
    match: str,
):
    del reason  # the parametrization id is the human-readable label.

    with pytest.raises(ValueError, match=match):
        primitive(**primitive_changes)
    with pytest.raises(ValueError, match=match):
        custom(**custom_changes)


def test_registered_primitives_hold_the_declaration_contract():
    for name, declaration in sorted(OP_REGISTRY.items()):
        gap = declaration_contract_gap(
            declaration,
            where=f"registered op {name!r}: ",
            enforce_position_counts=False,
        )
        assert gap is None, gap


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        (
            {
                "preserving_sources": (1,),
                "preserves_input_kind": True,
                "gather_source": 0,
            },
            "disagrees with",
        ),
        (
            {"input_usages": ("shape", "value"), "gather_source": 0},
            "shape metadata",
        ),
        (
            {"input_roles": ("select", None), "gather_source": 0},
            "selection",
        ),
    ],
    ids=[
        "preserving source",
        "shape usage",
        "selection role",
    ],
)
def test_a_primitive_gather_source_must_select_a_value_operand(
    changes: dict, match: str
):
    with pytest.raises(ValueError, match=match):
        primitive(**changes)


def test_custom_op_projection_fields_cannot_be_authored():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        custom(is_view_op=True)
