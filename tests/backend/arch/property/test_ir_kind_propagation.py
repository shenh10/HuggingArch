"""IR edge-kind propagation over small synthetic node chains."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.op_contract import EdgeContract
from backend.arch.ops import OP_REGISTRY
from backend.arch.spec_tree.nodes import InputRef, SpecIRNode

from .helpers import EDGE_KINDS, compiled_custom, model_input, preserving_chain


@pytest.mark.parametrize("kind", EDGE_KINDS)
def test_a_preserving_chain_propagates_the_source_kind(kind: str):
    view = preserving_chain(kind)

    assert view.produced_kind({"source": model_input(kind)}) == kind


def test_an_unstated_preserving_source_is_not_an_activation():
    view = preserving_chain(None)

    assert view.produced_kind(None) is None


@pytest.mark.parametrize("kind", EDGE_KINDS)
def test_an_ir_secondary_port_answers_its_declared_kind(kind: str):
    declaration = compiled_custom(
        secondary_outputs={"post": ["B", "S"]},
        secondary_output_kinds={"post": kind},
    )
    node = SpecIRNode(
        name="split",
        op="property_split",
        is_component=False,
        declaration=declaration,
    )

    assert node.produced_kind(port="post") == kind


def test_an_ir_secondary_port_without_a_kind_is_unstated():
    node = SpecIRNode(
        name="split",
        op="property_split",
        is_component=False,
        declaration=EdgeContract(secondary_outputs={"post": ("B", "S")}),
        secondary_outputs=(("post", "child"),),
    )

    assert node.produced_kind(port="post") is None


def test_an_unknown_ir_secondary_port_is_refused():
    node = SpecIRNode(
        name="split", op="property_split", is_component=False, declaration=None)

    with pytest.raises(ValueError, match="has no secondary output port 'post'"):
        node.produced_kind(port="post")


def test_a_cyclic_preserving_chain_names_its_path():
    declaration = OP_REGISTRY["identity"]
    first = SpecIRNode(
        name="first", op="identity", is_component=False, declaration=declaration)
    second = SpecIRNode(
        name="second", op="identity", is_component=False, declaration=declaration)
    first.inputs_obj = (InputRef(src=second),)
    second.inputs_obj = (InputRef(src=first),)

    with pytest.raises(
        ValueError,
        match="preserving-kind cycle in IR nodes: first -> second -> first",
    ):
        first.produced_kind()
