"""Focused frontend wire-contract tests for rendering projections."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from backend import operands
from backend.rendering import (
    ProjectionContractError,
    validate_architecture_view,
    validate_block_graph,
    validate_model_config,
    validate_serving_graph,
    build_architecture_view,
    build_block_graph_data,
    build_model_config,
)
from backend.rendering._node_build import strip_transport_keys
from backend.rendering.projection import OperandProjection
from backend.arch.op_contract import EDGE_KIND_VOCABULARY
from backend.views.graph_view import stamp_l1
from tests.snapshots import shared_loader


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = PROJECT_ROOT / "backend" / "arch" / "snapshots" / (
    "Qwen__Qwen3-8B.json"
)
SERVING_FIXTURE = (
    PROJECT_ROOT / "tests" / "frontend" / "fixtures"
    / "compute_graph_kimi_k3_decode.json"
)


def _resolved():
    snapshot = json.loads(SNAPSHOT.read_text())
    return shared_loader().match(
        snapshot["config"], model_id="Qwen/Qwen3-8B"
    )


def _summary(config):
    return {
        "attention_info": {"attention_type": "GQA"},
        "ffn_info": {"ffn_type": "dense"},
        "hidden_size": config["hidden_size"],
        "vocab_size": config["vocab_size"],
        "num_layers": config["num_hidden_layers"],
        "main_total_params": 1,
        "main_active_params": 1,
    }


def test_public_renderers_validate_their_frontend_projections():
    """The three public builders leave only fields their schemas declare."""
    snapshot = json.loads(SNAPSHOT.read_text())
    resolved = _resolved()
    assert resolved is not None
    summary = _summary(snapshot["config"])

    block_graph, unmatched = build_block_graph_data(resolved, 1, 1)
    assert unmatched == []
    for graph in block_graph.values():
        stamp_l1(graph["nodes"])
    assert validate_block_graph(block_graph)
    assert validate_architecture_view(
        build_architecture_view(summary, [], resolved, str)
    )
    assert validate_model_config(build_model_config(summary, resolved))


def test_every_backend_edge_carries_a_valid_kind_without_visual_style():
    """The backend emits semantic edge kinds, not frontend CSS styles."""
    block_graph, unmatched = build_block_graph_data(_resolved(), 1, 1)
    assert unmatched == []

    seen = 0
    for graph in block_graph.values():
        for edge in graph["edges"]:
            seen += 1
            assert "kind" in edge
            assert edge["kind"] in EDGE_KIND_VOCABULARY
            assert "style" not in edge
        for node in graph["nodes"]:
            for edge in node.get("child_edges", []):
                seen += 1
                assert "kind" in edge
                assert edge["kind"] in EDGE_KIND_VOCABULARY
                assert "style" not in edge
    assert seen > 0


def test_an_unknown_edge_kind_is_refused_at_the_wire_boundary():
    """The wire is open in shape but closed in value at the backend."""
    block_graph, _ = build_block_graph_data(_resolved(), 1, 1)
    payload = copy.deepcopy(block_graph)
    first = next(iter(payload.values()))
    first["edges"][0]["kind"] = "sparkle"

    with pytest.raises(
        ProjectionContractError,
        match="'block'\\.edges\\[0\\]\\.kind: unknown edge kind 'sparkle'",
    ):
        validate_block_graph(payload)


def _nested_block_graph_with_children():
    block_graph, _ = build_block_graph_data(_resolved(), 1, 1)
    block_graph = copy.deepcopy(block_graph)
    graph = next(
        graph for graph in block_graph.values()
        if any(node.get("children") for node in graph["nodes"]))
    return block_graph, graph


def test_a_nested_child_edge_kind_is_refused_at_the_wire_boundary():
    block_graph, graph = _nested_block_graph_with_children()
    parent = next(node for node in graph["nodes"] if node.get("children"))
    parent["child_edges"][0]["kind"] = "sparkle"

    with pytest.raises(
        ProjectionContractError,
        match="child_edges\\[0\\]\\.kind: unknown edge kind 'sparkle'",
    ):
        validate_block_graph(block_graph)


def test_a_nested_operand_kind_is_refused_at_the_wire_boundary():
    block_graph, graph = _nested_block_graph_with_children()
    parent = next(node for node in graph["nodes"] if node.get("children"))
    child = next(
        child for child in parent["children"] if child.get("operands"))
    child["operands"][0]["kind"] = "sparkle"

    with pytest.raises(
        ProjectionContractError,
        match=r"children\[\d+\]\.operands\[0\]\.kind: "
              "unknown edge kind 'sparkle'",
    ):
        validate_block_graph(block_graph)


def test_a_serving_graph_edge_kind_is_refused_at_the_wire_boundary():
    payload = json.loads(SERVING_FIXTURE.read_text())["graph"]
    strip_transport_keys(payload["nodes"])
    stamp_l1(payload["nodes"])
    payload["edges"][0]["kind"] = "sparkle"

    with pytest.raises(
        ProjectionContractError,
        match="serving_graph\\.edges\\[0\\]\\.kind: "
              "unknown edge kind 'sparkle'",
    ):
        validate_serving_graph(payload)


def test_a_serving_graph_operand_kind_is_refused_at_the_wire_boundary():
    payload = json.loads(SERVING_FIXTURE.read_text())["graph"]
    strip_transport_keys(payload["nodes"])
    stamp_l1(payload["nodes"])
    node = next(node for node in payload["nodes"] if node.get("operands"))
    node["operands"][0]["kind"] = "sparkle"

    with pytest.raises(
        ProjectionContractError,
        match=r"serving_graph\.nodes\[\d+\]\.operands\[0\]\.kind: "
              "unknown edge kind 'sparkle'",
    ):
        validate_serving_graph(payload)

def test_an_undeclared_ir_field_is_refused_at_the_wire_boundary():
    block_graph, _ = build_block_graph_data(_resolved(), 1, 1)
    payload = copy.deepcopy(block_graph)
    payload["block"]["nodes"][0]["implicit_ir_field"] = "not a frontend field"

    with pytest.raises(
        ProjectionContractError,
        match=r"block_graph\.'block'\.nodes\[0\]: "
              "undeclared field 'implicit_ir_field'",
    ):
        validate_block_graph(payload)


def test_the_operand_contract_has_one_owner():
    """The projection schema consumes `backend.operands`; it does not fork it."""
    assert OperandProjection is operands.Operand


def test_a_fully_assembled_serving_graph_fits_the_projection():
    """The folded, L1-stamped serving graph exercises every graph-only field."""
    payload = json.loads(SERVING_FIXTURE.read_text())["graph"]
    strip_transport_keys(payload["nodes"])
    stamp_l1(payload["nodes"])

    assert validate_serving_graph(payload)

    payload["nodes"][0]["implicit_ir_field"] = "not a frontend field"
    with pytest.raises(
        ProjectionContractError,
        match=r"serving_graph\.nodes\[0\]: "
              "undeclared field 'implicit_ir_field'",
    ):
        validate_serving_graph(payload)


def test_the_block_input_marker_stops_at_the_rendering_boundary():
    nodes = [{
        "id": "x",
        "op": "input",
        "label": "x",
        "style": "io",
        operands.KEY: [],
        "_block_input": True,
    }]

    strip_transport_keys(nodes)

    assert nodes == [{
        "id": "x",
        "op": "input",
        "label": "x",
        "style": "io",
        operands.KEY: [],
    }]
