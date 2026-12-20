"""Focused contracts for stream, cache, and state edge kinds."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.schema.cache import CacheEntry
from backend.arch.schema.graph import BlockGraph, GraphNode
from backend.arch.schema.model import ModelLayer, StreamSpec
from backend.arch.schema.spec import ArchSpec


def _cache_reader():
    return BlockGraph(
        reads=["shared"],
        read_kinds={"shared": "cache"},
        graph={
            "view": GraphNode(
                op="kv_cache_view", inputs=["shared"], dims={"s_kv": "4"}),
        },
        outputs=["view"],
    )


def test_a_cache_stream_is_checked_at_the_reading_op():
    """A component's stream interface states the edge kind; the node that
    consumes it is checked at the same boundary as activations and masks."""
    _cache_reader()._check_edge_kinds()

    with pytest.raises(ValueError, match="kind mismatch"):
        BlockGraph(
            reads=["shared"],
            read_kinds={"shared": "cache"},
            graph={
                "norm": GraphNode(
                    op="rmsnorm", inputs=["shared"], dim="d_model"),
            },
            outputs=["norm"],
        )


def test_model_and_component_stream_kinds_must_agree():
    producer = BlockGraph(
        stream_out={"s": "out"},
        stream_out_kinds={"s": "cache"},
        graph={"out": GraphNode(op="identity", inputs=["x"])},
        outputs=["out"],
    )
    spec = ArchSpec.model_construct(
        name="stream-kind",
        components={"producer": producer},
        model=[ModelLayer(
            name="stack", template="producer", inputs=["ids"], repeat="1",
            streams={"s": StreamSpec(edge_kind="cache")},
        )],
    )
    spec._check_stream_edge_kinds()

    spec.model[0].streams["s"].edge_kind = "activation"
    with pytest.raises(ValueError, match="stream 's' declares edge kind"):
        spec._check_stream_edge_kinds()


def test_a_kind_mismatch_names_the_expected_kind():
    """A cache slot's refusal must not claim every edge is an activation."""
    with pytest.raises(ValueError) as caught:
        BlockGraph(
            graph={
                "norm": GraphNode(op="rmsnorm", inputs=["x"], dim="d_model"),
                "union": GraphNode(
                    op="kv_stream_concat", inputs=["norm", "norm"]),
            },
            outputs=["union"],
        )

    message = str(caught.value)
    assert "activation' feeds a slot expecting 'cache'" in message
    assert "cannot feed a slot expecting 'cache'" in message
    assert "not an activation" not in message


def test_cache_storage_law_owns_its_edge_kind():
    assert CacheEntry(
        node="kv", edge_kind="cache", kind="kv").edge_kind == "cache"
    assert CacheEntry(
        state="s", edge_kind="state", kind="recurrent_state",
        carrier="scan", shape=["d_model"]).edge_kind == "state"

    with pytest.raises(ValueError, match="that edge carries 'cache'"):
        CacheEntry(node="kv", edge_kind="state", kind="kv")
    with pytest.raises(ValueError, match="that edge carries 'state'"):
        CacheEntry(
            state="s", edge_kind="cache", kind="recurrent_state",
            carrier="scan", shape=["d_model"])
