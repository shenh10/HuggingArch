"""Stream schedule ordering and synthetic stream-reference closure."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.loader import ResolvedSpec
from backend.arch.loop_schedule import ExecutionSchedule
from backend.arch.schema import (
    ArchSpec,
    BlockAssignment,
    BlockGraph,
    GraphNode,
    ModelLayer,
    StreamSpec,
)
from backend.arch.spec_tree import iter_tree

from .helpers import EDGE_KINDS


LOOP_CASES = [
    (5, 1, 3, 2, False),
    (6, 2, 3, 3, True),
    (4, 0, 2, 2, True),
]


@pytest.mark.parametrize(
    ("stored_layers", "first", "last", "passes", "gated"),
    LOOP_CASES,
)
def test_looped_execution_order_is_the_declared_schedule(
    stored_layers: int,
    first: int,
    last: int,
    passes: int,
    gated: bool,
):
    schedule = ExecutionSchedule.looped(
        stored_layers, first, last, passes, gated, "property loop")

    expected: list[tuple[int, int, str]] = [
        (layer, 1, "layer") for layer in range(first)
    ]
    for pass_ in range(1, passes + 1):
        expected.extend(
            (layer, pass_, "layer")
            for layer in range(first, last + 1)
        )
        if gated:
            expected.append((pass_ - 1, pass_, "gate"))
    expected.extend(
        (layer, 1, "layer") for layer in range(last + 1, stored_layers)
    )

    actual = [
        (execution.stored, execution.pass_, execution.part)
        for execution in schedule.executions
    ]
    assert actual == expected
    assert schedule.layer_ordinals() == tuple(
        ordinal for ordinal, execution in enumerate(schedule.executions)
        if execution.part == "layer"
    )
    assert schedule.gate_ordinals() == tuple(
        ordinal for ordinal, execution in enumerate(schedule.executions)
        if execution.part == "gate"
    )


@pytest.mark.parametrize(
    ("stored_layers", "first", "last", "passes", "gated"),
    LOOP_CASES,
)
def test_latest_before_selects_the_last_earlier_execution(
    stored_layers: int,
    first: int,
    last: int,
    passes: int,
    gated: bool,
):
    schedule = ExecutionSchedule.looped(
        stored_layers, first, last, passes, gated, "property loop")

    for reader in schedule.layer_ordinals():
        for source in range(stored_layers):
            earlier = [
                ordinal for ordinal in schedule.ordinals_of(source)
                if ordinal < reader
            ]
            assert schedule.latest_before(source, reader) == (
                earlier[-1] if earlier else None)


@pytest.mark.parametrize("stored_layers", [1, 2, 5])
def test_an_unlooped_stack_runs_each_stored_layer_once(stored_layers: int):
    schedule = ExecutionSchedule.unlooped(stored_layers)

    assert [(execution.stored, execution.pass_, execution.part)
            for execution in schedule.executions] == [
        (layer, 1, "layer") for layer in range(stored_layers)
    ]


def _stream_tree(edge_kind: str, model_edge_kind: str):
    writer = BlockGraph(
        stream_out={"s": "write"},
        stream_out_kinds={"s": edge_kind},
        graph={"write": GraphNode(op="identity", inputs=["x"])},
        outputs=["write"],
    )
    reader = BlockGraph(
        reads=["s"],
        read_kinds={"s": edge_kind},
        graph={"read": GraphNode(op="identity", inputs=["s"])},
        outputs=["read"],
    )
    spec = ArchSpec(
        name="property-stream",
        model_inputs={"ids": {"kind": "tokens"}},
        dims={"d_model": "8"},
        model=[
            ModelLayer(
                name="embed",
                op="embedding",
                inputs=["ids"],
                boundary_role="input_embedding",
                dims={"n_vocab": "d_model", "d_model": "d_model"},
            ),
            ModelLayer(
                name="stack",
                inputs=["embed"],
                repeat="3",
                assignments=[
                    BlockAssignment(template="writer", layers=["0"]),
                    BlockAssignment(
                        template="reader",
                        layers=["1", "2"],
                        reads_from={"s": "0"},
                    ),
                ],
                streams={
                    "hidden": StreamSpec(edge_kind="activation", carries=True),
                    "s": StreamSpec(edge_kind=model_edge_kind),
                },
            ),
            ModelLayer(
                name="head",
                op="linear",
                inputs=["stack"],
                boundary_role="output_head",
                dims={"in": "d_model", "out": "d_model"},
            ),
        ],
        blocks={"writer": writer, "reader": reader},
    )
    resolved = ResolvedSpec(
        spec, {"d_model": 8, "n_vocab": 8, "n_layers": 3}, {}, {}
    )
    return iter_tree(resolved)


@pytest.mark.parametrize("kind", EDGE_KINDS)
def test_every_stream_read_closes_to_an_earlier_write(kind: str):
    tree = _stream_tree(kind, kind)
    stack = next(
        meta.iteration_owner for meta, _roots in tree.blocks
        if meta.template_name == "reader"
    )

    assert tree.stream_reads == {
        (stack, layer, "s"): (stack, 0) for layer in (1, 2)
    }
    assert set(tree.stream_writes) == {(stack, 0, "s")}
    for (_stack, reader_layer, stream), source in tree.stream_reads.items():
        assert (*source, stream) in tree.stream_writes
        assert source[1] < reader_layer
    assert set(tree.stream_read_forms.values()) == {"0"}


@pytest.mark.parametrize("kind", EDGE_KINDS)
def test_model_and_component_stream_kinds_must_agree(kind: str):
    wrong = "mask" if kind != "mask" else "state"

    with pytest.raises(ValueError, match="stream 's' declares edge kind"):
        _stream_tree(kind, wrong)
