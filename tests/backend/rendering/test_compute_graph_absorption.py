"""The compute graph's view absorption, on hand-built nodes.

`_absorb_view_ops` folds a single-consumer view into the kernel that
reads it, so the drawn graph shows one node where the framework launches
one. Doing that moves operands between nodes, and an operand carries two
answers that belong to the node reading it: the part it plays and the
slot it holds in that reader's declared signature
(`backend.operands`). This file pins who those answers belong to after
the move — the failures it guards are silent, since a wrong part or slot
still draws a graph.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend import operands
from backend.rendering._compute_graph import _absorb_view_ops
from backend.rendering._shapes import build_edges
from tests.stamped_nodes import declared_operands


def _node(nid: str, op: str, reads: dict, **kw) -> dict:
    return {"id": nid, "op": op, **reads, **kw}


def _read(host: dict, producer: str) -> dict:
    return next(op for op in operands.of(host)
                if op["producer"] == producer)


def _reads(host: dict, producer: str) -> list:
    return [op for op in operands.of(host)
            if op["producer"] == producer]


def test_the_tensor_a_view_re_indexes_takes_over_the_slot_it_fed():
    """`unpad` strips the padding rows from the tensor it reads and says
    which rows are real with a second, shape-only operand. Absorbed into the
    kernel that reads it, the tensor takes over the slot the view fed —
    the kernel reads it as its query whether or not the strip sits in
    between — and the mask plays no part in the kernel's signature."""
    siblings = [
        _node("rows", "input", {operands.KEY: []}),
        _node("valid", "input", {operands.KEY: []}),
        _node("keys", "input", {operands.KEY: []}),
        _node("strip", "unpad", declared_operands("unpad", ["rows", "valid"])),
        _node("kernel", "attention_score",
              declared_operands("attention_score", ["strip", "keys"]),
              hosts_views=True),
    ]
    kept = _absorb_view_ops(siblings)

    assert [n["id"] for n in kept] == ["rows", "valid", "keys", "kernel"]
    host = next(n for n in kept if n["id"] == "kernel")
    assert [n["id"] for n in host["children"]] == ["strip"]
    assert sorted(operands.producers(host)) == ["keys", "rows", "valid"]

    # The query the kernel declared at slot 0, now read directly.
    assert _read(host, "rows")["role"] == "q"
    assert _read(host, "rows")["position"] == 0
    # The shape operand is the view's own: metadata about that tensor, and
    # the kernel's signature has no slot for it.
    assert "role" not in _read(host, "valid")
    assert "position" not in _read(host, "valid")
    assert _read(host, "valid")["usage"] == "shape"
    assert "kind" not in _read(host, "valid")
    # And the operand the kernel kept stays at the slot it was DECLARED
    # at — not at its index in what survived the fold.
    assert _read(host, "keys")["role"] == "k"
    assert _read(host, "keys")["position"] == 1


def test_edge_labels_read_the_operand_not_its_declared_position():
    """A folded-away earlier operand leaves the list shorter while the
    survivors keep their declared positions. The edge label must read the
    role riding on the surviving operand itself; using `position` as a
    list index swaps the labels (and loses the last one)."""
    siblings = [
        _node("folded", "input", {operands.KEY: []}, tensor_out="[1]"),
        _node("q", "input", {operands.KEY: []}, tensor_out="[2]"),
        _node("k", "input", {operands.KEY: []}, tensor_out="[3]"),
        _node("kernel", "attention_score", {operands.KEY: [
            operands.make("folded", position=0),
            operands.make("q", role="q", position=1),
            operands.make("k", role="k", position=2),
        ]}),
    ]
    kernel = siblings[-1]
    assert operands.drop_producer(kernel, "folded")

    edges = build_edges(siblings)
    labels = [(edge["src"], edge["port_label"])
              for edge in edges if edge["dst"] == "kernel"]
    assert labels == [("q", "q"), ("k", "k")]


def test_a_view_that_says_which_is_which_is_what_passes_the_slot_on():
    """The rule reads the declaration, not the operand count: with the
    shape-only usage unsaid, nothing says which of the two is the
    tensor, so the slot passes to neither rather than to a guess."""
    undeclared = {operands.KEY: [operands.make("rows", position=0),
                                 operands.make("valid", position=1)]}
    siblings = [
        _node("rows", "input", {operands.KEY: []}),
        _node("valid", "input", {operands.KEY: []}),
        _node("strip", "unpad", undeclared),
        _node("kernel", "attention_score",
              declared_operands("attention_score", ["strip"]),
              hosts_views=True),
    ]
    host = next(n for n in _absorb_view_ops(siblings) if n["id"] == "kernel")
    for producer in ("rows", "valid"):
        assert "role" not in _read(host, producer), producer
        assert "position" not in _read(host, producer), producer


def test_a_view_only_component_hands_on_the_slot_when_it_reads_one_tensor():
    """A component is a view when every node inside it is
    (`view_only_components`); it declares no operand usages, so a
    single-operand one passes the slot on and a multi-operand one does
    not — the same rule, read off whatever the view declares."""
    siblings = [
        _node("x", "input", {operands.KEY: []}),
        _node("split", "head_split",
              {operands.KEY: [operands.make("x", position=0)]}),
        _node("kernel", "attention_score",
              declared_operands("attention_score", ["split"]),
              hosts_views=True),
    ]
    host = next(n for n in _absorb_view_ops(siblings) if n["id"] == "kernel")
    assert _read(host, "x")["role"] == "q"
    assert _read(host, "x")["position"] == 0


def test_a_slot_passes_through_a_chain_of_views():
    """A host may read a view of a view. The slot belongs to the host, so
    it has to arrive at the original producer after passing through every
    absorbed intermediate view — not vanish at the first internal edge."""
    siblings = [
        _node("x", "input", {operands.KEY: []}),
        _node("outer", "head_split",
              {operands.KEY: [operands.make("x", position=0)]}),
        _node("inner", "slice",
              {operands.KEY: [operands.make("outer", position=0)]}),
        _node("kernel", "attention_score",
              {operands.KEY: [operands.make("inner", role="q", position=0)]},
              hosts_views=True),
    ]
    host = next(n for n in _absorb_view_ops(siblings) if n["id"] == "kernel")
    assert [n["id"] for n in host["children"]] == ["outer", "inner"]
    assert _read(host, "x")["role"] == "q"
    assert _read(host, "x")["position"] == 0


def test_repeated_producers_stay_repeated_slots():
    """A node may read one producer in two declared slots. The operand list
    is the reader's signature, not an edge-drawing cache, so absorption
    must not collapse those two operands into one."""
    siblings = [
        _node("x", "input", {operands.KEY: []}),
        _node("y", "input", {operands.KEY: []}),
        _node("split", "head_split",
              {operands.KEY: [operands.make("y", position=0)]}),
        _node("kernel", "kernel",
              {operands.KEY: [
                  operands.make("split", role="v", position=2),
                  operands.make("x", role="q", position=0),
                  operands.make("x", role="k", position=1),
              ]}, hosts_views=True),
    ]
    host = next(n for n in _absorb_view_ops(siblings) if n["id"] == "kernel")
    assert [(op["role"], op["position"]) for op in _reads(host, "x")] == [
        ("q", 0), ("k", 1)]
    assert _read(host, "y")["role"] == "v"
    assert _read(host, "y")["position"] == 2


def test_two_view_paths_to_one_producer_keep_one_operand_per_host_slot():
    """Two views may re-index the same tensor and feed two different host
    slots. Each path owns its host slot; the shared producer is not a
    license to stamp both slots on both paths (a Cartesian rewrite)."""
    siblings = [
        _node("x", "input", {operands.KEY: []}),
        _node("v1", "head_split",
              {operands.KEY: [operands.make("x", position=0)]}),
        _node("v2", "slice",
              {operands.KEY: [operands.make("x", position=0)]}),
        _node("kernel", "kernel",
              {operands.KEY: [
                  operands.make("v1", role="q", position=0),
                  operands.make("v2", role="k", position=1),
              ]}, hosts_views=True),
    ]
    host = next(n for n in _absorb_view_ops(siblings) if n["id"] == "kernel")
    assert operands.producers(host) == ["x", "x"]
    assert [(op["role"], op["position"]) for op in _reads(host, "x")] == [
        ("q", 0), ("k", 1)]


def test_the_host_slot_keeps_its_kind_and_usage():
    """The slot the host declares is the host's answer, even when the
    producer it now reads used to answer to the view. Its edge kind and
    usage travel with the role and position, not with the view's operand."""
    siblings = [
        _node("x", "input", {operands.KEY: []}),
        _node("split", "head_split",
              {operands.KEY: [operands.make("x", position=0)]}),
        _node("kernel", "kernel",
              {operands.KEY: [operands.make(
                  "split", role="q", position=0,
                  kind="mask", usage="shape")]}, hosts_views=True),
    ]
    host = next(n for n in _absorb_view_ops(siblings) if n["id"] == "kernel")
    operand = _read(host, "x")
    assert (operand["role"], operand["position"]) == ("q", 0)
    assert operand["kind"] == "mask"
    assert operand["usage"] == "shape"
