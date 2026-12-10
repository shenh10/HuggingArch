"""A score's selection operand is read by the axes its OP DECLARES.

The score declares the selection's labels next to its query's, so the batch
and query axes are wherever the declaration names the query's own `B` and
`s_query`, and an axis left over is a per-head selection that must be one per
KV head (MiniMax-M3 MSA). A rank-4 selection over the QUERY heads is refused
rather than laid out as if it were per KV head.

Every shape here comes from a real walk. The version of this file that these
cases replace built its own query with a literal `("s_query", 128)` and its
own selection with the same literal, so it agreed with the implementation by
construction and could not go red when the two stopped agreeing about which
axis is the query's: in the walks below that axis is `n_verify`, not
`s_query`, and the Hy4 draft that motivated this reads a selection built over
a different stack's rows.

The accepted shapes are walked end to end by
`tests/backend/arch/eval/test_indexer_fusion.py`.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.arch.eval.dim import Dim, value_of
from backend.arch.layout.attention import (AttentionForm, _selection_axes,
                                           _under_selection)
from backend.arch.layout.edge import EdgeState
from backend.arch.layout.layout import Replicated
from backend.arch.ops import OP_REGISTRY
from tests.snapshots import resolve_snapshot

#: One model per selection rank: DeepSeek-V3.2's DSA picks one index row per
#: query (`[B, s_query, k]`), Step-5's region-sparse attention one per KV head
#: (`[B, n_kv_heads, s_query, k]`).
PER_QUERY = "deepseek-ai__DeepSeek-V3.2"
PER_KV_HEAD = "stepfun-ai__Step-5-Preview"


def _walked_score(snapshot):
    """`(node, operand_shapes)` at the first score node of `snapshot` that
    wires a selection, as the walk resolved it."""
    from backend.arch.eval.program import Program
    from backend.arch.eval.transforms import Deployment

    analysis = Deployment(Program.of(resolve_snapshot(snapshot))).at(
        batch=1).during("decode").analyze()
    scores = [node for node in analysis.program.nodes()
              if node.op in ("dsa_attention_score", "attention_score")
              and len(tuple(node.inputs_obj or ())) == 3]
    assert scores, f"{snapshot}: no score node wires a selection"
    node = scores[0]
    return node, tuple(tuple(one) for one in analysis.shapes.values[node.uid].ins)


def _rule(op=None):
    """The rule surface `_under_selection` uses: the op declaration the walk
    hands it, the attention form, and `align`, which records a constraint
    this test is not about."""
    return SimpleNamespace(
        declaration=lambda node: OP_REGISTRY[op or node.op],
        attention=SimpleNamespace(form=AttentionForm.CACHE_SHARD),
        align=lambda *_args: None)


def _whole(rank):
    return (Replicated({0}),) * rank


def _fold(node, shapes, op=None):
    """Fold a selection in, with every operand whole on one rank — the
    placement question is elsewhere; these cases are about which axis is
    which."""
    mask = EdgeState(_whole(len(shapes[2])), None, None)
    scores = EdgeState(_whole(4), None, None)
    requirements = [EdgeState(_whole(len(one)), None, None) for one in shapes[:2]]
    return _under_selection(_rule(op), node, mask, shapes, requirements, scores)


def _with(shape, axis, extent):
    """`shape` with one axis' extent replaced, its symbol kept — the dim is
    still spelled the same, which is the whole point."""
    one = shape[axis]
    return (*shape[:axis], Dim(one.expr, extent), *shape[axis + 1:])


def test_the_declared_axes_are_the_ones_the_walk_agrees_with():
    """The positions the declaration gives are the positions whose extents
    the walk already made equal to the query's — checked against the walk,
    not against a shape written here."""
    for snapshot, expected in ((PER_QUERY, (0, 1, [])),
                               (PER_KV_HEAD, (0, 2, [1]))):
        node, shapes = _walked_score(snapshot)
        batch_axis, query_axis, head_axes = _selection_axes(
            _rule(), node, 4, tuple(len(one) for one in shapes))
        assert (batch_axis, query_axis, head_axes) == expected, snapshot
        assert value_of(shapes[2][batch_axis]) == value_of(shapes[0][0])
        assert value_of(shapes[2][query_axis]) == value_of(shapes[0][2])
        for axis in head_axes:
            assert value_of(shapes[2][axis]) == value_of(shapes[1][1])


def test_a_selection_on_other_query_rows_is_refused():
    """Hy4's defect: the index buffer is built over one stack's rows and read
    by a block whose queries are its own. Both counts are named."""
    node, shapes = _walked_score(PER_QUERY)
    rows = value_of(shapes[0][2])
    other = tuple(_with(shapes[2], 1, rows + 6) if i == 2 else one
                  for i, one in enumerate(shapes))
    with pytest.raises(ValueError, match="one index row per query"):
        _fold(node, other)
    try:
        _fold(node, other)
    except ValueError as exc:
        assert str(rows + 6) in str(exc) and str(rows) in str(exc)


def test_a_selection_spelled_another_way_is_accepted():
    """The other half: an index list whose query axis carries a different
    SYMBOL but the query's own row count is the same index. Name equality
    refused this as "the selection must carry the query's s_query axis
    exactly once, found 0"."""
    import sympy as sp

    node, shapes = _walked_score(PER_QUERY)
    renamed = shapes[2]
    renamed = (*renamed[:1],
               Dim(sp.Symbol("s_elsewhere"), value_of(shapes[0][2])),
               *renamed[2:])
    folded = _fold(node, (shapes[0], shapes[1], renamed))
    assert len(folded) == 3, "the selection is required alongside Q and K"


def test_a_selection_over_query_heads_is_refused():
    node, shapes = _walked_score(PER_KV_HEAD)
    query_heads = value_of(shapes[0][1])
    assert query_heads != value_of(shapes[1][1]), "model is not GQA"
    over_query_heads = _with(shapes[2], 1, query_heads)
    with pytest.raises(ValueError, match="one per KV head"):
        _fold(node, (shapes[0], shapes[1], over_query_heads))


def test_a_score_that_declares_no_selection_refuses_rather_than_guesses():
    """`swa_attention_score` takes Q and K and nothing else. Wired with a
    third operand it has no axes to read, and inventing them is what this
    replaces."""
    from backend.arch.eval.refusal import SpecRefusal

    node, shapes = _walked_score(PER_QUERY)
    with pytest.raises(SpecRefusal, match="declares no shape for it"):
        _fold(node, shapes, op="swa_attention_score")
