"""A pending MAX, on a synthetic TP block.

`max_reduce` is `sum_reduce`'s dual, and `max` is one of the payload
vocabulary's single-value reducers: shard-local maxima merge into the true
maximum by one more maximum, over the same bytes as a sum. So a reduction
along a cut axis leaves a Partial(max) that finalizes as one all_reduce
whose operator is `max`, not `sum`.

MSA2's own frame is rank 4 — the index-head axis of a
[B, n_indexer_heads, s_query, n_blocks] score, dropped with `axis: 1`,
where DSv4's CSA sums the same axis (`csa2_index_score`). The axis drop is
rank-polymorphic, and the rank rule and dim map are checked directly here;
the collective is exercised on a rank-3 block, where a column-parallel
width makes the reduced axis the cut one.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.program import Program
from backend.arch.eval.transforms import Deployment
from backend.arch.eval.transition import RedistributeSite
from backend.arch.layout.value import PAYLOAD_SCHEMAS, PLAIN_VALUE_REDUCERS
from backend.inference.parallel_config import ParallelConfig

#: TP2 cuts d_ffn into two 64-wide shards, so the axis the reduction drops
#: is exactly the cut one and the reduction owes a debt.
TP = 2
COL = "{ world: dense_ffn, parts: d_ffn, fit: exact }"
REP = "{ replicated: true }"

BODY = """\
      wide:  {{ op: linear, in: x, dims: {{ in: d_model, out: d_ffn }}, weight_axes: [{col}, {rep}] }}
      r:     {{ op: {op}, in: wide, dims: {{ in: d_ffn }} }}
      bc:    {{ op: broadcast, in: r, axis: -1, dims: {{ width: "1" }} }}
      back:  {{ op: linear, in: bc, dims: {{ in: "1", out: d_model }}, weight_axes: [{rep}, {rep}] }}
      o:     {{ op: add, in: [x, back], dim: d_model }}
"""

SPEC = """\
match: {{ model_type: [{name}], model_id: [{name}] }}
dims:
  d_model: config.hidden_size
  d_ffn: config.intermediate_size
  n_layers: "1"
blocks:
  blk:
    input_kinds: [activation]
    graph:
{body}    outputs: [o]
model_inputs:
  input_ids: {{ kind: tokens }}
model:
  - {{ name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: {{ n_vocab: d_model, d_model: d_model }},
      weight_axes: [{rep}, {rep}] }}
  - {{ name: layers, repeat: n_layers, streams: {{hidden: {{ edge_kind: activation, carries: true }} }}, template: blk, inputs: [embed] }}
  - {{ name: head, op: linear, boundary_role: output_head,
      dims: {{ in: d_model, out: d_model }}, inputs: [layers],
      weight_axes: [{rep}, {rep}] }}
"""

CONFIG = {"torch_dtype": "bfloat16", "hidden_size": 64,
          "intermediate_size": 128}


def _resolved(op: str):
    from backend.arch.loader import SpecLoader
    name = f"maxred_{op}"
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        for sub in ("components/library", "components/adapters",
                    "components/drafts", "models"):
            (base / sub).mkdir(parents=True)
        (base / "models" / f"{name}.yaml").write_text(SPEC.format(
            name=name, rep=REP,
            body=BODY.format(op=op, col=COL, rep=REP, tp=TP)))
        return SpecLoader(base_dir=str(base)).match(
            {"model_type": name, **CONFIG}, model_id=name)


def _analysis(op: str):
    program = Program.of(_resolved(op))
    config = ParallelConfig(tp_attention=TP, tp_dense_ffn=TP)
    return Deployment(program, config=config).at(
        batch=1, input_tokens=16).analyze()


def _reductions(analysis):
    """`(consumer name, collective)` of every reduction on a serving edge
    inside the block."""
    program = analysis.program
    out = []
    for edge in analysis.redistributes:
        if edge.site != RedistributeSite.EDGE:
            continue
        name = program.by_uid(edge.node).name
        if name in ("embed", "head"):
            continue
        out.extend((name, op) for _world, op in edge.collectives
                   if op in ("all_reduce", "reduce_scatter"))
    return sorted(out)


def test_max_is_a_registered_single_value_reducer():
    """The gate and the payload vocabulary agree, and max's payload is the
    output buffer — the same one sum moves, which is why it costs the
    same."""
    assert "max" in PLAIN_VALUE_REDUCERS
    assert PAYLOAD_SCHEMAS["max"] == PAYLOAD_SCHEMAS["sum"] == ("value",)


# max first: conftest marks every later case `regression` and the
# default run sees only the first, so the max case must be the one
# that fails if the lowering regresses.
@pytest.mark.parametrize("op", ["max_reduce", "sum_reduce"])
def test_a_reduction_over_a_cut_axis_leaves_its_own_statistic_pending(op):
    """Both reductions carry a debt out of the contraction, and it is the
    reduction's own statistic that is pending — `contract()` used to leave
    a sum whatever the axis_use said."""
    analysis = _analysis(op)
    r = next(n for n in analysis.program.nodes() if n.name == "r")
    state = analysis.states[r.uid]
    assert state.carries_partial()
    assert state.value.reducer == ("max" if op == "max_reduce" else "sum")


# max first: conftest marks every later case `regression` and the
# default run sees only the first, so the max case must be the one
# that fails if the rank rule regresses.
@pytest.mark.parametrize("op", ["max_reduce", "sum_reduce"])
def test_the_named_axis_drops_at_rank_four(op):
    """MSA2 reduces axis 1 of a rank-4 score. Both reductions answer the
    rank rule and the dim map the same way, which is why neither declares
    a rank-4 `alt_shape_in`: an alt frame would promise a rank-4 output
    the canonical `shape_out` does not describe."""
    from types import SimpleNamespace

    from backend.arch.axis_propagation import dim_map, rank_out

    # Forward mode: no resolved `out_shape` on the node yet, so the
    # ranks come from the walk and the rule answers off `axis`.
    node = SimpleNamespace(axis=1, op=op, out_shape=None,
                           in_shapes=None)
    assert rank_out(op, node, (4,)) == 3
    sources = dim_map(op, node, in_ranks=(4,))
    # Every surviving axis is a 1:1 copy of an input axis, and axis 1 is
    # the one that is gone.
    assert [(d.kind, d.refs) for d in sources] == [
        ("from", ((0, 0),)), ("from", ((0, 2),)), ("from", ((0, 3),))]


# max first: conftest marks every later case `regression` and the
# default run sees only the first, so the max case must be the one
# that fails if the lowering regresses.
@pytest.mark.parametrize("op", ["max_reduce", "sum_reduce"])
def test_the_pending_value_finalizes_as_one_all_reduce(op):
    """A max finalizes through the same single reducing collective a sum
    does. Before `finalize_value` learned the plain-value reducers this
    raised `no lowering for reducer 'max'`."""
    # The broadcast is the first consumer needing a complete value, so the
    # debt the reduction left settles there — the same place for both.
    assert _reductions(_analysis(op)) == [("bc", "all_reduce")]


@pytest.mark.parametrize("op,expected", [("max_reduce", "max"),
                                         ("sum_reduce", "sum")])
def test_the_exported_comm_row_names_the_reduction_operator(op, expected):
    """`comm_op` says all_reduce for both; only `comm_reducer` says which
    kernel. Carried from the Partial through the event, comm_meta and the
    per-op row, so a consumer of the analysis can tell them apart."""
    from backend.inference.pipeline import analyze
    result = analyze(
        resolved_spec=_resolved(op),
        parallel=ParallelConfig(tp_attention=TP, tp_dense_ffn=TP),
        batch_size=1, avg_input_tokens=16, avg_output_tokens=0,
        phase="prefill", breakdown=False, gpu=None)
    reducers = {row.get("comm_reducer") for row in result.per_op_timing
                if row.get("comm_op") == "all_reduce"
                and int(row.get("comm_world", 1) or 1) > 1}
    assert expected in reducers, reducers


def test_max_reduce_is_benchable():
    """A signature alone does not make an op measurable: the driver needs
    canonical inputs and an eager floor, as `sum_reduce` has."""
    import backend.inference.op_signatures_catalog  # noqa: F401
    import kernel_bench.providers.norm_act  # noqa: F401
    from backend.inference.op_signatures import get_signature
    from kernel_bench.providers import all_providers
    from kernel_bench.refs import get_ref

    assert get_signature("max_reduce") is not None
    assert get_ref("max_reduce") is not None
    assert [p for p in all_providers() if p.signature == "max_reduce"]


# max first: the sum case is the one that already worked.
@pytest.mark.parametrize("reducer", ["max", "sum"])
def test_a_row_cut_finalize_is_recognised_as_a_reduce_scatter(reducer):
    """`reduce_scatter(max)` leaves the same cut `reduce_scatter(sum)` does
    — each member of the group keeps the shard whose elements it reduced —
    so the geometry recogniser admits every single-value reducer. Reverting
    `lower.reduce_scatter` to sum-only must fail here."""
    from backend.arch.layout import lower
    from backend.arch.layout.edge import EdgeState
    from backend.arch.layout.groups import ProcessGroupFamily
    from backend.arch.layout.propagation import LayoutPropagation
    from backend.arch.layout.layout import Replicated, sharded
    from backend.arch.layout.value import Partial

    group = ProcessGroupFamily(id="tp", groups=(tuple(range(TP)),))
    # The cut a reduce_scatter over this group leaves — which is exactly
    # what the recogniser compares the required layout against.
    whole = Replicated(scope=group.ranks())
    arrived = EdgeState((whole, whole),
                        Partial(reducer=reducer, group=group))
    required = EdgeState((whole, sharded(group)), None)

    # The rule a layout law is asked of is the one the walk builds: a
    # stand-in answering the one call this law happens to make states the
    # contract a second time, and the owner cells it would hand back are
    # the very thing under test.
    rule = LayoutPropagation(parallel=None, phase="prefill", families={},
                             universe=group.ranks(), weights={}, env={})
    assert lower.reduce_scatter(rule, arrived, required) \
        == (("tp", "reduce_scatter"),)


def test_max_reduce_declares_no_alternate_rank_frame():
    """The axis drop is rank-polymorphic and `shape_out` is the canonical
    rank, so an `alt_shape_in` for the per-head frame would promise a
    rank-4 output that declaration does not describe. Pinned against the
    declaration, not inferred from a walk: re-adding the alt frame has to
    fail somewhere, and the rank rule happily answers either way."""
    from backend.arch.ops import OP_REGISTRY

    assert not OP_REGISTRY["max_reduce"].alt_shape_in
    # The dual it mirrors says the same, which is why this is the rule and
    # not an exception for the new op.
    assert not OP_REGISTRY["sum_reduce"].alt_shape_in
