"""An indexer's score is not divided by `√d_head` twice (`_score_scaling`).

Qwen QSA's lightning indexer scores a plain matmul (`modeling_qwen4_moe.py:
1356-1357`) and divides once after the ReLU and head sum — sglang's prefill
runs that one pass in fp32 (`qsa/mqa.py:322`), which
`test_key_reads_billed_width` pins as a billed fp32 `scale_const`. Written on
`attention_score` (whose formula carries the division) and followed by that
`scale_const`, the spec divided twice; FLOPs, bytes, shapes and KV reads are
identical either way, so only the declarations and the chain can say.

The gate is falsified by rewriting the walked QSA score back to the scaled op
— the exact defect — and by a scaled score whose chain is clean.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.arch.eval.program import Program
from backend.arch.eval.transforms import Deployment
from backend.arch.ops import OP_REGISTRY
from backend.arch.validate import _score_scaling as gate
from tests.snapshots import resolve_snapshot, shared_loader

QSA = "Qwen/Qwen3.8-Flash-Next"


@pytest.fixture(scope="module")
def analysis():
    return Deployment(Program.of(
        resolve_snapshot(QSA, shared_loader()))).at(
            batch=1, input_tokens=64).analyze()


def _node(uid, op, *sources, formula=None, dims_raw=None):
    return SimpleNamespace(
        uid=uid, op=op, local_formula=formula, inputs_obj=tuple(
            SimpleNamespace(src=source) for source in sources),
        children=(), display_path=str(uid), dims_raw=dict(dims_raw or {}),
        declaration=(SimpleNamespace(implicit_score_scale=True)
                     if op in OP_REGISTRY
                     and OP_REGISTRY[op].implicit_score_scale else None))


def _consumers_of(*nodes):
    return gate._consumers(SimpleNamespace(program=SimpleNamespace(
        nodes=lambda: iter(nodes))))


def _index_score(analysis):
    return next(n for n in analysis.program.nodes()
                if (n.name or "").split(".")[-1] == "index_score"
                and "qsa_attention" in n.display_path)


def _analysis_of(*nodes):
    return SimpleNamespace(program=SimpleNamespace(nodes=lambda: iter(nodes)))


def test_only_the_three_attention_scores_carry_the_implicit_scale():
    scaled = {name for name, spec in OP_REGISTRY.items()
              if spec.implicit_score_scale}
    assert scaled == {"attention_score", "dsa_attention_score",
                      "swa_attention_score"}
    assert OP_REGISTRY["attention_score_unscaled"].implicit_score_scale is False


def test_the_unscaled_score_is_the_scaled_one_minus_the_constant():
    """FLOPs, bytes, shapes and the optional selection are the same op's:
    the two differ in the formula alone."""
    scaled = OP_REGISTRY["attention_score"]
    unscaled = OP_REGISTRY["attention_score_unscaled"]
    for field in ("flops_fn", "params_fn", "shape_in", "alt_shape_in",
                  "shape_out", "shape_kind", "couples_on", "input_roles",
                  "attention_kernel", "kv_positions_per_query_fn"):
        assert getattr(unscaled, field) == getattr(scaled, field), field
    assert unscaled.label == "Q @ K^T (unscaled)"
    assert unscaled.formula == "A = Q · Kᵀ"
    assert "/ sqrt(d_head)" in scaled.formula


def test_qsa_divides_once_after_the_relu_and_head_sum(analysis):
    errors, warnings = gate.run_score_scaling_check(analysis)
    assert errors == []
    assert warnings == []
    assert _index_score(analysis).op == "attention_score_unscaled"
    # ...and the one division the source applies is the chain's own node.
    reduce = next(n for n in analysis.program.nodes()
                  if (n.name or "").split(".")[-1] == "index_reduce"
                  and "qsa_attention" in n.display_path)
    assert reduce.op == "scale_const"
    assert "sqrt(d_indexer_head)" in reduce.local_formula


def test_a_scaled_score_that_divides_again_on_its_chain_is_refused(analysis):
    """The defect: the same QSA indexer, its matmul written on the scaled op
    beside the source's `scale_const`."""
    score = _index_score(analysis)
    original = (score.op, score.declaration)
    score.op = "attention_score"
    score.declaration = OP_REGISTRY["attention_score"]
    try:
        errors, _warnings = gate.run_score_scaling_check(analysis)
    finally:
        score.op, score.declaration = original
    double = [f for f in errors if f.kind == gate.DOUBLE]
    assert double
    assert all("index_score" in (f.node or "") for f in double)
    assert all("attention_score_unscaled" in f.detail for f in double)


def test_a_scaled_score_whose_chain_is_clean_states_nothing(analysis):
    """The main attention's `qk_score` carries the implicit scale and feeds a
    softmax: that is where the division belongs, and the gate says nothing."""
    qk = next(n for n in analysis.program.nodes()
              if (n.name or "").split(".")[-1] == "qk_score"
              and "qsa_attention" in n.display_path)
    assert qk.op == "dsa_attention_score"
    errors, warnings = gate.run_score_scaling_check(analysis)
    assert not [f for f in errors + warnings if "qk_score" in (f.node or "")]


def test_a_softcap_after_the_scale_is_not_a_second_division():
    """`scale_const` into `tanh` is a cap on the score, not a repeat of the
    matmul's own division."""
    score = _node(1, "attention_score")
    scale = _node(2, "scale_const", score)
    cap = _node(3, "tanh", scale)
    topk = _node(4, "topk", cap)
    consumers = _consumers_of(score, scale, cap, topk)
    assert gate._reaches_selection(score, consumers) == (True, False)


def test_a_scale_directly_on_the_chain_is_the_repeat():
    score = _node(1, "attention_score")
    scale = _node(2, "scale_const", score)
    topk = _node(3, "topk", scale)
    consumers = _consumers_of(score, scale, topk)
    assert gate._reaches_selection(score, consumers) == (True, True)


def test_a_scaled_path_beside_an_unscaled_one_is_still_the_repeat():
    """D1 asks per path: reaching the selection unscaled on one branch does
    not answer for the sibling that carries a `scale_const`."""
    score = _node(1, "attention_score")
    scale = _node(2, "scale_const", score)
    relu = _node(3, "relu", score)
    unscaled = _node(4, "topk", relu)
    scaled = _node(5, "topk", scale)
    consumers = _consumers_of(score, scale, relu, unscaled, scaled)
    assert gate._reaches_selection(score, consumers) == (True, True)


def test_a_chain_that_never_reaches_a_selection_is_not_an_indexer():
    score = _node(1, "attention_score")
    relu = _node(2, "relu", score)
    add = _node(3, "add", relu)
    consumers = _consumers_of(score, relu, add)
    assert gate._reaches_selection(score, consumers) == (False, False)


def test_a_weighted_indexer_repeating_the_head_scale_is_an_audit_warning():
    """D2: the weights branch states `d_indexer_head^-0.5` while the score
    carries the same division — a warning, not a gate."""
    score = _node(1, "attention_score")
    relu = _node(2, "relu", score)
    weights = _node(3, "scale_const", _node(5, "linear"),
                    formula="w = weights_proj · d_indexer_head^-0.5")
    weighted = _node(4, "mul", relu, weights)
    reduced = _node(6, "sum_reduce", weighted)
    topk = _node(7, "topk", reduced)
    assert gate._weighted_repeat(score, _consumers_of(
        score, relu, weights, weighted, reduced, topk),
        "d_indexer_head") is True


def test_the_weights_audit_stops_at_a_weight_node():
    """D2 walks back through the indexer's own chain alone: a `linear` owns a
    weight, and what lies before it belongs to an earlier call."""
    earlier = _node(1, "scale_const",
                    formula="y = x / sqrt(d_indexer_head)")
    linear = _node(2, "linear", earlier)
    assert gate._branch_states_the_scale(linear, "d_indexer_head") is False
    assert gate._branch_states_the_scale(earlier, "d_indexer_head") is True


def test_a_weights_projection_does_not_reach_back_into_an_earlier_layer():
    score = _node(1, "attention_score",
                  dims_raw={"d_head": "d_indexer_head"})
    relu = _node(2, "relu", score)
    earlier = _node(3, "scale_const",
                    formula="y = x / sqrt(d_indexer_head)")
    linear = _node(4, "linear", earlier)
    weighted = _node(5, "mul", relu, linear)
    reduced = _node(6, "sum_reduce", weighted)
    topk = _node(7, "topk", reduced)
    assert gate._weighted_repeat(score, _consumers_of(
        score, relu, earlier, linear, weighted, reduced, topk),
        "d_indexer_head") is False


def test_the_weights_audit_reads_the_score_dims_own_head_name():
    """The head-dim name is the score's `d_head` declaration, not a name this
    module picked, and both `^-0.5` and `sqrt(...)` state the scale."""
    def warnings(head_dim, formula):
        score = _node(1, "attention_score", dims_raw={"d_head": head_dim})
        relu = _node(2, "relu", score)
        weights = _node(3, "scale_const", _node(4, "linear"), formula=formula)
        weighted = _node(5, "mul", relu, weights)
        reduced = _node(6, "sum_reduce", weighted)
        topk = _node(7, "topk", reduced)
        return gate.run_score_scaling_check(
            _analysis_of(score, relu, weights, weighted, reduced, topk))[1]

    negative_half = warnings("d_foo", "w = w * d_foo^-0.5")
    assert negative_half and "d_foo^-0.5" in negative_half[0].detail
    assert warnings("d_foo", "w = w / sqrt(d_foo)")
    # A formula naming the habitual variable is not the score's own name.
    assert not warnings("d_other", "w = w * d_indexer_head^-0.5")
    # A score that declares no `d_head` states nothing to read.
    assert not warnings("", "w = w * d_indexer_head^-0.5")
