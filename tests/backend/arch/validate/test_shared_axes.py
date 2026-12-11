"""Every axis an op's signature says two of its inputs SHARE has one extent
on both — read from the op's declared signature, for every op whose template
is exact. Sharing a label is the signature's statement that the two axes are
the same index, so the rule holds whether or not the output drops it, and one
finding kind names it: the repair is the same either way."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.schema.custom_ops import CustomOpSpec
from backend.arch.validate._shapes import (
    _check_shared_axes,
    _run_shape_consistency_check,
    run_dim_map_consistency_check,
)


def _node(op, out):
    return SimpleNamespace(op=op, name="n", ir_node=None, axes=None, axis=None,
                           shape_out=out)


def test_a_dsa_key_of_another_head_width_is_refused():
    score = _node("dsa_attention_score", [1, 128, 8, 4096])
    assert _check_shared_axes(score, [[1, 128, 8, 192], [1, 1, 4096, 192]]) == []
    (finding,) = _check_shared_axes(score, [[1, 128, 8, 192], [1, 1, 4096, 199]])
    assert finding.kind == "axis_extent_mismatch"
    assert "d_head" in finding.detail


def test_probabilities_and_values_agree_on_the_key_axis():
    apply = _node("attention_apply", [1, 128, 8, 128])
    (finding,) = _check_shared_axes(apply, [[1, 128, 8, 4096], [1, 128, 4000, 128]])
    assert "s_kv" in finding.detail


def test_a_window_attends_a_different_length_than_it_reads():
    """`swa_attention_apply` gives the window and the keys different labels:
    a window of 128 over 4096 cached keys is not a mismatch."""
    apply = _node("swa_attention_apply", [1, 64, 8, 128])
    assert _check_shared_axes(apply, [[1, 64, 8, 128], [1, 8, 4096, 128]]) == []


def test_a_selection_on_other_query_rows_than_the_score_is_refused():
    """The axis the score and its selection SHARE is in the output, so the
    old reading — labels the output drops — never asked about it. Hy4's draft
    index builder handed a 7-query block a selection with one row; nothing
    between the spec and the layout walk had an opinion."""
    score = _node("dsa_attention_score", [1, 64, 7, 2048])
    whole = [[1, 64, 7, 576], [1, 1, 2048, 576], [1, 7, 2048]]
    assert _check_shared_axes(score, whole) == []
    (finding,) = _check_shared_axes(
        score, [[1, 64, 7, 576], [1, 1, 2048, 576], [1, 1, 2048]])
    assert "s_query" in finding.detail
    assert "input0[2]=7" in finding.detail and "input2[1]=1" in finding.detail


def test_a_per_kv_head_selection_is_read_at_its_own_rank():
    """Step-5's region-sparse score takes `[B, n_kv_heads, s_query, k]`. Read
    against the per-query template its head axis would be compared with the
    query rows — 4 against 1 — which is the false refusal that made the rank
    half of the signature choice necessary."""
    score = _node("dsa_attention_score", [1, 64, 1, 1])
    assert _check_shared_axes(
        score, [[1, 64, 1, 192], [1, 4, 1, 192], [1, 4, 1, 16]]) == []
    (finding,) = _check_shared_axes(
        score, [[1, 64, 1, 192], [1, 4, 1, 192], [1, 8, 1, 16]])
    assert "n_kv_heads" in finding.detail


def _resolved_with_custom_ops(custom_ops):
    class _Scope:
        def __init__(self, ops):
            self._ops = ops

        def custom_op(self, op_name):
            return self._ops.get(op_name)

    return _Scope(custom_ops)


def test_custom_op_shared_axis_mismatch_is_refused():
    """YAML `CustomOpSpec` declaring a 3-operand `signature:` is resolved
    through `OpRef.resolve` and checked by `_check_shared_axes` and
    `_run_shape_consistency_check` just like a registered primitive."""
    custom = CustomOpSpec(
        signature={
            "q": ["B", "n_heads", "s_query", "d_head"],
            "k": ["B", "n_kv_heads", "s_kv", "d_head"],
            "sel": ["B", "s_query", "k"],
        },
        shape_kind="preserve",
        couples_on=[],
        description="test-only 3-operand custom op with shared axes",
    )
    resolved = _resolved_with_custom_ops({"custom_sparse_score": custom})
    nr = SimpleNamespace(
        op="custom_sparse_score", name="score", is_component=False,
        children=None, ir_node=None, axes=None, axis=None,
        shape_out=[1, 64, 7, 128],
        shape_in=[[1, 64, 7, 128], [1, 8, 2048, 128], [1, 7, 2048]],
    )
    # Consistent shapes pass.
    assert _check_shared_axes(nr, nr.shape_in, resolved=resolved) == []
    assert _run_shape_consistency_check(
        resolved, [("blk", 1, SimpleNamespace(nodes=[nr]))]) == []

    # Mutate operand 2's shared query-row axis -> refused.
    bad_sel = [[1, 64, 7, 128], [1, 8, 2048, 128], [1, 1, 2048]]
    nr_bad = SimpleNamespace(**{**nr.__dict__, "shape_in": bad_sel})
    (finding,) = _run_shape_consistency_check(
        resolved, [("blk", 1, SimpleNamespace(nodes=[nr_bad]))])
    assert finding.kind == "axis_extent_mismatch"
    assert "s_query" in finding.detail
    assert "input0[2]=7" in finding.detail and "input2[1]=1" in finding.detail

    # Mutate operand 1's shared d_head axis -> refused.
    bad_k = [[1, 64, 7, 128], [1, 8, 2048, 64], [1, 7, 2048]]
    (finding_k,) = _check_shared_axes(nr, bad_k, resolved=resolved)
    assert finding_k.kind == "axis_extent_mismatch"
    assert "d_head" in finding_k.detail


def test_custom_op_with_empty_operand_template_is_skipped():
    """A custom op leaving an operand's shape empty (`bias: []`, like
    `mxfp4_fused_linear`) opts out of exact rank checking."""
    custom = CustomOpSpec(
        signature={"x": ["B", "s_ctx", "In"], "bias": []},
        shape_kind="axis_replace",
        out_key="Out",
        axis_locked=-1,
        couples_on=["In"],
        params="In * Out",
        weight_shape=["Out", "In"],
        description="test-only linear with empty bias template",
    )
    assert not custom.input_rank_is_exact
    resolved = _resolved_with_custom_ops({"custom_lin_bias": custom})
    nr = _node("custom_lin_bias", [32, 4, 256])
    assert _check_shared_axes(
        nr, [[32, 4, 128], [32, 256]], resolved=resolved) == []


def test_symbolic_operand_does_not_shift_later_operand_indices():
    """A 3-operand node whose operand 1 contains a symbolic extent must keep
    operand 2 at index 2 rather than filtering operand 1 out and shifting
    operand 2 down to index 1."""
    s_kv = sp.Symbol("s_kv")

    def _report(ins, out):
        nr = SimpleNamespace(
            op="dsa_attention_score", name="qk_score", is_component=False,
            children=None, ir_node=None, axes=None, axis=None,
            shape_in=ins, shape_out=out,
        )
        return [("blk", 1, SimpleNamespace(nodes=[nr]))]

    # Valid 3-operand score with symbolic K sequence length -> clean (no
    # false positive claiming input 1 has rank 3).
    valid_ins = [[1, 64, 7, 576], [1, 1, s_kv, 576], [1, 7, 2048]]
    assert run_dim_map_consistency_check(
        None, _report(valid_ins, [1, 64, 7, 2048])) == []

    # Mutate operand 2 to rank 2 -> refused on INPUT 2 (not shifted to 1).
    bad_sel_ins = [[1, 64, 7, 576], [1, 1, s_kv, 576], [1, 2048]]
    (finding,) = run_dim_map_consistency_check(
        None, _report(bad_sel_ins, [1, 64, 7, 2048]))
    assert finding.kind == "edge_rank_mismatch"
    assert "input 2 has rank 2" in finding.detail

    # Mutate concrete axis on operand 0 while operand 1 is symbolic -> still
    # caught as dim_map_mismatch on input 0.
    bad_q_ins = [[1, 64, 9, 576], [1, 1, s_kv, 576], [1, 7, 2048]]
    (dim_finding,) = run_dim_map_consistency_check(
        None, _report(bad_q_ins, [1, 64, 7, 2048]))
    assert dim_finding.kind == "dim_map_mismatch"
    assert "in[0][2]=9 != out=7" in dim_finding.detail


def test_broadcast_with_symbolic_operand_does_not_crash():
    s_ctx = sp.Symbol("s_ctx")
    nr = SimpleNamespace(
        op="add", name="resid", is_component=False,
        children=None, ir_node=None, axes=None, axis=None,
        shape_in=[[1, s_ctx, 512], [512]],
        shape_out=[1, s_ctx, 512],
    )
    assert run_dim_map_consistency_check(
        None, [("blk", 1, SimpleNamespace(nodes=[nr]))]) == []
