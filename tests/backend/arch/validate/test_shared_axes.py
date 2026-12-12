"""Every axis an op's signature says two of its inputs SHARE has one extent
on both — read from the op's declared signature, for every op whose template
is exact. Sharing a label is the signature's statement that the two axes are
the same index, so the rule holds whether or not the output drops it, and one
finding kind names it: the repair is the same either way."""
from __future__ import annotations

import sys
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.projection import project_model
from backend.arch.eval.projection.result import NodeReport
from backend.arch.loader import SpecLoader
from backend.arch.ops import OP_REGISTRY, build_custom_op_spec
from backend.arch.schema import (
    ArchSpec,
    BlockGraph,
    CustomOpSpec,
    GraphNode,
    ModelLayer,
)
from backend.arch.validate._shapes import (
    _check_shared_axes,
    _run_shape_consistency_check,
)


def _node(op, out):
    return NodeReport(
        name="n",
        op=op,
        flops=0,
        params=0,
        declaration=OP_REGISTRY[op],
        shape_out=out,
    )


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


def _project_custom_spec(custom_ops, graph, *, dims=None, outputs=("out",)):
    spec = ArchSpec(
        name="shared_axes_custom_test",
        model_inputs={"input_ids": {"kind": "tokens"}},
        dims={"d_model": "config.hidden_size", "n_vocab": "32", **(dims or {})},
        custom_ops=custom_ops,
        blocks={"blk": BlockGraph(graph=graph, outputs=list(outputs))},
        model=[
            ModelLayer(name="embed", op="embedding", inputs=["input_ids"],
                       boundary_role="input_embedding",
                       dims={"n_vocab": "n_vocab", "d_model": "d_model"}),
            ModelLayer(name="layers", template="blk", repeat="1",
                       inputs=["embed"]),
        ],
    )
    resolved = SpecLoader().resolve(
        spec, {"hidden_size": 16, "torch_dtype": "bfloat16"})
    report = project_model(resolved, batch=1, input_tokens=8)
    return resolved, report


def test_exact_custom_op_shared_axis_mismatch_is_refused_via_real_projection():
    """A YAML `CustomOpSpec` that explicitly declares `input_rank_is_exact=True`
    flows through real `ArchSpec` -> `SpecLoader.resolve` -> `project_model`
    with `NodeReport.declaration` materialized, and `_run_shape_consistency_check`
    refuses shared-axis disagreements."""
    custom = CustomOpSpec(
        signature={
            "a": ["B", "s_ctx", "d_model"],
            "b": ["B", "s_ctx", "d_model"],
        },
        shape_kind="preserve",
        input_rank_is_exact=True,
        couples_on=[],
        description="test-only exact-rank custom op with shared axes",
    )
    assert custom.input_rank_is_exact is True
    assert build_custom_op_spec("exact_pair", custom).input_rank_is_exact is True

    resolved, report = _project_custom_spec(
        {"exact_pair": custom},
        {"out": GraphNode(op="exact_pair", inputs=["x", "x"])},
    )
    assert _run_shape_consistency_check(resolved, report.block_results) == []

    (nr,) = [n for _t, _c, br in report.block_results for n in br.nodes if n.op == "exact_pair"]
    assert nr.declaration is custom

    # Negative mutation 1: disagree on shared sequence axis `s_ctx`.
    nr_bad_seq = replace(nr, shape_in=[[1, 8, 16], [1, 2, 16]])
    (finding,) = _run_shape_consistency_check(
        resolved, [("blk", 1, SimpleNamespace(nodes=[nr_bad_seq]))])
    assert finding.kind == "axis_extent_mismatch"
    assert "s_ctx" in finding.detail
    assert "input0[1]=8" in finding.detail and "input1[1]=2" in finding.detail

    # Negative mutation 2: disagree on shared feature axis `d_model`.
    (finding_d,) = _check_shared_axes(nr, [[1, 8, 16], [1, 8, 32]])
    assert finding_d.kind == "axis_extent_mismatch"
    assert "d_model" in finding_d.detail


def test_broadcast_custom_op_is_not_falsely_refused_by_shared_axes():
    """A `shape_kind='broadcast'` custom op with unit-extent or lower-rank
    operands is valid broadcast geometry and must NOT be sent into strict
    shared-axis equality checking."""
    bcast = CustomOpSpec(
        signature={
            "x": ["B", "s_ctx", "d_model"],
            "scale": ["B", "s_ctx", "d_model"],
        },
        shape_kind="broadcast",
        couples_on=[],
        description="test-only broadcast custom op",
    )
    assert bcast.input_rank_is_exact is False
    assert build_custom_op_spec("bcast_scale", bcast).input_rank_is_exact is False

    resolved, report = _project_custom_spec(
        {"bcast_scale": bcast},
        {
            "s": GraphNode(op="parameter_vector", inputs=[], dims={"dim": "d_model"}),
            "out": GraphNode(op="bcast_scale", inputs=["x", "s"]),
        },
    )
    assert _run_shape_consistency_check(resolved, report.block_results) == []

    (nr,) = [n for _t, _c, br in report.block_results for n in br.nodes if n.op == "bcast_scale"]
    # Unit-axis broadcast [1, 16, 512] vs [1, 1, 512] must also pass shape check.
    unit_bcast = replace(nr, shape_in=[[1, 16, 512], [1, 1, 512]], shape_out=[1, 16, 512])
    assert _run_shape_consistency_check(
        resolved, [("blk", 1, SimpleNamespace(nodes=[unit_bcast]))]) == []


def test_custom_op_input_rank_is_exact_defaults_false_and_rejects_invalid_combos():
    """`input_rank_is_exact` is an explicit author declaration (not derived
    from non-empty operand templates), synced with `build_custom_op_spec`, and
    refuses contradictory `broadcast` or empty-operand combinations."""
    poly = CustomOpSpec(
        signature={"x": ["B", "s_ctx", "In"]},
        shape_kind="axis_replace",
        out_key="Out",
        axis_locked=-1,
        couples_on=["In"],
        params="In * Out",
        weight_shape=["Out", "In"],
        description="rank-polymorphic custom linear",
    )
    assert poly.input_rank_is_exact is False
    assert build_custom_op_spec("poly_lin", poly).input_rank_is_exact is False
    assert "input_rank_is_exact" not in poly.model_dump()
    assert "input_rank_is_exact" not in poly.model_dump(mode="json")

    exact = poly.model_copy(update={"input_rank_is_exact": True})
    assert build_custom_op_spec("exact_lin", exact).input_rank_is_exact is True
    assert exact.model_dump()["input_rank_is_exact"] is True
    assert exact.model_dump(mode="json")["input_rank_is_exact"] is True
    assert "input_rank_is_exact" not in exact.model_dump(
        exclude={"input_rank_is_exact"})

    empty_bias = CustomOpSpec(
        signature={"x": ["B", "s_ctx", "In"], "bias": []},
        shape_kind="axis_replace",
        out_key="Out",
        axis_locked=-1,
        couples_on=["In"],
        params="In * Out",
        weight_shape=["Out", "In"],
        description="test-only linear with empty bias template",
    )
    assert empty_bias.input_rank_is_exact is False
    assert build_custom_op_spec("lin_bias", empty_bias).input_rank_is_exact is False

    with pytest.raises(ValueError, match="broadcast"):
        CustomOpSpec(
            signature={"x": ["B", "s_ctx", "d"], "s": ["B", "s_ctx", "d"]},
            shape_kind="broadcast",
            input_rank_is_exact=True,
            couples_on=[],
            description="contradictory exact broadcast",
        )
    with pytest.raises(ValueError, match="non-empty shape"):
        CustomOpSpec(
            signature={"x": ["B", "s_ctx", "In"], "bias": []},
            shape_kind="axis_replace",
            out_key="Out",
            input_rank_is_exact=True,
            couples_on=["In"],
            params="In * Out",
            weight_shape=["Out", "In"],
            description="contradictory exact empty operand",
        )


def test_library_gla_custom_op_projects_with_materialized_declaration():
    """Real corpus model (`inclusionAI__Ling-2.6-1T`) carries the library
    `gla_simple_recurrence` `CustomOpSpec` directly on `NodeReport.declaration`
    and passes shape consistency without any second resolution path."""
    from tools.corpus_pins.corpus import CorpusModel

    resolved = CorpusModel("inclusionAI__Ling-2.6-1T").resolved()
    report = project_model(resolved, batch=1, input_tokens=8)

    def _find_gla(nodes):
        found = []
        for nr in nodes:
            if nr.op == "gla_simple_recurrence":
                found.append(nr)
            found.extend(_find_gla(nr.children or []))
        return found

    gla_leaves = [
        nr for _t, _c, br in report.block_results for nr in _find_gla(br.nodes)
    ]
    assert gla_leaves
    assert all(isinstance(nr.declaration, CustomOpSpec) for nr in gla_leaves)
    assert _run_shape_consistency_check(resolved, report.block_results) == []
