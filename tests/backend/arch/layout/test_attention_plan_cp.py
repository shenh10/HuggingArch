"""Legal prefill CP degrees are the Ulysses interior divisibility constraint."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from dataclasses import replace

from backend.analyzer import fetch_config
from backend.arch.eval.dim import value_of
from backend.arch.eval.program import Program
from backend.arch.eval.transforms import Deployment
from backend.arch.ops import OP_REGISTRY
from backend.arch.layout.attention import (
    ATTENTION_APPLY_OPS,
    ATTENTION_SCORE_OPS,
    AttentionForm,
)
from backend.arch.layout.attention_plan import (
    AttentionPlan,
    degrees_dividing,
    head_repartition_constraints,
    legal_cp_degrees,
)
from backend.arch.layout.groups import ProcessGroupFamily
from backend.arch.layout.layout import Replicated, segmented, sharded
from backend.arch.layout.layout import physical_local_extent
from backend.arch.layout.propagation import EdgeState, LayoutPropagation
from backend.arch.layout.value import ValueProvenance
from backend.arch.layout.parallel_config import ParallelConfig
from backend.arch.loader import get_default_loader
from backend.arch.spec_tree.nodes import SpecIRNode


def _program(model_id: str) -> Program:
    config = fetch_config(model_id)
    resolved = get_default_loader().match(config, model_id=model_id)
    assert resolved is not None
    return Program.of(resolved)


def _walk(model_id: str):
    """The model's one-rank prefill walk the solver reads."""
    return Deployment(_program(model_id)).analyze()


def test_degrees_dividing_includes_one_and_the_extent():
    assert degrees_dividing(28) == (1, 2, 4, 7, 14, 28)
    assert degrees_dividing(1) == (1,)
    assert degrees_dividing(0) == (1,)


class _Node:
    display_path = "visual.backbone.layers.self_attn"


class _State:
    def __init__(self, rows):
        self.layout = (Replicated(scope=frozenset({0})),
                       Replicated(scope=frozenset({0})),
                       rows,
                       Replicated(scope=frozenset({0})))


def _plan(*, form, resident):
    return AttentionPlan(
        name=None if form is None else "ulysses",
        form=form,
        phase="prefill",
        universe=resident.ranks() if resident else frozenset({0, 1}),
        resident=resident,
        cache=None,
        attention_tp=None,
        parallel=None,
        families={},
    )


def test_a_segmented_pairing_axis_is_whole_when_its_children_are():
    """A concat axis records its sum; that fact is not a rank cut."""
    family = ProcessGroupFamily("cp", ((0, 1),))
    axis = segmented((
        (0, 1, Replicated(scope=family.ranks())),
        (1, 4, Replicated(scope=family.ranks())),
    ))
    _plan(form=None, resident=None).pairing_whole(_Node(), axis, "s_query")


def test_a_segmented_pairing_axis_may_mix_whole_and_plan_owned_children():
    family = ProcessGroupFamily("cp", ((0, 1),))
    axis = segmented((
        (0, 1, Replicated(scope=family.ranks())),
        (1, 4, sharded(family)),
    ))
    _plan(form=AttentionForm.HEAD_REPARTITION,
          resident=family).pairing_whole(_Node(), axis, "s_query")


def test_a_segmented_pairing_axis_refuses_cuts_the_plan_does_not_own():
    family = ProcessGroupFamily("cp", ((0, 1), (2, 3)))
    other = ProcessGroupFamily("other", ((0, 2), (1, 3)))
    axis = segmented((
        (0, 1, Replicated(scope=family.ranks())),
        (1, 4, sharded(other)),
    ))
    plan = _plan(form=AttentionForm.HEAD_REPARTITION, resident=family)
    with pytest.raises(NotImplementedError):
        plan.pairing_whole(_Node(), axis, "s_query")


def test_a_segmented_kv_side_axis_is_context_when_its_children_are():
    family = ProcessGroupFamily("cp", ((0, 1),))
    axis = segmented((
        (0, 1, Replicated(scope=family.ranks())),
        (1, 4, Replicated(scope=family.ranks())),
    ))
    plan = _plan(form=None, resident=None)
    assert plan.kv_side_context(
        _Node(), _State(axis), [[1, 8, 8, 64]] * 2, "s_kv"
    ) == axis


def test_a_segmented_kv_side_axis_can_be_the_decode_new_token_write():
    cache = ProcessGroupFamily("dcp", ((0, 1),))
    axis = segmented((
        (0, 1, Replicated(scope=cache.ranks())),
        (1, 7, Replicated(scope=cache.ranks())),
    ))
    plan = AttentionPlan(
        name="dcp",
        form=AttentionForm.CACHE_SHARD,
        phase="decode",
        universe=cache.ranks(),
        resident=None,
        cache=cache,
        attention_tp=None,
        parallel=None,
        families={},
    )
    assert plan.kv_side_context(
        _Node(), _State(axis), [[1, 8, 8, 64]] * 2, "s_kv"
    ) == sharded(cache)


def test_a_segmented_kv_side_axis_refuses_a_real_cut():
    family = ProcessGroupFamily("cp", ((0, 1),))
    other = ProcessGroupFamily("other", ((0, 2), (1, 3)))
    axis = segmented((
        (0, 1, Replicated(scope=family.ranks())),
        (1, 4, sharded(other)),
    ))
    plan = _plan(form=None, resident=None)
    with pytest.raises(NotImplementedError):
        plan.kv_side_context(
            _Node(), _State(axis), [[1, 8, 8, 64]] * 2, "s_kv"
        )


def _segmented_kv(rule):
    return segmented((
        (0, 1, Replicated(scope=rule.universe)),
        (1, 7, Replicated(scope=rule.universe)),
    ))


def _edge(rule, rows, *, provenance=None):
    whole = Replicated(scope=rule.universe)
    return EdgeState((whole, whole, rows, whole), provenance=provenance)


def test_attention_score_and_apply_pass_a_whole_segmented_kv_axis():
    rule = LayoutPropagation.of(ParallelConfig(), "prefill")
    rows = _segmented_kv(rule)
    score_node = SpecIRNode(
        name="score", op="attention_score", is_component=False, uid=99
    )
    _required, produced = rule.transition(
        score_node,
        [_edge(rule, rule.replicated()), _edge(rule, rows)],
        False,
        [[1, 8, 8, 64], [1, 8, 8, 64]],
        op_spec=OP_REGISTRY["attention_score"],
    )
    assert produced.layout[3] == rows
    apply_node = SpecIRNode(
        name="apply", op="attention_apply", is_component=False, uid=100
    )
    _required, produced = rule.transition(
        apply_node,
        [produced, _edge(rule, rows)],
        False,
        [[1, 8, 8, 64], [1, 8, 8, 64]],
        op_spec=OP_REGISTRY["attention_apply"],
    )
    assert produced.layout[2] == rule.replicated()


def test_decode_attention_accepts_a_whole_segmented_new_token_write():
    rule = LayoutPropagation.of(
        ParallelConfig(tp_attention=8, dcp=2), "decode"
    )
    rows = _segmented_kv(rule)
    score = EdgeState(
        (
            rule.replicated(),
            rule.replicated(),
            rule.replicated(),
            sharded(rule.cache_family),
        ),
        provenance=ValueProvenance(99, (("query", 1),)),
    )
    node = SpecIRNode(
        name="apply", op="attention_apply", is_component=False, uid=100
    )
    required, _produced = rule.transition(
        node,
        [score, _edge(rule, rows)],
        False,
        [[1, 8, 8, 64], [1, 8, 8, 64]],
        op_spec=OP_REGISTRY["attention_apply"],
    )
    kernels = getattr(required, "kernels", required)
    assert kernels[1].layout[2] == sharded(rule.cache_family)


def test_decode_attention_refuses_a_real_segmented_new_token_cut():
    rule = LayoutPropagation.of(
        ParallelConfig(tp_attention=8, dcp=2), "decode"
    )
    other = ProcessGroupFamily("other", ((0, 2), (1, 3), (4, 6), (5, 7)))
    rows = segmented((
        (0, 2, Replicated(scope=rule.universe)),
        (2, 8, sharded(other)),
    ))
    score = EdgeState(
        (
            rule.replicated(),
            rule.replicated(),
            rule.replicated(),
            sharded(rule.cache_family),
        ),
        provenance=ValueProvenance(99, (("query", 1),)),
    )
    node = SpecIRNode(
        name="apply", op="attention_apply", is_component=False, uid=100
    )
    with pytest.raises(ValueError, match="decode V leaf arrived cut"):
        rule.transition(
            node,
            [score, _edge(rule, rows)],
            False,
            [[1, 8, 10, 64], [1, 8, 10, 64]],
            op_spec=OP_REGISTRY["attention_apply"],
        )


def test_ulysses_lists_divisors_pcp_is_unconstrained():
    program = _walk("Qwen/Qwen2.5-7B")
    ulysses = ParallelConfig.from_dict(
        {"tp_attention": 1, "cp_scheme": "ulysses"})
    assert legal_cp_degrees(program, ulysses) == (1, 2, 4, 7, 14, 28)
    assert 8 not in legal_cp_degrees(program, ulysses)
    pcp = ParallelConfig.from_dict({"tp_attention": 1, "cp_scheme": "pcp"})
    assert legal_cp_degrees(program, pcp) is None
    layersplit = ParallelConfig.from_dict(
        {"tp_attention": 1, "cp_scheme": "layersplit"})
    assert legal_cp_degrees(program, layersplit) is None


def test_hybrid_query_heads_intersect_not_top_level_n_heads():
    """Step-3.7-Flash full layers have 64 query heads, SWA 96. Top-level
    n_heads=96 would admit 3 and 96; the 64-head layers reject those."""
    program = _walk("stepfun-ai/Step-3.7-Flash")
    parallel = ParallelConfig.from_dict(
        {"tp_attention": 1, "cp_scheme": "ulysses"})
    legal = legal_cp_degrees(program, parallel)
    assert legal == (1, 2, 4, 8, 16, 32)
    assert 3 not in legal
    assert 96 not in legal
    assert 64 not in legal


def test_per_shard_heads_are_the_tensor_parallel_walks():
    """Each interior edge's per-shard head count is what a TP walk of the
    model holds on one rank at that edge. MiMo-V2-Flash's sliding-window
    layers and its MTP layers bind `n_kv_heads: flash_kv_shards` (8); vLLM
    splits those K/V heads over TP like any other (mimo_v2.py
    `num_kv_heads = total_num_kv_heads // tp_size`), so at TP=2 a rank holds
    4 of them — and 2 of the full layers' 4. No layer keeps all 8: the
    answer does not depend on whether the rebinding is written on a graph
    node or on a stack's assignment row."""
    for model_id in ("XiaomiMiMo/MiMo-V2-Flash", "stepfun-ai/Step-3.7-Flash"):
        program = _program(model_id)
        parallel = ParallelConfig.from_dict(
            {"tp_attention": 2, "cp_scheme": "ulysses"})
        solved = head_repartition_constraints(
            Deployment(program).analyze(), parallel)
        tp = replace(Deployment(program), config=parallel).analyze()
        walked = []
        for node in tp.program.nodes():
            shape = tp.shapes.values.get(node.uid)
            if shape is None or node.uid in tp.program.encoder_uids:
                continue
            edges = (((0, False), (1, True)) if node.op in ATTENTION_SCORE_OPS
                     else ((1, True),) if node.op in ATTENTION_APPLY_OPS
                     else ())
            for index, gather in edges:
                layout = tp.input_states[(node.uid, index)].layout[1]
                walked.append((physical_local_extent(
                    layout, int(value_of(shape.ins[index][1]))), gather))
        assert sorted(set(solved)) == sorted(set(walked)), model_id
    mimo = head_repartition_constraints(
        Deployment(_program("XiaomiMiMo/MiMo-V2-Flash")).analyze(),
        ParallelConfig.from_dict({"tp_attention": 2}))
    assert {(4, True), (2, True)} <= set(mimo)
    assert (8, True) not in mimo
