"""A selection's expanded width is the `k` of the score that reads it
(`_selection_width`).

Qwen QSA selects `n_topk_keys // compress_ratio` = 512 pooled key blocks and
the same launch writes each block's 4 token indices plus the pending block's
3-token causal tail: 2051 indices, `output_width = token_topk +
compress_ratio - 1` (vLLM `qsa_indexer.py:211-213`). The spec read
`n_topk_keys` = 2048, so the sparse score's FLOPs, its KV reads and the int32
index row were all the block count's story told about tokens.

W1 is falsified by clearing the expansion off the walked selection (the old
512-wide declaration), by dropping the tail, and by writing the score's `k`
back to `n_topk_keys`. W2 is falsified by a pooled selection that declares no
`group_size` at all.
"""
from __future__ import annotations

import pytest

from backend.arch.eval.dim import value_of
from backend.arch.eval.program import Program
from backend.arch.eval.transforms import Deployment
from backend.arch.validate import _selection_width as gate
from tests.snapshots import resolve_snapshot, shared_loader

QSA = "Qwen/Qwen3.8-Flash-Next"
GLM = "zai-org/GLM-5.3-Flash"
STEP5 = "stepfun-ai/Step-5-Preview"


def _analysis(model):
    return Deployment(Program.of(
        resolve_snapshot(model, shared_loader()))).at(
            batch=1, input_tokens=64).analyze()


@pytest.fixture(scope="module")
def qsa():
    return _analysis(QSA)


def _node(analysis, name, component):
    return next(n for n in analysis.program.nodes()
                if (n.name or "").split(".")[-1] == name
                and component in n.display_path)


def _dims(analysis, node):
    return analysis.node_dims.values.get(node.uid) or {}


def test_qsa_selects_blocks_and_the_score_reads_their_tokens(qsa):
    """512 blocks x 4 tokens + the pending block's 3-token tail = 2051."""
    topk = _node(qsa, "index_topk", "qsa_attention")
    score = _node(qsa, "qk_score", "qsa_attention")
    own = _dims(qsa, topk)
    assert (value_of(own["k"]), value_of(own["group_size"]),
            value_of(own["include_tail"])) == (512, 4, 1)
    assert value_of(_dims(qsa, score)["k"]) == 2051
    # The walked index row is the expanded width, not the block count.
    assert int(qsa.shapes.values[topk.uid].out[-1]) == 4 * 16 + 3


def test_qwen_qsa_conserves_its_selection_width(qsa):
    assert gate.run_selection_width_check(qsa) == []


def _without(analysis, node, key):
    own = analysis.node_dims.values[node.uid]
    original = own.get(key)
    own.pop(key, None)
    try:
        return gate.run_selection_width_check(analysis)
    finally:
        if original is not None:
            own[key] = original


def test_a_selection_that_declares_no_expansion_is_refused(qsa):
    """The old declaration: 512 block indices read as 2048 token positions."""
    topk = _node(qsa, "index_topk", "qsa_attention")
    findings = _without(qsa, topk, "group_size")
    mismatch = [f for f in findings if f.kind == gate.MISMATCH]
    assert mismatch
    assert all("index_topk" in f.detail for f in mismatch)
    assert all("output is 512 wide" in f.detail
               and "`k: 2051`" in f.detail for f in mismatch)


def test_a_selection_that_drops_its_causal_tail_is_refused(qsa):
    """2048 + 3 = 2051; a tail-less selection is 2048 against a 2051 score."""
    topk = _node(qsa, "index_topk", "qsa_attention")
    findings = _without(qsa, topk, "include_tail")
    assert [f.kind for f in findings] == [gate.MISMATCH]
    assert "2051" in findings[0].detail


def test_a_score_written_as_the_token_budget_is_refused(qsa):
    """`k: n_topk_keys` against a selection that emits 2051."""
    score = _node(qsa, "qk_score", "qsa_attention")
    own = qsa.node_dims.values[score.uid]
    original = own["k"]
    own["k"] = 2048
    try:
        findings = gate.run_selection_width_check(qsa)
    finally:
        own["k"] = original
    assert {f.kind for f in findings} == {gate.MISMATCH}
    # The score's own row, and the softmax / apply that read it.
    assert any("qk_score" in f.detail for f in findings)
    assert any("one width" in f.detail for f in findings)


def test_a_softmax_or_apply_that_disagrees_with_its_score_is_refused(qsa):
    softmax = _node(qsa, "softmax", "qsa_attention")
    own = qsa.node_dims.values[softmax.uid]
    original = own["k"]
    own["k"] = 2048
    try:
        findings = gate.run_selection_width_check(qsa)
    finally:
        own["k"] = original
    assert [f.kind for f in findings] == [gate.MISMATCH]
    assert "one width" in findings[0].detail


def test_a_pooled_selection_left_unexpanded_is_refused(qsa):
    """W2: the key pool compresses 4:1, so a selection over its blocks is 4
    token indices wide per block even without the tail."""
    topk = _node(qsa, "index_topk", "qsa_attention")
    findings = _without(qsa, topk, "group_size")
    unexpanded = [f for f in findings if f.kind == gate.UNEXPANDED]
    assert unexpanded
    assert all("pooled 4:1" in f.detail for f in unexpanded)


@pytest.mark.parametrize("model", [GLM, STEP5])
def test_the_other_block_sparse_indexers_conserve_their_width(model):
    analysis = _analysis(model)
    assert gate.run_selection_width_check(analysis) == []


def test_glm_kpools_declare_their_pool_ratio_and_tail():
    analysis = _analysis(GLM)
    topk = _node(analysis, "topk_pools", "kpool_nope_attention")
    own = _dims(analysis, topk)
    assert (value_of(own["k"]), value_of(own["group_size"]),
            value_of(own["include_tail"])) == (512, 4, 1)


def test_step5s_appended_region_is_part_of_the_selection_row():
    """The row is `topk + 1` region slots (the query's own region appended
    unconditionally), each 8 token indices: 513 * 8 = 4104 = `n_topk_keys`."""
    analysis = _analysis(STEP5)
    topk = _node(analysis, "index_topk", "gated_region_sparse_attention")
    own = _dims(analysis, topk)
    assert (value_of(own["k"]), value_of(own["group_size"])) == (513, 8)
    score = _node(analysis, "qk_score", "gated_region_sparse_attention")
    assert value_of(_dims(analysis, score)["k"]) == 513 * 8


def test_a_dense_attention_with_a_selection_operand_but_no_k_is_not_judged():
    """DSv4's CSA score is dense over a union and wires the indexer's output
    as its third operand; it declares no `k`, and W1 asks nothing of it."""
    analysis = _analysis("deepseek-ai/DeepSeek-V4-Pro")
    assert gate.run_selection_width_check(analysis) == []
