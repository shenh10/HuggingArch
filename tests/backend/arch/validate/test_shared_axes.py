"""Every axis an op's signature says two of its inputs SHARE has one extent
on both — read from the op's declared signature, for every op whose template
is exact. Sharing a label is the signature's statement that the two axes are
the same index, so the rule holds whether or not the output drops it, and one
finding kind names it: the repair is the same either way."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.validate._shapes import _check_shared_axes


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
