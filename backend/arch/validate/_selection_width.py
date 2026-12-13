"""What a selection expands to is what the sparse attention reads.

A block-sparse indexer selects pooled key BLOCKS, and the score that reads
under it attends TOKENS: Qwen QSA's top-`n_topk_keys // compress_ratio` is
512 blocks of 4 tokens each, plus the pending block's causal tail — 2051
token indices, in the one launch that also writes them (vLLM
`qsa_indexer.py:211-213` `output_width = token_topk + compress_ratio - 1`).
The QSA spec declared the 512 and read `n_topk_keys` = 2048, so every figure
priced off the sparse score's `k` — its FLOPs, its KV reads, the int32 index
row it gathers through — was the block count's story told about tokens.

The expansion is the selection's own declaration (`dims: {k, group_size,
include_tail}` on `dsa_topk_mask` / `topk`, whose width law is
`axis_propagation`'s `select_expand`), and the graph derives the conservation:

W1  the selection's output width — `k * group_size + (group_size - 1) *
    include_tail`, or `k` for a selection that expands nothing — is the `k`
    of every sparse score that reads it, and that score's `k` is its softmax's
    and its apply's. A missing tail (`2051 != 2048`), a missing expansion
    (`512 != 2048`) and a score still written as `n_topk_keys` against a
    tailed selection (`2051 != 2048`) all fail here.
W2  a selection that ranks a POOLED stream while the score beside it reads the
    uncompressed token cache must declare the pool's ratio as its
    `group_size`: the blocks it picks are `m` tokens wide in the cache the
    attention gathers from, and a selection left unexpanded reads `m` times
    fewer positions than the source attends.

Both rules read `Analysis.node_dims` (the walked, resolved `dims:`) and the
graph's own edges — no model, no component, no node name. A selection with no
producer in this graph (a shared indexer's stream, read from another layer)
is not judged: its width is the producing component's statement, checked
where that component is walked.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import sympy as sp

from backend.arch import roles
from backend.arch.eval.dim import value_of
from backend.arch.law_text import read_law
from backend.arch.ops import OP_REGISTRY

from ._finding import Finding

MISMATCH = "selection_width_mismatch"
UNEXPANDED = "pooled_selection_unexpanded"


def _dim(node: Any, analysis: Any, key: str) -> Any:
    return (analysis.node_dims.values.get(node.uid) or {}).get(key)


def _equal(left: Any, right: Any) -> bool:
    """Whether two extents are one value, at a point or as a law.

    `same_law` first (a symbolic identity), then the difference simplified —
    the resolved `dims:` of a model bind its config dims to numbers, so
    `512 * 4 + 3` and `2048 + 4 - 1` meet as 2051 and 2051.
    """
    if value_of(left) == value_of(right):
        return True
    try:
        return sp.simplify(value_of(left) - value_of(right)) == 0
    except (TypeError, ValueError):
        return False


def _select_operand(node: Any) -> Optional[int]:
    """The input position carrying the selection, from the op's own roles."""
    roles = tuple(getattr(node.declaration, "input_roles", None) or ())
    for index, role in enumerate(roles):
        if role == "select":
            return index
    return None


def _expands(spec: Any) -> bool:
    """Whether a selection's declaration says its output may be the blocks'
    token indices (`OpSpec.select_expands`)."""
    return bool(getattr(spec, "select_expands", False))


def _reads_the_score_row(node: Any) -> bool:
    """Whether `node` is a sparse-attention op that reads the score's own row
    and states its width — a DSA op whose `k` is a required dim."""
    spec = OP_REGISTRY.get(node.op or "")
    return (spec is not None and getattr(spec, "dsa", False)
            and "k" in (spec.required_dims or ()))


def _selection_width(producer: Any, analysis: Any) -> Tuple[Any, Any, Any]:
    """`(cap_out, group_size, include_tail)` of a selection node."""
    own = analysis.node_dims.values.get(producer.uid) or {}
    k = own.get("k")
    group = own.get("group_size", 1)
    tail = own.get("include_tail", 0)
    if k is None:
        return None, group, tail
    return value_of(k) * value_of(group) + (value_of(group) - 1) * value_of(
        tail), group, tail


def _pooled_ratio(node: Any, analysis: Any, members: set) -> Optional[Any]:
    """The compression ratio of the pooled stream this selection ranks, or
    None when its chain is not pooled (a plain per-token indexer)."""
    pending = [node]
    seen = set()
    while pending:
        current = pending.pop()
        if current.uid in seen or current.uid not in members:
            continue
        seen.add(current.uid)
        if (current.op or "") == "token_pool_compressor":
            ratio = _dim(current, analysis, "compress_ratio")
            if ratio is not None and value_of(ratio) != 1:
                return ratio
        if (current.op or "") == "group_max":
            # A block max pools every `s_sparse_block` keys into one block
            # score: the ratio is the divisor the call site wrote, read off
            # the authored expression and resolved against the binding (the
            # walked `out` is `ceiling(s_kv / m)`, whose `m` the resolved
            # value has already folded into a number over a symbolic `s_kv`).
            ratio = _authored_divisor(
                (current.dims_raw or {}).get("out"), analysis.binding)
            if ratio is not None and value_of(ratio) != 1:
                return ratio
        pending.extend(
            ref.src for ref in current.inputs_obj or () if ref.src is not None)
        # A sub-component's pooled cache is built by ITS children (the key
        # pool's `token_pool_compressor` is a sibling of the view that reads
        # it), so the walk enters a component it reaches.
        pending.extend(current.children or ())
    return None


def _authored_divisor(raw: Any, binding: Any) -> Optional[Any]:
    """The `m` of `ceiling(a / m)` / `floor(a / m)` / `a / m`, resolved.

    The divisor is a model dim the author named (`s_sparse_block`), which the
    binding holds as a number; a literal stays the number it is.
    """
    if raw is None:
        return None
    try:
        expr = read_law(str(raw))
    except (TypeError, ValueError):
        return None
    inner = expr
    while isinstance(inner, sp.Function) and inner.args:
        inner = inner.args[0]
    _num, den = sp.fraction(sp.together(inner))
    if den == 1:
        return None
    if isinstance(den, sp.Symbol):
        value = None if binding is None else binding.get(den.name)
        return None if value is None else value_of(value)
    try:
        return int(den)
    except (TypeError, ValueError):
        return None


def _reads_the_uncompressed_cache(score: Any, analysis: Any, members: set) -> bool:
    """Whether the score's keys are the token-level cache, not the pooled
    stream the selection ranks."""
    refs = tuple(score.inputs_obj or ())
    if len(refs) < 2 or refs[1].src is None:
        return False
    pending = [refs[1].src]
    seen = set()
    while pending:
        current = pending.pop()
        if current.uid in seen or current.uid not in members:
            continue
        seen.add(current.uid)
        if (current.op or "") == "token_pool_compressor":
            return False
        pending.extend(
            ref.src for ref in current.inputs_obj or () if ref.src is not None)
    return True


def run_selection_width_check(analysis: Any) -> List[Finding]:
    """W1 / W2 over every sparse score that reads a selection."""
    program = analysis.program
    consumers: Dict[int, List[Any]] = {}
    for node in program.nodes():
        for ref in node.inputs_obj or ():
            if ref.src is not None:
                consumers.setdefault(ref.src.uid, []).append(node)
    out: List[Finding] = []
    for score in program.nodes():
        if score.children or score.declaration is None:
            continue
        if not getattr(score.declaration, "dsa", False):
            continue
        index = _select_operand(score)
        if index is None or index >= len(score.inputs_obj or ()):
            continue
        refs = tuple(score.inputs_obj or ())
        producer = refs[index].src
        producer_spec = OP_REGISTRY.get(producer.op or "") if producer else None
        if producer is None or not _expands(producer_spec):
            continue
        cap, group, tail = _selection_width(producer, analysis)
        if cap is None:
            continue
        score_k = _dim(score, analysis, "k")
        if score_k is None or not _equal(score_k, cap):
            out.append(Finding(
                kind=MISMATCH,
                node=score.display_path,
                op=score.op,
                detail=(
                    f"{score.display_path} ({score.op}) reads the selection "
                    f"{producer.display_path.split('.')[-1]} "
                    f"({producer.op}) whose output is {value_of(cap)} wide"
                    + (f" (k={value_of(_dim(producer, analysis, 'k'))} x "
                       f"group_size={value_of(group)} + tail "
                       f"{(value_of(group) - 1) * value_of(tail)})"
                       if value_of(group) != 1 or value_of(tail) else "")
                    + f", but declares `k: {value_of(score_k)}`. The sparse "
                    "score reads exactly what the selection emits: state the "
                    "selection's expansion (`group_size` / `include_tail`) "
                    "and the score's `k` as its width"),
            ))
        # The softmax and the apply read the score's own row: one width.
        for consumer in _score_row_readers(score, consumers):
            other = _dim(consumer, analysis, "k")
            if score_k is not None and other is not None and not _equal(
                    other, score_k):
                out.append(Finding(
                    kind=MISMATCH,
                    node=consumer.display_path,
                    op=consumer.op,
                    detail=(
                        f"{consumer.display_path} ({consumer.op}) "
                        f"declares `k: {value_of(other)}` beside a score "
                        f"whose row is {value_of(score_k)} wide. A sparse "
                        "score, its softmax and its apply read one "
                        "selection — one width"),
                ))
        # W2: the pooled stream the selection ranks against the token cache
        # the score gathers from.
        members = _call_members(score)
        ratio = _pooled_ratio(producer, analysis, members)
        if (ratio is not None and value_of(ratio) != 1
                and _reads_the_uncompressed_cache(score, analysis, members)
                and not _equal(group, ratio)):
            out.append(Finding(
                kind=UNEXPANDED,
                node=producer.display_path,
                op=producer.op,
                detail=(
                    f"{producer.display_path} ({producer.op}) ranks a stream "
                    f"pooled {value_of(ratio)}:1 while the sparse score "
                    "beside it gathers from the uncompressed token cache, so "
                    "each block it selects is "
                    f"{value_of(ratio)} token indices. Declare "
                    f"`group_size: {value_of(ratio)}` on the selection (and "
                    "`include_tail: \"1\"` for the pending block's causal "
                    "tail), or the score reads "
                    f"{value_of(ratio)}x fewer positions than the source "
                    "attends"),
            ))
    return out


def _call_members(node: Any) -> set:
    """The uids of the enclosing attention call's whole subgraph."""
    call = node.parent
    while call is not None and roles.kind_of(call.role or "") != "attention":
        call = call.parent
    if call is None:
        return {node.uid}
    out, pending = set(), [call]
    while pending:
        current = pending.pop()
        out.add(current.uid)
        pending.extend(current.children or ())
    return out


def _score_row_readers(score: Any, consumers: Dict[int, List[Any]]) -> List[Any]:
    """The sparse-attention ops that read the score's row, each stating its
    own `k`: its softmax, and the apply that reads the softmax."""
    out, pending, seen = [], [score], set()
    while pending:
        node = pending.pop()
        if node.uid in seen:
            continue
        seen.add(node.uid)
        for consumer in consumers.get(node.uid, ()):
            if not _reads_the_score_row(consumer):
                continue
            out.append(consumer)
            pending.append(consumer)
    return out
