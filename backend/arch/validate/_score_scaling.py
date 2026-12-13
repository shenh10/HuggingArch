"""A score that already divides by `√d_head` is not divided again.

`attention_score`'s formula is `A = Q·Kᵀ/√d_head`, and an indexer written on
it inherits that division whether its source has one or not. Qwen QSA's
lightning indexer does not: `modeling_qwen4_moe.py:1356-1357` scores a plain
matmul and divides once, after the ReLU and the head sum — and sglang's
prefill runs exactly that one pass in fp32 (`qsa/mqa.py:322`
`logits.div_(...)`). Written as `attention_score` followed by the source's
`scale_const`, the spec divided twice.

The fact is the op's to state (`OpSpec.implicit_score_scale`): the scaled
score and the unscaled one (`attention_score_unscaled`) are identical in
FLOPs, bytes, shapes and KV reads, so no numeric anchor separates them. What
the graph can check is the chain:

D1  a score that carries the implicit scale and does not feed a softmax (it
    is an indexer's, and its chain ends in a selection) must not meet a
    `scale_const` on the way there — a division is either inside the score or
    on the chain, never both. A `tanh` (or another nonlinearity) between them
    is a softcap, not a scale, and is not the repeat.
D2  a weighted indexer whose head-weights branch carries the `d_indexer_head`
    scale repeats it too (the source folds `softmax_scale` into the weights
    and the score into `attention_score`); reported as a warning, because the
    scale's presence in a `formula:` is a statement the graph reads rather
    than a shape it can measure.

Everything is derived from the declarations and the topology — no model, no
component, no node name. A dense attention's score is exempt by its own
consumer: the softmax it feeds is the main attention's, where the implicit
scale is the whole point.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from backend.arch.layout.axis_use import AXIS_USE, NORMALIZE
from backend.arch.op_names import may_only_cover, op_keyed
from backend.arch.ops import OP_REGISTRY
from backend.arch.ops_registry import _zero

from ._finding import Finding

DOUBLE = "double_score_scaling"
WEIGHTED = "weighted_score_scaling"

#: The chain an indexer's score travels along between the matmul and the
#: selection that ranks it — reductions, views, the head weighting and the
#: scale being audited. Nothing else sits on that path in any indexer in the
#: corpus; a node outside it ends the walk rather than being assumed through.
#: Every member transforms its operand and owns no weight, which is the bound
#: the table states (an op that stores one, or a collective, is a different
#: subject and ends the chain).
_CHAIN = op_keyed({
    "relu": None, "sum_reduce": None, "group_max": None, "transpose": None,
    "view_split": None, "view_merge": None, "mul": None, "scale_const": None,
    "broadcast": None,
}, covers=may_only_cover(
    "an op the indexer's chain may pass through transforms the operand it is "
    "handed — a view, an elementwise op, a reduction — so it owns no weight "
    "and moves nothing between ranks",
    lambda name, spec: (spec.params_fn is _zero and not spec.is_comm_op
                        and spec.output_kind != "mask")))

#: The nonlinearity a `scale_const` is the ARGUMENT of rather than a second
#: division of the score: a saturating cap, which `tanh` is and `relu` is not
#: (it keeps the sign of the score it scales, so a scale into it scales the
#: score). Traversable — the chain continues past it to the selection.
_SOFTCAP = op_keyed({
    "tanh": None,
}, covers=may_only_cover(
    "a softcap is a saturation, so it is an activation; the bound is what the "
    "table may claim, and `relu` — also an activation — is named by neither "
    "this table nor the rule, because a scale into it scales the score",
    lambda name, spec: bool(spec.is_activation)))

_WALK = frozenset(_CHAIN) | frozenset(_SOFTCAP)


def _selection(op: str) -> bool:
    """Whether `op` is a selection (its output is a mask of chosen positions)."""
    spec = OP_REGISTRY.get(op)
    return spec is not None and spec.output_kind == "mask"


def _softmax(node: Any) -> bool:
    """Whether `node` normalizes its axis with a softmax (the main attention's
    normalize, in `AXIS_USE`'s own vocabulary)."""
    return any(use.category == NORMALIZE and use.param == "softmax"
               for use in AXIS_USE.get(node.op or "", {}).values())


def _consumers(analysis: Any) -> Dict[int, List[Any]]:
    out: Dict[int, List[Any]] = {}
    for node in analysis.program.nodes():
        for ref in node.inputs_obj or ():
            if ref.src is not None:
                out.setdefault(ref.src.uid, []).append(node)
    return out


def _reaches_selection(start: Any, consumers: Dict[int, List[Any]],
                       ) -> Tuple[bool, bool]:
    """`(selection reached, scaled on the way)` along the indexer's chain.

    A breadth of the chain's own ops, carrying whether a `scale_const` was
    met; the flag is per PATH, so a node reached both scaled and unscaled is
    two questions and both are asked.
    """
    pending = [(start, False)]
    seen = set()
    while pending:
        node, scaled = pending.pop()
        key = (node.uid, scaled)
        if key in seen:
            continue
        seen.add(key)
        for consumer in consumers.get(node.uid, ()):
            op = consumer.op or ""
            if _selection(op):
                return True, scaled
            if op not in _WALK:
                continue
            repeated = scaled
            if op == "scale_const" and not any(
                    (c.op or "") in _SOFTCAP
                    for c in consumers.get(consumer.uid, ())):
                # A scale a softcap takes next is the cap's argument, not a
                # second division of the score.
                repeated = True
            pending.append((consumer, repeated))
    return False, False


def _branch_states_the_scale(node: Any) -> bool:
    """Whether a `mul` operand's ancestry carries a `scale_const` whose
    `formula:` states the head-dim scale (D2's audit signal)."""
    pending = [node]
    seen = set()
    while pending:
        current = pending.pop()
        if current.uid in seen:
            continue
        seen.add(current.uid)
        if (current.op or "") == "scale_const":
            formula = str(getattr(current, "local_formula", "") or "")
            if "d_indexer_head" in formula and "-0.5" in formula:
                return True
        pending.extend(
            ref.src for ref in current.inputs_obj or () if ref.src is not None)
    return False


def _weighted_repeat(start: Any, consumers: Dict[int, List[Any]]) -> bool:
    """Whether the score's chain weights it by a branch that states the
    head-dim scale (D2)."""
    pending = [start]
    seen = set()
    while pending:
        node = pending.pop()
        if node.uid in seen:
            continue
        seen.add(node.uid)
        for consumer in consumers.get(node.uid, ()):
            op = consumer.op or ""
            if op not in _CHAIN:
                continue
            if op == "mul":
                for ref in consumer.inputs_obj or ():
                    if ref.src is not None and _branch_states_the_scale(ref.src):
                        return True
            pending.append(consumer)
    return False


def run_score_scaling_check(analysis: Any) -> Tuple[List[Finding], List[Finding]]:
    """`(errors, warnings)` — D1 gates, D2 is the audit signal."""
    consumers = _consumers(analysis)
    errors: List[Finding] = []
    warnings: List[Finding] = []
    for node in analysis.program.nodes():
        declaration = node.declaration
        if node.children or declaration is None:
            continue
        if not getattr(declaration, "implicit_score_scale", False):
            continue
        if any(_softmax(consumer) for consumer in consumers.get(node.uid, ())):
            # The main attention's score: the softmax it feeds is where the
            # implicit `1/√d_head` belongs.
            continue
        reached, scaled = _reaches_selection(node, consumers)
        if not reached:
            continue
        if scaled:
            errors.append(Finding(
                kind=DOUBLE,
                node=node.display_path,
                op=node.op,
                detail=(
                    f"{node.display_path} ({node.op}) already divides by "
                    "√d_head, and a `scale_const` on its chain to the "
                    "selection divides by it again. Score the indexer's "
                    "matmul with `attention_score_unscaled` and keep the one "
                    "scale the source applies, or drop the `scale_const` if "
                    "the score's own is the only one"),
            ))
        if _weighted_repeat(node, consumers):
            warnings.append(Finding(
                kind=WEIGHTED,
                node=node.display_path,
                op=node.op,
                detail=(
                    f"{node.display_path} ({node.op}) carries the implicit "
                    "√d_head while its head-weights branch states the same "
                    "`d_indexer_head^-0.5` scale. Move the matmul to "
                    "`attention_score_unscaled` and leave the scale where the "
                    "serving stacks apply it (the weights)"),
            ))
    return errors, warnings
