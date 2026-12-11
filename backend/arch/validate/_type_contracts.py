"""Type contracts — declared semantic attributes ⟹ structural consequences.

The right-bottom cell of the proposal's matrix: a component's declared
attention/KV semantics must be *internally consistent* with the fields the
inference engine reads to compute KV storage / read cardinality. These are
exactly the non-weight-producing attributes the bytes-vs-bytes validator is
blind to — and the class of gap the 128TB bug slipped through.

Why declaration contracts, not a symbolic `flops_expr.has(Min)` predicate
-------------------------------------------------------------------------
The inference-rules doc (D-class) sketches "declared window ⟹ the SymPy
FLOPs expression must contain a `Min` clamp". Empirically that does NOT
hold in this engine: the sliding window is applied to the *cached tokens*
(the attention op's storage cardinality resolves to `Min(s_kv, s_window)`), NOT to
the attention *score* FLOPs — a windowed SWA component and a global GQA
component emit structurally identical `attention_flops`. And DSA's sparsity
lives in its top-k indexer read. Asserting `has(Min)` on FLOPs would
false-positive on every windowed component and mis-handle DSA — a
confident-but-wrong check. So the contracts here are grounded in the
component's lowered cache attributes (`kv_label`, `kv_cached`), verified
FP-free against gemma2 / qwen3 / qwen3_moe / deepseek_v3_2 / deepseek_v4.

Whether a sliding-window component's cache actually caps is not a declaration
question: the model's analysis grows that cache, and `_axioms` judges it there
(`swa_cache_unbounded`) at every call.

Deliberately NOT here: "does the declared attribute appear in the source?"
That is a *semantic-equivalence* judgment (is this component faithful to the
source module it models), and judging it by regex-grepping the source for
keywords is a lossy approximation with endless corner cases. Per the
proposal, equivalence is the inspector AGENT's job — it reads the source
(the ground truth) and reflects; the tool only does deterministic checks on
spec fields it can know for sure.

Every emitted contract is deterministic after transparent adapter wrappers are
removed. The orchestrator promotes these findings to validation errors.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import backend.arch.roles as roles
from backend.arch.block_synthesis import binding_of
from backend.arch.eval.cache import (
    borrowed_by_call,
    context_span_gaps,
    derive,
)
from backend.arch.eval.dim import value_of
from backend.arch.eval.program import Program
from backend.arch.eval.transforms import (
    Deployment,
    phase_form,
    rebind_decode_variants,
)
from backend.arch.spec_parsing import RETIRED_KV_REPLACEMENTS
from backend.arch.structure import iter_reachable_components

from ._finding import Finding

_CACHE_FAMILY = RETIRED_KV_REPLACEMENTS["kv_label"]
_CACHE_ENTRIES = RETIRED_KV_REPLACEMENTS["kv_cached"]
_DECODE_CHECK_CACHE_LEN = 32
_INFRASTRUCTURE = (KeyboardInterrupt, SystemExit, MemoryError, OSError)


def _subtree_uids(node) -> frozenset:
    out = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        out.add(cur.uid)
        if cur.children:
            stack.extend(cur.children)
    return frozenset(out)


class _LineageView:
    """Single-walk cache ownership and cross-layer borrow lineage from
    `eval.cache`, computed once per phase when any decode-path attention
    component omits own `cache.entries`."""

    def __init__(self, analysis) -> None:
        self.analysis = analysis
        self.program = analysis.program
        self.owned = derive(analysis)
        self.borrowed = borrowed_by_call(analysis)
        self.gap_readers = frozenset(
            gap.reader for gap in context_span_gaps(analysis)
        )

    def call_backed(self, call, *, allow_owned: bool = True) -> bool:
        """True when `call` either owns persistent cache tensors or borrows
        at least one external persistent `CacheRef` with zero context-span
        gaps in its subtree."""
        if allow_owned:
            entry = self.owned.get(call)
            if entry is not None and entry.tensors:
                return True
        if not self.borrowed.get(call):
            return False
        return not (self.gap_readers and (self.gap_readers & _subtree_uids(call)))

    def all_calls_backed(self, name: str, *, allow_owned: bool = True) -> bool:
        """Universal check across every decode-path invocation of `name`."""
        calls = [
            node for node in self.program.language_nodes()
            if node.children and binding_of(self.program.spec, node.op, name)
        ]
        if not calls:
            return False
        return all(
            self.call_backed(call, allow_owned=allow_owned) for call in calls
        )


def _can_reuse_analysis(analysis, phase: str) -> bool:
    if analysis is None or analysis.phase.kind != phase:
        return False
    if phase == "decode":
        s_kv = value_of(analysis.binding.get("s_kv"))
        return s_kv is not None and int(s_kv) > 1
    return True


def _is_attention_alias(spec, bg) -> bool:
    """An alias adapter delegates its storage semantics to the attention
    component it wraps. That component is visited and checked on its own, so
    checking the wrapper would report a duplicate missing-cache error
    (chatglm_attention -> gqa_fused_qkv_attention)."""
    def _component(op: str):
        try:
            return spec.get_block(op)
        except KeyError:
            return None
    target = bg.alias_target(_component)
    return target is not None and roles.kind_of(target.role) == "attention"


def _missing_label_finding(name: str) -> Finding:
    return Finding(
        kind="attention_missing_kv_label",
        template=name,
        detail=f"attention component {name!r} declares no `{_CACHE_FAMILY}` "
               "(MLA / GQA / MHA / SWA …) — inference falls back to a "
               "dim heuristic to classify its KV cache.",
    )


def _missing_cache_finding(name: str) -> Finding:
    return Finding(
        kind="attention_missing_kv_cached",
        template=name,
        detail=f"attention component {name!r} declares neither "
               f"`{_CACHE_ENTRIES}` (per-token KV nodes) nor a "
               f"recurrent `state:` under `{_CACHE_ENTRIES}`, and does not "
               "read an external persisted cache stream across all "
               "decode-path calls — inference can't tell what enters the "
               "KV cache and falls back to a dim heuristic.",
    )


def check_field_contracts(resolved, *, analysis=None) -> List[dict]:
    """The robust, FP-free declaration-consistency contracts.

    When every decode-path attention component (and its `decode_variant`)
    declares its own `cache.entries`, this runs purely over `resolved`. When
    any decode-path attention omits own `cache.entries` (cross-layer KV
    sharing / borrowing), borrow proof is read from `eval.cache`'s single-walk
    lineage (`borrowed_by_call` + `context_span_gaps` + `derive`) over every
    decode-path call site — never from graph-syntax heuristics.
    """
    out: List[dict] = []
    # Components the language model runs (`Program.walked_components`). A
    # component only an encoder reaches runs in the encode phase and keeps
    # no cache to declare.
    program = Program.of(resolved)
    decode_path = program.walked_components
    reachable = list(iter_reachable_components(resolved))

    views: Dict[str, Optional[_LineageView]] = {}

    def _view(phase: str) -> Optional[_LineageView]:
        if phase in views:
            return views[phase]
        view: Optional[_LineageView] = None
        if _can_reuse_analysis(analysis, phase):
            try:
                view = _LineageView(analysis)
            except _INFRASTRUCTURE:
                raise
            except Exception:
                view = None
        if view is None:
            try:
                dep = Deployment(program).at(
                    batch=1, input_tokens=_DECODE_CHECK_CACHE_LEN,
                )
                if phase == "decode":
                    dep = dep.during(
                        "decode", cache_len=_DECODE_CHECK_CACHE_LEN,
                    )
                else:
                    dep = dep.during("prefill")
                view = _LineageView(dep.analyze())
            except _INFRASTRUCTURE:
                raise
            except Exception:
                view = None
        views[phase] = view
        return view

    for name, bg in reachable:
        role = bg.role
        if roles.kind_of(role) != "attention":
            continue
        if _is_attention_alias(resolved.spec, bg):
            continue

        kv_label = bg.kv_label
        kv_cached = bg.kv_cached or []

        # (1) attention ⟹ cache.family declared. Without it the inference KV
        # classifier falls back to the dim heuristic the explicit topology
        # was meant to replace.
        if not kv_label:
            out.append(_missing_label_finding(name))

        # (2) attention ⟹ a declared KV state: either cache.entries of graph
        # nodes (per-token growing streams) or a `state:` entry under
        # cache.entries (constant-size recurrent state — linear attention /
        # SSM) — OR, when own entries are empty, every decode-path invocation
        # must read at least one external persisted `CacheRef` with zero
        # uncovered `context_span_gaps` (verified via `eval.cache`).
        # Asked of decode-path attention only: an encoder's attention caches
        # nothing by construction.
        if name in decode_path and not kv_cached and not bg.kv_states:
            prefill_sub = phase_form(bg, "prefill") is not None
            decode_sub = phase_form(bg, "decode") is not None
            pv = _view("prefill")
            dv = _view("decode")
            prefill_ok = (
                pv is not None
                and pv.all_calls_backed(name, allow_owned=not prefill_sub)
            )
            decode_ok = (
                dv is not None
                and dv.all_calls_backed(name, allow_owned=not decode_sub)
            )
            if not (prefill_ok and decode_ok):
                out.append(_missing_cache_finding(name))

    # Check `decode_variant` forms as well: `iter_reachable_components` walks
    # the prefill graph and does not follow `decode_variant`, so a decode form
    # that drops `cache.family` or `cache.entries` without borrowing external
    # persisted KV must be caught here too.
    if any(bg.decode_variant for _, bg in reachable):
        rebound = rebind_decode_variants(resolved, "decode")
        if rebound is not None:
            seen_twin_labels: Set[str] = set()
            seen_twin_caches: Set[Tuple[str, str]] = set()
            for name, bg in reachable:
                twin_name = bg.decode_variant
                if not twin_name:
                    continue
                twin = rebound.spec.get_block(name)
                if roles.kind_of(twin.role) != "attention":
                    continue
                if _is_attention_alias(rebound.spec, twin):
                    continue
                if not twin.kv_label and twin_name not in seen_twin_labels:
                    seen_twin_labels.add(twin_name)
                    out.append(_missing_label_finding(twin_name))
                if (
                    name in decode_path
                    and not twin.kv_cached
                    and not twin.kv_states
                ):
                    dv = _view("decode")
                    twin_ok = (
                        dv is not None
                        and dv.all_calls_backed(name, allow_owned=False)
                    )
                    key = (twin_name, name)
                    if not twin_ok and key not in seen_twin_caches:
                        seen_twin_caches.add(key)
                        out.append(_missing_cache_finding(twin_name))

    return out


def run_type_contract_checks(
    model_id: str, resolved, *, analysis=None,
) -> List[dict]:
    """Declaration-consistency contracts on spec KV/attention fields.
    Best-effort collection; the orchestrator gates every emitted contract.
    (`model_id` accepted for signature parity
    with the other check entry points; not needed here.)"""
    return check_field_contracts(resolved, analysis=analysis)
