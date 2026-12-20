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

import math
from typing import Dict, List, Optional, Set, Tuple

import sympy as sp

import backend.arch.roles as roles
from backend.arch.op_names import membership_is, op_names
from backend.arch.eval.cache import (
    borrowed_by_call,
    context_span_gaps,
    derive,
    live_covered_by_call,
    owned_by_call,
)
from backend.arch.eval.dim import same_law, value_of, varies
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
    """Single-walk cache ownership, cross-layer borrow, and explicit live-only
    lineage from `eval.cache`, computed once per phase when any decode-path
    attention component omits own `cache.entries`."""

    def __init__(self, analysis) -> None:
        self.analysis = analysis
        self.program = analysis.program
        self.direct_owned = derive(analysis)
        self.subtree_owned = owned_by_call(analysis)
        self.borrowed = borrowed_by_call(analysis)
        self.live_only = live_covered_by_call(analysis)
        self.gap_readers = frozenset(
            gap.reader for gap in context_span_gaps(analysis)
        )

    def calls_of(self, name: str) -> List:
        return [
            node for node in self.program.language_nodes()
            if node.children and node.op == name
        ]

    def call_backed(
        self,
        call,
        *,
        allow_direct_owned: bool = True,
        allow_slot_owned: bool = True,
    ) -> bool:
        """True iff `call` has zero context-span gaps in its subtree AND is
        backed by at least one of:
          1. Subtree-owned persisting cache (direct on `call` when
             `allow_direct_owned`, or in a parameterized child/descendant slot
             when `allow_slot_owned`);
          2. External persisting `CacheRef` borrowed from outside `call`'s
             subtree (`borrowed_by_call`);
          3. Explicit live-only coverage (`step_kv` live branches covering
             every K/V reader input in `call`'s subtree).
        """
        subtree = _subtree_uids(call)
        if self.gap_readers and (self.gap_readers & subtree):
            return False
        if allow_direct_owned:
            entry = self.direct_owned.get(call)
            if entry is not None and entry.persists and entry.tensors:
                return True
        if allow_slot_owned:
            sub_owned = self.subtree_owned.get(call)
            if sub_owned and any(
                ref.component != call.uid and ref.component in subtree
                for ref in sub_owned
            ):
                return True
        if self.borrowed.get(call):
            return True
        return call.uid in self.live_only

    def all_calls_backed(
        self,
        name: str,
        *,
        allow_direct_owned: bool = True,
        allow_slot_owned: bool = True,
    ) -> bool:
        """Universal check across every decode-path invocation of `name`."""
        calls = self.calls_of(name)
        if not calls:
            return False
        return all(
            self.call_backed(
                call,
                allow_direct_owned=allow_direct_owned,
                allow_slot_owned=allow_slot_owned,
            )
            for call in calls
        )

    def owned_by_path(self, name: str) -> Dict[str, bool]:
        """Per call-site `aggregation_id` flag of whether `call`'s subtree owns
        any persisting cache tensor."""
        return {
            call.aggregation_id: bool(self.subtree_owned.get(call))
            for call in self.calls_of(name)
        }


_SCORE_OPS = op_names(
    "attention_score", "attention_score_unscaled", "dsa_attention_score",
    "swa_attention_score",
    covers=membership_is(
        "the score half of an attention kernel, as the op declaration says",
        lambda _name, spec: spec.attention_kernel == "score"))
_APPLY_OPS = op_names(
    "attention_apply", "dsa_attention_apply", "swa_attention_apply",
    covers=membership_is(
        "the apply half of an attention kernel, as the op declaration says",
        lambda _name, spec: spec.attention_kernel == "apply"))


def _input_uid(node, index: int) -> Optional[int]:
    refs = tuple(node.inputs_obj or ())
    if index >= len(refs) or refs[index].src is None:
        return None
    return refs[index].src.uid


def _kv_context_agreement_findings(name: str,
                                   view: Optional[_LineageView]
                                   ) -> List[dict]:
    """K and V must consume the same dictated context law.

    The score's K operand and the apply's V operand can each carry a
    `KVLength` (a cache view, a live marker, a feature row, or a sequence
    union).  When both do, they are the two halves of one attention context
    and their row and pair laws must agree.  A selection tensor's padded
    width is deliberately not consulted: it is not a KV row count.
    """
    if view is None:
        return []
    out: List[dict] = []
    for call in view.calls_of(name):
        subtree = _subtree_uids(call)
        nodes = [node for node in view.program.language_nodes()
                 if node.uid in subtree]
        score = next((node for node in nodes if node.op in _SCORE_OPS), None)
        apply = next((node for node in nodes if node.op in _APPLY_OPS), None)
        if score is None or apply is None:
            continue
        k_uid = _input_uid(score, 1)
        v_uid = _input_uid(apply, 1)
        if k_uid is None or v_uid is None:
            continue
        k = view.analysis.kv_lengths.get(k_uid)
        v = view.analysis.kv_lengths.get(v_uid)
        if k is None or v is None:
            continue
        disagreements = []
        if not same_law(k.read, v.read):
            disagreements.append(f"rows {k.read} != {v.read}")
        if not same_law(k.symbolic, v.symbolic):
            disagreements.append(
                f"symbolic rows {k.symbolic} != {v.symbolic}")
        if (k.pairs is None) != (v.pairs is None):
            disagreements.append("one states live pairs and the other does not")
        elif (k.pairs is not None and v.pairs is not None
              and not same_law(k.pairs, v.pairs)):
            disagreements.append(f"live pairs {k.pairs} != {v.pairs}")
        if disagreements:
            out.append(Finding(
                kind="kv_context_law_disagreement", template=name,
                detail=(f"attention component {name!r} scores K from "
                        f"{score.display_path} and applies V from "
                        f"{apply.display_path}, but their context laws "
                        "disagree: " + "; ".join(disagreements)),
            ))
    return out


def _can_reuse_analysis(analysis, phase: str) -> bool:
    if analysis is None:
        return False
    rule = analysis.rule
    if rule is None or rule.phase is None or rule.phase != phase:
        return False
    if analysis.binding is None:
        return False
    s_kv = value_of(analysis.binding.get("s_kv"))
    if s_kv is None or varies(s_kv) or isinstance(s_kv, bool):
        return False
    if phase == "decode":
        if isinstance(s_kv, (int, float)):
            return math.isfinite(s_kv) and s_kv > 1
        if (
            isinstance(s_kv, sp.Basic)
            and s_kv.is_number
            and s_kv.is_real
            and s_kv.is_finite
        ):
            return bool(s_kv > 1)
        return False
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


def _decode_variant_drift_finding(
    template: str, base_name: str, twin_name: str, *, reverse: bool,
) -> Finding:
    if reverse:
        detail = (
            f"decode_variant {twin_name!r} of {base_name!r} omits "
            f"`{_CACHE_ENTRIES}` while prefill form {base_name!r} declares "
            "own cached entries — prefill and decode cache ownership must "
            "match (do not drop own entries in `decode_variant` to borrow "
            "an external stream)."
        )
    else:
        detail = (
            f"attention component {base_name!r} omits `{_CACHE_ENTRIES}` "
            f"while its `decode_variant` {twin_name!r} declares own cached "
            "entries — prefill and decode cache ownership must match."
        )
    return Finding(
        kind="attention_missing_kv_cached",
        template=template,
        detail=detail,
    )


def check_field_contracts(resolved, *, analysis=None, ctx=None) -> List[dict]:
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
    program = ctx.program if ctx is not None else Program.of(resolved)
    decode_path = program.walked_components
    reachable = list(iter_reachable_components(resolved))

    views: Dict[str, Optional[_LineageView]] = {}

    def _view(phase: str) -> Optional[_LineageView]:
        if phase in views:
            return views[phase]
        view: Optional[_LineageView] = None
        try:
            if _can_reuse_analysis(analysis, phase):
                view = _LineageView(analysis)
        except _INFRASTRUCTURE:
            raise
        except Exception:
            view = None
        if view is None:
            try:
                if ctx is not None:
                    walked = ctx.analysis(
                        phase,
                        batch=1,
                        input_tokens=_DECODE_CHECK_CACHE_LEN,
                    )
                else:
                    dep = Deployment(program).at(
                        batch=1, input_tokens=_DECODE_CHECK_CACHE_LEN,
                    )
                    if phase == "decode":
                        dep = dep.during(
                            "decode", cache_len=_DECODE_CHECK_CACHE_LEN,
                        )
                    else:
                        dep = dep.during("prefill")
                    walked = dep.analyze()
                view = _LineageView(walked)
            except _INFRASTRUCTURE:
                raise
            except Exception:
                view = None
        views[phase] = view
        return view

    rebound = (
        (ctx.rebound_spec("decode") if ctx is not None
         else rebind_decode_variants(resolved, "decode"))
        if any(bg.decode_variant for _, bg in reachable)
        else None
    )

    for name, bg in reachable:
        role = bg.role
        if roles.kind_of(role) != "attention":
            continue
        if _is_attention_alias(resolved.spec, bg):
            continue

        for phase in ("prefill", "decode"):
            out.extend(_kv_context_agreement_findings(name, _view(phase)))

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
        # must be backed (subtree-owned slot cache, external persisted
        # `CacheRef`, or explicit `step_kv` live-only coverage) with zero
        # uncovered `context_span_gaps` (verified via `eval.cache`).
        # Asked of decode-path attention only: an encoder's attention caches
        # nothing by construction.
        if name in decode_path and not kv_cached and not bg.kv_states:
            twin_name = bg.decode_variant
            twin = (
                rebound.spec.get_block(name)
                if twin_name and rebound is not None
                else None
            )
            twin_is_attn = (
                twin is not None
                and roles.kind_of(twin.role) == "attention"
                and not _is_attention_alias(rebound.spec, twin)
            )
            if twin_is_attn and (twin.kv_cached or twin.kv_states):
                out.append(_decode_variant_drift_finding(
                    name, name, twin_name, reverse=False,
                ))
                continue
            prefill_sub = phase_form(bg, "prefill") is not None
            decode_sub = phase_form(bg, "decode") is not None
            pv = _view("prefill")
            dv = _view("decode")
            prefill_ok = (
                pv is not None
                and pv.all_calls_backed(
                    name,
                    allow_direct_owned=not prefill_sub,
                    allow_slot_owned=True,
                )
            )
            decode_ok = (
                dv is not None
                and dv.all_calls_backed(
                    name,
                    allow_direct_owned=not decode_sub,
                    allow_slot_owned=True,
                )
            )
            if not (prefill_ok and decode_ok):
                out.append(_missing_cache_finding(name))

    # Check `decode_variant` forms as well: `iter_reachable_components` walks
    # the prefill graph and does not follow `decode_variant`, so a decode form
    # that drops `cache.family` or `cache.entries` without borrowing external
    # persisted KV — or drops own `entries` declared by the prefill form
    # (reverse ownership drift) — must be caught here too.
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
                key = (twin_name, name)
                base_has_own = bool((bg.kv_cached or []) or bg.kv_states)
                if base_has_own:
                    if key not in seen_twin_caches:
                        seen_twin_caches.add(key)
                        out.append(_decode_variant_drift_finding(
                            twin_name, name, twin_name, reverse=True,
                        ))
                else:
                    dv = _view("decode")
                    twin_ok = (
                        dv is not None
                        and dv.all_calls_backed(
                            name,
                            allow_direct_owned=False,
                            allow_slot_owned=True,
                        )
                    )
                    if twin_ok and phase_form(bg, "prefill") is None:
                        pv = _view("prefill")
                        if pv is None or (
                            pv.owned_by_path(name) != dv.owned_by_path(name)
                        ):
                            twin_ok = False
                    if not twin_ok and key not in seen_twin_caches:
                        seen_twin_caches.add(key)
                        out.append(_missing_cache_finding(twin_name))

    return out


def run_type_contract_checks(
    model_id: str, resolved, *, analysis=None, ctx=None,
) -> List[dict]:
    """Declaration-consistency contracts on spec KV/attention fields.
    Best-effort collection; the orchestrator gates every emitted contract.
    (`model_id` accepted for signature parity
    with the other check entry points; not needed here.)"""
    return check_field_contracts(resolved, analysis=analysis, ctx=ctx)
