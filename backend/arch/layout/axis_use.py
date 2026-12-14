"""axis_use — the tagged upgrade of `couples_on`, per (op, axis).

`couples_on` says WHICH axes an op couples along; it deliberately does
not say HOW. Layout needs the HOW — contract produces a Partial, normalize
demands the whole axis unless an online plan exists, window/recurrent
gate context sharding, route marks the seam pair — so every coupled axis
gets a category here. The registration GATE form is inherited unchanged:
the completeness tests assert this registry and `couples_on` agree
exactly (an axis declared coupled but untagged, or tagged but not
declared, is a hard failure), and custom ops are inside the gate.

Categories are the closed six of the design. An explicit `SEPARABLE`
entry is a reviewed decision that the coupling is NOT a dataflow
dependence of this op — attention's pairing axes (a joint [s_q, s_kv]
output over two sharded inputs) couple geometrically and are governed by
the attention kernel plan, not by axis_use. Geometry ops (concat/slice/
view_*) are exempt as a NAMED set: their coupling is the
transfer matrix's business.

The `param` of contract/normalize names the whole-axis statistic in op
terms (sum, max, softmax, rms, sinkhorn, topk…). This namespace is WIDER
than the Value-reducer vocabulary, and the two meet at exactly one place:
a contract param that names a registered payload schema IS that reducer,
and the Partial the walk leaves carries it. Every other param — softmax,
rms, top2_sum, group_max — names a statistic with no registered
accumulator, so it demands the whole axis or its own execution plan, and
only a plan declaring an online form turns a normalize into a Partial.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from backend.arch import dims
from backend.arch.axis_propagation import (ROW_SCATTER_AXES,
                                          SPATIAL_MERGE_AXES,
                                          VIEW_MERGE_AXES, dim_map,
                                          operand_labels_before_walk,
                                          signature_for)
from backend.arch.op_names import membership_is, must_cover, op_keyed
from backend.arch.ops import OP_REGISTRY
from backend.arch.ops_base import AXIS_USE_RECURRENT
from backend.arch.schema.custom_ops import AXIS_USE_CATEGORIES
from backend.arch.shape_node import ShapeProbe

from .value import PENDING_MERGE_KINDS

SEPARABLE = "separable"
CONTRACT = "contract"
NORMALIZE = "normalize"
WINDOW = "window"
#: One word, declared with the vocabulary (`ops_base`), because the layout
#: FAMILY of a recurrence is spelled the same and the two are different
#: vocabularies.
RECURRENT = AXIS_USE_RECURRENT
ROUTE = "route"
CATEGORIES = (SEPARABLE, CONTRACT, NORMALIZE, WINDOW, RECURRENT, ROUTE)
assert CATEGORIES == AXIS_USE_CATEGORIES, "one vocabulary, declared in schema"

#: The plan family the attention kernel's axes belong to, spelled once: a tag
#: writes it to hand an axis over, and `plan_seam` reads it to find the
#: operands that plan places. A misspelling on either side would read as
#: "no plan owns this", which is the silent half of the answer.
#:
#: Not `OpSpec.attention_kernel`, which shares the spelling and means
#: something else: that field is a PORT ROLE (`"score"` / `"apply"` — which
#: end of the kernel an op is), while this is the name of the PLAN that
#: places axes. The two sets differ: ten ops tag this plan while declaring no
#: role at all — every attention softmax, the DSA indexer's score, and
#: `relative_distance_bias` — so "is this node the kernel" and "does this
#: axis belong to the kernel's plan" are two questions with two readers.
ATTENTION_KERNEL = "attention_kernel"


#: Contract statistics whose mergeable-summary schema is REGISTERED in the
#: closed payload vocabulary; only these may become a generic Partial under
#: sharding. A top-2 summary is mergeable too (algebraic in Gray et al.'s
#: aggregate classification — MaxN/MinN), but it has no registered schema,
#: so it demands the whole axis or a dedicated plan — structurally, not
#: via prose.
#:
#: Bound to the payload vocabulary rather than restated: a statistic is
#: admissible here exactly when `value.py` registers a payload schema for
#: it, so the two cannot drift. Restating the names is what let `max` sit
#: in PENDING_MERGE_KINDS with a ("value",) schema while this gate still
#: refused it.
REGISTERED_MERGE_STATISTICS = PENDING_MERGE_KINDS


@dataclass(frozen=True)
class AxisUse:
    category: str
    param: str = ""      # statistic / state schema / window reach
    plan: str = ""       # owning plan family, when distributed behavior
                         # is plan-owned (machine-readable, not prose)
    note: str = ""       # why, when the tag alone would surprise

    @property
    def admits_deferred_reduction(self) -> bool:
        """Whether the generic rule (sharded contract -> Partial) applies.
        False for exotic statistics and plan-owned axes: they require the
        whole axis or their plan, never a generic accumulator."""
        return (self.category == CONTRACT
                and self.param in REGISTERED_MERGE_STATISTICS
                and not self.plan)

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"axis_use category {self.category!r} is not "
                             "in the closed vocabulary")
        if self.category in (CONTRACT, NORMALIZE) and not self.param:
            raise ValueError(f"{self.category} requires the whole-axis "
                             "statistic as param")
        if self.category == WINDOW and not self.param:
            raise ValueError("window requires its reach as param — conv "
                             "kernel, sliding window, pool ratio and RoPE "
                             "pairing are different windows")
        if self.category == RECURRENT and self.param:
            # The other half of the same policy this method states for
            # contract / normalize / window, and the same sentence
            # `ops_base.AxisUseDecl` gives an author: a recurrent tag's
            # content is the tag, so a param here would be read by nobody.
            raise ValueError("recurrent takes no param: the axes the state "
                             "runs along are the tagged ones, and no law "
                             "reads a per-axis state name (use `note`)")


def _c(param, note=""):
    return AxisUse(CONTRACT, param, note=note)


def _n(param, note=""):
    return AxisUse(NORMALIZE, param, note=note)


_R = AxisUse(ROUTE)


def _w(param, note=""):
    return AxisUse(WINDOW, param, note=note)
_PAIR = AxisUse(SEPARABLE, plan=ATTENTION_KERNEL,
                note="pairing axis of a joint attention output; sharding "
                     "it is the attention kernel plan's business "
                     "(online/pcp/ulysses), not a dataflow dependence of "
                     "this op")

#: Geometry ops: coupling consumed by the transfer matrix, no axis_use.
#: The exemption is an explicit AXIS MAP, not a name skip — if an exempted
#: op's couples_on drifts, the gate fires.
GEOMETRY_COUPLES = op_keyed({
    "concat": ("in_a", "in_b"),
    "kv_feature_concat": ("in_a", "in_b"),
    "kv_stream_concat": ("s_a", "s_b"),
    "slice": ("in", "out"),
    "view_split": ("in",),
}, covers=membership_is(
    "the exemption and `AXIS_USE` PARTITION the ops that declare a coupled "
    "axis and carry no `layout_family`: whichever of the two an op is in, "
    "the other's rule stops claiming it, and an op in neither is claimed by "
    "both. The exemption is an explicit axis map, so a drift in an exempted "
    "op's `couples_on` fires in `registry_violations` too",
    lambda name, spec: bool(spec.couples_on) and spec.layout_family is None
    and name not in AXIS_USE))
def _merges_axes(spec: Any) -> bool:
    """Whether this op's DimMap REGROUPS axes — folds two of the arriving
    tensor's into one output axis.

    Probed off the DimMap rather than named, because that is where the fact
    lives: `_position_violations` reads the same map to check the positions
    an entry declares, so the set that must have an entry and the check on
    the entries it has come from one place.
    """
    for rank in range(2, 6):
        try:
            sources = dim_map(spec, ShapeProbe.probe(),
                              in_ranks=(rank,) * max(1, len(spec.operand_shapes)))
        except (ValueError, IndexError, KeyError, AttributeError):
            continue
        if any(source.kind == "merge" for source in sources or ()):
            return True
    return False


#: Geometry ops that couple axes by POSITION of the arriving tensors, not by
#: label: their `couples_on` is empty, and the positions are the op's own
#: declaration (imported, never restated) — the axes its DimMap regroups, or,
#: for an op that regroups none, the axis at which its operands' templates
#: differ (a row scatter's x positions against v's rows: the row co-shard is
#: `geometry.scatter_rows`'s law).
GEOMETRY_POSITIONS = op_keyed({
    "view_merge": VIEW_MERGE_AXES,
    "spatial_merge": SPATIAL_MERGE_AXES,
    "scatter_rows_replace": ROW_SCATTER_AXES,
    "scatter_rows_add": ROW_SCATTER_AXES,
}, covers=must_cover(
    "an op not named here couples no axis it leaves unnamed: either it "
    "names its coupled axes in `couples_on` (and then `AXIS_USE` or "
    "`GEOMETRY_COUPLES` must cover it, which `registry_violations` demands "
    "in both directions) or it couples nothing. Each entry here is checked "
    "against the op's own DimMap by `_position_violations`. The bound is "
    "the one the DimMap itself states: an op that MERGES axes regroups "
    "them, and a regrouped axis is coupled by position and by nothing it "
    "names — a row scatter, which merges nothing, is here on the other "
    "half of `_position_violations`'s law and needs no bound to be right. "
    "A processor step is excluded because its regrouping belongs to a "
    "DIFFERENT law: `geometry.media_rows` places `patchify` and its "
    "siblings off `_ITEM_OWN_AXES`, not off the transfer matrix",
    lambda name, spec: _merges_axes(spec) and spec.processor_step is None))
GEOMETRY_OPS = (*GEOMETRY_COUPLES, *GEOMETRY_POSITIONS)

def _axis_use_covers(name: str, spec: Any) -> bool:
    """The set `AXIS_USE` must name, read off the ops themselves: every op
    that declares a coupled axis and does not hand the HOW to someone else
    — a `layout_family` carrying its own tags, or the geometry exemption
    whose coupling is the transfer matrix's.

    The docstring under this used to assert the same sentence in prose
    ("covering exactly the non-geometry couples_on set"). `registry_violations`
    has always checked it, but only when something called it; stated here it
    is the same claim in a form the generic gate runs.
    """
    return bool(spec.couples_on) and spec.layout_family is None \
        and name not in GEOMETRY_OPS


#: op -> axis -> AxisUse, covering exactly the non-geometry couples_on set.
AXIS_USE = op_keyed({
    # ---- contract family ------------------------------------------------
    "linear": {"in": _c("sum")},
    "linear_param": {"in": _c("sum")},
    "linear_external_weight": {"in": _c("sum")},
    "per_head_linear": {"in": _c("sum")},
    "embedding": {"n_vocab": _c("sum", "one-hot table contraction; "
                                       "vocab-parallel yields Partial(sum)")},
    "hash_embedding": {"n_vocab": _c("sum", "one-hot table contraction per "
                                            "hashed row; vocab-parallel "
                                            "yields Partial(sum)")},
    "sum_reduce": {"in": _c("sum")},
    "max_reduce": {"in": _c("max")},
    "token_sample": {"n_vocab": _n("sample",
        "the selected id is not a mergeable sum; a vocabulary cut is "
        "repaired to whole before the boundary")},
    "group_top2_sum": {"in": _c("top2_sum", "the axis disappears but the "
                                            "statistic is NOT plain sum: "
                                            "local-top2-then-sum of shards "
                                            "!= global top2 — sharded "
                                            "arrival demands the whole axis "
                                            "or a dedicated merge plan, "
                                            "never Partial(sum)")},
    "group_max": {"in": _c("group_max", "the axis disappears into one "
                                        "maximum PER GROUP, which is not "
                                        "the whole-axis `max` statistic: a "
                                        "shard holding part of every group "
                                        "could merge by max, but the groups "
                                        "are a reshape of the same axis the "
                                        "cut falls on, so promoting it needs "
                                        "its own case analysis and recosts "
                                        "the DSv2 router and the M3 indexer. "
                                        "Until then it demands the whole "
                                        "axis")},
    "hc_mix": {"n_hidden_copies": _c("sum")},
    "attn_res_combine": {"Sar": _n("softmax"), "d_model": _c("sum")},
    "learned_query_attn_res": {
        "Sar": _n("softmax"), "d_model": _c("sum")},
    "indexer_logits": {
        "d_indexer_head": _c("sum"),
        "n_indexer_heads": _c("sum", "head-weighted score folds the head "
                                     "axis in"),
        "s_query": _PAIR,
        "s_kv": _PAIR,
    },
    # ---- attention pairing + online chain --------------------------------
    "attention_score": {"d_head": _c("sum"), "s_query": _PAIR,
                        "s_kv": _PAIR},
    # The unscaled score is the same contraction over the same axes; only the
    # constant inside the formula differs.
    "attention_score_unscaled": {"d_head": _c("sum"), "s_query": _PAIR,
                                 "s_kv": _PAIR},
    "attention_apply": {
        "s_kv": AxisUse(CONTRACT, "online_attention",
                        plan=ATTENTION_KERNEL,
                        note="consumed by the online chain; sharded s_kv "
                             "is legal exactly when the kernel plan "
                             "declares the online form"),
        "s_query": _PAIR,
    },
    "dsa_attention_score": {"d_head": _c("sum"), "s_query": _PAIR,
                            "s_kv": _PAIR},
    "dsa_attention_apply": {"s_kv": AxisUse(CONTRACT, "online_attention",
                                            plan=ATTENTION_KERNEL),
                            "s_query": _PAIR},
    # ---- normalize family -------------------------------------------------
    # The cast's scale is an amax, and the strongest case is one per TOKEN:
    # the whole row decides the scale, exactly as the RMS does. A per-group
    # scale (`activation_granularity: per-group:128`) is weaker — a cut of
    # `dim` into multiples of the group leaves every group whole — but which
    # of the two a cell runs is the deployment's
    # (`ActivationFormat.granularity`), not the op's, so the declaration here
    # is the one that holds either way.
    "quantise_activation": {"dim": _n("amax")},
    "rmsnorm": {"dim": _n("rms")},
    "rmsnorm_one_plus": {"dim": _n("rms")},
    "rmsnorm_unscaled": {"dim": _n("rms")},
    "l2norm": {"dim": _n("l2")},
    "hadamard_transform": {"dim": _n("hadamard", "every output channel is a signed sum over the whole axis")},
    "layernorm": {"dim": _n("mean_var")},
    "softmax": {"s_kv": AxisUse(NORMALIZE, "softmax",
                                plan=ATTENTION_KERNEL,
                                note="the online form is the attention "
                                     "plan's LSE stream — without the plan "
                                     "this axis must arrive whole")},
    "softmax_with_sink": {"s_kv": AxisUse(NORMALIZE, "softmax",
                                          plan=ATTENTION_KERNEL,
                                          note="same LSE stream plus a "
                                               "per-head sink")},
    "dsa_softmax": {"s_kv": AxisUse(NORMALIZE, "softmax",
                                    plan=ATTENTION_KERNEL)},
    "softmax_act": {"dim": _n("softmax", "the normalized axis — node.axis, "
                                         "default last (a router's n_experts)")},
    "normalize_sum_one": {"in": _n("sum")},
    "hc_split_sinkhorn": {"d_hc_mix": _n("sinkhorn")},
    "topk": {"in": _n("topk", "whole-axis selection, axis survives "
                              "TRUNCATED (extent k) — no generic online "
                              "form: never produces an accumulator; the "
                              "axis is n_experts, never sharded "
                              "(decision 6)")},
    "dsa_topk_mask": {"s_kv": AxisUse(NORMALIZE, "topk",
                                      plan=ATTENTION_KERNEL,
                                      note="decision 6: under dcp the "
                                           "top-k-of-top-k merge is "
                                           "plan-internal communication, "
                                           "and NO accumulator ever leaves "
                                           "the plan")},
    # ---- window family ----------------------------------------------------
    "conv1d": {"C_in": _c("sum"), "s_ctx": _w("kernel_size-1 halo")},
    "conv2d": {"C_in": _c("sum"), "s_ctx": _w("kernel window halo")},
    "swa_attention_score": {
        "d_head": _c("sum"),
        # The window says WHICH keys a query attends; who places that axis
        # across ranks is still the kernel plan's, exactly as on the dense
        # score (`_PAIR`) and on this score's own apply. The reach and the
        # placement are two facts about one axis, so the tag carries both:
        # dropping the plan here would read as "this operand never crosses
        # the kernel's seam", which is how the windowed K edge stayed
        # outside the seam law while `_score_pair` placed it through it.
        "s_kv": AxisUse(WINDOW, "s_window", plan=ATTENTION_KERNEL),
        "s_query": _PAIR,
    },
    "swa_attention_apply": {
        "s_kv": AxisUse(CONTRACT, "online_attention",
                        plan=ATTENTION_KERNEL,
                        note="contract WITHIN the sliding window (phase-0: "
                             "window + contract composite); the window "
                             "reach s_window is the plan's fact"),
        "s_attend": AxisUse(CONTRACT, "online_attention",
                            plan=ATTENTION_KERNEL,
                            note="the probabilities' side of the same "
                                 "banded contraction: one query's window"),
        "s_query": _PAIR,
    },
    "swa_softmax": {"s_attend": AxisUse(NORMALIZE, "softmax",
                                    plan=ATTENTION_KERNEL,
                                    note="window-bounded")},
    "swa_softmax_with_sink": {"s_attend": AxisUse(NORMALIZE, "softmax",
                                              plan=ATTENTION_KERNEL,
                                              note="window-bounded + "
                                                   "per-head sink")},
    "swa_softmax_key0_bias": {"s_attend": AxisUse(NORMALIZE, "softmax",
                                              plan=ATTENTION_KERNEL,
                                              note="window-bounded + "
                                                   "per-head key-0 bias")},
    # One sink logit per (request, query, head) joins the same denominator,
    # so the normalized axis is the same axis under the same plan. Declared
    # on `s_attend` — the keys one query attends — because the op serves a
    # dense layer and a windowed one, and that is the label both bind.
    "token_sink_softmax": {"s_attend": AxisUse(NORMALIZE, "softmax",
                                              plan=ATTENTION_KERNEL,
                                              note="per-token, per-head "
                                                   "sink in the denominator")},
    # The window as a property of the TENSOR, not of whoever scores it:
    # same reach as `swa_attention_score.s_kv`, carried on the stream.
    "sliding_window_kv": {"s_in": _w("s_window")},
    "kv_cache_view": {"s_in": _w("s_kv")},
    "rope": {"dim": _w("pairing dim/2", "rotation couples element "
                                       "pairs, not a sliding window")},
    "rope_emb": {"dim": _w("pairing dim/2")},
    "rope_emb_inverse": {"dim": _w("pairing dim/2")},
    "mrope": {"dim": _w("pairing dim/2")},
    "rope_2d": {"dim": _w("pairing dim/2")},
    "xdrope": {"dim": _w("pairing dim/2")},
    # ---- recurrent family ---------------------------------------------------
    # A recurrent tag takes no `param`: the axes the state runs along are the
    # tagged ones, which is the whole of what a law reads off it.
    "mamba2_scan": {"s_ctx": AxisUse(RECURRENT,
                                     note="the scan absorbs every earlier "
                                          "token into the state"),
                    "d_ssm_state": AxisUse(RECURRENT,
                                           note="the state's own width")},
    "gated_delta_rule": {"s_ctx": AxisUse(RECURRENT,
                                          note="the delta rule absorbs every "
                                               "earlier token"),
                         "d_lin_k_head": AxisUse(RECURRENT,
                                                 note="the key width folds "
                                                      "into the state")},
    # ---- route family -------------------------------------------------------
    "permute": {"B": _R, "s_ctx": _R},
    "combine": {"n_expert_copies": _R, "M": _R},
    "hash_route": {"n_vocab": _R},
    "gather": {"in": _R},
    "group_mask_apply": {"in": _R, "n_groups_active": _R},
    # Two gathers whose index is arithmetic rather than an operand, so the
    # axis they read along has to be local: which element an output reads is
    # a query-key distance, or a position filtered against an anchor, and
    # neither is a bound this layer can shard on. Same repair as `gather`'s
    # own `in` — re-partition the operand, nothing to reduce.
    #
    # The bias's other two axes are the score matrix's own pairing axes, and
    # it is a producer of that matrix: a head repartition moves the cut off
    # the query rows at the kernel's entry, so passing the operand's cut
    # through would hand the `add` two layouts that do not tile.
    "relative_distance_bias": {"in": _R, "s_query": _PAIR,
                               "s_attend": _PAIR},
    # Both of a draft index builder's operand axes couple the same way: the
    # rows end at the anchor every draft row is built from, and the width is
    # filtered and compacted by position, so a cut of either leaves a rank
    # without something no bound here can fetch. Re-partition, nothing to
    # reduce — `gather`'s own `in`.
    "reuse_target_topk_indices": {"target_rows": _R, "in": _R},
}, covers=membership_is(
    "every op that declares a coupled axis and hands the HOW to nobody "
    "else — no `layout_family` of its own, and not the geometry exemption "
    "whose coupling is the transfer matrix's",
    _axis_use_covers))

def coupled_axes(node: Any, rank: int, in_ranks: Tuple[int, ...]
                 ) -> Optional[Tuple[Tuple[int, str], ...]]:
    """`(position, label)` for each of the op's `couples_on` labels, located
    in the signature that describes this `rank`-axis node; None when no
    signature does.

    Where a coupled axis SITS is the op's own statement — its operand
    template names the axis and `couples_on` names the label — and a handler
    that needs it reads it here instead of hard-coding a position. Both
    readers ask the same question: a normalization needs the axis it
    normalizes whole (`linear.normalize_axis`), a gather needs the axis it
    indexes along whole (`geometry.index_gather`), and neither should learn
    the position from anywhere but the declaration. A node no signature
    describes gets None: which axis the op couples along is then nobody's
    statement, and a handler refuses rather than guessing the last one.

    An op that declares no coupled axis gets the empty tuple, which is an
    ANSWER and not a missing one. Folding it into None instead made the
    caller's two refusals print the wrong one of the two
    (`hold_coupled_whole` has a message for each, and the one about an op
    coupling nothing was unreachable).

    `in_ranks` is the arriving operands, and it carries `signature_for`'s
    contract unchanged — required and non-None: WHICH declared form describes
    this node is answered from the operands that arrived at it. Every reader
    is a layout law receiving the arriving shapes.
    """
    spec = OP_REGISTRY.get(node.op)
    if spec is None:
        return None
    if not spec.couples_on:
        return ()
    sig = signature_for(spec, node, rank, in_ranks)
    if sig is None or not sig.ins:
        return None
    labels = sig.ins[0]
    if len(labels) != rank:
        return None
    return tuple((i, lbl) for i, lbl in enumerate(labels)
                 if lbl in spec.couples_on)


@dataclass(frozen=True)
class Seam:
    """Where one operand crosses a plan's head/rows seam: the two axis
    POSITIONS of this operand, and whether rows too few to repartition may be
    gathered instead of dividing.

    One answer, not three facts a caller assembles: the handler that places
    the operand, the plan that prices the exchange and the solver that lists
    the degrees it accepts all need the same two positions, and a caller that
    held one of them from somewhere else is the shape this type exists to
    rule out."""

    head_axis: int
    rows_axis: int
    gather_if_too_few: bool


def axis_kind(label: str) -> str:
    """The dim registry's class for a label (`head_count`, `sequence`, …);
    empty for a name it does not register. One reader of that projection,
    since two spellings of it would be two answers to drift apart."""
    symbol = dims.get(label)
    return symbol.kind if symbol is not None else ""


def plan_seam(node: Any, input_index: int, plan: str) -> Optional[Seam]:
    """Where operand `input_index` crosses `plan`'s head/rows seam, or None
    when it has no seam with `plan`.

    Both halves are read off declarations the op already makes. WHICH ops
    join the law: `axis_use` hands an axis to a plan through the tag's `plan`
    field, so an op whose tags name this plan is one of its operands'
    producers — which is how a score's Q/K, an apply's V and a SECOND
    producer of the same score matrix arrive at one answer instead of three
    hand-written rosters. WHERE the seam sits on a given operand: the dim
    registry classes each label of the operand's template, so the heads are
    its one `head_count` axis and the rows are its one `sequence` axis
    (`attention_plan._head_axis` reads the same two kinds for the KV-cache
    region). The positions are returned rather than taken, because an
    operand need not be shaped like the kernel's own `[B, H, rows, D]`: a
    per-token sink arrives `[B, s_query, n_heads]`, heads and rows
    transposed, and a caller that assumed the plan's order placed it by
    replicating everything instead.

    Plan OWNERSHIP cannot name the rows of every operand, which is why the
    kinds do: the `plan` tag sits on an axis the op couples (`AXIS_USE` keys
    are exactly `couples_on`), and a softmax couples only the axis it
    normalizes — the sink's query rows are coupled by nothing, while being
    the very axis the resident sequence world cuts.

    Whether rows too few to repartition may be gathered instead is the dim
    registry's statement too, not a per-edge flag: gathering the keys a query
    attends replicates data, while gathering the queries themselves would
    duplicate the WORK, so an operand whose rows are a query length
    (`dims.query_axes`) must divide and any other may gather.

    Two things disqualify an operand, and both are declarations as well. The
    heads the plan moves the cut onto must be ones this op leaves FREE: an
    axis the op couples is an axis whose entries interact — the DSA indexer's
    score weights its heads together — so there is no per-head partition to
    repartition, whatever its rows say. And an operand carrying TWO sequence
    axes is the plan's own joint output (a score matrix is `[queries ×
    keys]`), so it arrives already interior and crosses no seam — which is
    why an apply is asked about its V and not about the score matrix the
    softmax handed it.

    The question is about the op's DECLARED shape — the plan reads it before
    the walk, where no operand has arrived yet — so
    `operand_labels_before_walk` returns ONLY `input_index`'s labels when
    every fitting form agrees on it, and refuses otherwise (a score op's
    selection at operand 2 comes at two ranks under one output rank, so
    reading operand 2 before the walk returns `None`).
    """
    uses = AXIS_USE.get(node.op or "")
    if not uses or not any(use.plan == plan for use in uses.values()):
        return None
    spec = OP_REGISTRY.get(node.op)
    if spec is None or not spec.shape_out:
        return None
    labels = operand_labels_before_walk(
        spec, node, len(spec.shape_out), input_index)
    if labels is None:
        return None
    heads = [axis for axis, label in enumerate(labels)
             if axis_kind(label) == "head_count"]
    rows = [axis for axis, label in enumerate(labels)
            if axis_kind(label) == "sequence"]
    if len(heads) != 1 or len(rows) != 1 or labels[heads[0]] in uses:
        return None
    return Seam(heads[0], rows[0],
                labels[rows[0]] not in dims.query_axes())


def hold_coupled_whole(rule: Any, node: Any, state: Any, what: str,
                       in_ranks: Tuple[int, ...]) -> Any:
    """Hold whole every axis the op couples along, except those a PLAN owns.

    The axes come from `coupled_axes` — the op's own `couples_on`, located in
    the signature that describes this node, which is why the arriving
    operands travel with the question — and whether an axis is the handler's
    to hold is the tag's `plan` field, which exists to say exactly that: a
    plan-owned axis is placed by that plan (an attention kernel's pairing
    axes are its entry and exit exchanges, not a local gather), and holding
    it whole here would both duplicate the plan and refuse the deployments it
    exists to serve.
    """
    located = coupled_axes(node, len(state.layout), in_ranks)
    if located is None:
        raise ValueError(
            f"{node.display_path}: no signature of {node.op} describes this "
            f"rank-{len(state.layout)} node, so nothing states which axes "
            f"it {what}")
    if not located:
        raise ValueError(
            f"{node.display_path}: {node.op} declares no coupled axis; an op "
            "that couples along nothing passes its layout through instead")
    uses = AXIS_USE[node.op]
    for axis, label in located:
        use = uses[label]
        if use.plan:
            continue
        state = rule.whole_axis(node, state, axis, use, f"{label} ({what})")
    return state


def custom_axis_use(spec: Any) -> Dict[str, AxisUse]:
    """The tags of an op the walk lays out by its declared family, read off
    the declaration it hands over — `layout_axis_use()` of a `CustomOpSpec`
    or of an `OpSpec` that declares `layout_family`: derived for the linear
    family, authored otherwise. The declaration is the source; there is no
    second table here to drift."""
    return {axis: AxisUse(**decl.model_dump())
            for axis, decl in spec.layout_axis_use().items()}


def _position_violations(name: str, spec: Any,
                         positions: Tuple[int, ...]) -> list:
    """Whether the op couples exactly the declared positions, probed at every
    rank its DimMap is defined for: the input-0 axes its DimMap does not copy
    1:1, or — where it copies every axis — the axes at which its operands'
    templates name different labels."""
    out = []
    # More than one operand is what makes the templates evidence about
    # coupling (one operand's labels are the DimMap's own input half).
    templates = (spec.operand_shapes if len(spec.operand_shapes) > 1 else ())
    for rank in range(max(len(positions), 2), 6):
        sources = dim_map(spec, ShapeProbe.probe(),
                          in_ranks=(rank,) * max(1, len(templates)))
        coupled = tuple(sorted({ref for source in sources or ()
                                if source.kind != "from"
                                for ref in source.refs if ref[0] == 0}))
        if not coupled and len(templates) > 1:
            if any(len(t) != rank for t in templates):
                continue  # the op takes its operands at their own rank
            coupled = tuple((0, j) for j in range(rank)
                            if len({t[j] for t in templates}) > 1)
        declared = tuple(sorted((0, axis % rank) for axis in positions))
        if coupled != declared and (coupled or templates):
            out.append(f"{name}: at input rank {rank} the op couples "
                       f"{list(coupled)}, the declaration says "
                       f"{list(declared)}")
    return out


def registry_violations(op_registry) -> list:
    """The completeness gate, as data: every violation is one string.
    Empty list == the registry and `couples_on` agree exactly."""
    out = []
    for name, spec in op_registry.items():
        coupled = tuple(spec.couples_on or ())
        if name in GEOMETRY_POSITIONS:
            if name in AXIS_USE:
                out.append(f"{name}: geometry ops are exempt, not tagged")
            if coupled:
                out.append(f"{name}: couples axes by position "
                           f"{GEOMETRY_POSITIONS[name]}, but couples_on "
                           f"names {sorted(coupled)}")
            out.extend(_position_violations(name, spec,
                                            GEOMETRY_POSITIONS[name]))
            continue
        if name in GEOMETRY_COUPLES:
            if name in AXIS_USE:
                out.append(f"{name}: geometry ops are exempt, not tagged")
            if set(coupled) != set(GEOMETRY_COUPLES[name]):
                out.append(f"{name}: geometry couples_on drifted to "
                           f"{sorted(coupled)}, exemption declared "
                           f"{sorted(GEOMETRY_COUPLES[name])}")
            continue
        if spec.layout_family is not None:
            # A declared layout family carries its own tags; OpSpec has
            # already checked they are exactly `couples_on`.
            if name in AXIS_USE:
                out.append(f"{name}: declares layout_family "
                           f"{spec.layout_family!r} and is tagged here too")
            continue
        tagged = AXIS_USE.get(name)
        if coupled and tagged is None:
            out.append(f"{name}: couples_on {coupled} but no axis_use entry")
            continue
        if tagged is not None and not coupled:
            out.append(f"{name}: tagged but couples_on is empty")
            continue
        if coupled and set(tagged) != set(coupled):
            out.append(f"{name}: tagged axes {sorted(tagged)} != "
                       f"couples_on {sorted(coupled)}")
    out.extend(f"{name}: tagged but not in OP_REGISTRY"
               for name in sorted(set(AXIS_USE) - set(op_registry)))
    return out
