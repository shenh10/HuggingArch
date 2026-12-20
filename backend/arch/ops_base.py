"""Primitive op runtime declarations and consumers.

The declaration contract itself is owned by `op_contract`; this module keeps
the primitive `OpSpec` dataclass and the shape/cost machinery its registered
rows consume. Custom-op compilation lives in `custom_op_projection`, and
registry writes live in `registry_projection`.
"""
from __future__ import annotations

import re

import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence,
    Set, Tuple, Union,
)

import sympy as sp
from backend.arch.dtypes import canonical

from .op_contract import (
    AXIS_USE_CATEGORIES as AXIS_USE_CATEGORIES,
    AXIS_USE_RECURRENT as AXIS_USE_RECURRENT,
    AxisUseDecl as AxisUseDecl,
    CacheContract as CacheContract,
    EDGE_KIND_VOCABULARY as EDGE_KIND_VOCABULARY,
    EdgeContract as EdgeContract,
    INPUT_ROLE_VOCABULARY as INPUT_ROLE_VOCABULARY,
    INPUT_ROLES as INPUT_ROLES,
    INPUT_SELECTION_ROLES as INPUT_SELECTION_ROLES,
    INPUT_USAGE_VOCABULARY as INPUT_USAGE_VOCABULARY,
    InputRole as InputRole,
    LAYOUT_FAMILIES as LAYOUT_FAMILIES,
    LINEAR_FAMILY as LINEAR_FAMILY,
    LayoutContract as LayoutContract,
    Lookup as Lookup,
    RECURRENT_FAMILY as RECURRENT_FAMILY,
    ShapeContract as ShapeContract,
    ShapeKind as ShapeKind,
    ShapeKindLike as ShapeKindLike,
    StorageContract as StorageContract,
    TensorDecl as TensorDecl,
    completed_output_kind as completed_output_kind,
    declaration_contract_gap as declaration_contract_gap,
    declared_input_kind as declared_input_kind,
    declared_input_usage as declared_input_usage,
    declared_secondary_output_kind as declared_secondary_output_kind,
    decoded_operands as decoded_operands,
    edge_kinds_compatible as edge_kinds_compatible,
    frozen_mapping as frozen_mapping,
    is_preserving_source as is_preserving_source,
    is_preserving_view_source as is_preserving_view_source,
    preserved_input_position as preserved_input_position,
    preserving_source_declaration_gap as preserving_source_declaration_gap,
    recurrent_declaration_gap as recurrent_declaration_gap,
    resolve_declared_output_kind as resolve_declared_output_kind,
    secondary_output_kinds_declaration_gap as secondary_output_kinds_declaration_gap,
    secondary_output_ports_declaration_gap as secondary_output_ports_declaration_gap,
    unnamed_label_gap as unnamed_label_gap,
)

from backend.arch.eval import dim as _dim
from backend.arch.eval.refusal import SpecRefusal
from sympy import Expr, Integer


@dataclass(frozen=True)
class BroadcastAxis:
    """One output axis of a standard trailing broadcast.

    ``canonical`` supplies the output extent and semantic identity. ``peers``
    are equal-size inputs that carry the same output index; ``broadcasts`` are
    unit inputs expanded over it.  Keeping those roles separate prevents a
    unit operand from claiming that its index or sharding survives the op.
    """

    extent: Any
    canonical: Tuple[int, int]
    peers: Tuple[Tuple[int, int], ...]
    broadcasts: Tuple[Tuple[int, int], ...]

    @property
    def sources(self) -> Tuple[Tuple[int, int], ...]:
        """Input axes that carry the output index.

        When every extent is one, the widest operand is the stable identity
        source; the remaining unit operands are numerically compatible but do
        not get to rename the output axis.
        """
        return self.peers if _dim.value_of(self.extent) != 1 \
            else (self.canonical,)


def elementwise_broadcast_axes(
    shape_in: Sequence[Optional[Sequence[Any]]],
) -> Tuple[BroadcastAxis, ...]:
    """Resolve every axis of a standard trailing broadcast.

    Operand rank is the canonical tie-breaker.  This matches the output
    signature's widest-template identity and makes the result independent of a
    lower-rank gate or bias appearing before the activation in operand order.
    """
    present = [
        (index, shape) for index, shape in enumerate(shape_in) if shape
    ]
    if not present:
        return ()
    rank = max(len(shape) for _index, shape in present)
    out: List[BroadcastAxis] = []
    for output_axis in range(rank):
        candidates = [
            (
                len(shape),
                (input_index, output_axis - (rank - len(shape))),
                shape[output_axis - (rank - len(shape))],
            )
            for input_index, shape in present
            if output_axis >= rank - len(shape)
        ]
        non_unit = [
            candidate for candidate in candidates
            if not _dim.is_unit(candidate[2])
        ]
        eligible = non_unit or candidates
        selected = max(eligible, key=lambda candidate: candidate[0])
        selected_value = _dim.value_of(selected[2])

        def refusal(at, output_axis=output_axis, candidates=candidates):
            values = [at(_dim.value_of(candidate[2]))
                      for candidate in candidates]
            return SpecRefusal(
                f"elementwise broadcast axis {output_axis} has incompatible "
                f"extents {values}",
                declaration="in",
                fix=("make the operands this node reads agree on every "
                     "non-unit axis: name the same dim symbol on both "
                     "sides, not a literal standing for its value, and "
                     "check each operand is the tensor the forward source "
                     "combines here"))

        # A non-unit operand is a peer of the selected one. Two laws of one
        # extent are one axis; two different laws must come to one number
        # wherever the step runs, a condition on the point
        # (`require_equal`), not a branch of the walk.
        peers = []
        for _operand_rank, ref, extent in candidates:
            if _dim.is_unit(extent) and non_unit:
                continue
            if not _dim.same_law(extent, selected_value):
                _dim.require_equal(extent, selected_value, refusal)
            peers.append(ref)
        peers = tuple(peers)
        broadcasts = tuple(
            ref for _operand_rank, ref, extent in candidates
            if not _dim.is_unit(selected[2]) and _dim.is_unit(extent)
        )
        out.append(BroadcastAxis(
            extent=selected[2],
            canonical=selected[1],
            peers=peers,
            broadcasts=broadcasts,
        ))
    return tuple(out)


def elementwise_broadcast_shape(
    shape_in: Sequence[Optional[Sequence[Any]]],
) -> Optional[Tuple[Any, ...]]:
    """Return the standard trailing-axis broadcast of ``shape_in``."""
    if not shape_in:
        return None
    axes = elementwise_broadcast_axes(shape_in)
    return tuple(axis.extent for axis in axes) if axes else None


def _flag(d: Dict[str, Any], key: str, default: int = 0) -> Any:
    """Read a dim flag, treating None / missing as `default`. Returns
    int when the dim binding is concrete, SymPy Expr when symbolic.
    Used in op lambdas instead of Python `if d.get(key):` truthy checks
    that fail for non-grounded Symbols."""
    v = d.get(key)
    return v if v is not None else default


class PhaseBindingMissing(KeyError):
    """A binding without the phase triple asked an attention op for its cost
    or its cache law. Distinct from a plain `KeyError` so a KV-law reader,
    which treats a missing op-specific dim (`s_window`) as "this op has no
    such law", does not read a missing phase as no cache at all."""


def _phase_dim(d: Dict[str, Any], key: str) -> Any:
    """One of the step extents `Phase.resolve` declares. A binding
    without it is not a phase, and answering with a stand-in (`s_ctx` for
    `s_query`, `s_query` for `s_kv`, the full matrix for `s_pairs`) priced every
    caller that skipped `Phase.bind` as full-matrix prefill without a word.
    The evaluator and the per-rank projection both bind through
    `Deployment`, so the only callers this refuses are the ones that were
    getting a wrong number."""
    v = d.get(key)
    if v is None:
        raise PhaseBindingMissing(
            f"{key}: not in this binding — attention cost needs the phase's "
            f"step extents (s_query, s_kv, s_past, s_pairs) from Phase.bind"
        )
    return v


def _s_query(d: Dict[str, Any]) -> Any:
    """Query-axis sequence length, from the phase binding."""
    return _phase_dim(d, "s_query")


def _s_kv(d: Dict[str, Any]) -> Any:
    """Attended-to (key/value-axis) sequence length, from the phase binding."""
    return _phase_dim(d, "s_kv")


def _s_pairs(d: Dict[str, Any]) -> Any:
    """Live (query, key) pairs of the matrix this node scores, per batch row
    and head: the phase's dense causal count (`binding.STEP_LAWS`), or what
    the node's op rebinds it to in its own frame (a top-k, a window, a
    pooled stream, a union of them)."""
    return _phase_dim(d, "s_pairs")


def _pairs(d: Dict[str, Any]) -> Any:
    """The pairs a dense attention scores: the frame's `s_pairs` where the
    attention is causal, and its whole `s_query × s_kv` matrix where it is
    bidirectional (`is_causal: "0"` on the node — HF `is_causal=False`),
    which an encoder runs in a phase that binds no step."""
    is_causal, _ = mask_flags(d)
    if _dim.value_of(is_causal) == 0:
        return _s_query(d) * _s_kv(d)
    return _s_pairs(d)


def mask_flags(d: Mapping[str, Any]) -> Tuple[Any, Any]:
    """`(is_causal, is_chunked)` as an attention node declares them, with the
    defaults an unstated declaration means: causal, a sliding band."""
    return _flag(d, "is_causal", 1), _flag(d, "is_chunked", 0)


def _causal_context_sum(n: Any, cap: Any = None, ratio: Any = None) -> Any:
    """`Σ_{c=1..n} min(⌊c / ratio⌋, cap)` in closed form: what the queries
    whose causal contexts are 1, 2, …, n keys see, summed. `cap=None` is no
    cap; `ratio=1` is no pooling.

    Uncapped, the blocks of `ratio` contexts that share a quotient give
    `P(n) = ratio·t(t−1)/2 + t·(n − ratio·t + 1)` with `t = ⌊n/ratio⌋`
    (`n(n+1)/2` at `ratio = 1`). A cap subtracts what exceeds it: a context
    of `c` sees `⌊c/ratio⌋ − cap` too many exactly when `c ≥ cap·ratio`, and
    those excesses are `P` again over the contexts shifted by `cap·ratio`."""
    half = sp.Rational(1, 2)

    def pooled(m: Any) -> Any:
        if ratio is None:
            return m * (m + 1) * half
        t = _dim.floor_div(m, ratio)
        return ratio * t * (t - 1) * half + t * (m - ratio * t + 1)

    if cap is None:
        return pooled(n)
    shift = cap if ratio is None else cap * ratio
    return pooled(n) - pooled(_dim.maximum(n - shift, 0))


def _selected_pairs(d: Dict[str, Any], cap: Any = None,
                    ratio: Any = None) -> Any:
    """Live (query, key) pairs of one step, per batch row and head, when a
    query whose causal context is `c` keys sees `min(⌊c / ratio⌋, cap)` of
    them — a top-k selection (`cap = k`), a sliding window (`cap = W`), a
    pooled stream (`ratio = m`, every complete block), a selection over a
    pooled stream (both).

    The step's queries have contexts `s_past + 1 … s_past + s_query`
    (`Phase.resolve`), so the count is a difference of two prefix sums. One
    query (`s_query = 1`, decode) gives its own per-query count; a dense
    triangle (`cap ≥ s_kv`, `ratio = 1`) gives the phase's `s_pairs`."""
    past = _phase_dim(d, "s_past")
    return (_causal_context_sum(past + _s_query(d), cap, ratio)
            - _causal_context_sum(past, cap, ratio))


# Canonical Symbol-valued dim dict used to derive display strings from
# `flops_fn` / `params_fn` lambdas. Each lambda is called once at OpSpec
# creation time with these Symbols; the resulting SymPy Expression is
# formatted into the per-node tooltip's symbolic form. Auto-derivation
# eliminates the manual sync between the lambda math and the display
# string (`flops_expr`); callers that need a custom display still get
# `flops_expr_override` / `params_expr_override`.
_CANONICAL_DIMS: Dict[str, Any] = {
    name: sp.Symbol(name) for name in (
        # Engine-supplied runtime dims. `s_ctx` = fresh-token sequence axis
        # (the one that flows through linears, norms, RoPE, …). For attention
        # ops the query and key sequence axes can decouple — `s_query` is
        # the query length, `s_kv` is the attended-to length (cache + new).
        # Phase binding sets all three; pure-prefill keeps s_query=s_kv=s_ctx.
        # `s_pairs` is the live (query, key) pairs of the matrix a node
        # scores, which the QKᵀ / AV / softmax counts are written in.
        # `s_attend` is the keys ONE query attends — the key axis of a
        # windowed score matrix, `Min(s_kv, s_window)` — `Sar` the history
        # length a `read: all` stream hands a layer, and `M` the routed rows
        # a step hands an expert bank.
        "B", "s_ctx", "s_query", "s_kv", "s_past", "n_verify", "s_pairs",
        "s_attend", "s_sampled", "Sar", "M", "n_queries",
        # Linear in/out
        "in", "out",
        # Standard model dims (size + flag)
        "d_model", "n_heads", "d_head", "n_kv_heads", "d_ffn", "n_vocab", "n_layers",
        "n_experts_active", "s_window", "dim", "c", "bias",
        # The `k` of a top-K, as the selecting ops name it (torch.topk's own
        # parameter). The model symbol a call site binds to it is whichever
        # thing was selected — `n_experts_active` for a router, `n_groups_active`
        # for its group stage, `n_topk_keys` for DSA. All three used to bind the
        # slot named `n_experts_active`, so two of the three call sites read as
        # a statement about experts that was not one.
        "k",
        # Quant / fused-weight flags
        "Fb", "Qb", "Ob", "n_router_bias_params",
        # MoE / routing. `n_expert_copies` is the leading expert AXIS of a
        # routed bank's weights and of the buffer `permute` writes.
        "n_experts", "n_shared_experts", "d_ffn_expert", "d_ffn_shared", "n_expert_groups", "n_groups_active",
        "n_expert_copies",
        # MLA / DSA
        "d_kv_lora", "d_q_lora", "d_qk_rope", "d_v_head", "n_indexer_heads", "d_indexer_head", "n_topk_keys",
        # SSM / linear-attn
        "n_lin_k_heads", "d_lin_k_head", "n_lin_v_heads", "d_lin_v_head", "s_conv_kernel",
        # conv1d's kernel-width SLOT (the model symbol a call site binds to it
        # is `s_conv_kernel`; this is the op's own name for the axis), and
        # the stride a strided conv advances by.
        "kernel_size", "stride",
        # Mamba-2 selective SSM (Nemotron-H, Zamba2, …)
        "n_ssm_heads", "d_ssm_head", "d_ssm_state", "n_ssm_groups", "s_ssm_conv_kernel",
        # Conv1d / vision
        "C", "C_in", "C_out", "groups", "n_vis_channels", "s_patch", "s_patch_temporal", "n_spatial_merge", "d_vis_model", "d_vis_ffn", "n_vis_layers",
        # MTP / sliding window / partial RoPE
        "n_mtp_layers", "d_rope", "d_nope", "d_vis_head", "d_proj_out", "n_vis_pos_vocab", "d_proj_hidden", "d_proj_in",
        # Hyper-Connections (V4-Pro): n_hidden_copies is the parallel-copy
        # count (hc_mult); d_hc_mix = (2+n_hidden_copies)·n_hidden_copies.
        "n_hidden_copies", "d_hc_mix",
        # Row counts an op names itself, where the call site binds the
        # model's symbol to the slot: `rows` is the rows a scatter's second
        # operand carries (as many as the placeholders it fills), and the
        # speculative-draft pair is the rows a draft step's index builder
        # reads from the target step's snapshot and the rows it emits, one
        # per draft query.
        "rows", "target_rows", "draft_rows",
        # Misc
        "rope_inv_freq_len", "flash_kv_shards", "n_zero_experts",
    )
}


# Names that should appear at the front of every `*`-product term in
# the order listed below. `B` (batch) and `s_ctx` (sequence) are runtime
# dims — convention is to read them first when scanning a formula.
# Numeric literals stay in front of all symbols (SymPy's default).
_LEADING_DIM_ORDER = ("B", "s_ctx", "s_query", "n_verify", "s_kv")


class _DotPrinter(sp.printing.str.StrPrinter):
    """SymPy str printer that emits `*` for multiplication (copy-paste
    safe back into Python / sympy) and forces a stable operand order in
    `Mul` expressions: numeric coefficient first (default SymPy
    behavior), then `B`, then `S`, then everything else in SymPy's
    default lexicographic order. Without this, `2*B*s_ctx*d_model*s_kv` would
    render as `2*B*d_model*s_ctx*s_kv` (alphabetical), which breaks
    the convention of putting batch/seq dims up front.
    """

    def _print_Mul(self, expr):
        # Split numeric coefficient from symbolic factors using SymPy's
        # canonical decomposition; this keeps the `2` (or other coeff)
        # rendered first and handles negative / fractional coefficients
        # the same way SymPy normally would.
        coeff, rest = expr.as_coeff_Mul()
        factors = sp.Mul.make_args(rest)

        def sort_key(f):
            name = str(f)
            if name in _LEADING_DIM_ORDER:
                return (0, _LEADING_DIM_ORDER.index(name), name)
            return (1, 0, name)

        ordered = sorted(factors, key=sort_key)
        parts = [self._print(f) for f in ordered]
        if coeff != 1:
            parts.insert(0, self._print(coeff))
        return "*".join(parts)

    def _print_Pow(self, expr):
        # Render `dim**2` as `dim^2` (no space, caret) to match the
        # project's display convention. Defer to default for everything
        # else (negative / fractional exponents are uncommon here).
        b, e = expr.as_base_exp()
        return f"{self._print(b)}^{self._print(e)}"


def _format_display(expr: Any) -> str:
    """SymPy Expr / int → display string for per-node tooltips.

    `**` → `^`, simplify away `+ 0` / `* 1`, lowercase `Min`/`Max` to
    match the project's display convention. Multiplication renders as
    `*` so users can copy formulas back into Python / sympy. Operand
    order in each product term: numeric coefficient, then `B`, `S`,
    then remaining symbols alphabetically. Returns "" when the lambda
    couldn't be auto-derived (e.g. raised on missing canonical dim)."""
    if expr is None:
        return ""
    if isinstance(expr, (int, Integer)):
        return str(int(expr))
    try:
        # `expand` keeps the additive form (`2*B*S*in*out + B*S*out*bias`)
        # readable instead of the factored form `B*S*out*(bias + 2*in)`
        # that `simplify` would produce. Both are mathematically
        # equivalent; the expanded form matches the convention used in
        # the original hand-written display strings.
        simp = sp.expand(expr)
    except (TypeError, AttributeError):
        simp = expr
    s = _DotPrinter().doprint(simp)
    s = s.replace("Min", "min").replace("Max", "max")
    return s


def _derive_display(fn: Callable) -> str:
    """Call `fn(_CANONICAL_DIMS)` and pretty-print the resulting Expr.

    Returns "" when the lambda cannot be evaluated on Symbols at all — it
    branches on a value, or calls something a Symbol does not answer — and
    the caller is expected to provide a manual override string.

    A dim the lambda names but `_CANONICAL_DIMS` does not RAISES, because
    that is a different fault with a different repair: this dict is where an
    op slot name is registered, so an unregistered one means the slot was
    never declared, and swallowing it published an op with no formula at all
    in the table the spec-writing agent reads (`relative_distance_bias` and
    `reuse_target_topk_indices` both shipped empty that way, and three older
    ops — `attn_res_combine`, `combine`, `conv2d` — had been empty since
    they were added). Custom ops are unaffected: their expressions come from
    `eval_dim_expr`, which makes a free Symbol for any name.

    Used only by `OpSpec.flops_expr` / `params_expr` for the op-registry
    table; the analyzer / tooltip path renders each node's symbolic formula
    layer instead.
    """
    try:
        expr = fn(_CANONICAL_DIMS)
    except KeyError as exc:
        raise KeyError(
            f"an op formula reads the dim {exc.args[0]!r}, which is not a "
            "registered op slot name; declare it in "
            "`ops_base._CANONICAL_DIMS` beside the slot it belongs with"
        ) from exc
    except (TypeError, AttributeError):
        return ""
    return _format_display(expr)


#: The two ops that bound a MoE dispatch region: tokens leave the dense stream
#: at `permute` (routed to experts) and rejoin it at `combine`. Declared once
#: here, next to the registry that defines them; `layout.zone` re-exports them
#: and every dispatch judgement reads these names rather than spelling them.
DISPATCH_OP = "permute"
COMBINE_OP = "combine"


class ProcessorStep(str, Enum):
    """The steps of a multimodal processor's work an op can be
    (`OpSpec.processor_step`). The vocabulary's one definition; `OpSpec`
    refuses any other word."""

    CUT = "cut"
    """Cuts each media item (an image, a video) into its patch rows."""

    PAD = "pad"
    """Pads each item's rows to a fixed count."""

    UNPAD = "unpad"
    """Strips the padding a pad added."""

    GROUP = "group"
    """Lays consecutive items' rows end to end as one item's."""


class OpView(Protocol):
    """The uniform view of an op that both a registered primitive (`OpSpec`)
    and a spec-scoped custom op (`CustomOpSpec`) present — the "one protocol,
    two implementations" that `eval.op_ref.OpRef` resolves once at the node.

    `OpSpec` carries every member as a field. `CustomOpSpec` carries the
    declared YAML members as fields and the rest (which a YAML op genuinely
    lacks) as honest read-only `@property`. Conformance is STRUCTURAL — neither
    type inherits this Protocol. `name` and `shape_in` are deliberately NOT
    members: a custom op's identity is the node's `op:` string and its input
    template lives in `signature:`, not on the type.
    """

    shape_kind: Any
    weight_tensor_suffix: str
    weight_shape: Any
    secondary_outputs: Mapping[str, Any]
    secondary_output_kinds: Mapping[str, str]
    out_key: Optional[str]
    axis_locked: Optional[int]
    carries_recurrent_state: bool
    input_roles: Any
    input_usages: Any
    input_kinds: Any
    preserving_sources: Any
    output_kind: Optional[str]
    preserves_input_kind: bool
    input_rank_is_exact: bool
    #: Whether the score's formula divides by `√d_head` (`attention_score`,
    #: `dsa_attention_score`, `swa_attention_score`); False everywhere else,
    #: as the custom-op property states.
    implicit_score_scale: bool
    is_view_op: bool
    is_buffer: bool
    processor_step: Optional[str]
    tensors: Tuple
    #: every form of operands the op accepts, each decoded out of the kind's
    #: own encoding. This is what a reader choosing among an op's forms asks,
    #: and it replaces `alt_shape_in` as a member: the alternate ranks are an
    #: `OpSpec` field that `OpSpec.declared_forms` reads, and while a YAML op
    #: answered `alt_shape_in -> ()` a reader could still assemble the list
    #: itself and name one operand of an op that declared several.
    declared_forms: Tuple[Tuple[Tuple[Any, ...], ...], ...]
    permute_to: Optional[Tuple[int, ...]]


class _SubContractAttr:
    """Read-only forwarding descriptor for a field owned by one of OpSpec's
    composed sub-contracts.

    Raises `dataclasses.FrozenInstanceError` on assignment or deletion so
    sub-contract attributes keep the exact immutability contract of a frozen
    `OpSpec` dataclass field.
    """

    __slots__ = ("_attr", "_contract")

    def __init__(self, contract: str, attr: str) -> None:
        self._contract = contract
        self._attr = attr

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        if obj is None:
            return self
        return getattr(getattr(obj, self._contract), self._attr)

    def __set__(self, obj: Any, value: Any) -> None:
        raise dataclasses.FrozenInstanceError(
            f"cannot assign to field {self._attr!r}")

    def __delete__(self, obj: Any) -> None:
        raise dataclasses.FrozenInstanceError(
            f"cannot delete field {self._attr!r}")


@dataclass(frozen=True, init=False)
class OpSpec:
    """A primitive compute operation.

    Composed from five explicit, immutable sub-contracts owned by
    `op_contract`:
      * `edge: EdgeContract` — input/output kinds, usages, roles, preserving
        sources, secondary ports, gather source;
      * `shape: ShapeContract` — input/output templates, shape kind, axis
        rewrites, dim-map derivability, call-site contracts;
      * `storage: StorageContract` — weights, buffers, checkpoint tensors,
        table lookup;
      * `layout: LayoutContract` — layout family, coupling, collectives,
        dispatch boundaries;
      * `cache: CacheContract` — KV cardinality, step-pair laws, stream
        markers/unions.

    Callers may construct `OpSpec` with composed sub-contract objects or with
    flat keyword arguments (or a disjoint mix of both). Existing readers keep
    direct read-only access to every sub-contract attribute.

    `flops_expr` / `params_expr` (display strings shown in per-node
    tooltips) are auto-derived from the corresponding `_fn` lambda by
    calling it with `_CANONICAL_DIMS` Symbols and formatting the
    resulting SymPy Expression. Override only when the auto-derived
    form is wrong for the op (e.g. conv1d's depthwise conditional
    can't be expressed without picking one branch).
    """
    name: str
    flops_fn: Callable[[Dict[str, Any]], Expr]
    params_fn: Callable[[Dict[str, Any]], Expr]

    # --- Composed declaration sub-contracts ---
    edge: EdgeContract = field(default_factory=EdgeContract)
    shape: ShapeContract = field(default_factory=ShapeContract)
    storage: StorageContract = field(default_factory=StorageContract)
    layout: LayoutContract = field(default_factory=LayoutContract)
    cache: CacheContract = field(default_factory=CacheContract)

    # Manual override for the display string. Empty (default) means
    # auto-derive from `flops_fn` / `params_fn`. Use only when the
    # lambda's symbolic execution can't represent the intended display
    # form — e.g. conv1d's `if groups == C: depthwise else: standard`
    # branch picks one path under symbolic execution and loses the other.
    flops_expr_override: str = ""
    params_expr_override: str = ""
    # Computation semantics (distinct from flops/params cost) — e.g. "W·x + b"
    # for linear, or "TopK_K(w·ReLU(Q_idx·K_idxᵀ))" for dsa_topk_mask. Rendered in
    # node UI so the user can see *what* the op computes, not just *how much*.
    formula: str = ""
    description: str = ""
    # Explicit list of dim keys that `flops_fn` / `params_fn` rely on
    # (read via `dims["<key>"]` or `dims.get("<key>")`). The schema's
    # BlockGraph validator
    # cross-checks at load time that every node using this op
    # supplies all required keys via `dim:` / `dims:`, surfacing
    # a friendly "node X using op Y is missing dim Z" error
    # instead of a runtime `KeyError: 'Z'` deep in shape inference.
    #
    # What to leave out is decided by WHO BINDS the axis, not by a list of
    # names to remember. The phase binds `B`, `s_ctx`, `s_query`, `s_kv` and
    # the laws it derives from them (`binding.STEP_LAWS`: `s_past`,
    # `s_pairs`), so those are in every node's dims and are NOT listed here.
    # An axis a particular NODE's law produces is not: the engine binds
    # `s_attend` in the frame of the node whose op publishes a KV-positions
    # law (a windowed or sparse score, from `positions.read`) and in no
    # other, and a routed zone binds `M` where the dispatch writes it. So an
    # op whose own law reads such a name lists it and its call site binds it,
    # even when an upstream node binds the same name — a reader does not
    # inherit the producer's frame.
    required_dims: Tuple[str, ...] = ()
    # Model-scope dims the op reads off its scope's binding rather than off
    # its node's `dims:` — a dispatch's routing counts. Declared so a static
    # read of a graph that runs the op (the Playground's unbound-dim report,
    # `closure_dim_refs`) sees what the walk will ask for.
    binding_dims: Tuple[str, ...] = ()

    # HBM-cost classification for inference rooftop modeling. True iff
    # this op is pure stride/layout manipulation that moves zero HBM
    # bytes in any sane fused impl (slice / view_split / view_merge /
    # transpose / broadcast / expand — vLLM treats these as PyTorch
    # views, no kernel launched). False (default) for ops that always
    # touch memory (concat with cache write, MoE permute, every
    # compute op). `access_bytes.annotate` uses this to decide
    # whether to count input+output activation traffic. Aligned with
    # vLLM — concat in particular is FALSE because the K/V
    # concat-into-cache path is a real `concat_and_cache_mla` kernel.
    is_view_op: bool = False
    # A view whose output REPEATS its input's elements: a stride-0 expansion
    # (`.expand()` / `np.broadcast_to`), never a narrowing or a reordering.
    # A reader's kernel loads the stored tensor once and fans it out in
    # registers, so the bytes behind the view are the input's, not the
    # output's (`traffic._fanout` divides by the ratio). Declared because the
    # ratio alone cannot say it: a `slice` narrows, and a `kv_cache_view`
    # spans more positions than its producer wrote this step for a reason
    # the cache law prices instead.
    repeats_input: bool = False
    # The op reads its last declared input any number of times (one or more),
    # each a further operand of the same kind: a row scatter writing several
    # media inputs' rows into one sequence in one masked scatter.
    repeats_last_input: bool = False
    # Which step of a multimodal processor's work the op reads as rows
    # (`ProcessorStep`), or None for every op that is no processor step.
    # Only the op's author knows it: a layer of such an op cites the
    # processor (`source_anchor:`); only a `cut` reads an image or video
    # model input and declares its attention `segment:`; and the rows an
    # encoder computes are the cut's, or a `pad` reading them
    # (`Analysis.media_rows`).
    processor_step: Optional[Union[ProcessorStep, str]] = None
    # The value an operand stands for when the graph declares its producer
    # absent (`repeat: 0`), if the op has one: `0` for a sum, `1` for a
    # product. One value for every operand, so it is declared only by an op
    # whose operands are interchangeable; a step whose other operands are
    # all absent then hands its readers its one live operand and is not
    # built. Undeclared means an absent operand has no value here — a gate
    # whose gate is missing is not the ungated tensor — and the builder
    # refuses the step. An op whose operands differ declares per operand,
    # in a field of its own.
    absent_operand_identity: Optional[str] = None
    #: NO SPEC CAN WRITE THIS OP. Not "the engine grafts it" — that is true
    #: of ops specs do author — but the stronger thing: there is no legal
    #: yaml containing it, so the laws that place a spec's own nodes (the
    #: layout walk's dispatch) are complete without it, and a node of this
    #: op can only have been grafted onto an already-walked program
    #: (`materialize_comm` the collectives, `materialize_cast` the
    #: activation cast).
    #:
    #: That is why the field is named for the author and not the engine.
    #: `hadamard_transform` is ALSO grafted by a deployment
    #: (`materialize_cast.GRAFTED_OPS`, a cache format's stored transform)
    #: and is written in component yaml as well, so it leaves this False:
    #: "the engine can add one" and "an author may not write one" are two
    #: questions, and only the second licenses a law to skip the op.
    #: `fingerprint.ModelFootprint.ops` asks the first and reads
    #: `GRAFTED_OPS` for it.
    #:
    #: Also a separate fact from `is_comm_op`, which the five collectives
    #: also set: that one says what the op DOES to a sharded axis, this one
    #: says who may write it. They coincide on five ops and part on the
    #: sixth, which is why asking the first for the second left
    #: `quantise_activation` looking like an op the layout walk had
    #: forgotten.
    #:
    #: Follow-up, deliberately not done here: the loader does not yet refuse
    #: a yaml naming one of these, so today the claim is honoured by every
    #: law that trusts it rather than enforced where specs are read.
    never_authored: bool = False
    #: Display name the renderer shows for this op (`RMSNorm`, `Q @ K^T`).
    #: The author's word; `rendering/_consts.OP_LABEL` is a projection of it.
    label: str = ""
    #: How many position streams the rotation reads: 1 for a rotary position
    #: embedding over one position per token (`rope`, `rope_emb`, its
    #: inverse), 3 for multimodal RoPE (`mrope`: temporal / height / width
    #: positions, the cos/sin of each channel section chosen from one of
    #: them), 0 for every op that rotates nothing. The arithmetic is the same
    #: for every value; what differs is the kernel a serving framework runs —
    #: vLLM `MRotaryEmbedding` → `triton_mrope`, and sglang leaves it out of
    #: its fused qk-norm+rope kernel — so the fusion plans and the config
    #: check (`validate._rotary_positions`) read this, not an op name.
    rotary_position_axes: int = 0
    #: The rope-parameter key whose section list assigns this rotation's
    #: channel sections to its position streams — the key a framework's
    #: dispatch builds the kernel from: `mrope_section` for `mrope` (vLLM
    #: `MRotaryEmbedding`), `xdrope_section` for `xdrope` (vLLM
    #: `XDRotaryEmbedding`). Empty for a rotation no section list
    #: describes (one position stream, or an encoder's image grid).
    rotary_sections_key: str = ""
    #: The op attends over a sliding window (`s_window` bounds its keys) —
    #: the fused attention span that absorbs it is measured as the windowed
    #: kernel cell. Author fact, not a name prefix.
    windowed: bool = False
    #: The op's softmax carries a per-head sink term in its denominator —
    #: the span that absorbs it is measured with `n_attn_sinks`.
    sink: bool = False
    #: The op's math is a (batched) matmul against its stored weight — an
    #: author fact like `is_activation`, not a guess from `weight_shape`'s
    #: rank (`per_head_linear` is 3-D and is a GEMM). Read through
    #: `is_gemm_op`; it replaced two hand-kept `_GEMM_OPS` sets whose
    #: members never agreed.
    gemm: bool = False
    #: This op is a DeepSeek Sparse Attention compute op — its presence in an
    #: attention component's graph means the layer runs DSA, whatever its
    #: (MLA/GQA-shaped) cache class. Read through `is_dsa_op`; replaced the
    #: hand-kept `_DSA_OPS` set in the validator (one place naming the fact).
    dsa: bool = False
    #: Which half of the main attention kernel geometry this op is —
    #: `"score"` (QKᵀ) or `"apply"` (PV) — for the score/apply pairs that
    #: share one kernel (dense, sliding-window, sparse). Replaced two
    #: name-prefix sets in `layout/attention.py`.
    attention_kernel: Optional[str] = None
    #: The op's score carries an implicit `1/√d_head` scale — `attention_score`
    #: is `A = Q·Kᵀ/√d_head`, and an indexer whose source scores an UNSCALED
    #: dot product must not use it and then divide again (`Qwen QSA:
    #: modeling_qwen4_moe.py:1356-1357`, DSv4 / CSA2 / GLM kpool indexers).
    #: Declared on the op because the formula is the author's: nothing about
    #: shapes, roles or `attention_kernel` separates the scaled score from the
    #: unscaled one, and a second division by `√d_head` is invisible to every
    #: numeric anchor (FLOPs, bytes and params are identical). Read by
    #: `validate/_score_scaling` (the double-scaling gate); False for every
    #: other op, including a YAML custom op, which declares no implicit scale.
    implicit_score_scale: bool = False
    #: This selection's output may be the TOKEN indices of the blocks it
    #: picks, when the call site declares the expansion (`group_size` /
    #: `include_tail`, validated by the op's `call_site_dims_contract`).
    #: `topk` and `dsa_topk_mask` declare it: a block-sparse indexer's one
    #: launch writes the expanded indices. Every other AXIS_SELECT op (a
    #: sliding window's narrowing) selects positions and never expands, so
    #: its call site's `dims:` is not read for the expansion at all. Read by
    #: `axis_propagation._expands_selection`.
    select_expands: bool = False
    #: A pointwise nonlinearity — an FFN gate, a router scoring function.
    #:
    #: Declared rather than derived, and that is not laziness: every
    #: shape-level proxy fails. "PRESERVE, weightless, one input" is true of
    #: `rope`, of every attention softmax and of all four collectives. What
    #: makes something an activation is what it is FOR, and only the op's
    #: author knows that.
    #:
    #: Set by `_act_op`, which is how activations are registered — so an
    #: activation added the normal way cannot forget to say so. That is the
    #: whole difference from a list kept at the consumer, which is what this
    #: replaced: it named three activations that do not exist, and missed
    #: `relu_squared` and `situ`, which do.
    is_activation: bool = False
    #: The op is written in a forward as an inline expression or a free
    #: function — `a + b`, `x[:, :limit]`, `torch.cat(...)`,
    #: `flash_attn_varlen_func(...)`, an `nn.Parameter` read — never as a
    #: named `self.<node name>(...)` submodule. The structural comparator
    #: looks for no call for such a node (`structural.spec_graph`).
    #:
    #: Author fact, and the author's alone: the shape-level proxy the
    #: comparator's own list considered — "owns no weight" — names 57 ops
    #: where this names 28, sweeping in the collectives, `gather`, `topk`
    #: and `combine`, which a forward DOES call by name. An activation
    #: (`F.silu(x)`) and a rotation (`apply_rotary_pos_emb(...)`) already
    #: declare themselves inline, so they leave this False; ask
    #: `has_forward_submodule` rather than this field.
    #:
    #: A PRIOR, not the fact itself, and the difference matters: how an op
    #: is written is a property of the (MODEL, op) pair, and this compresses
    #: it to the op by majority. Two measured counterexamples, both from
    #: `tools/op_declaration_probes.py forward-form` over the frozen
    #: snapshots: of the nine corpus models whose spec walks `conv1d`, seven
    #: write `self.<name>conv1d(...)` and two — Qwen3.8-2.4T-A95B and
    #: GLM-5.3-Flash — write only the free function (`F.conv1d`,
    #: `causal_conv1d_fn`), so the majority value makes the comparator hunt
    #: for a submodule those two forwards do not have; and `rope` leaves
    #: this False for the 62 models that inline it while Step-5-Preview
    #: writes `self.rope(...)`, so there the call is real and goes
    #: uncompared. The honest form is for the comparator to READ THE FORWARD
    #: TEXT, which it already holds (`structural.forward_ast` locates the
    #: layer's `forward` before this field is ever consulted): per node,
    #: "is there a `self.<node name>(...)` in this forward" is a question
    #: with an answer, where "do ops of this kind usually get one" is a
    #: guess. Until that derivation exists, note which way a wrong value
    #: fails: True wrongly CLOSES the comparison on those nodes, and nothing
    #: goes red — `conv1d`'s wrong True left every conv node in six mixer
    #: models uncompared with no warning moving at all — while False wrongly
    #: opens a warning for a call no forward writes, which a reader sees.
    inline_in_forward: bool = False
    #: The names a Hugging Face config gives exactly this function, in
    #: whichever field names an activation — `hidden_act` /
    #: `hidden_activation` for an FFN gate (transformers `ACT2FN` keys),
    #: `scoring_func` / `moe_router_activation` for a router's score
    #: normalizer: `gelu` is the erf form, `gelu_pytorch_tanh` / `gelu_new`
    #: / `gelu_fast` the tanh approximation, which is a different op.
    #: Declared on the op so that reading a config's activation is a lookup,
    #: not a family guess; an activation no config names (neg_exp) leaves it
    #: empty. `register_op` builds the reverse map and refuses a name two
    #: ops declare.
    #:
    #: One namespace for both fields, because the router's three spellings
    #: were a SECOND copy of this map at the consumer
    #: (`validate._activation._SCORING_TO_OP`), free to name an op that had
    #: since been renamed.
    config_names: Tuple[str, ...] = ()
    #: The op can serve as a MoE router's SCORE NORMALIZER — what a config's
    #: `scoring_func` selects. True of the three normalizers (logistic,
    #: softmax, softplus), false of the FFN gates: a `silu` in a spec is
    #: never the router's scoring function, so a check comparing the config
    #: against what the spec models must not read one as the other.
    scoring_function: bool = False
    #: The real numbers this op's math takes beside its operands, by the
    #: symbol each is read under: `clamp` takes `clamp_limit`, SiTU
    #: `situ_beta` and `situ_linear_beta`. Each is a `dims.yaml` symbol of
    #: kind `constant`, and the op says only THAT it takes one — never where
    #: a model publishes it. That is the spec's: its `dims:` binds the symbol
    #: to its config's field, in the scope it lives in, and a node or call
    #: site rebinds it with `dims:` where one part of the model reads
    #: another scope (a vision tower's clamp reads `vis_clamp_limit`). The
    #: walk reads each from the node's own frame, as it reads `dim`, and
    #: records it per node (`Analysis.consts`); a fused kernel carries the
    #: ones its origins took.
    #:
    #: They do not enter cost — an elementwise function costs the same at
    #: every value of its constant. They are declared because they change
    #: what the function IS, which matters to anything that has to COMPUTE
    #: it: a measured kernel and its oracle both ran SiTU at beta 1 and
    #: agreed with each other about a gate no model has. A frame that binds
    #: none leaves the constant absent, not defaulted.
    #:
    #: `scale_const` and `add_const` take a constant too, but each node's is
    #: an expression over extents (`d_model**-0.5`, `1/n_hidden_copies`)
    #: that no consumer computes from; their nodes say it in `formula`.
    consts: Tuple[str, ...] = ()

    # The dtype this op's OUTPUT is written in where that is not the role's
    # activation dtype — a dtype NAME (`DTYPES` spelling), whose width
    # traffic bills and whose name the measurement key states, so the two
    # cannot disagree (a byte count named neither fp32 nor int32: both are
    # 4). `dsa_topk_mask` emits `topk_indices` as I32 regardless of the
    # surrounding model's bf16/fp16/fp8 activation dtype, and counting it
    # at activation dtype would silently miscount stage-2 HBM traffic;
    # `indexer_logits` writes F32 logits.
    # `None` (the default) means "use the role's activation dtype".
    # Applies only to the output side; a CONSUMER that reads an index tensor
    # from outside the graph declares that itself via `input_dtype` below.
    output_dtype: Optional[str] = None
    # An in-place update reads the tensor it writes: `acc.add_(x)` loads the
    # accumulator's current value as well as `x`. Traffic bills one read of
    # the output's shape per invocation beside the input edges.
    reads_own_output: bool = False
    # The op reads its inputs' shapes and none of their elements: torch's
    # `*_like` factories (`zeros_like`, `full_like`, DeepSeek-V4.1's
    # `make_identity_pre_mix(h, …)`) build a constant shaped like `h`.
    # Traffic bills the write and no input read.
    reads_input_shape_only: bool = False
    # A join with one non-empty operand is that operand: the framework hands
    # it on without copying (vLLM v0.30.0 models/step3_vl.py:704-707
    # `torch.cat(cur_feature) if len(cur_feature) > 1 else cur_feature[0]`,
    # an image with no crops). Traffic bills such a call nothing.
    passes_a_lone_operand: bool = False

    # Same, for this op's INPUT. Set for ops whose input is an index tensor
    # rather than an activation — `embedding` reads token IDs, which the
    # runtimes hold as integers, not at the model's bf16/fp16/fp8
    # activation dtype. I32 matches vLLM v1's input_ids buffer
    # (`gpu_model_runner.py`: `self.input_ids = self._make_buffer(
    # max_num_tokens, dtype=torch.int32)`). Note sglang holds input_ids as
    # int64 instead (`model_executor/input_buffers.py`), so this is
    # framework-dependent; we follow the default vLLM binding. Either way the
    # term is a rounding error next to the embedding table read — it is here
    # for fidelity, not magnitude. An op that declares it reads indices and
    # no data operand, so its kernel computes at its role's dtype
    # (`access`'s operand).
    # `None` (the default) means "use the role's activation dtype".
    input_dtype: Optional[str] = None

    # --- Read-only sub-contract forwarding descriptors ---
    # Keep direct attribute access (`op.shape_in`, `op.output_kind`, ...)
    # compatible with existing consumers and `OpView` while keeping the five
    # composed sub-contracts as the sole owners of these 46 fields.
    input_kinds = _SubContractAttr("edge", "input_kinds")
    input_usages = _SubContractAttr("edge", "input_usages")
    input_roles = _SubContractAttr("edge", "input_roles")
    preserving_sources = _SubContractAttr("edge", "preserving_sources")
    output_kind = _SubContractAttr("edge", "output_kind")
    preserves_input_kind = _SubContractAttr("edge", "preserves_input_kind")
    secondary_outputs = _SubContractAttr("edge", "secondary_outputs")
    secondary_output_kinds = _SubContractAttr("edge", "secondary_output_kinds")
    gather_source = _SubContractAttr("edge", "gather_source")

    shape_in = _SubContractAttr("shape", "shape_in")
    shape_out = _SubContractAttr("shape", "shape_out")
    alt_shape_in = _SubContractAttr("shape", "alt_shape_in")
    shape_kind = _SubContractAttr("shape", "shape_kind")
    out_key = _SubContractAttr("shape", "out_key")
    axis_locked = _SubContractAttr("shape", "axis_locked")
    axis_required = _SubContractAttr("shape", "axis_required")
    permute_to = _SubContractAttr("shape", "permute_to")
    input_rank_is_exact = _SubContractAttr("shape", "input_rank_is_exact")
    dim_map_exceeds_templates = _SubContractAttr("shape", "dim_map_exceeds_templates")
    input_contract = _SubContractAttr("shape", "input_contract")
    call_site_dims_contract = _SubContractAttr("shape", "call_site_dims_contract")

    weight_shape = _SubContractAttr("storage", "weight_shape")
    weight_tensor_suffix = _SubContractAttr("storage", "weight_tensor_suffix")
    tensors = _SubContractAttr("storage", "tensors")
    is_buffer = _SubContractAttr("storage", "is_buffer")
    is_side_buffer = _SubContractAttr("storage", "is_side_buffer")
    lookup = _SubContractAttr("storage", "lookup")

    layout_family = _SubContractAttr("layout", "layout_family")
    axis_use = _SubContractAttr("layout", "axis_use")
    couples_on = _SubContractAttr("layout", "couples_on")
    carries_recurrent_state = _SubContractAttr("layout", "carries_recurrent_state")
    tp_axis_placement = _SubContractAttr("layout", "tp_axis_placement")
    sp_axis_effect = _SubContractAttr("layout", "sp_axis_effect")
    output_is_replicated = _SubContractAttr("layout", "output_is_replicated")
    is_comm_op = _SubContractAttr("layout", "is_comm_op")
    reduction = _SubContractAttr("layout", "reduction")
    collective_schedule = _SubContractAttr("layout", "collective_schedule")
    is_dispatch_boundary = _SubContractAttr("layout", "is_dispatch_boundary")

    kv_positions_per_query_fn = _SubContractAttr("cache", "kv_positions_per_query_fn")
    kv_storage_positions_per_query_fn = _SubContractAttr(
        "cache", "kv_storage_positions_per_query_fn")
    kv_positions_per_step_fn = _SubContractAttr("cache", "kv_positions_per_step_fn")
    kv_pairs_per_step_fn = _SubContractAttr("cache", "kv_pairs_per_step_fn")
    cost_pairs_fn = _SubContractAttr("cache", "cost_pairs_fn")
    kv_block_anchor = _SubContractAttr("cache", "kv_block_anchor")
    kv_stream_union = _SubContractAttr("cache", "kv_stream_union")
    kv_stream_marker = _SubContractAttr("cache", "kv_stream_marker")

    def __init__(
        self,
        name: str,
        flops_fn: Callable[[Dict[str, Any]], Expr],
        params_fn: Callable[[Dict[str, Any]], Expr],
        **kwargs: Any,
    ) -> None:
        contract_types, field_owners, direct_fields = _opspec_schema
        remaining = dict(kwargs)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "flops_fn", flops_fn)
        object.__setattr__(self, "params_fn", params_fn)

        sub_kwargs: Dict[str, Dict[str, Any]] = {
            cname: {} for cname in contract_types
        }
        for key in list(remaining):
            owner = field_owners.get(key)
            if owner is not None:
                sub_kwargs[owner][key] = remaining.pop(key)

        for cname, ctype in contract_types.items():
            has_object = cname in remaining
            flat = sub_kwargs[cname]
            if has_object and flat:
                raise TypeError(
                    f"OpSpec({name!r}): cannot pass both {cname!r} and its "
                    f"flat field(s) {sorted(flat)}")
            if has_object:
                value = remaining.pop(cname)
                if not isinstance(value, ctype):
                    raise TypeError(
                        f"OpSpec({name!r}): {cname!r} must be a "
                        f"{ctype.__name__}, got {type(value).__name__}")
            else:
                try:
                    value = ctype(**flat)
                except ValueError as exc:
                    raise ValueError(f"OpSpec({name!r}): {exc}") from exc
            object.__setattr__(self, cname, value)

        for fname, decl in direct_fields.items():
            if fname in ("name", "flops_fn", "params_fn") or fname in contract_types:
                continue
            if fname in remaining:
                value = remaining.pop(fname)
            elif decl.default is not dataclasses.MISSING:
                value = decl.default
            else:
                value = decl.default_factory()
            object.__setattr__(self, fname, value)

        if remaining:
            unexpected = sorted(remaining)[0]
            raise TypeError(
                f"OpSpec.__init__() got an unexpected keyword argument "
                f"{unexpected!r}")
        self.__post_init__()

    def replace(self, **changes: Any) -> "OpSpec":
        """Return a re-validated copy with top-level or sub-contract updates.

        Accepts either whole sub-contract replacements (`edge=EdgeContract(...)`)
        or flat fields belonging to a sub-contract (`preserving_sources=()`),
        refusing contradictory updates to the same sub-contract in one call.
        """
        _, field_owners, direct_fields = _opspec_schema
        direct_changes: Dict[str, Any] = {}
        sub_changes: Dict[str, Dict[str, Any]] = {}
        for key, value in changes.items():
            if key in direct_fields:
                direct_changes[key] = value
            elif key in field_owners:
                sub_changes.setdefault(field_owners[key], {})[key] = value
            else:
                raise TypeError(
                    f"OpSpec.replace() got an unexpected keyword argument "
                    f"{key!r}")
        target_name = direct_changes.get("name", self.name)
        for cname, flat in sub_changes.items():
            if cname in direct_changes:
                raise TypeError(
                    f"OpSpec.replace(): cannot pass both {cname!r} and its "
                    f"flat field(s) {sorted(flat)}")
            try:
                direct_changes[cname] = dataclasses.replace(
                    getattr(self, cname), **flat)
            except ValueError as exc:
                raise ValueError(f"OpSpec({target_name!r}): {exc}") from exc
        return dataclasses.replace(self, **direct_changes)

    def __post_init__(self) -> None:
        self.layout.validate(
            name=self.name,
            weight_shape=self.storage.weight_shape,
            out_key=self.shape.out_key,
            operand_shapes=self.shape.operand_shapes,
        )
        for declared in (self.output_dtype, self.input_dtype):
            if declared is not None:
                canonical(declared)          # an unknown name fails here
        if self.processor_step is not None:
            try:
                object.__setattr__(self, "processor_step",
                                   ProcessorStep(self.processor_step))
            except ValueError as e:
                raise ValueError(
                    f"OpSpec({self.name!r}): unknown processor_step "
                    f"{self.processor_step!r}. Valid: "
                    f"{[k.value for k in ProcessorStep]}") from e
        # The shared declaration contract owns roles, usages, edge kinds,
        # preserving sources, output defaults, and secondary-port kinds.
        completed_kind = completed_output_kind(self)
        if completed_kind != self.edge.output_kind:
            object.__setattr__(
                self, "edge",
                dataclasses.replace(self.edge, output_kind=completed_kind),
            )
        gap = declaration_contract_gap(
            self,
            where=f"OpSpec({self.name!r}): ",
            enforce_position_counts=False,
        )
        if gap is not None:
            raise ValueError(gap)
        self.storage.validate(name=self.name, arity=self.shape.arity())

    @property
    def linear_labels(self) -> Optional[Tuple[str, str]]:
        """`(out, in)` for an op of the linear layout family, else None —
        the labels its `[Out, In]` weight carries."""
        return self.layout.linear_labels(self.storage.weight_shape)

    def layout_axis_use(self) -> Dict[str, AxisUseDecl]:
        """The op's axis tags for its layout family: the in axis contracts
        by sum for the linear family; declared for the recurrent family."""
        return self.layout.layout_axis_use(self.storage.weight_shape)

    def input_role(self, position: int) -> Optional[str]:
        """The part input `position` plays in this op, or None when the op
        declares no role for it."""
        return self.edge.input_role(position)

    def input_kind(self, position: int) -> str:
        """Kind of the edge this op expects at input `position`
        (default `activation` — most edges in the graph)."""
        return declared_input_kind(self, position)

    def input_usage(self, position: int) -> str:
        """How input `position` is used (default `value` — the op computes
        on it)."""
        return declared_input_usage(self, position)

    def produced_kind(self, input_kind: str) -> str:
        """The edge kind this op's primary output carries for `input_kind`."""
        return resolve_declared_output_kind(
            self, lambda _position: input_kind,
            where=f"OpSpec({self.name!r})")

    # Display string in canonical Symbols, used by `spec_worker.py` for
    # the LLM-facing op-registry table. Evaluation does not read this;
    # per-node tooltips render the formula layer instead, whose expressions carry
    # model-level Symbols (`d_model`, `n_heads`, `d_head`, …) populated during the symbolic
    # mode pass that runs alongside the numeric traversal.
    @property
    def flops_expr(self) -> str:
        return self.flops_expr_override or _derive_display(self.flops_fn)

    @property
    def params_expr(self) -> str:
        return self.params_expr_override or _derive_display(self.params_fn)

    # -- Questions consumers ask -------------------------------------------
    #
    # Derived, so they are answered here once instead of re-derived at each
    # call site from the fields above. The distinction from a field is
    # whether the answer is already implied: `is_activation` is a fact only
    # the op's author has, `has_weight` is a reading of `weight_shape`.
    # Every one of these replaced a name list kept at a consumer, and every
    # list was missing an op by the time it was replaced.

    def has_weight(self) -> bool:
        """Whether this op puts a learnable tensor on disk."""
        return self.storage.has_weight()

    def has_forward_submodule(self) -> bool:
        """Whether a forward calls this op by the spec node's own name —
        `self.<node name>(...)` — so the structural comparator has a call to
        look for.

        Three ways to be inline, all of them already declared on the op: an
        activation is `F.silu(x)`, a rotation is
        `apply_rotary_pos_emb(q, k, cos, sin)`, and everything else that is
        an operator or a free function says `inline_in_forward`. The
        comparator used to carry the union as a hand list of names, which
        held `swa_softmax` and not its two siblings."""
        return not (self.inline_in_forward or self.is_activation
                    or bool(self.rotary_position_axes))

    def has_derivable_dim_map(self) -> bool:
        """Whether this op's DimMap is derived from its `shape_kind` and
        declared templates (`axis_propagation.dim_map` / `signature_for`)."""
        return self.shape.has_derivable_dim_map()

    def _templates_structurally_derivable(self) -> bool:
        """Delegate to `ShapeContract.templates_structurally_derivable()`."""
        return self.shape.templates_structurally_derivable()

    def price_lambdas(self) -> Tuple[Callable[[Dict[str, Any]], Any], ...]:
        """Every lambda this op prices itself with — the ones it declares,
        in declaration order.

        The roster comes from the fields' own annotations
        (`PRICE_LAMBDA_FIELDS`), not from a list here, because "what makes
        up this op's price" is a question the fields already answer and a
        consumer re-listing them answers it a second time. A price lambda
        added tomorrow is inside every law that folds over this."""
        out = []
        for name in PRICE_LAMBDA_FIELDS:
            fn = getattr(self, name)
            if fn is not None:
                out.append(fn)
        return tuple(out)

    def reads_mask(self) -> bool:
        """Whether this op's cost depends on an attention mask — whether ANY
        of the lambdas it prices itself with reads the mask declaration
        `is_causal`. Asked of the lambdas themselves (on the canonical
        symbols), so an op that prices a masked matrix is found without a
        list of their names.

        Every one of them, not `flops_fn` alone: a banded attention declares
        its masked pair count in `cost_pairs_fn` and leaves `flops_fn` a
        function of that count, so asking one field made the answer depend
        on WHICH field an author had happened to put the mask in — the four
        `swa_*` ops answered False while their cost moved with the mask."""
        read: Set[str] = set()

        class _Reads(dict):
            def get(self, key, default=None):
                read.add(key)
                return super().get(key, default)

            def __getitem__(self, key):
                read.add(key)
                return super().__getitem__(key)

        for fn in self.price_lambdas():
            try:
                fn(_Reads(_CANONICAL_DIMS))
            except (KeyError, TypeError, AttributeError, ValueError):
                # A lambda that needs a dim the canonical set lacks stops
                # early; what it read before stopping is still what it reads.
                pass
            if "is_causal" in read:
                return True
        return False

    def is_tensor_source(self) -> bool:
        """A zero-input op that stores a tensor: `is_identity_source` plus
        the precomputed buffers. What arrives from one is a stored tensor,
        never a token-domain activation — which is the question the
        dispatch-zone check asks."""
        return self.storage.is_tensor_source(self.shape.arity())

    def bias_decl(self) -> Optional["TensorDecl"]:
        """The op's `.bias` tensor declaration, if it stores one: gated on
        a per-node dim when `when` is set (`linear`), unconditional otherwise
        (`layernorm`). One fact, read by both paths that ask whether a bias
        is on disk; the name list they used to consult is gone."""
        return self.storage.bias_decl()

    def is_identity_source(self) -> bool:
        """Whether its output IS the tensor it stores, so it moves nothing."""
        return self.storage.is_identity_source(self.shape.arity())

    def is_bare_parameter(self) -> bool:
        """Whether its weight is a naked `nn.Parameter` rather than an
        `nn.Module`'s `.weight`, so its checkpoint name carries no suffix."""
        return self.storage.is_bare_parameter()

    @property
    def operand_shapes(self) -> Tuple[Tuple[Any, ...], ...]:
        """Each operand's declared axis labels, in call order."""
        return self.shape.operand_shapes

    @property
    def declared_forms(self) -> Tuple[Tuple[Tuple[Any, ...], ...], ...]:
        """Every form of operands this op accepts, its primary form first."""
        return self.shape.declared_forms

    def arity(self) -> int:
        """How many inputs it reads."""
        return self.shape.arity()


def _build_opspec_schema() -> Tuple[
    Dict[str, type],
    Dict[str, str],
    Dict[str, dataclasses.Field[Any]],
]:
    """Derive `OpSpec`'s composed sub-contract dispatch map from its fields."""
    contract_types: Dict[str, type] = {
        "edge": EdgeContract,
        "shape": ShapeContract,
        "storage": StorageContract,
        "layout": LayoutContract,
        "cache": CacheContract,
    }
    field_owners: Dict[str, str] = {}
    for cname, ctype in contract_types.items():
        for decl in dataclasses.fields(ctype):
            field_owners[decl.name] = cname
    direct_fields = {decl.name: decl for decl in dataclasses.fields(OpSpec)}
    return contract_types, field_owners, direct_fields


_opspec_schema = _build_opspec_schema()


def _price_lambda_fields() -> Tuple[str, ...]:
    """The `OpSpec` (and sub-contract) fields holding a lambda the engine calls
    with a node's dim frame to price the op, read off the field ANNOTATIONS.

    The annotation is already the declaration: a field typed
    `Callable[[Dict[str, Any]], Expr]` takes a dim frame and returns a
    quantity, which is exactly what "prices this op" means. Derived rather
    than listed so that nobody has to remember a consumer when adding the
    next one — `cost_pairs_fn` was added and `reads_mask` kept asking
    `flops_fn`.

    Matched on the type, never on the name: a `*_fn` convention would sweep
    in `input_contract`, which takes shapes and answers a sentence."""
    want = "Callable[[Dict[str,Any]],Expr]"
    contract_types = _opspec_schema[0]
    out: List[str] = [
        decl.name
        for owner in (OpSpec, *contract_types.values())
        for decl in dataclasses.fields(owner)
        if "".join(str(decl.type).split()) in (want, f"Optional[{want}]")
    ]
    if "flops_fn" not in out:
        # The annotations are the only route to this roster; a spelling
        # change that empties it would make every price-reading law answer
        # False for every op, silently. Loud instead.
        raise AssertionError(
            "OpSpec price-lambda fields could not be read off the "
            f"annotations (got {out}); `reads_mask` and every other law "
            "folding over an op's price depends on this roster")
    return tuple(out)


#: `OpSpec.price_lambdas`'s roster. Module level so it is computed once and
#: so a reader can see the whole of what "this op's price" means.
PRICE_LAMBDA_FIELDS: Tuple[str, ...] = _price_lambda_fields()


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

OP_REGISTRY: Dict[str, OpSpec] = {}


def resolve_shape_template(template, dims: Dict[str, Any]):
    """A declared shape template against a node's dims, or None.

    ONE resolver and ONE guard, shared by `OpSpec.weight_shape` and
    `CustomOpSpec.weight_shape` — the same template form. The guard is what
    eight primitives had each written out for themselves: a shape is None when
    an entry fails to resolve or lands non-positive, because a weight of width
    0 is not a weight, it is an unbound dim that would otherwise be stored as
    a real tensor of no size.

    A bare slot name is a LOOKUP, not a parse. `linear`'s slots are `in` and
    `out`, and `in` is not a legal expression in any language sympy will read —
    the lambdas this replaces did `d["in"]` and never met the question. Only an
    entry that is not a slot is evaluated as an expression, which is what makes
    `"C_in // groups"` expressible at all.

    Every name an entry mentions must be a dim of this node. A name that is
    not — a misspelt `weight_shape:` on a custom op — is a `KeyError` with the
    entry in it, not a free symbol: sympy would happily carry `nonexistent_dim`
    through as a symbol, the guard below would let it pass (it cannot be
    compared to 0), and the tensor would be stored with a shape nobody wrote.
    """
    out = []
    for entry in template:
        if entry == "_shape":
            listed = dims.get("_shape")
            if not listed:
                return None
            for item in listed:
                try:
                    if item is None or int(item) <= 0:
                        return None
                except (TypeError, ValueError):
                    pass
                out.append(item)
            continue
        if isinstance(entry, int):
            v = entry
        elif entry in dims:
            v = dims[entry]
        else:
            unknown = [name for name in re.findall(r"[A-Za-z_]\w*", str(entry))
                       if name not in dims]
            if unknown:
                raise KeyError(
                    f"weight_shape entry {entry!r} names {unknown!r}, which "
                    f"this node does not bind (dims: {sorted(dims)!r})"
                )
            if "//" in str(entry):
                left, right = str(entry).replace(" ", "").split("//", 1)
                lv = dims[left] if left in dims else _dim.eval_dim_expr(left, dims)
                rv = dims[right] if right in dims else _dim.eval_dim_expr(right, dims)
                v = _dim.exact_div(lv, rv)
            else:
                v = _dim.eval_dim_expr(str(entry), dims)
        try:
            if v is None or int(v) <= 0:
                return None
        except (TypeError, ValueError):
            pass
        out.append(v)
    return tuple(out)




def weight_leading_axes(op: Any, dims: Mapping[str, Any]) -> Tuple[Any, ...]:
    """The axes a node's declared weight shape carries ahead of the op's own.

    A node may state the shape of the weight it stores (`shape:`, bound as
    `dims["_shape"]`). Its trailing axes must be the op's own weight template
    (`linear`'s `(out, in)`) and whatever precedes them is the node's: an
    expert bank's `linear` declares `[n_expert_copies, d_ffn, d_model]`. That
    is `torch.matmul`'s batch rule — the matrix is the last two axes, every
    axis before them is a batch axis — and it is the whole of it: the leading
    axes stack every tensor the op stores (`eval.storage`), and the
    activation's batch axes must equal them position by position
    (`eval.op_ref.OpRef.input_contract_violation`).

    `()` for a node that declares no shape, and for an op whose own template
    IS the node's shape (`parameter_tensor`'s `_shape`). A declared shape
    whose trailing axes are not the op's weight is refused: it describes some
    other tensor.
    """
    declared = dims.get("_shape")
    decls = op.tensors or ()
    template = tuple(decls[0].shape) if decls else tuple(op.weight_shape or ())
    if not declared or not template or "_shape" in template:
        return ()
    core = resolve_shape_template(template, dims)
    width = len(core or ())
    if (core is None or len(declared) < width
            or any(not _dim.equal(a, b)
                   for a, b in zip(tuple(declared)[len(declared) - width:],
                                   core, strict=True))):
        raise SpecRefusal(
            f"the declared weight shape "
            f"{[_dim.value_of(x) for x in declared]!r} does not end in the "
            f"op's own weight {[_dim.value_of(x) for x in core or ()]!r}",
            declaration="shape",
            fix="write the stored weight's full shape: any leading axes, "
                "then the op's own weight axes in its order")
    return tuple(declared[:len(declared) - width])


def declaration_is_gemm(declaration: Any) -> bool:
    """Whether a node carrying `declaration` multiplies its stored weight as
    a matrix: a primitive's `OpSpec.gemm`, a spec's own custom op's
    `CustomOpSpec.is_linear_map` (the scoreboard's `op_gemm_family` fact).
    False for a node with no declaration (a fused span asks its origins)."""
    if declaration is None:
        return False
    if isinstance(declaration, OpSpec):
        return bool(declaration.gemm)
    return bool(declaration.is_linear_map)


def weight_shape_of(op: str, declaration: Any,
                    dims: Optional[Dict[str, Any]]) -> Optional[tuple]:
    """The on-disk weight shape of a node carrying `declaration` with `dims`,
    or None.

    The join of two facts each owned elsewhere: the declaration carries the
    template (`OpSpec.weight_shape`, or a custom op's `weight_shape:`), the
    node supplies the resolved slot dims. Neither is the harness's, which is
    why input construction should read this rather than rebuild a weight out
    of the measurement scalars.

    `declaration` is what the leaf carries (`SpecIRNode.declaration`): a
    registered primitive, the spec's own custom op, or None for a node with
    no declaration (a fused span). Asking by name used to answer "no weight"
    for a spec-scoped op, which kept gpt-oss's four packed expert banks — the
    largest tensors in the model — out of every per-rank weight geometry.

    None for an op with no weight, and for a node whose dims resolve the
    template to a non-positive width. A custom op whose declaration does not
    build, or a template naming a dim the node does not bind, raises: the
    old `except Exception: return None` here read as "no weight" and dropped
    the tensor from every per-rank geometry.
    """
    if declaration is None or not dims:
        return None
    if isinstance(declaration, OpSpec):
        spec = declaration
    else:
        if not declaration.weight_shape:
            return None
        from .custom_op_projection import build_custom_op_spec

        spec = build_custom_op_spec(op, declaration)
    template = spec.weight_shape
    if not template:
        return None
    shape = resolve_shape_template(template, dict(dims))
    if shape is None:
        return None
    return (*weight_leading_axes(spec, dims), *shape)


#: Compatibility exports for callers predating the projection split.
#: New imports should name `custom_op_projection` or `registry_projection`.
_COMPAT_PROJECTION_EXPORTS = {
    "build_custom_op_spec": "backend.arch.custom_op_projection",
    "reject_divisible_parameter_names": "backend.arch.custom_op_projection",
    "CONFIG_NAME_TO_OP": "backend.arch.registry_projection",
    "register_op": "backend.arch.registry_projection",
    "op_for_config_name": "backend.arch.registry_projection",
}


def __getattr__(name: str):
    module_name = _COMPAT_PROJECTION_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
