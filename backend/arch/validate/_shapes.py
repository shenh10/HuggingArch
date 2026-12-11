"""Cross-input geometry validation on multi-input primitive ops.

For every multi-input op in every used block template, verifies that the
upstream-derived input shapes are mutually consistent in the way the op
needs:
  • `axis_concat`        — all inputs share rank; non-axis dims agree
  • exact-template ops   — every axis the op's signature says two of its
                           inputs SHARE has one extent across them

Returns a list of `shape_mismatches` dicts with `{template, node, op,
kind, shapes, msg}`. Surfaces dataflow geometry bugs at validate time
that would otherwise only show up at frontend render time.
"""
from __future__ import annotations

from dataclasses import replace

from backend.arch.eval.dim import value_of
from backend.arch.shape_node import ShapeProbe, _Ref

from ._finding import Finding


def _input_shapes_of(report) -> list:
    """Coerce NodeReport.shape_in into a list of input shapes (one per
    upstream input). Single-input ops carry a flat list, multi
    carry list-of-lists."""
    si = report.shape_in
    if si is None:
        return []
    if si and isinstance(si[0], list):
        return [list(s) for s in si]
    return [list(si)]


def _equal_dim(a, b) -> bool:
    """Two evaluated extents agree. `value_of` is the one reading of a
    `Dim` / number this package makes; a symbol that never resolved is
    compared as itself and is not equal to a number."""
    return a == b or value_of(a) == value_of(b)


class _NoCustomOps:
    """Scope with no spec-scoped custom ops, for unit callers of
    `_check_shared_axes` that pass no `ResolvedSpec`."""

    @staticmethod
    def custom_op(_op_name: str) -> None:
        return None


def _resolve_op(resolved, op_name: str, *, axis=None):
    """Resolve `op_name` through `OpRef.resolve` across both registered
    primitives and the spec's `custom_ops` table."""
    from backend.arch.eval.op_ref import OpRef

    return OpRef.resolve(
        op_name, resolved if resolved is not None else _NoCustomOps, axis=axis)


def _check_axis_concat(nr, shapes) -> list:
    """Non-axis dims must match (or broadcast); ranks must agree."""
    issues = []
    ranks = {len(s) for s in shapes}
    if len(ranks) > 1:
        issues.append(Finding(
            kind="rank_mismatch", node=nr.name, op=nr.op, shapes=shapes,
            detail=f"input ranks {sorted(ranks)} disagree",
        ))
        return issues
    a_shape = shapes[0]
    rank = next(iter(ranks))
    ax = nr.axis if nr.axis is not None else -1
    ax = ax if ax >= 0 else rank + ax
    for j, b_shape in enumerate(shapes[1:], start=1):
        for i in range(rank):
            if i == ax:
                continue
            if _equal_dim(a_shape[i], b_shape[i]):
                continue
            if value_of(a_shape[i]) == 1 or value_of(b_shape[i]) == 1:
                continue
            issues.append(Finding(
                kind="concat_dim_mismatch", node=nr.name, op=nr.op,
                shapes=shapes, axis=ax,
                detail=f"axis {i}: input0={a_shape[i]} vs input{j}={b_shape[i]} "
                    f"(only axis {ax} is concat-summed)",
            ))
            return issues
    return issues


def _check_shared_axes(nr, shapes, resolved=None) -> list:
    """Every axis the op's signature says two of its inputs SHARE has one
    extent on both. Which axes those are is read from the op's own signature
    (`signature_for`: the `shape_in` einsum template plus `shape_kind`) — a
    label at two or more input positions. Only where the op declares that
    template exact (`OpSpec.input_rank_is_exact` /
    `CustomOpSpec.input_rank_is_exact`, resolved uniformly through
    `OpRef.resolve`); an illustrative template says nothing about which axes
    meet. A template that does not fit the wired ranks is
    `edge_consistency_errors`' finding, not this one.

    Sharing a label IS the signature's statement that two axes are the same
    index, so this holds for every shared label and not only for the ones
    the output drops. It used to ask `consumed()` — labels absent from the
    output — which is the question placement needs and a strictly smaller
    one: `attention_score`'s selection is read on the score's own query rows,
    `s_query` is in the output, and so two operands' disagreement about how
    many query rows there are had no owner. Hy4's draft index builder handed
    a score a selection built over a different stack's rows and reached the
    layout, where the refusal came out as a remark about dim spellings.

    The three label kinds whose extents are NOT meant to agree are the
    signature's own: `concat` sums them, `selects` bounds them, `sizes` takes
    the new extent from the node's dims.
    """
    from backend.arch.axis_propagation import signature_for

    op_ref = _resolve_op(resolved, nr.op, axis=nr.axis)
    if op_ref is None:
        return []
    op_spec = op_ref.spec
    if not op_spec.input_rank_is_exact:
        return []
    rank_out = len(nr.shape_out) if nr.shape_out is not None else None
    in_ranks = tuple(len(s) for s in shapes)
    sig = signature_for(
        op_spec, _declared_rank_node(nr, rank_out or 0, list(in_ranks)),
        rank_out, in_ranks)
    if sig is None:
        return []
    exempt = set(sig.concat) | set(sig.selects) | set(sig.sizes)
    for label in sorted({lbl for one in sig.ins for lbl in one} - exempt):
        at = [(i, j) for i, j in sig.positions(label)
              if i < len(shapes) and j < len(shapes[i])]
        if len(at) < 2:
            continue
        (i0, j0), rest = at[0], at[1:]
        for i, j in rest:
            if _equal_dim(shapes[i0][j0], shapes[i][j]):
                continue
            consumed = label in sig.consumed()
            return [Finding(
                # One kind, because there is one repair: make the two
                # producers agree. Whether the output keeps the label
                # (`consumed`) is in the detail, where this node's facts
                # belong; it does not change what the author has to fix, so
                # it is not a second question for the kind to name.
                kind="axis_extent_mismatch", node=nr.name, op=nr.op,
                shapes=shapes,
                detail=f"{nr.op} "
                    f"{'contracts' if consumed else 'reads both inputs on'} "
                    f"axis {label}: input{i0}[{j0}]="
                    f"{shapes[i0][j0]} vs input{i}[{j}]={shapes[i][j]} — the "
                    f"signature says these are one index, so one of the two "
                    f"producers is wired at the wrong extent: an upstream "
                    f"head_broadcast / view_split is missing, {label} is "
                    f"bound to a different dim on one side, or that operand "
                    f"is built over other rows than this op reads it on.",
            )]
    return []


def _check_node(resolved, nr, parent, issues) -> None:
    """Cross-input geometry rules for one node; recurses into components."""
    from backend.arch.ops import ShapeKind

    path = f"{parent}.{nr.name}" if parent else nr.name
    if nr.is_component or not nr.op:
        for c in (nr.children or []):
            _check_node(resolved, c, path, issues)
        return
    op_ref = _resolve_op(resolved, nr.op, axis=nr.axis)
    if op_ref is None or not op_ref.shape_kind:
        return
    kind = ShapeKind(op_ref.shape_kind)
    # Rank / dim agreement only matters cross-input. Single-input
    # ops can't have an inconsistency by themselves.
    shapes = _input_shapes_of(nr)
    if len(shapes) < 2:
        return

    # AXIS_CONCAT: non-axis dims must match (or broadcast) — catches
    # concatenated tensors from different head-rank paths (the MLA k_pe
    # broadcast bug). Everything else: the axes the op's own signature says
    # two inputs SHARE must agree across them — catches a K whose d_head is
    # not Q's (a k_eq_v path bypassing head_broadcast on DSv4-Pro), a score
    # read on a selection built over another stack's query rows, and the
    # same on every attention variant whose template is exact.

    if kind is ShapeKind.AXIS_CONCAT:
        found = _check_axis_concat(nr, shapes)
    else:
        found = _check_shared_axes(nr, shapes, resolved=resolved)
    issues.extend(replace(issue, template=parent) for issue in found)


def _run_shape_consistency_check(resolved, block_results) -> list:
    """For every multi-input primitive op in every used block template,
    verify the upstream-derived input shapes are mutually consistent
    in the way the op needs:

      * `axis_concat`  — all inputs share rank; non-axis dims agree
                         pairwise (axis dim sums).
      * exact-template ops — every label the op's signature puts on two or
                         more inputs has one extent there: d_head between Q
                         and K, s_kv between the probabilities and V, the
                         query rows between a score and its selection.
      * `preserve`-multi (add/mul) — all inputs share full shape.
      * `explicit` / `source` — no generic cross-input rule; the
        DimMap is the declaration.

    Returns a list of issue dicts. Empty list when geometry holds.
    Catches the MLA k_pe pattern (broadcasting forgotten → concat of
    [B,n_heads,s_ctx,d_head] with [B,s_ctx,d_qk_rope] mismatches
    rank/dim) and similar.
    """

    issues: list = []
    for tmpl_name, _count, br in block_results:
        for nr in br.nodes:
            _check_node(resolved, nr, parent=tmpl_name, issues=issues)
    return issues



# --- per-op DimMap consistency (intra-node, all ops) -----------------------
def _rank_node(out_rank, axes, axis, in_ranks) -> ShapeProbe:
    """A rank-only `ShapeNode` view for `axis_propagation.dim_map`: output rank,
    permute axes / replace axis, and input ranks (each input a rank-only src)."""
    return ShapeProbe(
        out_shape=tuple(range(out_rank)), axes=axes, axis=axis,
        inputs_obj=tuple(_Ref(src=ShapeProbe(out_shape=tuple(range(r))))
                         for r in in_ranks))


def _declared_rank_node(nr, out_rank, in_ranks) -> ShapeProbe:
    """`_rank_node` for a report's node. The permutation and the replace-axis
    are DECLARED, on the IR node the DTO already references — read the
    declaration, never reconstruct it from display labels (a concretized axis
    renders as its bare extent, and two same-sized axes made the
    reconstruction refuse: 260 transposes across the corpus lost their
    signature to a recovery of a fact that was never lost)."""
    ir = nr.ir_node
    axes = ir.axes if ir is not None else None
    if axes is None:
        axes = nr.axes
    axis = ir.axis if ir is not None else None
    if axis is None:
        axis = nr.axis
    return _rank_node(out_rank, axes, axis, in_ranks)


def run_dim_map_consistency_check(resolved, block_results) -> list:
    """For every primitive op, verify the per-op DimMap's size relations
    against the engine-resolved shapes — a `from` copies its input dim, a
    `merge` equals the product of its inputs, a `split`'s parts multiply back
    to the input dim. Generalises `_run_shape_consistency_check` (which only
    covers a few multi-input families' cross-input agreement) to EVERY mapped
    op's input→output correspondence — so a `view_split` on a flat dim that
    isn't n_heads·d_head, or a node whose resolved input shape doesn't fit the op (a
    mis-wired edge / missing reshape), surfaces at validate time. Positional
    (never reads an axis label), so a concretized head axis is checked the same.
    """
    from backend.arch.axis_propagation import (
        edge_consistency_errors,
        shape_consistency_errors,
    )

    issues: list = []

    def _int_or_none(x):
        """Concrete integer extent, or None when an axis stayed symbolic.

        Kept per-axis instead of dropping the whole operand: filtering out an
        operand with one symbolic axis shifted every later operand's index down
        and matched a 3-operand node against a 2-operand form."""
        v = value_of(x)
        return int(v) if isinstance(v, int) and not isinstance(v, bool) else None

    def _ins(nr):
        si = nr.shape_in
        if si is None:
            return []
        if si and isinstance(si[0], (list, tuple)):
            return [list(s) for s in si]
        return [list(si)]

    def _check(nr, parent):
        if nr.is_component or not nr.op:
            for c in (nr.children or []):
                _check(c, f"{parent}.{nr.name}" if parent else nr.name)
            return
        if not nr.shape_out:
            return
        raw_out = list(nr.shape_out)
        out = [_int_or_none(x) for x in raw_out]
        raw_ins = _ins(nr)
        if not raw_ins or any(not s for s in raw_ins):
            return
        ins = [[_int_or_none(x) for x in s] for s in raw_ins]
        node = _declared_rank_node(nr, len(out), [len(s) for s in ins])
        issues.extend(Finding(
            kind="dim_map_mismatch", template=parent, node=nr.name, op=nr.op,
            shapes=[*raw_ins, raw_out], detail=e,
        ) for e in shape_consistency_errors(nr.op, node, ins, out))
        issues.extend(Finding(
            kind="edge_rank_mismatch", template=parent, node=nr.name,
            op=nr.op, shapes=raw_ins, detail=e,
        ) for e in edge_consistency_errors(nr.op, node, ins, len(out)))

    for tmpl, _count, br in block_results:
        for nr in br.nodes:
            _check(nr, parent=tmpl)
    return issues
