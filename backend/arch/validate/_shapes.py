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

from backend.arch.eval.dim import same_law, value_of
from backend.arch.shape_node import ShapeProbe, _Ref

from ._finding import Finding


def _input_shapes_of(report) -> list:
    """Coerce NodeReport.shape_in into a list of input shapes (one per
    upstream input). Single-input ops carry a flat sequence, multi
    carry a sequence-of-sequences."""
    si = report.shape_in
    if si is None:
        return []
    if si and isinstance(si[0], (list, tuple)):
        return [list(s) for s in si]
    return [list(si)]


def _equal_dim(a, b) -> bool:
    """Two evaluated extents agree. `value_of` is the one reading of a
    `Dim` / number this package makes; a symbol that never resolved is
    compared as itself and is not equal to a number."""
    return a == b or value_of(a) == value_of(b)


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


def _check_shared_axes(nr, shapes, *, op_spec=None) -> list:
    """Every axis the op's signature says two of its inputs SHARE has one
    extent on both. Which axes those are is read from the op's own signature
    (`signature_for`: the `shape_in` einsum template plus `shape_kind`) — a
    label at two or more input positions. Only where the op declares that
    template exact (`OpView.input_rank_is_exact`, read from the materialized
    `NodeReport.declaration`); an illustrative template says nothing about
    which axes meet, and `ShapeKind.BROADCAST` ops use broadcast semantics
    rather than strict equality. A template that does not fit the wired ranks
    is `edge_consistency_errors`' finding, not this one.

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
    from backend.arch.ops import ShapeKind

    if op_spec is None:
        op_spec = nr.declaration
    if op_spec is None or not op_spec.input_rank_is_exact:
        return []
    if op_spec.shape_kind and ShapeKind(op_spec.shape_kind) is ShapeKind.BROADCAST:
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


def _check_node(nr, parent, issues) -> None:
    """Cross-input geometry rules for one node; recurses into components."""
    from backend.arch.ops import ShapeKind

    path = f"{parent}.{nr.name}" if parent else nr.name
    if nr.is_component or not nr.op:
        for c in (nr.children or []):
            _check_node(c, path, issues)
        return
    op_spec = nr.declaration
    if op_spec is None or not op_spec.shape_kind:
        return
    kind = ShapeKind(op_spec.shape_kind)
    # Rank / dim agreement only matters cross-input. Single-input
    # ops can't have an inconsistency by themselves.
    shapes = _input_shapes_of(nr)
    if len(shapes) < 2:
        return

    # AXIS_CONCAT: non-axis dims must match (or broadcast) — catches
    # concatenated tensors from different head-rank paths (the MLA k_pe
    # broadcast bug). BROADCAST: unit-extent / trailing-rank broadcast rules
    # belong to `elementwise_broadcast_shape` in `run_dim_map_consistency_check`,
    # never strict shared-axis equality. Everything else: the axes the op's own
    # signature says two inputs SHARE must agree across them — catches a K
    # whose d_head is not Q's (a k_eq_v path bypassing head_broadcast on
    # DSv4-Pro), a score read on a selection built over another stack's query
    # rows, and the same on every attention variant whose template is exact.

    if kind is ShapeKind.AXIS_CONCAT:
        found = _check_axis_concat(nr, shapes)
    elif kind is ShapeKind.BROADCAST:
        found = []
    else:
        found = _check_shared_axes(nr, shapes, op_spec=op_spec)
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
            _check_node(nr, parent=tmpl_name, issues=issues)
        _check_overlapping_slices(br.nodes, parent=tmpl_name, issues=issues)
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


def iter_dim_map_leaves(block_results):
    """Yield `(parent, nr, raw_ins, raw_out, ins, out, rank_node)` for every
    primitive leaf in `block_results` that carries non-empty input and output
    shapes.

    Extents keep their `value_of` representation (Python `int`, `sympy.Integer`,
    or symbolic `sympy.Expr`) so neither operand positions nor symbolic
    broadcast checks are dropped. Shared by `run_dim_map_consistency_check`
    and the P7 index-signature refusal pin so both inspect the exact same
    leaves."""

    def _walk(nr, parent):
        if nr.is_component or not nr.op:
            sub = f"{parent}.{nr.name}" if parent else nr.name
            for c in (nr.children or []):
                yield from _walk(c, sub)
            return
        if not nr.shape_out:
            return
        raw_out = list(nr.shape_out)
        raw_ins = _input_shapes_of(nr)
        if not raw_ins or any(not s for s in raw_ins):
            return
        out = [value_of(x) for x in raw_out]
        ins = [[value_of(x) for x in s] for s in raw_ins]
        node = _declared_rank_node(nr, len(out), [len(s) for s in ins])
        yield parent, nr, raw_ins, raw_out, ins, out, node

    for tmpl, _count, br in block_results:
        for nr in br.nodes:
            yield from _walk(nr, tmpl)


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
    for parent, nr, raw_ins, raw_out, ins, out, node in iter_dim_map_leaves(
        block_results
    ):
        op_spec = nr.declaration
        if op_spec is None:
            continue
        issues.extend(Finding(
            kind="dim_map_mismatch", template=parent, node=nr.name, op=nr.op,
            shapes=[*raw_ins, raw_out], detail=e,
        ) for e in shape_consistency_errors(op_spec, node, ins, out))
        issues.extend(Finding(
            kind="edge_rank_mismatch", template=parent, node=nr.name,
            op=nr.op, shapes=raw_ins, detail=e,
        ) for e in edge_consistency_errors(
            op_spec, node, ins, len(out), op_name=nr.op))
    return issues


def _resolved_slice_interval(nr):
    """Return `(src, norm_axis, has_explicit_start, start_val, stop_val, width)`
    for a `slice` NodeReport, or None if the node's input / shape is
    unavailable."""
    ir = nr.ir_node
    if ir is None or not ir.inputs:
        return None
    shapes = _input_shapes_of(nr)
    if not shapes or not shapes[0]:
        return None
    in_shape = shapes[0]
    rank = len(in_shape)
    ax = -1 if ir.axis is None else int(ir.axis)
    ax = ax + rank if ax < 0 else ax
    if not 0 <= ax < rank:
        return None
    dims = ir.dims or {}
    has_start = dims.get("start") is not None
    start = value_of(dims["start"]) if has_start else 0
    in_extent = value_of(in_shape[ax])
    if "out" in dims:
        width = value_of(dims["out"])
    elif has_start:
        width = in_extent - start
    elif nr.shape_out and ax < len(nr.shape_out):
        width = value_of(nr.shape_out[ax])
    else:
        return None
    stop = start + width
    return (ir.inputs[0], ax, has_start, start, stop, width)


def _check_overlapping_slices(nodes, parent, issues) -> None:
    """Detect sibling `slice` nodes reading the same producer along the same
    normalized axis with completely identical `[start, start + out)` intervals.

    A common spec bug when splitting a fused projection (e.g. `gate_up_proj`
    or a 3-row query bank) is declaring `start:` on one slice or repeating an
    offset while leaving another slice at default `start = 0` or the same
    offset, causing both branches to read the exact same sub-tensor.

    To stay false-positive-free on legacy un-offset components that predate
    explicit `start:` annotations (which omit `start` on every sibling slice
    and rely on layout-level segment tiling), this check enforces non-overlap
    whenever at least one slice in the colliding pair declares an explicit
    `start`, OR when `start` is omitted on a pair that shares an explicit
    `start = 0` / same-offset sibling. Purely un-offset legacy groups where no
    sibling in the `(producer, axis)` group declares `start` at all are left
    for the dedicated corpus-wide offset migration.
    """
    by_src_axis: dict = {}
    for nr in nodes or ():
        path = f"{parent}.{nr.name}" if parent else nr.name
        if nr.is_component or not nr.op:
            _check_overlapping_slices(nr.children or (), path, issues)
            continue
        if nr.op != "slice":
            continue
        info = _resolved_slice_interval(nr)
        if info is None:
            continue
        src, ax, has_start, start, stop, width = info
        by_src_axis.setdefault((src, ax), []).append(
            (nr, has_start, start, stop, width)
        )

    for (src, ax), group in by_src_axis.items():
        if len(group) < 2:
            continue
        if not any(has_start for _nr, has_start, _s, _e, _w in group):
            continue
        for i in range(len(group)):
            nr_a, hs_a, start_a, stop_a, width_a = group[i]
            for j in range(i + 1, len(group)):
                nr_b, hs_b, start_b, stop_b, _width_b = group[j]
                if nr_a.name == nr_b.name:
                    continue
                if same_law(start_a, start_b) and same_law(stop_a, stop_b):
                    issues.append(Finding(
                        kind="overlapping_slice",
                        template=parent,
                        node=f"{nr_a.name}, {nr_b.name}",
                        op="slice",
                        axis=ax,
                        detail=(
                            f"sibling slices {nr_a.name!r} and {nr_b.name!r} "
                            f"both read {src!r} on axis {ax} over the exact "
                            f"same interval [{start_a}, {stop_a}) "
                            f"(width={width_a}; explicit start: "
                            f"{nr_a.name}={hs_a}, {nr_b.name}={hs_b}). "
                            "Declare distinct `start:` offsets on each slice "
                            "so the branches read disjoint sub-tensors."
                        ),
                    ))
