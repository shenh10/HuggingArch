"""A sibling `slice` states its offset, and the offsets tile the axis.

`layout/geometry.py` takes a `slice` that declares no `start` as a window at
0, which is right for one slice and silent for two: Qwen QSA's `gate_slice`
(`q_proj` is `2 * n_heads * d_head` wide, query then sigmoid gate) and
`q_slice` both read `[0, d_head)` — the gate branch re-read the query half and
the last `d_head` channels were read by nobody. The same omission repeated in
five QSA groups and one key-pool group (rotary / NoPE split, the fused-QK
indexer's query / key split), and every numeric anchor was green: FLOPs, HBM
bytes, checkpoint names and storage bytes are identical whichever half a
window names. Only the offsets themselves can say.

One declaration, `dims.start`, and the graph derives the rest:

S1  a declared window lies inside the axis it cuts (`start >= 0`,
    `start + out <= in_extent`);
S2a of two or more sibling windows of one `(producer, axis)`, at most one
    may leave `start` implicit — and never beside an explicit `start: 0`,
    which is the same window stated twice;
S2b declared windows do not overlap (an intentional overlap says
    `overlap: "1"`);
S2c against a `Segmented` producer axis (a packed `gate|up` projection), each
    window is a run of whole segments, and windows that all state their offset
    cover the axis.

The rules read the walked shapes (`Analysis.shapes`) and the resolved `dims:`
(`Analysis.node_dims`), never a display label, so a concretized extent is
judged the same as a symbolic one and a model is never named. S2a is the one
rule held back from gating: the library still carries sibling slices written
before the declaration existed, and a hard gate on them is the mechanical
sweep that follows this one. It is returned beside the gating findings, split
at the source, so a test can demand `warnings == []` of a component it is
writing now.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from backend.arch.eval.dim import same_law, value_of

from ._finding import Finding

BOUNDS = "slice_out_of_bounds"
OMITTED = "slice_start_omitted"
OVERLAP = "slice_interval_overlap"
SEGMENT = "slice_segment_misaligned"


@dataclass(frozen=True)
class _Window:
    """One slice's statement about the axis it cuts."""

    node: Any
    axis: int
    in_extent: Any
    out_extent: Any
    start: Optional[Any]
    overlap: bool

    @property
    def path(self) -> str:
        return self.node.display_path

    @property
    def interval(self) -> Tuple[Any, Any]:
        """`[start, stop)`, with an unstated offset read as the 0 it is."""
        begin = 0 if self.start is None else value_of(self.start)
        return begin, begin + value_of(self.out_extent)


def _normalized_axis(node: Any, rank: int) -> int:
    axis = -1 if node.axis is None else int(node.axis)
    return axis + rank if axis < 0 else axis


def _numbers(*values: Any) -> Optional[List[Any]]:
    """The values as plain numbers, or None when one is symbolic.

    A rule that needs an ordering (bounds, overlap, segment alignment) states
    nothing about a window whose extents are still symbols — the walk's
    symbolic binding is a real deployment, not a missing one.
    """
    out = []
    for value in values:
        raw = value_of(value)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        out.append(raw)
    return out


def _flag(bounds: Dict[str, Any], key: str) -> bool:
    value = bounds.get(key)
    if value is None:
        return False
    # The resolved `dims:` carry a `Dim`, whose `str()` is `"1⟨overlap⟩"` —
    # the name it was bound under, not the value. Read the value half.
    val = value_of(value)
    return val == 1 or str(val).strip() == "1"


def _windows(analysis: Any) -> List[_Window]:
    shapes = analysis.shapes.values
    node_dims = analysis.node_dims.values
    out: List[_Window] = []
    for node in analysis.program.nodes():
        if node.children or node.op != "slice":
            continue
        refs = tuple(node.inputs_obj or ())
        if not refs or refs[0].src is None:
            continue
        shape = shapes.get(node.uid)
        if (shape is None or not shape.ins or not shape.ins[0]
                or shape.out is None):
            continue
        in_shape = shape.ins[0]
        axis = _normalized_axis(node, len(in_shape))
        if not 0 <= axis < len(in_shape) or axis >= len(shape.out):
            continue
        # Only a key the call site declared is the slice's own statement:
        # `node_dims` is the whole scope's binding, so a model-level dim named
        # `start` or `overlap` must not state an offset for a slice that says
        # nothing. `dims_raw` is the unresolved text the author wrote.
        raw = getattr(node, "dims_raw", None) or {}
        own = node_dims.get(node.uid) or {}
        out.append(_Window(
            node=node,
            axis=axis,
            in_extent=in_shape[axis],
            out_extent=shape.out[axis],
            start=own.get("start") if "start" in raw else None,
            overlap=_flag(own, "overlap") if "overlap" in raw else False,
        ))
    return out


def _grouped(windows: List[_Window]) -> Dict[Tuple[int, int], List[_Window]]:
    groups: Dict[Tuple[int, int], List[_Window]] = {}
    for window in windows:
        producer = window.node.inputs_obj[0].src
        groups.setdefault((producer.uid, window.axis), []).append(window)
    return groups


def _siblings(group: List[_Window]) -> str:
    return ", ".join(
        f"{w.path.split('.')[-1]}=[{w.interval[0]}, {w.interval[1]})"
        for w in sorted(group, key=lambda w: w.path))


def _bounds_errors(windows: List[_Window]) -> List[Finding]:
    """S1 — every declared window lies inside its axis."""
    out: List[Finding] = []
    for window in windows:
        if window.start is None:
            continue
        numbers = _numbers(window.start, window.out_extent, window.in_extent)
        if numbers is None:
            continue
        start, width, extent = numbers
        if start < 0 or start + width > extent:
            out.append(Finding(
                kind=BOUNDS,
                node=window.path,
                op="slice",
                axis=window.axis,
                detail=(
                    f"{window.path} (slice) takes [{start}, {start + width}) "
                    f"of an axis {extent} wide, which is outside it. State a "
                    f"window inside `[0, {extent})`: `start` at least 0 and "
                    f"`start + out` at most the axis's extent"),
            ))
    return out


def _omission_warnings(group: List[_Window]) -> List[Finding]:
    """S2a — at most one sibling may leave `start` implicit."""
    implicit = [w for w in group if w.start is None]
    zero = [w for w in group
            if w.start is not None and value_of(w.start) == 0]
    if len(implicit) >= 2:
        conflicting = not all(w.overlap for w in implicit)
    else:
        # One implicit window beside an explicit `start: 0` is the same
        # window stated twice, unless both say the repeat is intended.
        conflicting = bool(implicit and zero) and not (
            all(w.overlap for w in implicit) and all(w.overlap for w in zero))
    if not conflicting:
        return []
    return [Finding(
        kind=OMITTED,
        node=group[0].path,
        op="slice",
        axis=group[0].axis,
        detail=(
            f"sibling slices of one axis leave their offsets implicit, so "
            f"more than one of them reads the window at 0: {_siblings(group)}. "
            "Every sibling that cuts a proper sub-interval states `start:` "
            "(the first `start: \"0\"`, the next its offset) — only an "
            "intentional overlap leaves both unstated, and that one declares "
            "`overlap: \"1\"`"),
        extra={"siblings": [w.path for w in group]},
    )]


def _overlap_errors(group: List[_Window]) -> List[Finding]:
    """S2b — declared windows are disjoint unless an overlap is stated."""
    out: List[Finding] = []
    stated = [w for w in group if w.start is not None]
    for i, left in enumerate(stated):
        for right in stated[i + 1:]:
            if left.overlap or right.overlap:
                continue
            numbers = _numbers(left.start, left.out_extent,
                               right.start, right.out_extent)
            if numbers is None:
                continue
            ls, lw, rs, rw = numbers
            if ls < rs + rw and rs < ls + lw:
                out.append(Finding(
                    kind=OVERLAP,
                    node=left.path,
                    op="slice",
                    axis=left.axis,
                    detail=(
                        f"{left.path} (slice) takes [{ls}, {ls + lw}) and its "
                        f"sibling {right.path.split('.')[-1]} takes "
                        f"[{rs}, {rs + rw}) of the same axis — the windows "
                        "overlap. Siblings tile the axis (or an intentional "
                        "overlap declares `overlap: \"1\"`)"),
                    extra={"other": right.path},
                ))
    return out


def _segment_errors(group: List[_Window], axis_layout: Any) -> List[Finding]:
    """S2c — against a segmented axis, windows are runs of whole segments."""
    segments = getattr(axis_layout, "segments", None)
    if not segments:
        return []
    bounds = [0]
    for _offset, extent, _child in segments:
        bounds.append(bounds[-1] + int(extent))
    total = bounds[-1]
    out: List[Finding] = []
    numeric_intervals: List[Tuple[Any, Any]] = []
    for window in group:
        if window.start is None:
            continue
        numbers = _numbers(window.start, window.out_extent)
        if numbers is None:
            continue
        start, width = numbers
        numeric_intervals.append((start, start + width))
        if start not in bounds or start + width not in bounds:
            out.append(Finding(
                kind=SEGMENT,
                node=window.path,
                op="slice",
                axis=window.axis,
                detail=(
                    f"{window.path} (slice) takes [{start}, {start + width}) "
                    "of an axis whose segments end at "
                    f"{bounds[1:]}; a window of a segmented axis is a run of "
                    "whole segments. Align `start` and `out` to the segment "
                    "boundaries"),
            ))
    if len(group) > 1 and len(numeric_intervals) == len(group):
        # A partition of the axis: one window alone may read one segment on
        # purpose (the other half is another node's business).
        covered = sorted(numeric_intervals)
        edge = 0
        for begin, stop in covered:
            if begin > edge:
                break
            edge = max(edge, stop)
        if edge < total:
            out.append(Finding(
                kind=SEGMENT,
                node=group[0].path,
                op="slice",
                axis=group[0].axis,
                detail=(
                    "sibling slices cover only "
                    f"[{covered[0][0]}, {edge}) of a segmented axis "
                    f"{total} wide: {_siblings(group)}. Together the windows "
                    "must take every segment (a packed `gate|up` projection's "
                    "halves are both read)"),
                extra={"siblings": [w.path for w in group]},
            ))
    return out


def run_slice_offset_check(analysis: Any) -> Tuple[List[Finding], List[Finding]]:
    """`(gating findings, warnings)` for every `slice` in the graph.

    The gating half is S1 / S2b / S2c — statements the spec made that disagree
    with the axis or with each other. The warning half is S2a, a statement the
    spec did not make; it becomes a gate once the library's remaining sibling
    slices state their offsets.
    """
    windows = _windows(analysis)
    errors = _bounds_errors(windows)
    warnings: List[Finding] = []
    states = analysis.states.values
    for (_producer, axis), group in sorted(
            _grouped(windows).items(), key=lambda item: str(item[0][0])):
        if len(group) < 2:
            continue
        if all(same_law(window.out_extent, window.in_extent)
               for window in group):
            # Whole-axis windows of one axis are one statement repeated, not a
            # partition of it (two readers of the same full tensor).
            continue
        warnings.extend(_omission_warnings(group))
        errors.extend(_overlap_errors(group))
        producer_state = states.get(group[0].node.inputs_obj[0].src.uid)
        layout = getattr(producer_state, "layout", None)
        if layout is not None and axis < len(layout):
            errors.extend(_segment_errors(group, layout[axis]))
    return errors, warnings
