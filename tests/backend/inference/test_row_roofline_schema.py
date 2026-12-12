"""Schema reconciliation gates for `row_roofline` vocabularies (`BOUNDS`,
`EXPR_NAMES`, `RowTimes._fields`, and `ACCESS_TERMS`)."""
from __future__ import annotations

import sympy as sp

from backend.inference.calibration_overlay import (
    ACCESS_TERM_COLUMNS,
    _access_terms,
)
from backend.inference.row_roofline import (
    ACCESS_TERMS,
    BOUNDS,
    COLUMNS,
    EXPR_NAMES,
    LAUNCH_S,
    PEAK_BW,
    POINT_NAMES,
    ROW,
    AccessTerms,
    LawBook,
    RowCard,
    RowTimes,
    Share,
    build_row_exprs,
    law_columns,
    point_columns,
)
from backend.inference.comm_cost import Fabric


def test_bounds_expr_names_and_row_times_reconcile_bidirectionally():
    bound_exprs = tuple(f"t_{b}" for b in BOUNDS)
    expr_times = tuple(n for n in EXPR_NAMES if n.startswith("t_") and n != "t_op")
    all_expr_times = {n for n in EXPR_NAMES if n.startswith("t_")}

    assert bound_exprs == expr_times
    assert set(bound_exprs) | {"t_op"} == set(RowTimes._fields)
    assert all_expr_times == set(RowTimes._fields)
    assert "t_op" in EXPR_NAMES
    assert len(BOUNDS) == len(set(BOUNDS))
    assert len(EXPR_NAMES) == len(set(EXPR_NAMES))


def test_row_times_bound_follows_bounds_and_tie_break_order():
    # Each declared bound wins when it is uniquely the largest term.
    for winner in BOUNDS:
        values = {f"t_{b}": (2.0 if b == winner else 1.0) for b in BOUNDS}
        rt = RowTimes(t_op=2.0, **values)
        assert rt.bound == winner

    # On ties, the earliest term in BOUNDS wins.
    for i, winner in enumerate(BOUNDS):
        values = {f"t_{b}": (2.0 if j >= i else 1.0) for j, b in enumerate(BOUNDS)}
        rt = RowTimes(t_op=2.0, **values)
        assert rt.bound == winner


def test_build_row_exprs_keys_match_expr_names_in_order():
    exprs = build_row_exprs(
        count=2,
        flops=128,
        act_in=64,
        act_out=32,
        convert=16,
        kv_read=8,
        demand=100,
        weight_total=1000,
        metadata_total=40,
    )
    assert tuple(exprs) == EXPR_NAMES


def test_access_terms_reconcile_with_expr_names_columns_and_access_sum():
    assert AccessTerms._fields == ACCESS_TERMS
    assert ACCESS_TERMS == ("weight_read", "metadata", "act_in", "act_out", "convert")
    assert set(ACCESS_TERMS) <= set(EXPR_NAMES)
    assert "kv_read" not in ACCESS_TERMS
    assert "access" not in ACCESS_TERMS

    # Every access term has a corresponding declared row column `<term>_bytes_per_rank`.
    row_columns = {c.name: c for c in COLUMNS if c.published_by == ROW}
    for term in ACCESS_TERMS:
        col_name = f"{term}_bytes_per_rank"
        assert col_name in row_columns
        assert row_columns[col_name].source == term

    # Mathematical closure: `access` is the exact sum of `ACCESS_TERMS` (excluding `kv_read`).
    exprs = build_row_exprs(
        count=3,
        flops=256,
        act_in=100,
        act_out=50,
        convert=25,
        kv_read=77,
        demand=400,
        weight_total=1000,
        metadata_total=80,
    )
    summed = sum((exprs[t] for t in ACCESS_TERMS), sp.Integer(0))
    assert sp.simplify(exprs["access"] - summed) == 0
    assert sp.simplify(exprs["t_memory"] - exprs["access"] / PEAK_BW) == 0

    # Zero-cost row takes no launch floor; any non-zero access term triggers a launch.
    zero = build_row_exprs(
        count=2, flops=0, act_in=0, act_out=0, convert=0, kv_read=0,
        demand=0, weight_total=0, metadata_total=0,
    )
    assert zero["access"] == 0
    assert zero["t_launch"] == 0
    for active in ACCESS_TERMS:
        kwargs = dict(
            count=2, flops=0, act_in=0, act_out=0, convert=0, kv_read=0,
            demand=0, weight_total=0, metadata_total=0,
        )
        if active == "weight_read":
            kwargs["demand"] = 10
            kwargs["weight_total"] = 100
        elif active == "metadata":
            kwargs["metadata_total"] = 10
        else:
            kwargs[active] = 10
        one = build_row_exprs(**kwargs)
        assert one["access"] > 0
        assert one["t_launch"] == 2 * LAUNCH_S


def test_calibration_overlay_access_term_columns_match_row_roofline_contract():
    """`calibration_overlay.ACCESS_TERM_COLUMNS` derives from `ACCESS_TERMS`,
    stays a subset of `EXPR_NAMES`, matches `COLUMNS` row publishers, and
    extracts additive terms that close exactly to `access_bytes_per_rank`."""
    assert tuple(ACCESS_TERM_COLUMNS) == ACCESS_TERMS == AccessTerms._fields
    assert set(ACCESS_TERM_COLUMNS) <= set(EXPR_NAMES)
    assert "kv_read" not in ACCESS_TERM_COLUMNS
    assert "access" not in ACCESS_TERM_COLUMNS

    row_columns = {c.name: c for c in COLUMNS if c.published_by == ROW}
    for term, col_name in ACCESS_TERM_COLUMNS.items():
        assert col_name == f"{term}_bytes_per_rank"
        assert col_name in row_columns
        col = row_columns[col_name]
        assert col.source == term
        assert col.additive is True
        assert col.share is Share.RANK

    # End-to-end producer -> consumer closure through LawBook + point_columns.
    book = LawBook()
    exprs = build_row_exprs(
        count=2,
        flops=512,
        act_in=128,
        act_out=64,
        convert=32,
        kv_read=96,
        demand=200,
        weight_total=1000,
        metadata_total=40,
    )
    row = {**law_columns(exprs, book), "is_comm": False, "comm_world": 1}
    point = {name: 1 for name in POINT_NAMES}
    card = RowCard(peak_flops=1e12, peak_bw=1e12, fabric=Fabric(None, None, None), launch_s=0.0)
    at = book.row_at(row, point, card)
    published = point_columns(at, row, card, breakdown=False)

    extracted = _access_terms(published)
    assert tuple(extracted) == ACCESS_TERMS
    assert extracted == {
        "weight_read": 200.0,
        "metadata": 8.0,
        "act_in": 256.0,
        "act_out": 128.0,
        "convert": 64.0,
    }
    assert sum(extracted.values()) == float(published["access_bytes_per_rank"])
