"""Sibling slices state their offsets (`_slice_offsets`).

Qwen QSA's five sibling groups (query / sigmoid gate, rotary / NoPE on q and
k, the fused-QK indexer's query / key split, the indexer query's rotary /
NoPE split) all read one producer and one axis, and before this gate every
one of them left `start` implicit — so both halves of each pair read
`[0, out)` and the second half's channels were read by nobody, with every
numeric anchor green. The rules are checked here both on the walked graph
(the fixed components, and a legacy one that still omits) and on synthetic
windows, so each rule is falsified on its own.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.arch.eval.dim import Dim, value_of
from backend.arch.eval.program import Program
from backend.arch.eval.transforms import Deployment
from backend.arch.layout.layout import Replicated, Segmented
from backend.arch.validate import _slice_offsets as gate
from tests.snapshots import resolve_snapshot, shared_loader

QSA = "Qwen/Qwen3.8-Flash-Next"


@pytest.fixture(scope="module")
def analysis():
    return Deployment(Program.of(
        resolve_snapshot(QSA, shared_loader()))).at(
            batch=1, input_tokens=64).analyze()


def _window(path, start, width, *, overlap=False, in_extent=256):
    return gate._Window(
        node=SimpleNamespace(display_path=path),
        axis=-1,
        in_extent=in_extent,
        out_extent=width,
        start=start,
        overlap=overlap,
    )


def _segmented(half=64):
    return Segmented(segments=(
        (0, half, Replicated(scope=frozenset({0}))),
        (half, half, Replicated(scope=frozenset({0}))),
    ))


def _walked(*nodes, dims):
    """A one-slice walk: `analysis.shapes` / `analysis.node_dims` as the
    gates read them, without evaluating a spec."""
    return SimpleNamespace(
        shapes=SimpleNamespace(values={
            node.uid: SimpleNamespace(ins=[[256]], out=[128])
            for node in nodes}),
        node_dims=SimpleNamespace(values={
            node.uid: values
            for node, values in zip(nodes, dims, strict=True)}),
        program=SimpleNamespace(nodes=lambda: iter(nodes)))


def _slice(uid, raw):
    return SimpleNamespace(
        uid=uid, op="slice", axis=-1, children=(),
        display_path=f"a.slice{uid}", dims_raw=dict(raw),
        inputs_obj=(SimpleNamespace(src=SimpleNamespace(uid=uid + 100)),))


# -- S1: a declared window lies inside its axis --------------------------------

def test_a_window_past_the_end_of_its_axis_is_refused():
    errors = gate._bounds_errors([_window("a.late", 200, 100)])
    assert [f.kind for f in errors] == [gate.BOUNDS]
    assert "outside it" in errors[0].detail


def test_a_negative_offset_is_refused():
    errors = gate._bounds_errors([_window("a.backwards", -8, 64)])
    assert [f.kind for f in errors] == [gate.BOUNDS]


def test_a_window_inside_its_axis_and_an_implicit_one_state_nothing():
    assert gate._bounds_errors([
        _window("a.first", 0, 64), _window("a.second", 64, 64)]) == []
    assert gate._bounds_errors([_window("a.whole", None, 256)]) == []


def test_a_dim_valued_overlap_flag_is_read_through_the_walk():
    """`overlap: "1"` resolves to `Dim(Symbol("overlap"), 1)`, whose text is
    `"1⟨overlap⟩"`. The gate reads the value, not the text."""
    node = _slice(1, {"overlap": "1"})
    analysis = _walked(node, dims=[{"overlap": Dim.symbol("overlap", 1)}])
    assert gate._windows(analysis)[0].overlap is True


def test_an_environment_dim_named_start_or_overlap_is_not_the_slices_statement():
    """`node_dims` carries the whole scope's binding: a model-level dim named
    `start` or `overlap` states nothing for a slice that declares neither."""
    node = _slice(1, {})
    analysis = _walked(node, dims=[{
        "start": Dim.symbol("start", 0),
        "overlap": Dim.symbol("overlap", 1)}])
    window = gate._windows(analysis)[0]
    assert window.start is None
    assert window.overlap is False


def test_a_declared_start_is_the_slices_statement():
    node = _slice(1, {"start": "64"})
    analysis = _walked(node, dims=[{"start": Dim.symbol("start", 64)}])
    assert value_of(gate._windows(analysis)[0].start) == 64


# -- S2a: at most one sibling may leave `start` implicit ----------------------

def test_two_implicit_siblings_are_the_same_window_stated_twice():
    warnings = gate._omission_warnings([
        _window("a.q", None, 128), _window("a.gate", None, 128)])
    assert [f.kind for f in warnings] == [gate.OMITTED]
    assert "q=[0, 128)" in warnings[0].detail
    assert "gate=[0, 128)" in warnings[0].detail


def test_an_implicit_sibling_beside_an_explicit_zero_is_the_repeat():
    assert [f.kind for f in gate._omission_warnings([
        _window("a.q", None, 128), _window("a.gate", 0, 128)])] == [
        gate.OMITTED]


def test_one_implicit_sibling_beside_a_nonzero_offset_is_how_a_pair_is_written():
    assert gate._omission_warnings([
        _window("a.q", None, 128), _window("a.gate", 128, 128)]) == []


def test_an_intentional_overlap_is_stated_and_not_reported():
    assert gate._omission_warnings([
        _window("a.q", None, 128, overlap=True),
        _window("a.gate", 0, 128, overlap=True)]) == []


# -- S2b: declared windows do not overlap -------------------------------------

def test_overlapping_declared_windows_are_refused():
    errors = gate._overlap_errors([
        _window("a.q", 0, 128), _window("a.gate", 64, 128)])
    assert [f.kind for f in errors] == [gate.OVERLAP]
    assert "gate takes [64, 192)" in errors[0].detail


def test_disjoint_windows_and_a_stated_overlap_pass():
    assert gate._overlap_errors([
        _window("a.q", 0, 128), _window("a.gate", 128, 128)]) == []
    assert gate._overlap_errors([
        _window("a.q", 0, 128, overlap=True),
        _window("a.gate", 64, 128, overlap=True)]) == []


# -- S2c: a segmented axis is cut at its segment boundaries -------------------

def test_a_window_across_a_segment_boundary_is_refused():
    errors = gate._segment_errors([_window("a.up", 32, 128)], _segmented())
    assert [f.kind for f in errors] == [gate.SEGMENT]
    assert "segments" in errors[0].detail


def test_aligned_windows_that_together_cover_the_segments_pass():
    assert gate._segment_errors([
        _window("a.gate", 0, 64), _window("a.up", 64, 64)], _segmented()) == []


def test_aligned_windows_that_leave_a_segment_unread_are_refused():
    errors = gate._segment_errors(
        [_window("a.gate", 0, 64), _window("a.up", 64, 64)],
        Segmented(segments=(
            (0, 64, Replicated(scope=frozenset({0}))),
            (64, 64, Replicated(scope=frozenset({0}))),
            (128, 64, Replicated(scope=frozenset({0}))),
        )))
    assert [f.kind for f in errors] == [gate.SEGMENT]
    assert "cover only" in errors[0].detail


# -- the walked graph ---------------------------------------------------------

def test_qwen_qsa_states_every_sibling_offset(analysis):
    errors, warnings = gate.run_slice_offset_check(analysis)
    assert errors == []
    assert [f.node for f in warnings
            if "qsa" in (f.node or "")] == []


def test_qsa_queries_and_gates_read_disjoint_halves(analysis):
    """The five groups, resolved: each pair tiles the axis it cuts."""
    shapes = analysis.shapes.values
    pairs = {
        ("q_slice", "gate_slice"): "2 * d_head",
        ("q_pe_slice", "q_nope_slice"): "d_head",
        ("k_pe_slice", "k_nope_slice"): "d_head",
        ("index_q_pe", "index_q_nope"): "d_indexer_head",
    }
    for (first, second), what in pairs.items():
        left = next(n for n in analysis.program.nodes()
                    if (n.name or "").split(".")[-1] == first
                    and "qsa_attention" in n.display_path)
        right = next(n for n in analysis.program.nodes()
                     if (n.name or "").split(".")[-1] == second
                     and "qsa_attention" in n.display_path)
        assert left.inputs_obj[0].src is right.inputs_obj[0].src, what
        assert shapes[left.uid].out[-1] is not None
        assert (int(shapes[left.uid].ins[0][-1])
                == int(shapes[right.uid].ins[0][-1])), what


def test_a_legacy_packed_expert_still_warns_and_does_not_gate(analysis):
    """`fused_gated_experts`' gate/up slices predate the declaration: the
    omission is reported where a gate would break the models that use it,
    and the sweep that adds the offsets is what turns it into one."""
    errors, warnings = gate.run_slice_offset_check(analysis)
    assert errors == []
    legacy = [f for f in warnings if "fused_gated_experts" in (f.node or "")]
    assert legacy and all(f.kind == gate.OMITTED for f in legacy)
