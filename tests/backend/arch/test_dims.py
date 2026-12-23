"""Registry gates for `backend/arch/dims.yaml`, `_LEADING_DIM_ORDER`, and
`OpSignature` axis declarations."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch import dims
from backend.arch.ops_base import _LEADING_DIM_ORDER
from backend.inference import op_signatures


def _iter_packed_axes(entry):
    """Yield every `PackedAxis` at `entry` or nested inside tuples/PackedAxis."""
    if isinstance(entry, op_signatures.PackedAxis):
        yield entry
        for sub in entry.dims:
            yield from _iter_packed_axes(sub)
    elif isinstance(entry, tuple):
        for sub in entry:
            yield from _iter_packed_axes(sub)


def test_dims_aliases_loaded_and_spec_get_uses_them():
    assert dims.symbol_aliases("d_rope") == ("d_qk_rope",)
    assert dims.symbol_aliases("s_conv_kernel") == ("s_ssm_conv_kernel",)
    assert dims.symbol_aliases("d_model") == ()
    assert dims.symbol_aliases("__nonexistent_dim__") == ()

    assert op_signatures.spec_get({"d_qk_rope": 64}, "d_rope") == 64
    assert op_signatures.spec_get({"d_rope": 32, "d_qk_rope": 64}, "d_rope") == 32
    assert op_signatures.spec_get({"s_ssm_conv_kernel": 4}, "s_conv_kernel") == 4
    assert op_signatures.spec_get({}, "d_rope") is None


def test_dims_validate_aliases_rejects_unknown_kind_mismatch_and_cycles():
    # Self-loop rejected by DimSymbol.__post_init__
    with pytest.raises(ValueError, match="cannot list itself"):
        dims.DimSymbol(
            name="a", kind="whole", meaning="test", group="test",
            aliases=("a",),
        )

    # Unknown alias rejected by _validate_aliases
    sym_unknown = dims.DimSymbol(
        name="a", kind="whole", meaning="test", group="test",
        aliases=("missing_sym",),
    )
    with pytest.raises(ValueError, match="aliases unknown symbol"):
        dims._validate_aliases({"a": sym_unknown})

    # Cross-kind alias rejected by _validate_aliases
    sym_a = dims.DimSymbol(
        name="a", kind="whole", meaning="test", group="test",
        aliases=("b",),
    )
    sym_b = dims.DimSymbol(
        name="b", kind="batch", meaning="test", group="test",
        shardable_by=("attn_data",),
    )
    with pytest.raises(ValueError, match="mismatched kind"):
        dims._validate_aliases({"a": sym_a, "b": sym_b})

    # Multi-node cycle rejected by _validate_aliases
    cyc_a = dims.DimSymbol(
        name="a", kind="whole", meaning="test", group="test",
        aliases=("b",),
    )
    cyc_b = dims.DimSymbol(
        name="b", kind="whole", meaning="test", group="test",
        aliases=("a",),
    )
    with pytest.raises(ValueError, match="alias cycle"):
        dims._validate_aliases({"a": cyc_a, "b": cyc_b})


def test_local_symbols_reject_aliases_without_poisoning(monkeypatch):
    """Spec-local `dim_symbols:` cannot declare `aliases`, bad entries never
    install or poison `dims.get()`, and `_load()` stays O(1) on the base table."""
    base_row = {
        "kind": "whole",
        "group": "per_arch_one_offs",
        "meaning": "Probe local symbol.",
    }
    for aliases_val in (["d_rope"], ["does_not_exist"], []):
        with pytest.raises(ValueError, match=r"remove \['aliases'\].*reuse the globally registered symbol"):
            dims.local_symbols({"d_probe_local": {**base_row, "aliases": aliases_val}})

    with (
        pytest.raises(ValueError, match=r"remove \['aliases'\]"),
        dims.local_symbols_context(
            {"d_probe_local": {**base_row, "aliases": ["does_not_exist"]}},
            owner="probe_owner",
        ),
    ):
        pass
    assert "d_probe_local" not in dims.symbols()
    assert dims.get("d_model") is not None
    assert dims.get("d_model").name == "d_model"

    # Warm cache, then assert `_load()` does not re-run `_validate_aliases` on hot reads.
    first = dims.symbols()
    calls = []
    monkeypatch.setattr(dims, "_validate_aliases", lambda *a, **kw: calls.append((a, kw)))
    assert dims.symbols() is first
    assert dims.get("d_model").name == "d_model"
    assert dims.symbol_aliases("d_rope") == ("d_qk_rope",)
    assert calls == []


def test_validate_fragment_validates_aliases_against_base_and_known():
    whole_row = {
        "kind": "whole",
        "group": "per_arch_one_offs",
        "meaning": "Probe fragment symbol.",
    }
    batch_row = {
        "kind": "batch",
        "shardable_by": ["attn_data"],
        "group": "per_arch_one_offs",
        "meaning": "Probe batch fragment symbol.",
    }

    # Unknown alias rejected
    with pytest.raises(ValueError, match="aliases unknown symbol"):
        dims.validate_fragment({"d_probe_bad": {**whole_row, "aliases": ["does_not_exist"]}})

    # Self-alias rejected
    with pytest.raises(ValueError, match="cannot list itself"):
        dims.validate_fragment({"d_probe_self": {**whole_row, "aliases": ["d_probe_self"]}})

    # Cross-kind alias against base registry rejected (`B` has kind='batch')
    with pytest.raises(ValueError, match="mismatched kind"):
        dims.validate_fragment({"d_probe_cross": {**whole_row, "aliases": ["B"]}})

    # Cross-kind alias within fragment rejected
    with pytest.raises(ValueError, match="mismatched kind"):
        dims.validate_fragment({
            "d_probe_w": {**whole_row, "aliases": ["d_probe_b"]},
            "d_probe_b": batch_row,
        })

    # Alias cycle within fragment rejected
    with pytest.raises(ValueError, match="alias cycle"):
        dims.validate_fragment({
            "d_cyc_a": {**whole_row, "aliases": ["d_cyc_b"]},
            "d_cyc_b": {**whole_row, "aliases": ["d_cyc_a"]},
        })

    # Explicit `known` restricts which base symbols may be aliased
    with pytest.raises(ValueError, match="aliases unknown symbol"):
        dims.validate_fragment(
            {"d_probe_known": {**whole_row, "aliases": ["d_model"]}},
            known={"d_rope"},
        )
    dims.validate_fragment(
        {"d_probe_known": {**whole_row, "aliases": ["d_rope"]}},
        known={"d_rope"},
    )

    # Valid same-kind alias against base registry succeeds
    dims.validate_fragment({"d_probe_ok": {**whole_row, "aliases": ["d_rope"]}})

    # `overlay_pending` rejects bad aliases cleanly without poisoning `dims.get`
    assert dims._PENDING == {}
    with pytest.raises(ValueError, match="aliases unknown symbol"):
        dims.overlay_pending({"d_probe_bad": {**whole_row, "aliases": ["does_not_exist"]}})
    assert dims._PENDING == {}
    assert "d_probe_bad" not in dims.symbols()
    assert dims.get("d_model").name == "d_model"


def test_leading_dim_order_tracks_dims_registry():
    """Every step-token axis must lead printed formulas, every leading dim
    must be a registered dims.yaml base symbol, and none may repeat."""
    registered = set(dims.base_symbols())
    leading = set(_LEADING_DIM_ORDER)
    assert len(leading) == len(_LEADING_DIM_ORDER)
    assert dims.step_token_axes() <= leading <= registered


def test_all_op_signature_axes_registered_in_dims():
    """Every axis named by any registered OpSignature (layouts, output_axes,
    structural_axes, variant_dims, and recursively inside any PackedAxis) must
    be registered in dims.base_symbols(), except exact bidirectional scoped
    exemptions."""
    registered = set(dims.base_symbols())
    expected_layout_exceptions = frozenset({op_signatures.PAGE_AXIS, "s_slots"})
    expected_unregistered_structural = {
        "fused_qk_mrope": frozenset({
            "mrope_interleaved",
            "mrope_section_h",
            "mrope_section_t",
            "mrope_section_w",
        }),
        "mamba2_scan": frozenset({"ssm_chunk_size"}),
    }
    expected_unregistered_variant = {
        "all_reduce": frozenset({op_signatures.COMM_DOMAIN_AXIS}),
        "all_gather": frozenset({op_signatures.COMM_DOMAIN_AXIS}),
        "reduce_scatter": frozenset({op_signatures.COMM_DOMAIN_AXIS}),
        "all_to_all": frozenset({op_signatures.COMM_DOMAIN_AXIS}),
        "routed_all_to_all": frozenset({op_signatures.COMM_DOMAIN_AXIS}),
        "send_recv": frozenset({op_signatures.COMM_DOMAIN_AXIS}),
        "fused_qk_norm_partial_rope": frozenset({
            op_signatures.PAGE_AXIS,
            "n_index_heads",
        }),
    }

    unregistered_layout_axes: set[str] = set()
    layout_scope_violations: list[tuple[str, str, str, str]] = []
    packed_missing: dict[str, list[str]] = {}
    packed_seen = 0
    unregistered_output: dict[str, list[str]] = {}
    unregistered_structural: dict[str, frozenset[str]] = {}
    unregistered_variant: dict[str, frozenset[str]] = {}

    for sig in op_signatures.all_signatures():
        layouts = [
            *sig.inputs,
            *sig.variant_inputs,
            *(lay for _pos, lay in sig.engine_inputs),
            *(lay for _pos, lay in sig.variant_engine_inputs),
            *(lay for _pos, lay in sig.engine_outputs),
        ]
        has_slot_mapping = any(
            inp.name == "slot_mapping"
            and inp.role == "metadata"
            and "s_slots" in inp.axis_names()
            for inp in sig.inputs
        )
        for lay in layouts:
            for axis in lay.axis_names():
                if axis in registered:
                    continue
                unregistered_layout_axes.add(axis)
                if axis == op_signatures.PAGE_AXIS:
                    if not (lay.role == "kv" and sig.reads_paged_cache):
                        layout_scope_violations.append(
                            (sig.name, lay.name, lay.role, axis)
                        )
                elif axis == "s_slots":
                    if not (
                        sig.reads_paged_cache
                        and has_slot_mapping
                        and lay.role in {"activation", "metadata"}
                    ):
                        layout_scope_violations.append(
                            (sig.name, lay.name, lay.role, axis)
                        )
                else:
                    layout_scope_violations.append(
                        (sig.name, lay.name, lay.role, axis)
                    )
            for ax in lay.axes:
                for packed in _iter_packed_axes(ax):
                    packed_seen += 1
                    bad = sorted(
                        set(op_signatures._named_axes(packed)) - registered
                    )
                    if bad:
                        packed_missing[sig.name] = sorted(
                            set(packed_missing.get(sig.name, ())) | set(bad)
                        )

        bad_out = sorted(set(sig.output_axes) - registered)
        if bad_out:
            unregistered_output[sig.name] = bad_out

        bad_struct = frozenset(set(sig.structural_axes) - registered)
        if bad_struct:
            unregistered_structural[sig.name] = bad_struct

        bad_variant = frozenset(set(sig.variant_dims) - registered)
        if bad_variant:
            unregistered_variant[sig.name] = bad_variant

    assert unregistered_layout_axes == expected_layout_exceptions, (
        f"Unregistered layout axes drifted: actual={sorted(unregistered_layout_axes)} "
        f"vs expected={sorted(expected_layout_exceptions)}"
    )
    assert layout_scope_violations == [], (
        f"Unregistered layout axes appeared outside allowed scope: {layout_scope_violations}"
    )
    assert packed_seen > 0
    assert packed_missing == {}, (
        f"PackedAxis dims not registered in dims.base_symbols(): {packed_missing}"
    )
    assert unregistered_output == {}, (
        f"OpSignature output_axes not registered in dims.base_symbols(): {unregistered_output}"
    )
    assert unregistered_structural == expected_unregistered_structural, (
        f"Unregistered structural_axes drifted: {unregistered_structural}"
    )
    assert unregistered_variant == expected_unregistered_variant, (
        f"Unregistered variant_dims drifted: {unregistered_variant}"
    )


def test_packed_axis_invariants():
    pa = op_signatures.PackedAxis(("B", "s_query"))
    assert len(pa) == 2
    assert tuple(pa) == ("B", "s_query")
    assert pa != ("B", "s_query")
    assert hash(pa) == hash(op_signatures.PackedAxis(("B", "s_query")))

    pa_int = op_signatures.PackedAxis((2, "d_ffn"))
    assert tuple(pa_int) == (2, "d_ffn")

    nested = op_signatures.PackedAxis(("B", op_signatures.PackedAxis(("s_query", 2))))
    assert len(nested) == 2
    assert len(list(_iter_packed_axes(("+", nested, "d_model")))) == 2

    invalid_inputs = [
        "s_query",
        "AB",
        (),
        ("B",),
        ["B", "s_query"],
        {"B", "s_query"},
        ("+", "B", "s_query"),
        ("B", "+"),
        ("B", ("+", "s_query", "s_kv")),
        ("B", ("s_query", 2)),
        ("", "d_model"),
        ("   ", "d_model"),
        (0, "d_model"),
        (-2, "d_model"),
        (True, "d_model"),
        (False, "d_model"),
        (None, "d_model"),
        (1.5, "d_model"),
    ]
    for bad in invalid_inputs:
        with pytest.raises(ValueError):
            op_signatures.PackedAxis(bad)


def test_packed_axis_layout_interactions():
    pa = op_signatures.PackedAxis(("B", "s_query"))
    pa_int = op_signatures.PackedAxis((2, "d_model"))
    nested = op_signatures.PackedAxis(("B", op_signatures.PackedAxis(("s_query", 2))))
    dims_map = {"B": 4, "s_query": 16, "d_model": 128}

    assert op_signatures._extent(pa, dims_map) == 64
    assert op_signatures._extent(pa_int, dims_map) == 256
    assert op_signatures._extent(nested, dims_map) == 128

    assert op_signatures._named_axes(pa) == ("B", "s_query")
    assert op_signatures._named_axes(pa_int) == ("d_model",)
    assert op_signatures._named_axes(nested) == ("B", "s_query")

    assert op_signatures._dim_atoms(pa) == ("B", "s_query")
    assert op_signatures._dim_atoms(pa_int) == (2, "d_model")
    assert op_signatures._dim_atoms(nested) == ("B", "s_query", 2)
    # Contrast: concat sum is not a pack
    assert op_signatures._dim_atoms(("+", "B", "s_query")) is None

    lay_flat = op_signatures.TensorLayout("x", (pa, "d_model"))
    lay_nested = op_signatures.TensorLayout("x", (nested, "d_model"))
    lay_unpacked = op_signatures.TensorLayout("x", ("B", "s_query", "d_model"))
    lay_nested_unpacked = op_signatures.TensorLayout("x", ("B", "s_query", 2, "d_model"))
    lay_permuted = op_signatures.TensorLayout("x", ("s_query", "d_model", "B"))

    assert lay_flat.extents(dims_map) == (64, 128)
    assert lay_nested.extents(dims_map) == (128, 128)
    assert lay_nested.axis_names() == ("B", "s_query", "d_model")

    # `bind_layout`: flat, nested, and alias-assisted disambiguation
    bound: dict[str, int] = {"B": 4}
    assert op_signatures.bind_layout(lay_flat, (64, 128), bound)
    assert bound == {"B": 4, "s_query": 16, "d_model": 128}

    bound_nested: dict[str, int] = {"B": 4}
    assert op_signatures.bind_layout(lay_nested, (128, 128), bound_nested)
    assert bound_nested == {"B": 4, "s_query": 16, "d_model": 128}

    lay_rope = op_signatures.TensorLayout("k", (op_signatures.PackedAxis(("n_heads", "d_rope")),))
    bound_rope: dict[str, int] = {}
    assert op_signatures.bind_layout(lay_rope, (512,), bound_rope, spec={"d_qk_rope": 64})
    assert bound_rope == {"n_heads": 8, "d_rope": 64}

    # `unpacked_shape` / `packed_shape` / `layout_conversion`
    assert op_signatures.unpacked_shape(lay_flat.axes, (64, 128), {"B": 4}) == (4, 16, 128)
    assert op_signatures.packed_shape(lay_flat.axes, (4, 16, 128)) == (64, 128)
    assert op_signatures.unpacked_shape(lay_nested.axes, (128, 128), {"B": 4}) == (4, 16, 2, 128)
    assert op_signatures.packed_shape(lay_nested.axes, (4, 16, 2, 128)) == (128, 128)

    assert op_signatures.layout_conversion(lay_unpacked, lay_flat) == (0, 1, 2)
    assert op_signatures.layout_conversion(lay_nested_unpacked, lay_nested) == (0, 1, 2, 3)
    assert op_signatures.layout_conversion(lay_permuted, lay_flat) == (2, 0, 1)

    # `_factor_run` and `OpSignature.token_runs`
    assert op_signatures._factor_run(pa, {"B", "s_query"}) == ("B", "s_query")
    assert op_signatures._factor_run(nested, {"B", "s_query"}) == ("B", "s_query")
    assert op_signatures._factor_run(("+", "B", "s_query"), {"B", "s_query"}) == ()
    probe_sig = op_signatures.OpSignature(name="probe_packed", inputs=(lay_nested,))
    assert probe_sig.token_runs(factors=("B", "s_query")) == (("B", "s_query"),)
