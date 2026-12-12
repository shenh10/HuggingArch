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
        shardable_by=("dp",),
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


def test_leading_dim_order_tracks_dims_registry():
    """Every step-token axis must lead printed formulas, and every leading dim
    must be a registered dims.yaml symbol."""
    registered = set(dims.symbols())
    leading = set(_LEADING_DIM_ORDER)
    assert dims.step_token_axes() <= leading <= registered


def test_all_op_signature_axes_registered_in_dims():
    """Every axis named by any registered OpSignature (including inside
    PackedAxis) must be registered in dims.yaml, except the two declared
    runtime/view_split-local layout axes (`kv_block_size`, `s_slots`)."""
    registered = set(dims.symbols())
    runtime_or_local = frozenset({"kv_block_size", "s_slots"})
    allowed = registered | runtime_or_local
    missing = {}
    packed_missing = {}
    for sig in op_signatures.all_signatures():
        layouts = [
            *sig.inputs,
            *sig.variant_inputs,
            *(lay for _pos, lay in sig.engine_inputs),
            *(lay for _pos, lay in sig.variant_engine_inputs),
            *(lay for _pos, lay in sig.engine_outputs),
        ]
        layout_axes = {
            axis for lay in layouts for axis in lay.axis_names()
        }
        unknown = sorted(layout_axes - allowed)
        if unknown:
            missing[sig.name] = unknown
        for lay in layouts:
            for ax in lay.axes:
                if isinstance(ax, op_signatures.PackedAxis):
                    bad = sorted(
                        set(op_signatures._named_axes(ax)) - registered
                    )
                    if bad:
                        packed_missing[sig.name] = bad
    assert missing == {}, f"OpSignature axes not registered in dims.yaml: {missing}"
    assert packed_missing == {}, (
        f"PackedAxis dims not registered in dims.yaml: {packed_missing}"
    )
