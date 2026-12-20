"""Focused unit tests for `OpSpec`'s five composed sub-contracts.

Pillar 2 decomposes 46 flat fields off `OpSpec` into five frozen,
self-validating sub-contracts owned by `backend.arch.op_contract`:
  * `EdgeContract` (`OpSpec.edge`, `CustomOpSpec.edge`, `BlockGraph.edge`)
  * `ShapeContract` (`OpSpec.shape`)
  * `StorageContract` (`OpSpec.storage`)
  * `LayoutContract` (`OpSpec.layout`)
  * `CacheContract` (`OpSpec.cache`)
"""
from __future__ import annotations

import copy
import dataclasses

import pytest

from backend.arch.op_contract import (
    AxisUseDecl,
    CacheContract,
    EdgeContract,
    LayoutContract,
    Lookup,
    ShapeContract,
    ShapeKind,
    StorageContract,
    TensorDecl,
)
from backend.arch.ops import OP_REGISTRY, OpSpec
from backend.arch.ops_base import PRICE_LAMBDA_FIELDS
from backend.arch.schema.custom_ops import CustomOpSpec
from backend.arch.schema.graph import BlockGraph, GraphNode


def _zero(_dims):
    return 0


def test_opspec_dataclass_fields_hold_subcontracts_without_flat_duplicates() -> None:
    top_level = {f.name for f in dataclasses.fields(OpSpec)}
    subcontracts = {
        "edge": EdgeContract,
        "shape": ShapeContract,
        "storage": StorageContract,
        "layout": LayoutContract,
        "cache": CacheContract,
    }
    assert set(subcontracts).issubset(top_level)

    moved_fields: set[str] = set()
    for cname, ctype in subcontracts.items():
        cfields = {f.name for f in dataclasses.fields(ctype)}
        assert moved_fields.isdisjoint(cfields), f"overlapping field in {cname}"
        assert top_level.isdisjoint(cfields), f"flat duplicate in OpSpec for {cname}"
        moved_fields |= cfields

    assert len(moved_fields) == 46
    # Every moved field remains readable via OpSpec forwarding descriptors.
    linear = OP_REGISTRY["linear"]
    for fname in moved_fields:
        assert hasattr(linear, fname)


def test_composed_and_flat_construction_produce_identical_opspec() -> None:
    def kv_fn(d):
        return d["s_kv"]
    composed = OpSpec(
        "probe_composed",
        _zero,
        _zero,
        edge=EdgeContract(
            input_kinds=("activation", "cache"),
            input_usages=("value", "value"),
            input_roles=("q", "k"),
            preserving_sources=(1,),
            output_kind="activation",
            secondary_outputs={"aux": ("B", "s_ctx")},
            secondary_output_kinds={"aux": "mask"},
        ),
        shape=ShapeContract(
            shape_in=(("B", "s_ctx", "d_model"), ("B", "s_kv", "d_model")),
            shape_out=("B", "s_ctx", "d_model"),
            shape_kind=ShapeKind.EXPLICIT,
            input_rank_is_exact=True,
        ),
        storage=StorageContract(
            weight_shape=("d_model", "d_model"),
            tensors=(TensorDecl(".weight", ("d_model", "d_model")),),
        ),
        layout=LayoutContract(
            couples_on=("s_kv",),
            tp_axis_placement=True,
        ),
        cache=CacheContract(
            kv_positions_per_query_fn=kv_fn,
            kv_block_anchor=False,
        ),
        formula="probe",
    )
    flat = OpSpec(
        "probe_composed",
        _zero,
        _zero,
        input_kinds=("activation", "cache"),
        input_usages=("value", "value"),
        input_roles=("q", "k"),
        preserving_sources=(1,),
        output_kind="activation",
        secondary_outputs={"aux": ("B", "s_ctx")},
        secondary_output_kinds={"aux": "mask"},
        shape_in=(("B", "s_ctx", "d_model"), ("B", "s_kv", "d_model")),
        shape_out=("B", "s_ctx", "d_model"),
        shape_kind="explicit",
        input_rank_is_exact=True,
        weight_shape=("d_model", "d_model"),
        tensors=(TensorDecl(".weight", ("d_model", "d_model")),),
        couples_on=("s_kv",),
        tp_axis_placement=True,
        kv_positions_per_query_fn=kv_fn,
        kv_block_anchor=False,
        formula="probe",
    )
    assert composed == flat
    assert composed.input_roles == ("q", "k")
    assert composed.shape_kind is ShapeKind.EXPLICIT
    assert composed.has_weight()
    assert composed.cache.has_cardinality_law()
    assert not composed.cache.is_stream_boundary()
    assert not composed.cache.has_step_pairs()


def test_mixed_disjoint_subcontract_and_flat_construction() -> None:
    op = OpSpec(
        "probe_mixed",
        _zero,
        _zero,
        edge=EdgeContract(input_kinds=("tokens",), output_kind="activation"),
        shape_in=("B", "s_ctx"),
        shape_kind=ShapeKind.PRESERVE,
        is_buffer=True,
        weight_shape=("n_vocab", "d_model"),
    )
    assert op.edge.input_kinds == ("tokens",)
    assert op.shape.shape_kind is ShapeKind.PRESERVE
    assert op.storage.is_buffer is True
    assert op.storage.weight_shape == ("n_vocab", "d_model")


def test_init_rejects_contradictory_wrong_type_or_unknown_kwargs() -> None:
    with pytest.raises(TypeError, match="cannot pass both 'edge'"):
        OpSpec(
            "bad_both",
            _zero,
            _zero,
            edge=EdgeContract(),
            output_kind="tokens",
        )
    with pytest.raises(TypeError, match="'shape' must be a ShapeContract"):
        OpSpec("bad_type", _zero, _zero, shape={"shape_kind": "preserve"})
    with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
        OpSpec("bad_kw", _zero, _zero, bogus=1)


def test_forwarding_descriptors_and_subcontracts_are_frozen() -> None:
    op = OP_REGISTRY["hc_split_sinkhorn"]
    for attr in (
        "output_kind",
        "shape_kind",
        "weight_shape",
        "couples_on",
        "kv_block_anchor",
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(op, attr, None)
        with pytest.raises(dataclasses.FrozenInstanceError):
            delattr(op, attr)

    with pytest.raises(dataclasses.FrozenInstanceError):
        op.edge = EdgeContract()
    with pytest.raises(dataclasses.FrozenInstanceError):
        op.edge.output_kind = "cache"
    with pytest.raises(TypeError):
        op.edge.secondary_outputs["x"] = ("B",)
    with pytest.raises(TypeError):
        op.edge.secondary_output_kinds["x"] = "activation"
    with pytest.raises(TypeError):
        op.layout.axis_use["s_ctx"] = AxisUseDecl(category="separable")

    cloned = copy.deepcopy(op)
    assert cloned == op
    with pytest.raises(TypeError):
        cloned.edge.secondary_outputs["x"] = ("B",)


def test_opspec_replace_supports_subcontracts_flat_fields_and_revalidation() -> None:
    base = OP_REGISTRY["linear"]
    via_flat = base.replace(name="linear_copy", tp_axis_placement=False)
    via_sub = base.replace(
        name="linear_copy",
        layout=dataclasses.replace(base.layout, tp_axis_placement=False),
    )
    via_dc = dataclasses.replace(
        base,
        name="linear_copy",
        layout=dataclasses.replace(base.layout, tp_axis_placement=False),
    )
    assert via_flat == via_sub == via_dc
    assert via_flat.tp_axis_placement is False
    assert base.tp_axis_placement is True

    with pytest.raises(TypeError, match="cannot pass both 'layout'"):
        base.replace(layout=base.layout, tp_axis_placement=False)
    with pytest.raises(TypeError, match="unexpected keyword argument 'nope'"):
        base.replace(nope=1)
    with pytest.raises(ValueError, match="is_comm_op"):
        base.replace(is_comm_op=True)
    with pytest.raises(ValueError, match="disagrees with tensors"):
        base.replace(weight_shape=("d_model",))


def test_subcontract_standalone_invariants_and_queries() -> None:
    # EdgeContract
    edge = EdgeContract(
        input_kinds=("tokens",),
        input_usages=("value",),
        input_roles=("tokens",),
        secondary_outputs={"post": ("B",)},
        secondary_output_kinds={"post": "mask"},
    )
    assert edge.completed_output_kind() == "activation"
    completed = edge.with_completed_output_kind()
    assert completed.output_kind == "activation"
    assert completed.with_completed_output_kind() is completed
    assert edge.secondary_output_kind("post") == "mask"
    assert edge.secondary_output_kind("missing") is None

    # ShapeContract
    with pytest.raises(ValueError, match="unknown shape_kind"):
        ShapeContract(shape_kind="not_a_kind")
    with pytest.raises(ValueError, match="dim_map_exceeds_templates"):
        ShapeContract(shape_kind=ShapeKind.EXPLICIT, dim_map_exceeds_templates=True)
    multi = ShapeContract(
        shape_in=(("B", "s_ctx", "d"), ("B", "s_ctx", "d")),
        alt_shape_in=((("B", "h", "s_ctx", "d"), ("B", "h", "s_ctx", "d"), ("B", "h", "s_ctx", "k")),),
        shape_out=("B", "s_ctx", "d"),
        shape_kind=ShapeKind.EXPLICIT,
    )
    assert multi.arity() == 2
    assert multi.declared_arity() == 3
    assert multi.has_derivable_dim_map() is True

    # StorageContract
    storage = StorageContract(
        weight_shape=("out", "in"),
        weight_tensor_suffix="",
        tensors=(
            TensorDecl("", ("out", "in")),
            TensorDecl(".bias", ("out",), when="bias"),
        ),
    )
    assert storage.has_weight()
    assert storage.is_bare_parameter()
    assert storage.bias_decl() == TensorDecl(".bias", ("out",), when="bias")
    assert storage.is_tensor_source(arity=0)
    assert storage.is_identity_source(arity=0)
    assert not storage.is_identity_source(arity=1)
    with pytest.raises(ValueError, match="lookup ids port"):
        StorageContract(
            weight_shape=("n_vocab", "d_model"),
            lookup=Lookup(ids=1),
        ).validate(name="bad_lookup", arity=1)

    # LayoutContract
    with pytest.raises(ValueError, match="reduction"):
        LayoutContract(is_comm_op=True, reduction=None)
    with pytest.raises(ValueError, match="declare `layout_family` too"):
        LayoutContract(axis_use={"s_ctx": AxisUseDecl(category="recurrent")})
    with pytest.raises(ValueError, match="has no layout law"):
        LayoutContract(layout_family="unknown_family")

    linear_layout = LayoutContract(layout_family="linear", couples_on=("in",))
    linear_layout.validate(
        name="my_lin",
        weight_shape=("out", "in"),
        out_key="out",
        operand_shapes=(("B", "s_ctx", "in"),),
    )
    assert linear_layout.linear_labels(("out", "in")) == ("out", "in")
    assert linear_layout.layout_axis_use(("out", "in")) == {
        "in": AxisUseDecl(category="contract", param="sum"),
    }

    # CacheContract & price lambda discovery
    cache = CacheContract(
        kv_positions_per_query_fn=lambda d: d["s_kv"],
        kv_pairs_per_step_fn=lambda d: d["s_pairs"],
        kv_stream_marker=True,
    )
    assert cache.has_cardinality_law()
    assert cache.is_stream_boundary()
    assert cache.has_step_pairs()
    assert "kv_positions_per_query_fn" in PRICE_LAMBDA_FIELDS
    assert "cost_pairs_fn" in PRICE_LAMBDA_FIELDS
    assert OP_REGISTRY["swa_attention_score"].reads_mask() is True


def test_custom_op_and_block_graph_expose_edge_without_polluting_schema() -> None:
    custom = CustomOpSpec(
        signature={"x": ["B", "s_ctx", "d_model"], "idx": ["B", "s_ctx"]},
        couples_on=[],
        shape_kind="preserve",
        description="test custom op",
        input_kinds=["activation", "mask"],
        input_roles=[None, "select"],
        preserving_sources=[0],
        preserves_input_kind=True,
    )
    assert isinstance(custom.edge, EdgeContract)
    assert custom.edge.preserved_input_position() == 0
    assert custom.edge.is_preserving_view_source(0) is True
    assert "edge" not in CustomOpSpec.model_fields
    assert "edge" not in custom.model_dump(mode="python")

    bg = BlockGraph(
        inputs=["ids"],
        input_kinds=["tokens"],
        graph={"out": GraphNode(op="identity", inputs=["ids"])},
        outputs=["out"],
        secondary_outputs={"post": "out"},
        secondary_output_kinds={"post": "tokens"},
    )
    assert isinstance(bg.edge, EdgeContract)
    assert bg.edge.input_kinds == ("tokens",)
    assert bg.edge.secondary_output_kind("post") == "tokens"
    assert bg.edge.is_preserving_view_source(0) is False
    assert "edge" not in BlockGraph.model_fields
    assert "edge" not in bg.model_dump(mode="python")
