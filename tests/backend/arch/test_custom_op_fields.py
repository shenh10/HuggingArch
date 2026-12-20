"""What a spec-scoped custom op may declare, and what it may not.

`CustomOpSpec` holds the inputs `build_custom_op_spec()` needs to CONSTRUCT an
`OpSpec` — the signature (arity + operand shapes), the shape kind, the cost
expressions, and the weight geometry. Everything else about an op is the
registration flow's to give, so this locks both halves: the declarations that
must compile into a real OpSpec, and the rejections that send an author to
`ops.py` instead of letting a behavior go silently undeclared.
"""
import re

import pytest

from backend.arch.schema import CustomOpSpec
from backend.arch.axis_propagation import compute_shape_out
from backend.arch.ops import OpSpec, build_custom_op_spec


def _cop(**kw):
    """A minimally-complete custom op."""
    base = dict(signature={"x": ["B", "s_ctx", "d_model"]},
                couples_on=[], shape_kind="preserve",
                description="test-only novel primitive")
    base.update(kw)
    return CustomOpSpec(**base)


def test_signature_becomes_the_ops_positional_shape_in():
    op = build_custom_op_spec("custom_mixer", _cop())
    assert isinstance(op, OpSpec)
    # One operand: the flat shape, as registered primitives declare it.
    assert op.shape_in == ("B", "s_ctx", "d_model")
    assert op.shape_kind == "preserve"


def test_multi_operand_signature_nests_in_call_order():
    cop = _cop(
        signature={"q": ["B", "N", "Sq", "D"], "kt": ["B", "N", "D", "Lq"]},
        shape_kind="contract",
    )
    op = build_custom_op_spec("custom_score", cop)
    assert op.shape_in == (("B", "N", "Sq", "D"), ("B", "N", "D", "Lq"))
    assert cop.arity() == 2


def test_coupling_label_not_present_in_signature_is_rejected():
    with pytest.raises(ValueError, match="not present in signature"):
        _cop(signature={"q": ["B", "S", "D"], "k": ["B", "S", "D"]},
             couples_on=["missing"])


def test_flops_params_compile_from_strings():
    # A weight-bearing axis rewrite is a linear map over the operand's last
    # axis (the default `(out, in)` geometry), so the fixture says it couples.
    cop = _cop(flops="2*B*s_ctx*In*Out + B*s_ctx*Out", params="In*Out",
               shape_kind="axis_replace", out_key="Out", couples_on=["d_model"])
    op = build_custom_op_spec("custom_lin", cop)
    assert int(op.flops_fn({"B": 1, "s_ctx": 8, "In": 2, "Out": 3})) \
        == 2 * 8 * 2 * 3 + 8 * 3
    assert int(op.params_fn({"In": 2, "Out": 3})) == 6


def test_weight_shape_declares_nonlinear_weight_leaf():
    # A norm-scale-like custom op: weight is the [D] vector, not (out,in) linear.
    op = build_custom_op_spec("custom_norm",
                              _cop(params="d_head", weight_shape=["d_head"]))
    from backend.arch.ops import resolve_shape_template
    assert op.weight_shape == ("d_head",)
    assert resolve_shape_template(op.weight_shape, {"d_head": 4096}) == (4096,)
    # unbound dim → None (not a spurious leaf)
    assert resolve_shape_template(op.weight_shape, {"d_head": 0}) is None
    # A MULTI-axis template resolves to the matching pair — the property
    # this asserts, and the one the deleted embedding test held.
    #
    # The fixture writes `V` rather than `n_vocab` as a note, not as a
    # property: the table's row count is an axis of THIS op's weight, while
    # `params` may read `n_vocab`, the model's own quantity. Nothing refuses
    # the other spelling (`resolve_shape_template` substitutes by name, and
    # `CustomOpSpec.weight_shape` offers `[n_vocab, d_model]` as its own
    # example), so an assertion here would pass either way and claim a
    # coverage it does not have.
    table = build_custom_op_spec(
        "custom_embed",
        _cop(params="n_vocab * d_model", weight_shape=["V", "d_model"]))
    assert resolve_shape_template(
        table.weight_shape, {"V": 152064, "d_model": 4096}) == (152064, 4096)


def test_axis_rewrite_without_out_key_is_rejected():
    for kind in ("axis_replace", "axis_select"):
        with pytest.raises(ValueError, match="out_key"):
            _cop(shape_kind=kind)


def test_axis_select_clamps_to_input_extent():
    op = build_custom_op_spec(
        "custom_topk",
        _cop(shape_kind="axis_select", out_key="k"),
    )
    assert compute_shape_out(op, [(2, 3, 4)], {"k": 8}) == (2, 3, 4)
    assert compute_shape_out(op, [(2, 3, 4)], {"k": 2}) == (2, 3, 2)


def test_broadcast_shape_kind_is_available_to_custom_elementwise_ops():
    op = build_custom_op_spec(
        "custom_gate",
        _cop(
            signature={
                "gate": ["dim"],
                "activation": ["B", "s_ctx", "dim"],
            },
            shape_kind="broadcast",
        ),
    )
    assert compute_shape_out(op, [(32,), (2, 16, 32)], {}) == (2, 16, 32)


def test_shape_kinds_needing_a_dim_map_are_rejected():
    # `explicit` / `source` ARE OpSpec kinds — they just aren't reachable from
    # YAML, because their DimMap cannot be written there.
    for kind in ("explicit", "source"):
        with pytest.raises(ValueError, match=re.escape("ops.py")):
            _cop(shape_kind=kind)


def test_input_roles_compile_into_the_op():
    # A custom recurrence is an attention core: it reads a query, keys and
    # values, and says so the way a registered score does.
    cop = _cop(signature={"q": ["B", "S", "D"], "k": ["B", "S", "D"],
                          "v": ["B", "S", "D"]},
               input_roles=["q", "k", "v"])
    assert build_custom_op_spec("custom_recurrence", cop).input_roles \
        == ("q", "k", "v")
    assert build_custom_op_spec("custom_mixer", _cop()).input_roles == ()


def test_input_usages_compile_into_the_op():
    # A custom unpad-like op says which operand carries the rows it keeps.
    cop = _cop(
        signature={"x": ["items", "rows", "width"],
                   "valid": ["items", "valid", "patch_width"]},
        shape_kind="preserve",
        input_usages=["value", "shape"],
    )
    op = build_custom_op_spec("custom_unpad", cop)
    assert op.input_usages == ("value", "shape")
    assert op.input_usage(1) == "shape"
    assert build_custom_op_spec("custom_mixer", _cop()).input_usages == ()


def test_input_kinds_compile_into_the_op():
    """A custom lookup can say its id operand is a token edge, not an
    activation; the registration flow need not own that fact for it."""
    cop = _cop(
        signature={"ids": ["B", "s_ctx"], "table": ["V", "d_model"]},
        shape_kind="broadcast",
        input_kinds=["tokens", "activation"],
    )
    op = build_custom_op_spec("custom_lookup", cop)
    assert op.input_kinds == ("tokens", "activation")
    assert op.input_kind(0) == "tokens"
    assert build_custom_op_spec("custom_mixer", _cop()).input_kinds == ()
    assert build_custom_op_spec("custom_mixer", _cop()).output_kind == "activation"


def test_custom_view_kind_compiles_into_the_op():
    """A custom row-padding view can preserve a token edge just as the
    registered `pad_rows` primitive does."""
    cop = _cop(
        signature={"ids": ["B", "s_ctx"]},
        shape_kind="preserve",
        input_kinds=["tokens"],
        preserving_sources=[0],
        preserves_input_kind=True,
    )
    op = build_custom_op_spec("custom_pad_ids", cop)
    assert op.preserves_input_kind is True
    assert op.output_kind is None
    assert op.produced_kind("tokens") == "tokens"
    assert op.produced_kind("activation") == "activation"


def test_the_normalized_output_default_stays_out_of_serialized_declarations():
    """P1 hashes declared architecture, not the normalizer's default."""
    op = _cop()
    assert op.output_kind == "activation"

    payload = op.model_dump(mode="json", exclude_defaults=True)
    assert "output_kind" not in payload

    declared = _cop(output_kind="tokens").model_dump(
        mode="json", exclude_defaults=True
    )
    assert declared["output_kind"] == "tokens"


def test_secondary_output_kinds_compile_into_the_op():
    """A custom op's secondary ports are part of the same edge contract."""
    from backend.arch.ops_base import declared_secondary_output_kind

    cop = _cop(
        signature={"x": ["B", "s_ctx", "d_model"]},
        secondary_outputs={"post": ["B", "s_ctx", "d_model"]},
        secondary_output_kinds={"post": "mask"},
    )
    op = build_custom_op_spec("custom_multi", cop)
    assert op.secondary_output_kinds == {"post": "mask"}
    assert declared_secondary_output_kind(op, "post") == "mask"
    assert declared_secondary_output_kind(op, "missing") is None


@pytest.mark.parametrize("kinds, match", [
    ({}, "do not match"),
    ({"post": "sparkle"}, "unknown kind"),
])
def test_secondary_output_kinds_are_one_kind_per_declared_port(kinds, match):
    with pytest.raises(ValueError, match=match):
        _cop(
            secondary_outputs={"post": ["B", "s_ctx", "d_model"]},
            secondary_output_kinds=kinds,
        )


def test_a_custom_preserving_view_selects_its_value_operand():
    """A custom view may put shape metadata first; the preserved kind follows
    the source the declaration selects, not operand 0."""
    from backend.arch.ops_base import preserved_input_position

    cop = _cop(
        signature={"x": ["B", "S", "D"], "rows": ["B", "S"]},
        shape_kind="preserve",
        input_usages=["shape", "value"],
        preserving_sources=[1],
        preserves_input_kind=True,
    )
    op = build_custom_op_spec("custom_unpad", cop)
    assert preserved_input_position(op) == 1


def test_custom_attention_sources_compile_without_preserving_output_kind():
    """A custom kernel can name the operands that are live-or-cache sources;
    that declaration compiles even though the output remains an activation."""
    cop = _cop(
        signature={"q": ["B", "S", "D"], "k": ["B", "S", "D"],
                   "v": ["B", "S", "D"]},
        input_roles=["q", "k", "v"],
        preserving_sources=[1, 2],
    )
    op = build_custom_op_spec("custom_attention", cop)
    assert op.preserving_sources == (1, 2)
    assert op.preserves_input_kind is False
    assert op.output_kind == "activation"


@pytest.mark.parametrize("kinds, match", [
    (["tensor"], "unknown kind"),
    (["tokens", "activation"], "signature operand"),
])
def test_input_kinds_are_the_closed_vocabulary_one_per_operand(kinds, match):
    with pytest.raises(ValueError, match=match):
        _cop(signature={"x": ["B", "S", "D"]}, input_kinds=kinds)


@pytest.mark.parametrize("kw, match", [
    ({"output_kind": "tensor"}, "unknown kind"),
    ({"output_kind": "tokens", "preserves_input_kind": True},
     "leave output_kind unset"),
    ({"signature": {}, "preserves_input_kind": True},
     "exactly one declared preserving_sources"),
    ({"input_usages": ["shape"], "preserves_input_kind": True,
      "preserving_sources": [0]},
     "shape metadata"),
    ({"signature": {"x": ["B", "S"], "y": ["B", "S"]},
      "preserves_input_kind": True},
     "exactly one declared preserving_sources"),
    ({"preserving_sources": [1]},
     "outside the op's 1 input"),
    ({"signature": {"x": ["B", "S"], "ids": ["B", "S"]},
      "input_roles": [None, "select"], "preserving_sources": [1],
      "preserves_input_kind": True},
     "is a selection"),
    ({"preserving_sources": [0, 0], "preserves_input_kind": True},
     "twice"),
])
def test_custom_edge_kind_declarations_are_refused_when_inconsistent(kw, match):
    base = dict(signature={"x": ["B", "S", "D"]}, couples_on=[],
                shape_kind="preserve",
                description="test-only novel primitive")
    base.update(kw)
    with pytest.raises(ValueError, match=match):
        CustomOpSpec(**base)


def test_a_custom_mask_operand_declares_the_selection_role():
    """The primitive rule is one rule: a mask edge is the op's selection,
    whatever else it is. A custom op cannot spell it as `k` instead."""
    with pytest.raises(ValueError, match="not 'select'"):
        _cop(
            signature={"x": ["B", "S", "D"], "rows": ["B", "S"]},
            input_roles=["q", "k"],
            input_kinds=["activation", "mask"],
        )


@pytest.mark.parametrize("usages, match", [
    (["tensor"], "unknown usage"),
    (["value", "shape"], "signature operand"),
])
def test_input_usages_are_the_closed_vocabulary_one_per_operand(usages, match):
    with pytest.raises(ValueError, match=match):
        _cop(signature={"x": ["B", "S", "D"]}, input_usages=usages)


@pytest.mark.parametrize("roles, match", [
    (["query"], "unknown role"),
    (["q", "q"], "duplicate role"),
    (["q", "k"], "signature operand"),
])
def test_input_roles_are_the_closed_vocabulary_one_per_operand(roles, match):
    with pytest.raises(ValueError, match=match):
        _cop(input_roles=roles)


def test_missing_signature_is_rejected():
    with pytest.raises(ValueError, match="signature"):
        CustomOpSpec(couples_on=[], shape_kind="preserve")


def test_undeclarable_behaviors_are_rejected_by_name():
    # Each of these was once a field mirroring OpSpec. An op needing one is an
    # op for ops.py — and asking for it here fails loudly rather than being
    # dropped on the floor.
    for field, value in (("sharding", [{"name": "col", "out": "sharded:Out"}]),
                         ("kv_positions_per_query", "Min(Lq, W)"),
                         ("is_view_op", True),
                         ("is_comm_op", True),
                         ("output_dtype", "I32"),
                         ("required_dims", ["out"]),
                         ("shape_out", ["B", "s_ctx", "d_model"]),
                         ("shape_in", ["B", "s_ctx", "d_model"]),
                         ("permute_to", [0, 2, 1]),
                         ("kv_block_anchor", False)):
        with pytest.raises(ValueError, match=r"[Ee]xtra"):
            _cop(**{field: value})


def test_shape_parameter_named_after_a_divisible_symbol_is_rejected():
    """The name an axis is bound under is what the shard policy divides.

    Two shipped custom ops called their contraction axis after a head count and
    bound it to `d_model`: a head count is a name TP divides, so at TP=8 the
    axis shrank by eight while the width it was bound to did not, and the op
    reported an eighth of its FLOPs and an eighth of its weight read. The
    sibling call binding `d_ffn_expert` came out right — that one really does
    split by the same factor — which is what made the pair look consistent.
    """
    with pytest.raises(ValueError, match="a parallelism divides"):
        build_custom_op_spec("custom_lin", _cop(
            signature={"x": ["B", "s_ctx", "n_kv_heads"]},
            shape_kind="axis_replace", out_key="Out"))
    with pytest.raises(ValueError, match="a parallelism divides"):
        # A `[Out, d_ffn]` weight under an axis rewrite is a linear map, and a
        # linear map couples on its in axis — say so, so the refusal under
        # test (the divisible symbol) is the one that fires.
        build_custom_op_spec("custom_lin", _cop(
            signature={"x": ["B", "s_ctx", "d_ffn"]},
            weight_shape=["Out", "d_ffn"], couples_on=["d_ffn"],
            shape_kind="axis_replace", out_key="Out"))
    with pytest.raises(ValueError, match="a parallelism divides"):
        build_custom_op_spec("custom_lin", _cop(
            shape_kind="axis_replace", out_key="n_heads"))


def _custom_ir(**kw):
    from types import SimpleNamespace
    base = dict(
        op="packed_lin",
        from_custom_op=True,
        dims={"In": 8, "Out": 16},
        dim=None,
        dim_raw=None,
        dims_raw={"In": "d_model", "Out": "d_ffn"},
        block_dims_raw={},
        multiplicity=1,
        role="ffn_moe",
        template="t",
        component_path=(),
        has_bias=False,
        stack_name="layers",
        parent=None,
        name="experts.w13",
        weight_name="experts.w13",
        display_path="layers.X.experts.w13",
        repeat=None,
        repeat_raw=None,
        checkpoint_indexed=False,
        expert_weight=None,
        shape=None,
        tensor_suffix={},
        provenance="spec",
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_weight_bearing_custom_op_without_shape_raises():
    """Call sites bind In/Out. Guessing n_indexer_heads used to drop the leaf."""
    from backend.arch.spec_tree import ir_to_leaf
    cop = _cop(flops="2*B*s_ctx*In*Out", params="In*Out",
               signature={"x": ["B", "s_ctx", "In"]},
               shape_kind="axis_replace", out_key="Out",
               couples_on=["In"])
    with pytest.raises(ValueError, match="weight_shape"):
        ir_to_leaf(_custom_ir(), "", {"packed_lin": cop})


def test_zero_param_custom_op_is_not_a_weight_leaf():
    from backend.arch.spec_tree import ir_to_leaf
    cop = _cop(params="0", signature={"x": ["B", "s_ctx", "d_model"]},
               shape_kind="preserve", couples_on=[])
    assert ir_to_leaf(_custom_ir(op="merge", dims={"d_model": 4}),
                       "", {"merge": cop}) is None


def test_declared_weight_shape_emits_the_custom_op_leaf():
    from backend.arch.spec_tree import ir_to_leaf
    cop = _cop(params="In*Out", weight_shape=["Out", "In"],
               signature={"x": ["B", "s_ctx", "In"]},
               shape_kind="axis_replace", out_key="Out",
               couples_on=["In"])
    leaf = ir_to_leaf(_custom_ir(), "", {"packed_lin": cop})
    assert leaf is not None
    assert leaf.shape == (16, 8)
    assert leaf.in_dim == 8
    assert leaf.out_dim == 16


def test_in_out_linear_default_still_emits():
    from backend.arch.spec_tree import ir_to_leaf
    cop = _cop(params="in*out",
               signature={"x": ["B", "s_ctx", "in"]},
               shape_kind="axis_replace", out_key="out",
               couples_on=["in"])
    leaf = ir_to_leaf(
        _custom_ir(dims={"in": 4, "out": 8},
                   dims_raw={"in": "d_model", "out": "d_ffn"}),
        "", {"packed_lin": cop})
    assert leaf is not None
    assert leaf.shape == (8, 4)


def test_engine_supplied_symbols_stay_legal_in_a_signature():
    """`s_ctx` is divisible too, and naming it is the only honest thing to do.

    CP really does divide the sequence axis. What separates it from `n_heads`
    above is that no call site binds it — it arrives from the enclosing frame —
    so there is no second identity for the policy to disagree with.
    """
    op = build_custom_op_spec("custom_mixer", _cop(
        signature={"q": ["B", "s_ctx", "In"], "k": ["B", "s_kv", "In"]},
        shape_kind="preserve"))
    assert op.shape_in == (("B", "s_ctx", "In"), ("B", "s_kv", "In"))
