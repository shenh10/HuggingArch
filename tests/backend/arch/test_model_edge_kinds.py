"""Model-level operand declarations stay on the model spine, too."""
from __future__ import annotations

import json
import sys
import dataclasses
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.loader import SpecLoader
from backend.arch.ops import OP_REGISTRY
from backend.arch.schema.model import ModelLayer
from backend.arch.schema.model import ModelInputSpec
from backend.arch.schema.graph import BlockGraph, GraphNode
from backend.arch.schema.custom_ops import CustomOpSpec
from backend.arch.schema.spec import ArchSpec
from backend.arch.spec_tree.nodes import InputRef, SpecIRNode
from backend.arch.spec_tree import iter_tree
from backend.arch.ops_base import (
    edge_kinds_compatible, is_preserving_view_source, preserved_input_position,
    resolve_declared_output_kind,
)


def _shape_value_view():
    return CustomOpSpec(
        flops="0", params="0",
        signature={"x": ["items", "rows"], "ids": ["items", "ids"]},
        couples_on=[], shape_kind="preserve",
        input_usages=["shape", "value"],
        preserving_sources=[1],
        preserves_input_kind=True,
        description="test-only unpad-like view",
    )


def test_unpad_declares_usage_without_redefining_its_edges():
    """The rows `unpad` re-indexes are activations. The rows that say how
    many are real are shape metadata, not a mask edge: `usage` answers the
    reader's per-position question, `kind` remains the edge contract."""
    unpad = OP_REGISTRY["unpad"]
    assert unpad.input_kinds == ()
    assert unpad.input_usages == ("value", "shape")
    assert unpad.input_kind(1) == "activation"
    assert unpad.input_usage(1) == "shape"


def test_gemma4_unpad_reads_a_patchify_activation_as_shape_metadata():
    """The model spine says what Gemma4 actually wires: patchify publishes
    an activation, unpad's second slot expects one, and that slot is used
    only for its shape."""
    snapshot = PROJECT_ROOT / "backend/arch/snapshots/google__gemma-4-12B-it.json"
    config = json.loads(snapshot.read_text())["config"]
    resolved = SpecLoader().match(config, model_id="google/gemma-4-12B-it")
    unpads = [node for node in iter_tree(resolved).top_level
              if node.op == "unpad"]
    assert {node.name for node in unpads} == {"vision.unpad", "video.unpad"}
    for node in unpads:
        assert node.declaration.input_kind(1) == "activation"
        assert node.declaration.input_usage(1) == "shape"
        assert node.inputs_obj[1].src.declaration.output_kind == "activation"


def test_mimo_audio_padding_preserves_codebook_ids():
    """MiMo's audio codes are ids: padding rows does not turn them into
    activations, so the embedding's `tokens` slot still matches."""
    snapshot = PROJECT_ROOT / "backend/arch/snapshots/XiaomiMiMo__MiMo-V2.5.json"
    config = json.loads(snapshot.read_text())["config"]
    resolved = SpecLoader().match(config, model_id="XiaomiMiMo/MiMo-V2.5")
    pad = next(node for node in iter_tree(resolved).top_level
               if node.name == "audio.pad")
    assert pad.declaration.preserves_input_kind is True
    assert pad.produced_kind(resolved.spec.model_inputs) == "tokens"


def test_a_row_padding_view_preserves_a_model_inputs_kind():
    spec = ArchSpec.model_construct(
        name="padded-ids", dims={},
        model_inputs={"audio_codes": ModelInputSpec(
            kind="audio", axes=("n_aud", "s_audio"))},
        model=[
            ModelLayer(name="pad", op="pad_rows", inputs=["audio_codes"]),
            ModelLayer(name="lookup", op="embedding", inputs=["pad"]),
       ],
    )
    spec._check_model_op_edge_kinds()


def test_a_row_padding_view_preserves_kind_inside_a_block_graph():
    """The block-graph check is the model-spine check's twin: a preserving
    view does not suddenly become an activation because it moved inside a
    component."""
    graph = BlockGraph(graph={
        "logits": GraphNode(op="parameter_vector", inputs=[],
                            dims={"dim": "1"}),
        "ids": GraphNode(op="token_sample", inputs=["logits"]),
        "pad": GraphNode(op="pad_rows", inputs=["ids"],
                         dims={"rows": "8"}),
        "lookup": GraphNode(op="embedding", inputs=["pad"]),
    }, outputs=["lookup"])
    graph._check_edge_kinds()


def test_a_block_graph_refuses_a_preserving_view_into_the_wrong_slot():
    with pytest.raises(ValueError, match="kind mismatch"):
        BlockGraph(graph={
            "logits": GraphNode(op="parameter_vector", inputs=[],
                                dims={"dim": "1"}),
            "ids": GraphNode(op="token_sample", inputs=["logits"]),
            "pad": GraphNode(op="pad_rows", inputs=["ids"],
                             dims={"rows": "8"}),
            "norm": GraphNode(op="rmsnorm", inputs=["pad"], dim="d_model"),
        }, outputs=["norm"])


def test_a_preserving_view_must_declare_its_preserving_source():
    """A view cannot guess a carrier from its operand layout; the source it
    follows is a declaration, not something usage or role inference selects."""
    import dataclasses

    with pytest.raises(ValueError, match="exactly one declared preserving_sources"):
        dataclasses.replace(OP_REGISTRY["pad_rows"], preserving_sources=())


def test_a_preserving_view_selects_its_value_operand_by_declaration():
    """Operand 0 is not a license to guess. A view whose first operand is
    shape metadata follows the second only because it says so."""
    import dataclasses

    selected = dataclasses.replace(
        OP_REGISTRY["unpad"], input_usages=("shape", "value"),
        preserving_sources=(1,))
    assert preserved_input_position(selected) == 1

    with pytest.raises(ValueError, match="exactly one declared preserving_sources"):
        dataclasses.replace(
            OP_REGISTRY["unpad"], input_usages=("value", "value"),
            preserving_sources=())


def test_a_preserving_source_must_name_a_value_operand_once():
    """The declaration is checked at registration, before a graph can wire
    an edge through a selection or an accidental duplicate source."""
    gather = OP_REGISTRY["gather"]
    with pytest.raises(ValueError, match="is a selection"):
        dataclasses.replace(gather, preserving_sources=(1,))

    with pytest.raises(ValueError, match=r"names position\(s\).*twice"):
        dataclasses.replace(
            OP_REGISTRY["identity"], preserving_sources=(0, 0))


def test_a_gather_declares_its_selection_role():
    """Gather has two value operands; the indices are the selection, so the
    data operand is the one whose kind survives."""
    gather = OP_REGISTRY["gather"]
    assert gather.input_roles == (None, "select")
    assert preserved_input_position(gather) == 0

    import dataclasses
    fallback = dataclasses.replace(
        gather, input_kinds=("activation", "activation"),
        input_roles=(None, None))
    assert preserved_input_position(fallback) == 0

    with pytest.raises(ValueError, match="gather_source 0 disagrees"):
        dataclasses.replace(
            gather, input_kinds=("activation", "activation"),
            input_roles=(None, None), preserving_sources=(1,))


@pytest.mark.parametrize("kwargs, match", [
    ({"gather_source": 1, "input_usages": ("value", "shape")},
     r"gather_source at position 1 is shape metadata"),
    ({"gather_source": 1, "input_kinds": ("activation", "activation"),
     "input_roles": (None, "select")},
     r"gather_source at position 1 is a selection \('select'\)"),
    ({"gather_source": 1, "input_kinds": ("activation", "activation"),
     "input_roles": (None, "routing")},
     r"gather_source at position 1 is a selection \('routing'\)"),
])
def test_a_gather_source_must_name_a_value_operand(kwargs, match):
    """The gather law and the per-operand declarations say one thing: the
    source is the tensor whose rows are gathered, never the metadata or the
    selection that chooses them."""
    gather = OP_REGISTRY["gather"]
    source = dataclasses.replace(
        gather, preserves_input_kind=False, preserving_sources=(),
        output_kind="activation")
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(source, **kwargs)


def test_only_a_declared_source_accepts_live_or_cache_rows():
    """The activation/cache exception belongs to the source declaration, not
    to an operand's `k` role or a KV-marker flag."""
    score = OP_REGISTRY["attention_score"]
    assert edge_kinds_compatible(score, 1, "cache", "activation") is True
    assert edge_kinds_compatible(score, 0, "cache", "activation") is False

    unlabelled = dataclasses.replace(score, preserving_sources=())
    assert edge_kinds_compatible(unlabelled, 1, "cache", "activation") is False

    # A KV feature row is the one marker that legitimately mixes a live
    # activation part with a cache-resident part. Its operands say so; the
    # marker flag alone does not broaden the contract.
    marker = OP_REGISTRY["kv_feature_concat"]
    assert edge_kinds_compatible(marker, 0, "activation", "cache") is True
    assert edge_kinds_compatible(marker, 1, "activation", "cache") is True
    unlabelled_marker = dataclasses.replace(marker, preserving_sources=())
    assert edge_kinds_compatible(unlabelled_marker, 0, "activation", "cache") is False


def test_preserving_view_polymorphism_is_owned_by_the_kind_contract():
    """The graph and model walks no longer carry a parallel exception: the
    selected preserving source is the declaration that says an edge may carry
    a non-activation concept through a view."""
    pad = OP_REGISTRY["pad_rows"]
    assert is_preserving_view_source(pad, 0) is True

    norm = OP_REGISTRY["rmsnorm"]
    assert is_preserving_view_source(norm, 0) is False


def test_declaration_output_kind_has_one_owner():
    """Static outputs, secondary ports, and preserving sources answer through
    the same declaration-side resolver; graph/spine/IR walks only resolve the
    selected source reference."""
    sampled = OP_REGISTRY["token_sample"]
    assert resolve_declared_output_kind(sampled, lambda _position: None) \
        == "tokens"

    split = OP_REGISTRY["hc_split_sinkhorn"]
    assert resolve_declared_output_kind(
        split, lambda _position: None, port="post") == "activation"

    selected: list[int] = []
    view = dataclasses.replace(
        OP_REGISTRY["unpad"], input_usages=("shape", "value"),
        preserving_sources=(1,))
    assert resolve_declared_output_kind(
        view,
        lambda position: selected.append(position) or "tokens",
        where="view",
    ) == "tokens"
    assert selected == [1]


def test_an_unresolved_preserving_source_is_unstated_not_activation():
    view = SpecIRNode(
        name="external", op="identity", is_component=False,
        declaration=OP_REGISTRY["identity"])
    assert view.produced_kind() is None


def test_spec_ir_kind_follows_the_selected_secondary_port():
    """A preserving view follows the operand its declaration selects, and a
    secondary port is part of that operand's identity — not silently replaced
    by the producer's primary output."""
    import dataclasses

    shape_source = SpecIRNode(
        name="rows", op="parameter_vector", is_component=False,
        declaration=OP_REGISTRY["parameter_vector"])
    token_child = SpecIRNode(
        name="ids", op="token_sample", is_component=False,
        declaration=OP_REGISTRY["token_sample"])
    component = SpecIRNode(
        name="box", op="box", is_component=True, children=[token_child],
        secondary_outputs=(("post", "ids"),),
        secondary_output_kinds=(("post", "tokens"),))
    view_declaration = dataclasses.replace(
        OP_REGISTRY["unpad"], input_usages=("shape", "value"),
        preserving_sources=(1,))
    view = SpecIRNode(
        name="view", op="unpad", is_component=False,
        declaration=view_declaration,
        inputs_obj=(
            InputRef(src=shape_source, port=""),
            InputRef(src=component, port="post"),
        ))
    assert view.produced_kind() == "tokens"


def test_block_graph_kind_follows_the_selected_secondary_port():
    """The schema twin of the IR rule: selected operand position and port
    both survive the BlockGraph boundary."""
    view = _shape_value_view()
    box = BlockGraph(
        inputs=["ids"], input_kinds=["tokens"],
        graph={"out": GraphNode(op="identity", inputs=["ids"])},
        outputs=["out"], secondary_outputs={"post": "out"},
        secondary_output_kinds={"post": "tokens"},
    )
    outer = BlockGraph(
        inputs=["ids"], input_kinds=["tokens"],
        graph={
            "shape": GraphNode(op="parameter_vector", inputs=[],
                               dims={"dim": "1"}),
            "box": GraphNode(op="box", inputs=["ids"]),
            "view": GraphNode(op="custom_view",
                              inputs=["shape", "box.post"]),
        },
        outputs=["view"],
    )
    components = {"box": box}
    custom_ops = {"custom_view": view}
    assert outer.output_kind(components, custom_ops) == "tokens"
    assert box.output_kind(port="post") == "tokens"
    outer._check_edge_kinds(custom_ops, components)


def test_block_graph_secondary_output_kinds_are_validated():
    base = dict(
        inputs=["ids"],
        input_kinds=["tokens"],
        graph={"out": GraphNode(op="identity", inputs=["ids"])},
        outputs=["out"],
        secondary_outputs={"post": "out"},
    )
    with pytest.raises(ValueError, match="do not match"):
        BlockGraph(**base, secondary_output_kinds={"other": "tokens"})
    with pytest.raises(ValueError, match="unknown kind"):
        BlockGraph(**base, secondary_output_kinds={"post": "sparkle"})

    unstated = BlockGraph.model_construct(
        inputs=["ids"], input_kinds=["tokens"],
        graph={"out": GraphNode(op="identity", inputs=["ids"])},
        outputs=["out"], secondary_outputs={"post": "out"})
    assert unstated.output_kind(port="post") is None


def test_op_spec_secondary_output_kinds_are_validated():
    split = OP_REGISTRY["hc_split_sinkhorn"]
    with pytest.raises(ValueError, match="do not match"):
        dataclasses.replace(
            split, secondary_output_kinds={"other": "activation"})
    with pytest.raises(ValueError, match="unknown kind"):
        dataclasses.replace(
            split,
            secondary_output_kinds={"post": "sparkle", "comb": "activation"})


def test_block_graph_secondary_kind_must_match_its_target():
    with pytest.raises(ValueError, match="declares kind 'activation'"):
        BlockGraph(
            graph={
                "logits": GraphNode(op="parameter_vector", inputs=[],
                                    dims={"dim": "1"}),
                "sample": GraphNode(op="token_sample", inputs=["logits"]),
            },
            outputs=["sample"],
            secondary_outputs={"post": "sample"},
            secondary_output_kinds={"post": "activation"},
        )


def test_an_undeclared_secondary_port_is_unstated_not_inferred():
    child = SpecIRNode(
        name="ids", op="token_sample", is_component=False,
        declaration=OP_REGISTRY["token_sample"])
    component = SpecIRNode(
        name="box", op="box", is_component=True, children=[child],
        secondary_outputs=(("post", "ids"),))
    assert component.produced_kind(port="post") is None


def test_spec_ir_reads_declared_secondary_output_kinds():
    primitive = SpecIRNode(
        name="split", op="hc_split_sinkhorn", is_component=False,
        declaration=OP_REGISTRY["hc_split_sinkhorn"])
    assert primitive.produced_kind(port="post") == "activation"
    assert primitive.produced_kind(port="comb") == "activation"

    component = SpecIRNode(
        name="box", op="box", is_component=True,
        secondary_outputs=(("post", "ids"),),
        secondary_output_kinds=(("post", "tokens"),))
    assert component.produced_kind(port="post") == "tokens"

    with pytest.raises(ValueError, match="no secondary output port"):
        component.produced_kind(port="missing")


def test_model_spine_kind_follows_the_selected_value_operand():
    """A preserving view whose selected operand is position 1 follows that
    operand on the model spine, not the shape metadata at position 0."""
    spec = ArchSpec.model_construct(
        name="selected-operand", dims={},
        model_inputs={"ids": ModelInputSpec(kind="tokens")},
        custom_ops={"custom_view": _shape_value_view()},
        model=[
            ModelLayer(name="shape", op="parameter_vector", inputs=[],
                       dims={"dim": "1"}),
            ModelLayer(name="ids", op="token_sample", inputs=["shape"]),
            ModelLayer(name="view", op="custom_view",
                       inputs=["shape", "ids"]),
            ModelLayer(name="lookup", op="embedding", inputs=["view"],
                       dims={"n_vocab": "1", "d_model": "1"}),
        ],
    )
    spec._check_model_op_edge_kinds()


def _secondary_port_custom_op(kind):
    return CustomOpSpec(
        flops="0", params="0",
        signature={"ids": ["n_vocab"]},
        couples_on=[],
        shape_kind="preserve",
        input_kinds=["tokens"],
        secondary_outputs={"tokens": ["n_vocab"]},
        secondary_output_kinds={"tokens": kind},
        description="test-only secondary-port producer",
    )


def test_model_spine_reads_declared_secondary_port_kinds():
    spec = ArchSpec.model_construct(
        name="secondary-port-kind", dims={},
        model_inputs={"ids": ModelInputSpec(kind="tokens")},
        custom_ops={"secondary_ids": _secondary_port_custom_op("tokens")},
        model=[
            ModelLayer(name="split", op="secondary_ids", inputs=["ids"]),
            ModelLayer(name="lookup", op="embedding",
                       inputs=["split.tokens"],
                       dims={"n_vocab": "1", "d_model": "1"}),
        ],
    )
    spec._check_model_op_edge_kinds()


def test_model_spine_keeps_secondary_port_kind_through_a_view():
    """A preserving view must carry the selected secondary port's kind, not
    silently fall back to the producer's primary activation output."""
    spec = ArchSpec.model_construct(
        name="secondary-port-through-view", dims={},
        model_inputs={"ids": ModelInputSpec(kind="tokens")},
        custom_ops={"secondary_ids": _secondary_port_custom_op("tokens")},
        model=[
            ModelLayer(name="split", op="secondary_ids", inputs=["ids"]),
            ModelLayer(name="view", op="pad_rows",
                       inputs=["split.tokens"], dims={"rows": "1"}),
            ModelLayer(name="lookup", op="embedding", inputs=["view"],
                       dims={"n_vocab": "1", "d_model": "1"}),
        ],
    )
    spec._check_model_op_edge_kinds()


def test_model_spine_rejects_the_wrong_secondary_port_kind():
    spec = ArchSpec.model_construct(
        name="secondary-port-kind-mismatch", dims={},
        model_inputs={"ids": ModelInputSpec(kind="tokens")},
        custom_ops={"secondary_ids": _secondary_port_custom_op("activation")},
        model=[
            ModelLayer(name="split", op="secondary_ids", inputs=["ids"]),
            ModelLayer(name="lookup", op="embedding",
                       inputs=["split.tokens"],
                       dims={"n_vocab": "1", "d_model": "1"}),
        ],
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        spec._check_model_op_edge_kinds()


def test_a_gather_leaves_the_kind_of_the_tensor_it_reindexes():
    """Gather's second operand chooses rows; the first says what those rows
    are. Gathering a block list at local winners stays a selection, not an
    activation."""
    graph = BlockGraph(graph={
        "scores": GraphNode(op="parameter_vector", inputs=[],
                            dims={"dim": "4"}),
        "blocks": GraphNode(op="topk", inputs=["scores"],
                            dims={"in": "4", "k": "2"}),
        "local": GraphNode(op="topk", inputs=["scores"],
                           dims={"in": "4", "k": "2"}),
        "selected": GraphNode(op="gather", inputs=["blocks", "local"],
                              dims={"in": "4", "k": "2"}),
        "masked": GraphNode(op="group_mask_apply",
                            inputs=["scores", "selected"],
                            dims={"in": "4"}),
    }, outputs=["masked"])
    graph._check_edge_kinds()


def test_a_gather_still_checks_its_index_operand():
    """Preservation follows the gathered tensor, not the index list: the
    second slot remains a mask edge and refuses an activation."""
    bad = BlockGraph.model_construct(graph={
        "scores": GraphNode(op="parameter_vector", inputs=[],
                            dims={"dim": "4"}),
        "blocks": GraphNode(op="topk", inputs=["scores"],
                            dims={"in": "4", "k": "2"}),
        "local": GraphNode(op="identity", inputs=["scores"]),
        "selected": GraphNode(op="gather", inputs=["blocks", "local"],
                              dims={"in": "4", "k": "2"}),
    }, outputs=["selected"])
    with pytest.raises(ValueError, match="kind mismatch"):
        bad._check_edge_kinds()


def test_a_model_spine_gather_still_checks_its_index_operand():
    spec = ArchSpec.model_construct(
        name="gather-index-mismatch", dims={},
        model=[
            ModelLayer(name="scores", op="parameter_vector", inputs=[],
                       dims={"dim": "4"}),
            ModelLayer(name="blocks", op="topk", inputs=["scores"],
                       dims={"in": "4", "k": "2"}),
            ModelLayer(name="local", op="identity", inputs=["scores"]),
            ModelLayer(name="selected", op="gather",
                       inputs=["blocks", "local"],
                       dims={"in": "4", "k": "2"}),
        ],
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        spec._check_model_op_edge_kinds()


def test_an_identity_view_leaves_the_kind_it_receives():
    """A shared selection that is merely returned is still a selection."""
    graph = BlockGraph(graph={
        "scores": GraphNode(op="parameter_vector", inputs=[],
                            dims={"dim": "4"}),
        "blocks": GraphNode(op="topk", inputs=["scores"],
                            dims={"in": "4", "k": "2"}),
        "shared": GraphNode(op="identity", inputs=["blocks"]),
        "masked": GraphNode(op="group_mask_apply",
                            inputs=["scores", "shared"],
                            dims={"in": "4"}),
    }, outputs=["masked"])
    graph._check_edge_kinds()


def _custom_lookup():
    return CustomOpSpec(
        signature={"ids": ["B", "s_ctx"]},
        shape_kind="broadcast",
        input_kinds=["tokens"],
        description="custom token lookup",
        couples_on=[],
    )


def test_a_custom_op_input_kind_is_checked_in_block_graph():
    """A custom op's signature is a declaration, not a rendering-only
    annotation: a slot that says it reads ids refuses an activation."""
    custom = _custom_lookup()
    graph = BlockGraph(graph={
        "logits": GraphNode(op="parameter_vector", inputs=[],
                            dims={"dim": "1"}),
        "ids": GraphNode(op="token_sample", inputs=["logits"]),
        "lookup": GraphNode(op="custom_lookup", inputs=["ids"]),
    }, outputs=["lookup"])
    graph._check_edge_kinds({"custom_lookup": custom})

    mismatch = BlockGraph(graph={
        "logits": GraphNode(op="parameter_vector", inputs=[],
                            dims={"dim": "1"}),
        "lookup": GraphNode(op="custom_lookup", inputs=["logits"]),
    }, outputs=["lookup"])
    with pytest.raises(ValueError, match="kind mismatch"):
        mismatch._check_edge_kinds({"custom_lookup": custom})


def test_a_custom_preserving_view_carries_kind_to_the_next_consumer():
    custom_pad = CustomOpSpec(
        signature={"ids": ["B", "s_ctx"]},
        shape_kind="preserve",
        preserving_sources=[0],
        preserves_input_kind=True,
        description="custom row padding",
        couples_on=[],
    )
    graph = BlockGraph(graph={
        "logits": GraphNode(op="parameter_vector", inputs=[],
                            dims={"dim": "1"}),
        "ids": GraphNode(op="token_sample", inputs=["logits"]),
        "pad": GraphNode(op="custom_pad", inputs=["ids"]),
        "lookup": GraphNode(op="embedding", inputs=["pad"]),
    }, outputs=["lookup"])
    graph._check_edge_kinds({"custom_pad": custom_pad})


def test_a_custom_op_input_kind_is_checked_on_the_model_spine():
    spec = ArchSpec.model_construct(
        name="custom-lookup", dims={},
        custom_ops={"custom_lookup": _custom_lookup()},
        model=[
            ModelLayer(name="ids", op="token_sample", inputs=[]),
            ModelLayer(name="lookup", op="custom_lookup", inputs=["ids"]),
        ],
    )
    spec._check_model_op_edge_kinds()

    mismatch = ArchSpec.model_construct(
        name="custom-lookup-mismatch", dims={},
        custom_ops={"custom_lookup": _custom_lookup()},
        model=[
            ModelLayer(name="logits", op="parameter_vector", inputs=[],
                       dims={"dim": "1"}),
            ModelLayer(name="lookup", op="custom_lookup", inputs=["logits"]),
        ],
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        mismatch._check_model_op_edge_kinds()


def _token_box():
    return BlockGraph(
        inputs=["ids"],
        input_kinds=["tokens"],
        graph={"out": GraphNode(
            op="embedding", inputs=["ids"],
            dims={"n_vocab": "1", "d_model": "1"})},
        outputs=["out"],
    )


@pytest.mark.parametrize("kinds, match", [
    ([], "declares no formal kinds"),
    (["tensor"], "unknown kind"),
    (["activation", "mask", "tokens"], "formal input"),
])
def test_component_input_kinds_are_a_closed_prefix(kinds, match):
    """Kinds use the edge vocabulary and cannot run past the formals;
    a shorter prefix leaves the trailing formals explicitly unstated."""
    declared = BlockGraph(
        inputs=["x", "m"],
        input_kinds=["tokens"],
        graph={"out": GraphNode(op="identity", inputs=["x"])},
        outputs=["out"],
    )
    assert declared.input_kind(0) == "tokens"
    assert declared.input_kind(1) is None

    with pytest.raises(ValueError, match=match):
        BlockGraph(
            inputs=["x", "m"],
            input_kinds=kinds,
            graph={"out": GraphNode(op="identity", inputs=["x"])},
            outputs=["out"],
        )


def test_a_component_formal_kind_is_checked_at_a_graph_call():
    """A component's formal is part of the caller's edge contract, not an
    opaque boundary the outer graph cannot answer."""
    outer = BlockGraph(
        inputs=["ids"],
        input_kinds=["tokens"],
        graph={"box": GraphNode(op="token_box", inputs=["ids"])},
        outputs=["box"],
    )
    outer._check_edge_kinds(None, {"token_box": _token_box()})

    mismatch = BlockGraph(
        inputs=["ids"],
        input_kinds=["activation"],
        graph={"box": GraphNode(op="token_box", inputs=["ids"])},
        outputs=["box"],
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        mismatch._check_edge_kinds(None, {"token_box": _token_box()})


def test_a_component_graph_is_checked_with_the_component_table():
    """A component that calls another component is still a graph in the
    spec; the enclosing pass must hand it the same component table."""
    good = BlockGraph(
        inputs=["ids"],
        input_kinds=["tokens"],
        graph={"box": GraphNode(op="token_box", inputs=["ids"])},
        outputs=["box"],
    )
    good_spec = ArchSpec.model_construct(
        name="component-graph", dims={},
        components={"token_box": _token_box(), "outer": good},
        model=[],
    )
    good_spec._check_graph_edge_kinds()

    bad = BlockGraph(
        inputs=["ids"],
        input_kinds=["activation"],
        graph={"box": GraphNode(op="token_box", inputs=["ids"])},
        outputs=["box"],
    )
    bad_spec = ArchSpec.model_construct(
        name="component-graph-mismatch", dims={},
        components={"token_box": _token_box(), "outer": bad},
        model=[],
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        bad_spec._check_graph_edge_kinds()


def test_a_primitive_template_wrapper_keeps_its_operand_kind(monkeypatch):
    """A primitive used as a template is still a component boundary: its
    operand-0 kind — explicit or the activation default — becomes the
    wrapper's formal kind. A preserving view's polymorphic operand stays
    unstated instead of freezing activation."""
    from backend.arch.block_synthesis import _BlockSynthesis

    from dataclasses import replace

    synth = _BlockSynthesis({}, {}, {}, {})
    embedding = synth.synthesize("embedding", {})
    embedding_graph = synth.synthesized[embedding]
    assert embedding_graph.input_kinds == ["tokens"]
    assert embedding_graph.model_dump(mode="json")["input_kinds"] == ["tokens"]

    view_merge = synth.synthesize("view_merge", {})
    # view_merge is a preserving view now: its wrapper's formal is the
    # caller's edge kind, not a stated activation.
    assert synth.synthesized[view_merge].input_kinds is None

    preserving = replace(OP_REGISTRY["identity"], input_kinds=("activation",))
    monkeypatch.setitem(OP_REGISTRY, "identity", preserving)
    identity = synth.synthesize("identity", {})
    identity_graph = synth.synthesized[identity]
    assert identity_graph.input_kinds is None
    assert "input_kinds" not in identity_graph.model_dump(
        mode="json", exclude_none=True)

    bad = BlockGraph.model_construct(
        inputs=["ids"],
        input_kinds=["tokens"],
        graph={"layer": GraphNode(
            op="rmsnorm", inputs=["ids"], dim="d_model")},
        outputs=["layer"],
    )
    bad = BlockGraph.model_construct(
        inputs=["ids"],
        input_kinds=["cache"],
        graph={"layer": GraphNode(
            op="rmsnorm", inputs=["ids"], dim="d_model")},
        outputs=["layer"],
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        bad._check_edge_kinds(None, {embedding: embedding_graph})


def test_a_declared_source_alone_does_not_make_a_wrapper_polymorphic():
    """`sliding_window_kv` declares a preserving source but is not a
    preserving view: its synthesized wrapper's formal states the operand's
    kind instead of hiding behind the source."""
    from backend.arch.block_synthesis import _BlockSynthesis

    source_declared = OP_REGISTRY["sliding_window_kv"]
    assert source_declared.preserving_sources == (0,)
    assert source_declared.preserves_input_kind is False
    synth = _BlockSynthesis({}, {}, {}, {})
    wrapper = synth.synthesize("sliding_window_kv", {})
    assert synth.synthesized[wrapper].input_kinds == ["activation"]


def test_output_kind_names_a_cyclic_preserving_chain():
    """The edge-kind walk runs before the graph's dependency-order check;
    a cyclic view is a contract error with its path, not stack overflow."""
    cycle = BlockGraph.model_construct(graph={
        "a": GraphNode(op="identity", inputs=["b"]),
        "b": GraphNode(op="identity", inputs=["a"]),
    }, outputs=["a"])
    with pytest.raises(ValueError, match="graph output-kind cycle: a -> b -> a"):
        cycle.output_kind()


def test_the_graph_edge_kind_walk_names_a_cyclic_preserving_chain():
    cycle = BlockGraph.model_construct(graph={
        "a": GraphNode(op="identity", inputs=["b"]),
        "b": GraphNode(op="identity", inputs=["a"]),
        "after": GraphNode(op="rmsnorm", inputs=["a"], dim="d_model"),
    }, outputs=["after"])
    with pytest.raises(
            ValueError,
            match="edge-kind cycle through graph nodes: a -> b -> a"):
        cycle._check_edge_kinds()


def test_the_model_spine_edge_kind_walk_names_a_cyclic_preserving_chain(
        monkeypatch):
    spec = ArchSpec.model_construct(
        name="cyclic-preserving-chain", dims={},
        model=[
            ModelLayer(name="a", op="identity", inputs=["b"]),
            ModelLayer(name="b", op="identity", inputs=["a"]),
            ModelLayer(name="after", op="rmsnorm", inputs=["a"],
                       dim="d_model"),
        ],
    )
    def layers_named(_self, at, ref):
        if at == (0,) and ref == "b":
            return ((1,),)
        if at == (1,) and ref == "a":
            return ((0,),)
        if at == (2,) and ref == "a":
            return ((0,),)
        return ()

    monkeypatch.setattr(ArchSpec, "layers_named", layers_named)
    with pytest.raises(
            ValueError,
            match="edge-kind cycle through model layers: a -> b -> a"):
        spec._check_model_op_edge_kinds()


def test_component_output_kind_names_a_component_cycle():
    a = BlockGraph.model_construct(
        graph={"out": GraphNode(op="b", inputs=[])}, outputs=["out"])
    b = BlockGraph.model_construct(
        graph={"out": GraphNode(op="a", inputs=[])}, outputs=["out"])
    with pytest.raises(ValueError, match="component output-kind cycle"):
        a.output_kind(components={"a": a, "b": b})


def test_spec_ir_node_names_a_cyclic_preserving_chain():
    b = SpecIRNode(
        name="b", op="identity", is_component=False,
        declaration=OP_REGISTRY["identity"])
    a = SpecIRNode(
        name="a", op="identity", is_component=False,
        declaration=OP_REGISTRY["identity"],
        inputs_obj=(InputRef(src=b),))
    b.inputs_obj = (InputRef(src=a),)
    with pytest.raises(
            ValueError, match="preserving-kind cycle in IR nodes: a -> b -> a"):
        a.produced_kind()


def test_a_component_output_kind_is_read_from_its_output_root():
    """A caller can check the edge leaving a component by following its
    primary output root, here a top-k selection."""
    selector = BlockGraph(
        inputs=["scores"],
        graph={"selected": GraphNode(
            op="topk", inputs=["scores"], dims={"k": "1", "in": "1"})},
        outputs=["selected"],
    )
    outer = BlockGraph(
        inputs=["scores"],
        graph={
            "selection": GraphNode(op="selector", inputs=["scores"]),
            "masked": GraphNode(
                op="group_mask_apply", inputs=["scores", "selection"],
                dims={"in": "1"}),
        },
        outputs=["masked"],
    )
    outer._check_edge_kinds(None, {"selector": selector})

    activation_box = BlockGraph(
        inputs=["scores"],
        input_kinds=["activation"],
        graph={"out": GraphNode(op="identity", inputs=["scores"])},
        outputs=["out"],
    )
    bad = BlockGraph(
        inputs=["scores"],
        graph={
            "selection": GraphNode(op="activation_box", inputs=["scores"]),
            "masked": GraphNode(
                op="group_mask_apply", inputs=["scores", "selection"],
                dims={"in": "1"}),
        },
        outputs=["masked"],
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        bad._check_edge_kinds(None, {"activation_box": activation_box})


def test_a_component_formal_kind_is_checked_on_the_model_spine():
    spec = ArchSpec.model_construct(
        name="component-token-box", dims={},
        model_inputs={"ids": ModelInputSpec(kind="tokens")},
        components={"token_box": _token_box()},
        model=[
            ModelLayer(name="ids", op="token_sample", inputs=[]),
            ModelLayer(name="box", op="token_box", inputs=["ids"]),
        ],
    )
    spec._check_model_op_edge_kinds()

    mismatch = ArchSpec.model_construct(
        name="component-token-box-mismatch", dims={},
        components={"token_box": _token_box()},
        model=[
            ModelLayer(name="logits", op="parameter_vector", inputs=[],
                       dims={"dim": "1"}),
            ModelLayer(name="box", op="token_box", inputs=["logits"]),
        ],
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        mismatch._check_model_op_edge_kinds()


def test_a_component_output_kind_is_checked_on_the_model_spine():
    selector = BlockGraph(
        inputs=["scores"],
        graph={"selected": GraphNode(
            op="topk", inputs=["scores"], dims={"k": "1", "in": "1"})},
        outputs=["selected"],
    )
    spec = ArchSpec.model_construct(
        name="component-selector", dims={},
        components={"selector": selector},
        model=[
            ModelLayer(name="scores", op="parameter_vector", inputs=[],
                       dims={"dim": "1"}),
            ModelLayer(name="selected", op="selector", inputs=["scores"]),
            ModelLayer(name="masked", op="group_mask_apply",
                       inputs=["scores", "selected"], dims={"in": "1"}),
        ],
    )
    spec._check_model_op_edge_kinds()

    activation_box = BlockGraph(
        inputs=["scores"],
        input_kinds=["activation"],
        graph={"out": GraphNode(op="identity", inputs=["scores"])},
        outputs=["out"],
    )
    mismatch = ArchSpec.model_construct(
        name="component-selector-mismatch", dims={},
        components={"activation_box": activation_box},
        model=[
            ModelLayer(name="scores", op="parameter_vector", inputs=[],
                       dims={"dim": "1"}),
            ModelLayer(name="selected", op="activation_box",
                       inputs=["scores"]),
            ModelLayer(name="masked", op="group_mask_apply",
                       inputs=["scores", "selected"], dims={"in": "1"}),
        ],
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        mismatch._check_model_op_edge_kinds()


def test_a_model_input_is_checked_on_a_direct_primitive_edge():
    """A model input is an edge producer even though no model layer owns
    its name; the spine check must not stop at layer-to-layer edges."""
    tokens_to_embedding = ArchSpec.model_construct(
        name="direct-ids", dims={},
        model_inputs={"ids": ModelInputSpec(kind="tokens")},
        model=[ModelLayer(name="lookup", op="embedding", inputs=["ids"])],
    )
    tokens_to_embedding._check_model_op_edge_kinds()

    tokens_to_activation = ArchSpec.model_construct(
        name="direct-kind-mismatch", dims={},
        model_inputs={"ids": ModelInputSpec(kind="tokens")},
        model=[ModelLayer(name="norm", op="rmsnorm", inputs=["ids"])],
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        tokens_to_activation._check_model_op_edge_kinds()


def test_the_model_spine_refuses_a_primitive_kind_mismatch():
    spec = ArchSpec.model_construct(
        name="kind-mismatch", dims={}, model=[
            ModelLayer(name="selection", op="topk", inputs=[]),
            ModelLayer(name="reader", op="group_mask_apply",
                       inputs=["selection"]),
        ])
    with pytest.raises(ValueError, match="kind mismatch"):
        spec._check_model_op_edge_kinds()
