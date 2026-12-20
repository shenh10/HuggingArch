"""Focused contract for the post-build finalization stage.

These tests use a synthetic spec so they pin the construction boundary and
the public behavior without walking the snapshot corpus.
"""
from __future__ import annotations

import copy

import pytest

import backend.arch.spec_tree as package
import backend.arch.spec_tree.build as build
from backend.arch.loader import ResolvedSpec
from backend.arch.schema import ArchSpec, BlockGraph, GraphNode, ModelLayer
from backend.arch.spec_tree import finalization
from backend.arch.spec_tree import nodes
from backend.arch.spec_tree.model_paths import named_earlier


def _resolved() -> ResolvedSpec:
    spec = ArchSpec(
        name="finalization-stage",
        dims={"d_model": "8"},
        blocks={
            "block": BlockGraph(
                graph={"n": GraphNode(op="rmsnorm", inputs=["x"],
                                      dim="d_model")},
                outputs=["n"],
            )
        },
        model=[
            ModelLayer(name="gain", op="parameter_vector", dim="d_model"),
        ],
    )
    return ResolvedSpec(spec, {"d_model": 8}, {}, {})


def test_public_api_continues_to_resolve_through_build() -> None:
    assert package.iter_tree is build.iter_tree
    assert package.SpecIRTree is nodes.SpecIRTree
    assert package.SpecIRNode is nodes.SpecIRNode
    assert package.BlockMeta is nodes.BlockMeta

    # build remains the historical import surface for finalization helpers.
    assert build.wire_parents_and_uids is finalization.wire_parents_and_uids
    assert build.finalize_ir_tree is finalization.finalize_ir_tree
    assert build.populate_weight_names is finalization.populate_weight_names
    assert build.resolve_tied_weights is finalization.resolve_tied_weights


def test_iter_tree_orders_walker_wire_and_finalization(monkeypatch) -> None:
    resolved = _resolved()
    calls: list[str] = []

    original_walk = build.SpecTreeWalker.build_ir_tree
    original_wire = finalization.wire_parents_and_uids
    original_finalize = finalization.finalize_ir_tree

    def walk(self):
        calls.append("walk")
        return original_walk(self)

    def wire(tree):
        calls.append("wire")
        original_wire(tree)

    def finalize(tree):
        calls.append("finalize")
        original_finalize(tree)

    monkeypatch.setattr(build.SpecTreeWalker, "build_ir_tree", walk)
    monkeypatch.setattr(finalization, "wire_parents_and_uids", wire)
    monkeypatch.setattr(finalization, "finalize_ir_tree", finalize)

    tree = build.iter_tree(resolved)

    # `finalize_ir_tree` re-wires defensively; the boundary's required order
    # is walker → wire → finalize, with no consumer before that prefix.
    assert calls[:3] == ["walk", "wire", "finalize"]
    assert calls.count("wire") == 2
    node = tree.top_level[0]
    assert (node.name, node.uid, node.parent, node.weight_name) == \
        ("gain", 0, None, "gain")
    assert build.iter_tree(resolved) is tree


def test_wire_and_finalize_are_separate_repair_stages() -> None:
    resolved = _resolved()
    raw = build.SpecTreeWalker(resolved).build_ir_tree()
    tree = raw._tree
    node = tree.top_level[0]
    node.uid = -1
    node.weight_name = ""

    finalization.wire_parents_and_uids(tree)
    assert (node.uid, node.parent, tree._next_uid) == (0, None, 1)
    assert node.weight_name == ""

    finalization.finalize_ir_tree(tree)
    assert (node.uid, node.parent, node.weight_name) == (0, None, "gain")
    assert node.inputs_obj == ()

    snapshot = (node.uid, node.parent, node.inputs_obj, node.weight_name,
                node.tied_to, node.tied_to_uid, tree._next_uid,
                tree._construction_stage)
    finalization.wire_parents_and_uids(tree)
    finalization.finalize_ir_tree(tree)
    assert (node.uid, node.parent, node.inputs_obj, node.weight_name,
            node.tied_to, node.tied_to_uid, tree._next_uid,
            tree._construction_stage) == snapshot
    assert raw.finalize() is tree
    assert isinstance(tree, nodes.PublishedSpecIRTree)


def test_raw_tree_cannot_pose_as_finalized_public_tree() -> None:
    resolved = _resolved()
    raw = build.SpecTreeWalker(resolved).build_ir_tree()

    assert isinstance(raw, finalization.RawSpecIRTree)
    assert not isinstance(raw, nodes.SpecIRTree)
    assert not hasattr(raw, "top_level")

    # Even a caller that reaches the private wrapped tree cannot consume or
    # mutate it through the public tree boundary.
    with pytest.raises(TypeError, match="PublishedSpecIRTree"):
        nodes.iter_block_scopes(raw._tree)
    with pytest.raises(RuntimeError, match="SpecIRTree is not published"):
        raw._tree.make_node()
    with pytest.raises(RuntimeError, match="SpecIRTree is not published"):
        raw._tree.alloc_uid()
    from backend.arch.eval.program import Program
    with pytest.raises(TypeError, match="PublishedSpecIRTree"):
        Program(resolved=resolved, ir=raw._tree)
    resolved._spec_tree_ir_cache = raw._tree
    with pytest.raises(TypeError, match="unpublished SpecIRTree"):
        build.iter_tree(resolved)
    resolved._spec_tree_ir_cache = None

    tree = raw.finalize()
    assert isinstance(tree, nodes.PublishedSpecIRTree)
    assert tree._construction_stage == "finalized"
    assert (tree.stream_reads, tree.stream_read_forms,
            tree.stream_writes) == ({}, {}, {})
    scopes = list(nodes.iter_block_scopes(tree))
    assert any(scope.top_level is tree.top_level for scope in scopes)
    assert all(isinstance(scope, nodes.IRScopeView) for scope in scopes)
    assert not any(isinstance(scope, nodes.SpecIRTree) for scope in scopes)
    public_tree = build.iter_tree(resolved)
    assert public_tree._construction_stage == "finalized"
    assert build.iter_tree(resolved) is public_tree


def test_half_finalized_tree_cannot_enter_program() -> None:
    """A tree with structure but no stream schedule is not published."""
    from backend.arch.eval.program import Program

    resolved = _resolved()
    raw = build.SpecTreeWalker(resolved).build_ir_tree()

    finalization.wire_parents_and_uids(raw._tree)
    finalization.finalize_ir_tree(raw._tree)
    assert raw._tree._construction_stage == "structural"
    assert raw._tree.top_level[0].weight_name == "gain"

    with pytest.raises(TypeError, match="PublishedSpecIRTree"):
        Program(resolved=resolved, ir=raw._tree)

    tree = raw.finalize()
    assert tree._construction_stage == "finalized"
    assert tree.stream_writes == {}
    Program(resolved=resolved, ir=tree)


def test_program_rejects_a_tree_stand_in() -> None:
    from types import SimpleNamespace

    from backend.arch.eval.program import Program

    resolved = _resolved()
    with pytest.raises(TypeError, match="PublishedSpecIRTree"):
        Program(resolved=resolved, ir=SimpleNamespace())

    with pytest.raises(TypeError, match="created only by"):
        nodes.PublishedSpecIRTree()


def test_raw_tree_finalize_is_one_shot() -> None:
    resolved = _resolved()
    raw = build.SpecTreeWalker(resolved).build_ir_tree()

    published = raw.finalize()

    assert isinstance(published, nodes.PublishedSpecIRTree)
    assert published._construction_stage == "finalized"
    with pytest.raises(RuntimeError, match="one-shot"):
        raw.finalize()


def test_finalize_ir_tree_refuses_to_modify_a_published_tree() -> None:
    resolved = _resolved()
    tree = build.SpecTreeWalker(resolved).build_ir_tree().finalize()
    node = tree.top_level[0]
    node.uid = -1
    node.weight_name = "changed"

    with pytest.raises(RuntimeError, match="already finalized"):
        finalization.finalize_ir_tree(tree)

    assert (node.uid, node.weight_name) == (-1, "changed")


def test_program_rejects_scope_views_and_partial_same_type_trees() -> None:
    import copy

    from backend.arch.eval.program import Program

    resolved = _resolved()
    tree = build.SpecTreeWalker(resolved).build_ir_tree().finalize()
    scope = next(nodes.iter_block_scopes(tree))
    partial = nodes.SpecIRTree(
        top_level=tree.top_level, _construction_stage="finalized")

    with pytest.raises(TypeError, match="scope-local"):
        Program(resolved=resolved, ir=scope)
    with pytest.raises(TypeError, match="raw, partial"):
        Program(resolved=resolved, ir=partial)
    copied = copy.deepcopy(tree)
    assert isinstance(copied, nodes.PublishedSpecIRTree)
    Program(resolved=resolved, ir=copied)


def test_scope_iteration_has_one_explicit_input_type() -> None:
    """Raw, structural, partial, and scope-local trees are not scopes."""
    resolved = _resolved()
    raw = build.SpecTreeWalker(resolved).build_ir_tree()
    unpublished = build.SpecTreeWalker(resolved).build_ir_tree()._tree
    structural = copy.copy(raw._tree)
    finalization.wire_parents_and_uids(structural)
    finalization.finalize_ir_tree(structural)
    published = raw.finalize()
    scope = next(nodes.iter_block_scopes(published))
    partial = nodes.SpecIRTree(
        top_level=published.top_level, _construction_stage="finalized")

    for tree in (unpublished, structural, partial, scope):
        with pytest.raises(TypeError, match="PublishedSpecIRTree"):
            nodes.iter_block_scopes(tree)


def test_named_earlier_keeps_its_last_match_contract() -> None:
    class Layer:
        def __init__(self, name: str) -> None:
            self.name = name

    assert named_earlier([Layer("a"), Layer("b"), Layer("a")], "a") == 2
