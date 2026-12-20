"""Focused contracts for the read-only `ProgramIndex` query surface."""
from __future__ import annotations

import ast
import subprocess
import sys
from dataclasses import fields, replace
from inspect import getclosurevars
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Tuple

import pytest

from backend.arch.eval.occurrence import Occurrence
from backend.arch.eval.program import BlockStage, Handoff, Program, Stage
from backend.arch.eval.program_index import (
    GraphIndex, ModelSurfaceIndex, StreamIndex, WalkIndex, WalkedInputsIndex,
)
from backend.arch.eval.program_index.projections import (
    BlockProjection, ComponentInputsProjection, EncoderEdgeProjection,
    GraphProjection, ScheduleProjection, StackProjection, StreamProjection,
    SurfaceProjection, StageProjection, WalkProjection,
)
from backend.arch.eval.program_structure import (
    ProgramProjectionBuilder, ProgramStructure,
)
from backend.arch.spec_tree import SpecIRNode, SpecIRTree
from tests.snapshots import resolve_snapshot, shared_program


def _stacks_by_uid(program: Program) -> Dict[int, str]:
    out: Dict[int, str] = {}

    def visit(nodes: Tuple[SpecIRNode, ...], stack: str) -> None:
        for node in nodes:
            out[node.uid] = stack
            visit(node.children, stack)

    for stack in program.stacks:
        for stage in stack.stages:
            visit(stage.roots, stack.name)
    return out


def _blocks_by_uid(program: Program) -> Dict[int, int]:
    return {
        node.uid: index
        for index, template in enumerate(program.blocks)
        for node in template.nodes()
    }


def _occurrence_frames(program: Program) -> Dict[
        int, Tuple[int, Any, SpecIRNode]]:
    out: Dict[int, Tuple[int, Any, SpecIRNode]] = {}

    def visit(nodes: Tuple[SpecIRNode, ...], position: int,
              parent: Any, root: SpecIRNode | None) -> None:
        for node in nodes:
            top = node if root is None else root
            out[node.uid] = (position, parent, top)
            visit(node.children, position, node, top)

    stages = (stage for stack in program.walk_stacks
              for stage in stack.walk_order())
    for position, stage in enumerate(stages):
        visit(stage.roots, position, None, None)
    return out


def test_uid_stack_block_and_occurrence_indexes_match_the_walk() -> None:
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")
    index = program.index
    nodes = tuple(program.nodes())

    assert tuple(index.nodes()) == nodes
    assert index.node_by_uid == {node.uid: node for node in nodes}
    assert all(index.node(node.uid) is node for node in nodes)
    assert index.stack_by_uid == _stacks_by_uid(program)
    assert index.block_by_uid == _blocks_by_uid(program)
    assert index.occurrence_frames == _occurrence_frames(program)


def test_index_maps_are_read_only_and_not_found_is_named() -> None:
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")
    index = program.index

    with pytest.raises(TypeError):
        index.node_by_uid[999] = next(iter(index.node_by_uid.values()))
    with pytest.raises(TypeError):
        index.block_stream_reads[0]["new_stream"] = (999,)
    with pytest.raises(TypeError):
        program.model_inputs["pixel_values"].least["img_h"] = 1

    with pytest.raises(LookupError, match="uid 999999 is no node"):
        index.node(999999)
    with pytest.raises(KeyError, match="uid 999999 is no node"):
        program.by_uid(999999)
    with pytest.raises(IndexError, match="block 999 is no block invocation"):
        index.block_stream_read(999)


def test_stream_read_write_and_block_queries_come_from_one_index() -> None:
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")
    index = program.index

    assert index.stream_reads == program.ir.stream_reads
    assert index.stream_writes == program.ir.stream_writes
    assert index.stream_read_forms == program.ir.stream_read_forms
    assert index.read_stream_names == frozenset(
        name for _stack, _layer, name in program.ir.stream_reads)
    assert index.stream_seed_node_uids == frozenset(
        uid for (_stack, layer, _name), uid in program.ir.stream_writes.items()
        if layer == -1)

    for (stack, layer, name), at in program.ir.stream_reads.items():
        origin = index.stream_origin(stack, layer, name)
        assert origin == Occurrence(
            program.ir.stream_writes[(*at, name)],
            None if at[1] == -1 else at[1],
        )

    template = next(t for t in program.blocks if t.layer_indices)
    owner = template.meta.iteration_owner
    layers = set(template.layer_indices)
    expected_writers: Dict[str, Dict[int, None]] = {}
    for (stack, layer, name), uid in program.ir.stream_writes.items():
        if stack == owner and layer in layers:
            expected_writers.setdefault(name, {})[uid] = None
    assert index.stream_writers(template) == {
        name: tuple(program.by_uid(uid) for uid in uids)
        for name, uids in expected_writers.items()
    }
    assert program.stream_writers(template) == index.stream_writers(template)

    block = next(i for i, t in enumerate(program.blocks)
                 if t.layer_indices)
    template = program.blocks[block]
    owner = template.meta.iteration_owner
    expected_reads: Dict[str, Dict[int, None]] = {}
    for stack, layer, name in program.ir.stream_reads:
        if stack == owner and layer in set(template.layer_indices):
            expected_reads.setdefault(name, {})
    for name, producers in expected_reads.items():
        for layer in template.layer_indices:
            key = (owner, layer, name)
            if key in program.ir.stream_reads:
                at = program.ir.stream_reads[key]
                producers[program.ir.stream_writes[(*at, name)]] = None
    assert index.block_stream_read(block) == {
        name: tuple(producers)
        for name, producers in expected_reads.items()
    }
    assert program.block_stream_reads(block) == index.block_stream_read(block)


def test_model_input_and_handoff_queries_keep_the_program_surface() -> None:
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")
    index = program.index

    assert program.model_inputs == index.model_inputs
    assert program.walked_inputs == index.walked_inputs
    assert set(program.walked_inputs) == {"input_ids"}
    assert program.model_inputs["pixel_values"].least == {
        "img_h": 14, "img_w": 14}

    encoded = program.encoding("vision")
    assert set(encoded.walked_inputs) == {"pixel_values"}
    assert encoded.model_inputs["pixel_values"] == program.model_inputs[
        "pixel_values"]

    expected = (Handoff(name="vision", stack="vision",
                        domain="pixel_values", defines=True, stream=False),)
    assert program.handoffs == index.handoffs == expected


def test_facade_is_lazy_and_domain_dependencies_are_bounded() -> None:
    """One domain's query does not pay for another domain's projection."""
    snapshot = "deepseek-ai/DeepSeek-V4.1-Flash"
    resolved = resolve_snapshot(snapshot)
    ir = Program.of(resolved).ir

    def fresh() -> Program:
        return Program.of(resolved, ir=ir)

    def materialized(program: Program) -> set[str]:
        return set(program.__dict__)

    # Detached projections derive block, stack, and walk facts from `ir`,
    # `spec`, and the schedule.  Using an index query therefore does not have
    # to cache any of `Program`'s authored compatibility views.
    authored_keys = {"blocks", "stacks", "walk_stacks",
                     "walked_stack_names"}

    program = fresh()
    assert program.index.model_name == program.spec.name
    assert not hasattr(program.index, "source")
    assert materialized(program).isdisjoint(authored_keys)

    program = fresh()
    assert program.index.stream_reads == ir.stream_reads
    assert materialized(program).isdisjoint(authored_keys)

    program = fresh()
    uid = next(node.uid for node in ir.top_level)
    assert program.index.node(uid).uid == uid
    assert materialized(program).isdisjoint(authored_keys)

    program = fresh()
    assert program.index.stack_by_uid
    assert materialized(program).isdisjoint(authored_keys)

    program = fresh()
    assert "input_ids" in program.index.model_inputs
    assert materialized(program).isdisjoint(authored_keys)

    program = fresh()
    assert program.index.handoffs
    assert materialized(program).isdisjoint(authored_keys)

    program = fresh()
    assert program.index.stage_positions
    assert materialized(program).isdisjoint(authored_keys)
    assert "_walk_sequence" not in materialized(program)
    # The walk projection owns its own detached stage facts; it does not need
    # the graph domain's uid reverse index.
    assert "_by_uid" not in materialized(program)


def test_domain_indexes_compose_into_the_program_facade() -> None:
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")
    index = program.index

    assert index.graph_index.node_by_uid == index.node_by_uid
    assert index.walk_index.occurrence_frames == index.occurrence_frames
    assert index.stream_index.stream_reads == index.stream_reads
    assert index.surface_index.handoffs == index.handoffs


def test_domain_indexes_consume_explicit_projections_not_program() -> None:
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")
    index = program.index
    domains = (
        index.graph_index, index.walk_index, index.stream_index,
        index.surface_index, index.walked_inputs_index,
    )

    assert isinstance(index.graph_index.projection, GraphProjection)
    assert isinstance(index.walk_index.projection, WalkProjection)
    assert isinstance(index.stream_index.projection, StreamProjection)
    assert isinstance(index.surface_index.projection, SurfaceProjection)
    assert isinstance(index.schedule_projection, ScheduleProjection)
    for domain in domains:
        assert "source" not in {field.name for field in fields(domain)}
        assert all(
            not isinstance(getattr(domain, field.name), Program)
            for field in fields(domain)
        )


def test_projection_factories_and_lazy_values_have_no_program_backdoor() -> None:
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")
    index = program.index

    factories = (
        index.builder.graph, index.builder.walk, index.builder.stream,
        index.builder.surface, index.builder.schedule,
    )
    lazy_values = (
        index.graph_projection.blocks,
        index.walk_projection.stacks,
        index.walk_projection.stages,
        index.stream_projection.blocks,
    )

    for factory in factories:
        assert not hasattr(factory, "__self__")
        captured = getclosurevars(factory)
        assert all(
            value is not program
            for scope in (captured.globals, captured.nonlocals)
            for value in scope.values())

    for lazy in lazy_values:
        assert not hasattr(lazy.build, "__self__")
        captured = getclosurevars(lazy.build)
        assert all(
            value is not program
            for scope in (captured.globals, captured.nonlocals)
            for value in scope.values())


def test_program_index_consumes_the_structure_owner() -> None:
    """The index no longer calls `Program`'s static structure builders."""
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")

    assert program.index.builder is program._structure.projection_builder
    assert not hasattr(program.index, "spec")
    assert {field.name for field in fields(ProgramStructure)} == {
        "resolved", "ir", "schedule"}
    assert {field.name for field in fields(ProgramProjectionBuilder)} == {
        "model_name", "graph", "walk", "stream", "surface", "schedule"}
    assert "spec" not in {
        field.name for field in fields(ProgramProjectionBuilder)}

    root = Path(__file__).resolve().parents[4]
    structure_source = (root / "backend/arch/eval/program_structure.py").read_text()
    structure_tree = ast.parse(structure_source)
    assert not any(
        node.id == "Program"
        for node in ast.walk(structure_tree)
        if isinstance(node, ast.Name))
    assert not any(
        node.id == "Any"
        for node in ast.walk(structure_tree)
        if isinstance(node, ast.Name))

    program_source = (root / "backend/arch/eval/program.py").read_text()
    program_tree = ast.parse(program_source)
    program_class = next(
        node for node in ast.walk(program_tree)
        if isinstance(node, ast.ClassDef) and node.name == "Program")
    program_methods = {
        node.name for node in program_class.body if isinstance(node, ast.FunctionDef)}
    assert not {
        "_block_templates", "_stacks_for", "_walk_stacks_for",
        "_block_projection_values", "_stack_projection_values",
        "_walk_stage_projection_values", "_stage_projection_values",
        "_stage_projection", "_surface_projection_values",
    } & program_methods


def test_program_structure_is_importable_without_program_index() -> None:
    """The structure owner must not depend on its consumer package."""
    root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        [sys.executable, "-c", "import backend.arch.eval.program_structure"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_program_projection_compatibility_import_paths() -> None:
    """The old projection-module import path remains available."""
    result = subprocess.run(
        [sys.executable, "-c", (
            "from backend.arch.eval.program_index.projections import "
            "ProgramProjectionBuilder; print(ProgramProjectionBuilder.__name__)"
        )],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ProgramProjectionBuilder"


def test_program_structure_owns_the_published_ir_boundary() -> None:
    """Direct construction cannot bypass `Program`'s IR publication check."""
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")

    for tree in (SpecIRTree(), SimpleNamespace()):
        with pytest.raises(TypeError, match="ProgramStructure requires"):
            ProgramStructure(resolved=program.resolved, ir=tree)

    structure = ProgramStructure(
        resolved=program.resolved, ir=program.ir, schedule=program.schedule)
    assert structure.blocks == program.blocks


def test_domain_projection_inputs_are_named_and_closed() -> None:
    """The projection dataclasses are the visible input face of each index."""
    expected = {
        BlockProjection: {"nodes", "iteration_owner", "layer_indices"},
        ComponentInputsProjection: {"names", "stack", "formals"},
        EncoderEdgeProjection: {"reader", "name", "stream", "stack"},
        GraphProjection: {"model_name", "top_level", "blocks"},
        ScheduleProjection: {"walked_stack_names", "walks_language_model"},
        StackProjection: {"name", "stages"},
        StageProjection: {
            "identity", "roots", "iterations", "stored_iterations"},
        StreamProjection: {
            "stream_reads", "stream_read_forms", "stream_writes", "blocks"},
        SurfaceProjection: {
            "component_inputs", "dim_values", "declared_inputs",
            "reader_stacks", "stream_names", "encoder_edges"},
        WalkProjection: {"model_name", "top_level", "stacks", "stages"},
    }

    for projection, names in expected.items():
        assert {field.name for field in fields(projection)} == names
        assert not names & {"program", "spec", "resolved", "source"}


def test_stage_projection_is_narrow_and_carries_no_stage_object() -> None:
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")
    index = program.index

    assert {field.name for field in fields(StageProjection)} == {
        "identity", "roots", "iterations", "stored_iterations"}
    stack_stages = (
        stage
        for stack in index.walk_projection.stacks.value
        for stage in stack.stages)
    projected_stages = (*stack_stages, *index.walk_projection.stages.value)
    assert projected_stages
    for stage in projected_stages:
        assert isinstance(stage, StageProjection)
        for field in fields(StageProjection):
            value = getattr(stage, field.name)
            assert not isinstance(value, (Program, Stage))


def test_walk_queries_answer_the_authored_program_equivalently() -> None:
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")
    index = program.index
    authored_stages = tuple(
        stage for stack in program.walk_stacks
        for stage in stack.walk_order())

    assert tuple(
        stage.identity for stage in index.walk_projection.stages.value
    ) == tuple(id(stage) for stage in authored_stages)
    assert tuple(
        stage.iterations for stage in index.walk_projection.stages.value
    ) == tuple(program.stage_iterations(stage) for stage in authored_stages)

    for position, stage in enumerate(authored_stages):
        assert program.walk_position(stage) == position

    for uid in index.occurrence_frames:
        node = program.by_uid(uid)
        position, _parent, root = index.occurrence_frame(uid)
        assert program.evaluating_stage(uid) == (
            authored_stages[position], root)
        declared = node.runs_at
        expected_iterations = (
            tuple(declared) if declared is not None
            else program.stage_iterations(authored_stages[position]))
        assert program.occurrence_layers(uid) == expected_iterations
        assert index.occurrence_layers(uid) == expected_iterations

        expected_stored = expected_iterations
        stage = authored_stages[position]
        if isinstance(stage, BlockStage):
            meta = stage.template.meta
            if meta.stored_indices is not None:
                stored = dict(zip(meta.layer_indices, meta.stored_indices,
                                  strict=True))
                expected_stored = tuple(
                    stored[i] for i in expected_iterations)
        assert program.stored_layers(uid) == expected_stored
        assert index.stored_layers(uid) == expected_stored


def test_program_walk_stacks_share_the_structure_cache() -> None:
    """`Program` is a compatibility view, not a second walk-stack owner."""
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")

    assert program.walk_stacks is program._structure.walk_stacks


def test_declared_stream_read_forms_come_from_the_projection() -> None:
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")
    index = program.index
    assert index.stream_read_forms == program.ir.stream_read_forms

    block = next(i for i, template in enumerate(program.blocks)
                 if template.layer_indices)
    template = program.blocks[block]
    owner = template.meta.iteration_owner
    declared = program.declared_stream_reads(block)
    for name, (form, _rows) in declared.items():
        layer = next(layer for layer in template.layer_indices
                     if (owner, layer, name) in program.ir.stream_reads)
        assert form == index.stream_read_forms[(owner, layer, name)]


def test_explicit_projection_values_answer_the_same_queries() -> None:
    program = shared_program("deepseek-ai/DeepSeek-V4.1-Flash")
    index = program.index

    graph = GraphIndex(projection=replace(index.graph_index.projection))
    walk = WalkIndex(projection=replace(index.walk_index.projection))
    stream = StreamIndex(projection=replace(index.stream_index.projection),
                         graph=graph)
    surface = ModelSurfaceIndex(
        projection=replace(index.surface_index.projection), graph=graph)
    walked = WalkedInputsIndex(
        model_inputs=surface.model_inputs,
        schedule=replace(index.schedule_projection))

    assert graph.node_by_uid == index.node_by_uid
    assert walk.occurrence_frames == index.occurrence_frames
    assert walk.stage_positions == index.stage_positions
    assert stream.stream_reads == index.stream_reads
    assert stream.block_stream_reads == index.block_stream_reads
    assert surface.model_inputs == index.model_inputs
    assert surface.handoffs == index.handoffs
    assert walked.walked_inputs == index.walked_inputs
