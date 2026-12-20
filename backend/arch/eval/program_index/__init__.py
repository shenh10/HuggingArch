"""A lazy, domain-owned read-only index over a walked program.

`Program` is the compatibility facade; `program_structure` owns the authored
spec projections callers name. This package owns the reverse indexes those
projections repeatedly rebuild. Each domain index reads only the facts named
by its projection, and `ProgramIndex` composes the structure owner's deferred
projection builder, asking for a domain only when one of its queries is used.  The
indexes never mutate the tree and hand out mapping views, so a consumer cannot
turn a cached query back into hidden program state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Optional, Tuple

from backend.code_trace.memo import memo_property

from ...spec_tree import SpecIRNode
from ..occurrence import Occurrence
from ..program_structure import ProgramProjectionBuilder
from .contracts import BlockTemplateLike, Handoff, ModelInput
from .graph import GraphIndex
from .projections import (
    GraphProjection, ScheduleProjection, StreamProjection, SurfaceProjection,
    WalkProjection,
)
from .stream import StreamIndex
from .surface import ModelSurfaceIndex, WalkedInputsIndex
from .walk import WalkIndex

__all__ = [
    "GraphIndex", "GraphProjection", "Handoff", "ModelInput",
    "ModelSurfaceIndex", "ProgramIndex", "ProgramProjectionBuilder",
    "ScheduleProjection", "StreamIndex", "StreamProjection",
    "SurfaceProjection", "WalkIndex", "WalkProjection", "WalkedInputsIndex",
]


@dataclass(frozen=True)
class ProgramIndex:
    """The compatibility facade over the domain-owned program indexes."""

    builder: ProgramProjectionBuilder

    @property
    def model_name(self) -> str:
        return self.builder.model_name

    @memo_property
    def graph_projection(self) -> GraphProjection:
        return self.builder.graph()

    @memo_property
    def walk_projection(self) -> WalkProjection:
        return self.builder.walk()

    @memo_property
    def stream_projection(self) -> StreamProjection:
        return self.builder.stream()

    @memo_property
    def surface_projection(self) -> SurfaceProjection:
        return self.builder.surface()

    @memo_property
    def schedule_projection(self) -> ScheduleProjection:
        return self.builder.schedule()

    @memo_property
    def graph_index(self) -> GraphIndex:
        return GraphIndex(projection=self.graph_projection)

    @memo_property
    def walk_index(self) -> WalkIndex:
        return WalkIndex(projection=self.walk_projection)

    @memo_property
    def stream_index(self) -> StreamIndex:
        return StreamIndex(projection=self.stream_projection,
                           graph=self.graph_index)

    @memo_property
    def surface_index(self) -> ModelSurfaceIndex:
        return ModelSurfaceIndex(projection=self.surface_projection,
                                 graph=self.graph_index)

    @memo_property
    def walked_inputs_index(self) -> WalkedInputsIndex:
        return WalkedInputsIndex(
            model_inputs=self.surface_index.model_inputs,
            schedule=self.schedule_projection,
        )

    # -- uid, block, stack, and occurrence lookup ------------------------

    def nodes(self) -> Iterator[SpecIRNode]:
        yield from self.graph_index.nodes()

    @property
    def node_by_uid(self) -> Mapping[int, SpecIRNode]:
        return self.graph_index.node_by_uid

    def node(self, uid: int) -> SpecIRNode:
        return self.graph_index.node(uid)

    @property
    def stack_by_uid(self) -> Mapping[int, str]:
        return self.walk_index.stack_by_uid

    @property
    def block_by_uid(self) -> Mapping[int, Optional[int]]:
        return self.graph_index.block_by_uid

    def block_of(self, uid: int) -> Optional[int]:
        return self.graph_index.block_of(uid)

    @property
    def occurrence_frames(self) -> Mapping[
            int, Tuple[int, Optional[SpecIRNode], SpecIRNode]]:
        return self.walk_index.occurrence_frames

    def occurrence_frame(self, uid: int) -> Tuple[
            int, Optional[SpecIRNode], SpecIRNode]:
        return self.walk_index.occurrence_frame(uid)

    @property
    def stage_positions(self) -> Mapping[int, int]:
        return self.walk_index.stage_positions

    def stage_iterations(self, position: int) -> Tuple[Optional[int], ...]:
        return self.walk_index.stage_iterations(position)

    def occurrence_layers(self, uid: int) -> Tuple[Optional[int], ...]:
        position, _parent, _root = self.occurrence_frame(uid)
        declared = self.node(uid).runs_at
        if declared is not None:
            return tuple(declared)
        return self.stage_iterations(position)

    def stored_layers(self, uid: int) -> Tuple[Optional[int], ...]:
        position, _parent, _root = self.occurrence_frame(uid)
        return self.walk_index.stored_layers(
            position, self.occurrence_layers(uid))

    # -- inner stream reads and writes ------------------------------------

    @property
    def stream_reads(self) -> Mapping[
            Tuple[Tuple[int, ...], int, str], Tuple[Tuple[int, ...], int]]:
        return self.stream_index.stream_reads

    @property
    def stream_writes(self) -> Mapping[
            Tuple[Tuple[int, ...], int, str], int]:
        return self.stream_index.stream_writes

    @property
    def stream_read_forms(self) -> Mapping[
            Tuple[Tuple[int, ...], int, str], str]:
        return self.stream_index.stream_read_forms

    def stream_origin(self, stack: Tuple[int, ...], layer: int,
                      name: str) -> Occurrence:
        return self.stream_index.stream_origin(stack, layer, name)

    @property
    def stream_seed_node_uids(self) -> frozenset[int]:
        return self.stream_index.stream_seed_node_uids

    @property
    def read_stream_names(self) -> frozenset[str]:
        return self.stream_index.read_stream_names

    def stream_writers(self, template: BlockTemplateLike) -> Mapping[
            str, Tuple[SpecIRNode, ...]]:
        return self.stream_index.stream_writers(template)

    @property
    def block_stream_reads(self) -> Mapping[
            int, Mapping[str, Tuple[int, ...]]]:
        return self.stream_index.block_stream_reads

    def block_stream_read(self, block: int) -> Mapping[str, Tuple[int, ...]]:
        return self.stream_index.block_stream_read(block)

    # -- model inputs and encoder handoffs -------------------------------

    @property
    def model_inputs(self) -> Mapping[str, ModelInput]:
        return self.surface_index.model_inputs

    def cut_align(self, name: str) -> Optional[Any]:
        return self.surface_index.cut_align(name)

    @property
    def walked_inputs(self) -> Mapping[str, ModelInput]:
        return self.walked_inputs_index.walked_inputs

    @property
    def handoffs(self) -> Tuple[Handoff, ...]:
        return self.surface_index.handoffs
