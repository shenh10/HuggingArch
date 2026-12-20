"""The stack and occurrence index over a program's walk."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, Mapping, Optional, Sequence, Tuple

from backend.code_trace.memo import memo_property

from ...spec_tree import SpecIRNode
from .projections import WalkProjection

@dataclass(frozen=True)
class WalkIndex:
    """Which stack owns a node and where the walk evaluates it."""

    projection: WalkProjection

    @property
    def model_name(self) -> str:
        return self.projection.model_name

    @memo_property
    def stack_by_uid(self) -> Mapping[int, str]:
        """Which stack each node belongs to, including grafted root nodes."""
        out: Dict[int, str] = {}
        for stack in self.projection.stacks.value:
            for stage in stack.stages:
                _walk_stack(stage.roots, stack.name, out)
        # A node grafted at the model root after the stages were declared —
        # the collective layout materializes after an output head — is no
        # stage's root.  It belongs to the stack of the node it reads.
        for node in self.projection.top_level:
            if node.uid in out:
                continue
            producer = next((ref.src for ref in node.inputs_obj or ()
                             if ref.src is not None), None)
            if producer is not None and producer.uid in out:
                _walk_stack((node,), out[producer.uid], out)
        return MappingProxyType(out)

    @memo_property
    def occurrence_frames(self) -> Mapping[
            int, Tuple[int, Optional[SpecIRNode], SpecIRNode]]:
        """uid → (walk position, component parent, stage root)."""
        out: Dict[int, Tuple[int, Optional[SpecIRNode], SpecIRNode]] = {}

        def visit(nodes: Sequence[SpecIRNode], position: int,
                  parent: Optional[SpecIRNode],
                  root: Optional[SpecIRNode]) -> None:
            for node in nodes:
                top = node if root is None else root
                out[node.uid] = (position, parent, top)
                visit(node.children, position, node, top)

        for position, stage in enumerate(self.projection.stages.value):
            visit(stage.roots, position, None, None)
        return MappingProxyType(out)

    def occurrence_frame(self, uid: int) -> Tuple[
            int, Optional[SpecIRNode], SpecIRNode]:
        try:
            return self.occurrence_frames[uid]
        except KeyError as exc:
            raise LookupError(
                f"{self.model_name}: uid {uid} is no node a stage evaluates"
            ) from exc

    @memo_property
    def stage_positions(self) -> Mapping[int, int]:
        """Stage object identity → walk position."""
        return MappingProxyType({
            stage.identity: position
            for position, stage in enumerate(self.projection.stages.value)
        })

    def stage_iterations(self, position: int) -> Tuple[Optional[int], ...]:
        """The iterations the stage at `position` evaluates its nodes at."""
        return self.projection.stages.value[position].iterations

    def stored_layers(
            self, position: int,
            iterations: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """The stored layers the stage at `position` maps `iterations` to."""
        stage = self.projection.stages.value[position]
        if stage.stored_iterations is None:
            return iterations
        stored = dict(zip(stage.iterations, stage.stored_iterations,
                          strict=True))
        return tuple(stored[iteration] for iteration in iterations)


def _walk_stack(nodes: Sequence[SpecIRNode], stack: str,
                out: Dict[int, str]) -> None:
    for node in nodes:
        out[node.uid] = stack
        _walk_stack(node.children, stack, out)
