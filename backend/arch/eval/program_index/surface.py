"""The model-input and encoder-handoff index."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

from backend.code_trace.memo import memo_property

from ...ops import ProcessorStep
from ..dim import eval_dim_expr, value_of
from .contracts import Handoff, ModelInput
from .graph import GraphIndex
from .projections import ScheduleProjection, SurfaceProjection


@dataclass(frozen=True)
class ModelSurfaceIndex:
    """Model inputs and handoffs, independent of the walk schedule."""

    projection: SurfaceProjection
    graph: GraphIndex

    @memo_property
    def model_inputs(self) -> Mapping[str, ModelInput]:
        """The spec's `model_inputs:`, each with its reading encoder stack."""
        site = self.projection.component_inputs
        if site is not None:
            stack = site.stack
            return MappingProxyType({
                name: ModelInput(name=name, kind=None, width=None,
                                 stack=stack, shape=formal)
                for name, formal in zip(site.names, site.formals, strict=True)
            })
        out: Dict[str, ModelInput] = {}
        dims = dict(self.projection.dim_values)
        for name, entry in self.projection.declared_inputs.items():
            stack = self.projection.reader_stacks[name]
            least: Dict[str, Any] = {}
            if entry.kind == "audio":
                least = {entry.axes[1]: 1}
            align = self.cut_align(name)
            if align is not None:
                # A video's frames: at least one; its sides, as an image's,
                # whole resize factors.
                least = {axis: (1 if (entry.kind == "video"
                                      and axis == entry.axes[1])
                                else align)
                         for axis in entry.axes[1:]}
            out[name] = ModelInput(
                name=name, kind=entry.kind, width=entry.width,
                axes=tuple(entry.axes),
                fixed=MappingProxyType({
                    axis: eval_dim_expr(expr, dims)
                    for axis, expr in entry.fixed.items()
                }),
                per_item_of=entry.per_item_of, stack=stack,
                least=MappingProxyType(least), unmodeled=entry.unmodeled)
        return MappingProxyType(out)

    def cut_align(self, name: str) -> Optional[Any]:
        """The resize factor of the processor cut reading input `name`."""
        found = {value_of(node.dims["align"]) for node in self.graph.nodes()
                 if node.processor_step is ProcessorStep.CUT
                 and any(ref.src is None and ref.external_sid == name
                         for ref in node.inputs_obj or ())}
        if len(found) > 1:
            raise ValueError(
                f"model input {name!r} is cut into patches at resize factors "
                f"{sorted(map(str, found))}; one input is cut one way")
        return found.pop() if found else None

    @memo_property
    def handoffs(self) -> Tuple[Handoff, ...]:
        """Every edge from an encoder into the language model."""
        out: Dict[str, Handoff] = {}
        for edge in self.projection.encoder_edges:
            slots = (edge.reader.streams[edge.stream].prompt_slots
                     if edge.stream is not None
                     else edge.reader.slots_for(edge.name))
            out.setdefault(edge.name, Handoff(
                name=edge.name, stack=edge.stack, domain=slots.domain,
                defines=slots.defines,
                stream=edge.name in self.projection.stream_names))
        return tuple(out.values())


@dataclass(frozen=True)
class WalkedInputsIndex:
    """The model-input view filtered by one program's schedule."""

    model_inputs: Mapping[str, ModelInput]
    schedule: ScheduleProjection

    @memo_property
    def walked_inputs(self) -> Mapping[str, ModelInput]:
        """The model inputs this program's walk reads."""
        return MappingProxyType({
            name: entry
            for name, entry in self.model_inputs.items()
            if entry.unmodeled is None
            and (entry.stack in self.schedule.walked_stack_names
                 if entry.stack is not None
                 else self.schedule.walks_language_model)
        })
