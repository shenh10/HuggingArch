"""The inner-stream index and its block projections."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, FrozenSet, Mapping, Tuple

from backend.code_trace.memo import memo_property

from ..occurrence import Occurrence
from ...spec_tree import STACK_ENTRY, SpecIRNode
from .contracts import BlockTemplateLike
from .graph import GraphIndex
from .projections import StreamProjection


@dataclass(frozen=True)
class StreamIndex:
    """Inner-stream reads, writes, and their per-block projections."""

    projection: StreamProjection
    graph: GraphIndex

    @property
    def stream_reads(self) -> Mapping[
            Tuple[Tuple[int, ...], int, str], Tuple[Tuple[int, ...], int]]:
        """The IR's read table, exposed read-only."""
        return MappingProxyType(self.projection.stream_reads)

    @property
    def stream_writes(self) -> Mapping[
            Tuple[Tuple[int, ...], int, str], int]:
        """The IR's write table, exposed read-only."""
        return MappingProxyType(self.projection.stream_writes)

    @property
    def stream_read_forms(self) -> Mapping[
            Tuple[Tuple[int, ...], int, str], str]:
        """Each read's declared `reads_from` value, exposed read-only."""
        return MappingProxyType(self.projection.stream_read_forms)

    def stream_origin(self, stack: Tuple[int, ...], layer: int,
                      name: str) -> Occurrence:
        """The occurrence whose output a layer reads as stream `name`."""
        at = self.stream_reads[(stack, layer, name)]
        return Occurrence(self.stream_writes[(*at, name)],
                          None if at[1] == STACK_ENTRY else at[1])

    @memo_property
    def stream_seed_node_uids(self) -> FrozenSet[int]:
        """Model-level nodes named by an inner stream's `seed`."""
        return frozenset(uid for (_stack, layer, _name), uid
                         in self.stream_writes.items()
                         if layer == STACK_ENTRY)

    @memo_property
    def read_stream_names(self) -> FrozenSet[str]:
        """The inner streams some layer reads."""
        return frozenset(name for _stack, _layer, name in self.stream_reads)

    def stream_writers(self, template: BlockTemplateLike) -> Mapping[
            str, Tuple[SpecIRNode, ...]]:
        """Per stream a template writes, the body nodes that publish it."""
        owner = template.meta.iteration_owner
        layers = set(template.layer_indices)
        out: Dict[str, Dict[int, None]] = {}
        for (stack, layer, name), uid in self.stream_writes.items():
            if stack == owner and layer in layers:
                out.setdefault(name, {})[uid] = None
        return MappingProxyType({
            name: tuple(self.graph.node(uid) for uid in uids)
            for name, uids in out.items()
        })

    @memo_property
    def block_stream_reads(self) -> Mapping[
            int, Mapping[str, Tuple[int, ...]]]:
        """Per block, every inner stream it reads and each producer."""
        out: Dict[int, Dict[str, Tuple[int, ...]]] = {}
        for block, template in enumerate(self.projection.blocks.value):
            owner = template.iteration_owner
            layers = set(template.layer_indices)
            rows: Dict[str, Dict[int, None]] = {}
            for stack, layer, name in self.stream_reads:
                if stack == owner and layer in layers:
                    rows.setdefault(name, {})
            for name, producers in rows.items():
                for layer in template.layer_indices:
                    if (owner, layer, name) in self.stream_reads:
                        producers[
                            self.stream_origin(owner, layer, name).uid
                        ] = None
            out[block] = {
                name: tuple(producers)
                for name, producers in rows.items()
            }
        return MappingProxyType({
            block: MappingProxyType(reads)
            for block, reads in out.items()
        })

    def block_stream_read(self, block: int) -> Mapping[str, Tuple[int, ...]]:
        blocks = self.projection.blocks.value
        if not 0 <= block < len(blocks):
            raise IndexError(
                f"block {block} is no block invocation "
                f"(0..{len(blocks) - 1})")
        return self.block_stream_reads[block]
