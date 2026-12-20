"""The uid and block-invocation index over a program graph."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterator, Mapping, Optional, Sequence

from backend.code_trace.memo import memo_property

from ...spec_tree import SpecIRNode
from .projections import GraphProjection


@dataclass(frozen=True)
class GraphIndex:
    """Tree identity and block ownership, independent of the walk."""

    projection: GraphProjection

    @property
    def model_name(self) -> str:
        return self.projection.model_name

    def nodes(self) -> Iterator[SpecIRNode]:
        """Every IR node, top-level entries then block bodies, depth-first."""
        yield from _depth_first(self.projection.top_level)
        for block in self.projection.blocks.value:
            yield from block.nodes

    @memo_property
    def node_by_uid(self) -> Mapping[int, SpecIRNode]:
        return MappingProxyType({node.uid: node for node in self.nodes()})

    def node(self, uid: int) -> SpecIRNode:
        """The node with tree-unique `uid`, with one clear not-found error."""
        try:
            return self.node_by_uid[uid]
        except KeyError as exc:
            raise LookupError(
                f"{self.model_name}: uid {uid} is no node in the program "
                "graph") from exc

    @memo_property
    def block_by_uid(self) -> Mapping[int, Optional[int]]:
        return MappingProxyType({
            node.uid: index
            for index, block in enumerate(self.projection.blocks.value)
            for node in block.nodes
        })

    def block_of(self, uid: int) -> Optional[int]:
        return self.block_by_uid.get(uid)


def _depth_first(nodes: Sequence[SpecIRNode]) -> Iterator[SpecIRNode]:
    for node in nodes:
        yield node
        yield from _depth_first(node.children)
