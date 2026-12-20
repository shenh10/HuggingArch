"""The post-walk program facts an ``Analysis`` owns."""
from __future__ import annotations

from typing import (
    FrozenSet, Mapping, Optional, Protocol, Tuple, runtime_checkable,
)

from ..schema.spec import ArchSpec
from ..spec_tree import SpecIRNode
from .copies import CopyFactor
from .layer import Layer
from .program_structure import BlockTemplate
from .program_surface import ProgramSurface


@runtime_checkable
class AnalysisProgramSurface(ProgramSurface, Protocol):
    """The typed program surface carried by an analysis."""

    @property
    def spec(self) -> ArchSpec: ...

    def block_index(self, template: BlockTemplate) -> int: ...

    def stack_blocks(
        self, aux_kind: Optional[str] = None
    ) -> Tuple[BlockTemplate, ...]: ...

    def reads(self, node: SpecIRNode) -> FrozenSet[str]: ...

    @property
    def has_dispatch_zone(self) -> bool: ...

    def is_routed(self, uid: int) -> bool: ...

    def multiplicity(
        self,
        counts: Optional[Mapping[int, int]] = None,
        *,
        source_counts: Optional[Mapping[int, int]] = None,
    ) -> Layer[int]: ...

    @property
    def dynamic_step_node_uids(self) -> FrozenSet[int]: ...

    @property
    def copy_factors(self) -> Layer[Tuple[CopyFactor, ...]]: ...
