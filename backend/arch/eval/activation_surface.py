"""The narrow program surface activation-edge evaluation consumes.

`ProgramSurface` is the forwarding contract a fused view exposes to every
post-rewrite consumer. Activation edges do not need that whole surface: they
join leaf occurrences, block ownership, walk order, and producer ports. This
protocol names only those members, so an activation-edge change cannot
quietly reach into the program's `ir`, `resolved`, or authored `spec`.
"""
from __future__ import annotations

from typing import Any, Iterator, Optional, Protocol, Tuple, runtime_checkable


@runtime_checkable
class ActivationProgramSurface(Protocol):
    """The program facts needed to name activation edges."""

    @property
    def blocks(self) -> Tuple[Any, ...]: ...

    def occurrence_layers(self, uid: int) -> Tuple[Optional[int], ...]: ...

    def block_of(self, uid: int) -> Optional[int]: ...

    def output_leaf(self, node: Any,
                    port: str = "out") -> Tuple[Any, str]: ...

    def walked_nodes(self) -> Iterator[Any]: ...
