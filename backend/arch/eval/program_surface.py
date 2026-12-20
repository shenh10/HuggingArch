"""The Program surface a fused view exposes.

`FusedProgram` is a view, not a rebuild: it answers the questions fusion
changes and forwards the rest to the program it wraps. This protocol is that
forwarding contract. It is deliberately not all of `Program`; a member appears
here only when a caller can reach it after a rewrite, so adding a call means
adding it to this one declaration rather than relying on reflection.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import (
    FrozenSet, Iterator, Mapping, NamedTuple, Optional, Protocol, Tuple, Union,
    runtime_checkable,
)

from ..spec_tree import PublishedSpecIRTree, SpecIRNode
from .binding import Binding
from .launch import FusedNode
from .node import Evaluable
from .occurrence import Occurrence, Source
from .program_index.contracts import Handoff, ModelInput
from .program_structure import (
    BlockTemplate, Contribution, ResolvedSpecSource, Stage, Stack,
)


# A post-walk graph holds authored IR nodes and the launches a rewrite grafted.
# Graph-facing queries take both shapes; authored-only projections stay
# narrow.
ProgramNode = Union[SpecIRNode, FusedNode]
ProgramValue = Union[Evaluable, FusedNode]


@dataclass(frozen=True)
class LookupSite:
    """One leaf's row gather, resolved to the graph (`Program.lookups`)."""

    ids: int
    table: int


class TiedRead(NamedTuple):
    """One tie of `Program.read_aliases`.

    `share` is the fraction of the stored tensor the reader's declared weight
    is, and `split` says whether the tie is split at load: the reader streams
    the piece the framework builds when it loads the checkpoint, not the
    stored tensor itself.
    """

    share: Fraction
    split: bool


@dataclass(frozen=True)
class WholeStreamPairing:
    """One reader that takes an appended stream's elements at once
    (`Program.whole_stream_pairings`), and how it holds them.

    `representation` is `history` — the elements as one `[B, S, m, D]`
    value along a history axis: the stack's own `read: all` readers, one
    row per derived group, and a model-level `op:` naming the stream with
    no `axis:` — or `concat`: the elements joined along `axis` into one
    tensor, by a later stack's `read: concat` (one row per reading node
    of each template) or a model-level `op:` that declares `axis:`.

    `reader_iterations` are the reading stack's iterations the row stands
    for (empty for a model-level op, which runs once). `visible` is how
    many elements the reader takes, m (all k for a whole read); `sources`
    are the iterations that appended them (`StreamSpec.writers`), in the
    order the reader holds them — the history's, or the join's positions
    — and `kind` says which end of those iterations they were appended at
    (`before` their entry, `after` their exit). `reader_uid` is the
    reading stage's first root for a history, the reading node for a
    join (the op itself at the model level). `through_uid` is the node a
    lowered join's reader reads the stream from (`Program.lowered`): the
    `concat`, or the crop of a single element; None for a history, a
    direct read, or a program not yet lowered.
    """

    stream: str
    writer_stack: str
    writer: str
    reader_stack: str
    reader: str
    reader_iterations: Tuple[int, ...]
    visible: int
    sources: Tuple[int, ...]
    kind: str
    reader_uid: int
    representation: str = "history"
    axis: Optional[int] = None
    through_uid: Optional[int] = None

    def element_ref(self, position: int) -> str:
        """The name a joined read's element `position` goes by in the
        lowered graph (`Program.lowered`): the input the walk binds to
        that element. Not a name any spec can write."""
        return f"{self.stream}[{position}]"


@runtime_checkable
class ProgramSurface(Protocol):
    """The explicit Program contract shared by a program and a fused view."""

    @property
    def ir(self) -> PublishedSpecIRTree: ...

    @property
    def resolved(self) -> ResolvedSpecSource: ...

    @property
    def architectures(self) -> Tuple[str, ...]: ...

    @property
    def base_binding(self) -> Binding: ...

    @property
    def blocks(self) -> Tuple[BlockTemplate, ...]: ...

    @property
    def contributions(self) -> Tuple[Contribution, ...]: ...

    @property
    def encoder_uids(self) -> FrozenSet[int]: ...

    @property
    def handoffs(self) -> Tuple[Handoff, ...]: ...

    def inner_streams_read_after_their_stack(
            self) -> Mapping[str, Mapping[str, Occurrence]]: ...

    @property
    def lookups(self) -> Mapping[int, LookupSite]: ...

    @property
    def model_inputs(self) -> Mapping[str, ModelInput]: ...

    @property
    def read_aliases(self) -> Mapping[int, Mapping[int, TiedRead]]: ...

    @property
    def stacks(self) -> Tuple[Stack, ...]: ...

    @property
    def walked_inputs(self) -> Mapping[str, ModelInput]: ...

    @property
    def walked_stack_names(self) -> FrozenSet[str]: ...

    @property
    def whole_stream_pairings(self) -> Tuple[WholeStreamPairing, ...]: ...

    def evaluating_stage(self, uid: int) -> Tuple[Stage, SpecIRNode]: ...

    def final_inner_stream(self, at: Tuple[int, ...],
                           name: str) -> Optional[Occurrence]: ...

    def in_zone(self, node: ProgramNode) -> bool: ...

    def language_nodes(self) -> Iterator[SpecIRNode]: ...

    def node_is_routed(self, node: ProgramNode) -> bool: ...

    def output_leaf(self, node: ProgramNode,
                    port: str = "out") -> Tuple[ProgramNode, str]: ...

    def stack_of(self, node: ProgramNode) -> str: ...

    def threads_loop(self, reader: int, source: Source) -> bool: ...

    @property
    def routed_uids(self) -> FrozenSet[int]: ...

    @property
    def dispatch_members(self) -> FrozenSet[int]: ...

    def nodes(self) -> Iterator[ProgramNode]: ...

    def walked_nodes(self) -> Iterator[ProgramNode]: ...

    def by_uid(self, uid: int) -> ProgramValue: ...

    def occurrence_layers(self, uid: int) -> Tuple[Optional[int], ...]: ...

    def block_of(self, uid: int) -> Optional[int]: ...

    def repeated_in(self, uid: int) -> Tuple[int, ...]: ...
