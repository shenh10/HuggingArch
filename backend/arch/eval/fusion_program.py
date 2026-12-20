"""The fused program view.

This module owns the delegation and placement semantics of a program whose
nodes were replaced by fused launches.  Matching lives in
`fusion_matching`, rewrite and rebasing live in `fusion_rewrite`, and `fusion`
remains their compatibility facade; the view that later layers consume lives
here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Sequence,
    Tuple,
)

from backend.code_trace.memo import memo_property

from ..schema.spec import ArchSpec
from .analysis_surface import AnalysisProgramSurface
from ..spec_tree import PublishedSpecIRTree, SpecIRNode
from .binding import Binding
from .copies import CopyFactor
from .launch import FusedNode
from .layer import Layer, Rewrite
from .occurrence import Occurrence, Source
from .program_index.contracts import Handoff, ModelInput
from .program_structure import (
    BlockTemplate, Contribution, ResolvedSpecSource, Stage, Stack,
)
from .program_surface import (
    LookupSite, ProgramNode, ProgramSurface, ProgramValue, TiedRead,
    WholeStreamPairing,
)


# -- what a match produced ------------------------------------------------

def routed_span(
    program: ProgramSurface, members: Sequence[ProgramNode]
) -> bool:
    """Whether a fusion span runs on dispatched tokens: its members agree
    (siblings share the zone), and a span that straddled the zone boundary
    would be a kernel no framework runs."""
    flags = {program.in_zone(m) for m in members}
    if len(flags) > 1:
        raise ValueError(
            f"fusion span {sorted(m.uid for m in members)!r} straddles the "
            "dispatch zone: some members are routed and some are not")
    return flags.pop() if flags else False


@dataclass(frozen=True)
class FusedProgram(ProgramSurface):
    """The program with some nodes replaced, as a view rather than a rebuild.

    Delegates the `ProgramSurface` it does not fuse to the program it wraps.
    Rebuilding a `SpecIRTree` would mean re-deriving adapter transparency,
    weight naming and multiplicity for nodes whose only change is that
    several of them are now one.
    """

    base: AnalysisProgramSurface
    fused: Tuple[FusedNode, ...] = ()
    absorbed: FrozenSet[int] = frozenset()
    #: This pass's rewrite: which runs of each node each of its launches
    #: took (`Rewrite.taken`), the one statement every run count here is
    #: read off.
    rewrite: Rewrite = field(default_factory=Rewrite)

    # -- explicit ProgramSurface ----------------------------------------
    #
    # These are the members callers actually reach through a fused view.
    # Keeping them explicit (rather than a reflective `__getattr__`) makes
    # the boundary auditable and keeps a typo on either side an error.

    @property
    def ir(self) -> PublishedSpecIRTree:
        return self.base.ir

    @property
    def resolved(self) -> ResolvedSpecSource:
        return self.base.resolved

    @property
    def architectures(self) -> Tuple[str, ...]:
        return self.base.architectures

    @property
    def base_binding(self) -> Binding:
        return self.base.base_binding

    @property
    def blocks(self) -> Tuple[BlockTemplate, ...]:
        return self.base.blocks

    @property
    def contributions(self) -> Tuple[Contribution, ...]:
        return self.base.contributions

    @property
    def encoder_uids(self) -> FrozenSet[int]:
        return self.base.encoder_uids

    @property
    def handoffs(self) -> Tuple[Handoff, ...]:
        return self.base.handoffs

    def inner_streams_read_after_their_stack(
            self) -> Mapping[str, Mapping[str, Occurrence]]:
        return self.base.inner_streams_read_after_their_stack()

    def language_nodes(self) -> Iterator[SpecIRNode]:
        return self.base.language_nodes()

    @property
    def lookups(self) -> Mapping[int, LookupSite]:
        return self.base.lookups

    @property
    def model_inputs(self) -> Mapping[str, ModelInput]:
        return self.base.model_inputs

    @property
    def read_aliases(self) -> Mapping[int, Mapping[int, TiedRead]]:
        return self.base.read_aliases

    @property
    def stacks(self) -> Tuple[Stack, ...]:
        return self.base.stacks

    @property
    def walked_inputs(self) -> Mapping[str, ModelInput]:
        return self.base.walked_inputs

    @property
    def walked_stack_names(self) -> FrozenSet[str]:
        return self.base.walked_stack_names

    @property
    def whole_stream_pairings(self) -> Tuple[WholeStreamPairing, ...]:
        return self.base.whole_stream_pairings

    def evaluating_stage(self, uid: int) -> Tuple[Stage, SpecIRNode]:
        return self.base.evaluating_stage(uid)

    def final_inner_stream(self, at: Tuple[int, ...],
                           name: str) -> Optional[Occurrence]:
        return self.base.final_inner_stream(at, name)

    def in_zone(self, node: ProgramNode) -> bool:
        return self.base.in_zone(node)

    def node_is_routed(self, node: ProgramNode) -> bool:
        return self.base.node_is_routed(node)

    def output_leaf(self, node: ProgramNode,
                    port: str = "out") -> Tuple[ProgramNode, str]:
        return self.base.output_leaf(node, port)

    def stack_of(self, node: ProgramNode) -> str:
        if isinstance(node, FusedNode):
            home = self.base.by_uid(node.home)
            if not isinstance(home, (SpecIRNode, FusedNode)):
                raise TypeError(
                    f"fused node {node.uid} has home {node.home!r}, which is "
                    "not a post-walk program node"
                )
            return self.base.stack_of(home)
        return self.base.stack_of(node)

    @property
    def spec(self) -> ArchSpec:
        return self.base.spec

    def block_index(self, template: BlockTemplate) -> int:
        return self.base.block_index(template)

    def stack_blocks(
        self, aux_kind: Optional[str] = None
    ) -> Tuple[BlockTemplate, ...]:
        return self.base.stack_blocks(aux_kind)

    def reads(self, node: SpecIRNode) -> FrozenSet[str]:
        return self.base.reads(node)

    @property
    def has_dispatch_zone(self) -> bool:
        return self.base.has_dispatch_zone

    def is_routed(self, uid: int) -> bool:
        return uid in self.routed_uids

    def multiplicity(
        self,
        counts: Optional[Mapping[int, int]] = None,
        *,
        source_counts: Optional[Mapping[int, int]] = None,
    ) -> Layer[int]:
        return self.base.multiplicity(
            counts, source_counts=source_counts
        ).rebase_counts(self.rewrite, self)

    @property
    def dynamic_step_node_uids(self) -> FrozenSet[int]:
        return self.base.dynamic_step_node_uids

    @property
    def copy_factors(self) -> Layer[Tuple[CopyFactor, ...]]:
        return self.base.copy_factors

    def threads_loop(self, reader: int, source: Source) -> bool:
        return self.base.threads_loop(reader, source)

    @memo_property
    def routed_uids(self) -> FrozenSet[int]:
        """The base's `Program.routed_uids`, and each fused kernel whose
        origins run on dispatched tokens (a span cannot straddle the zone,
        `routed_span`)."""
        return self._with_fused(self.base.routed_uids)

    @memo_property
    def dispatch_members(self) -> FrozenSet[int]:
        """The base's `Program.dispatch_members`, and each fused kernel that
        absorbed one: a launch that took a dispatch boundary in is one."""
        return self._with_fused(self.base.dispatch_members)

    def _with_fused(self, members: FrozenSet[int]) -> FrozenSet[int]:
        return members | frozenset(
            fused.uid for fused in self.fused
            if any(uid in members for uid in fused.origins))

    def nodes(self) -> Iterator[ProgramNode]:
        """The base's nodes in its order, the absorbed ones left out and each
        fused kernel standing where it runs: once its first member's turn
        has come and every tensor it reads from outside the span has been
        written. A consumer that reads the order as a schedule (activation
        liveness) sees a launch between its producers and its readers,
        not after the whole layer."""
        return iter(self._order)

    @memo_property
    def _order(self) -> Tuple[ProgramNode, ...]:
        """`nodes`, placed once: the program is frozen, and every later
        fusion pass wraps it and asks again (a chain of passes would
        otherwise re-place every pass beneath on every ask)."""
        return tuple(self._placed())

    def _placed(self) -> Iterator[ProgramNode]:
        order = list(self.base.nodes())
        slots = self._slots(order)
        by_slot: Dict[int, List[Tuple[int, int, FusedNode]]] = {}
        for fused in self.fused:
            slot, depth = slots[fused.uid]
            by_slot.setdefault(slot, []).append((depth, fused.uid, fused))
        for index, node in enumerate(order):
            if node.uid not in self.absorbed:
                yield node
            for _depth, _uid, fused in sorted(by_slot.get(index, ()),
                                              key=lambda row: row[:2]):
                yield fused

    def _slots(
        self, order: Sequence[ProgramNode]
    ) -> Dict[int, Tuple[int, int]]:
        """Fused uid -> `(slot, depth)`: the base position it follows, and
        how many fused kernels of this pass it reads through at that slot
        (a reader after its producer). The slot is the later of its first
        member's position and the end of each outside producer it reads —
        a component producer ends at its last descendant, an absorbed one
        at the kernel that absorbed it."""
        index = {node.uid: i for i, node in enumerate(order)}
        end = dict(index)
        for i, node in enumerate(order):
            parent = node.parent
            while parent is not None and parent.uid in end:
                end[parent.uid] = max(end[parent.uid], i)
                parent = parent.parent
        # Origin -> its kernel, this pass's and every earlier pass's (an
        # earlier pass's members are gone from `order`; its kernel stands
        # in it).
        owner: Dict[int, int] = {}
        program: ProgramSurface = self
        while isinstance(program, FusedProgram):
            for fused in program.fused:
                for uid in fused.origins:
                    owner.setdefault(uid, fused.uid)
            program = program.base
        mine = {fused.uid: fused for fused in self.fused}
        slots: Dict[int, Tuple[int, int]] = {}

        def done(uid: int) -> Tuple[int, int]:
            if uid in mine:
                return slot_of(mine[uid])
            if uid in end and uid not in self.absorbed:
                return end[uid], -1
            if uid in owner:
                return done(owner[uid])
            raise ValueError(f"fused program has no position for uid {uid}")

        def slot_of(fused: FusedNode) -> Tuple[int, int]:
            if fused.uid not in slots:
                # A launch across a seam runs where the reading iteration
                # starts it: its previous-iteration members ran a layer
                # earlier, and their position says nothing of this one.
                slot = min(index[uid] for uid in fused.origins
                           if uid not in fused.previous_iteration)
                depth = 0
                for ref in fused.inputs_obj:
                    if ref.src is None:
                        continue
                    at, through = done(ref.src.uid)
                    if at > slot:
                        slot, depth = at, through + 1
                    elif at == slot:
                        depth = max(depth, through + 1)
                slots[fused.uid] = (slot, depth)
            return slots[fused.uid]

        for fused in self.fused:
            slot_of(fused)
        return slots

    def walked_nodes(self) -> Iterator[ProgramNode]:
        """`nodes` of the walked stacks: a kernel fuses walked nodes only."""
        return iter(self._walked)

    @memo_property
    def _walked(self) -> Tuple[ProgramNode, ...]:
        walked = {node.uid for node in self.base.walked_nodes()}
        mine = {fused.uid for fused in self.fused}
        return tuple(node for node in self.nodes()
                     if node.uid in walked or node.uid in mine)

    def by_uid(self, uid: int) -> ProgramValue:
        node = self._fused_by_uid.get(uid)
        return self.base.by_uid(uid) if node is None else node

    @memo_property
    def _fused_by_uid(self) -> Dict[int, FusedNode]:
        """This pass's kernels by uid, the first of a repeated one."""
        out: Dict[int, FusedNode] = {}
        for node in self.fused:
            out.setdefault(node.uid, node)
        return out

    def occurrence_layers(self, uid: int) -> Tuple[Optional[int], ...]:
        """The iterations a node runs at, read off this pass's one statement
        of which runs it took (`Rewrite.taken`): a launch's own, a node a
        launch took only some runs of the ones it has left, and any other
        node as before."""
        if uid in self.rewrite.taken:
            return _ordered(self.rewrite.iterations(uid))
        if self.rewrite.partly(uid):
            return _ordered(frozenset(self.base.occurrence_layers(uid))
                            - self.rewrite.taken_at(uid))
        return self.base.occurrence_layers(uid)

    def block_of(self, uid: int) -> Optional[int]:
        """A fused kernel runs in the layer its home ran in
        (`FusedNode.home`) — the reading iteration's, for a launch across a
        seam; a match never spans two block invocations otherwise."""
        for node in self.fused:
            if node.uid == uid:
                return self.base.block_of(node.home)
        return self.base.block_of(uid)

    def repeated_in(self, uid: int) -> Tuple[int, ...]:
        """And it repeats as they did — a match never spans two repeat
        scopes either, so its home origin answers for all of them."""
        for node in self.fused:
            if node.uid == uid:
                return self.base.repeated_in(node.home)
        return self.base.repeated_in(uid)


def _ordered(iterations: Iterable[Optional[int]]) -> Tuple[Optional[int], ...]:
    return tuple(sorted(iterations, key=lambda it: (it is None, it or 0)))
