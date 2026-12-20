"""The mutable walk state gathered by one evaluator run.

`Walk` is deliberately short-lived: it collects the per-uid maps produced by
the evaluator recursion and owns the one place they become `Analysis` layers.
The evaluator remains the stateless traversal owner; this module owns the
result container and carry-reference contracts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import (
    Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple,
)

from .analysis import Analysis, OwnCopies
from .binding import Binding
from .dim import apply
from .layer import Layer
from .occurrence import Occurrence, Reference, ReferenceTable, Source
from .program import Program
from .scope import Carried
from .values import Cost, Shape


@dataclass(frozen=True)
class CarryEntry:
    """What formal 0 of a carrying stage reads (`_eval_link`): at each of
    its iterations, the previous iteration's exit — or, at the chain's
    first iteration, what the stack starts from (`start`). The exits are
    known once the whole chain has walked; `Walk.into_analysis` resolves
    this into the `Reference` the read is."""

    key: Tuple[str, str]
    iterations: Tuple[int, ...]
    start: Reference
    #: The model input the stack starts from, when this stage holds the
    #: chain's first iteration and the start is one.
    model_input: Optional[str] = None
    #: Whether this is a dynamic step loop's typed token carry.
    strict: bool = False
    #: Iterations at which a restart-each-pass loop re-enters with the
    #: value that entered pass 1.
    restarts: Tuple[int, ...] = ()
    #: That value's producer iteration (`-1` / None for the stack input).
    restart_entry: Optional[int] = None

    def resolve(self, exits: Sequence[Tuple[Tuple[int, ...], int]]
                ) -> Reference:
        chain = sorted((i, uid) for iterations, uid in exits
                       for i in iterations)
        order = [i for i, _uid in chain]
        producer = {i: uid for i, uid in chain}
        restarts = set(self.restarts)
        table = []
        for iteration in self.iterations:
            if iteration in restarts:
                if self.restart_entry is None or self.restart_entry < 0:
                    found = self.start.via("carry").at(iteration)
                else:
                    found = (
                        Source(Occurrence(producer[self.restart_entry],
                                          self.restart_entry),
                               "out", "carry"),)
            else:
                at = order.index(iteration)
                if at:
                    previous, uid = chain[at - 1]
                    found = (
                        Source(Occurrence(uid, previous), "out", "carry"),)
                else:
                    found = self.start.via("carry").at(iteration)
            table.append((iteration, found))
        return Reference(table=tuple(table), model_input=self.model_input)


@dataclass(frozen=True)
class PassEntry(CarryEntry):
    """What formal 1 of a looped stack's gate reads (`_eval_link`): at the
    gate's iteration after pass k, the carried value ENTERING pass k — the
    exit of iteration `entries[j]`, the one before the pass's first layer
    (`ExecutionSchedule.pass_entry`), or the stack's start when that is -1.
    Resolved against the walked chain, as `CarryEntry` is."""

    entries: Tuple[int, ...] = ()

    def resolve(self, exits: Sequence[Tuple[Tuple[int, ...], int]]
                ) -> Reference:
        producer = {i: uid for iterations, uid in exits for i in iterations}
        table = []
        for iteration, at in zip(self.iterations, self.entries, strict=True):
            if at < 0:
                found = self.start.via("carry").at(iteration)
            else:
                found = (Source(Occurrence(producer[at], at), "out",
                                "carry"),)
            table.append((iteration, found))
        return Reference(table=tuple(table), model_input=self.model_input)


def share(active: Any, stored: Any) -> Any:
    """`active / stored`, exact in both value domains.

    The copies a node holds and the copies that run are counts; the SHARE of
    itself a step runs is their quotient, and it is read as a number (a
    saturation fraction, a per-token weight demand). Kept exact — a
    `Fraction` where the walk is numeric, the quotient of the two expressions
    where it is symbolic — because the fraction is multiplied by byte counts
    before anything rounds.
    """
    return apply(lambda a, b: a / b, Fraction, active, stored)


@dataclass
class Walk:
    """The maps one run fills in, gathered into one object.

    Every one of these is `{uid: something the walk decided}`, they are all
    written by the same recursion, and they all become a `Layer` on the
    `Analysis` at the end. Passing them as seven positional dicts made the
    signature the reason not to add an eighth — which is how the per-node copy
    count came to be read back off the IR node instead of resolved here, where
    the binding that decides it is in scope.

    Mutable and short-lived, unlike everything else in this package: it exists
    between `run` entering and `run` returning, and `Analysis` is built from it.
    """

    costs: Dict[int, Cost] = field(default_factory=dict)
    shapes: Dict[int, Shape] = field(default_factory=dict)
    node_dims: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    # What a node's op rebinds in its own frame (`Analysis.node_rebinds`).
    node_rebinds: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    # The function constants each leaf's op takes, as its frame binds them.
    consts: Dict[int, Dict[str, float]] = field(default_factory=dict)
    formats: Dict[int, Any] = field(default_factory=dict)
    storage: Dict[int, Any] = field(default_factory=dict)
    # A tied node's own tensor the checkpoint ships anyway
    # (`tied_weight.checkpoint_copy`): `(stored tensors, formats)`, kept apart
    # from `storage` because serving never loads it.
    checkpoint_copies: Dict[int, Any] = field(default_factory=dict)
    # Physical copies of each node the model holds. Cumulative — block count
    # times every enclosing `repeat:` — and resolved against the frame's
    # binding, so a per-rank walk yields per-rank counts.
    instances: Dict[int, Any] = field(default_factory=dict)
    # The share of each node one token runs (`Analysis.active_share`).
    active_share: Dict[int, Any] = field(default_factory=dict)
    # Each node's own multipliers, of which the two above are products.
    own_copies: Dict[int, OwnCopies] = field(default_factory=dict)
    # Where each tensor LIVES, threaded along the same edges as its shape.
    # A second traversal answering this independently is free to disagree with
    # the first.
    states: Dict[int, Any] = field(default_factory=dict)
    # Port-granular view of `states` — see `Analysis.port_states`. BOTH maps
    # are written only through `set_state` and read only through `state_at`,
    # which is what keeps them one fact: the primary port mirrors into the
    # uid-keyed map every uid-keyed reader already uses, in the same call.
    port_states: Dict[Tuple[int, str], Any] = field(default_factory=dict)
    # What each primitive's physical kernel consumes.  Usually this is the
    # state after its edge transition; a persistent-state input may retain the
    # SSA edge only as logical identity while reading a separately placed
    # runtime buffer (see transition.InputRequirements).
    input_states: Dict[Tuple[int, int], Any] = field(default_factory=dict)
    kernel_shapes: Dict[int, Shape] = field(default_factory=dict)
    redistributes: List[Any] = field(default_factory=list)
    # What each op said about the cache it touches, in `CACHE_LEN` rather than
    # at this walk's cache length. Sparse — only the handful of ops per model
    # that declare a cardinality at all.
    cache_positions: Dict[int, Any] = field(default_factory=dict)
    # The substitution each node's FLOPs evaluation used — identity → value,
    # collected by `flops_from_shape`'s `record`. Display binds THIS table
    # rather than reconstructing the values afterwards.
    flops_bindings: Dict[int, Dict[Any, Any]] = field(default_factory=dict)
    # Same, for the params figure (`op.params(dims, ...)`) — the node's own
    # dim binding as evaluated.
    params_bindings: Dict[int, Dict[Any, Any]] = field(default_factory=dict)
    # How many KV positions each tensor holds, at this walk's cache length and
    # with it held free — `KVLength`, keyed on the node that produced the
    # tensor. `cache_positions` is what an op said; this is what its output
    # carries to whoever reads it, which is a different question the moment a
    # `kv_stream_concat` joins two KV streams into one.
    kv_lengths: Dict[int, Any] = field(default_factory=dict)
    # The nodes that read their keys through a per-query index list — a
    # selecting op's own pairs (`kv_pairs_per_step_fn`), or a
    # `kv_stream_concat` union's. Their kernels gather those rows query by
    # query (`traffic`); the pairs are the cached tensor's
    # (`CachedTensor.pairs`).
    gathered: Set[int] = field(default_factory=set)
    # A recurrent component's per-request state sizes, `{state name:
    # elements}` on the component's uid.
    cache_state: Dict[int, Any] = field(default_factory=dict)
    # How many times a step reads each of those states, `{state name: extent}`
    # on the component's uid (`reads:`, once when absent).
    cache_state_reads: Dict[int, Any] = field(default_factory=dict)
    # Inner stream values, keyed on the node that produced each: what a
    # `stream_out` of a node published. A reader takes the values of the
    # producers `Program.block_stream_reads` names for it; which producer that
    # is, is the reader's declaration, never this map's order.
    stream_values: Dict[int, Carried] = field(default_factory=dict)
    # The cache law each published inner stream carries, keyed on the node
    # that published it: the node whose op stated the length
    # (`KVLength.stated_by`; None for a union's) and whether the publishing
    # node is a cache entry (`_published_length`). What an isolated call of
    # a reader is handed with the stream (`op_ref.StreamLaw`).
    stream_laws: Dict[int, Tuple[Optional[int], bool]] = field(
        default_factory=dict)
    # In an isolated walk, the inner streams the component reads that the
    # model publishes to no layer of its call: seeded at their declared
    # shape, with no law (`_isolated_stream`).
    unpublished: Set[str] = field(default_factory=set)
    # What each reading template was seeded with, per stream, and the
    # producers it reads: a producer that publishes after the reader walked
    # is held to the seeded value (`Evaluator._publish_stream_outs`).
    stream_seeds: Dict[str, List[Tuple[FrozenSet[int], Carried, str]]] = \
        field(default_factory=dict)
    # Published appended streams: each element, in order. A stack that
    # appends writes them once all its stages have walked; a stream with no
    # elements is not published.
    appended: Dict[str, Tuple[Carried, ...]] = field(default_factory=dict)
    # Streams local to a stack: the value each carrying stack
    # (`StreamSpec.carries`) hands to its next stage, keyed by
    # `(declaring layer, stream name)` — two stacks that both call theirs
    # `hidden` hold two values.
    carried: Dict[Tuple[str, str], Carried] = field(default_factory=dict)
    # A stage's output as the stage hands it on — settled at the boundary by
    # `_closed` — keyed on the producing port. A later stage's node whose ref
    # resolved to that producer reads this, not the unsettled output: reading
    # the raw one re-prices the reduction the boundary already recorded.
    handed_on: Dict[Tuple[int, str], Carried] = field(default_factory=dict)
    # What each block stage binds its template's formals to, by block
    # invocation (`Program.blocks` ordinal) (`Analysis.stage_inputs`).
    stage_inputs: Dict[int, Tuple[Tuple[Any, ...], ...]] = field(
        default_factory=dict)
    # What each of those formals reads, as the walk bound it: a `Reference`,
    # or a carried stream's `CarryEntry` (`Analysis.stage_references`).
    stage_references: Dict[int, Tuple[Any, ...]] = field(default_factory=dict)
    # The appended streams' elements each block stage read (`read: each`),
    # by stream name (`Analysis.stage_elements`).
    stage_elements: Dict[int, Dict[str, Tuple[Any, ...]]] = field(
        default_factory=dict)
    # The frame each block stage's body ran in, by block invocation
    # (`Analysis.stage_frames`).
    stage_frames: Dict[int, Binding] = field(default_factory=dict)
    # What each node input reads, as the walk bound it: a `Reference`, or a
    # carried stream's `CarryEntry`, resolved once its chain has walked.
    input_references: Dict[Tuple[int, int], Any] = field(default_factory=dict)
    # How many inputs the walk bound per evaluated node.
    input_arity: Dict[int, int] = field(default_factory=dict)
    # Per carried stream (`Carry.key`), each stage's iterations and the node
    # its exit is.
    chain_exits: Dict[Tuple[str, str], List[Tuple[Tuple[int, ...], int]]] = \
        field(default_factory=dict)
    # Per stage name, the `(uid, port)` a later `inputs:` naming it reads:
    # its last iteration's exit.
    stage_outputs: Dict[str, Tuple[int, str]] = field(default_factory=dict)

    PRIMARY_PORT = "out"

    def set_state(self, uid: int, state: Any, *, port: str = "out") -> None:
        """The single write path for a node's distributed state.

        The primary port mirrors into `states[uid]` here — one call, so the
        uid-keyed view and the port-keyed view cannot disagree. A rule with
        port-granular states writes its secondary ports with `port=...`;
        a rule that only has one output writes the primary.
        """
        self.port_states[(uid, port)] = state
        if port == self.PRIMARY_PORT:
            self.states[uid] = state

    def state_at(self, uid: int, *, port: str = "out") -> Any:
        """The single read path — a port with no state of its own reads the
        producer's primary, which is what every secondary port used to
        do when the walk stored one state per node."""
        if (uid, port) in self.port_states:
            return self.port_states[(uid, port)]
        return self.states.get(uid)

    def into_analysis(self, program: Program, binding: Binding) -> "Analysis":
        """The maps, as layers over `program`.

        Here rather than at the end of `run` because the correspondence between
        a map and the layer it becomes is a fact about `Walk` — adding a map and
        forgetting to carry it out was a live possibility while `run` listed all
        eight by hand, and the count is the thing that grows.

        `roles` is read off the graph rather than out of a map: the walk does
        not decide a role, `iter_tree` already propagated it, so producing it
        here keeps the walk from carrying a ninth dict that only ever copies.
        """
        return Analysis(
            program=program,
            binding=binding,
            cost=Layer(program, self.costs),
            shapes=Layer(program, self.shapes),
            roles=Layer(program, {n.uid: n.role for n in program.nodes()
                                  if n.role}),
            storage=Layer(program, self.storage),
            formats=Layer(program, self.formats),
            checkpoint_copies=Layer(program, self.checkpoint_copies),
            node_dims=Layer(program, self.node_dims),
            node_rebinds=Layer(program, self.node_rebinds),
            consts=Layer(program, self.consts),
            instances=Layer(program, self.instances),
            active_share=Layer(program, self.active_share),
            own_copies=Layer(program, self.own_copies),
            states=Layer(program, self.states),
            port_states=dict(self.port_states),
            input_states=dict(self.input_states),
            kernel_shapes=Layer(program, self.kernel_shapes),
            cache_positions=Layer(program, self.cache_positions),
            gathered=frozenset(self.gathered),
            kv_lengths=Layer(program, self.kv_lengths),
            flops_bindings=Layer(program, self.flops_bindings),
            params_bindings=Layer(program, self.params_bindings),
            cache_state=Layer(program, self.cache_state),
            cache_state_reads=Layer(program, self.cache_state_reads),
            redistributes=tuple(self.redistributes),
            assumptions=(),
            appended={name: tuple((element.producer, element.state)
                                  for element in elements)
                      for name, elements in self.appended.items()},
            handed_states={value: closed.state
                           for value, closed in self.handed_on.items()},
            stage_inputs=dict(self.stage_inputs),
            stage_elements={index: dict(read)
                            for index, read in self.stage_elements.items()},
            stage_frames=dict(self.stage_frames),
            stage_references={
                index: tuple(
                    found.resolve(self.chain_exits[found.key])
                    if isinstance(found, CarryEntry) else found
                    for found in found_all)
                for index, found_all in self.stage_references.items()},
            input_references=ReferenceTable(
                program=program, arity=self.input_arity,
                references={
                    key: (found.resolve(self.chain_exits[found.key])
                          if isinstance(found, CarryEntry) else found)
                    for key, found in self.input_references.items()}),
            stage_outputs=dict(self.stage_outputs),
            stream_laws=dict(self.stream_laws),
        )
