"""The KV cache — per cached tensor, as a function of the cache length.

Why this is not a per-token scalar
----------------------------------
The cache is the one footprint that is not linear in the sequence, and writing
it as `per_token_bytes x s_kv` assumes it is. Three of the four classes in the
shipped corpus break that assumption, and each breaks it differently:

    dense MLA / GQA     s_kv                        positions, per token
    sliding window      Min(s_kv, s_window)         stops growing at the window
    time-compressed     ceil(s_kv / m)              grows m times slower
    linear / SSM        1                           a fixed matrix, s_kv-independent

A single scalar can only carry the first. The other three come out as the dense
answer scaled — for a 4K window at 128K context, 32x too large — and the error
is invisible in a total because it is the right shape of number.

So the unit here is the TENSOR, not the layer: `Cache` holds one `CachedTensor`
per node the component declared, each with its own positions law and its own
dtype, and a byte count is that list summed at a length. A hybrid layer that
caches an SWA `kv_concat` alongside a compressed latent is then not a special
case — it is two entries whose laws differ, which is what it is.

Where the laws come from
------------------------
`OpSpec.kv_positions_per_query_fn` / `kv_storage_positions_per_query_fn`, which
the ops already declare beside the `flops_fn` counting the same positions. The
walk records them per node in `CACHE_LEN` (see `Analysis.cache_positions`); this
module only decides WHICH op speaks for a given cached tensor, in four steps:

    1. the node's own op, if it declares a law
    2. its output op, if the node is a sub-component
    3. an op that CONSUMES it — a windowed `kv_concat` has no law of its own,
       and the window belongs to the score that reads it
    4. the component's anchor — the main attention score, for every cache whose
       nodes all share one cardinality

Read and stored fall back independently, because an op may describe one side and
not the other, and defaulting the silent side to the other one is how a DSA cache
would come to be billed at its top-K read instead of the full cache it keeps.

A law describes how many positions are kept, never how wide one is. The width
of a row is read off the tensor's named axes (`_per_position_elements`): a
compressor emitting one row per complete window of `m` tokens has a sequence
axis of `floor(s_ctx/m)`, still an axis made of `s_ctx`, so the row is the same
product of the other axes whether the tensor compresses or evicts.

The quant-scale laws
--------------------
A quantised cache costs its data plus its scales, and the scales are not a flat
overhead: a format distributes them per tensor / per channel (static, billed
once — `CachedTensor.static_scale_bytes`) or per token-head, per channel
group, per tile (dynamic, riding each stored position). A dynamic scale is part
of the position it rides: `CachedTensor.position_bytes` is data plus dynamic
scales, and every byte figure — `bytes_at`, stored or read, and everything
summed from it — multiplies that one size, never the data alone. The format is the tensor's own (`CachedTensor.format`, a
`cache_formats.CacheFormat`): the precision profile's choice for its slot
kind, else the format the spec declares, else the model's dtype unscaled.
The structure the scales distribute over is the walk's: each `CachedTensor`
carries its channel axis's extent (`inner`) and the rows beside it (`rows`),
both read off one shape. A windowed tensor's scales then stop at its window
because they multiply its own `positions`, not because a consumer remembered
to cap them.

What is deliberately absent
---------------------------
A `kv_window` summary field, and any other per-layer scalar standing in for the
list. Reading a window off a summary is how a component whose real window was
declared per node came to report a 64K window it does not have, and the summary
cannot represent the hybrid layer at all. The list is the representation; a
consumer that wants one number asks for one AT a length.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import (Any, Dict, FrozenSet, List, Optional,
                    Mapping, Sequence, Tuple)

import sympy as sp

from .. import cache_families
from ..activation_formats import ACTIVATION_FORMATS
from .dim import (algebra, eval_dim_expr, names_of, same_law,
                  substitute, value_of)
from ..block_synthesis import binding_of
from ..cache_formats import CacheFormat
from ..precision_profile import PrecisionError
from .layer import Layer
from .node import Identified
from .occurrence import Occurrence
from .op_ref import KVPositions
from .program import BlockStage
from .refusal import SpecRefusal
from .values import CACHE_LEN, Extent, product
from .cache_contracts import Cache, CacheGeometry, CachedTensor
from .cache_access import (AccessAnalysis, CacheRef as CacheRef,
                           KVAccess as KVAccess, _ReadTrace as _ReadTrace,
                           borrowed_by_call as borrowed_by_call,
                           borrowed_reads as borrowed_reads,
                           kv_access as kv_access,
                           live_covered as live_covered,
                           live_covered_by_call as live_covered_by_call,
                           owned_by_call as owned_by_call,
                           owned_in_subtree as owned_in_subtree,
                           resident as resident)
from .cache_context import (ContextAnalysis, ContextBranch as ContextBranch,
                            ContextCoverage as ContextCoverage,
                            ContextProgram, ResidentRecord,
                            ContextSpanGap as ContextSpanGap,
                            EdgePort as EdgePort,
                            KVPartLineage as KVPartLineage,
                            KVPartSpec as KVPartSpec,
                            KVRowSchema as KVRowSchema,
                            _per_position_elements, _row_split,
                            _join_positional as _join_positional,
                            _coverage_law as _coverage_law,
                            context_span_gaps as context_span_gaps,
                            context_sources as context_sources,
                            covered_context_source as covered_context_source,
                            is_view as is_view,
                            materialized as materialized,
                            producer_fresh_rows as producer_fresh_rows)


def positions_at(law: Any, cache_len: int) -> int:
    """A KV law evaluated at one cache length. Failure raises, never falls back."""
    length = int(cache_len)
    if law is None:
        return length
    expr = law if isinstance(law, sp.Basic) else algebra(law)
    result = substitute(expr, CACHE_LEN, length)
    try:
        return int(value_of(result))
    except (TypeError, ValueError) as exc:
        leftover = sorted(names_of(result))
        raise ValueError(
            f"KV law {law!r} still free in {leftover} "
            f"after substituting cache length {length}"
        ) from exc


# -- derivation ---------------------------------------------------------------


def derive(
    analysis: Any,
    *,
    geometry: Optional[CacheGeometry] = None,
) -> Layer[Cache]:
    """`Layer[Cache]` over every component that declares one.

    Keyed on the COMPONENT's uid rather than on the cached nodes', because the
    cache is a property of the attention layer: two of its nodes share one
    window, a sub-component's cache belongs to the parent that invoked it, and a
    recurrent state has no node at all.
    """
    entries, absorbed = _per_call(analysis, geometry)
    # A sub-component's cache belongs to the layer that invoked it and is
    # already among that layer's tensors. Leaving it keyed on its own uid as
    # well would double every byte of it — and the sub-caches are the sparse
    # indexers, which is where an unexplained factor of two is least visible.
    return Layer(analysis.program, {uid: entry for uid, entry in entries.items()
                                    if uid not in absorbed})


def by_call(analysis: Any) -> Layer[Cache]:
    """What each component call keeps, sub-components included.

    The entries `derive` counts from, before it keys a sub-component's cache on
    the layer that invoked it: a question about the sub-component itself — what
    DSv4's indexer keeps — is asked of its own call, and reads the same tensors
    named from it.
    """
    entries, _absorbed = _per_call(analysis, None)
    return Layer(analysis.program, entries)


def _per_call(
    analysis: Any,
    geometry: Optional[CacheGeometry],
) -> Tuple[Dict[int, Cache], set]:
    """Every component call's own cache, and the calls whose cache a parent
    already holds among its tensors."""
    program = analysis.program
    shapes = analysis.shapes if geometry is None else geometry.shapes
    states = analysis.cache_state if geometry is None else geometry.state_shapes
    if geometry is not None:
        if shapes.program is not program or states.program is not program:
            raise ValueError(
                "cache geometry belongs to a different Program than its Analysis"
            )
        declared = analysis.cache_state.values
        if (set(states.values) != set(declared)
                or any(set(states.values[uid]) != set(declared[uid])
                       for uid in declared)):
            raise ValueError(
                "cache geometry must project every recurrent state exactly once"
            )
    positions_over = (
        _sequence_shard(analysis)
        if geometry is None else geometry.positions_over
    )
    out: Dict[int, Cache] = {}
    absorbed: set = set()
    for node in program.language_nodes():
        if not node.children:
            continue
        entry = _of_component(
            analysis,
            node,
            absorbed,
            shapes=shapes,
            state_shapes=states,
            positions_over=positions_over,
        )
        if entry is not None and entry.tensors:
            out[node.uid] = entry
    precision = analysis.resolved_precision
    for uid, entry in out.items():
        node = program.by_uid(uid)
        stack = program.stack_of(node)
        out[uid] = replace(entry, tensors=tuple(
            replace(t, format=bind_format(
                precision.cache_format(t.kind, stack, t.declared),
                analysis, node))
            for t in entry.tensors))
    return out, absorbed


def bind_format(fmt: CacheFormat, analysis: Any,
                node: Identified) -> CacheFormat:
    """`fmt` with an unquantised tail's channel count resolved in the frame
    the walk bound for the component that keeps the tensor."""
    if fmt.tail is None or not isinstance(fmt.tail.channels, str):
        return fmt
    frame = analysis.node_dims.get(node) or {}
    return fmt.bound(int(value_of(eval_dim_expr(fmt.tail.channels, frame))))


def identity(program: Any, node: Any) -> Optional[Cache]:
    """Family and compute flavor of this call, without geometry.

    `derive` fills tensors. Classification reads `label` / `variant` here.
    Those two were copied onto the IR node at emit; this does not
    `get_block` / `program.component`.
    """
    del program
    label = node.kv_label
    variant = node.attn_variant
    if label is None and variant is None:
        return None
    return Cache(
        component=int(node.uid),
        label=label,
        variant=variant,
    )


def cache_of_component(analysis: Any, name: str) -> Optional[Cache]:
    """This component's `Cache` on an already-isolated analysis, or None.

    Returns the derived `Cache` (with owned tensors) when present; otherwise
    falls back to `identity(program, call)` so a component with a declared
    cache family and zero owned slots (such as a cross-layer borrowed
    attention) keeps its `label`/`variant` identity with empty `tensors=()`.
    Returns None when the component declares neither owned slots nor cache
    identity. Does not peek the recipe graph to decide emptiness.
    """
    call = next((node for node in analysis.program.nodes()
                 if node.children
                 and binding_of(analysis.program.spec, node.op, name)), None)
    if call is None:
        return None
    entry = derive(analysis).get(call)
    if entry is not None:
        return entry
    return identity(analysis.program, call)


def of_component(analysis: Any, name: str) -> Tuple[CachedTensor, ...]:
    """Cached tensors of one component on an already-isolated analysis.

    A full-model `derive` absorbs a library indexer into the attention that
    invoked it. Axioms judge the component's own `kv_cached:` declaration, so
    the caller runs it as a one-stage model — `analyze_isolated`, the same
    isolation `project_block` uses — whose block calls it once, and this is
    `derive`'s entry for that call. Capacity still reads `derive` on the real
    walk; this is that walk, on one component.
    """
    program = analysis.program
    call = next((node for node in program.nodes()
                 if node.children
                 and binding_of(program.spec, node.op, name)), None)
    if call is None:
        raise ValueError(
            f"isolating {name!r} produced a program that does not call it; "
            f"its cache cannot be read and must not be counted as empty")
    if not call.kv_cached and not call.kv_states:
        return ()
    entry = derive(analysis).get(call)
    return entry.tensors if entry is not None else ()


def _state_carriers(component: Identified) -> Dict[str, Any]:
    """State name → the child node declared to carry it."""
    by_name = {child.name: child for child in component.children}
    return {e.state: by_name[e.carrier] for e in component.kv_states}


def state_carrier_uids(analysis: Any) -> FrozenSet[int]:
    """The nodes carrying a recurrent state, by uid. A kernel rewrite that
    absorbs one must keep its shape: the state's per-rank axes are projected
    through it, each following the carrier's kernel axis of the same
    identity (`layout.physical_cache`)."""
    program = analysis.program
    return frozenset(
        carrier.uid
        for uid in analysis.cache_state.values
        for carrier in _state_carriers(program.by_uid(uid)).values())


def cached_node_uids(program: Any) -> FrozenSet[int]:
    """The producing tensors of every `cache.entries` declaration, by uid.

    Same resolution `derive` uses for `CachedTensor.node`: a declared child
    that is itself a cached component contributes *its* producing tensors
    (the CSA `indexer` keeps compressed keys inside; its output is a list
    of positions and is not a cache); a child with no cache of its own is
    the tensor, even when that child is a wrapper — GQA publishes V as
    `v_split_heads`, and that is the name `attn_apply` reads. Callers
    that need "which nodes are the cache" — the write endpoint, traffic
    seeds, fusion preserve — read this set, not the declaration names.
    The names are lookup keys into the graph.

    A graph rewrite must keep these nodes shape-readable: fused qk-rope
    may swallow `k_pe_rope`, but the cache the fused kernel writes is
    unchanged, and `derive` still has to bill it.
    """
    out: set = set()
    for node in program.language_nodes():
        if node.children:
            out.update(_producing_uids(program, node))
    return frozenset(out)


def _producing_uids(program: Any, node: Any) -> set:
    """Uids `derive` would put on `CachedTensor.node` for this component.

    Recurses through a declared child that has its own cache; stops at a
    child that does not. The declared child is the identity even when it
    is a wrapper — geometry is read off its output leaf elsewhere. Must
    stay in lockstep with `_of_component`'s inner/declared split — the
    identity test in `test_eval_cache.py` is the join.
    """
    if not node.children:
        return set()
    declared = list(node.kv_cached)
    if not declared:
        return set()
    by_name = {c.name: c for c in node.children}
    out: set = set()
    for name in declared:
        child = by_name.get(name)
        if child is None:
            continue
        inner = _producing_uids(program, child)
        if inner:
            out.update(inner)
        else:
            out.add(child.uid)
    return out


def _of_component(
    analysis: Any,
    node: Identified,
    absorbed: Optional[set] = None,
    *,
    shapes: Layer[Any],
    state_shapes: Layer[Any],
    positions_over: int,
) -> Optional[Cache]:
    program = analysis.program
    declared = list(node.kv_cached)
    state = state_shapes.get(node)
    if not declared and state is None:
        return None

    entries = {entry.name: entry for entry in node.kv_entries}
    overrides = _declared_formats(analysis, entries.values())
    by_name = {c.name: c for c in node.children}
    anchor = _anchor(analysis, node)
    tensors: List[CachedTensor] = []

    for name in declared:
        child = by_name.get(name)
        if child is None:
            raise MissingCachedNode(
                f"{node.op!r} declares `cache.entries`: [{name!r}] and has no "
                f"such node — the declaration names the graph, so one of the "
                f"two is a typo. Present: {sorted(by_name)}"
            )
        # A cached entry that is itself a component with a cache contributes
        # that component's own tensors: DSv4's indexer keeps a separate
        # compressed-key buffer that is reachable from nowhere else, since the
        # indexer's only output is a list of positions.
        inner = _of_component(
            analysis,
            child,
            absorbed,
            shapes=shapes,
            state_shapes=state_shapes,
            positions_over=positions_over,
        )
        if inner is not None and inner.tensors:
            if absorbed is not None:
                absorbed.add(child.uid)
            # A format the caller wrote on this entry is the default for every
            # tensor of the sub-cache that does not carry its own: the
            # indexer stores its compressor's latent at fp8, while the
            # compressor's fp32 states keep theirs. The entry's kind is what
            # the sub-cache's per-token tensors hold HERE — the compressor's
            # pooled rows are an index key under the indexer — and its states
            # keep their own kinds.
            tensors.extend(
                CachedTensor(node=t.node, name=f"{name}.{t.name}",
                             elements=t.elements,
                             declared=t.declared if t.declared is not None
                             else overrides.get(name),
                             kind=t.kind if t.recurrent
                             else entries[name].kind,
                             stored=t.stored, read=t.read, pairs=t.pairs,
                             inner=t.inner,
                             rows=t.rows, positions_over=t.positions_over,
                             recurrent=t.recurrent)
                for t in inner.tensors)
            continue
        law = _law_for(analysis, node, child, anchor)
        # Identity is the declared child. A wrapper has no axes of its
        # own — `v_split_heads` publishes `permute` — so the row width
        # and the channel split are read off the leaf.
        geometry = child
        if child.children:
            leaf, _port = program.output_leaf(child)
            if shapes.get(leaf) is not None:
                geometry = leaf
        elements = _per_position_elements(geometry, shapes=shapes)
        if elements is None:
            raise MissingCachedNode(
                f"{node.op}.{name} (op={child.op!r}) is declared cached and the "
                f"walk resolved no shape for it, so there is no row to bill. "
                f"Skipping it would drop a whole tensor out of the cache and "
                f"leave a model that still fits in memory."
            )
        inner, rows = _row_split(shapes.get(geometry).out)
        tensors.append(CachedTensor(
            node=child.uid, name=name, elements=elements,
            declared=overrides.get(name),
            kind=entries[name].kind,
            stored=law.stored if law.stored is not None else CACHE_LEN,
            read=law.read if law.read is not None else CACHE_LEN,
            pairs=law.pairs,
            inner=inner, rows=rows,
            positions_over=positions_over,
        ))

    carriers = _state_carriers(node)
    reads = analysis.cache_state_reads.values.get(node.uid) or {}
    for name, axes in (state or {}).items():
        # A recurrent state is billed once per request and does not grow, which
        # is the whole of what makes a linear-attention layer cheap at long
        # context. No output in the graph IS the state, so it is named for
        # what it is and kept at the node declared to carry it. Its size and
        # its rows × innermost axis come from the axes it declares.
        inner, rows = _row_split(axes)
        tensors.append(CachedTensor(
            node=carriers[name].uid, name=name,
            elements=product(axes),
            declared=overrides.get(name),
            kind=entries[name].kind,
            stored=sp.Integer(1), read=reads.get(name, sp.Integer(1)),
            inner=inner, rows=rows,
            positions_over=1,
            recurrent=True,
        ))

    return Cache(
        component=node.uid, tensors=tuple(tensors),
        label=node.kv_label,
        variant=node.attn_variant,
        persists=_persists(program, node),
    )


def _declared_formats(analysis: Any, entries: Any
                      ) -> Dict[str, CacheFormat]:
    """Slot name → the format its cache entry declares, resolved against
    this checkpoint (`CacheEntry.declared_format`): a named or spelled-out
    `format:`, a dtype as written, a config binding to the field's value,
    `?? model` to the precision the model states for its own tensors.
    Slots that declare none are absent: they ship at the model's dtype."""
    program = analysis.program
    config = program.resolved.config

    def model_dtype() -> Optional[str]:
        return analysis.resolved_precision.model_dtype

    out: Dict[str, CacheFormat] = {}
    for entry in entries:
        fmt = entry.declared_format(config, model_dtype)
        if fmt is not None:
            out[entry.name] = fmt
    return out


def _sequence_shard(analysis: Any) -> int:
    """How many ranks the deployment spreads cache positions over.

    Prefer the layout rule's cache family — that is the DCP group the
    walk actually carried. No rule, or no cache family, is one rank.
    """
    rule = analysis.rule
    family = None if rule is None else rule.cache_family
    if family is None:
        return 1
    return max(1, int(family.group_size))


def _persists(program: Any, node: Identified) -> bool:
    """Whether the stack this component sits in keeps its cache between steps.

    The backbone does. A head that predicts from the backbone's hidden state
    does, and `Stack.reads_hidden_state` is already the question "does it read
    that state" — answered by whether the stack names a node it attaches to.
    An encoder reads an image or a waveform, names nothing, and so neither
    reads that state nor persists anything.
    """
    name = program.stack_of(node)
    for stack in program.stacks:
        if stack.name == name:
            return not stack.is_aux or stack.reads_hidden_state
    return True


# -- who reads and writes the cache ------------------------------------------


def main_port(port: Optional[str]) -> str:
    """A ref's port with the main output spelled one way ("" for `out`)."""
    return "" if port in (None, "", "out") else port


@dataclass(frozen=True)
class Run:
    """One run of a reader's input (`Edges.runs`): the iteration the reader
    runs at; the iteration of the node whose input this is at that run
    (`at` — the reader's own, or for a launch the iteration of the member
    whose input it carries, which a launch across a seam ran a layer
    earlier); the occurrence of the walked writer read there; and the node
    that writes that occurrence now with the port it publishes it on."""

    iteration: Optional[int]
    at: Optional[int]
    written: Any
    node: Any
    port: str


class Edges:
    """What each node input of a graph reads, for the cache and traffic
    derivations.

    An input with an edge (`src`) reads the node the edge names: the graph's
    own edge — the tree's, or one a rewrite drew (a fused node's input, a
    collective spliced in before its reader) — except an edge onto an
    encoder's handed-over output, which the walk reads as free. An input
    that names a tensor
    — a component formal, a stage, a stream — has no edge in the graph; it
    reads what the walk bound to it (`Analysis.input_reference`): the
    producing nodes over the reading stage's iterations, in iteration
    order. Across a rewrite, a fused node's named input is the input of the
    member it carries (`Rewrite.inputs`), and a producer the rewrite
    absorbed is the node that absorbed it. Nothing is resolved by name
    here."""

    def __init__(self, analysis: Any, program: Any = None,
                 rewrite: Any = None) -> None:
        self.analysis = analysis
        self.program = analysis.program if program is None else program
        self.rewrite = analysis.rewrite if rewrite is None else rewrite
        self._table = analysis.reference_table
        self._walked_uids = frozenset(
            node.uid for node in self._table.program.nodes())

    def covers(self, node: Identified) -> bool:
        """Whether `node` runs in this analysis: the walk evaluated it, or a
        rewrite made it (a fused node, a collective spliced in). A node of
        the walked program the walk did not evaluate — an encoder's, in the
        language model's step — reads nothing here."""
        return (self._table.covers(node.uid)
                or node.uid not in self._walked_uids)

    def sources(self, reader: Identified, index: int
                ) -> Tuple[Identified, ...]:
        """The nodes input `index` of `reader` reads."""
        seen: Dict[int, Identified] = {}
        for node, _port in self.reads(reader, index):
            seen.setdefault(node.uid, node)
        return tuple(seen.values())

    def reads(self, reader: Identified, index: int
              ) -> Tuple[Tuple[Identified, str], ...]:
        """`(node, port)` for each tensor input `index` of `reader` reads —
        `sources` with the producer's output port ("" for the main one),
        for a question about one output of a node that publishes several."""
        ref = tuple(reader.inputs_obj or ())[index]
        if ref.src is not None:
            # An encoder's output the language model reads is handed over
            # (`Program.handed_exits`): nothing this walk produced it.
            if ref.src.uid in self._table.program.handed_exits:
                return ()
            return ((ref.src, main_port(ref.port)),)
        found: Dict[Tuple[int, str], Identified] = {}
        for run in self.runs(reader, index):
            found.setdefault((run.node.uid, run.port), run.node)
        return tuple((node, port) for (_uid, port), node in found.items())

    def port_read(self, reader: Identified, index: int,
                  producer: Identified) -> str:
        """The port input `index` of `reader` reads `producer` on (`reads`;
        "" for the main output). For a ref that names a tensor rather than
        a node it is the port the walk's writer publishes it on, which a
        launch that absorbed the writer may rename (a fused add+norm's
        `residual_out`) — asked of the edges, where the runs are, and not
        re-derived by the reader."""
        for node, port in self.reads(reader, index):
            if node.uid == producer.uid:
                return port
        raise ValueError(
            f"{reader.display_path}: input {index} does not read uid "
            f"{producer.uid} ({producer.display_path})")

    def handed_exits(self) -> Any:
        """The encoder outputs the walk reads as handed over
        (`Program.handed_exits`): no node of this step writes them."""
        return self._table.program.handed_exits

    def writer_at(self, written: Occurrence, port: str
                  ) -> Tuple[Identified, str]:
        """The node that writes occurrence `written` of a node now, and the
        port it publishes it on: the launch that took that run
        (`Rewrite.launch_at`) on the port it exposes the member at, or the
        node itself on `port`. The one answer to "which launch is this run"
        every reader asks, and a run nothing writes any more is refused."""
        launch = self.rewrite.launch_at(written.uid, written.iteration)
        if launch is None:
            if self.rewrite.whole(written.uid):
                raise ValueError(
                    f"iteration {written.iteration!r} of uid {written.uid} "
                    f"is run by no launch, and the node is gone")
            return self.program.by_uid(written.uid), port
        node = self.program.by_uid(launch)
        # Keyed by the member AND the port asked for: a launch may publish
        # two of ONE member's tensors (`hc_split_sinkhorn` writes `pre`,
        # `post` and `comb`), and `output_ports` alone would answer both
        # reads with the first. For a member with one output this is
        # `output_ports.get(uid)` exactly (`FusedNode.published_port`).
        exposed = node.published_port(written.uid, port)
        return node, (exposed if exposed else port)

    def runs(self, reader: Identified, index: int) -> Tuple["Run", ...]:
        """`_runs`, once per input: every reader of the graph asks it."""
        cache = self.__dict__.setdefault("_runs_cache", {})
        key = (reader.uid, index)
        if key not in cache:
            cache[key] = self._runs(reader, index)
        return cache[key]

    def _runs(self, reader: Identified, index: int) -> Tuple["Run", ...]:
        """Each run of input `index` of `reader`: the iteration the reader
        runs at, the occurrence of the walked writer it reads there — the
        writer's own iteration, which a read across a layer seam or of a
        stack's exit makes another than the reader's — and what writes that
        occurrence now (`writer_at`).

        The writer's iteration is the walk's (`Analysis.input_reference`).
        A launch reads what each member whose input it carries read
        (`Rewrite.inputs`), at the member's iteration each of its runs took
        (`Rewrite.taken`). A node grafted after the walk that reads a
        producer by its edge stands in that producer's scope, in its
        iteration (`materialize_cast`, `materialize_comm`)."""
        ref = tuple(reader.inputs_obj or ())[index]
        key = (reader.uid, index)
        out: List[Run] = []
        if not self._table.covers(reader.uid) and key not in self.rewrite.inputs:
            if ref.src is None:
                raise ValueError(
                    f"{reader.display_path}: input {index} names "
                    f"{ref.external_sid!r}, and neither the walk nor a "
                    f"rewrite bound it")
            if ref.src.uid in self._table.program.handed_exits:
                return ()
            leaf, port = ref.src, main_port(ref.port)
            if ref.src.children:
                leaf, written_port = self.program.output_leaf(
                    ref.src, ref.port or "out")
                port = main_port(written_port or "out")
            for it in self.program.occurrence_layers(reader.uid):
                if it is None and self.program.block_of(leaf.uid) is not None:
                    raise ValueError(
                        f"{reader.display_path}: a model-level node reads "
                        f"{leaf.display_path}, a layer's, by its edge; which "
                        f"layer's run it reads is unstated")
                written = Occurrence(leaf.uid, it)
                node, node_port = self.writer_at(written, port)
                out.append(Run(it, it, written, node, node_port))
            return tuple(out)
        if self._table.covers(reader.uid):
            pairs = [(it, it)
                     for it in self.program.occurrence_layers(reader.uid)]
        else:
            key = self.rewrite.inputs[key]
            pairs = (list(self.rewrite.taken[reader.uid][key[0]].items())
                     if reader.uid in self.rewrite.taken else
                     [(it, it)
                      for it in self.program.occurrence_layers(reader.uid)])
            if not self._table.covers(key[0]):
                # A member the walk did not evaluate — a collective spliced
                # in — reads what its own input names, at its iterations.
                member = {run.iteration: run for run in self.runs(
                    self.program.by_uid(key[0]), key[1])}
                return tuple(
                    Run(it, at, member[at].written, member[at].node,
                        member[at].port)
                    for it, at in pairs if at in member)
        reference = self._table.at(*key)
        for it, at in pairs:
            for source in reference.at(at):
                written, port = source.occurrence, main_port(source.port)
                writer = self.program.by_uid(written.uid)
                if writer is not None and writer.children:
                    # A component's port: the leaf that writes it.
                    leaf, leaf_port = self.program.output_leaf(
                        writer, source.port or "out")
                    written = Occurrence(leaf.uid, written.iteration)
                    port = main_port(leaf_port or "out")
                node, node_port = self.writer_at(written, port)
                out.append(Run(it, at, written, node, node_port))
        return tuple(out)

    def absorbed(self) -> Tuple[Identified, ...]:
        """The walked nodes a rewrite absorbed into a launch, in walk order.
        Not nodes of the rewritten graph, but each still names the tensor it
        made, and an absorbed member whose output the launch exposes is read
        by name (`FusedNode.output_ports`): a reader's edge onto it is an
        edge onto that tensor."""
        walked = self._table.program
        return tuple(node for node in walked.nodes()
                     if node.uid in self.rewrite.dropped)

    def source(self, reader: Identified, index: int) -> Optional[Identified]:
        """The one node input `index` of `reader` prices as: the first of
        `sources` — a stream's producers over the reading layers keep one
        shape, layout and cache law (`Evaluator._stream_value`), so any one
        stands for each read."""
        found = self.sources(reader, index)
        return found[0] if found else None


class _CacheContextFacts:
    """The derivation-side adapter for the context owner's input protocol.

    This is the whole published boundary: cache derivation supplies edges,
    declared cache seeds, resident tensors, and workload facts. Context
    coverage cannot reach back into ``derive`` or a partially local Analysis.
    """

    def context_edges(self, analysis: ContextAnalysis) -> Edges:
        return Edges(analysis)

    def cached_node_uids(self, program: ContextProgram) -> FrozenSet[int]:
        return cached_node_uids(program)

    def resident(self, analysis: ContextAnalysis
                 ) -> Mapping[object, ResidentRecord]:
        return resident(analysis)

    def workload_dim(self, analysis: ContextAnalysis,
                     symbol: str) -> Extent:
        return workload_dim(analysis, symbol)


class _CacheAccessFacts:
    """The derivation-side adapter for the access owner's input protocol."""

    def context_edges(self, analysis: AccessAnalysis) -> Edges:
        return Edges(analysis)

    def holders(self, analysis: AccessAnalysis,
                geometry: Optional[CacheGeometry] = None
                ) -> Sequence[Tuple[Identified, Cache]]:
        return _holders(analysis, geometry)


def landed_by(analysis: Any, layer: Layer["Cache"]
              ) -> Dict[int, CachedTensor]:
    """The leaf that writes each per-position cached tensor, by uid, mapped
    to the tensor — so the write and every same-step read of that leaf's
    output are priced at the tensor's own format (`traffic.declared_width`).

    The declared cached node is the tensor; the leaf that WRITES it is the
    first one at or above it that is not a view (`is_view`, the predicate
    `traffic` bills nothing for): GQA declares `v_split_heads`, a head
    reshape, and the bytes are the projection's. A wrapper is its output
    leaf. The walk stops at a view that does not hand on its whole input
    (a slice of a packed projection): the leaf above it writes more than
    the cache keeps, so no leaf writes this tensor alone and none is
    returned for it.

    A recurrent state is no node's output and is skipped. Two tensors one
    leaf writes must agree on their format; they cannot, being one tensor,
    disagree, and a declaration that makes them is refused.

    Over `analysis`'s own walked program, whatever program a caller then
    prices: the uids are the walked leaves, which a rewrite's `launch_of`
    maps onto the launch that absorbed them."""
    program = analysis.program
    shapes = analysis.shapes.values
    edges = Edges(analysis)
    out: Dict[int, CachedTensor] = {}
    for entry in layer.values.values():
        for tensor in entry.tensors:
            if tensor.recurrent:
                continue
            node = program.by_uid(tensor.node)
            while node is not None:
                if node.children:
                    node, _port = program.output_leaf(node)
                    continue
                if not is_view(node) or not node.inputs_obj:
                    break
                shape = shapes.get(node.uid)
                if (shape is None or not shape.ins
                        or not same_law(product(shape.out),
                                        product(shape.ins[0]))):
                    node = None
                    break
                node = edges.source(node, 0)
            if node is None:
                continue
            held = out.setdefault(node.uid, tensor)
            if held.resolved_format != tensor.resolved_format:
                raise ValueError(
                    f"{node.display_path} writes the cached tensors "
                    f"{held.name!r} ({held.resolved_format.label()}) and "
                    f"{tensor.name!r} ({tensor.resolved_format.label()}); "
                    f"one tensor is stored in one format")
    return out


def _input_templates(declaration: Any) -> Tuple[Tuple[Any, ...], ...]:
    """The op's declared input templates, one per input.

    `operand_shapes` whichever declaration kind this is: decoding
    `shape_in` here saw ONE operand for a YAML op that declares several
    (`CustomOpSpec.shape_in` is its first operand), so `_paired_operands`
    could not find the pair it looks for in a multi-operand custom op.
    """
    return declaration.operand_shapes or ((),)


def _paired_operands(reader: Any, index: int) -> Tuple[int, ...]:
    """The inputs `reader` multiplies its input `index` with along that
    input's innermost axis: by the op's declaration, the inputs whose
    declared innermost axis is the same one and which no output keeps (a
    contraction — `attention_score`'s q and k over `d_head`). Empty when
    the input's innermost axis is not contracted."""
    declaration = reader.declaration
    if declaration is None:
        return ()
    templates = _input_templates(declaration)
    if index >= len(templates) or not templates[index]:
        return ()
    axis = templates[index][-1]
    if axis in tuple(declaration.shape_out or ()):
        return ()
    return tuple(j for j, template in enumerate(templates)
                 if j != index and template and template[-1] == axis
                 and j < len(reader.inputs_obj or ()))


def _refuse_transform(tensor: Any, message: str) -> Any:
    fmt = tensor.resolved_format
    return PrecisionError([{
        "path": f"cache[{tensor.kind}]",
        "message": (f"{tensor.name} is stored {fmt.label()}: {message}"),
        "fix": ("store this slot in a format with no `transform`, or "
                "author the rotation in the component's forward"),
    }])


def transform_edges(analysis: Any) -> Dict[Tuple[int, int], str]:
    """`{(consumer uid, input index): op}` — every edge a cache format's
    stored transform (`CacheFormat.transform_op`) puts its op on: into each
    store marker that lands a tensor whose format rotates it (the rotation
    is of what is stored), and on the paired operand of each product that
    reads one (`_paired_operands`: the product is only right in one basis,
    so the fresh operand is rotated into the cached one's). Empty for a
    model with no transform format. A cache whose writer or readers cannot
    carry the rotation that way is refused (`PrecisionError`): the format
    is not one this graph can store."""
    program = analysis.program
    layer = derive(analysis)
    edges: Dict[Tuple[int, int], str] = {}
    transformed: Dict[Any, Any] = {}
    kept = resident(analysis)
    for _holder, _entry, tensor in kept.values():
        if tensor.recurrent or tensor.resolved_format.transform_op is None:
            continue
        transformed[(tensor.node, tensor.name)] = tensor
    if not transformed:
        return edges
    for writer, tensor in sorted(landed_by(analysis, layer).items()):
        op = tensor.resolved_format.transform_op
        if op is None or (tensor.node, tensor.name) not in transformed:
            continue
        node = program.by_uid(writer)
        if (node.declaration is None or not node.declaration.kv_stream_marker
                or not node.inputs_obj):
            raise _refuse_transform(tensor, (
                f"its write rotates it, and {node.display_path} ({node.op}) "
                f"computes the stored tensor rather than marking it, so no "
                f"edge of the graph carries the rotated values into the "
                f"cache"))
        edges[(writer, 0)] = op
    for reader, operands in sorted(
            _ReadTrace.of(analysis).operand_reads().items()):
        node = program.by_uid(reader)
        for index, refs in sorted(operands.items()):
            for ref in sorted(refs, key=str):
                tensor = kept[ref][2]
                op = tensor.resolved_format.transform_op
                if op is None:
                    continue
                paired = _paired_operands(node, index)
                if len(paired) == 1 and any(
                        kept[other][2].resolved_format.transform_op == op
                        for other in operands.get(paired[0], ())):
                    continue            # both operands stored rotated
                if len(paired) != 1:
                    raise _refuse_transform(tensor, (
                        f"{node.display_path} ({node.op}) reads it on input "
                        f"{index} and does not multiply it with exactly one "
                        f"other operand along its innermost axis, so it "
                        f"cannot run in the rotated basis"))
                if (reader, paired[0]) in edges and \
                        edges[(reader, paired[0])] != op:
                    raise _refuse_transform(tensor, (
                        f"{node.display_path} would rotate input "
                        f"{paired[0]} by two transforms"))
                edges[(reader, paired[0])] = op
    return edges


def paired_records(analysis: Any) -> Dict[Tuple[int, int], Any]:
    """`{(reader uid, input index): ActivationFormat}` — every operand a
    reader of a quantised cached tensor quantises before it multiplies the
    two: the operand paired with the cached one (`_paired_operands`), for a
    tensor whose slot kind declares what its readers do to it
    (`SlotKind.paired_operand`, by the element dtype the tensor is stored
    at). The requirement is the reader's, as a quantised weight's is its
    matmul's (`ResolvedPrecision.required_format`): the walk prices it as a
    conversion and the cast graft materialises it. Empty for a model whose
    cached tensors no such reader multiplies quantised. A reader that does
    not multiply the tensor with exactly one operand, or a stored dtype the
    kind names no format for, is refused (`PrecisionError`)."""
    kinds = cache_families.slot_kinds()
    kept = resident(analysis)
    wanted = {ref for ref, (_holder, _entry, tensor) in kept.items()
              if not tensor.recurrent and tensor.kind in kinds
              and kinds[tensor.kind].paired_operand
              and tensor.resolved_format.scale is not None}
    out: Dict[Tuple[int, int], Any] = {}
    if not wanted:
        return out
    program = analysis.program
    for reader, operands in sorted(
            _ReadTrace.of(analysis).operand_reads().items()):
        node = program.by_uid(reader)
        if node.provenance == "fusion":
            # The requirement is a leaf's of the walked graph, where the cast
            # graft reads it; a launch the fusion rewrite made from such
            # leaves reads what the graft already put on their operand.
            continue
        for index, refs in sorted(operands.items()):
            for ref in sorted(refs & wanted, key=str):
                tensor = kept[ref][2]
                fmt = tensor.resolved_format
                name = kinds[tensor.kind].paired_operand.get(fmt.dtype)
                if name is None:
                    raise _refuse_paired(tensor, (
                        f"its readers quantise the operand they multiply it "
                        f"with to its element type, and slot kind "
                        f"{tensor.kind!r} names no format for {fmt.dtype}"))
                paired = _paired_operands(node, index)
                if len(paired) != 1:
                    raise _refuse_paired(tensor, (
                        f"{node.display_path} ({node.op}) reads it on input "
                        f"{index} and does not multiply it with exactly one "
                        f"other operand along its innermost axis"))
                target = ACTIVATION_FORMATS[name]
                if out.setdefault((reader, paired[0]), target) != target:
                    raise _refuse_paired(tensor, (
                        f"{node.display_path} would quantise input "
                        f"{paired[0]} to two formats"))
    return out


def _refuse_paired(tensor: Any, message: str) -> Any:
    return PrecisionError([{
        "path": f"cache[{tensor.kind}]",
        "message": (f"{tensor.name} is stored "
                    f"{tensor.resolved_format.label()}: {message}"),
        "fix": "store this slot in a format its readers can multiply",
    }])


def _holders(analysis: Any, geometry: Optional[CacheGeometry]
             ) -> List[Tuple[Any, Cache]]:
    """`(component node, Cache)` for every component keeping a cache."""
    program = analysis.program
    layer = derive(analysis, geometry=geometry)
    return [(program.by_uid(uid), entry)
            for uid, entry in layer.values.items()]


class MissingCachedNode(KeyError):
    """A `cache.entries` slot naming a node the component does not have.

    Raised rather than skipped: a cache declared and not found is an unbilled
    cache, and a model whose KV comes out too small by one tensor still fits in
    memory and still reads as an answer.
    """


def _law_for(analysis: Any, component: Identified, node: Identified,
             anchor: Any) -> Any:
    """Which op speaks for this tensor's cardinality.

    Four steps, and each exists because a real cache has no law of its own at
    the step before. A windowed `kv_concat` is a plain concatenation — the
    window is the score's, and the score is its consumer. A compressed latent
    carries its own `ceil(s_kv/m)` and must NOT inherit the layer's. The two sides
    fall back independently, because an op that states a read and no storage has
    said nothing about storage.
    """
    own = analysis.cache_positions.get(node)
    if own is None and node.children:
        own = _output_law(analysis, node)
    if own is None:
        own = _consumer_law(analysis, component, node)
    if own is None:
        own = _scoring_law(analysis, component, node)
    read = own.read if own is not None else None
    stored = own.stored if own is not None else None
    # The pairs are the read law summed over the step's queries, so they
    # come from whichever law gave the read.
    pairs = own.pairs if own is not None else None
    if anchor is not None:
        if read is None:
            read = anchor.read
            pairs = anchor.pairs
        if stored is None:
            stored = anchor.stored
    return KVPositions(read=read, stored=stored, pairs=pairs)


def _output_law(analysis: Any, node: Identified) -> Any:
    """A sub-component's law is its declared output op's; None when that op
    declares none, and the caller asks the tensor's readers
    (`_consumer_law`)."""
    # `output_names`: the declared outputs as this call resolved them — a
    # switched-off `when:` output already names the step it reads through.
    by_name = {c.name: c for c in node.children}
    for name in node.output_names:
        child = by_name.get(name)
        if child is not None:
            law = analysis.cache_positions.get(child)
            if law is not None:
                return law
    return None


def _consumer_law(analysis: Any, component: Identified,
                  node: Identified) -> Any:
    """The law of the ops that READ this tensor.

    A cache node is usually produced by something that says nothing about
    cardinality and consumed by the attention score that does. Anchor status is
    irrelevant here: a full-scan indexer is not the layer's headline and is
    exactly the right answer for the tensor it scans.

    A reader through a re-indexing is still the reader: absorbed MLA scores
    its latent through a `head_broadcast`, which moves nothing and says
    nothing about cardinality, so the walk continues past views to the ops
    that do.

    Every reader reached is asked, and each side of the law (read, storage)
    is the one its readers that state it agree on. Readers that state
    different laws for one tensor leave no answer to pick — declaration
    order is not one — so that is refused; the tensor then states its own
    law (a KV marker op such as `sliding_window_kv` / `token_pool_compressor`
    / `kv_cache_view` on it).
    """
    laws: List[Tuple[Identified, Any]] = []
    reached = {node.uid}
    frontier = {node.uid}
    while frontier:
        views = set()
        for sibling in component.children:
            if sibling.uid in reached:
                continue
            for ref in sibling.inputs_obj:
                if ref.src is not None and ref.src.uid in frontier:
                    law = analysis.cache_positions.get(sibling)
                    if law is not None:
                        laws.append((sibling, law))
                    elif is_view(sibling):
                        views.add(sibling.uid)
                    reached.add(sibling.uid)
                    break
        frontier = views
    if not laws:
        return None

    def agreed(side: str, values: List[Tuple[Identified, Any]]) -> Any:
        stated = [(reader, value) for reader, value in values
                  if value is not None]
        if not stated:
            return None
        first = algebra(stated[0][1])
        disagree = [(reader, value) for reader, value in stated[1:]
                    if algebra(value) != first]
        if disagree:
            said = "; ".join(f"{reader.display_path} says {value}"
                             for reader, value in stated)
            raise SpecRefusal(
                f"{node.display_path}: its readers state different {side} "
                f"laws for one cached tensor ({said})",
                declaration="cache.entries",
                fix=(f"state the law on the cached tensor itself: put the KV "
                     f"marker op that says how many positions it holds "
                     f"(`sliding_window_kv`, `token_pool_compressor`, "
                     f"`kv_cache_view`) between {node.name!r} and its "
                     f"readers"),
                node=node.display_path)
        return stated[0][1]

    return KVPositions(
        read=agreed("read", [(r, law.read) for r, law in laws]),
        stored=agreed("stored", [(r, law.stored) for r, law in laws]),
        pairs=agreed("pairs", [(r, law.pairs) for r, law in laws]))


def _scoring_law(analysis: Any, component: Identified,
                 node: Identified) -> Any:
    """The law of the attention kernels the tensor is scored by, through
    any op of the component: MLA's latent reaches its score only through
    `kv_b_proj`, which is no view, so `_consumer_law` stops before it.

    Without this step the tensor took the component's anchor — the first
    kernel a breadth-first search meets — so a latent was priced by
    whichever score the component happened to list first: GLM-5.3-Flash
    lists its indexer's dense score before the DSA score that reads the
    latent's top-k, and its latent came out read whole. Only the kernels
    that state themselves block anchors (`is_block_anchor`) speak, each
    side (read, stored) where those that state it agree; a side they leave
    open, or disagree on, the anchor answers as before."""
    reached = {node.uid}
    frontier = {node.uid}
    laws: List[Any] = []
    while frontier:
        nxt = set()
        for sibling in component.children:
            if sibling.uid in reached:
                continue
            if any(ref.src is not None and ref.src.uid in frontier
                   for ref in (sibling.inputs_obj or ())):
                reached.add(sibling.uid)
                law = analysis.cache_positions.get(sibling)
                if law is not None and law.is_block_anchor:
                    laws.append(law)
                else:
                    nxt.add(sibling.uid)
        frontier = nxt
    def agreed(values: List[Any]) -> Any:
        stated = [v for v in values if v is not None]
        if not stated or any(algebra(v) != algebra(stated[0])
                             for v in stated[1:]):
            return None
        return stated[0]

    read = agreed([law.read for law in laws])
    stored = agreed([law.stored for law in laws])
    if read is None and stored is None:
        return None
    return KVPositions(read=read, stored=stored,
                       pairs=agreed([law.pairs for law in laws])
                       if read is not None else None)


def _anchor(analysis: Any, component: Identified) -> Any:
    """The component's headline cardinality — the main attention score.

    Searched over the whole subtree rather than the direct children, because the
    score often sits inside a wrapper the component invokes. An op that declared
    itself out (`kv_block_anchor=False`) is skipped: it has a real law for its
    own tensor and must not become the layer's.
    """
    stack: List[Identified] = list(component.children)
    while stack:
        node = stack.pop(0)
        law = analysis.cache_positions.get(node)
        if law is not None and law.is_block_anchor:
            return law
        stack.extend(node.children)
    return None


def workload_dim(analysis: Any, symbol: str) -> Extent:
    """A workload fact, from the binding the analysis was run against. The
    cache length is not in the graph — no node produces it — so there is
    nowhere else it could come from. A walk that bound no such fact has no
    answer to give, and is refused rather than handed a stand-in number."""
    binding = analysis.binding
    if binding is None or symbol not in binding:
        raise ValueError(
            f"the analysis was run against no binding of {symbol!r}, so the "
            f"workload fact it names is unknown")
    return binding[symbol]


def holds_every_position(tensor: CachedTensor) -> bool:
    """Whether a cached tensor depends on every position of the sequence: a
    recurrent state folds them all in, and a storage law that grows without
    bound as the length does (`s_kv`, `ceil(s_kv / m)`) keeps one per
    position or per group. A window (`Min(s_kv, s_window)`) keeps only the
    last positions, and is the one law that does not."""
    return tensor.recurrent or law_grows(tensor.stored)


def law_grows(law: Any) -> bool:
    """Whether a positions law (stored or read) grows without bound as the
    cache length does. A law never shrinks as the length grows, so it is
    bounded exactly when two lengths past any window give the same count;
    a law that still has another symbol in it cannot be shown bounded and
    is taken to grow. No length in it at all is a fixed count."""
    expr = algebra(CACHE_LEN if law is None else law)
    if CACHE_LEN not in expr.free_symbols:
        return False
    far = sp.Integer(10) ** 15
    return sp.simplify(expr.subs(CACHE_LEN, 2 * far)
                       - expr.subs(CACHE_LEN, far)) != 0


@dataclass(frozen=True)
class PrefillReach:
    """Which positions of a long prompt each layer runs on in prefill.

    `counts`: per accounting root (`Program.contributions`), how many of its
    layers run on EVERY prompt position. `full_from`: the prompt length from
    which the other layers run on a fixed number of last positions, so
    that past it each further prompt token touches only the layers
    `counts` keeps (0 when every layer runs on every position)."""
    counts: Dict[int, int]
    full_from: int


def _bounded_positions(tensor: CachedTensor, *, read: bool) -> int:
    """How many positions a bounded (windowed) tensor keeps or reads once
    the length is past its window."""
    law = tensor.read if read else tensor.stored
    return positions_at(law if law is not None else CACHE_LEN, 10 ** 15)


def prefill_reach(analysis: Any) -> PrefillReach:
    """Which layers process every prompt token in prefill, and from which
    prompt length the rest run on the prompt's last positions only.

    A layer's output at a prompt position is needed only by what reads it:
    a cache that outlives the step, or a layer that needs it. So a layer
    must run on every position when it keeps a tensor that depends on
    every position (`holds_every_position`), or when a layer reading its
    output must. Any other layer keeps only a window, so it needs its
    input at the positions its readers need plus how far its window reaches
    back, and at least the positions its window keeps: a DeepSeek-V4.1 layer
    past layer 20 keeps its 128-token window and reads layer 20's compressed
    KV, so past a few thousand prompt tokens each further token runs only
    through layers 0..20 — the README's 8B activated in prefill against 16B
    in decode. The sampled head reads one position.

    The edges are the declared ones: the stream a stack carries from each
    layer to the next (`Stage.carry`), and each stage's authored inputs
    (`Stage.upstream`). An aux stack that reads the backbone by a stream
    rather than by its inputs (`Stack.upstream` empty) is answered for every
    backbone layer: its full need marks them all, its windowed need is held
    by each. Encoder stacks are not the language model's prefill: their
    roots count 0."""
    program = analysis.program
    calls = by_call(analysis).values

    def tensors_under(roots) -> List[CachedTensor]:
        out: List[CachedTensor] = []
        pending = list(roots)
        while pending:
            node = pending.pop()
            entry = calls.get(node.uid)
            if entry is not None:
                out.extend(entry.tensors)
            pending.extend(node.children or ())
        return out

    # One slot per op stage and per layer of a repeated template, in walk
    # order, each with the slots it reads.
    slots: List[Tuple[Any, Optional[int]]] = []
    reads: List[List[int]] = []
    by_name: Dict[Tuple[str, str], int] = {}
    stream_read: set = set()

    def upstream(stack: str, stage: Any) -> List[int]:
        found = (by_name.get((stack, n), by_name.get(("", n)))
                 for n in stage.upstream)
        return [i for i in found if i is not None]

    for stack in (st for st in program.stacks if not st.is_encoder):
        if stack.is_aux and not stack.upstream:
            stream_read.add(stack.name)
        stages = stack.walk_order()
        placed: set = set()
        for stage in stages:
            if not isinstance(stage, BlockStage):
                by_name[(stack.name, stage.name)] = len(slots)
                reads.append(upstream(stack.name, stage))
                slots.append((stage, None))
                continue
            owner = stage.carry.owner if stage.carry is not None else id(stage)
            if owner in placed:
                continue
            placed.add(owner)
            chain = sorted(
                ((layer, st) for st in stages if isinstance(st, BlockStage)
                 and (st is stage or (st.carry is not None
                                      and st.carry.owner == owner))
                 for layer in st.template.layer_indices),
                key=lambda pair: pair[0])
            previous: Optional[int] = None
            for layer, st in chain:
                reads.append([previous] if previous is not None
                             else upstream(stack.name, st))
                previous = len(slots)
                slots.append((st, layer))
                by_name[(stack.name, st.name)] = previous

    # Per slot: None when it runs on every position, else the number of
    # last positions it needs its input at. Walked back from the readers,
    # which come later in walk order; a slot no one reads is a sink and
    # yields the one sampled position.
    held = [tensors_under(stage.roots) for stage, _layer in slots]
    every = [any(holds_every_position(t) for t in tensors) for tensors in held]
    out_need: List[Any] = [0] * len(slots)   # 0: not read yet
    need: List[Optional[int]] = [None] * len(slots)
    readers = [0] * len(slots)
    for sources in reads:
        for source in sources:
            readers[source] += 1
    for index in range(len(slots) - 1, -1, -1):
        wanted = out_need[index] if readers[index] else 1
        if every[index] or wanted is None:
            need[index] = None
        else:
            keep = max((_bounded_positions(t, read=False)
                        for t in held[index]), default=0)
            reach = max((_bounded_positions(t, read=True) - 1
                         for t in held[index]), default=0)
            need[index] = max(wanted + reach, keep)
        for source in reads[index]:
            current = out_need[source]
            out_need[source] = (None if need[index] is None or current is None
                                else max(current, need[index]))
    aux_need = [need[i] for i, (stage, _l) in enumerate(slots)
                if stage.stack in stream_read and not reads[i]]
    if aux_need:
        full = any(n is None for n in aux_need)
        widest = max((n for n in aux_need if n is not None), default=0)
        for i, (stage, layer) in enumerate(slots):
            if stage.stack == "" and layer is not None and need[i] is not None:
                need[i] = None if full else max(need[i], widest)
        # Re-walk the backbone so the slots before a newly full one follow.
        for index in range(len(slots) - 1, -1, -1):
            if need[index] is None:
                for source in reads[index]:
                    need[source] = None

    counts: Dict[int, int] = {c.node.uid: 0 for c in program.contributions}
    for (stage, _layer), n in zip(slots, need, strict=True):
        for root in stage.roots:
            if root.uid in counts:
                counts[root.uid] += int(n is None)
    full_from = max((n for n in need if n is not None and n > 1), default=0)
    return PrefillReach(counts=counts, full_from=full_from)
