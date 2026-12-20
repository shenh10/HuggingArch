"""Cache access and read-view ownership.

``cache`` remains the cache-derivation owner.  This module owns the access
questions built on that derivation: resident tensors, structural
writes/reads/publishes, borrowed and owned cache lineage, and live-covered
component calls.  Its inputs are explicit protocols; it does not import the
derivation module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

from ..ops_base import is_preserving_source
from .cache_contracts import Cache, CacheGeometry, CachedTensor
from .cache_context import (
    ContextAnalysis,
    ContextCoverage,
    ContextEdges,
    ContextNode,
    ContextProgram,
    _roles,
    context_sources,
    covered_context_source,
    materialized,
)
from .dim import same_law
from .layer import Layer
from .op_ref import KVPositions


ResidentRecord = Tuple[ContextNode, Cache, CachedTensor]


class AccessFacts(Protocol):
    """The cache-derivation facts the access owner is allowed to ask for."""

    def context_edges(self, analysis: "AccessAnalysis") -> ContextEdges: ...

    def holders(
        self,
        analysis: "AccessAnalysis",
        geometry: Optional[CacheGeometry] = None,
    ) -> Sequence[Tuple[ContextNode, Cache]]: ...


class AccessProgram(ContextProgram, Protocol):
    """The graph queries cache-access views need beyond context coverage."""

    def language_nodes(self) -> Iterable[ContextNode]: ...


class AccessAnalysis(ContextAnalysis, Protocol):
    """One walked analysis, narrowed to the access owner's input face."""

    program: AccessProgram
    cache_positions: Layer[KVPositions]

    @property
    def _cache_access_facts(self) -> AccessFacts: ...


# -- access records and views ------------------------------------------------


@dataclass(frozen=True)
class CacheRef:
    """One cached tensor: the component keeping it and the name `derive`
    gives it (`indexer.k_norm` for a sub-component's). Two references are the
    same tensor exactly when these agree, whichever node holds them."""

    component: int
    tensor: str

    def __str__(self) -> str:
        return f"{self.component}:{self.tensor}"


@dataclass(frozen=True)
class KVAccess:
    """Which cached tensors one node writes and reads — a structural fact,
    not a byte count. How much a step moves is `traffic`'s answer and depends
    on the phase; this says only that the node's input or output IS the
    cache.

    `publishes` marks a node whose OUTPUT is cache-resident data: a declared
    cached node, or a pure re-arrangement of one (a view, a broadcast, a
    join of nothing but cache). Its out-edges carry the cache; it is not a
    reader, because it only moves what it was handed.
    """

    writes: FrozenSet[CacheRef] = frozenset()
    reads: FrozenSet[CacheRef] = frozenset()
    publishes: bool = False
    #: The slot kinds (`CachedTensor.kind`) the node's key and value
    #: operands come from, on an op declaring `k` / `v` input roles: the
    #: cache they read, or that the component keeping it computes them from
    #: (a dense MLA prefill decompresses its keys from the latent).
    key_slots: FrozenSet[str] = frozenset()

    @staticmethod
    def union(parts: Tuple["KVAccess", ...]) -> "KVAccess":
        """What a node standing for several does: a fused kernel writes and
        reads what its members did. The combine `Layer.rebase` needs."""
        return KVAccess(
            writes=frozenset().union(*(p.writes for p in parts)),
            reads=frozenset().union(*(p.reads for p in parts)),
            publishes=any(p.publishes for p in parts),
            key_slots=frozenset().union(*(p.key_slots for p in parts)),
        )


def resident(
    analysis: AccessAnalysis, *, geometry: Optional[CacheGeometry] = None
) -> Dict[CacheRef, ResidentRecord]:
    """Every tensor a persisting cache keeps, by reference, with the
    component node that keeps it.

    `derive` over the component nodes. An encoder's cache (`persists`
    false) is dropped: it lives for one forward pass and nothing reads it
    later.
    """
    out: Dict[CacheRef, ResidentRecord] = {}
    for holder, entry in analysis._cache_access_facts.holders(analysis, geometry):
        if not entry.persists:
            continue
        for tensor in entry.tensors:
            out[CacheRef(entry.component, tensor.name)] = (holder, entry, tensor)
    return out


def kv_access(analysis: AccessAnalysis) -> Layer[KVAccess]:
    """Who writes and who reads each persisting cached tensor, by node uid.

    WRITE: `CachedTensor.node` — the declared cached node is the write
    endpoint (`cached_node_uids`). A recurrent state has no such node; its
    declared carrier writes it, and reads it.

    READ: a leaf with an input edge whose source, traced back to the tensor
    that lands it (`materialized`), is cache-resident data
    (`context_sources`). The nodes inside that set — views, broadcasts,
    joins of cache — only move the data along and are not readers; they are
    marked `publishes`.

    Structural, like the pedigree it is built on: a fresh prefill's
    attention reads the cache it just wrote, so it is a reader, even though
    `traffic` bills those bytes on the edge rather than as `kv_reads`. That
    is why `traffic`'s cache readers are a subset of these and not the same
    set.

    A cached node published to later layers through an inner stream (YOCO /
    CLA shared KV) is read by a node with no `src`: the reader resolves the
    stream's name in its frame. Its layers' `reads_from` name the layers
    whose cache it reads, and a ref naming the stream is traced through each
    producer the walk bound to it (`Edges`): the reader reads the union of
    their caches.
    """
    program = analysis.program
    trace = _ReadTrace.of(analysis)
    edges, by_seed, kept, pedigree, kinds = (
        trace.edges,
        trace.by_seed,
        trace.kept,
        trace.pedigree,
        trace.kinds,
    )
    writes: Dict[int, set] = {}
    reads: Dict[int, set] = {}
    for _holder, entry in analysis._cache_access_facts.holders(analysis, None):
        if not entry.persists:
            continue
        for tensor in entry.tensors:
            ref = CacheRef(entry.component, tensor.name)
            writes.setdefault(tensor.node, set()).add(ref)
            if tensor.recurrent:
                reads.setdefault(tensor.node, set()).add(ref)
    for uid, operands in trace.operand_reads().items():
        reads.setdefault(uid, set()).update(*operands.values())

    publishing = {
        uid
        for uid, origin in pedigree.items()
        if any(ref in kept for seed in origin.seeds for ref in by_seed[seed])
    }

    def key_slots(node: ContextNode) -> FrozenSet[str]:
        """Up from a kernel's preserving sources to the cache-resident data
        they come from, not past another kernel."""
        found, seen = set(), set()
        todo = [
            source
            for index in range(len(node.inputs_obj or ()))
            if is_preserving_source(node.declaration, index)
            for source in edges.sources(node, index)
        ]
        while todo:
            current = todo.pop()
            if current.children:
                current, _port = program.output_leaf(current)
            if current.uid in seen or _roles(current):
                continue
            seen.add(current.uid)
            if current.uid in pedigree:
                found.update(
                    kinds[ref]
                    for seed in pedigree[current.uid].seeds
                    for ref in by_seed[seed]
                    if ref in kept
                )
                continue
            todo.extend(
                source
                for index in range(len(current.inputs_obj or ()))
                for source in edges.sources(current, index)
            )
        return frozenset(kind for kind in found if kind is not None)

    keyed = {
        node.uid: key_slots(node)
        for node in program.nodes()
        if not node.children
        and edges.covers(node)
        and any(
            is_preserving_source(node.declaration, index)
            for index in range(len(node.inputs_obj or ()))
        )
    }
    values: Dict[int, KVAccess] = {}
    for uid in set(writes) | set(reads) | publishing | set(keyed):
        access = KVAccess(
            writes=frozenset(writes.get(uid, ())),
            reads=frozenset(reads.get(uid, ())),
            publishes=uid in publishing,
            key_slots=keyed.get(uid, frozenset()),
        )
        if access.writes or access.reads or access.publishes or access.key_slots:
            values[uid] = access
    return Layer(program, values)


def _subtree_nodes(
    call: ContextNode,
) -> Tuple[FrozenSet[int], Tuple[ContextNode, ...]]:
    """`(all uids in subtree, leaf nodes in subtree)` for a component call."""
    uids: set = set()
    leaves: List[ContextNode] = []
    pending = [call]
    while pending:
        cur = pending.pop()
        uids.add(cur.uid)
        if cur.children:
            pending.extend(cur.children)
        else:
            leaves.append(cur)
    return frozenset(uids), tuple(leaves)


def borrowed_reads(
    analysis: AccessAnalysis,
    call: ContextNode,
    *,
    access: Optional[Layer[KVAccess]] = None,
    held: Optional[Mapping[CacheRef, ResidentRecord]] = None,
) -> Dict[CacheRef, CachedTensor]:
    """External persisting `{CacheRef: CachedTensor}` read by leaves in
    `call`'s IR subtree.

    First-class cross-layer borrow lineage materialized from the single walk's
    `kv_access(analysis)` and `resident(analysis)`. A `CacheRef` is borrowed by
    `call` iff a leaf inside `call`'s subtree reads it, it belongs to a
    persisting `resident` cache, and both its owning component (`ref.component`)
    and its producing/carrier node (`tensor.node`) lie outside `call`'s own
    subtree — forming an exact orthogonal partition with `owned_in_subtree`.
    Both validators and views read this one fact
    instead of rescanning graph syntax.
    """
    if not call.children:
        return {}
    acc = kv_access(analysis) if access is None else access
    res = resident(analysis) if held is None else held
    subtree, leaves = _subtree_nodes(call)
    found: Dict[CacheRef, CachedTensor] = {}
    for leaf in leaves:
        entry = acc.values.get(leaf.uid)
        if entry is None:
            continue
        for ref in entry.reads:
            if ref.component in subtree:
                continue
            item = res.get(ref)
            if item is not None and item[2].node not in subtree:
                found[ref] = item[2]
    return {
        ref: found[ref] for ref in sorted(found, key=lambda r: (r.component, r.tensor))
    }


def borrowed_by_call(
    analysis: AccessAnalysis,
) -> Layer[Dict[CacheRef, CachedTensor]]:
    """Every language-model component call's borrowed external persisting
    cached tensors (`borrowed_reads`), keyed by call uid.

    Computes `kv_access(analysis)` and `resident(analysis)` once for the whole
    walk. Component calls that read no external persisting cache are absent.
    """
    access = kv_access(analysis)
    held = resident(analysis)
    values: Dict[int, Dict[CacheRef, CachedTensor]] = {}
    for node in analysis.program.language_nodes():
        if not node.children:
            continue
        reads = borrowed_reads(analysis, node, access=access, held=held)
        if reads:
            values[node.uid] = reads
    return Layer(analysis.program, values)


def owned_in_subtree(
    analysis: AccessAnalysis,
    call: ContextNode,
    *,
    held: Optional[Mapping[CacheRef, ResidentRecord]] = None,
) -> Dict[CacheRef, CachedTensor]:
    """Persisting `{CacheRef: CachedTensor}` owned within `call`'s IR subtree.

    Orthogonal complement to `borrowed_reads`: materializes every persisting
    `resident` cached tensor whose owning component (`ref.component`) or
    producing/carrier node (`tensor.node`) lies inside `call`'s subtree —
    covering direct ownership on `call`, unabsorbed parameterized child slots
    such as `kv_store`, and absorbed sub-components' own tensors. Disjoint from
    `borrowed_reads` by construction.
    """
    if not call.children:
        return {}
    res = resident(analysis) if held is None else held
    subtree, _leaves = _subtree_nodes(call)
    found: Dict[CacheRef, CachedTensor] = {}
    for ref, (_holder, _entry, tensor) in res.items():
        if ref.component in subtree or tensor.node in subtree:
            found[ref] = tensor
    return {
        ref: found[ref] for ref in sorted(found, key=lambda r: (r.component, r.tensor))
    }


def owned_by_call(
    analysis: AccessAnalysis,
) -> Layer[Dict[CacheRef, CachedTensor]]:
    """Every language-model component call's persisting subtree-owned cached
    tensors (`owned_in_subtree`), keyed by call uid.

    Computes `resident(analysis)` once for the whole walk. Component calls with
    no persisting owned cache in their subtree are absent. Together with
    `borrowed_by_call`, this partitions every call's persisting cache lineage
    into subtree-owned vs external-borrowed tensors.
    """
    held = resident(analysis)
    by_uid: Dict[int, List[Tuple[CacheRef, CachedTensor]]] = {}
    for ref, (_holder, _entry, tensor) in held.items():
        by_uid.setdefault(ref.component, []).append((ref, tensor))
        if tensor.node != ref.component:
            by_uid.setdefault(tensor.node, []).append((ref, tensor))
    values: Dict[int, Dict[CacheRef, CachedTensor]] = {}
    for node in analysis.program.language_nodes():
        if not node.children:
            continue
        subtree, _leaves = _subtree_nodes(node)
        found = {ref: tensor for uid in subtree for ref, tensor in by_uid.get(uid, ())}
        if found:
            values[node.uid] = {
                ref: found[ref]
                for ref in sorted(found, key=lambda r: (r.component, r.tensor))
            }
    return Layer(analysis.program, values)


def _is_live_marker(analysis: AccessAnalysis, law_uid: Optional[int]) -> bool:
    """Whether `law_uid` is a zero-storage live KV marker (`step_kv`), rather
    than a cached stream marker (`kv_cache_view`, `sliding_window_kv`,
    `token_pool_compressor`)."""
    if law_uid is None:
        return False
    law = analysis.cache_positions.values.get(law_uid)
    return law is not None and law.stored is not None and same_law(law.stored, 0)


def live_covered(
    analysis: AccessAnalysis,
    call: ContextNode,
    *,
    edges: Optional[ContextEdges] = None,
    coverage: Optional[Mapping[int, ContextCoverage]] = None,
) -> bool:
    """True when `call`'s subtree contains at least one K/V reader leaf and
    every K/V operand of every such leaf is explicitly covered by zero-storage
    live context branch(es) (`step_kv`) materialized by `context_sources`."""
    if not call.children:
        return False
    e = analysis._cache_access_facts.context_edges(analysis) if edges is None else edges
    cov = context_sources(e) if coverage is None else coverage
    _subtree, leaves = _subtree_nodes(call)
    kv_inputs = 0
    for leaf in leaves:
        if not e.covers(leaf):
            continue
        input_roles = _roles(leaf)
        if not input_roles:
            continue
        for index, role in enumerate(input_roles):
            if role not in ("k", "v"):
                continue
            kv_inputs += 1
            sources = e.sources(leaf, index)
            if not sources:
                return False
            for source in sources:
                covered = covered_context_source(source, cov, e)
                found = cov.get(covered.uid) if covered is not None else None
                if found is None or not found.branches:
                    return False
                if not all(
                    not branch.seeds and _is_live_marker(analysis, branch.law_node)
                    for branch in found.branches
                ):
                    return False
    return kv_inputs > 0


def live_covered_by_call(analysis: AccessAnalysis) -> FrozenSet[int]:
    """Uids of language-model component calls whose K/V readers are all
    explicitly covered by zero-storage live (`step_kv`) branches."""
    edges = analysis._cache_access_facts.context_edges(analysis)
    coverage = context_sources(edges)
    if not coverage:
        return frozenset()
    return frozenset(
        node.uid
        for node in analysis.program.language_nodes()
        if node.children
        and live_covered(analysis, node, edges=edges, coverage=coverage)
    )


@dataclass(frozen=True)
class _ReadTrace:
    """The cache-resident data of one walked program: every per-position
    cached tensor by the node that lands it (`by_seed`), which of them
    persist (`kept`), and the pedigree of every edge that carries one
    (`context_sources`)."""

    program: ContextProgram
    edges: ContextEdges
    by_seed: Mapping[int, List[CacheRef]]
    kept: FrozenSet[CacheRef]
    kinds: Mapping[CacheRef, Optional[str]]
    pedigree: Mapping[int, ContextCoverage]

    @classmethod
    def of(cls, analysis: AccessAnalysis) -> "_ReadTrace":
        facts = analysis._cache_access_facts
        edges = facts.context_edges(analysis)
        by_seed: Dict[int, List[CacheRef]] = {}
        kept: set = set()
        kinds: Dict[CacheRef, Optional[str]] = {}
        for _holder, entry in facts.holders(analysis, None):
            for tensor in entry.tensors:
                ref = CacheRef(entry.component, tensor.name)
                kinds[ref] = tensor.kind
                if entry.persists:
                    kept.add(ref)
                if not tensor.recurrent:
                    by_seed.setdefault(tensor.node, []).append(ref)
        return cls(
            analysis.program,
            edges,
            by_seed,
            frozenset(kept),
            kinds,
            context_sources(edges, frozenset(by_seed)),
        )

    def operand_reads(self) -> Dict[int, Dict[int, FrozenSet[CacheRef]]]:
        """`{reader uid: {input index: persisting tensors that input
        carries}}` — a leaf with an input edge whose source, traced back to
        the tensor that lands it (`materialized`), is cache-resident data.
        The nodes inside the pedigree only move the data along and are not
        readers."""
        edges, pedigree, seeds = self.edges, self.pedigree, frozenset(self.by_seed)
        out: Dict[int, Dict[int, FrozenSet[CacheRef]]] = {}
        for node in self.program.nodes():
            if node.children or node.uid in pedigree or not edges.covers(node):
                continue
            for index in range(len(node.inputs_obj or ())):
                carried: set = set()
                for source in edges.sources(node, index):
                    # A re-arrangement already carries every cache it
                    # re-indexes (a stream's view, all the producers its
                    # layers read); anything else is traced to the tensor
                    # that lands it.
                    origin = pedigree.get(source.uid)
                    if origin is None:
                        landed = materialized(source, seeds, edges=edges)
                        if landed is None or landed.uid not in pedigree:
                            continue
                        origin = pedigree[landed.uid]
                    for seed in origin.seeds:
                        carried.update(
                            ref for ref in self.by_seed[seed] if ref in self.kept
                        )
                if carried:
                    out.setdefault(node.uid, {})[index] = frozenset(carried)
        return out


__all__ = [
    "CacheRef",
    "KVAccess",
    "borrowed_by_call",
    "borrowed_reads",
    "kv_access",
    "live_covered",
    "live_covered_by_call",
    "owned_by_call",
    "owned_in_subtree",
    "resident",
]
