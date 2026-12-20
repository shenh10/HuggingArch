"""Context coverage and lineage records for the KV cache.

``cache`` remains the cache-derivation owner.  This module owns the context
questions that derivation feeds: branch-preserving coverage, feature-part
lineage, fresh-row coverage, and the structural span-gap walk.  Its inputs are
narrow protocols; it does not import or call the cache derivation directly.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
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
    Union,
)

import sympy as sp

from .. import dims
from ..cache_formats import CacheFormat
from ..dims import sequence_axes
from ..op_names import is_join_name, is_view_name
from ..ops import OP_REGISTRY
from .cache_contracts import CachedTensor
from .dim import is_zero, names_of, ratio, same_law, value_of, varies, where
from .layer import Layer
from .launch import FusedNode
from .node import Identified
from .op_ref import KVLength
from .values import Extent, Shape


class OpDeclaration(Protocol):
    """The op-declaration fields context lineage reads."""

    input_roles: Sequence[Optional[str]]


class ContextNode(Identified, Protocol):
    """A post-walk node whose identity, display, and declaration are read."""

    display_path: str
    declaration: Optional[OpDeclaration]


class ContextProgram(Protocol):
    """The graph queries context coverage needs."""

    def nodes(self) -> Iterable[ContextNode]: ...

    def by_uid(self, uid: int) -> ContextNode: ...

    def output_leaf(
        self, node: ContextNode, port: str = "out"
    ) -> Tuple[ContextNode, str]: ...

    def stack_of(self, node: ContextNode) -> str: ...


class ContextPrecision(Protocol):
    """The resolved-precision fact a live context part reads."""

    def edge_dtype(self, role: Optional[str], stack_name: str = "") -> str: ...


ResidentRecord = Tuple[object, object, CachedTensor]


class ContextFacts(Protocol):
    """The cache-derivation facts context coverage is allowed to ask for."""

    def context_edges(self, analysis: "ContextAnalysis") -> "ContextEdges": ...

    def cached_node_uids(self, program: ContextProgram) -> FrozenSet[int]: ...

    def resident(
        self, analysis: "ContextAnalysis"
    ) -> Mapping[object, ResidentRecord]: ...

    def workload_dim(self, analysis: "ContextAnalysis", symbol: str) -> Extent: ...


class ContextAnalysis(Protocol):
    """One walked analysis, narrowed to the context owner's input face."""

    program: ContextProgram
    shapes: Layer[Shape]
    kv_lengths: Layer[KVLength]
    resolved_precision: ContextPrecision

    @property
    def _cache_context_facts(self) -> ContextFacts: ...


class ContextEdges(Protocol):
    """The rewritten-edge queries context propagation needs."""

    analysis: ContextAnalysis
    program: ContextProgram

    def covers(self, node: ContextNode) -> bool: ...

    def sources(self, reader: ContextNode, index: int) -> Tuple[ContextNode, ...]: ...

    def absorbed(self) -> Tuple[ContextNode, ...]: ...

    def port_read(
        self, reader: ContextNode, index: int, producer: ContextNode
    ) -> str: ...

    def source(self, reader: ContextNode, index: int) -> Optional[ContextNode]: ...


# -- row geometry shared by cached and live context parts --------------------


def _row_split(axes: Sequence[Extent]) -> Tuple[Optional[int], Optional[int]]:
    """`(inner, rows)` of one cached tensor, per rank — what the quant-scale
    conventions group over: the innermost (channel) axis's extent, and the
    product of every other axis that is neither the batch nor the sequence.

    Both from the one shape — a cached node's resolved output, a recurrent
    state's declared axes — by axis identity and by multiplication: a row
    count divided back out of the flat element count is an answer for
    whatever shape the division assumed. `(None, None)` when there is no
    shape, or it is bound symbolically: scale math is only ever asked
    numerically, so a symbolic extent is recorded as untracked rather than
    coerced."""
    if not axes:
        return None, None
    token = dims.step_token_axes()
    rest = [axis for axis in axes[:-1] if not names_of(axis) & token]
    values = [value_of(axis) for axis in (axes[-1], *rest)]
    if any(varies(value) for value in values):
        return None, None
    inner, rows = int(values[0]), 1
    for value in values[1:]:
        rows *= int(value)
    return inner, rows


def _per_position_elements(
    node: ContextNode,
    *,
    shapes: Layer[Shape],
) -> Optional[Extent]:
    """One cache row's width: the node's output without the batch and the
    sequence axes, asked by identity.

    Not a slice of the leading axes: a K tensor is
    `[B, n_kv_heads, s_ctx, d_head]`, so dropping two leading entries drops the
    head count and the cache comes out `n_kv_heads` times too small. And not a
    division by the workload's `B·s_ctx`: how many rows a node emitted is not
    always the token count. A time-compressing producer writes one row per
    complete window of `m` tokens — its own output sequence axis is
    `floor(s_ctx/m)` — and that is still an axis MADE OF `s_ctx`, so the row
    is the product of the other axes without knowing that it compresses.

    An axis with no name has no identity to drop, and is refused: the walk
    owes that name, and dividing the workload back out downstream answers for
    a shape it assumed.
    """
    shape = shapes.get(node)
    if shape is None or not shape.out:
        return None
    unnamed = [i for i, names in enumerate(shape.names()) if not names]
    if unnamed:
        raise ValueError(
            f"{node.display_path}: cached tensor {list(shape.out)!r} has "
            f"unnamed axis/axes {unnamed}; a cache row is the axes that are "
            f"neither the batch nor the sequence, asked by name"
        )
    return shape.without(*sorted(dims.step_token_axes()))


def _roles(node: ContextNode) -> Tuple[Optional[str], ...]:
    """The operand roles the node's op declares (`OpSpec.input_roles`)."""
    return (
        tuple(node.declaration.input_roles or ())
        if node.declaration is not None
        else ()
    )


def is_view(node: ContextNode) -> bool:
    """Whether the op re-indexes rather than rewrites. Declared, not guessed.

    A COMPONENT counts when every node inside it does — `head_broadcast` is a
    `broadcast` and a `transpose`, `head_merge` a `transpose` and a
    `view_merge`. A ref may point at either the wrapper or its leaves, and a
    walk that stops at the wrapper has stopped at a name rather than at a
    tensor. `is_view_name` is the one classifier.
    """
    return is_view_name(node.op or "")


def _moves(node: ContextNode) -> bool:
    """Whether the node is a collective that moves its operand between ranks
    rather than reducing it (`OpSpec.reduction` is False — declared by every
    collective, by nothing else)."""
    spec = OP_REGISTRY.get(node.op or "")
    return spec is not None and spec.reduction is False


def _restates_kv(node: ContextNode) -> bool:
    """Whether the node is a KV stream marker (`OpSpec.kv_stream_marker`):
    an op that declares the positions law of the stream it emits."""
    spec = OP_REGISTRY.get(node.op or "")
    return spec is not None and spec.kv_stream_marker


def materialized(
    node: Optional[ContextNode],
    cached: FrozenSet[int] = frozenset(),
    *,
    edges: ContextEdges,
    follow_moves: bool = False,
) -> Optional[ContextNode]:
    """The first producer in the chain that actually LANDS a tensor — views
    and broadcasts re-index what somebody else materialised. This is the node
    whose cache declaration (or not) decides how an edge is priced; the
    fan-out walker follows the same chain for the same reason.

    A CACHED node lands one whatever its op: GQA declares `v_split_heads`, a
    head reshape, and to cache a view is precisely to write it down. Walking
    past it reaches the projection that made it, which carries no declaration,
    and the cache then bills nothing — half of GQA's cache traffic.

    With `follow_moves`, cross a non-reducing collective too: it lands the
    same operand on another rank rather than making new context, exactly as
    `covered_context_source` crosses it. The live-marker check needs that
    chain so a cached window past an all-gather or all-to-all is not mistaken
    for live rows."""
    seen: set = set()
    while node is not None and node.uid not in seen:
        seen.add(node.uid)
        if node.uid in cached or not (is_view(node) or (follow_moves and _moves(node))):
            return node
        node = edges.source(node, 0) if node.inputs_obj else None
    return node


def context_sources(
    edges: ContextEdges, seeds: Optional[FrozenSet[int]] = None
) -> Dict[int, ContextCoverage]:
    """Nodes whose output carries authoritative context, each mapped to its
    branch-preserving coverage: the `kv_cached` seeds, live KV markers, their
    re-arrangements, a positional sequence union, a co-positional feature join,
    and a collective that moves any of those between ranks.

    This is the identity `traffic`'s pricing rule and `kv_access` both turn
    on, and it is a
    PEDIGREE, not arithmetic: an edge either reads this step's activations
    or it reads the cache, and which one is decided by where the tensor
    came from — never by comparing sizes. The closure exists because the
    declaration sits on the published child (`kv_a_layernorm`,
    `k_pe_rope`, `v_split_heads`) while the attention op may read them
    through a broadcast-and-concat chain; the chain re-indexes
    cache-resident data without making anything new, so membership
    propagates through it.

    The ancestry is carried branch by branch rather than flattened because a
    positional union can be cache on one axis-extent and live on the next.
    Membership answers "which branches reach the cache"; each branch's rows
    answer how much of the reader's authoritative span belongs to that law;
    and the seed set answers WHICH cache replaces those rows. The three are
    asked at opposite ends of the same chain, one at the union the reader
    points at, the other at the `k_pe_rope` five hops upstream.

    `seeds` defaults to `cached_node_uids(program)`. `kv_access` passes the
    tensors of the caches it resolved, so a reader is traced to the same
    references it records. A ref naming a tensor instead of a `src` is
    traced to the producers the walk bound to it (`Edges`), so a view of a
    cached tensor another layer published is traced as well. Every branch's
    row count is the evaluator's `KVLength`; this function never re-derives
    a cache law from an op name.
    """
    program = edges.program
    facts = edges.analysis._cache_context_facts
    if seeds is None:
        seeds = facts.cached_node_uids(program)
    tensor_by_seed: Dict[int, CachedTensor] = {}
    if seeds:
        for _holder, _entry, tensor in facts.resident(edges.analysis).values():
            tensor_by_seed[tensor.node] = tensor
    pedigree: Dict[int, ContextCoverage] = {
        uid: ContextCoverage(
            branches=(
                ContextBranch(
                    # The evaluator's `KVLength` is authoritative when
                    # it has already stated one (a pooled latent); a
                    # plain projection leaves this unstated rather than
                    # inventing a cache law from its fresh shape.
                    rows=_kv_rows(edges.analysis, program.by_uid(uid)),
                    parts=(
                        KVPartLineage(
                            part_index=0,
                            spec=_part_spec_from_tensor(tensor_by_seed[uid])
                            if uid in tensor_by_seed
                            else _part_spec_from_node(
                                edges.analysis, program.by_uid(uid)
                            ),
                            producer=uid,
                            port="out",
                            seed=uid,
                            law_node=uid,
                            source=tensor_by_seed.get(uid),
                        ),
                    ),
                ),
            ),
            disjoint=True,
        )
        for uid in seeds
    }
    # Every node, wrappers included: a reader's ref may point at the
    # `head_broadcast` COMPONENT rather than its leaf children (`_fanout`
    # crosses the same wrappers by op name), and the admission rule below
    # already limits membership to the re-arranging ops. Across a rewrite,
    # the members a launch absorbed too: a launch that joins two cached
    # tensors and exposes the join (Kimi-K3's MLA decode writes the latent
    # row `[kv_latent | k_pe]` beside its query) hands its readers the same
    # cache-resident rows the unfused join did, and they read it by the
    # member's name.
    nodes = [node for node in program.nodes() if edges.covers(node)]
    nodes.extend(edges.absorbed())
    changed = True
    while changed:
        changed = False
        for node in nodes:
            if node.uid in pedigree:
                continue
            if node.children:
                # A ref may name the wrapper rather than the tensor it
                # publishes, and the wrapper IS that tensor: DeepSeek-V4's
                # attention reads `compressor`, whose cache is declared on
                # its `pooled_out` leaf.
                leaf, _port = program.output_leaf(node)
                if leaf.uid in pedigree:
                    pedigree[node.uid] = pedigree[leaf.uid]
                    changed = True
                    continue
            refs = tuple(node.inputs_obj or ())
            sources = [edges.sources(node, index) for index in range(len(refs))]
            if not sources or not all(sources):
                continue
            spec = OP_REGISTRY.get(node.op or "")
            if spec is not None and spec.kv_stream_union:
                if not all(s.uid in pedigree for found in sources for s in found):
                    continue
                operand_branches = [
                    pedigree[source.uid].branches
                    for found in sources
                    for source in found
                    if source.uid in pedigree
                ]
                schemas = [
                    branch.schema
                    for branches in operand_branches
                    for branch in branches
                ]
                if schemas and any(
                    not schemas[0].compatible(other) for other in schemas[1:]
                ):
                    raise ValueError(
                        f"{node.display_path}: sequence-unions KV streams "
                        "whose row schemas disagree"
                    )
                branches: List[ContextBranch] = []
                # Positional concatenation, in declared input order. A source
                # that resolved to several stream producers is co-positional
                # (this call reads one of them), not another sequence branch.
                for found in sources:
                    if len(found) == 1:
                        branches.extend(pedigree[found[0].uid].branches)
                        continue
                    rows = _one_row(pedigree[found[0].uid])
                    branches.extend(
                        replace(branch, rows=rows)
                        for source in found
                        for branch in pedigree[source.uid].branches
                    )
                coverage = ContextCoverage(tuple(branches), disjoint=True)
            elif is_join_name(node.op or ""):
                if not all(s.uid in pedigree for found in sources for s in found):
                    continue
                if node.op == "kv_feature_concat":
                    operand_coverages = [
                        pedigree[source.uid] for found in sources for source in found
                    ]
                    if any(
                        len(coverage.branches) != 1 for coverage in operand_coverages
                    ):
                        raise ValueError(
                            f"{node.display_path}: logical feature rows join "
                            "single positional streams; feature-joining "
                            "positional unions is refused"
                        )
                    rows = _one_row(operand_coverages[0])
                    for operand in operand_coverages[1:]:
                        other = _one_row(operand)
                        if not same_law(rows, other):
                            raise ValueError(
                                f"{node.display_path}: logical feature rows "
                                f"join operands with different row counts "
                                f"{rows!r} and {other!r}"
                            )
                    parts: List[KVPartLineage] = []
                    for coverage in operand_coverages:
                        for part in coverage.branches[0].parts:
                            parts.append(
                                replace(part, part_index=len(parts), law_node=node.uid)
                            )
                    coverage = ContextCoverage(
                        (ContextBranch(rows=rows, parts=tuple(parts)),), disjoint=False
                    )
                    pedigree[node.uid] = coverage
                    changed = True
                    continue
                # A feature JOIN reads co-positional branches: each input
                # describes the same rows, so seeds (and feature ownership)
                # stay separate while row counts do not add.
                joined = [pedigree[source.uid] for found in sources for source in found]
                merged = _join_positional(joined)
                if merged is not None:
                    # A feature join of positional unions is co-positional
                    # PER SEGMENT: the same `[cached, live]` segmentation in
                    # each feature part keeps its row counts and takes the
                    # union of that segment's seeds.
                    coverage = merged
                else:
                    rows = _one_row(joined[0])
                    coverage = ContextCoverage(
                        tuple(
                            replace(branch, rows=rows)
                            for found in joined
                            for branch in found.branches
                        ),
                        disjoint=False,
                    )
            elif is_view(node) or _restates_kv(node) or _moves(node):
                # Re-indexing of ONE tensor. Only the first source is the
                # tensor; a slice's bounds are not cache reads however they
                # were computed. A stream's producers are its layers' one
                # tensor each, so all of them. A KV stream marker over cached
                # rows (`kv_stream_marker`: a pooled latent, a window) states
                # their law and moves nothing, so its output is those rows:
                # DeepSeek-V4.1's CSA2 reads its compressed KV through one
                # and its window through another, and the score past them
                # is the cache's reader. A collective that MOVES its operand
                # (`_moves`) is the same rows on another rank: a prefill
                # context-parallel rank all-gathers the latent it cached
                # before the attention reads it.
                landed_sources = []
                for source in sources[0]:
                    landed = materialized(source, seeds, edges=edges, follow_moves=True)
                    if landed is not None and landed.children:
                        # A component's output leaf is the tensor it lands;
                        # the wrapper's UID is only namespace for that leaf.
                        landed, _port = program.output_leaf(landed)
                    landed_sources.append(landed)
                if _restates_kv(node) and not any(
                    landed is not None and landed.uid in seeds
                    for landed in landed_sources
                ):
                    # A live marker has no cache seed, but its rows are still
                    # first-class context: a mixed union must preserve this
                    # branch and traffic must bill it as activation.
                    # The marker states the branch law; the rows themselves
                    # were landed by its input. Structural checks compare that
                    # law with the input's actual output, not with the
                    # zero-cost marker that repeats it.
                    live_producer = next(
                        (landed.uid for landed in landed_sources if landed is not None),
                        None,
                    )
                    live_source = next(
                        (landed for landed in landed_sources if landed is not None),
                        None,
                    )
                    live_port = (
                        edges.port_read(node, 0, live_source)
                        if live_source is not None
                        else "out"
                    )
                    live_node = (
                        program.by_uid(live_producer)
                        if live_producer is not None
                        else node
                    )
                    coverage = ContextCoverage(
                        branches=(
                            ContextBranch(
                                rows=_kv_rows(edges.analysis, node),
                                parts=(
                                    KVPartLineage(
                                        part_index=0,
                                        spec=_part_spec_from_node(
                                            edges.analysis, live_node, live_port
                                        ),
                                        producer=live_producer,
                                        port=live_port,
                                        seed=None,
                                        law_node=node.uid,
                                        source=EdgePort(
                                            producer=live_producer
                                            if live_producer is not None
                                            else node.uid,
                                            port=live_port,
                                        ),
                                    ),
                                ),
                            ),
                        ),
                        disjoint=True,
                    )
                    pedigree[node.uid] = coverage
                    changed = True
                    continue
                if not all(s.uid in pedigree for s in sources[0]):
                    continue
                found = sources[0]
                if len(found) == 1:
                    coverage = pedigree[found[0].uid]
                    if _restates_kv(node):
                        rows = _kv_rows(edges.analysis, node)
                        coverage = ContextCoverage(
                            tuple(
                                # Keep the branch's landed producer: a marker's
                                # output shape can already state the reader's
                                # cache span, which is not its fresh-row count.
                                replace(
                                    branch,
                                    rows=rows,
                                    parts=tuple(
                                        replace(part, law_node=node.uid)
                                        for part in branch.parts
                                    ),
                                )
                                for branch in coverage.branches
                            ),
                            disjoint=True,
                        )
                else:
                    # The several producers an inner stream names all hold
                    # this call's rows; their branches describe alternative
                    # producers, not additional positions.
                    rows = _one_row(pedigree[found[0].uid])
                    coverage = ContextCoverage(
                        tuple(
                            replace(branch, rows=rows)
                            for source in found
                            for branch in pedigree[source.uid].branches
                        ),
                        disjoint=False,
                    )
            else:
                continue
            pedigree[node.uid] = coverage
            changed = True
    return pedigree


def _part_spec_from_tensor(tensor: CachedTensor) -> KVPartSpec:
    """The structural half of a cached feature part.

    The byte law stays on the ``CachedTensor``; this record is the structural
    schema a sequence union compares.
    """
    return KVPartSpec(
        kind=tensor.kind,
        elements=tensor.elements,
        inner=tensor.inner,
        rows=tensor.rows,
        format=tensor.resolved_format,
        positions_over=tensor.positions_over,
    )


def _fused_origin_uid(node: ContextNode, port: str) -> int:
    """The origin whose output a fused launch publishes on `port`."""
    if not isinstance(node, FusedNode):
        return node.uid
    published = port or "out"
    origins = [
        origin for origin, exposed in node.output_ports.items() if exposed == published
    ]
    if not origins:
        origins = [
            origin
            for (origin, _origin_port), exposed in node.secondary_ports.items()
            if exposed == published
        ]
    if len(origins) != 1:
        raise ValueError(
            f"{node.display_path}: fused launch publishes {published!r} "
            f"from {len(origins)} members; a context row needs one"
        )
    return origins[0]


def _part_spec_from_node(
    analysis: ContextAnalysis, node: ContextNode, port: str = "out"
) -> KVPartSpec:
    """The structural half of a live feature part.

    Cached parts are richer because the cache derivation already resolved their
    format and scale geometry. A live part still states its actual shape and a
    plain format from the edge's dtype; a quantized live edge can carry its
    activation format in ``KVPartLineage.source`` without collapsing it here.
    """
    node = analysis.program.by_uid(_fused_origin_uid(node, port))
    shape = analysis.shapes.get(node.uid)
    axes = tuple(shape.out or ()) if shape is not None else ()
    elements = (
        _per_position_elements(node, shapes=analysis.shapes)
        if shape is not None
        else None
    )
    inner, rows = _row_split(axes)
    dtype = (node.output_dtype or {}).get("") or analysis.resolved_precision.edge_dtype(
        node.role, analysis.program.stack_of(node)
    )
    return KVPartSpec(
        kind=None,
        elements=elements,
        inner=inner,
        rows=rows,
        format=CacheFormat.plain(dtype),
        positions_over=1,
    )


def _kv_rows(analysis: ContextAnalysis, node: ContextNode) -> Optional[Extent]:
    """The authoritative rows the evaluator says this tensor carries."""
    length = analysis.kv_lengths.get(node.uid)
    return None if length is None else length.read


def _one_row(coverage: ContextCoverage) -> Extent:
    """The one row count a set of co-positional branches shares."""
    if not coverage.branches:
        return 0
    rows = coverage.branches[0].rows
    if any(branch.rows != rows for branch in coverage.branches[1:]):
        raise ValueError(
            "co-positional context branches declare different row counts: "
            + ", ".join(repr(branch.rows) for branch in coverage.branches)
        )
    return rows


def _storage_shape(branch: ContextBranch) -> Tuple[bool, ...]:
    """The cached/live shape of one positional branch, feature part by part.

    Feature parts that share a position can each be cached or live, so the
    scalar question "is this branch cached?" is not enough to prove that two
    feature operands describe the same storage segment.
    """
    return tuple(part.seed is not None for part in branch.parts)


def _coverage_law(
    coverage: Optional[ContextCoverage], laws: Mapping[int, Extent]
) -> Extent:
    """Rows a coverage's seeds can actually supply.

    A positional union adds its branches.  Inside one branch, feature parts
    describe the same rows, so their stored laws agree and the maximum is
    the row count; summing them would count a position once per feature.
    A co-positional feature join is the one-branch case of that rule.
    """
    if coverage is None:
        return 0
    if not coverage.disjoint:
        seeds = coverage.seeds
        if not seeds:
            return 0
        ordered = [laws.get(seed, 0) for seed in sorted(seeds)]
        out = ordered[0]
        for other in ordered[1:]:
            out = where(sp.Gt, (other, out), other, out)
        return out
    branch_laws = []
    for branch in coverage.branches:
        seeds = branch.seeds
        if not seeds:
            branch_laws.append(0)
            continue
        ordered = [laws.get(seed, 0) for seed in sorted(seeds)]
        branch_law = ordered[0]
        for other in ordered[1:]:
            branch_law = where(sp.Gt, (other, branch_law), other, branch_law)
        branch_laws.append(branch_law)
    return sum(branch_laws)


def _join_positional(joined: Sequence[ContextCoverage]) -> Optional[ContextCoverage]:
    """Merge same-shaped positional unions for a feature-axis join.

    A feature join is co-positional when every operand describes the same
    rows.  That answer is per segment for operands that are themselves
    positional unions: `concat([latent_union, rope_union])`, where each
    operand is `[cached s_kv] ++ [live n_verify]`, agrees that segment 0 is
    cached and segment 1 is live, but no single row count describes either
    operand.

    Returns the merged segments when every operand has that same shape.
    Returns ``None`` for the ordinary single-row case, which the caller's
    co-positional path already answers.  Refuses, rather than guesses, when
    segment counts, rows, or cached/live storage disagree.
    """
    if len(joined) < 2:
        return None
    if not any(coverage.disjoint and len(coverage.branches) > 1 for coverage in joined):
        return None
    if not all(coverage.disjoint and len(coverage.branches) > 1 for coverage in joined):
        raise ValueError(
            "feature-joining positional segments requires every operand "
            "to be a positional union; one operand is a plain positional "
            "stream"
        )
    first = joined[0]
    for other in joined[1:]:
        if not other.disjoint:
            raise ValueError(
                "feature-joining positional segments requires every operand "
                f"to be a positional union; operand rows {other.rows!r} are "
                "not segmented"
            )
        if len(other.branches) != len(first.branches):
            raise ValueError(
                "feature-joining positional segments requires the same "
                f"segment count in every operand: {len(first.branches)} and "
                f"{len(other.branches)} disagree"
            )
    merged: List[ContextBranch] = []
    for at, branch in enumerate(first.branches):
        parts = list(branch.parts)
        storage = _storage_shape(branch)
        for other in joined[1:]:
            part_branch = other.branches[at]
            if not same_law(part_branch.rows, branch.rows):
                raise ValueError(
                    f"feature-join segment {at} disagrees on row counts "
                    f"{branch.rows!r} and {part_branch.rows!r}"
                )
            other_storage = _storage_shape(part_branch)
            if other_storage != storage:
                raise ValueError(
                    f"feature-join segment {at} mixes cached and live rows "
                    f"across operands: storage {storage!r} and "
                    f"{other_storage!r} disagree"
                )
            parts.extend(
                replace(part, part_index=len(parts)) for part in part_branch.parts
            )
        merged.append(replace(branch, parts=tuple(parts)))
    return ContextCoverage(tuple(merged), disjoint=True)


def producer_fresh_rows(
    node: Optional[ContextNode], shapes: Layer[Shape], port: str = "out"
) -> Optional[Extent]:
    """The fresh sequence rows a producer's actual output lands.

    Row identity is read from the dimension registry (the one classification
    of what a symbol counts), not from an op name. This is deliberately a
    producer fact for structural checks and branch clipping; authoritative
    reader coverage comes from `KVLength`.
    """
    if node is None:
        return None
    shape = shapes.get(_fused_origin_uid(node, port))
    axes = tuple(
        extent
        for extent in ((shape.out or ()) if shape else ())
        if names_of(extent) & sequence_axes()
    )
    if not axes:
        return None
    if len(axes) > 1:
        raise ValueError(
            f"{node.display_path}: a context producer has multiple sequence "
            f"axes {axes!r}, so its fresh row count is not one fact"
        )
    return axes[0]


def covered_context_source(
    node: Optional[ContextNode],
    coverage: Mapping[int, ContextCoverage],
    edges: ContextEdges,
) -> Optional[ContextNode]:
    """The nearest actual source that carries context coverage.

    Unlike `materialized`, this stops at a KV stream marker. A marker may be a
    view of a cache seed, but its `KVLength` — not the seed's fresh shape — is
    the branch fact a mixed union needs.
    """
    seen: set = set()
    while node is not None and node.uid not in seen:
        seen.add(node.uid)
        if node.uid in coverage:
            return node
        if node.children:
            node, _port = edges.program.output_leaf(node)
            continue
        # Do not walk backwards through a kernel: coverage is a propagation
        # fact, and a reader of a newly computed tensor does not inherit the
        # cache that tensor's operand once came from.
        if not (is_view(node) or _restates_kv(node) or _moves(node)):
            return None
        node = edges.source(node, 0) if node.inputs_obj else None
    return None


@dataclass(frozen=True)
class EdgePort:
    """One physical output port a KV feature part came from.

    This is identity, not a weak copy of the tensor: traffic resolves the
    authoritative width and quantization record from the producer port
    (`declared_output`), so a quantized edge is never collapsed to a bare
    dtype here.
    """

    producer: int
    port: str = "out"


@dataclass(frozen=True)
class KVPartSpec:
    """The structural half of one KV feature part.

    This is what two streams must agree on before a sequence union can claim
    they carry the same row schema. It deliberately excludes producer, seed,
    law, and fusion port: those are branch-local lineage, not structure.
    """

    kind: Optional[str] = None
    elements: Optional[Extent] = None
    inner: Optional[Extent] = None
    rows: Optional[int] = None
    format: Optional[CacheFormat] = None
    positions_over: int = 1


@dataclass(frozen=True)
class KVRowSchema:
    """The structure of one composite KV row.

    A row is a tuple of feature parts. Sequence-union compatibility is part
    order and feature geometry; kind, format and the NUMBER of rows are
    branch-local facts. A sequence union exists precisely to add two row
    counts, so requiring them to agree would refuse every cached-history +
    live-query block.
    """

    parts: Tuple[KVPartSpec, ...] = ()

    def compatible(self, other: "KVRowSchema") -> bool:
        if len(self.parts) != len(other.parts):
            return False
        return all(
            same_law(left.elements, right.elements)
            and same_law(left.inner, right.inner)
            and left.positions_over == right.positions_over
            for left, right in zip(self.parts, other.parts, strict=True)
        )


@dataclass(frozen=True)
class KVPartLineage:
    """One feature part's lineage inside one positional branch."""

    part_index: int
    spec: KVPartSpec
    producer: Optional[int] = None
    port: Optional[str] = None
    seed: Optional[int] = None
    law_node: Optional[int] = None
    source: Optional[Union[CachedTensor, EdgePort]] = None


@dataclass(frozen=True)
class ContextBranch:
    """One positional branch of a context stream.

    A branch carries the row count and one lineage record per feature part.
    The legacy scalar views (`seeds`, `producer`, `law_node`) are derived for
    callers that have not yet become part-aware; new code must read `parts`.
    """

    rows: Optional[Extent]
    parts: Tuple[KVPartLineage, ...] = ()

    @property
    def seeds(self) -> FrozenSet[int]:
        return frozenset(part.seed for part in self.parts if part.seed is not None)

    @property
    def producer(self) -> Optional[int]:
        producers = {part.producer for part in self.parts}
        return next(iter(producers)) if len(producers) == 1 else None

    @property
    def law_node(self) -> Optional[int]:
        laws = {part.law_node for part in self.parts}
        return next(iter(laws)) if len(laws) == 1 else None

    @property
    def schema(self) -> KVRowSchema:
        return KVRowSchema(tuple(part.spec for part in self.parts))


@dataclass(frozen=True)
class ContextCoverage:
    """Branch-preserving coverage of an authoritative context stream.

    `disjoint` is True only for a sequence union, where branch rows add. A
    feature join is co-positional: its branches describe different feature
    parts of the same rows, so adding their row counts would count positions
    once per feature.
    """

    branches: Tuple[ContextBranch, ...]
    disjoint: bool

    @property
    def seeds(self) -> FrozenSet[int]:
        return frozenset(seed for branch in self.branches for seed in branch.seeds)

    @property
    def mixed(self) -> bool:
        """A context that mixes cache and live rows.

        The mix may be positional (one sequence branch seeded, another live)
        or feature-wise (one composite branch carrying a cached part beside a
        live part). In both cases the reader's span must be settled part by
        part rather than replaced by one cache law.
        """
        feature_rows = any(len(branch.parts) > 1 for branch in self.branches)

        def branch_is_live(branch: ContextBranch) -> bool:
            if not feature_rows:
                return not branch.seeds
            if not branch.seeds:
                return True
            return bool(branch.seeds) and any(
                part.seed is None for part in branch.parts
            )

        return bool(
            self.seeds and any(branch_is_live(branch) for branch in self.branches)
        )

    @property
    def rows(self) -> Optional[Extent]:
        if not self.branches:
            return 0
        if any(branch.rows is None for branch in self.branches):
            return None
        return (
            sum(branch.rows for branch in self.branches)
            if self.disjoint
            else self.branches[0].rows
        )


@dataclass(frozen=True)
class ContextSpanGap:
    """One authoritative context branch a producer's fresh rows do not cover.

    A seeded branch is covered only by the read law of one of its persistent
    seeds, not by the seed's name alone. A live branch has nowhere else to
    come from and must be fresh.
    """

    reader: int
    reader_display: str
    input_index: int
    producer: int
    producer_display: str
    rows: Extent
    fresh_rows: Optional[Extent]
    uncovered: Extent
    seeds: FrozenSet[int] = frozenset()


def _input_rows(dims: Optional[Sequence[Extent]]) -> Optional[Extent]:
    axes = tuple(
        extent for extent in (dims or ()) if names_of(extent) & sequence_axes()
    )
    if len(axes) > 1:
        raise ValueError(
            f"an input carries multiple sequence axes {axes!r}, so its "
            "authoritative row count is not one fact"
        )
    return axes[0] if axes else None


def context_span_gaps(analysis: ContextAnalysis) -> Tuple[ContextSpanGap, ...]:
    """Uncovered excess in every leaf's authoritative K/V input spans.

    This is a structural fact from the one walk: rewritten edges, actual
    shapes, branch coverage, and the evaluator's `KVLength`. It is not a
    traffic total and does not use `KVAccess.reads` or `key_slots` as a proxy.
    """
    facts = analysis._cache_context_facts
    program = analysis.program
    edges = facts.context_edges(analysis)
    coverage = context_sources(edges)
    cached = facts.cached_node_uids(program)
    laws: Dict[int, Extent] = {}
    cache_len = facts.workload_dim(analysis, "s_kv")
    for _holder, _entry, tensor in facts.resident(analysis).values():
        # STORAGE availability, not the producer's own read selection.  A DSA
        # target keeps every position so an indexer can choose from it, while
        # its own kernel reads only the chosen top-k; a draft borrowing that
        # cache may read a wider selection.  Asking the read law here turned
        # the unselected stored rows into a false gap.  A sliding window,
        # compressed latent, or uncached local projection still states its
        # smaller stored law and is still checked.
        positions = ratio(
            tensor.positions(cache_len, read=False), tensor.positions_over, empty=0
        )
        laws[tensor.node] = (
            positions
            if tensor.node not in laws
            else where(
                sp.Gt, (positions, laws[tensor.node]), positions, laws[tensor.node]
            )
        )

    def _gap(
        reader: ContextNode,
        index: int,
        producer: ContextNode,
        rows: Extent,
        fresh: Optional[Extent],
        seeds: FrozenSet[int] = frozenset(),
        *,
        covered: Optional[Extent] = None,
    ) -> Optional[ContextSpanGap]:
        if rows is None:
            return None
        # Seeds in one branch are co-positional feature parts of the SAME
        # rows (an MLA latent and its RoPE key, for example).  Their stored
        # row counts agree; adding them would count each position once per
        # feature and could hide a genuine gap.  Take the largest stored law,
        # which is also the available-row answer for those shared positions.
        if covered is None:
            covered = sum(laws.get(seed, 0) for seed in seeds)
        fresh_rows = value_of(fresh) if fresh is not None else 0
        cached_rows = value_of(covered)
        # Fresh and cached rows cover different positions: a chunked-prefill
        # SWA reader attends its fresh suffix and the cached `window - 1`
        # rows before it. Taking the wider of the two would call that
        # intersection-shaped union a gap; the sum is the available-row upper
        # bound, so it cannot hide a genuinely missing live or cache row.
        available = fresh_rows + cached_rows
        excess = value_of(rows) - available
        uncovered = where(sp.Gt, (excess, 0), excess, 0)
        # WHETHER THIS READER IS COVERED IS ANSWERED OR REFUSED, never read
        # at the point the walk happens to hold. It is a magnitude question
        # — is nothing left over? — so `is_zero` asks it: a number answers,
        # a law in the workload's symbols is refused (`Undecided`).
        #
        # The refusal is the whole of this choice, so: `uncovered` is
        # deliberately the cases it is, and those cases ARE the per-point
        # answer, which is why the record carries them — but what is decided
        # here is whether there is a RECORD, and the tuple this returns is
        # the walk's, read unchanged at every batch and context, so `where`
        # cannot write "no record at these points and one at those". Taking
        # the identity instead (`same_law(uncovered, 0)`, which is what
        # comparing the value halves came to) keeps a record wherever SymPy
        # merely cannot prove coverage: a symbolic prefill of DeepSeek-V4.1
        # reported 22 gaps and a Gemma-2 chunked prefill 2, every one
        # reading `uncovered = 0`, where the walk made at that same point
        # reported none — a law disagreeing with every point it answers.
        # And `require` is not this function's to call: coverage is a fact
        # about the spec and the rewritten graph, not a condition on the
        # admitted workload, and a post-walk reader may not add conditions
        # to the domain of a walk that is already over.
        #
        # So a symbolic walk is told this reader's coverage is not decidable
        # from the law rather than handed a list that is wrong. Making it
        # decidable is the spec's or the engine's job: state the covering
        # rows so `rows - (fresh + cached)` settles.
        if is_zero(uncovered):
            return None
        return ContextSpanGap(
            reader=reader.uid,
            reader_display=reader.display_path,
            input_index=index,
            producer=producer.uid,
            producer_display=producer.display_path,
            rows=rows,
            fresh_rows=fresh,
            uncovered=uncovered,
            seeds=seeds,
        )

    def _producer_of(branch: ContextBranch) -> ContextNode:
        producer_uid = branch.producer
        if producer_uid is None:
            for part in branch.parts:
                if part.producer is not None:
                    producer_uid = part.producer
                    break
        if (
            producer_uid is None
            and branch.parts
            and isinstance(branch.parts[0].source, EdgePort)
        ):
            producer_uid = branch.parts[0].source.producer
        if producer_uid is not None:
            return program.by_uid(producer_uid)
        landed = materialized(source, cached, edges=edges)
        return landed if landed is not None else source

    out: List[ContextSpanGap] = []
    for reader in program.nodes():
        if reader.children or not edges.covers(reader):
            continue
        shape = analysis.shapes.get(reader.uid)
        for index, refs in enumerate(() if shape is None else shape.ins):
            source = edges.source(reader, index)
            if source is None:
                continue
            covered = covered_context_source(source, coverage, edges)
            found = coverage.get(covered.uid) if covered is not None else None
            if found is None:
                roles = _roles(reader)
                if index >= len(roles) or roles[index] not in ("k", "v"):
                    continue
            rows = _input_rows(refs)
            if rows is None:
                continue
            if found is not None and all(
                branch.rows is not None for branch in found.branches
            ):
                for branch in found.branches:
                    for part in branch.parts:
                        producer = _producer_of(replace(branch, parts=(part,)))
                        seeds = (
                            frozenset((part.seed,))
                            if part.seed is not None
                            else frozenset()
                        )
                        out.append(
                            _gap(
                                reader,
                                index,
                                producer,
                                branch.rows,
                                producer_fresh_rows(producer, analysis.shapes),
                                seeds,
                            )
                        )
                continue
            producer = (
                _producer_of(found.branches[0])
                if found is not None and found.branches
                else None
            )
            if producer is None:
                landed = materialized(source, cached, edges=edges)
                producer = landed if landed is not None else source
            out.append(
                _gap(
                    reader,
                    index,
                    producer,
                    found.rows
                    if found is not None and found.rows is not None
                    else rows,
                    producer_fresh_rows(producer, analysis.shapes),
                    found.seeds if found is not None else frozenset(),
                    covered=_coverage_law(found, laws),
                )
            )
    return tuple(gap for gap in out if gap is not None)


__all__ = [
    "ContextBranch",
    "ContextCoverage",
    "ContextSpanGap",
    "EdgePort",
    "KVPartLineage",
    "KVPartSpec",
    "KVRowSchema",
    "context_sources",
    "context_span_gaps",
    "covered_context_source",
    "is_view",
    "materialized",
    "producer_fresh_rows",
]
