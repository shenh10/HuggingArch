"""`Traffic` — bytes moved to and from HBM, derived rather than propagated.

Why derived
-----------
Every other layer answers a question about a node in isolation and is built as
the walk descends. Traffic is a pure function of layers that already exist —
shapes, storage, formats — plus the deployment's precision, so it is computed from
whatever graph you are holding rather than carried across changes to it.

That is not a convenience. It is why a fusion's saving needs no arithmetic: the
fused node's traffic is computed from ITS boundary, which no longer includes the
intermediates, and the saving is simply `Σ pre − Σ post` — no "subtract the
eliminated buffer" logic exists to get wrong. A traffic value that had to be
`rebase`d across a rewrite would need a combine that is neither a sum (flash
attention exists precisely to not materialise the score matrix) nor a
projection, and there is no such thing.

The four terms, and the fifth
-----------------------------
    weight_reads      the parameters, at their storage format
    metadata_reads    the scales that come with them
    act_reads         what the node's inputs carry
    act_writes        what its output carries
    kv_reads          the cache, where an edge could not carry it

The fifth is separate because the cache is not in the dataflow: no node
produces it. A decode step's K/V leaves emit one token while attention reads
`s_kv` of them, so the cache read can never be an edge weight on the graph.

It is a COMPLEMENT, not a second copy. An edge whose span its source
materialised in full — a prefill attending what it just wrote — carries every
cache byte in `act_reads`, and lands nothing in `kv_reads`; an edge that spans
more than its source produced is reading the cache, so the cache's law
replaces its price entirely and lands there instead. Either way each byte is
counted once, which is why the split needs no phase case and why both terms go
into the per-op rows downstream.

A recurrent state is the one cache no edge carries in either direction: its
carrier reads it where the step continues a sequence (`s_past` > 0 — decode,
a prefix-cached prefill) and writes it back every step, a fresh prefill
included. The read lands in `kv_reads`; the write is a term of the carrier's
`act_writes` at the state's own format (`_state_writes`).

What makes it derivable anyway is that the cache IS declared, and `eval.cache`
is where that declaration is assembled: which nodes a component keeps, at what
dtype, and under which positions law each of them grows. This module asks it
for the read side at the length the walk ran at, and does not do the
arithmetic itself.

That separation is not filing. Doing it here would mean summing the cached
nodes into one per-token figure and multiplying by `s_kv` — correct for a dense
cache, and the same dense answer for a sliding window, a compressed latent and
a recurrent state, none of which grow that way. The unit has to be the tensor,
and once it is, the layer holding two tensors under two different laws stops
being a case.

Dtypes
------
Weights get theirs from `Representation.resident` — what the deployment holds,
which defaults to what the checkpoint saved and differs when a precision
profile converts it. An edge's width is the producing leaf's, as the profile's
activation table decides it — the model's own dtype when no rule selects it —
and a cached tensor's is its own format (`eval.cache`), on both sides: the
leaf that writes it (`cache.landed_by`) writes the format's record — data,
unquantised tail and the scales riding each position — and every same-step
reader of that edge, through views, joins and the launch that absorbed the
writer, reads it at that size (`declared_output`), which is the size the
cache law bills a later step's read of it at. Every one of them is
`Analysis.resolved_precision`'s answer; nothing here holds a width.

A leaf that multiplies a stored weight held wider than its activation —
DeepSeek-V4's F32 hyper-connection `hc_*_fn`, an F32 router gate — COMPUTES
in the weight's dtype (`weight_promotion`): the type promotion of a mixed
BF16 x F32 product, which decides the peak column its FLOPs are timed at
and the MMA family its cell is keyed on. The weight is the one the leaf
streams (`streamed_formats`), at its resident format, so the checkpoint's
declaration decides it and a framework that upcasts a BF16 weight at load
does not.

It does NOT widen what the leaf writes. The width of a tensor is its
edge's declaration; a promotion is about the arithmetic, and the kernels
narrow in registers as they store (both frameworks' iHC post allocate
their output at the sub-block operand's dtype). Writing the product wide
would send fp32 down the graph after it, and the graph would then need a
cast node to bring it back that no kernel launches.
"""
from __future__ import annotations

import functools as functools
from dataclasses import dataclass, replace
from typing import (Any, Dict, FrozenSet, Iterable, Iterator, List,
                    Mapping, Optional, Sequence, Tuple)

import sympy as sp

from ..dims import get as dim_symbol  # noqa: F401
from ..dtypes import dtype_bytes
from ..op_names import is_join_name as is_join_name
from ..ops import (OP_REGISTRY, ShapeKind, is_identity_source,
                   passes_a_lone_operand, reads_input_shape_only,
                   reads_own_output, attention_kernel as attention_kernel,
                   DISPATCH_OP as DISPATCH_OP,
                   gather_source as gather_source,
                   repeats_input as repeats_input)
from . import cache
from .cache import (Edges,
                    ContextBranch as ContextBranch,
                    ContextCoverage as ContextCoverage,
                    context_sources as _context_sources,
                    covered_context_source as _covered_source,  # noqa: F401
                    is_view as _is_view,
                    materialized as _materialized)  # noqa: F401
from .tensor_rows import pair_stored
from .dim import (ceil_div as ceil_div, exact as exact, exact_div, minimum,
                  expr_of as expr_of, ratio, same_law, value_of,
                  names_of as names_of, where)
from .launch import (FusedNode as FusedNode,
                     score_matrix_owner as score_matrix_owner)
from .layer import Layer, Rewrite
from .activation_edges import iteration_classes
from .refusal import SpecRefusal as SpecRefusal
from .values import Extent, product
from .node import Identified
from .traffic_contracts import (
    CastLaunch, TableRead, Traffic, TrafficGeometry,
    _EdgeBranchRead as _EdgeBranchRead,
    _EdgePartRead as _EdgePartRead,
    _EdgeRead, _PortWrite,
)
from .traffic_formats import (
    Streamed as Streamed, Written as Written,
    _borrowed_sources as _borrowed_sources,
    matmul_operands as matmul_operands,
    multiplies_weight as multiplies_weight,
    read_representations as read_representations,
    reader_format as reader_format,
    streamed_formats as streamed_formats,
    streamed_sources as streamed_sources,
    weight_promotion as weight_promotion,
    weight_promotions as weight_promotions,
    widest_format as widest_format,
)
from .traffic_reads import (
    _activation_reads as _activation_reads,
    _always as _always,
    _branch_fresh_rows as _branch_fresh_rows,
    _cache_view_frame_divisor as _cache_view_frame_divisor,
    _carries_heads as _carries_heads,
    _ContextPart as _ContextPart,
    _ContextSplit as _ContextSplit,
    _copied as _copied,
    _elements as _elements,
    _Fanout as _Fanout,
    _fanout as _fanout,
    _fanout_factor as _fanout_factor,
    _feature_part_reads as _feature_part_reads,
    _feature_part_shares as _feature_part_shares,
    _format_width as _format_width,
    _gathered_reads as _gathered_reads,
    _head_axes as _head_axes,
    _head_extent as _head_extent,
    _inner_of as _inner_of,
    _is_one as _is_one,
    _keeps_rows as _keeps_rows,
    _leaves_of as _leaves_of,
    _moves_what_it_is_handed as _moves_what_it_is_handed,
    _net_of_fanout as _net_of_fanout,
    _NotHead as _NotHead,
    _one_cache_law as _one_cache_law,
    _own_fanout as _own_fanout,
    _part_written as _part_written,
    _port_of as _port_of,
    _promoted as _promoted,
    _query_rows as _query_rows,
    _query_share as _query_share,
    _record_width as _record_width,
    _repeats_nothing as _repeats_nothing,
    _settle_gathered_live_reads as _settle_gathered_live_reads,
    _spans_in_whole_frame as _spans_in_whole_frame,
    _split_context as _split_context,
    _wider as _wider,
    _written_formats as _written_formats,
    declared_output as declared_output,
    ElementCopy as ElementCopy,
    produced_dtype as produced_dtype,
    produced_width as produced_width,
)


def declared_input(node: Identified, program: Any = None,
                   launch_of: Optional[Mapping[int, Any]] = None,
                   cached: Optional[Mapping[int, Any]] = None,
                   shapes: Any = None) -> Optional["Written"]:
    """How the op declares its input side is written, `None` where it
    carries real activations; the output side is `declared_output`.

    An `embedding` reads int32 token IDs; a `dsa_topk_mask` writes int32
    indices. Neither side is an activation, so pricing it at the deployment's
    activation dtype counts bytes the kernel never moves at that width. The
    declaration lives on the op — `OpSpec.input_dtype` / `output_dtype` —
    because which tensors are indices is a fact about the operation, not
    about the deployment.

    The input override exists for tensors that enter from OUTSIDE the graph
    (token IDs have no producer node). For a within-graph edge the output
    declaration is the authoritative one, and `derive` prices a reader's edge
    by its producer's declaration — the width is a property of the tensor,
    not of whoever reads it.
    """
    from ..ops import OP_REGISTRY

    if node.provenance == "comm":
        # A collective moves one tensor: it reads what it writes.
        return declared_output(node, program, launch_of, cached=cached,
                               shapes=shapes)
    spec = OP_REGISTRY.get(node.op or "")
    if spec is None or spec.input_dtype is None:
        return None
    return Written(float(dtype_bytes(spec.input_dtype)), spec.input_dtype)


@dataclass
class TensorReaders:
    """Who reads a node's output: the graph's edges, and what reads a tensor
    beyond them.

    One question, asked wherever a quantised write moves across an element
    copy — the cast graft moving a cast above it (`inference.
    materialize_cast`) and fusion reading a cast through views
    (`fusion.ViewChains`): the copy may change what it writes only if the
    readers in hand are ALL that read it. Beyond the edges, a tensor is read
    when it is cached (`cache.cached_node_uids`) or carries context
    (`cache.context_sources`: a KV marker view reads the cache's positions
    past its edge), a stream a later layer reads (`SpecIRTree.
    stream_writes`), a block template's output, a model-level node (stages
    read those by name: an aux stack's `inputs:`, a handoff), or a
    component's published output (`_published`)."""

    program: Any
    #: Node uids whose output something reads past the graph's edges, as
    #: given; None to find them on `graph` when first asked (`pinned`).
    pinned_uids: Optional[FrozenSet[int]] = None
    analysis: Any = None
    graph: Any = None
    rewrite: Any = None
    _by_source: Optional[Dict[Tuple[int, str], List[Tuple[Any, int]]]] = None

    @classmethod
    def of(cls, analysis: Any, program: Any, *, graph: Any = None,
           rewrite: Any = None) -> "TensorReaders":
        """Over `program`, with the beyond-edge reads found on `graph`
        (default `program`): the graph `analysis` walked or a graft of it —
        the comm graft's collectives carry a cached tensor's context on, so
        they are its readers past the edges too — which `rewrite` made from
        the walked one (the cast graft's bindings of edges no node writes,
        `CastGraft.rewrite`; None for none)."""
        return cls(program, analysis=analysis,
                   graph=program if graph is None else graph,
                   rewrite=Rewrite() if rewrite is None else rewrite)

    @property
    def pinned(self) -> FrozenSet[int]:
        """Node uids whose output something reads past the graph's edges."""
        if self.pinned_uids is None:
            graph = self.graph
            self.pinned_uids = frozenset(
                set(cache.cached_node_uids(graph))
                | set(_context_sources(
                    Edges(self.analysis, graph, self.rewrite)))
                | set(graph.ir.stream_writes.values())
                | {root.uid for template in graph.blocks
                   for root in template.output_roots()}
                | {node.uid for node in graph.ir.top_level})
        return self.pinned_uids

    def edges_from(self, node: Any, port: str = "") -> List[Tuple[Any, int]]:
        """`(reader, input index)` of every edge reading output `port` of
        `node`."""
        if self._by_source is None:
            self._by_source = {}
            for other in self.program.nodes():
                for index, ref in enumerate(other.inputs_obj or ()):
                    if ref.src is not None:
                        self._by_source.setdefault(
                            (ref.src.uid, cache.main_port(ref.port)),
                            []).append((other, index))
        return self._by_source.get((node.uid, cache.main_port(port)), [])

    def only(self, node: Any, port: str,
             readers: Iterable[Tuple[Any, int]]) -> bool:
        """Whether `readers` (`(leaf or component, input index)`) are all
        that read output `port` of `node`. An edge counts as theirs when it
        is one of them, or is read by a node of their region — a component
        entry enclosing a reader, or a body node inside a component reader,
        which pass the same tensor on (CLAUDE.md §2.8)."""
        if node.uid in self.pinned:
            return False
        ancestor = node.parent
        while ancestor is not None:
            if node in self._published(ancestor):
                return False
            ancestor = ancestor.parent
        listed = {(reader.uid, index) for reader, index in readers}
        region: set = set()
        for reader, _index in readers:
            up = reader.parent
            while up is not None:
                region.add(up.uid)
                up = up.parent
            region.update(n.uid for n in _below(reader))
        return all((other.uid, index) in listed or other.uid in region
                   for other, index in self.edges_from(node, port))

    def _published(self, component: Any) -> Tuple[Any, ...]:
        """The leaves `component` publishes as its outputs, primary and
        named."""
        ports = ("out", *dict(component.secondary_outputs or {}))
        return tuple(self.program.output_leaf(component, port)[0]
                     for port in ports)


def _below(node: Any) -> Iterator[Any]:
    for child in node.children or ():
        yield child
        yield from _below(child)


def declared_width(node: Identified, program: Any = None,
                   launch_of: Optional[Mapping[int, Any]] = None,
                   port: str = "",
                   cached: Optional[Mapping[int, Any]] = None,
                   shapes: Any = None) -> Optional[float]:
    """The width a node writes its output at where that is not the
    deployment's activation width, else None (`declared_output`'s width)."""
    written = declared_output(node, program, launch_of, port, cached, shapes)
    return None if written is None else written.width


def payload_width(node: Identified, program: Any, shapes: Any,
                  payload: Sequence[Extent]) -> Optional[float]:
    """Bytes per element a collective moving `node`'s output carries over
    its payload buffer `payload` (the per-rank tensor it moves), where that
    is not the deployment's activation width, else None.

    The walk says what the elements are (`declared_output` over `shapes`);
    a quantised record's width is read by the one law (`_format_width`)
    over the payload itself, whose innermost extent sets the share of a
    partial scale group. The one answer for a collective's payload width —
    when it is grafted (`layout.materialize_rows.output_width`) and when the
    cast graft changes what the edge holds
    (`inference.materialize_cast.exchange_widths`)."""
    held = declared_output(node, program, shapes=shapes)
    if held is None:
        return None
    if held.format is None:
        return float(value_of(held.width))
    return float(value_of(_format_width(held.format, _elements(payload),
                                        _inner_of(payload))))


def operand_dtype(node: Identified, edge_reads: Sequence["_EdgeRead"],
                  program: Any = None,
                  launch_of: Optional[Mapping[int, Any]] = None,
                  cached: Optional[Mapping[int, Any]] = None,
                  shapes: Any = None, *,
                  weight: Optional[Written] = None) -> Optional[str]:
    """The dtype a leaf's kernel computes on, as it was billed
    (`Traffic.operand_dtype`).

    An elementwise op (`PRESERVE` / `BROADCAST`) computes in its operands'
    promoted type (`promoted_operand`) — `add(x_bf16, logits_fp32)` runs in
    fp32 whichever side the logits are. Any other op computes on its first
    input edge (`edge_reads[0]`), the operand its declaration puts first
    and a matmul's own format applies to — promoted with `weight`, the
    weight it multiplies where that is held wider (`weight_promotion`): a
    BF16 row times an F32 matrix is an F32 product. None where the op
    declares its inputs as indices (`OpSpec.input_dtype` — an embedding's
    token IDs are an address, not what the gather computes on), where it
    reads nothing, and where an elementwise op's operands are all at the
    activation dtype: the caller's answer for "no data operand" is the
    role's dtype."""
    spec = OP_REGISTRY.get(node.op or "")
    if spec is not None and spec.input_dtype is not None:
        return None
    if spec is not None and spec.shape_kind in (ShapeKind.PRESERVE,
                                                ShapeKind.BROADCAST):
        widest = promoted_operand(node, program, launch_of, cached,
                                  shapes)
        return None if widest is None else widest.dtype
    operand = edge_reads[0].dtype if edge_reads else None
    if weight is not None and (
            operand is None
            or dtype_bytes(weight.dtype) > dtype_bytes(operand)):
        return weight.dtype
    return operand


def promoted_operand(node: Identified, program: Any = None,
                     launch_of: Optional[Mapping[int, Any]] = None,
                     cached: Optional[Mapping[int, Any]] = None,
                     shapes: Any = None) -> Optional[Written]:
    """The type an elementwise op (`PRESERVE` / `BROADCAST`) computes in: its
    operands' promoted type, by the rule its output is written at
    (`declared_output`) — but of the operands alone, so a node that declares
    its own output (a grafted cast writing FP8) still reads what arrives.
    None where every operand is at the activation width."""
    return _promoted(declared_output(ref.src, program, launch_of,
                                     cached=cached, shapes=shapes)
                     for ref in tuple(node.inputs_obj or ())
                     if ref.src is not None)


def _is_none(count: Any) -> Any:
    return sp.Eq(count, 0)


def derive(analysis: Any, *,
           geometry: Optional[TrafficGeometry] = None,
           program: Any = None,
           rewrite: Any = None) -> Layer[Traffic]:
    """`Layer[Traffic]` over every node the analysis covers.

    Reads the layers that already exist and adds nothing to the walk. Run it
    again after a graph change and the difference is the change's effect —
    which is the whole reason it is a derivation and not a propagation.

    A module function rather than a method on `Traffic`, and the distinction is
    the one this package draws everywhere else: `Reconciliation.of` and
    `Placement` build ONE value out of their arguments, so the constructor
    belongs on the type. This builds a `Layer` over a graph, and the type it
    holds is incidental to that — putting it on `Traffic` would say the layer
    belongs to its element.
    """
    program = analysis.program if program is None else program
    precision = analysis.resolved_precision
    if geometry is not None:
        geometry.validate(analysis, program=program)
    shapes = analysis.shapes if geometry is None else geometry.shapes
    whole_shapes = shapes if geometry is None else geometry.whole_shapes
    storage = analysis.storage if geometry is None else geometry.storage
    formats = analysis.formats if geometry is None else geometry.formats
    cache_layer = None if geometry is None else geometry.cache
    out: Dict[int, Traffic] = {}

    if cache_layer is None:
        cache_layer = cache.derive(analysis)
    cache_laws = _kv_reads(analysis, cache_layer=cache_layer)
    paired = cache.paired_records(analysis)
    cache_view_frame_divisor = (
        {} if geometry is None else geometry.cache_view_frame_divisor)
    gathered_laws = _gathered_reads(analysis, cache_layer=cache_layer)
    state_carriers = frozenset(
        tensor.node for entry in cache_layer.values.values()
        for tensor in entry.tensors if tensor.recurrent)
    effective_rewrite = analysis.rewrite if rewrite is None else rewrite
    origins = dict(effective_rewrite.origins or {})
    read_aliases = program.read_aliases or {}
    borrowed_by = _borrowed_sources(program)
    # Each walked matmul whose weight is held wider than its activation —
    # the walk's own layer (`Analysis.weight_promotions`). Read for the
    # COMPUTE dtype alone (`operand_dtype` below); no width question asks
    # it, because a promotion is about the arithmetic and not about what
    # the launch stores.
    promoted = analysis.weight_promotions
    table_reads = _table_read_fractions(analysis, program, shapes, origins)
    # A reader in a later layer names the stream a writer published its
    # cached tensor under (YOCO / CLA shared KV), not the node: its layers'
    # `reads_from` name the producers, as `cache.kv_access` traces them.
    edges = Edges(analysis, program, effective_rewrite)
    # The launch that writes an absorbed node's output now, for the reader
    # asking: a reader's edge still names the member (`declared_width`),
    # and which launch runs the run it reads is `Edges.writer_at` of that
    # run (`_RunLaunches`). A member a launch took only some runs of
    # writes its own output on the rest.
    launches = _RunLaunches(edges, effective_rewrite, program)
    context_srcs = _context_sources(edges)
    # A reader that bounds the rows it gathers of a borrowed cache states its
    # own law at that bound, beside the cache owner's law.
    gathered_caps = _gathered_read_caps(
        analysis, context_srcs, edges, cache_layer)

    # The declared cache nodes. A reader's ref names that child
    # (`v_split_heads`), so the walk stops on the same uid the ledger
    # bills. Membership — is this edge's tensor cache-resident — is
    # `context_srcs`, which is that set closed over re-arrangement.
    cached_uids = cache.cached_node_uids(program)
    # The leaf that writes each cached tensor, so its write and the edge out
    # of it are at the tensor's own format (`declared_output`).
    writers = cache.landed_by(analysis, cache_layer)

    # Which leaf reads which cache, filled by the walk and priced after it,
    # when the gathering kernels' query shares are known: each leaf pays its
    # own read of every cache it reads (`_settle_cache_reads`).
    reads_cache: Dict[int, Dict[int, Extent]] = {}
    # Leaf uid -> the share of the step's queries this copy of it scores,
    # for each attention kernel that gathers the selection it reads
    # (`_gathers`). Its cache read is its queries' pairs, not one pass.
    gatherers: Dict[int, Extent] = {}
    # Leaf uid -> (the format change its kernel needs, the input edge it
    # needs it on). Settled into bytes after the walk.
    conversions: Dict[int, Tuple[Any, "_EdgeRead"]] = {}
    # Leaf uid -> what each of its input edges read, in input order.
    edge_reads_by_uid: Dict[int, List["_EdgeRead"]] = {}
    components: List[Any] = []

    # Only the nodes that run are billed. A rewrite keeps the shape rows of
    # members it absorbed whose output is still read outside the match
    # (`fusion.rebase_shapes`) so the walks below can follow a ref to them,
    # but their bytes are the fused node's. Skipped here, inside the walk,
    # rather than filtered after it: a kept row that reads a cache would
    # otherwise be billed a second read of it in `_settle_cache_reads`.
    live = {node.uid for node in program.nodes()}
    # Each leaf's launches, as it was priced (`_RunLaunches.check`).
    priced: Dict[int, _ReaderLaunches] = {}

    for uid, shape in shapes.values.items():
        node = program.by_uid(uid)
        if node is None or uid not in live:
            continue
        if node.children:
            # A component's traffic is its children's, and ONLY its
            # children's. The cache it declares is billed to the leaf that
            # reads it — a component adds nothing of its own, so nothing it
            # holds can be lost by a consumer that walks leaves. Deferred
            # rather than summed here because those leaves are not finished
            # until the cache shares are settled; the order is kept, so a
            # component still sees the sub-components it contains.
            components.append(node)
            continue

        launch_of = priced[uid] = launches.read_by(uid)
        # A fused node reads what its origins read, and that includes any
        # parameter threaded into one of them. Its OWN uid is in the union,
        # not an `or` alternative to the members: once a match is absorbed
        # the members are gone from `FusedProgram.nodes()`, and the edge to
        # the parameter survives on the fused node's `inputs_obj` (that is
        # what `_external_inputs` is for). Looking only at members would
        # lose gpt-oss's expert bias and every fused sink the moment a
        # framework's fusion plan applies.
        streamed = streamed_sources(
            node, uid, members=(origins.get(uid) or (uid,)),
            read_aliases=read_aliases, borrowed_by=borrowed_by,
            precision=precision)
        (weight_bytes, metadata_bytes, borrowed_bytes, borrowed_metadata,
         weight_elems, borrowed_elems, table) = _weight_traffic(
            node, uid, streamed=streamed, storage=storage, formats=formats,
            table_reads=table_reads)

        # A VIEW moves nothing. `transpose`, `view_split`, `view_merge`,
        # `slice` and `broadcast` all declare `is_view_op`, and the declaration
        # means the tensor is re-indexed rather than rewritten — no HBM traffic
        # at all. Charging them a full read and write would make every
        # `head_split` and `head_merge` cost as much as the projection feeding
        # it.
        #
        # This generalises the fan-out rule in `_activation_reads` rather
        # than sitting beside it: a broadcast is a view whose fan-out
        # matters to its CONSUMER, and a view's own traffic is zero either
        # way.
        # An identity source moves nothing at all — not a read, and not a
        # write either. Its output IS the tensor it stores, already
        # resident; billing `_elements(shape.out) * act` every step would
        # just move the ghost kernel from the weight column to the
        # activation-write one, and `access.py` would carry it into
        # `access_bytes` and the per-op `t_sol` all the same.
        if is_identity_source(node.op):
            out[uid] = Traffic()
            continue

        if _is_view(node) or (
                passes_a_lone_operand(node.op or "")
                and sum(1 for dims in shape.ins
                        if not same_law(_elements(dims), 0)) == 1):
            # A view, or a join with one operand that is not empty by
            # declaration (handed on as it is). A join whose operands are
            # empty at some points only moves their elements, which come
            # to nothing there.
            out[uid] = Traffic(weight_reads=weight_bytes,
                               metadata_reads=metadata_bytes,
                               borrowed_weight_reads=borrowed_bytes,
                               borrowed_metadata_reads=borrowed_metadata,
                               weight_elems=weight_elems,
                               borrowed_weight_elems=borrowed_elems,
                               table=table)
            continue

        act = precision.edge_bytes(node.role, program.stack_of(node))
        in_override = declared_input(node, program, launch_of,
                                     cached=writers, shapes=shapes)
        main_written = declared_output(node, program, launch_of,
                                       cached=writers, shapes=shapes)
        gathers = _gathers(analysis, origins.get(uid) or (uid,))
        if reads_input_shape_only(node.op or ""):
            # A `*_like` constant: no input element moves.
            reads, seeds_read, edge_reads = 0, None, ()
        else:
            reads, seeds_read, edge_reads = _activation_reads(
                node, uid, shape, in_override=in_override,
                precision=precision, program=program, edges=edges,
                shapes=shapes, cached_uids=cached_uids,
                context_srcs=context_srcs, cache_laws=cache_laws,
                gathered=gathered_laws if gathers is True else None,
                launch_of=launch_of,
                cache_view_frame_divisor=cache_view_frame_divisor,
                whole_shapes=whole_shapes.values, writers=writers)
        # The format this leaf's kernel eats, and what it costs when the edge
        # does not already carry it. Settled after the walk: whether a
        # framework's fused launch wrote the edge in that format depends on
        # what else reads that edge (§2.3 invariant 3).
        edge_reads_by_uid[uid] = edge_reads
        # The formats it multiplies by: its members' own and the tensors
        # they read through a tie (`streamed_sources`), as billed above.
        # Only a launch that multiplies its weights eats its operand in the
        # format they declare: a lookup gathers rows of its table by id
        # (DeepSeek-V4.1's FP8 Engram table reads I32 token ids) and needs
        # no copy of its ids, whatever the table is stored as.
        multiplies = multiplies_weight(program, origins.get(uid) or (uid,))
        wanted = precision.conversion(
            node.role, program.stack_of(node),
            read_representations(formats.values, streamed, uid)
            if multiplies else ())
        operand = edge_reads[0] if edge_reads else None
        # The operand a kernel multiplies a quantised cached tensor with,
        # quantised to what its reader declares (`cache.paired_records`):
        # the same conversion, required by the cached operand rather than
        # by a weight.
        for (reader, index), target in paired.items():
            if reader != uid:
                continue
            if wanted is not None:
                raise ValueError(
                    f"{node.display_path}: two conversions required — its "
                    f"weights' and the cached operand's on input {index}")
            operand = _read_of_input(edge_reads, index)
            if operand is None:
                raise ValueError(
                    f"{node.display_path}: input {index}, which the cached "
                    f"operand it multiplies wants quantised, was not read")
            wanted = precision.conversion_to(
                target, node.role, program.stack_of(node))
        if wanted is not None and operand is not None:
            billed = _conversion_to_bill(
                wanted, operand, tuple(node.inputs_obj or ()),
                program=program, launch_of=launch_of, writers=writers,
                shapes=shapes)
            if billed is not None:
                conversions[uid] = (billed, operand)

        # Writes are the PRIMARY output plus every secondary port: a split's
        # three ports are three tensors landing in HBM, and counting only the
        # main one under-billed every multi-output op by its side channels
        # (V4's hyper-connection split writes pre, post AND the mixing
        # matrix).
        # Each port at the elements the launch WRITES there, which is its
        # tensor except where a fused boundary publishes a region nothing
        # inside it wrote (`Shape.written_elements`). Each term says which
        # of the two it is (`_PortWrite.spanned`), so the display prices
        # what the row charges and not the tensor it publishes.
        main_w = act if main_written is None else main_written.width
        main_elems = shape.written_elements()
        writes = main_elems * main_w
        out_terms = [_PortWrite(
            "", main_elems, main_w, same_law(main_elems,
                                             _elements(shape.out)),
            dtype=(precision.edge_dtype(node.role, program.stack_of(node))
                   if main_written is None else main_written.dtype),
            cached=None if main_written is None else main_written.cached)]
        if reads_own_output(node.op or ""):
            # An in-place update reads the tensor it then writes.
            reads = reads + main_elems * main_w
            edge_reads = (*edge_reads, _EdgeRead(
                producer=uid, port="", elements=main_elems,
                width=main_w, dtype=out_terms[0].dtype,
                inner=_inner_of(shape.out), index=-1))
        port_formats = (
            {} if main_written is None or main_written.format is None
            else {"": main_written.format})
        for port, port_dims in (shape.ports or {}).items():
            port_written = declared_output(node, program, port=port,
                                           cached=writers, shapes=shapes)
            if port_written is not None and port_written.format is not None:
                port_formats[port] = port_written.format
            if port_written is None:
                port_written = Written(
                    produced_width(node, port, precision, program),
                    produced_dtype(node, port, precision, program))
            port_w = port_written.width
            port_elems = shape.written_elements(port)
            writes = writes + port_elems * port_w
            out_terms.append(_PortWrite(port, port_elems, port_w,
                                        same_law(port_elems,
                                                 _elements(port_dims)),
                                        dtype=port_written.dtype,
                                        cached=port_written.cached))
        if seeds_read:
            reads_cache[uid] = seeds_read
            if gathers is True and any(seed in gathered_laws
                                       for seed in seeds_read):
                gatherers[uid] = _query_share(analysis, node, shapes, program)
        out[uid] = Traffic(
            weight_reads=weight_bytes,
            metadata_reads=metadata_bytes,
            act_reads=reads,
            act_writes=writes,
            borrowed_weight_reads=borrowed_bytes,
            borrowed_metadata_reads=borrowed_metadata,
            weight_elems=weight_elems,
            borrowed_weight_elems=borrowed_elems,
            table=table,
            in_edges=tuple(edge_reads),
            out_terms=tuple(out_terms),
            # The format each port's tensor is in, as the width walk
            # resolved it (`declared_output`): what a grafted cast or a
            # launch that took one in declares, and what an element copy of
            # that record hands on.
            written_formats=port_formats,
            # What this leaf COMPUTES at, where a weight widens it: the
            # widest promotion among the walked leaves this row stands for,
            # read off the walk's table (`Analysis.weight_promotions`)
            # rather than derived again here.
            #
            # The union over members, because a launch that absorbed an F32
            # matmul computes in F32 whichever member it publishes — the
            # instruction is the widest its members need. What it STORES is
            # a different question, answered by the declarations alone
            # (`declared_output`), which no promotion reaches —
            # which is why they read the table differently and both say so.
            operand_dtype=operand_dtype(
                node, edge_reads, program, launch_of, writers, shapes,
                weight=_promoted(
                    promoted.get(member)
                    for member in (origins.get(uid) or (uid,)))),
        )

    for uid, launch_of in priced.items():
        launches.check(uid, launch_of)
    _settle_conversions(out, conversions, program, launches)
    _settle_gathered_live_reads(out, analysis=analysis, program=program,
                                shapes=shapes)
    _settle_cache_reads(out, reads_cache, cache_laws, state_carriers,
                        rows_of=launches.rows_of,
                        gathered_laws=gathered_laws, gatherers=gatherers,
                        gathered_caps=gathered_caps)
    _settle_state_writes(out, _state_writes(analysis, cache_layer=cache_layer),
                         rows_of=launches.rows_of)

    for node in components:
        out[node.uid] = Traffic.sum(out[c.uid] for c in node.children
                                    if c.uid in out)
    return Layer(program, out)


def _table_read_fractions(analysis: Any, program: Any, shapes: Layer[Any],
                          origins: Mapping[int, Tuple[int, ...]]
                          ) -> Dict[int, Tuple[Extent, Extent, int]]:
    """Per lookup leaf, `(N, R, table)`: the lookups one step makes, the
    table's global row count, and the uid holding the table, so its read is
    `min(T, T · N / R)`. Where the table is comes from `Program.lookups`:
    the leaf's own weight (an embedding) or the stored parameter on the
    input port its `OpSpec.lookup` names (DeepSeek-V4 `hash_route` gathers
    `tid2eid[input_ids]`, model.py `Gate.forward`); the law is the same.

    A lookup gathers one row per lookup; it does
    not stream the table (vLLM `F.embedding` in `vocab_parallel_embedding.py`,
    sglang `fused_vocab_parallel_embedding`). Its read is the table's bytes on
    this rank times `min(1, N / R)`: N lookups — the output's elements over its
    last axis, which is the row width — and R the table's GLOBAL row count,
    the leading axis of its declared weight. One expression covers every
    placement the table's `weight_axes` can select:

      * unsplit, or split along the row WIDTH (Qwen4Exp `colwise_gather_output`):
        each rank reads one (narrow) row per lookup, and its table is all R
        rows, so `T_rank · N / R` is exactly `N` rows of the rank's width;
      * split along the ROWS (`VocabParallelEmbedding`): which rank a lookup
        hits depends on the token id, which no workload carries. The rank's
        share of the lookups is taken as the share of real rows it holds — the
        balanced-lookup convention `OpSpec.lookup` declares — so the
        figure is the LONG-RUN AVERAGE expected useful bytes per rank, not
        any one step's physical bytes on the busiest rank. The deviation from
        that step-wise maximum is at most `N · b_row_rank · (1 − R_rank / R)`
        per rank per step (KB-scale at decode).

    `min(1, ·)` caps the read at the table: each row is read at most once.
    Lookups are counted, not distinct ids, so a repeated token reads its row
    again — an upper bound on DRAM traffic. A tied head that streams the same
    table (`Program.read_aliases`) is not a lookup and reads it whole.

    A fused kernel that absorbs a lookup gathers the same rows (DeepSeek-V4's
    hash router reads `tid2eid[input_ids]` inside the top-k launch): the
    count comes from the member's own shape row, which the rewrite keeps
    (`fusion.kept_rows`), and the read bills the launch. One lookup per
    launch: two would need a second table slot on the entry.
    """
    sites = analysis.program.lookups
    launch: Dict[int, int] = {}
    for fused, members in origins.items():
        absorbed = [m for m in members if m in sites]
        if len(absorbed) > 1:
            raise ValueError(
                f"a fused kernel absorbed {len(absorbed)} lookups "
                f"{sorted(analysis.program.by_uid(m).name for m in absorbed)}; "
                "a launch bills one table's gathered rows")
        if absorbed and launch.setdefault(absorbed[0], fused) != fused:
            # A lookup's gathered rows are billed to the one launch that
            # runs it: one two launches each took some runs of would need
            # its rows split between them.
            raise ValueError(
                f"lookup uid {absorbed[0]} is taken by launches "
                f"{sorted((launch[absorbed[0]], fused))!r}; its gathered "
                f"rows are one launch's")
    out: Dict[int, Tuple[Extent, Extent, int]] = {}
    for uid, site in sites.items():
        node = analysis.program.by_uid(uid)
        if program.by_uid(uid) is None and uid not in launch:
            continue
        shape = shapes.values.get(uid)
        if shape is None or shape.out is None:
            # Not in this walk (an encoder the step does not run).
            continue
        where = f"{node.display_path} ({node.op})"
        stored = analysis.storage.values.get(site.table) or ()
        if not stored:
            raise ValueError(
                f"{where} gathers rows from a table that stores nothing")
        table = stored[0].shape
        width = analysis.shapes.values[uid].out[-1]
        if len(table) < 2 or value_of(table[-1]) != value_of(width):
            raise ValueError(
                f"{where} gathers rows of width {value_of(width)} from a "
                f"table of shape {[value_of(d) for d in table]}; a table is "
                "[rows, ..., row width]")
        # The rows one step gathers: the output's elements over its row
        # width, which the check above just matched against the table's. Both
        # come off the one shape, so this divides exactly.
        lookups = exact_div(product(shape.out), shape.out[-1])
        out[launch.get(uid, uid)] = (lookups, table[0], site.table)
    return out


def _weight_traffic(node: Identified, uid: int, *, streamed: Streamed,
                    storage, formats, table_reads=None
                    ) -> Tuple[Extent, Extent, Extent, Extent, Extent, Extent,
                               Optional[TableRead]]:
    """Weight + quant-metadata read bytes for one leaf.

    A node may READ stored tensors it does not own: a fused kernel reads
    its origins' weights (the rewrite says whose), and a tied LM head
    streams the embedding's table (`Program.read_aliases`). Storage stays
    keyed on the single stored copy; the read bills whoever moves it.
    Which sources those are is `streamed_sources`, asked by the caller.

    Bytes come from `Representation.resident` of each tensor as the leaf
    holds it (`Streamed.held`): a piece split out at load is streamed at
    the piece's format, not the stored tensor's. A serving cast is an
    intent policy on the walk, not a second width asked here.
    """
    own, borrowed = streamed.own, streamed.borrowed

    def _bytes(source: int) -> Tuple[Extent, Extent, Extent]:
        w: Extent = 0
        m: Extent = 0
        e: Extent = 0
        for row in pair_stored(
            source,
            storage.values.get(source),
            streamed.held(formats.values, source),
        ):
            if row.rep is None:
                continue
            # One copy of the tensor, which `pair_stored` bills per layer
            # segment: `row.count` is that segment's share of a copy (1 for
            # a tensor its node's layers all store alike), so the sum over
            # segments is what moving one copy costs — exact once the caller
            # multiplies by the reader's own copies.
            fmt = row.rep.resident
            w = w + fmt.weight_bytes_for(row.tensor.elements) * row.count
            m = m + fmt.metadata_bytes * row.count
            e = e + row.tensor.elements * row.count
        return w, m, e

    weight_bytes: Extent = 0
    metadata_bytes: Extent = 0
    borrowed_bytes: Extent = 0
    borrowed_metadata: Extent = 0
    weight_elems: Extent = 0
    borrowed_elems: Extent = 0
    table: Optional[TableRead] = None
    lookup = (table_reads or {}).get(uid)

    def _gathered(source: int, w: Extent, m: Extent, e: Extent,
                  borrowed: bool) -> Tuple[Extent, Extent, Extent]:
        # A lookup reads the rows it gathers, not its table; an alias of the
        # same table read by a projection (`read_aliases`) streams it whole.
        nonlocal table
        if lookup is None or source != lookup[2]:
            return w, m, e
        lookups, table_rows, _ = lookup
        table = TableRead(w, m, lookups, table_rows, borrowed)
        # The share of the table's bytes that is the gathered rows is a
        # proportion, so `ratio` — a table with no rows has nothing to gather.
        return tuple(minimum(x, ratio(x * lookups, table_rows, empty=0))
                     for x in (w, m, e))

    for source, share in own.items():
        read = _bytes(source) if share == 1 else tuple(
            x * share for x in _bytes(source))
        w, m, e = _gathered(source, *read, False)
        weight_bytes = weight_bytes + w
        metadata_bytes = metadata_bytes + m
        weight_elems = weight_elems + e
    # Union, not another branch of the `or` above: a fused kernel reads its
    # origins' weights AND any parameter threaded into it, and a short
    # circuit would drop the second the moment the first exists.
    for source in borrowed:
        w, m, e = _gathered(source, *_bytes(source), True)
        borrowed_bytes = borrowed_bytes + w
        borrowed_metadata = borrowed_metadata + m
        borrowed_elems = borrowed_elems + e
    return (weight_bytes, metadata_bytes, borrowed_bytes, borrowed_metadata,
            weight_elems, borrowed_elems, table)


def _holds(held: Optional[Written], wanted: Any, writer: Any) -> bool:
    """Whether an edge written as `held` by `writer` is already in the form
    a conversion `wanted` would make: the quantised format it targets, or,
    for a cast onto a plain dtype (a dequantise), a cast's write of that
    dtype."""
    if held is None:
        return False
    if wanted.target is not None:
        return held.format == wanted.target
    # A plain dtype is no format to compare: an edge declared at the target
    # dtype by its op (an fp32 logit) is not a dequantised copy of the
    # quantised operand the conversion starts from. Only a grafted cast's
    # write of that dtype is the conversion already made.
    return (held.format is None and held.dtype == wanted.target_dtype
            and writer.provenance == "cast")


def _read_of_input(edge_reads: Sequence["_EdgeRead"],
                   index: int) -> Optional["_EdgeRead"]:
    """The edge read that came in on the reader's input `index`
    (`_EdgeRead.index`), or None where that input was not read."""
    return next((edge for edge in edge_reads if edge.index == index), None)


def _ref_read_by(operand: "_EdgeRead",
                 input_refs: Sequence[Any]) -> Optional[Any]:
    """The input ref `operand` came in on, or None where its position is not
    one of the reader's declared inputs (`_EdgeRead.index` is -1 for the
    reader's own output, read back by an in-place update)."""
    return (input_refs[operand.index]
            if 0 <= operand.index < len(input_refs) else None)


def _conversion_to_bill(wanted: Any, operand: "_EdgeRead",
                        input_refs: Sequence[Any], *, program: Any,
                        launch_of: Any, writers: Any, shapes: Any) -> Any:
    """The conversion this leaf pays for on `operand` — `wanted`, or None
    where the edge already holds it.

    An edge that already holds the format wanted needs no conversion: a
    grafted cast made it (`inference.materialize_casts`), or a copy of one
    hands it on (a dispatch and its exchange move the copy made on the
    tokens), or a launch that took a cast in wrote it. Billing the consumer
    as well would count the one format change twice. A grafted
    stored-transform op (a rotation) writes no format and is no conversion.

    Everything decided here is Python metadata — an operand's position
    among the reader's inputs, and whether the writer's declared output is
    already the target format (`_holds`) — so it is asked here, of plain
    types, and not among the walk's extents."""
    ref = _ref_read_by(operand, input_refs)
    writer = None if ref is None else ref.src
    held = (None if writer is None else declared_output(
        writer, program, launch_of, _port_of(ref), cached=writers,
        shapes=shapes))
    return None if _holds(held, wanted, writer) else wanted


class _RunLaunches:
    """Which launch writes an absorbed node's tensor where a reader reads it,
    read off the one entry that answers it (`cache.Edges.runs`): each run
    of the reader's inputs names its writer's occurrence and what writes it
    now, and a node further up the reader's own layer is reached through
    the runs of the nodes between. A template's iterations can differ in
    what runs there (`activation_edges.iteration_classes`), so a reader is
    priced against one class's launches, and every other class it runs in
    must hand it the same tensors (`check`) — a row prices one run."""

    def __init__(self, edges: Any, rewrite: Any, program: Any) -> None:
        self.edges = edges
        self.rewrite = rewrite
        self.program = program

    def classes(self, reader: int) -> Tuple[FrozenSet[Optional[int]], ...]:
        """The iteration classes `reader` runs in."""
        return iteration_classes(self.program, self.rewrite, reader)

    def read_by(self, reader: int) -> "_ReaderLaunches":
        """The launches `reader` reads in the first class it runs in."""
        return _ReaderLaunches(self, reader, self.classes(reader)[0])

    def check(self, reader: int, priced: "_ReaderLaunches") -> None:
        """Every other class `reader` runs in hands it, for each member it
        was priced reading, the same tensor: at the same declared width and
        record format. Different launches may (the dense → MoE seam and the
        MoE → MoE one both publish the residual); different tensors cannot
        share one row."""
        for iterations in self.classes(reader)[1:]:
            other = _ReaderLaunches(self, reader, iterations)
            for member, node in priced.looked_up.items():
                there = other.get(member)
                ports = (_published_ports(node, member)
                         | _published_ports(there, member)
                         or frozenset({""}))
                for origin_port in sorted(ports):
                    if (_published(node, member, self.program, origin_port)
                            != _published(there, member, self.program,
                                          origin_port)):
                        raise ValueError(
                            f"uid {reader} reads uid {member}'s tensor as two "
                            f"different tensors in two classes of its "
                            f"iterations; one row prices one run")

    def rows_of(self, member: int) -> Tuple[int, ...]:
        """The rows that run `member`: each launch that took some of its
        runs, and the member itself where it kept some."""
        rows = tuple(uid for uid in self.rewrite.taken_by(member)
                     if self.program.by_uid(uid) is not None)
        if not rows or self.rewrite.partly(member):
            rows = (*rows, member)
        return rows


def _published_ports(node: Any, member: int) -> FrozenSet[str]:
    """Every origin port of `member` published by launch `node`."""
    if node is None:
        return frozenset()
    return frozenset(origin for uid, origin, _pub in node.publishers()
                     if uid == member)


def _published(node: Any, member: int, program: Any,
               origin_port: str = "") -> Any:
    """What a reader of `member`'s `origin_port` is handed by `node` (a
    launch, or None for the member writing its own tensor): the width its
    writer declares for it and the record format it lands as. Which node
    writes it and on which published port name is no part of the tensor;
    None when `node` does not publish that origin port."""
    if node is None:
        writer, port = program.by_uid(member), origin_port
    else:
        writer = node
        port = node.published_port(member, origin_port)
        if port is None:
            return None
    return ((writer.output_dtype or {}).get(port),
            _written_formats(writer, program).get(port))


class _ReaderLaunches:
    """`member -> launch` for one reader in one iteration class, read off
    `Edges.runs`: the runs of the reader's inputs at those iterations, and
    for a node further up the reader's own layer the runs of the nodes
    between, at the iteration each was read at. A member no launch took a
    run of here has no launch: the reader reads its own tensor. Each member
    is looked up once (`looked_up`, which `check` reads)."""

    def __init__(self, launches: _RunLaunches, reader: int,
                 iterations: FrozenSet[Optional[int]]) -> None:
        self._launches = launches
        self._reader = reader
        self.looked_up: Dict[int, Any] = {}
        # The writers found so far per member, and the reads still to
        # follow: `(node, the iteration it was read at)`.
        self._writers: Dict[int, Dict[int, Any]] = {}
        self._pending: List[Tuple[Any, Any]] = [
            (launches.program.by_uid(reader), it) for it in iterations]
        self._seen: set = set()
        self._first = True

    def _follow(self, member: int) -> None:
        """Follow reads until `member`'s writers are found or there is
        nothing more to follow. The reader's own inputs are read at any
        iteration they name; further up, only reads in the same iteration
        are this layer's, and the search stays inside it."""
        edges = self._launches.edges
        while member not in self._writers and self._pending:
            node, it = self._pending.pop()
            if node is None or (node.uid, it) in self._seen:
                continue
            self._seen.add((node.uid, it))
            first = node.uid == self._reader
            for index in range(len(node.inputs_obj or ())):
                for run in edges.runs(node, index):
                    if (run.iteration if first else run.at) != it:
                        continue
                    written = run.written.uid
                    self._writers.setdefault(written, {})[
                        run.node.uid] = run.node
                    if first or run.written.iteration == it:
                        self._pending.append(
                            (self._launches.program.by_uid(written),
                             run.written.iteration))

    def get(self, member: int) -> Any:
        """The launch that writes `member`'s tensor where this reader
        reads it, None where the member writes it itself."""
        if member not in self.looked_up and not self._launches.rewrite.partly(
                member) and not self._launches.rewrite.whole(member):
            # No launch took a run of it: it writes its own tensor.
            self.looked_up[member] = None
        if member not in self.looked_up:
            self._follow(member)
            writers = [node for uid, node in
                       self._writers.get(member, {}).items() if uid != member]
            if len(writers) > 1:
                raise ValueError(
                    f"uid {self._reader} reads uid {member} from launches "
                    f"{sorted(node.uid for node in writers)!r} in one class "
                    f"of its iterations; one class is one set of launches")
            self.looked_up[member] = writers[0] if writers else None
        return self.looked_up[member]

    def __contains__(self, member: object) -> bool:
        return isinstance(member, int) and self.get(member) is not None

    def __bool__(self) -> bool:
        return True


def _settle_conversions(out: Dict[int, Traffic],
                        conversions: Dict[int, Tuple[Any, "_EdgeRead"]],
                        program: Any,
                        launches: "_RunLaunches") -> None:
    """Price each leaf's input conversion as the launch that makes it.

    Invariant 3 of the design: one format change is one price. A
    conversion still on a consumer here is one nothing upstream made — the
    serving graph grafts each as a `quantise_activation` node before fusion
    (`inference.materialize_cast`), and a fused launch that writes its
    output quantised is a plan naming that node as a member, so the cast
    is in the launch's bytes by topology and no consumer carries it. What
    is left is recorded as a launch (`CastLaunch`) for the graft to read.

    The producer an edge names is the node the WALK ran, which a rewrite may
    since have absorbed into a launch, so each edge is resolved to the
    launch that writes the run its reader reads (`_RunLaunches`).
    """
    def written_by(reader: int, read: "_EdgeRead") -> Tuple[
            Tuple[FrozenSet[Optional[int]], Optional[Tuple[int, str]]], ...]:
        """The launch and port that wrote what this edge reads, per class of
        the reader's iterations: different classes may read different
        launches (that is what tells them apart), one class reads one."""
        out = []
        for iterations in launches.classes(reader):
            if read.producer is None:
                out.append((iterations, None))
                continue
            node = _ReaderLaunches(launches, reader, iterations).get(
                read.producer)
            if node is None:
                out.append((iterations, (read.producer, read.port)))
                continue
            # The launch renames its members' outputs to its own ports, and
            # a member that writes several tensors needs the port asked for
            # by name: keyed by the member alone, its second and third
            # outputs would read as the first.
            published = node.published_port(read.producer, read.port)
            out.append((iterations,
                        (node.uid,
                         read.port if published is None else published)))
        return tuple(out)

    for uid, (conversion, edge) in conversions.items():
        traffic = out.get(uid)
        if traffic is None:
            continue
        producers = written_by(uid, edge)
        # The copy is written once and read back once, each at the width
        # the record it lands as has: a quantised format's elements and
        # scales by the one law the grafted cast's write and its readers
        # are priced at (`_format_width`, through `_record_width`), so the
        # launch is one price before the graft and after it; a cast onto a
        # plain dtype at that dtype's.
        width = (float(dtype_bytes(conversion.target_dtype))
                 if conversion.target is None
                 else _format_width(conversion.target, edge.elements,
                                    edge.inner))
        narrow = edge.elements * width
        launch = CastLaunch(
            consumer=uid, index=edge.index,
            producers=producers,
            kind=conversion.kind, target=conversion.target,
            target_dtype=conversion.target_dtype,
            wide_read=edge.elements * edge.width,
            narrow_write=narrow, narrow_read=narrow)
        out[uid] = replace(traffic, convert_bytes=launch.convert_bytes,
                           cast=launch)


def _settle_cache_reads(out: Dict[int, Traffic],
                        reads_cache: Dict[int, Dict[int, Extent]],
                        cache_laws: Dict[int, Extent],
                        state_carriers: FrozenSet[int], *,
                        gathered_laws: Optional[Mapping[int, Extent]] = None,
                        gatherers: Optional[Mapping[int, Extent]] = None,
                        gathered_caps: Optional[Mapping[Tuple[int, int],
                                                         Extent]] = None,
                        rows_of: Any = None,
                        ) -> None:
    """Bill every kernel that reads a cache its own read of it.

    Runs after the walk, when each gathering kernel's share of the step's
    queries is known.

    A kernel reads the cache from HBM itself. Two kernels that read one
    cached tensor — attention's score and its apply, run unfused — are two
    launches, and each streams the tensor through its own pass: two reads,
    each billed to its own row, not one read split between them. Fusion is
    what saves the second read: a framework kernel that scores and applies
    in one launch is one leaf after the rewrite, it reads the tensor once,
    and the difference between the two programs is that saving, priced
    where it happens (`fusion_delta`). Several edges of one kernel into one
    tensor (K and V refs into one latent) are still one read: the walk's
    flag is the max over the kernel's edges (`_activation_reads`).

    What a kernel reads of a tensor is the tensor's law. A streaming kernel
    reads its `read` positions once (`cache_laws`). A kernel that gathers its
    selection (`gatherers`, with the share of the step's queries this copy of
    it scores) reads, for each of its queries, every live pair's row of a
    tensor whose law states one (`gathered_laws`), at the tensor's row
    width. Which part of a concatenated row a kernel takes is which seeds it
    reaches, each billed at its own law.

    Once per kernel per step, so a cache shared across layers (YOCO / CLA:
    a later layer attends the KV an earlier one `stream_out`ed) is stored
    once and read by every layer's kernel that attends it."""
    gathered_laws = gathered_laws or {}
    gatherers = gatherers or {}
    readers: Dict[int, Dict[int, Extent]] = {}
    for uid, seeds in reads_cache.items():
        for seed, reads in seeds.items():
            readers.setdefault(seed, {})[uid] = reads

    # A RECURRENT STATE is read by no edge. A `state:` cache entry says so in
    # as many words — "no graph node outputs it" — so the per-edge walk in
    # `derive`, which finds a cache read by following an edge back to what
    # produced it, finds nothing. Decode is that read almost entirely for a
    # Mamba or DeltaNet layer, and it was once free: Nemotron-3-Ultra's
    # mixer, 4.3 MB a step a layer, absent. Each state names the kernel that
    # streams it, its law is keyed on that carrier, and the carrier is its
    # one reader — the scan for the recurrent matrix, the causal conv for
    # its window. A carrier a fused kernel absorbed is read by that launch
    # (`rows_of`: each row that runs the carrier — every launch that took
    # some of its runs, and the carrier for the runs it kept; each row's
    # law is per run, so each bills one read): the law stays keyed on the
    # carrier, the rows it lands on are the launches'.
    for seed in state_carriers:
        if seed in readers:
            raise ValueError(
                f"uid {seed} carries a recurrent state and is also a cached "
                f"node some edge reads; one tensor's read would be billed "
                f"twice")
        rows = (seed,) if rows_of is None else rows_of(seed)
        missing = [row for row in rows if row not in out]
        if missing:
            raise ValueError(
                f"uid {seed} carries a recurrent state but has no traffic row "
                f"to bill its read to")
        readers[seed] = {row: 1 for row in rows}
    for seed, flags in readers.items():
        gathered = gathered_laws.get(seed)
        for uid, reads in flags.items():
            # Which law is a membership and an `is not None`, not a
            # magnitude: whether this kernel gathers is the evaluator's.
            cap = (gathered_caps or {}).get((uid, seed))
            if uid in gatherers and (gathered is not None
                                     or cap is not None):
                # A reader that bounds its own gather reads that many of the
                # tensor's rows, at the tensor's bytes per row.
                law = ((cap if cap is not None else gathered)
                       * gatherers[uid])
            else:
                law = cache_laws.get(seed)
            if law is None or same_law(law, 0):
                continue
            # Whether a kernel reads the tensor can differ between points (a
            # reader spans the cache at decode and only its own rows at a
            # fresh prefill), so the read is the cases: nothing where it
            # does not read, its read where it does.
            read = where(_is_none, (reads,), 0, law)
            out[uid] = replace(out[uid], kv_reads=out[uid].kv_reads + read)


def _kv_reads(analysis: Any, *,
              cache_layer: Optional[Layer[Any]] = None) -> Dict[int, Extent]:
    """Cache bytes read per step, per CACHED NODE.

    A step reads, for every request in flight, whatever each cached tensor's own
    law says it reads at this cache length. That law is `eval.cache`'s subject
    and is asked of it rather than assumed here: this function previously summed
    the cached nodes into one per-token figure and multiplied by `s_kv`, which is
    the dense answer and is the dense answer for a sliding window too — 32x too
    large for a 4K window at 128K context, and the right shape of number.

    Keyed on the node the tensor is kept AT, not on the component that declared
    it, because these bytes have to reach a reader. `eval.cache` keys its
    entries by component — the cache is a property of the attention layer, two
    of whose nodes share one window — and a component is exactly what the
    per-op projection skips (`if node.children: continue`). Billed to the
    component, the whole cache read landed on a row nothing downstream reads,
    which is how a 4K-context MiMo step reported 128 GB of traffic while 213 GB
    of it sat on the parent. The node key is what `_context_sources` traces
    back to, so the caller can put each law on the leaf that reads it.
    """
    layer = cache.derive(analysis) if cache_layer is None else cache_layer
    # A walk that keeps no cache — an encode walk, which runs no language
    # step and binds no `s_kv` — reads none.
    if not layer.values:
        return {}
    cache_len = cache.workload_dim(analysis, "s_kv")
    batch = cache.workload_dim(analysis, "B")
    if same_law(cache_len, 0):
        return {}
    out: Dict[int, Extent] = {}
    for entry in layer.values.values():
        for tensor in entry.tensors:
            # No cache, no read at the points where the step attends no
            # position. A recurrent state holds the positions BEFORE the
            # step folded in, so it is read where there are some: decode,
            # and a prefill continuing a cached prefix (`s_past`, vLLM
            # `num_computed_tokens`, sglang `extend_prefix_lens` — its
            # `has_initial_states`). A fresh prefill is billed no read and
            # one write (`_state_writes`). Stated assumption: some kernels
            # gather the empty slot anyway at a fresh prefill (vLLM GDN,
            # qwen_gdn_linear_attn.py:1599, gathers then zeroes; sglang's
            # GDN/KDA and vLLM's Ling read it unconditionally) — at most one
            # state per request per layer, invisible next to a prefill's
            # weight and activation streams at SOL, so it is not billed;
            # telling the frameworks apart would first need that declared
            # as a fact of the binding.
            held = (cache.workload_dim(analysis, "s_past") if tensor.recurrent
                    else cache_len)
            read = where(_is_none, (held,), 0,
                         tensor.bytes_at(cache_len, read=True))
            if same_law(read, 0):
                continue
            # ``CachedTensor.bytes_at`` owns the position projection. This is
            # crucial for a hybrid component whose K/V positions are spread by
            # DCP while its recurrent state is replicated on every rank.
            out[tensor.node] = out.get(tensor.node, 0) + read * batch
    return out


def _state_writes(analysis: Any, *,
                  cache_layer: Optional[Layer[Any]] = None
                  ) -> Dict[int, Tuple[Tuple[cache.CachedTensor, Extent], ...]]:
    """The recurrent states each carrier writes back per step, keyed on the
    carrier: `(tensor, elements written)` — every request's state, as many
    times as the carrier reads it (`CachedTensor.read`, the entry's
    `reads:`), at the points where the step runs at all.

    A state's carrier "reads and rewrites it every step" (the cache entry's
    declaration): a scan folds the step's tokens into the matrix and stores
    it back in its slot, and a fresh prefill stores the state its last
    token leaves. No graph node outputs it, so no edge carries the write,
    exactly as none carries the read (`_kv_reads`); the carrier's row
    bills it as a written tensor at the state's own format
    (`_settle_state_writes`)."""
    layer = cache.derive(analysis) if cache_layer is None else cache_layer
    if not layer.values:
        return {}
    cache_len = cache.workload_dim(analysis, "s_kv")
    if same_law(cache_len, 0):
        return {}
    batch = cache.workload_dim(analysis, "B")
    out: Dict[int, List[Tuple[cache.CachedTensor, Extent]]] = {}
    for entry in layer.values.values():
        for tensor in entry.tensors:
            if not tensor.recurrent:
                continue
            elements = where(_is_none, (cache_len,), 0,
                             tensor.elements
                             * tensor.positions(cache_len, read=True)
                             * batch)
            if same_law(elements, 0):
                continue
            out.setdefault(tensor.node, []).append((tensor, elements))
    return {uid: tuple(writes) for uid, writes in out.items()}


def _settle_state_writes(
        out: Dict[int, Traffic],
        writes: Mapping[int, Tuple[Tuple[Any, Extent], ...]], *,
        rows_of: Any = None) -> None:
    """Bill each recurrent state's write-back to the launch that runs its
    carrier — the carrier's own row, or the fused launch that absorbed it,
    as for its read (`_settle_cache_reads`). One write term per state, at
    the width its format lands it (`CachedTensor.written_width`), named for
    the state and marked as the cached tensor it is."""
    for carrier, states in writes.items():
        for row in ((carrier,) if rows_of is None else rows_of(carrier)):
            if row not in out:
                raise ValueError(
                    f"uid {carrier} carries a recurrent state but has no "
                    f"traffic row to bill its write to")
            traffic = out[row]
            terms = tuple(_PortWrite(tensor.name, elements,
                                     tensor.written_width, spanned=False,
                                     dtype=tensor.dtype, cached=tensor)
                          for tensor, elements in states)
            out[row] = replace(
                traffic,
                act_writes=traffic.act_writes + sum(
                    term.elements * term.width for term in terms),
                out_terms=traffic.out_terms + terms)


def _reaches_read_topk(program: Any, node: Any) -> bool:
    """Whether a KV law node reaches a bounded `kv_cache_view`.

    The law a feature part carries may name the view itself, or a logical
    feature join built from bounded views.  In the latter case the join owns
    the row law while the bound still comes from its operands, so walk the
    join's direct inputs rather than guessing from the op name.
    """
    seen: set = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if current is None or current.uid in seen:
            continue
        seen.add(current.uid)
        if "read_topk" in (current.dims or {}) \
                or "read_topk" in (current.dims_raw or {}):
            return True
        for ref in current.inputs_obj or ():
            source = ref.src
            if source is not None:
                stack.append(source)
    return False


def _gathered_read_caps(analysis: Any, context_srcs: Mapping[int, Any],
                        edges: Any, cache_layer: Layer[Any]
                        ) -> Dict[Tuple[int, int], Extent]:
    """A reader's own gathered law, where it bounds the rows it gathers.

    `CachedTensor.gathered_bytes()` is the cache owner's answer.  A borrower
    may gather a different number of rows of the same cache: Hy4's DFly draft
    attention reads a target MLA cache through a `kv_cache_view` whose
    `read_topk` is `target_index_topk + local_window`, wider than the
    target's own top-k when the local window is non-zero.  The reader's law
    is the pairs stated by its bounded view (or a logical feature join of
    such views), priced at the cache tensor's bytes per row.

    Keyed `(reader uid, seed uid)`; absent where the reader reaches the seed
    through no bounded view, so the cache's own law stands.
    """
    out: Dict[Tuple[int, int], Extent] = {}
    program = analysis.program
    by_seed: Dict[int, Any] = {
        tensor.node: tensor
        for entry in cache_layer.values.values()
        for tensor in entry.tensors
    }
    batch = cache.workload_dim(analysis, "B")
    for reader in program.nodes():
        if reader.children or not edges.covers(reader):
            continue
        shape = analysis.shapes.get(reader.uid)
        if shape is None:
            continue
        for index, _refs in enumerate(shape.ins):
            source = edges.source(reader, index)
            if source is None:
                continue
            covered = cache.covered_context_source(
                source, context_srcs, edges)
            found = (context_srcs.get(covered.uid)
                     if covered is not None else None)
            if found is None:
                continue
            for branch in found.branches:
                for part in branch.parts:
                    if part.seed is None:
                        continue
                    law_node = part.law_node or branch.law_node
                    if law_node is None:
                        continue
                    if not _reaches_read_topk(
                            program, program.by_uid(law_node)):
                        continue
                    length = analysis.kv_lengths.get(law_node)
                    if length is None or length.pairs is None:
                        continue
                    tensor = by_seed.get(part.seed)
                    if tensor is None:
                        continue
                    out[(reader.uid, part.seed)] = (
                        tensor.position_bytes * length.pairs
                        / tensor.positions_over * batch)
    return out


def _gathers(analysis: Any, members: Iterable[int]) -> bool:
    """Whether this leaf — or, fused, one of the leaves it stands for —
    reads its keys through a per-query index list (`Analysis.gathered`): a
    top-k attention, or an attention over a union of index lists.

    Such a kernel loads each query's listed rows by index: FlashMLA sparse,
    vLLM `_gqa_sparse_fwd_kernel` and sglang `_sparse_gqa_chunk_prefill` run
    a grid over queries, so a row two queries list is read twice. Every
    other reader of a cache streams it once — a dense or windowed attention
    tiles its context, an indexer scores every pooled key."""
    return any(member in analysis.gathered for member in members)
