"""Formats, representations, and weight promotion for traffic.

``traffic`` owns byte derivation.  This module owns the stored-tensor
representation question: which tensors a leaf streams, how a load-time split
changes the piece it holds, the formats that describe a matmul, and when a
wider weight promotes its compute dtype.  It deliberately does not import the
derivation, so consumers can ask format questions without loading it.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

from ..dtypes import dtype_bytes, is_unquantized
from ..ops import declaration_is_gemm, is_identity_source
from .dim import exact_div
from .node import Identified


@dataclass(frozen=True)
class Written:
    """How a node's output is written where that is not the deployment's
    activation width: the bytes per element, the element dtype they are the
    bytes of (scales and an unquantised tail included where the tensor is a
    cached record, scales where it is a quantised activation record), and
    the cached tensor it is when it is one
    (`eval.cache.landed_by`, or a recurrent state's write-back,
    `_settle_state_writes`)."""

    width: Any
    dtype: str
    cached: Any = None
    #: The quantised activation format (`ActivationFormat`) the elements are
    #: in, None for any other tensor: the record a grafted cast, or a launch
    #: that took one in, writes (`_written_formats`), and every element copy
    #: that hands it on (`ElementCopy`). `width` already counts its scales,
    #: over the tensor that holds them (`_record_width`).
    format: Any = None


def read_representations(formats: Mapping[int, Any], streamed: "Streamed",
                         uid: int) -> Tuple[Any, ...]:
    """The stored representations a leaf's matmul format is read from: its
    own and the tensors it streams through a tie (`streamed_sources`'s
    `own`, each as the leaf holds it — `Streamed.held`), and the leaf
    itself. One answer for every consumer that asks what a reader eats —
    the conversion `derive` prices, the fusion condition `readers_eat`
    (`reader_format`) and the precision panel's compute column
    (`matmul_operands`). `formats` is the walk's (`Layer.values`), or the
    same tensors as the checkpoint saved them for the as-shipped question;
    `streamed` is bound to the resolution that question is asked of."""
    return streamed.segments(formats,
                             tuple(dict.fromkeys((*streamed.own, uid))))


def reader_format(analysis: Any, node: Identified) -> Optional[Any]:
    """The activation format the leaf `node`'s kernel eats on its input
    (`ResolvedPrecision.required_format`), from the same representations
    `derive` prices its conversion from; None when it takes the edge as it
    arrives."""
    program = analysis.program
    precision = analysis.resolved_precision
    streamed = streamed_sources(
        node, node.uid, members=(node.uid,),
        read_aliases=program.read_aliases or {},
        borrowed_by=_borrowed_sources(program), precision=precision)
    return precision.required_format(
        node.role, program.stack_of(node),
        read_representations(analysis.formats.values, streamed, node.uid))


@dataclass(frozen=True)
class Streamed:
    """Every stored-tensor node whose bytes one leaf moves, and how it holds
    each (`streamed_sources`).

    `own` is what the leaf (or, fused, each of its origins) stores, plus
    whatever each of those aliases (`Program.read_aliases`: a tied LM head
    streams the embedding's table), each with the share of it read (1 but
    for a tie to part of a tensor). `borrowed` is the parameters threaded in
    along a dataflow edge (`_borrowed_sources`: `F.linear(x, W)`, a bias
    `add`, a sink softmax) — the source's tensor, read once by this reader.
    `split` is the `own` sources the leaf reads through a tie that is a
    split at load (`program.TiedRead.split`): it streams the piece split
    out of that tensor, held at the deployment's format for one
    (`ResolvedPrecision.load_split_format`), not the tensor as stored.
    `precision` is the resolution that format is asked of, bound here once.
    """

    own: Mapping[int, Any]
    borrowed: Tuple[int, ...]
    split: FrozenSet[int]
    precision: Any

    def as_held(self, source: int, rep: Any) -> Any:
        """A `Representation` (or a tensor's `Representations`) of
        `source`'s as this leaf streams it: the piece split out at load
        where its tie is a split, else the representation itself. The one
        place a split read turns into a format — the bytes `_weight_traffic`
        bills, every dtype question about the leaf (`segments`), the
        weights its row names (`access.streamed_weights`) and the scale grid
        its matrices are tiled by (`Analysis.weight_shards`) all come
        through here."""
        if source not in self.split:
            return rep
        return rep.split_at_load(self.precision.load_split_format)

    def piece_rows(self, source: int, rows: Any) -> Any:
        """`rows` of `source`'s stored tensor's leading (output-row) axis —
        the whole tensor's, or one rank's — as this leaf streams them: the
        rows its piece covers where its tie is a split at load, else `rows`.
        The shape half of `as_held`; the row's weights column and
        `Analysis.weight_shards` both read it.

        The piece is its reader's declared weight, and its share of the
        stored tensor (`TiedRead.share`, the declared weight over the
        stored one) is that weight's count of the stored tensor's rows. Not
        a contiguous slice of them: `kv_b_proj` stores each head's W_UK and
        W_UV rows interleaved, so W_UK is `share` of every head's rows — and
        a cut of whole heads keeps that share on every rank. Exact, in
        either binding: a share that does not cover whole rows is refused
        (`exact_div`), because then the piece is no cut of that axis and no
        rows describe it."""
        if source not in self.split:
            return rows
        share = Fraction(self.own[source])
        return exact_div(rows * share.numerator, share.denominator)

    def held(self, walked_formats: Mapping[int, Any], source: int
             ) -> Optional[Tuple[Any, ...]]:
        """The `Representations` of `source`'s stored tensors as this leaf
        streams them (`as_held`, tensor by tensor)."""
        reps = walked_formats.get(source)
        if reps is None:
            return None
        return tuple(self.as_held(source, r) for r in reps)

    def segments(self, walked_formats: Mapping[int, Any],
                 sources: Iterable[int]) -> Tuple[Any, ...]:
        """`segments_of` over `sources`, each as this leaf streams it."""
        return tuple(segment for source in sources
                     for reps in (self.held(walked_formats, source) or ())
                     for segment in reps)


def streamed_sources(node: Identified, uid: int, *, members, read_aliases,
                     borrowed_by, precision: Any) -> Streamed:
    """Every stored-tensor node whose bytes this leaf moves, the reader's
    own and the ones threaded into it (`Streamed`).

    `members` are the walked leaves this row stands for: a fused node's
    origins, else itself. The caller says, because the two callers hold the
    rewrite differently (the traffic walk has the origins map; the access
    projection is handed a fused program whose nodes carry their own).
    Whether a member's tie is a split at load is the tie's own entry
    (`Program.read_aliases`, `TiedRead.split`), so no caller states it.

    One owner, because two consumers ask it: `_weight_traffic` bills these
    bytes, and the access projection reads the DTYPE of the same tensors
    (`projection.access._leaf_traffic_rows`). Asked twice, the answers drift
    — a tied LM head had its bytes billed and its dtype missing.
    """
    own: Dict[int, Any] = {}
    split: set = set()
    # An identity source reads nothing: its output IS the tensor, and the
    # consumer at the other end of the edge is what streams it.
    if not is_identity_source(node.op):
        for member in members:
            own[member] = 1
            for source, tie in read_aliases.get(member, {}).items():
                own[source] = own.get(source, 0) + tie.share
                if tie.split:
                    split.add(source)
    # A fused node's OWN uid is in the scan beside its origins: once a match
    # is absorbed the members are gone from `FusedProgram.nodes()` and the
    # edge to the parameter survives on the fused node's `inputs_obj`.
    borrowed = tuple(dict.fromkeys(
        src for member in (*members, uid)
        for src in borrowed_by.get(member, ())))
    return Streamed(own, borrowed, frozenset(split), precision)


def widest_format(reps: Tuple[Any, ...]) -> Optional[Any]:
    """The resident format of the widest tensor a leaf streams. The GEMM's own
    weight, where it has one: a projection streams one matrix, and a fused
    span streams the widest of the ones it absorbed. Its dtype and its scale
    granularity are read off this one format, so they describe one tensor.

    Takes layer segments (`segments_of`), so a tensor stored wider on some of
    its node's layers is described by the widest of them."""
    formats = [rep.resident for rep in reps if rep.resident is not None]
    if not formats:
        return None
    return max(formats, key=lambda f: dtype_bytes(f.logical_dtype))


def streamed_formats(walked_formats: Mapping[int, Any], streamed: Streamed
                     ) -> Tuple[Any, ...]:
    """The resident formats of the tensors whose dtype describes this leaf's
    matmul: the ones it OWNS, and the ones it only borrows when it owns none.

    A leaf can multiply by a weight it does not store — `F.linear(x, W)`
    threads the matrix in along a dataflow edge, and a tied LM head streams
    the embedding's table. `derive` already bills those bytes
    (`borrowed_weight_reads`), so the row said how much it moved while
    saying nothing about WHAT: `weight_dtype` was None and every consumer
    of the dtype environment fell back to the activation's. An FP8 tied
    head was then keyed, and measured, as a BF16 one.

    Own wins where there is one, rather than the two sets being pooled:
    `widest_format` picks by width, and gpt-oss's expert bank borrows a
    BF16 bias beside its own FP4 weight — pooled, the bias would name the
    kernel. A leaf that owns a tensor is described by what it owns. The one
    answer for the row's weight dtype (`projection.access`) and for the
    weight a matmul's product is promoted by (`weight_promotion`).
    """
    for sources in (streamed.own, streamed.borrowed):
        reps = streamed.segments(walked_formats, sources)
        if any(rep.resident is not None for rep in reps):
            return reps
    return ()


def multiplies_weight(program: Any, members: Iterable[int]) -> bool:
    """Whether a leaf standing for `members` (a fused node's origins, else
    itself) multiplies a stored weight as a matrix (`declaration_is_gemm`)."""
    return any(declaration_is_gemm(program.by_uid(member).declaration)
               for member in members if program.by_uid(member) is not None)


def weight_promotion(node: Identified, streamed: Streamed, *,
                     multiplies: bool, formats: Mapping[int, Any],
                     precision: Any, program: Any) -> Optional[Written]:
    """The dtype a matmul COMPUTES in where the weight it multiplies is
    held wider than its activation, else None: the weight's.

    The type promotion of a mixed product. A BF16 row times an F32 matrix
    is an F32 multiply — its operand upcast as it is loaded, its FLOPs
    timed at the F32 peak, and its cell keyed on the F32 MMA family:
    DeepSeek-V4's hyper-connection mixes (`hc_*_fn`, F32 on disk) and an
    F32 router gate. A matmul (`multiplies`) only: an op that merely reads
    a wide parameter — a sink in a softmax, a selection bias, a positional
    table — computes on the operand it is handed.

    What the launch STORES is not this. Both frameworks' kernels narrow in
    registers as they write (vLLM `triton_ihc.py:297-299`, sglang
    `hy4_ihc.py:325` allocate at the sub-block operand's dtype), so the
    output keeps its edge's declared width and no cast node is grafted for
    a narrowing no kernel launches. Returning a width here and letting
    `declared_output` read it sent F32 down the graph after every promoted
    matmul, which cost Hy4's prefill 14% of a step in tensors the
    hardware never writes.

    The weight is the one the leaf streams (`streamed_formats`), at its
    RESIDENT format: what the checkpoint declares unless a precision
    profile converts it. A weight stored BF16 stays BF16 here however a
    framework loads it (GLM-5.3-Flash's `hc_*_fn`). Only weights that
    store values as-is rank by width (`is_unquantized`): a quantised
    format is dequantised into the activation's dtype, never wider."""
    if not multiplies:
        return None
    widest = widest_format(streamed_formats(formats, streamed))
    if widest is None or not is_unquantized(widest.logical_dtype):
        return None
    width = float(dtype_bytes(widest.logical_dtype))
    if width <= precision.edge_bytes(node.role, program.stack_of(node)):
        return None
    return Written(width, widest.logical_dtype)


def weight_promotions(program: Any, formats: Mapping[int, Any],
                      precision: Any) -> Dict[int, Written]:
    """Every walked leaf whose matmul `weight_promotion` computes wide, and
    the dtype it computes in — one table of it, keyed by walked uid. Read
    for a row's compute dtype (`Traffic.operand_dtype`, and through it
    `ResolvedPrecision.compute_dtype` and the peak column); no width
    question reads it.

    Promotion compares a weight's format against its edge, so it is a
    question about ONE resolution and both of its sides have to come from
    that resolution: `Analysis.weight_promotions` asks it of the resident
    formats and the profile's edges, `Analysis.shipped_weight_promotions`
    of the saved formats and the edges the checkpoint ships. Mixing them —
    the resident table read beside saved formats — reports the profile's
    own widening as something the checkpoint already did.
    """
    read_aliases = program.read_aliases or {}
    borrowed_by = _borrowed_sources(program)
    out: Dict[int, Written] = {}
    for node in program.nodes():
        if node.children:
            continue
        streamed = streamed_sources(
            node, node.uid, members=(node.uid,), read_aliases=read_aliases,
            borrowed_by=borrowed_by, precision=precision)
        held = weight_promotion(
            node, streamed,
            multiplies=multiplies_weight(program, (node.uid,)),
            formats=formats, precision=precision, program=program)
        if held is not None:
            out[node.uid] = held
    return out


def matmul_operands(program: Any, formats: Mapping[int, Any],
                    precision: Any) -> Dict[int, Tuple[Any, ...]]:
    """Every walked leaf that multiplies a stored weight as a matrix
    (`multiplies_weight`), and the representations its matmul's format is
    read from (`read_representations`) — each tensor as the leaf holds it
    under `precision` (`Streamed.as_held`), so a piece split out at load is
    asked at the piece's format, not the stored tensor's.

    The question the priced row asks of its own leaf, asked of every leaf
    at once for a consumer that reports matmuls by role
    (`Analysis.precision_effective`'s compute column). A stored tensor is
    not a matmul: `kv_b_proj`'s parameter holds an FP8 tensor its absorbed
    readers run in BF16, and reading the holder answered FP8 for them.
    Like `weight_promotions`, a question about ONE resolution: `formats` and
    `precision` are both the walk's, or both as the checkpoint ships."""
    read_aliases = program.read_aliases or {}
    borrowed_by = _borrowed_sources(program)
    out: Dict[int, Tuple[Any, ...]] = {}
    for node in program.nodes():
        if node.children or not multiplies_weight(program, (node.uid,)):
            continue
        streamed = streamed_sources(
            node, node.uid, members=(node.uid,), read_aliases=read_aliases,
            borrowed_by=borrowed_by, precision=precision)
        out[node.uid] = read_representations(formats, streamed, node.uid)
    return out


def _borrowed_sources(program) -> Dict[int, Tuple[int, ...]]:
    """Reader uid -> the identity sources whose tensors it reads.

    `F.linear(x, W)`, a bias `add`, a sink softmax, a positional table:
    the weight arrives along a dataflow edge instead of being owned, and
    the node at the other end declares data rather than transforming it.

    Component wrappers are skipped. They repeat their body's `inputs:` and
    have no cost of their own, so counting them would bill the same read
    twice — the same reason `Traffic.sum` builds a component out of its
    children rather than pricing it directly.
    """
    out: Dict[int, List[int]] = {}
    for node in program.nodes():
        if node.is_component:
            continue
        for ref in (node.inputs_obj or ()):
            src = ref.src
            if src is not None and is_identity_source(src.op):
                out.setdefault(node.uid, []).append(src.uid)
    return {uid: tuple(srcs) for uid, srcs in out.items()}
