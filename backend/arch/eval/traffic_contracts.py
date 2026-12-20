"""Public traffic contracts and the records that make up their terms.

``traffic`` owns the derivation.  This module owns the shapes callers and
derived layers exchange: table reads, the traffic terms, the geometry a
production projection must hand the derivation, and the edge / write / cast
records those terms name.  Keeping them separate makes the wire contract
importable without loading the derivation itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import (Any, FrozenSet, Iterable, Mapping, Optional, Tuple)

import sympy as sp

from . import cache
from .dim import Dim, algebra, expr_of, ratio
from .layer import Layer
from .values import Extent


__all__ = ["TableRead", "Traffic", "TrafficGeometry"]


@dataclass(frozen=True)
class TableRead:
    """A lookup leaf's weight read before its cap: the table it gathers
    from (bytes and scales, as the leaf holds it), the lookups one step
    makes and the table's global row count. The read is
    `min(table, table x lookups / rows)` (`_table_read_fractions`)."""
    weight: Extent
    metadata: Extent
    lookups: Extent
    rows: Extent
    #: The table is a parameter the leaf reads off an edge
    #: (`OpSpec.lookup` with a table port), billed as a borrowed read.
    borrowed: bool = False

    def scaled(self, count: Extent) -> "TableRead":
        """`count` copies, each gathering its own rows. A borrowed table is
        its source's one copy, whatever the reader's count."""
        if count == 1 or self.borrowed:
            return self
        return replace(self, weight=self.weight * count,
                       metadata=self.metadata * count)


@dataclass(frozen=True)
class Traffic:
    """HBM bytes one node moves in one step."""

    weight_reads: Extent = 0
    metadata_reads: Extent = 0
    act_reads: Extent = 0
    act_writes: Extent = 0
    #: The activation read no edge price could express: cache-resident bytes
    #: whose size follows the cache's own growth law rather than the reader's
    #: shape. Split out from `act_reads` because it is derived differently, not
    #: because it is a different kind of byte — `total` adds it and so does the
    #: per-op projection.
    #
    # It is the COMPLEMENT of the clip in `derive`, not a second copy of the
    # cache: an edge whose span its source materialised in full carries every
    # cache byte in `act_reads` already, and lands zero here. A decode step
    # lands the whole cache here; a fresh prefill lands none of it; a chunked
    # prefill lands the prefix it did not just write. Read it as "cache reads
    # the shapes do not show", never as "all cache reads".
    kv_reads: Extent = 0
    #: The quantised copy of its own input operand a matmul's kernel needs
    #: and the edge does not carry: written by the quantise and read back by
    #: the GEMM (`ResolvedPrecision.conversion`, the design's §3.7). Zero on
    #: every leaf whose kernel eats the edge as it arrives, and zero again
    #: once a framework's fused launch writes the edge in that format
    #: (`absorbs_consumer_quant`) — one format change, one price, whichever
    #: node pays it.
    convert_bytes: Extent = 0
    #: Weight bytes this node reads out of an IDENTITY SOURCE — a node whose
    #: output is the tensor it stores (`arity() == 0 and has_weight() and not
    #: is_buffer`: `parameter_tensor`, `parameter_vector`). Such a node moves
    #: nothing itself; whoever consumes its output is the kernel that streams
    #: the bytes, which is what "the read bills whoever moves the bytes" means.
    #
    # Held apart from `weight_reads`: the bytes are the source's tensor,
    # streamed by this reader (gpt-oss's packed expert bias, read by the GEMM
    # it is threaded into). The row adds the two (`access._leaf_traffic_rows`).
    borrowed_weight_reads: Extent = 0
    #: The borrowed tensors' quant-metadata (scale) bytes, held apart from
    #: `metadata_reads` the same way.
    borrowed_metadata_reads: Extent = 0
    #: Elements behind `weight_reads` / `borrowed_weight_reads`, kept beside
    #: them so a consumer wanting the EFFECTIVE width divides bytes by what
    #: was actually streamed. It used to divide by the row's `params`, which
    #: equals this only while a row streams exactly the parameters it owns —
    #: false both ways once a weight is billed to the kernel that moves it:
    #: the parameter row owns params and streams nothing; the reader streams
    #: elements it does not own.
    weight_elems: Extent = 0
    borrowed_weight_elems: Extent = 0
    #: A lookup leaf's `weight_reads` / `metadata_reads` before the cap, so
    #: the read can be stated at another step's lookups. None on every other
    #: node, and on a sum of nodes.
    table: Optional[TableRead] = None
    #: The terms `act_reads` is the sum of, one per input edge read (and one
    #: for an in-place update's own output): `elements * width` each. What a
    #: display of this node's activation read prints — the same fan-out,
    #: clip and width the price used, not a second reading of the shapes.
    #: Empty on a sum of nodes.
    in_edges: Tuple["_EdgeRead", ...] = ()
    #: The terms `act_writes` is the sum of, one per tensor written
    #: (`_PortWrite`), at the width the price used — a launch that writes its
    #: output quantised is billed, and displayed, at the narrow width. What a
    #: display of this node's activation write prints, the same way `in_edges`
    #: serves the read. Empty on a sum of nodes.
    out_terms: Tuple["_PortWrite", ...] = ()
    #: The dtype this leaf's kernel computes on, as it was billed: for an
    #: elementwise op its operands' promoted type (`promoted_operand`), for
    #: any other its first input edge's (`in_edges[0]`, the operand a
    #: matmul's own format applies to), promoted with the weight a matmul
    #: multiplies where that is wider (`weight_promotion`). None where it
    #: reads no data operand —
    #: none at all, or only the indices its op declares (`OpSpec.
    #: input_dtype`) — and on a sum of nodes. The measurement key's
    #: activation slot reads this (`ResolvedPrecision.compute_dtype`).
    operand_dtype: Optional[str] = None
    #: The standalone format change this leaf's input needs, when no
    #: producer absorbed it (`CastLaunch`) — one launch, which
    #: `convert_bytes` prices and nothing else could take apart. None where
    #: the kernel eats the edge as it arrives, where a framework's fused
    #: launch wrote it narrow, and on a sum of nodes.
    cast: Optional["CastLaunch"] = None
    #: The quantised activation format (`ActivationFormat`) this leaf WRITES
    #: on each output port that carries one, by port (`""` the primary):
    #: `Written.format` of the walk that prices the write (`declared_output`).
    #: Two writers state one — a grafted cast (`inference.materialize_casts`)
    #: declares the format it was grafted for on its node
    #: (`SpecIRNode.output_format`), and a fused launch that took a cast in
    #: writes what that member declares, on the port it publishes the member
    #: at (`_written_formats`) — and an element copy of that record (a MoE
    #: dispatch, the exchange after it) hands it on. A measured row's dtype
    #: environment reads the primary port's (`LeafAccess.output_format`).
    #: Empty everywhere else, and on a sum of nodes.
    written_formats: Mapping[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> Extent:
        return (self.weight_reads + self.metadata_reads + self.act_reads
                + self.act_writes + self.kv_reads + self.convert_bytes
                + self.borrowed_weight_reads + self.borrowed_metadata_reads)

    def __add__(self, other: "Traffic") -> "Traffic":
        return Traffic(
            weight_reads=self.weight_reads + other.weight_reads,
            metadata_reads=self.metadata_reads + other.metadata_reads,
            act_reads=self.act_reads + other.act_reads,
            act_writes=self.act_writes + other.act_writes,
            kv_reads=self.kv_reads + other.kv_reads,
            convert_bytes=self.convert_bytes + other.convert_bytes,
            borrowed_weight_reads=(self.borrowed_weight_reads
                                   + other.borrowed_weight_reads),
            borrowed_metadata_reads=(self.borrowed_metadata_reads
                                     + other.borrowed_metadata_reads),
            weight_elems=self.weight_elems + other.weight_elems,
            borrowed_weight_elems=(self.borrowed_weight_elems
                                   + other.borrowed_weight_elems),
        )

    @staticmethod
    def sum(parts: Iterable["Traffic"]) -> "Traffic":
        out = Traffic()
        for part in parts:
            out = out + part
        return out

    def scaled(self, count: Extent) -> "Traffic":
        """`count` copies of this node's traffic.

        Every term alike, which is where this differs from `Cost` — that one
        scales params by the stored count and flops by the active one, because a
        MoE stores more experts than it runs. Bytes have no such split: a step
        moves what it moves. Two combines over the same roots, which is why
        `Program.contributions` hands out the count rather than applying it.
        """
        if count == 1:
            return self
        return Traffic(
            weight_reads=self.weight_reads * count,
            metadata_reads=self.metadata_reads * count,
            act_reads=self.act_reads * count,
            act_writes=self.act_writes * count,
            kv_reads=self.kv_reads * count,
            convert_bytes=self.convert_bytes * count,
            borrowed_weight_reads=self.borrowed_weight_reads * count,
            borrowed_metadata_reads=self.borrowed_metadata_reads * count,
            weight_elems=self.weight_elems * count,
            borrowed_weight_elems=self.borrowed_weight_elems * count,
            table=None if self.table is None else self.table.scaled(count),
        )

    def intensity(self, flops: Extent) -> Extent:
        """FLOPs per byte. Which side of the roofline a node sits on, and so
        which of two implementations of the same function is faster — the
        question neither FLOPs nor bytes answers alone. Zero where the node
        moves nothing."""
        return ratio(flops, self.total, empty=0)


@dataclass(frozen=True)
class TrafficGeometry:
    """Physical layers supplied by a complete production projection.

    Workload laws, graph identity and attribution remain on ``Analysis``.
    This bundle replaces only the physical inputs traffic reads, so a caller
    cannot mix a local shape layer with global storage or cache laws.
    """

    shapes: Layer[Any]
    storage: Layer[Any]
    formats: Layer[Any]
    cache: Layer[Any]
    #: The same program's shapes unsplit — `shapes` before any deployment
    #: cut them (`shapes` itself when it is unsplit). Whether a reader reads
    #: the cache is asked here (`_spans_in_whole_frame`): per rank, a reader
    #: and the tensor it reads can be cut differently. Replacing `shapes`'
    #: program replaces it too.
    whole_shapes: Layer[Any]
    #: Whole-cache view uid -> how many times fewer positions that view's
    #: invocation owns than the tensor landed on ITS edge in this program.
    #: The divisor is a ratio of two shape facts, not a property of the view
    #: alone: before Ulysses' all-gather both frames are sequence-cut, while
    #: after it the landed tensor is whole and the invocation is cut.  It is
    #: a fact of `shapes`' program: replacing `shapes` replaces it too.
    cache_view_frame_divisor: Mapping[int, Extent] = field(
        default_factory=dict)

    @staticmethod
    def _axis_identity(axis: Any, *, tracked_only: bool = False) -> Optional[str]:
        if tracked_only and not isinstance(axis, Dim):
            return None
        return sp.srepr(algebra(expr_of(axis)))

    @classmethod
    def _axes_identity(
        cls,
        axes: Any,
        *,
        tracked_only: bool = False,
    ) -> Optional[tuple]:
        if axes is None:
            return None
        return tuple(
            cls._axis_identity(axis, tracked_only=tracked_only)
            for axis in axes
        )

    @classmethod
    def _shape_structure(cls, shape: Any) -> tuple:
        return (
            tuple(
                cls._axes_identity(axes, tracked_only=True)
                for axes in shape.ins
            ),
            cls._axes_identity(shape.out, tracked_only=True),
            tuple(
                (name, cls._axes_identity(axes, tracked_only=True))
                for name, axes in sorted(shape.ports.items())
            ),
        )

    @classmethod
    def _stored_tensor_identity(cls, tensor: Any) -> tuple:
        return (
            tensor.module,
            tensor.suffix,
            tensor.logical_suffix,
            tensor.kind,
            tensor.dtype,
            tensor.axis_refs,
            cls._axes_identity(tensor.shape),
        )

    @classmethod
    def _format_identity(cls, reps: Any) -> tuple:
        """One stored tensor's formats, over every layer segment it has.

        A tensor whose node stores it one way across its layers is one
        segment, which is almost every tensor; a layer-scoped
        `quant_context.overrides` row makes it several, and then all of them
        are the identity. Asking for "the" format would raise here, and
        comparing one of them would let a projection drop a segment and still
        look unchanged."""
        def _tensor_format(fmt: Any) -> Any:
            if fmt is None:
                return None
            return (
                replace(fmt, metadata=()),
                tuple(cls._stored_tensor_identity(row) for row in fmt.metadata),
            )

        return tuple(
            (segment.layers, _tensor_format(segment.saved),
             _tensor_format(segment.intent))
            for segment in reps)

    @staticmethod
    def _cache_identity(entry: Any) -> tuple:
        def _law(value: Any) -> str:
            return sp.srepr(algebra(value))

        return (
            entry.component,
            entry.label,
            entry.variant,
            entry.persists,
            tuple(
                (
                    tensor.node,
                    tensor.name,
                    tensor.dtype,
                    _law(tensor.stored),
                    _law(tensor.read),
                )
                for tensor in entry.tensors
            ),
        )

    def validate(self, analysis: Any, *, program: Any = None) -> None:
        target = analysis.program if program is None else program
        if self.shapes.program is not target:
            raise ValueError(
                "traffic geometry shapes belong to a different Program"
            )
        if self.whole_shapes.program is not target:
            raise ValueError(
                "traffic geometry whole shapes belong to a different Program"
            )
        for label, layer in (
            ("storage", self.storage),
            ("formats", self.formats),
            ("cache", self.cache),
        ):
            if layer.program not in (analysis.program, target):
                raise ValueError(
                    f"traffic geometry {label} belongs to a different Program"
                )
        if target is analysis.program:
            if set(self.shapes.values) != set(analysis.shapes.values):
                raise ValueError("traffic geometry must project every shape owner")
            for uid, source in analysis.shapes.values.items():
                if self._shape_structure(
                    self.shapes.values[uid]
                ) != self._shape_structure(source):
                    raise ValueError(
                        "traffic geometry changed shape axis identity for "
                        f"owner {uid}"
                    )
        if set(self.storage.values) != set(analysis.storage.values):
            raise ValueError("traffic geometry must project every storage owner")
        if set(self.formats.values) != set(analysis.formats.values):
            raise ValueError("traffic geometry must project every format owner")
        for uid, source_tensors in analysis.storage.values.items():
            local_tensors = self.storage.values[uid]
            source_formats = analysis.formats.values[uid]
            local_formats = self.formats.values[uid]
            cardinalities = {
                len(source_tensors),
                len(local_tensors),
                len(source_formats),
                len(local_formats),
            }
            if len(cardinalities) != 1:
                raise ValueError(
                    f"traffic geometry changed storage cardinality for owner {uid}"
                )
            if tuple(map(self._stored_tensor_identity, local_tensors)) != tuple(
                map(self._stored_tensor_identity, source_tensors)
            ):
                raise ValueError(
                    f"traffic geometry changed storage tensor identity for owner {uid}"
                )
            if tuple(map(self._format_identity, local_formats)) != tuple(
                map(self._format_identity, source_formats)
            ):
                raise ValueError(
                    f"traffic geometry changed format identity for owner {uid}"
                )
        expected_cache = cache.derive(analysis)
        if set(self.cache.values) != set(expected_cache.values):
            raise ValueError("traffic geometry must project every cache owner")
        for uid, source in expected_cache.values.items():
            if self._cache_identity(self.cache.values[uid]) != self._cache_identity(
                source
            ):
                raise ValueError(
                    f"traffic geometry changed cache tensor identity for owner {uid}"
                )


@dataclass(frozen=True)
class _EdgeRead:
    """What one input edge contributed to a leaf's activation read: the
    producer it came from, the elements read after fan-out, the width they
    were priced at and the tensor's innermost extent (a per-token scale is
    one per row)."""

    producer: Optional[int]
    #: The producer's output port this edge read ("" for the main output).
    #: A launch publishing several tensors quantises the one its consumers
    #: read, not all of them.
    port: str
    elements: Extent
    width: float
    #: The dtype `width` is the bytes of (`Written.dtype`), or None for a
    #: composite row: heterogeneous parts have no one dtype, and their
    #: authoritative records are `parts`.
    dtype: Optional[str]
    inner: Any
    #: Which input of the reader (`Shape.ins` position); -1 for the reader's
    #: own output, read back by an in-place update.
    index: int = 0
    #: The fan-out the input's span was divided by (`_fanout`): the stride-0
    #: repetition its chain of views introduced.
    fanout: Extent = 1
    #: Whether that repetition gave a head axis to a tensor stored without
    #: one (`_Fanout.headless_store`) — absorbed MLA's latent, not GQA's
    #: grouped KV heads. The ratio stops saying so at one head per rank.
    headless_store: bool = False
    #: Whether `elements` is still the input's span over `fanout`. False when
    #: the cache law took the span over (the edge prices the rows this step
    #: wrote, or nothing) — what is read then is not the input's shape.
    spanned: bool = True
    #: The sequence branches that made `elements`, with each branch's actual
    #: reach. Internal to the derivation: the public access row still exposes
    #: one term per input edge, while this records why a mixed edge is partly
    #: activation and partly cache.
    branches: Tuple["_EdgeBranchRead", ...] = ()
    #: The feature parts of a logical composite row. Empty for an ordinary
    #: one-part edge; when present, billing iterates parts rather than using a
    #: scalar dtype/width.
    parts: Tuple["_EdgePartRead", ...] = ()


@dataclass(frozen=True)
class CastLaunch:
    """A format change on one leaf's input that NO producer absorbed.

    Which is to say: a launch of its own. The frameworks run it as one —
    vLLM quantises at `BlockScaledMMLinearKernel.py:119` and calls the GEMM
    at `:132`, sglang at `fp8_utils.py:1355` — and `kernel_bench` measures
    it as the `quantise_activation` cell. `Traffic.convert_bytes` prices it,
    but as a number inside the CONSUMER's traffic, so everything downstream
    reads one node where the hardware runs two: the benchmark row bills the
    GEMM for both and comes out at 1.7-2.7x the card's bandwidth, which is
    how 6,196 measured rows were refused by the SOL gate.

    This is the fact those readers need instead, published where the
    pre-graft walk prices the conversion (`_settle_conversions`) rather than
    re-derived from a byte count nobody can take apart. It is the CONSUMER's
    record: the serving graph grafts one `quantise_activation` node per
    tensor and format from these (`inference.materialize_casts`), and where
    that node stands and which launch takes it in are the graft's and
    fusion's, not this record's.

    The three bytes are the split of what the consumer's pre-graft row
    carries: `wide_read` is the operand as the edge holds it — the quantise
    kernel's read, priced on the consumer's `act_reads` because the
    consumer is the only node there is — and `narrow_write` + `narrow_read`
    are `convert_bytes`, the copy written once and streamed back once.
    """

    #: The leaf whose kernel needs the operand in another format.
    consumer: int
    #: Which of its inputs (`Shape.ins` position).
    index: int
    #: What wrote the edge, per class of the consumer's iterations
    #: (`activation_edges.iteration_classes`): `(iterations, (launch uid,
    #: port))`, the writer None for a model input. A template's layers can
    #: read their operand from different launches — DeepSeek-V3's first
    #: MoE layer from the dense → MoE seam, the others from the MoE → MoE
    #: one — and each class names its own. The bytes below are per run and
    #: the same in every class: they are the operand's and the target
    #: format's (`_format_width`), and no writer enters them.
    producers: Tuple[Tuple[FrozenSet[Optional[int]],
                           Optional[Tuple[int, str]]], ...]
    #: `quantise`, `requantise` or `dequantise` (`precision.Conversion.kind`).
    kind: str
    #: The format written, None when the cast lands on a plain dtype.
    target: Any
    #: The element dtype written.
    target_dtype: str
    #: Bytes the cast launch READS: the operand as the edge holds it.
    wide_read: Extent
    #: Bytes it writes: the narrow copy and its scales.
    narrow_write: Extent
    #: Bytes the consumer then streams back in.
    narrow_read: Extent

    @property
    def convert_bytes(self) -> Extent:
        """What `Traffic.convert_bytes` holds for this cast: the narrow copy
        written once and read once. Stated here so the two cannot drift."""
        return self.narrow_write + self.narrow_read


@dataclass(frozen=True)
class _PortWrite:
    """What one written tensor contributed to a leaf's activation write: the
    output port it lands on ("" the main output), the elements written and
    the width they were priced at. A recurrent state's write-back, which no
    port publishes, is a term named for the state, `cached` on it and never
    `spanned` (`_settle_state_writes`).

    `spanned` is `_EdgeRead.spanned`'s question on this side: whether
    `elements` is still the whole of what that port publishes. A fused
    boundary that only rewrote a region of its output publishes more than
    its launch wrote (`Shape.written_elements`), and a display that printed
    the published shape there would state a charge the row does not make —
    which is the one thing the access popover must never do
    (`test_access_formula_states_the_charge`). The display prints the
    region's elements instead, exactly as it does for a read the cache law
    took over."""

    port: str
    elements: Extent
    width: Extent
    spanned: Any = True
    #: The element dtype written: the activation dtype, a declared dtype, a
    #: cached tensor's format dtype.
    dtype: Optional[str] = None
    #: The cached tensor this write lands (`eval.cache.landed_by`), None
    #: for an activation.
    cached: Any = None


@dataclass(frozen=True)
class _EdgeBranchRead:
    """One sequence branch's contribution to an `_EdgeRead`.

    A gathered live branch is initially recorded at its one-pass size; the
    post-walk settlement replaces that read with this reader's share of the
    query-by-row gather, as cache laws are settled across their readers.
    """

    producer: Optional[int]
    seeds: FrozenSet[int]
    rows: Extent
    elements: Extent
    spanned: bool
    #: Whether the evaluator says this reader gathers the branch. Set only on
    #: a live branch; cache branches settle through their cache laws instead.
    gathered: bool = False
    #: The stream marker that stated `rows` (and a live gather's pairs).
    law_node: Optional[int] = None
    #: The feature parts this branch carries, with their own byte records.
    parts: Tuple["_EdgePartRead", ...] = ()


@dataclass(frozen=True)
class _EdgePartRead:
    """One feature part's contribution to an edge read.

    A composite logical row is not one dtype-wide tensor. This record keeps the
    part's lineage and the bytes that part actually contributes, so traffic can
    sum heterogeneous parts instead of averaging them.
    """

    lineage: cache.KVPartLineage
    elements: Extent
    width: Extent
    dtype: Optional[str] = None
    format: Any = None
