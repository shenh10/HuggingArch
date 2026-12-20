"""Public cache contracts and their self-contained byte laws.

The cache derivation machinery stays in :mod:`backend.arch.eval.cache`.  This
module owns the published data contracts consumers construct, re-export, and
query: physical cache geometry, one cached tensor's storage/read laws, and the
per-component cache aggregate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import sympy as sp

from ..cache_formats import CacheFormat
from .dim import algebra, ratio, substitute, value_of
from .layer import Layer
from .values import CACHE_LEN, Extent


@dataclass(frozen=True)
class CacheGeometry:
    """Physical tensor geometry and position ownership for cache derivation.

    Cache laws remain properties of the source ``Analysis``.  A production
    projection may provide different, explicitly derived tensor shapes,
    recurrent-state axes (``{state name: (axis, ...)}`` per component, the
    shape of ``Analysis.cache_state``) and a position-owner degree without
    manufacturing a partially local Analysis.
    """

    shapes: Layer[Any]
    state_shapes: Layer[Any]
    positions_over: int = 1
    #: The cached tensors — `(component uid, node uid, name)` — whose
    #: per-rank width this geometry narrowed from the global one: what
    #: tensor parallelism divides of the cache in this deployment, measured
    #: by projecting it (`layout.physical_cache.cache_geometry`).
    tp_divided: FrozenSet[Tuple[int, int, str]] = frozenset()

    def __post_init__(self) -> None:
        if self.positions_over <= 0:
            raise ValueError(
                "cache position ownership degree must be positive, got "
                f"{self.positions_over}"
            )


@dataclass(frozen=True)
class CachedTensor:
    """One tensor a layer keeps, and how much of it exists at a given length.

    `elements` is per POSITION and per copy of the layer — the node's resolved
    output with the batch and sequence axes divided out. `stored` and `read` are
    expressions in `CACHE_LEN`, and they are separate because they disagree:
    DSA keeps every position so its indexer can score them and reads top-K of
    what it kept.
    """

    node: int
    name: str
    elements: Extent
    #: How this tensor is stored in this deployment: the precision profile's
    #: format for its slot kind, else `declared`, else the model's dtype with
    #: no scale. Set when the cache is derived (`_per_call`); None only on a
    #: tensor still being assembled.
    format: Optional[CacheFormat] = None
    #: The format the spec declares for the slot (the HF forward's), None
    #: when it declares none.
    declared: Optional[CacheFormat] = None
    #: What the slot holds — the cache entry's declared `kind:` (`kv`,
    #: `latent`, `recurrent_state`, … ; `slot_kinds:` in
    #: cache_families.yaml). A deployment's cache precision is chosen per kind.
    kind: Optional[str] = None
    stored: Any = CACHE_LEN
    read: Any = CACHE_LEN
    #: The live (query, key) pairs one step's selection reads of this tensor,
    #: per batch row, at the walk's own length — the `read` law summed over
    #: the step's queries (`KVPositions.pairs`), stated where the law that
    #: speaks for the tensor is a selection (a top-k, a window, a pooled
    #: stream). None when it states none: the step's readers stream the
    #: tensor's `read` positions once. Who reads the pairs rather than the
    #: positions is the reader's fact (`gathered_bytes`).
    pairs: Any = None
    #: The innermost (channel) axis's extent, per rank — what the quant-scale
    #: conventions group over — and the rows beside it: the product of every
    #: other axis that is neither the batch nor the sequence (a K tensor's
    #: heads). `elements` is the flat per-position count and cannot answer
    #: "rows × channel" on its own, so both are read off the one shape at
    #: derivation, by axis identity — a cached node's resolved output, a
    #: recurrent state's declared axes. None when the walk bound no shape, or
    #: bound one symbolically — scale math is asked numerically, and an
    #: untracked split declines it rather than guessing one row.
    inner: Optional[Extent] = None
    rows: Optional[int] = None
    #: How many ranks divide this tensor's POSITION axis. Width sharding is
    #: already reflected in ``elements``; this is only the ownership of the
    #: positions substituted by the consumer. Recurrent state has no position
    #: axis and therefore always keeps the default value of one.
    positions_over: int = 1
    #: A recurrent state: one fixed tensor per request that no graph node
    #: outputs, shaped by its own declared axes. `node` is then its declared
    #: `carrier` — the leaf whose kernel reads and rewrites it each step, and
    #: so the one it is billed and drawn on.
    recurrent: bool = False

    def __post_init__(self) -> None:
        if self.positions_over <= 0:
            raise ValueError(
                "cached tensor position ownership degree must be positive, got "
                f"{self.positions_over}"
            )

    def positions(self, cache_len: Extent, *, read: bool = False) -> Extent:
        """The law, at a length. Substitution rather than a second evaluation of
        the op's lambda: the lambda closed over the frame's other dims when the
        walk recorded it, and re-running it here would need that frame back."""
        expr = self.read if read else self.stored
        if expr is None:
            return cache_len
        return substitute(expr, CACHE_LEN, cache_len)

    @property
    def dtype(self) -> str:
        """The element dtype the tensor is stored at."""
        return self.resolved_format.dtype

    @property
    def resolved_format(self) -> CacheFormat:
        if self.format is None:
            raise ValueError(f"cached tensor {self.name!r} has no format: "
                             f"read it off a derived cache")
        return self.format

    @property
    def format_name(self) -> Optional[str]:
        """How this tensor is stored, by its registry name
        (`cache_formats.CacheFormat.name`): the scales' organisation, their
        dtype, a write transform and an unquantised tail, none of which the
        element dtype (`dtype`) can say. DeepSeek-V4's FlashMLA record and
        an FP8 index key with one F32 scale are both FP8 E4M3.

        None for a tensor stored plain (no scale, transform or tail): its
        dtype is then the whole of the format. A format the registry does
        not name — a precision profile may spell one out — is given by its
        label (`CacheFormat.label`), which is no registry name, so a
        consumer that keys by name refuses it rather than reading it as some
        other format. The one naming rule for every launch that touches the
        tensor: the leaf that writes it as its output
        (`LeafAccess.output_format`) and every row that reads it or writes
        it beside its output (the measurement key's `kv_format`)."""
        fmt = self.resolved_format
        if fmt == type(fmt).plain(fmt.dtype):
            return None
        return fmt.name or fmt.label()

    @property
    def element_bytes(self) -> float:
        """Mean bytes per element: the format's width, or with an
        unquantised tail both widths over this tensor's row."""
        return self.resolved_format.bytes_per_element(self.inner)

    @property
    def data_position_bytes(self) -> Extent:
        """The element bytes of one stored position of one copy — the data
        half of `position_bytes`, for a display that shows the split."""
        return self.elements * self.element_bytes

    @property
    def scale_position_bytes(self) -> float:
        """The dynamic-scale bytes riding one stored position of one copy —
        the other half of `position_bytes`. Zero for an unscaled format and
        for one whose scales are static (`static_scale_bytes`)."""
        if self.resolved_format.scale is None:
            return 0.0
        dynamic, _static = self.scale_overhead()
        return dynamic * self.resolved_format.scale_bytes

    @property
    def position_bytes(self) -> Extent:
        """What one stored position of one copy occupies: its data and the
        dynamic scales its format writes beside it. The one per-position
        size every cache figure multiplies — storage, a request's bytes,
        the per-token slope, the decode read — so none of them can count
        the data and forget the scales a kernel stores and reads with it."""
        scale = self.scale_position_bytes
        return (self.data_position_bytes + scale if scale
                else self.data_position_bytes)

    @property
    def written_width(self) -> Extent:
        """Bytes per element of this tensor as its writer lands it: one
        position's `position_bytes` — data, an unquantised tail and the
        dynamic scales riding it — over the elements that position holds.
        The width an edge carrying the tensor is priced at, so a step's
        write of it and its decode read are the same size per position."""
        return ratio(self.position_bytes, self.elements,
                     empty=self.element_bytes)

    @property
    def static_scale_bytes(self) -> float:
        """Scale bytes one copy holds once, whatever the length (per-tensor
        and per-channel scales): not a position's, so never in `bytes_at`."""
        if self.resolved_format.scale is None:
            return 0.0
        _dynamic, static = self.scale_overhead()
        return static * self.resolved_format.scale_bytes

    def bytes_at(self, cache_len: Extent, *, read: bool = False) -> Extent:
        """Stored bytes one copy holds (or reads per query) at `cache_len`:
        `position_bytes` at the law's positions, data and dynamic scales
        together. Static scales are `static_scale_bytes`."""
        return (self.position_bytes
                * self.positions(cache_len, read=read)
                / self.positions_over)

    def gathered_bytes(self) -> Optional[Extent]:
        """Bytes one copy hands an attention kernel that gathers its
        selection, per batch row, in one step: `position_bytes` at each live
        pair. A sparse attention kernel reads each query's selected rows by
        index (FlashMLA sparse, vLLM `_gqa_sparse_fwd_kernel`, sglang
        `_sparse_gqa_chunk_prefill` — a grid over queries), so two queries
        selecting one row read it twice. Rows are shared across queries only
        by a prompt several requests share, read once by a shared-prefix
        kernel — a deployment the engine does not model, so for distinct
        requests this is exact and under a shared prefix it is an upper bound.
        At one query a step it is the `read` law's bytes. None when the law
        states no selection."""
        if self.pairs is None:
            return None
        return self.position_bytes * self.pairs / self.positions_over

    @property
    def is_growing(self) -> bool:
        """Whether the storage law still has the length free in it — a window
        grows until its window, a recurrent state never does."""
        return bool(algebra(self.stored).free_symbols & {CACHE_LEN})

    def scale_overhead(self) -> Tuple[float, float]:
        """`(dynamic_per_position, static)` scale COUNTS for one copy of this
        tensor under its own format (`CacheFormat.scale_counts`): zero for an
        unscaled format. Their bytes are `scale_position_bytes` and
        `static_scale_bytes`."""
        return self.resolved_format.scale_counts(
            float(value_of(self.elements)), self.inner, self.rows)


@dataclass(frozen=True)
class Cache:
    """What one attention layer keeps, per copy of that layer.

    Per COPY, like every other value the walk produces: a model total is this
    joined against `Analysis.instances`, not baked in here. `label` and `variant`
    are carried because the KV class decides how the cache shards — an MLA latent
    is replicated across tensor-parallel ranks while a GQA layer's heads split —
    and a consumer asking that question should not have to re-find the component.
    """

    component: int
    tensors: Tuple[CachedTensor, ...] = ()
    label: Optional[str] = None
    variant: Optional[str] = None
    #: Whether this cache survives between decode steps, and so belongs in a
    #: serving memory budget.
    #
    # An encoder's attention allocates a cache inside one forward pass and drops
    # it: a vision or audio tower runs once over an image, not once per token,
    # and billing its cache per request adds a gigabyte to Step-3.7-Flash that
    # no server ever holds. A backbone layer and a speculative head both keep
    # theirs across steps. The distinction is whether the stack attaches to the
    # token stream, which its `inputs:` declares — the same thing
    # `Stack.reads_hidden_state` reads, asked here rather than restated, so a
    # new kind of head is classified once.
    persists: bool = True

    def bytes_at(self, cache_len: Extent, *, read: bool = False) -> Extent:
        """Bytes one copy of this layer holds at `cache_len` — or reads per
        query, which is the same sum under the other law.

        `cache_len` is the GLOBAL context length, always: it is what a request
        asked for, not what a rank happens to hold, and asking the caller to
        pre-divide it would put the sequence shard somewhere every caller has to
        remember. Each tensor applies its own ``positions_over`` exactly once;
        a recurrent state in the same component has no position axis to divide.
        """
        return sum(
            (tensor.bytes_at(cache_len, read=read)
             for tensor in self.tensors),
            0,
        )

    def groups(self) -> List[Tuple[Any, Extent, List[str]]]:
        """`(positions law, bytes per position, names)`, merged where the law
        and the width agree.

        The merge key is the law and the byte count, never the names: K and V
        coincide on most models and are two entries with different extents on
        the ones where they do not, so assuming the pair would report one of
        them twice.
        """
        buckets: Dict[Tuple[str, Any], Tuple[Any, Extent, List[str]]] = {}
        for tensor in self.tensors:
            per_position = tensor.position_bytes / tensor.positions_over
            key = (sp.srepr(algebra(tensor.stored)), per_position)
            if key in buckets:
                law, total, names = buckets[key]
                buckets[key] = (law, total + per_position,
                                [*names, tensor.name])
            else:
                buckets[key] = (tensor.stored, per_position, [tensor.name])
        return list(buckets.values())
