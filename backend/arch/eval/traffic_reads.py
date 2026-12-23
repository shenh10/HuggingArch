"""Activation, live, and gathered read settlement for traffic.

``traffic`` owns byte derivation and its orchestration.  This module owns the
read-side settlement that derivation feeds it: element-copy identity, fanout
and context splits, activation edge reads, one-cache-law validation, gathered
live-read settlement, and the declared output facts those reads need.  It does
not import the derivation, so the read settlement can be tested and consumed
without loading ``traffic.py``.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import (Any, Dict, FrozenSet, Iterable, List,
                    Mapping, Optional, Sequence, Tuple)

import sympy as sp

from ..dims import get as dim_symbol
from ..dtypes import dtype_bytes
from ..op_names import is_join_name
from ..ops import (OP_REGISTRY, ShapeKind, attention_kernel,
                   DISPATCH_OP, gather_source,
                   is_identity_source, repeats_input)
from . import cache
from .cache import (Edges,
                    ContextBranch,
                    ContextCoverage,
                    covered_context_source as _covered_source,
                    is_view as _is_view,
                    materialized as _materialized)
from .dim import (ceil_div, exact, exact_div, expr_of, minimum,
                  ratio, same_law, names_of, where)
from .launch import FusedNode, score_matrix_owner
from .layer import Layer
from .refusal import SpecRefusal
from .values import Extent, product
from .node import Identified
from .traffic_contracts import (Traffic, _EdgeBranchRead,
                                _EdgePartRead, _EdgeRead)
from .traffic_formats import Written as Written


@dataclass(frozen=True)
class ElementCopy:
    """What a node that only COPIES elements copies, read off declarations.

    A copy writes elements of its data inputs unchanged and computes
    nothing: a view (`OpSpec.is_view_op`, or a component made only of
    views), a collective that does not reduce (`is_comm_op` and not
    `reduction`: all_to_all, all_gather, send_recv), an index gather of its
    `gather_source` (a MoE dispatch's `permute` is one), and a join
    (`AXIS_CONCAT`). Everything else computes, a reducing collective
    included (it sums).

    Two facts of a copy decide what a quantised record does across it
    (`keeps_rows`, and whether it is exact, which `commutes` combines with
    it), and both come from the op's dim correspondence (`axis_propagation.dim_map`)
    over the walked shapes, or, for a collective (whose declaration is
    shape-preserving and whose per-rank geometry is its event's), from its
    per-rank shapes:

      * `keeps_rows`: the output's innermost axis IS the data input's
        innermost axis, at the same extent — the axis a per-group scale
        lies along. Copying whole rows copies each row's scales with it,
        so quantising before the copy is quantising after it.
      * exact: it writes exactly the elements it is handed (no narrowing,
        no repetition). A view must be (a narrowed view would make a cast
        moved above it quantise elements nobody reads); a gather may
        repeat rows (`permute` copies each token `topk` times, and
        quantising the token once is the point), a collective moves what it
        moves.

    One answer, asked by the width walk (`declared_output`: a copy writes
    what it reads) and by the cast graft's canonicalisation (a cast commutes
    above a copy that keeps rows, `inference.materialize_cast`)."""

    #: The inputs (`inputs_obj` positions) whose elements it writes.
    inputs: Tuple[int, ...]
    keeps_rows: bool
    #: Whether a cast may move above it: it keeps rows, has one data input,
    #: and moves no fewer elements than it is handed (a view exactly them).
    commutes: bool
    #: Whether it is the tensor it reads, re-indexed or moved (a view, a
    #: collective) rather than a new tensor made of copies (a gather, a
    #: join): a cached tensor stays that tensor across the former only.
    same_tensor: bool

    @classmethod
    def of(cls, node: Identified, shapes: Any = None
           ) -> Optional["ElementCopy"]:
        """The copy `node` is, None when it computes. `shapes`: the walk's
        shape layer over the graph `node` is in (`Layer`), without which
        neither row fact can be read and both are False."""
        refs = tuple(node.inputs_obj or ())
        if not refs:
            return None
        spec = OP_REGISTRY.get(node.op or "")
        values = {} if shapes is None else shapes.values
        if node.provenance == "comm":
            if spec is None or spec.reduction or len(refs) != 1:
                return None
            shape = values.get(node.uid)
            keeps = (shape is not None and len(shape.ins) == 1
                     and bool(shape.ins[0]) and bool(shape.out)
                     and same_law(shape.ins[0][-1], shape.out[-1]))
            return cls((0,), keeps, keeps, True)
        if _is_view(node):
            leaves = ([node] if not node.children
                      else [leaf for leaf in _leaves_of(node)])
            keeps = all(_keeps_rows(leaf, 0, values.get(leaf.uid))
                        for leaf in leaves)
            exact_ = all(_moves_what_it_is_handed(values.get(leaf.uid))
                         for leaf in leaves)
            return cls((0,), keeps, keeps and exact_, True)
        if spec is None or node.children:
            return None
        if spec.gather_source is not None and spec.gather_source < len(refs):
            index = spec.gather_source
            shape = values.get(node.uid)
            keeps = _keeps_rows(node, index, shape)
            return cls((index,), keeps, keeps, False)
        if spec.shape_kind is ShapeKind.AXIS_CONCAT:
            inputs = tuple(range(len(refs)))
            shape = values.get(node.uid)
            keeps = all(_keeps_rows(node, i, shape) for i in inputs)
            # One cast above a join would be one per operand: not a move
            # of one launch.
            return cls(inputs, keeps, False, False)
        return None


def _leaves_of(node: Identified) -> Iterable[Identified]:
    for child in node.children or ():
        if child.children:
            yield from _leaves_of(child)
        else:
            yield child


def _keeps_rows(node: Identified, index: int, shape: Any) -> bool:
    """Whether `node`'s output innermost axis is a copy of its input
    `index`'s innermost axis at the same extent (`ElementCopy.keeps_rows`),
    read off its dim correspondence over its walked shape."""
    from ..axis_propagation import dim_map

    if shape is None or not shape.out or index >= len(shape.ins):
        return False
    handed = tuple(shape.ins[index] or ())
    if not handed:
        return False
    sources = dim_map(node.op, node, in_shapes=shape.ins)
    if not sources or len(sources) != len(shape.out):
        return False
    last = sources[-1]
    return (last.kind == "from"
            and (index, len(handed) - 1) in tuple(last.refs)
            and same_law(handed[-1], shape.out[-1]))


class _ReaderLaunches:
    """`member -> launch` for one reader in one iteration class, read off
    `Edges.runs`: the runs of the reader's inputs at those iterations, and
    for a node further up the reader's own layer the runs of the nodes
    between, at the iteration each was read at. A member no launch took a
    run of here has no launch: the reader reads its own tensor.

    `read_port(member, port)` records the exact `(member, origin_port)`
    pairs this reader actually read (`looked_up_ports`), so cross-class
    consistency checking (`_RunLaunches.check`) compares only the ports
    consumed by this reader — supporting multi-output launches natively
    without false positives from unread sibling ports."""

    def __init__(self, launches: Any, reader: int,
                 iterations: FrozenSet[Optional[int]]) -> None:
        self._launches = launches
        self._reader = reader
        self.looked_up: Dict[int, Any] = {}
        self.looked_up_ports: Dict[Tuple[int, str], Any] = {}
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

    def read_port(self, member: int, port: str = "") -> Any:
        """Resolve the launch for `member` and record that this reader
        consumed `origin_port` (`""` for the primary output)."""
        origin = "" if port in ("", "out", None) else port
        node = self.get(member)
        self.looked_up_ports[(member, origin)] = node
        return node

    def __contains__(self, member: object) -> bool:
        return isinstance(member, int) and self.get(member) is not None

    def __bool__(self) -> bool:
        return True


def _moves_what_it_is_handed(shape: Any) -> bool:
    if shape is None or not shape.out or len(shape.ins) != 1:
        return False
    return same_law(product(shape.ins[0]), product(shape.out))


def declared_output(node: Identified, program: Any = None,
                    launch_of: Optional[Mapping[int, Any]] = None,
                    port: str = "",
                    cached: Optional[Mapping[int, Any]] = None,
                    shapes: Any = None) -> Optional[Written]:
    """How a node writes its output where that is not the deployment's
    activation width, else None.

    Declared where the tensor is made: the op's registration
    (`OpSpec.output_dtype` — DSA's int32 top-k, the fp32
    indexer logits), a fused launch's plan (`output_dtype` — MiniMax-M3's
    fp32 block scores), and the cache: the leaf that writes a cached tensor
    (`cached`, `eval.cache.landed_by`) writes it in the tensor's own format,
    scales and unquantised tail included (`CachedTensor.written_width`), so
    its write and every same-step read of it are that size — the size the
    cache law bills the read of it at a later step. A component publishes
    its output leaf's tensor, a fused launch publishes, on a port its plan
    states nothing for, the tensor of the member it publishes there, an
    element copy — a view, a collective, an index gather, a join
    (`ElementCopy`) — writes what it reads (`_copied`), and an
    elementwise op (`PRESERVE` / `BROADCAST` shape kind) writes its
    operands' promoted type: the widest width among them, an operand at the
    activation width counting as that. sglang's in-place `div_` over QSA's
    fp32 logits (`qsa/mqa.py:322`) writes fp32, whichever side the constant
    is.

    `launch_of` maps a node a rewrite absorbed to the launch that writes its
    output now: a reader's edge still names the member, and the tensor on it
    is the launch's — on the port the launch publishes that member's output
    at, whose declared width (`FusedNode.output_dtype`) is the tensor's.
    `port` is the port of `node` itself asked for (`""` the primary).

    A quantised activation record — a grafted cast's output, or the port
    of a launch that took one in (`_written_formats`) — is its elements and
    the scales beside them, priced over the tensor on that port; `shapes`
    (the walk's shape layer) says what that tensor is (`_record_width`)."""
    from ..ops import OP_REGISTRY, ShapeKind

    def written(node: Identified, port: str = "", *,
                inside: bool = False) -> Optional[Written]:
        # `inside`: resolving a member of the launch already asked for. Its
        # own reads are of other members, never of the launch's ports.
        if not inside and launch_of is not None:
            launch = (launch_of.read_port(node.uid, port)
                      if isinstance(launch_of, _ReaderLaunches)
                      else launch_of.get(node.uid))
        else:
            launch = None
        if launch is not None:
            # A member that writes several tensors cannot have its port
            # keyed by the member alone; the launch answers per port
            # (`FusedNode.published_port`, identical for one output).
            published = launch.published_port(node.uid, port)
            if published is None:
                raise ValueError(
                    f"node {node.uid} is read outside the launch "
                    f"{launch.op!r} that absorbed it, which publishes no "
                    f"port for its {port or 'out'!r} output")
            port = published
            node = launch
        fmt = _written_formats(node, program).get(port or "")
        if fmt is not None:
            # A quantised activation record: a grafted cast declares the
            # whole format it writes (`SpecIRNode.output_format`), and a
            # launch that took one in writes it on the port it publishes
            # the cast at. Its elements AND the scales beside them, over the
            # tensor on that port — the size the pre-graft record of the
            # same launch bills (`_settle_conversions`), by the same law.
            return Written(_record_width(node, port, fmt, shapes), fmt.dtype,
                           format=fmt)
        declared = node.output_dtype or {}
        if port in declared:
            return Written(float(dtype_bytes(declared[port])),
                           declared[port])
        if isinstance(node, FusedNode):
            # The plan states nothing for this port: the tensor on it is
            # the member's that the launch publishes there, when that
            # member's own declaration says how it is written.
            want = port or ""
            for member_uid, origin, published in node.publishers():
                member = (program.by_uid(member_uid)
                          if program is not None else None)
                if (published or "") == want and member is not None:
                    found = written(member,
                                    "" if origin in ("", "out") else origin,
                                    inside=True)
                    if found is not None:
                        return found
        if port and declared:
            return None             # a named port the plan left undeclared
        if node.children and program is not None:
            # The port says WHICH of a component's outputs is read: resolving
            # it as the primary would name the wrong leaf (a hyper-connection
            # pre-mix publishes its reduced stream on `out` and its two mix
            # coefficients on `post` / `comb`, and they are different leaves).
            leaf, resolved = program.output_leaf(node, port or "out")
            return written(leaf, "" if resolved in ("", "out") else resolved,
                           inside=inside)
        if cached and not port and node.uid in cached:
            tensor = cached[node.uid]
            return Written(tensor.written_width, tensor.dtype, tensor)
        refs = tuple(node.inputs_obj or ())
        spec = OP_REGISTRY.get(node.op or "")
        if node.provenance == "comm" and len(refs) != 1:
            raise ValueError(
                f"communication node {node.uid} has no unique tensor "
                f"source")
        if spec is not None and spec.output_dtype is not None:
            return Written(float(dtype_bytes(spec.output_dtype)),
                           spec.output_dtype)
        copy = ElementCopy.of(node, shapes)
        if copy is not None or node.provenance == "comm":
            # An element copy writes what it reads (`ElementCopy`). A
            # reducing collective is no copy, but sums in the type it is
            # handed, which is the same answer for a plain dtype.
            inputs = (0,) if copy is None else copy.inputs
            return _copied(node, port, copy, [
                None if refs[i].src is None
                else written(refs[i].src, _port_of(refs[i]), inside=inside)
                for i in inputs], shapes)
        if (spec is not None
                and spec.shape_kind in (ShapeKind.PRESERVE, ShapeKind.BROADCAST)):
            return _promoted(written(ref.src, _port_of(ref), inside=inside)
                             for ref in refs if ref.src is not None)
        return None

    return written(node, port)


def _port_of(ref: Any) -> str:
    """The producer port an input ref reads, `""` for the primary."""
    return "" if ref.port in (None, "out") else ref.port


def _copied(node: Identified, port: str, copy: Optional[ElementCopy],
            parts: Sequence[Optional[Written]], shapes: Any
            ) -> Optional[Written]:
    """What an element copy writes: what it reads (`ElementCopy`).

    A quantised record is handed on as that format, its width read again
    over the copy's own output (`_record_width`), so a scale group the copy
    regroups is never inherited from its input's row. A record can only be
    handed on whole: every part in that one format, and its rows kept — a
    copy holding parts in different records, or regrouping a record's rows,
    holds no one record, and that is refused rather than priced at a width
    no tensor has. Plain parts written one way are written that way; parts
    written differently, or at the activation width, leave the copy at the
    activation width. A copy that is a new tensor (a gather, a join) is not
    the cached tensor it may read."""
    formats = {None if part is None else part.format for part in parts}
    if formats != {None}:
        fmt = next(f for f in formats if f is not None)
        if len(formats) != 1 or copy is None or not copy.keeps_rows:
            held = [None if part is None or part.format is None
                    else part.format.name for part in parts]
            raise ValueError(
                f"{node.display_path}: copies {held} "
                + ("without keeping their rows" if len(formats) == 1
                   else "held in different formats")
                + "; a quantised record is handed on only whole, every "
                "part in that format and its rows kept")
        return Written(_record_width(node, port, fmt, shapes), fmt.dtype,
                       format=fmt)
    first = parts[0] if parts else None
    if first is None or not all(
            part is not None and same_law(part.width, first.width)
            and part.dtype == first.dtype for part in parts[1:]):
        return None
    if copy is not None and not copy.same_tensor:
        return replace(first, cached=None)
    return first


def _promoted(operands: Iterable[Optional[Written]]) -> Optional[Written]:
    """Torch's type promotion over an elementwise op's operands: the widest
    of the declared ones, None (the activation width) where none is."""
    return max((w for w in operands if w is not None),
               key=lambda w: w.width, default=None)


@dataclass(frozen=True)
class _Fanout:
    """A stride-0 repetition, with the axis identity it repeats.

    `total` is the element ratio a consumer saw before frames changed.  The
    consumer that finally reads the repeated tensor may not be in that frame:
    Ulysses repartitions a head broadcast's sequence and heads, so the rank
    which held every output head now holds a slice of them.  `head` and
    `head_names` retain the one structural fact needed there — that THIS part
    of the ratio repeated a `head_count` axis.  A repetition along any other
    axis keeps the element ratio; in particular, a tensor with an unchanged
    head axis that is broadcast over keys is not clamped by its heads.

    `headless_store` is the other structural fact, and a ratio cannot carry
    it: whether the tensor the view expanded declares NO head axis at all
    (absorbed MLA's single latent, shown to every query head) as against one
    whose heads the view repeats a group at a time (GQA's KV heads).  At one
    head per rank the two are the same number — the ratio is 1 either way —
    and a reader rebuilding the stored shape owes them opposite answers, so
    the fact is kept here instead of inferred back out of an extent.
    """

    total: Extent = 1
    head: Extent = 1
    head_names: FrozenSet[str] = frozenset()
    headless_store: bool = False

    @staticmethod
    def of(total: Extent = 1, head: Extent = 1,
           head_names: FrozenSet[str] = frozenset(),
           headless_store: bool = False) -> "_Fanout":
        if not head_names:
            head = 1
        return _Fanout(total=total, head=head, head_names=head_names,
                       headless_store=headless_store)

    def __mul__(self, other: "_Fanout") -> "_Fanout":
        names = self.head_names | other.head_names
        head = self.head * other.head
        return _Fanout(total=self.total * other.total, head=head,
                       head_names=names if head != 1 else frozenset(),
                       headless_store=(self.headless_store
                                       or other.headless_store))

    def in_frame(self, dims: Optional[Iterable[Extent]]) -> Extent:
        """The repetition in the consumer's operand frame.

        Head repetition is capped by the matching head axes that consumer
        holds: a rank holding `h_C` heads reads at least one stored head, so
        it sees at most `min(r, h_C)` copies.  Repetition on another axis,
        including an elementwise broadcast over keys, keeps its full ratio.
        """
        heads = _head_extent(dims, self.head_names)
        if heads is None:
            return self.total
        return ratio(self.total, self.head, empty=1) * minimum(
            self.head, heads)


def _head_axes(dims: Optional[Iterable[Extent]]
               ) -> Tuple[Tuple[Extent, FrozenSet[str]], ...]:
    """The axes a tensor declares as head counts, with their identities."""
    out = []
    for axis in dims or ():
        names = names_of(axis)
        if names and all((dim_symbol(name) or _NotHead).kind == "head_count"
                         for name in names):
            out.append((axis, names))
    return tuple(out)


class _NotHead:
    kind = ""


def _carries_heads(dims: Optional[Iterable[Extent]]) -> bool:
    """Whether a tensor holds its heads at all, in any form.

    Wider than `_head_axes`, which asks for an axis that IS a head count: a
    packed `n_heads*d_head` carries its heads too, and a view that splits
    that axis apart is handing on a tensor whose heads are stored.
    """
    return any(any((dim_symbol(name) or _NotHead).kind == "head_count"
                   for name in names_of(axis))
               for axis in dims or ())


def _head_extent(dims: Optional[Iterable[Extent]],
                 wanted: FrozenSet[str]) -> Optional[Extent]:
    """The product of head-count axes matching `wanted`; None when unknown.

    The match is asked of each axis's own identity (`names_of`) rather than
    of the copy `_head_axes` carries beside it: which axis this is, is a
    question about identity and never about magnitude, and the extent is
    where that answer lives.
    """
    axes = [axis for axis, _names in _head_axes(dims)
            if names_of(axis) & wanted]
    return product(axes) if axes else None


def _own_fanout(own: Any, inner: Any) -> _Fanout:
    """One view's repetition, decomposed by axis identity.

    The element ratio is still the total.  The head share is read from the
    axes the registry itself calls `head_count`, not from their names or this
    op's name, so a broadcast over another axis that merely coexists with a
    head axis is not mistaken for a head fan-out.

    A view that gives a head axis to a tensor which does not carry its heads
    at all repeats a whole store rather than a group of its heads:
    `headless_store`, which the extents stop telling apart once the view
    holds a single head.  Carrying them is asked of the store's axis
    identities and not of its rank (`_carries_heads`), because a view that
    merely splits a packed `n_heads*d_head` apart also hands on a rank-3
    tensor with no head AXIS, and its heads are stored.
    """
    if own is None or inner is None:
        return _Fanout()
    total = ratio(_elements(own.out), _elements(inner.out), empty=1)
    outer = _head_axes(own.out)
    inner_axes = _head_axes(inner.out)
    if not outer:
        return _Fanout(total=total)
    head = ratio(product(axis for axis, _names in outer),
                 product(axis for axis, _names in inner_axes), empty=1)
    names = frozenset().union(*(names for _axis, names in outer))
    return _Fanout.of(total, head, names,
                      headless_store=not _carries_heads(inner.out))


def _fanout(node: Optional[Identified], shapes: Mapping[int, Any],
            seen: Optional[frozenset] = None, *, edges: Edges) -> Extent:
    """How many times a producer's bytes are repeated in the view a consumer
    sees, following the chain back.

    A `head_broadcast` is a compile-time stride-0 expansion: the consumer's
    shape carries `[B, n_heads, s_kv, d_kv_lora+d_qk_rope]` but the kernel
    loads the latent once and fans `n_heads` out in registers. Counting the
    post-broadcast shape is how absorbed MLA came out reading `n_heads` times the bytes it really does — and absorbed
    MLA is the form every system uses at decode, so the model said the wrong one
    was cheaper.

    Four rules govern that normalization:
    function is the single declared source for them:

      * a view-only COMPONENT contributes its own fan-out, times whatever its
        input already had. The wrapper is where a repetition is visible as a
        ratio: `head_broadcast` comes out `n_heads`, its two siblings come out
        1, and none of the three is named here;
      * a view PRIMITIVE that declares `repeats_input` (`broadcast`, a
        stride-0 `.expand()`) contributes its ratio the same way. The ratio
        alone cannot say it is a fan-out — over a `slice` it is a narrowing,
        the clip rule's business below, and over a `kv_cache_view` it is the
        cache span, the cache law's — so the declaration does. DeepSeek-V4's
        indexer broadcasts its [B, S, H] head weights to the score's
        [B, H, S, T] for the `mul`; the fused MQA-logits kernel, like the
        unfused multiply, reads the H weights per token once, not T times;
      * a JOIN (`op_names.is_join_name`: every op laying tensors end to end
        along one axis, `concat` and `kv_stream_concat` alike) takes the
        MINIMUM across branches. Such an op declares `is_view_op=False`
        because "torch.cat always allocates", and yet the walker recurses
        through it: when EVERY branch is a broadcast the kernel does not
        concatenate at all, and when only some are — prefill MLA
        concatenates a real head-split with a broadcast rope — nothing may be
        dropped. Minimum is the fan-out reading of that intersection;
      * a declared view op passes through.

    This compatibility face answers in the producer's own frame.  The edge
    price asks `_fanout_factor(...).in_frame(consumer)` instead, because a
    context-parallel interior can repartition the frame between them.

    A ref naming a tensor rather than a node is followed to the producer the
    walk bound to it (`cache.Edges`), like any other edge.
    """
    return _fanout_factor(node, shapes, seen, edges=edges).total


def _fanout_factor(node: Optional[Identified], shapes: Mapping[int, Any],
                   seen: Optional[frozenset] = None, *,
                   edges: Edges) -> _Fanout:
    """`_fanout`, with the repeated axis retained for the reader's frame."""
    if node is None:
        return _Fanout()
    seen = (seen or frozenset())
    if node.uid in seen:
        return _Fanout()
    seen = seen | {node.uid}
    op = node.op or ""
    refs = tuple(node.inputs_obj or ())
    sources = [edges.source(node, index) for index in range(len(refs))]

    def _of(src: Optional[Identified]) -> _Fanout:
        return (_fanout_factor(src, shapes, seen, edges=edges)
                if src is not None else _Fanout())

    if is_join_name(op):
        if not sources or any(s is None for s in sources):
            return _Fanout()
        factors = [_of(s) for s in sources]
        # The least total over EVERY branch, so the accumulator is the extent
        # a branch's total is, from the first branch's total on — as the head
        # fold below is written.  Seeded with the `_Fanout` instead, the
        # accumulator was one type on the first round and another on the
        # rest: a two-way join folds once and never reads the difference, a
        # three-way one asks an extent for `.total` and has no answer.
        total = functools.reduce(
            lambda least, factor: where(sp.Lt, (factor.total, least),
                                        factor.total, least),
            factors[1:], factors[0].total)
        # Only a head repetition common to every branch may be clamped.  A
        # concat of a real branch with a broadcast one has minimum total one
        # and no repeated bytes to normalize; a mixed-axis minimum has no
        # sound componentwise reading, so it remains scalar.
        common = all(factor.head_names and factor.head_names ==
                     factors[0].head_names for factor in factors)
        if common:
            head = functools.reduce(
                lambda least, factor: minimum(least, factor.head),
                factors[1:], factors[0].head)
            return _Fanout.of(
                total, head, factors[0].head_names,
                # The join is one headless store only where every branch
                # is: concatenating a real head-split with a broadcast
                # leaves a tensor whose heads are stored.
                headless_store=all(factor.headless_store
                                   for factor in factors))
        return _Fanout(total=total)

    from ..op_names import view_only_components
    if op in view_only_components():
        own = shapes.get(node.uid)
        inner = shapes.get(sources[0].uid) if sources and sources[0] else None
        factor = _own_fanout(own, inner)
        return factor * _of(sources[0] if sources else None)

    if _is_view(node):
        factor = _Fanout()
        if repeats_input(op):
            own = shapes.get(node.uid)
            inner = shapes.get(sources[0].uid) if sources and sources[0] else None
            if own is not None and inner is not None:
                factor = _own_fanout(own, inner)
        return factor * _of(sources[0] if sources else None)
    return _Fanout()


def _always(*_operands: Any) -> Any:
    return sp.true


def _is_one(count: Any) -> Any:
    return sp.Eq(count, 1)


def _repeats_nothing(factor: Any) -> Any:
    """A fan-out that divides nothing: one copy per row, or no rows."""
    return sp.Or(sp.Eq(factor, 0), sp.Eq(factor, 1))


def _elements(dims: Optional[Iterable[Extent]]) -> Extent:
    """One implementation, in `values`. Kept as a name here because the call
    sites read better with it, and deleted the day they stop needing one."""
    return product(dims)


def _wider(a: Extent, b: Extent) -> Extent:
    """The larger of two spans on one stream.

    A formula (`where`), not a comparison this function takes itself: at a
    point, whichever span is wider there, with its own identity; over the
    points, the cases. What this once did was catch the `TypeError` of an
    undecidable `b > a` and keep `a` — the same shape of silent pick that
    priced a decode step's KV read at zero, on the same cache-read path:
    two incomparable symbolic spans billed the first and disagreed with the
    numeric walk at every point where the second was wider."""
    return where(sp.Lt, (a, b), b, a)


@dataclass(frozen=True)
class _ContextPart:
    """One sequence branch's share of one actual reader edge."""

    branch: ContextBranch
    #: The input elements belonging to this branch, after fan-out division.
    elements: Extent
    #: The authoritative rows this branch contributes to the reader's span.
    rows: Extent


@dataclass(frozen=True)
class _ContextSplit:
    """A positional context coverage resolved against one reader edge."""

    parts: Tuple[_ContextPart, ...]

    @property
    def seeds(self) -> FrozenSet[int]:
        return frozenset(
            seed for part in self.parts for seed in part.branch.seeds)


def _split_context(elements: Extent, coverage: ContextCoverage,
                   ) -> Optional[_ContextSplit]:
    """Split a reader's actual elements by declared sequence-branch rows.

    A disjoint cache/live union takes this path because its branch row counts
    add and its live share cannot be guessed or allowed to fall back to a
    whole cache law. A feature row takes it as well, whether cached, live, or
    mixed: the edge must expose one record per part rather than collapse the
    row to one dtype-wide tensor. Ordinary all-cache positional unions keep
    the whole-edge rule, with each seed read at its own law.
    """
    feature_row = any(
        len(branch.parts) > 1 for branch in coverage.branches)
    if not coverage.mixed and not feature_row:
        return None
    if any(branch.rows is None for branch in coverage.branches):
        raise ValueError(
            "a mixed positional context stream has a branch whose "
            "authoritative rows are unstated")
    total = sum(branch.rows for branch in coverage.branches)
    parts = tuple(
        _ContextPart(
            branch=branch,
            elements=ratio(elements * branch.rows, total, empty=0),
            rows=branch.rows)
        for branch in coverage.branches)
    return _ContextSplit(parts=parts)


def _branch_fresh_rows(branch: ContextBranch, program: Any, shapes: Any,
                       frame_divisor: Any) -> Optional[Extent]:
    """The fresh rows one positional branch's feature parts agree on.

    A composite row has no scalar producer: its parts may come from different
    launches. Co-positionality is the structural law that makes them one row,
    so the branch asks every part's producer and refuses rather than silently
    adopting the first producer's row count.
    """
    fresh: Optional[Extent] = None
    where: Optional[str] = None
    for part in branch.parts:
        if part.producer is None:
            return None
        producer = program.by_uid(part.producer)
        rows = cache.producer_fresh_rows(producer, shapes, part.port or "out")
        if rows is None:
            return None
        rows = rows / exact(frame_divisor)
        if fresh is None:
            fresh, where = rows, producer.display_path
        elif not same_law(fresh, rows):
            raise ValueError(
                f"co-positional feature parts declare different fresh rows: "
                f"{where!r} has {fresh!r}, {producer.display_path!r} has "
                f"{rows!r}")
    return fresh


def _part_written(part: cache.KVPartLineage, program: Any,
                  launch_of: Optional[Mapping[int, Any]],
                  cached: Optional[Mapping[int, Any]], shapes: Any,
                  ) -> Optional[Written]:
    """One feature part's width and format.

    A cached part carries its exact ``CachedTensor`` record. A live part is
    resolved from the producer port it came from; when no declaration exists,
    the structural format's plain element width is the only remaining fact.
    """
    source = part.source
    if isinstance(source, cache.CachedTensor):
        return Written(source.written_width, source.dtype, source)
    node = (program.by_uid(part.producer)
            if part.producer is not None else None)
    if node is not None:
        written = declared_output(
            node, program, launch_of, port=part.port or "",
            cached=cached, shapes=shapes)
        if written is not None:
            return written
    fmt = part.spec.format
    if fmt is None:
        return None
    return Written(fmt.bytes_per_element(part.spec.inner), fmt.dtype)


def _feature_part_shares(branch_elements: Extent,
                         branch: ContextBranch) -> Tuple[Extent, ...]:
    """One positional branch's elements split over its feature parts.

    The split is proportional to each part's declared element count. Position
    ownership is shared; feature ownership is not.
    """
    specs = tuple(part.spec.elements or 0 for part in branch.parts)
    total = sum(specs)
    if same_law(total, 0):
        if len(specs) == 1:
            return (branch_elements,)
        if same_law(branch_elements, 0):
            return tuple(0 for _part in specs)
        raise ValueError(
            "a composite KV row has no per-part element counts to split "
            f"{branch_elements!r} by")
    return tuple(
        ratio(branch_elements * elements, total, empty=0)
        for elements in specs)


def _feature_part_reads(
        branch: ContextBranch, element_shares: Tuple[Extent, ...],
        program: Any,
        launch_of: Optional[Mapping[int, Any]],
        cached: Optional[Mapping[int, Any]], shapes: Any,
        ) -> Tuple[Tuple["_EdgePartRead", ...], Extent]:
    """Price one positional branch's feature parts.

    The caller supplies each part's element share so a mixed branch can clip
    cached parts to their fresh rows while leaving live parts on the
    activation path. Bytes are summed per part; the returned scalar width is
    only a derived compatibility value.
    """
    records: List[_EdgePartRead] = []
    bytes_read: Extent = 0
    for part, elements in zip(branch.parts, element_shares, strict=True):
        written = _part_written(part, program, launch_of, cached, shapes)
        if written is None:
            raise ValueError(
                f"feature part {part.part_index} of branch "
                f"{branch.rows!r} has no width declaration")
        records.append(_EdgePartRead(
            lineage=part,
            elements=elements,
            width=written.width,
            dtype=written.dtype,
            format=(written.format if written.format is not None
                    else part.spec.format)))
        bytes_read = bytes_read + elements * written.width
    return tuple(records), bytes_read


def _cache_view_frame_divisor(source: Optional[Identified],
                              divisors: Mapping[int, Extent], *,
                              cached_uids: FrozenSet[int],
                              edges: Edges) -> Extent:
    """The landed/view frame divisor on one edge's view-only chain, or one.

    The search stops at the first op that materialises a tensor, or at a
    cached node, which lands its own tensor (`cache.materialized`, the same
    landing `fresh` reads).  Thus an
    edge downstream of a projection cannot borrow a cache view behind that
    projection, while a broadcast re-indexing a view can.  No seed-to-view
    provenance is consulted and no branches are joined here.
    """
    seen: set = set()
    while source is not None and source.uid not in seen:
        seen.add(source.uid)
        if source.uid in cached_uids:
            return 1
        if source.uid in divisors:
            return divisors[source.uid]
        if not _is_view(source):
            return 1
        source = edges.source(source, 0) if source.inputs_obj else None
    return 1


def _net_of_fanout(elements: Extent, factor: Extent) -> Extent:
    """`elements` with the copies a fan-out of `factor` made taken back out
    (exactly: the span contains them); a unit or empty fan-out divides
    nothing."""
    return where(_repeats_nothing, (factor,), elements,
                 exact_div(elements,
                           where(_repeats_nothing, (factor,), 1, factor)))


def _spans_in_whole_frame(uid: int, index: int, src: Identified,
                          landed: Identified, whole: Mapping[int, Any], *,
                          edges: Edges) -> Tuple[Extent, Extent]:
    """`(fresh, span)` of one cache-pedigree edge in the unsplit frame: the
    rows the landed tensor made this step and the rows the reader spans
    through this edge, each net of the fan-out its chain introduced."""
    reader, made = whole.get(uid), whole.get(landed.uid)
    if reader is None or made is None or made.out is None \
            or index >= len(reader.ins):
        raise ValueError(
            f"uid {uid} reads cache-resident uid {landed.uid}, and the "
            f"unsplit frame has no shape for the pair; whether it reads the "
            f"cache has no frame to be asked in")
    dims = reader.ins[index]
    span = _net_of_fanout(
        _elements(dims),
        _fanout_factor(src, whole, edges=edges).in_frame(dims))
    fresh = _net_of_fanout(_elements(made.out),
                           _fanout(landed, whole, edges=edges))
    return fresh, span


def _activation_reads(node: Identified, uid: int, shape, *, in_override,
                      precision, program, edges: Edges, shapes, cached_uids,
                      context_srcs, cache_laws: Mapping[int, Extent],
                      gathered: Optional[Mapping[int, Extent]] = None,
                      launch_of: Optional[Mapping[int, Any]] = None,
                      cache_view_frame_divisor: Mapping[int, Extent] = {},
                      whole_shapes: Mapping[int, Any],
                      writers: Optional[Mapping[int, Any]] = None,
                      ) -> Tuple[Extent, Dict[int, Extent],
                                 List["_EdgeRead"]]:
    """Activation read bytes + the caches this node reads.

    Returns (reads, seeds_read, edge_reads): the dense-edge price, per seed
    whether (1) or not (0) this node reads that cached tensor at the point,
    to be priced at the cache's law after the walk, and what each input
    edge contributed —
    its producer, the elements read and the width they were priced at — so a
    framework's fused quantise can reprice the one edge it changed.

    `gathered` is given when this node is an attention kernel that gathers
    its selection (`_gathers`): the selected rows of every cache it reaches
    that states one (`CachedTensor.gathered_bytes`) are read out of the
    cache query by query, so the edge is the cache's even where it spans no
    more than this step wrote — a fresh prefill's rows land in the cache and
    are gathered back from it, each once per query that selects it."""
    # Each input divided by the fan-out its producer chain introduced (a
    # broadcast repeats bytes the kernel reads once), priced at the WIDTH
    # THE EDGE CARRIES: the producer's role, or the deployment default
    # when there is no producer. A tensor's width is decided where it is
    # made; a reader prices what arrives, not what it would have
    # preferred. `qk_score` reads the int32 mask `dsa_topk_mask`
    # emitted at int32, whatever the deployment's activation dtype is.
    # Second gate. `derive` already bills an identity source nothing, and
    # `Evaluator._inputs` hands one no input, but a price is not the
    # place to discover that an edge should not exist.
    if is_identity_source(node.op):
        return 0, {}, []
    refs = tuple(node.inputs_obj or ())
    reads: Extent = 0
    # The seeds this node reads, and whether it reads each at the point.
    # Unioned over its edges rather than summed per edge: a fused attention
    # takes K and V by two refs and a separate one by a third, and the cache
    # each of them reaches is read once by the kernel however many refs
    # point into it — so the flag is the MAX over its edges, not their sum.
    seeds_read: Dict[int, Extent] = {}
    edge_reads: List[_EdgeRead] = []
    picked_from = gather_source(node.op or "")
    for index, dims in enumerate(shape.ins):
        # What the launch reads of this input: the tensor it is handed, less
        # any region it only passed a view over (`Shape.read_elements`).
        elements = shape.read_elements(index)
        # Whether that is still the whole of this input, which decides
        # whether a display may print the input's shape for this term
        # (`_EdgeRead.spanned`): a boundary that passed a region through
        # prices the region, and the shape would state a charge the row
        # does not make. Asked before the fan-out divides the count, so it
        # is a question about the tensor and not about the repetition.
        moves_whole = same_law(elements, _elements(dims))
        # A ref naming an inner stream reads a producer its layers' `reads_from`
        # name. Each layer's kernel reads one of them, and they keep one
        # cache law (`_one_cache_law`), so the first prices the read: the law
        # is charged once per kernel call, not once per producer.
        src = None
        # The port the read lands on: the ref's own, or — for a ref that
        # names a tensor rather than a node — the port the walk's writer
        # publishes it on, which a launch that absorbed the writer may
        # rename (`cache.Edges.reads`: a fused add+norm's `residual_out`).
        read_port = refs[index].port if index < len(refs) else ""
        if index < len(refs):
            found = edges.sources(node, index)
            if len(found) > 1:
                _one_cache_law(node, found, cached_uids, context_srcs,
                               cache_laws, edges)
            src = found[0] if found else None
            if src is not None and refs[index].src is None:
                read_port = edges.port_read(node, index, src)
        # A weight arriving on an edge is a WEIGHT read, priced at the
        # width it is stored in, and `_weight_traffic` has already billed
        # it to this node. Pricing it here as well counted the same tensor
        # twice under two names and at two widths — DeepSeek-V4's F32
        # hyper-connection matrix showed up as 458752 weight bytes on the
        # parameter node and 229376 activation bytes here, because an
        # activation edge is priced at the activation dtype.
        if src is not None and is_identity_source(src.op):
            continue
        # An edge out of a CONTEXT SOURCE reads cache-resident data.
        # Its act price is what the source materialised THIS step (a
        # decode K/V leaf emits one token); the attended-`s_kv` bulk the
        # reader's shape spans belongs to the cache law alone —
        # `kv_reads` bills it under each tensor's own growth rule
        # (windowed, latent, constant-state), which a dense edge price
        # cannot even express (a 4K window at 128K context is 32x).
        # Pricing the edge at its span counted those bytes twice. The
        # swap is all-or-nothing per edge and there is no phase case in
        # it: in a fresh prefill the two lengths coincide, so nothing is
        # clipped and nothing is owed. Edges with no cache pedigree keep
        # their span: a mismatch against the producer there is a modeling
        # error and must stay visible, not be quietly clipped.
        repetition = _fanout_factor(src, shapes.values, edges=edges)
        headless_store = repetition.headless_store
        factor = repetition.in_frame(dims)
        # A unit fan-out divides nothing, and an empty producer repeats
        # nothing.
        divided_by = where(_repeats_nothing, (factor,), 1, factor)
        # The span CONTAINS the fan-out's copies, so taking them back out
        # divides exactly (`exact_div`, which raises if a fan-out ever
        # appears that is not a factor of the span it made). A bare `/`
        # answered this differently per phase: a prefill span is a law in
        # `s_input` and sympy kept it exact, a decode span is a count and
        # `int / int` is a float.
        elements = where(_repeats_nothing, (factor,), elements,
                         exact_div(elements, divided_by))
        # Main's exact division (a fan-out that is not a factor of the span
        # it made is a bug, not a float) with this branch's answer to WHAT
        # the launch spans: a kernel that writes a new buffer crosses the
        # whole of it, while one that rotates lanes in place crosses the
        # lanes (`moves_whole`, from the plan's output contract).
        spanned: Any = moves_whole
        landed = _materialized(src, cached_uids, edges=edges)
        covered = _covered_source(src, context_srcs, edges)
        if covered is None and landed is not None \
                and landed.uid in context_srcs:
            covered = landed
        # A feature row enters the part-aware settlement even when every part
        # is live: it is still not one dtype-wide tensor. A pure scalar live
        # context (`step_kv`) has no parts and stays on the normal activation
        # path rather than entering cache replacement.
        feature_coverage = any(
            len(branch.parts) > 1
            for branch in context_srcs[covered.uid].branches
        ) if covered is not None else False
        if covered is not None and (
                context_srcs[covered.uid].seeds or feature_coverage):
            coverage = context_srcs[covered.uid]
            split = _split_context(elements, coverage)
            frame_divisor = _cache_view_frame_divisor(
                src, cache_view_frame_divisor,
                cached_uids=cached_uids, edges=edges)
            needs_fresh_rows = split is not None and (
                coverage.mixed
                or any(part.branch.seeds for part in split.parts))
            if split is not None and (needs_fresh_rows is False or all(
                    _branch_fresh_rows(part.branch, program, shapes,
                                       frame_divisor) is not None
                    for part in split.parts)):
                # A mixed or feature-row context is settled branch by branch
                # and part by part. A live branch has no seed and stays
                # activation for the rows its `KVLength` declares. A cache
                # branch at a
                # true consumer is replaced by the cache law. At a join inside
                # the coverage it keeps this step's fresh producer rows, so a
                # mixed union bills its cache suffix once as an activation and
                # once — downstream — as persistent-cache rows.
                branch_records: List[_EdgeBranchRead] = []
                taken: Extent = 0
                feature_records: List[_EdgePartRead] = []
                feature_bytes: Extent = 0
                # Both flags below are Python truths, not magnitudes, and
                # the magnitude question in this block is `where`'s: whether
                # a branch's fresh rows fall short of the rows it carries is
                # asked of the values as the cases they are (`more`), and
                # these two only choose WHICH condition to ask of them.
                # `gathering` is a membership in the gathered mapping's KEYS
                # beside an `is not None`; `reads_cache_branch` is the
                # emptiness of a branch's `seeds`, declared `FrozenSet[int]`.
                # So no expression reaches either truth test, and
                # `tests/meta/test_symbolic_decisions.py` holds that
                # exemption with the same reason.
                gathering = gathered is not None and any(
                    seed in gathered for seed in split.seeds)
                for part in split.parts:
                    fresh_rows = (_branch_fresh_rows(
                        part.branch, program, shapes, frame_divisor)
                        if needs_fresh_rows is True else None)
                    reads_cache_branch = bool(part.branch.seeds)
                    cache_reads = (_always if gathering and reads_cache_branch
                                   else sp.Lt)
                    more = (fresh_rows, part.rows)
                    shares = _feature_part_shares(
                        part.elements, part.branch)
                    settled_shares: List[Extent] = []
                    for lineage, share in zip(
                            part.branch.parts, shares, strict=True):
                        if lineage.seed is None:
                            # A live part's declared rows are the law; the
                            # reader always spans the rows that arrived.
                            settled_shares.append(share)
                            continue
                        fresh_elements = ratio(
                            share * fresh_rows, part.rows, empty=0)
                        settled_shares.append(where(
                            cache_reads, more,
                            fresh_elements if uid in context_srcs else 0,
                            share))
                        if uid not in context_srcs:
                            seeds_read[lineage.seed] = _wider(
                                seeds_read.get(lineage.seed, 0),
                                where(cache_reads, more, 1, 0))
                    branch_elements = sum(settled_shares)
                    branch_feature_records: Tuple[_EdgePartRead, ...] = ()
                    if len(part.branch.parts) > 1:
                        branch_feature_records, branch_part_bytes = (
                            _feature_part_reads(
                                part.branch, tuple(settled_shares), program,
                                launch_of, writers, shapes))
                        feature_records.extend(branch_feature_records)
                        feature_bytes = feature_bytes + branch_part_bytes
                    branch_records.append(
                        _EdgeBranchRead(
                            producer=part.branch.producer,
                            seeds=part.branch.seeds,
                            rows=part.rows,
                            law_node=part.branch.law_node,
                            elements=branch_elements,
                            spanned=same_law(branch_elements, part.elements),
                            gathered=(gathered is not None
                                      and any(lineage.seed is None
                                              for lineage in part.branch.parts)),
                            parts=branch_feature_records))
                    taken = taken + branch_elements
                branch = in_override
                if branch is None and src is not None:
                    branch = declared_output(
                        src, program, launch_of, cache.main_port(read_port),
                        cached=writers, shapes=shapes)
                if branch is None:
                    port = read_port
                    branch = Written(
                        produced_width(src, port, precision, program),
                        produced_dtype(src, port, precision, program))
                if feature_records:
                    branch_width = (ratio(feature_bytes, taken, empty=0)
                                    if not same_law(taken, 0) else 0)
                    reads = reads + feature_bytes
                else:
                    branch_width = branch.width
                    reads = reads + taken * branch_width
                edge_reads.append(_EdgeRead(
                    producer=None if src is None else src.uid,
                    port=(refs[index].port if index < len(refs) else ""),
                    elements=taken, width=branch_width,
                    # A composite row has no one element dtype. The scalar
                    # width below is a derived compatibility value only; the
                    # authoritative public record is `parts`.
                    dtype=None if feature_records else branch.dtype,
                    inner=(dims[-1] if dims else None),
                    index=index, fanout=divided_by,
                    headless_store=headless_store,
                    spanned=all(record.spanned
                                for record in branch_records),
                    branches=tuple(branch_records),
                    parts=tuple(feature_records)))
                continue
            if split is not None:
                # The complement of the branch-by-branch settlement above:
                # a mixed union with a producer whose fresh rows are unknown.
                raise ValueError(
                    "a mixed positional context stream has a branch producer "
                    "whose fresh sequence rows are unstated")
            # The reader SPANS more than the source materialised: what
            # it is reading is the cache, not this step's output, and
            # the cache is priced by its own law. So the law REPLACES
            # this edge's price rather than topping it up — the fresh
            # row was written to the cache and comes back as part of
            # the same `s_kv` positions, and charging it here as well
            # would count it twice. A decode reader spans the whole
            # context, so this binds; a prefill that attends exactly
            # what it just wrote spans no more than it produced, so it
            # does not, and the edge keeps its span. Both are single
            # counts of the same bytes under different names, which is
            # why the rule needs no phase case.
            #
            # `fresh` is net of the repetition the chain introduced — a
            # concat of two head-broadcasts lands `n_heads` stride-0 copies of
            # one fresh row — so the comparison is between tensors, not
            # between fan-outs. Outside the pedigree a span/production
            # mismatch is a modeling error and stays loud.
            produced = shapes.values.get(landed.uid)
            if produced is not None and produced.out is not None:
                fresh = _elements(produced.out)
                own = _fanout(landed, shapes.values, edges=edges)
                fresh = where(_repeats_nothing, (own,), fresh,
                              exact_div(fresh, where(_repeats_nothing,
                                                     (own,), 1, own)))
                # A whole-cache view can hand one reader only its resident
                # positions even though the producer landed a different
                # frame — local before Ulysses' gather, whole after it.  Put
                # `fresh` in that reader's frame by the landed/view ratio on
                # this edge; `elements` is already there.  This is the same
                # comparison and the same operands, not a second cache rule,
                # and one edge never inherits another edge's view.
                fresh = fresh / exact(_cache_view_frame_divisor(
                    src, cache_view_frame_divisor,
                    cached_uids=cached_uids, edges=edges))
                # Whether this reader spans more than its producer made
                # this step decides whether the step is billed a cache read,
                # and a decode step's cache read is most of what it moves.
                # It differs between points — a prefill attends what it
                # wrote, a decode step the whole context — so it is written
                # as the cases (`where`), never chosen here. No fresh row at
                # all still binds: a pooling cache whose step completes no
                # window (DeepSeek-V4.1's ratio-2 compressor at decode) emits
                # nothing, and its reader, spanning the pooled rows, is
                # reading the cache. A kernel that gathers its selection
                # reads the cache at every point.
                # `gathering` is a membership in the gathered mapping's KEYS
                # beside an `is not None` — a Python truth, and not one of
                # the magnitudes `where` is about to be asked about.
                gathering = gathered is not None and any(
                    seed in gathered
                    for seed in context_srcs[landed.uid].seeds)
                # Asked in the UNSPLIT frame (`whole_shapes`): whether the
                # step reads the cache is a fact of the workload, not of how
                # a deployment cuts it. Per rank, the reader and the tensor
                # that landed can be cut differently — a prefill
                # context-parallel rank lands its own slice of the sequence
                # and its reader takes every rank's K, gathered by a
                # collective the pre-communication program does not hold —
                # and comparing those two frames read a fresh prefill as a
                # cache read before the collective was grafted and not after
                # it. The magnitudes (`fresh`, `elements`) stay this frame's.
                spans_more = _spans_in_whole_frame(
                    uid, index, src, landed,
                    whole_shapes, edges=edges)
                reads_it = _always if gathering else sp.Lt
                if uid in context_srcs:
                    # A node INSIDE the pedigree is not the consumer but a
                    # link in the chain: a concat re-indexes what it was
                    # handed, so it is charged the fresh rows where the
                    # cache is read, and the law goes to whoever reads the
                    # concat. Billing every hop would charge one cache once
                    # per hop.
                    taken = where(reads_it, spans_more, fresh, elements)
                else:
                    # Whether this edge reads the cache at all, per seed it
                    # reaches. HOW MUCH it reads is the seed's law, priced
                    # in `_settle_cache_reads`, and not this span: the span
                    # is in the reader's frame, and under a context split a
                    # reader that gathers K/V is in a different frame from
                    # the producer that cut the sequence, so comparing spans
                    # across readers compared two cuts. Which part of a row a
                    # reader takes is which seeds it reaches: a concat's
                    # branches are separate seeds, so absorbed MLA's score
                    # reaches the 512-wide latent and the 64-wide positional
                    # half, and its apply the latent alone.
                    for seed in context_srcs[landed.uid].seeds:
                        seeds_read[seed] = _wider(
                            seeds_read.get(seed, 0),
                            where(reads_it, spans_more, 1, 0))
                    taken = where(reads_it, spans_more, 0, elements)
                # Where the law takes the span over the term prints the
                # elements; where it does not, whatever the boundary
                # already said about this input stands.
                spanned = where(reads_it, spans_more, False, spanned)
                elements = taken
        if index == picked_from:
            # An index gather reads what it picks of this input: one of its
            # elements per element written, and no element it does not pick
            # (`OpSpec.gather_source`). The rows of a dispatch a rank's own
            # experts receive, not the step's whole token stream.
            written = shape.written_elements()
            spanned = where(sp.Lt, (written, elements), False, spanned)
            elements = minimum(elements, written)
        elif node.op == DISPATCH_OP and index == 1 and shape.out:
            # Its routing operand is the INDICES the gather follows, one per
            # routed row — not the router's dense candidate scores. The graph
            # hands this node the wide score tensor it came from; the launch
            # reads only the selected row numbers it expands into the output.
            rows = exact_div(shape.written_elements(), shape.out[-1])
            spanned = where(sp.Lt, (rows, elements), False, spanned)
            elements = minimum(elements, rows)
        carried = in_override
        port = read_port
        if carried is None and src is not None:
            carried = declared_output(src, program, launch_of,
                                      cache.main_port(port),
                                      cached=writers, shapes=shapes)
        if carried is None:
            carried = Written(produced_width(src, port, precision, program),
                              produced_dtype(src, port, precision, program))
        width = carried.width
        reads = reads + elements * width
        # One record per edge, in input order: the first is the operand a
        # matmul's own format applies to (as every other reading of "the
        # input" here does — `shape.ins[0]`, the access row's
        # `act_in_elems`), and the rest say who else reads their producer.
        edge_reads.append(_EdgeRead(
            producer=None if src is None else src.uid,
            port=read_port,
            elements=elements, width=width, dtype=carried.dtype,
            inner=(dims[-1] if dims else None),
            index=index, fanout=divided_by, headless_store=headless_store,
            spanned=spanned))
    return reads, seeds_read, edge_reads


def _one_cache_law(reader: Identified, sources, cached_uids, context_srcs,
                   cache_laws: Mapping[int, Extent], edges: Edges) -> None:
    """The producers a reader of an inner stream reads over its layers keep
    one cache law each — what its kernel reads per call is one of them. The
    walk holds their values to one shape, layout and KV length; this holds
    the bytes, which the cache's dtype also decides."""
    laws = []
    for source in sources:
        landed = _materialized(source, cached_uids, edges=edges)
        seeds = (context_srcs[landed.uid].seeds
                 if landed is not None and landed.uid in context_srcs
                 else frozenset())
        laws.append(sum(cache_laws.get(seed, 0) for seed in seeds))
    if any(expr_of(law) != expr_of(laws[0]) for law in laws[1:]):
        raise SpecRefusal(
            f"{reader.display_path!r} reads an inner stream from layers "
            f"whose caches read {laws} bytes per step; one template's layers "
            f"read one cache law",
            declaration="reads_from",
            fix=("give the layers that read differing caches templates of "
                 "their own: one template per source cache"))


def produced_width(src, port, precision: Any, program) -> float:
    """The width of the tensor on an edge: the producing leaf's, as the
    precision profile's activation table decides it (`edge_bytes`) — the
    bytes of `produced_dtype`.

    A fused node may publish several members; the port picks the member.
    No producer (block input, token ids) is the model's own width.
    """
    return float(dtype_bytes(produced_dtype(src, port, precision, program)))


def produced_dtype(src, port, precision: Any, program) -> str:
    """The dtype `produced_width` is the bytes of: the producing leaf's
    activation dtype (`ResolvedPrecision.edge_dtype`)."""
    if src is None:
        return precision.edge_dtype(None, "")
    publishers = src.publishers() if isinstance(src, FusedNode) else ()
    want = port or "out"
    for origin, _origin_port, name in publishers:
        if (name or "out") == want:
            member = program.by_uid(origin)
            if member is None:
                return precision.edge_dtype(None, "")
            return precision.edge_dtype(member.role, program.stack_of(member))
    return precision.edge_dtype(src.role, program.stack_of(src))


def _written_formats(node: Any, program: Any) -> Dict[str, Any]:
    """The quantised formats a leaf writes, by output port: a grafted
    cast's own declaration (`SpecIRNode.output_format`), and for a fused
    launch each member's that it publishes, on the port it publishes the
    member at — one statement, read wherever the tensor lands."""

    if isinstance(node, FusedNode):
        if program is None:
            raise ValueError(
                f"launch {node.op!r}: which of its members' formats it "
                f"writes is read off its members, and no program was given "
                f"to find them in")
        out: Dict[str, Any] = {}
        for uid, origin, port in node.publishers():
            member = program.by_uid(uid)
            if member is not None:
                found = _written_formats(member, program).get(
                    "" if origin in ("", "out") else origin)
                if found is not None:
                    out[port or ""] = found
        return out
    if node.provenance == "cast" and node.output_format is not None:
        return {"": node.output_format}
    return {}


def _record_width(node: Any, port: str, fmt: Any, shapes: Any) -> Extent:
    """Bytes per element of the quantised record `node` writes on `port`
    in `fmt`: `_format_width` over the tensor the walk put on that port,
    in the scale tile the launch declares when it pads one
    (`FusedNode.output_scale_tile`)."""

    shape = None if shapes is None else shapes.values.get(node.uid)
    dims = None if shape is None else shape.axes_for(port)
    if dims is None:
        raise ValueError(
            f"node {node.uid} ({node.op!r}) writes a {fmt.name} record on "
            f"port {port or 'out'!r}, and no walked shape says what tensor "
            f"that is: its scales cannot be priced")
    tile = node.output_scale_tile if isinstance(node, FusedNode) else None
    return _format_width(fmt, _elements(dims), _inner_of(dims), tile)


def _inner_of(dims: Optional[Iterable[Extent]]) -> Any:
    axes = tuple(dims or ())
    return axes[-1] if axes else None


def _format_width(fmt: Any, elements: Extent, inner: Any,
                  scale_tile: Any = None) -> Extent:
    """Bytes per element of a quantised activation tensor: its data plus the
    share of its scales — `ceil(inner / group)` per row (a partial last
    group still takes one), or one per row for a per-token organisation.

    `scale_tile` is the scale sidecar's storage tile as (rows, groups) when
    the producing launch pads it — FlashInfer's F8_128x4 (vLLM
    `mxfp8_scale_bytes`, query_quant.py:31-33) rounds the token rows to 128
    and the 32-value groups to 4 and stores the padded positions as zeros,
    so a 64-token cell writes twice the scale bytes the plain per-group
    share prices. The fused node that writes such a record declares the
    tile (`FusionOpSpec.output_scale_tile`).

    The one law for an activation record's width: the write of a grafted
    cast and of a launch that took one in (`_record_width`), every read of
    either, and the pre-graft record of the same launch
    (`_settle_conversions`)."""
    per_element = float(dtype_bytes(fmt.dtype))
    if inner is None:
        raise ValueError(
            f"a {fmt.name} record's scales lie along its rows, and the "
            f"tensor has no innermost extent to count them by")
    # The rows are the elements over the row width, both read off the one
    # shape, so the division is exact by construction (`exact_div`).
    rows = exact_div(elements, inner)
    if fmt.scale_granularity == "per-group":
        # One scale per group of a row, a partial last group included: the
        # quantiser stores ceil(inner / group) of them per row.
        groups = ceil_div(inner, fmt.group)
        if scale_tile:
            # The launch's storage tile pads the counted scales: the rows
            # and the groups each rounded up to the tile.
            rows_tile, groups_tile = scale_tile
            rows = ceil_div(rows, rows_tile) * rows_tile
            groups = ceil_div(groups, groups_tile) * groups_tile
        scales = rows * groups * float(dtype_bytes(fmt.scale_dtype))
        return per_element + ratio(scales, elements, empty=0)
    scales = rows * float(dtype_bytes(fmt.scale_dtype))
    return per_element + ratio(scales, elements, empty=0)


def _settle_gathered_live_reads(out: Dict[int, Traffic], *, analysis: Any,
                                program: Any, shapes: Any) -> None:
    """Turn gathered live branches into one query-by-row read.

    The walk records a live branch as it records every activation: the rows
    the edge carries. A reader the evaluator says gathers (`Analysis.gathered`)
    loads those rows once per query, and each such kernel pays its own
    gather, as each reader of a cache pays its own read
    (`_settle_cache_reads`): unfused, the score and the apply are two
    launches that each load the rows. Several edges of one kernel into one
    branch are one gather, allocated over those edges in proportion to what
    each spans. Settled after the walk; it stays activation traffic because
    these rows are not cached.
    """
    groups: Dict[Tuple[int, int, int], List[Tuple[
        int, int, "_EdgeBranchRead", Optional["_EdgePartRead"], int, int,
        Extent, Extent]]] = {}
    for uid, traffic in out.items():
        if not any(branch.gathered
                   for edge in traffic.in_edges
                   for branch in edge.branches):
            continue
        node = program.by_uid(uid)
        if node is None:
            continue
        for edge_position, edge in enumerate(traffic.in_edges):
            for branch_index, branch in enumerate(edge.branches):
                # `_EdgeBranchRead.gathered` is declared `bool` and is set
                # from one Python flag in `_activation_reads`: whether this
                # reader gathers any live feature part, which no workload
                # changes. The
                # magnitudes of the branch are `elements` and `rows` below,
                # and they are multiplied, never decided. So no expression
                # reaches this truth test, and
                # `tests/meta/test_symbolic_decisions.py` holds that
                # exemption with the same reason.
                if not branch.gathered:
                    continue
                law_node = branch.law_node or branch.producer
                length = analysis.kv_lengths.get(law_node)
                if length is None or length.pairs is None:
                    raise ValueError(
                        "a gathered live stream has no KVLength.pairs on its "
                        "marker; its physical read has no law")
                # The cache branch's `gathered_bytes()` is pairs × bytes per
                # row. A live marker has no cache format, so the row's bytes
                # come from this edge and the local reader takes its share of
                # the step's queries. Multiplying the edge first keeps the
                # expression in the walk's bound frame.
                selected_queries = (
                    ratio(length.pairs, branch.rows, empty=0)
                    * _query_share(analysis, node, shapes, program))
                live_parts = tuple(
                    (part_slot, part) for part_slot, part
                    in enumerate(branch.parts)
                    if part.lineage.seed is None)
                if live_parts:
                    for part_slot, part in live_parts:
                        span = part.elements * part.width
                        law = span * selected_queries
                        entry = (uid, edge_position, branch, part,
                                 branch_index, part_slot, span, law)
                        groups.setdefault(
                            (law_node, part.lineage.part_index, uid),
                            []).append(entry)
                else:
                    span = branch.elements * edge.width
                    law = span * selected_queries
                    entry = (uid, edge_position, branch, None,
                             branch_index, -1, span, law)
                    groups.setdefault((law_node, -1, uid), []).append(entry)

    for entries in groups.values():
        law = entries[0][7]
        if any(expr_of(other) != expr_of(law)
               for other in (entry[7] for entry in entries[1:])):
            raise ValueError(
                "one kernel gathers one live stream at different "
                "query-by-row sizes on its edges; its read has no one law to "
                "allocate over them")
        total = sum(entry[6] for entry in entries)
        count = len(entries)
        for entry in entries:
            (uid, edge_position, branch, part, branch_index, part_slot,
             span, _law) = entry
            share = where(_is_one, (count,), law, ratio(
                law * span, total, empty=ratio(law, count, empty=0)))
            current_edge = out[uid].in_edges[edge_position]
            current_branch = current_edge.branches[branch_index]
            if part is not None:
                allocated = ratio(share, part.width, empty=0)
                parts = list(current_branch.parts)
                parts[part_slot] = replace(
                    parts[part_slot], elements=allocated)
                branch_elements = sum(record.elements for record in parts)
                settled = replace(
                    current_branch,
                    parts=tuple(parts),
                    elements=branch_elements,
                    spanned=same_law(branch_elements,
                                     current_branch.elements))
            else:
                allocated = ratio(share, edge.width, empty=0)
                settled = replace(
                    current_branch,
                    elements=allocated,
                    spanned=same_law(allocated, current_branch.elements))
            branch_list = list(current_edge.branches)
            branch_list[branch_index] = settled
            branches = tuple(branch_list)
            edge_parts = tuple(
                record for record_branch in branches
                for record in record_branch.parts)
            edge_elements = sum(record_branch.elements
                                for record_branch in branches)
            edge_bytes = sum(
                record.elements * record.width
                for record in edge_parts)
            edge_width = (ratio(edge_bytes, edge_elements, empty=0)
                          if edge_parts
                          and not same_law(edge_elements, 0)
                          else current_edge.width)
            settled_edge = replace(
                current_edge,
                branches=branches,
                parts=edge_parts,
                elements=edge_elements,
                width=edge_width)
            edge_list = list(out[uid].in_edges)
            edge_list[edge_position] = settled_edge
            edges = tuple(edge_list)
            out[uid] = replace(
                out[uid],
                act_reads=out[uid].act_reads - span + share,
                in_edges=edges)


def _gathered_reads(analysis: Any, *,
                    cache_layer: Optional[Layer[Any]] = None
                    ) -> Dict[int, Extent]:
    """Cache bytes a step's selection reads, per CACHED NODE, for the
    tensors whose law states one (`CachedTensor.gathered_bytes`): every
    live (query, key) pair's row, for every request in flight. What an
    attention kernel that gathers its selection reads of them (`_gathers`)
    in place of `_kv_reads`' one pass; at one query a step the two agree."""
    out: Dict[int, Extent] = {}
    layer = cache.derive(analysis) if cache_layer is None else cache_layer
    for entry in layer.values.values():
        for tensor in entry.tensors:
            read = tensor.gathered_bytes()
            if read is None:
                continue
            batch = cache.workload_dim(analysis, "B")
            out[tensor.node] = out.get(tensor.node, 0) + read * batch
    return out


def _query_rows(analysis: Any, node: Any, shapes: Any,
                program: Any) -> Extent:
    """The query rows this copy of a reader scores (`Shape.queries`).

    A fused kernel's matrix is the attention kernel it absorbed
    (`fusion.score_matrix_owner`)."""

    member = score_matrix_owner(node, program, shapes)
    if member is None:
        raise ValueError(
            f"{node.display_path}: a fused kernel that gathers its "
            f"selection absorbed no attention kernel whose score matrix "
            f"says which of the step's queries it scores")
    shape = shapes.values.get(member.uid)
    rows = (shape.queries(attention_kernel(member.op))
            if shape is not None else None)
    if rows is None:
        raise ValueError(
            "an attention kernel that gathers its selection has no "
            "`s_query` axis to say which of the step's queries it scores")
    return rows


def _query_share(analysis: Any, node: Any, shapes: Any,
                 program: Any) -> Extent:
    """The share of the step's queries this copy of a reader scores.

    A prefill context-parallel rank that cuts the sequence (PCP) holds
    `s_query / cp` of them and gathers only their pairs; one that repartitions
    heads (Ulysses) scores every query for its heads. One where the reader's
    queries are the step's, which is every unsplit walk.
    """
    # A ratio of two counts is a `Rational`, and `exact` on both halves
    # keeps it one: a prefill rank's counts are laws in `s_input` where
    # sympy's `/` is exact, a decode step's are the literal `n_verify` where
    # `128 / 128` is the float `1.0` — the same split `layout.physical.
    # pairs_share` published two different numbers for.
    return exact(_query_rows(analysis, node, shapes, program)) / exact(
        cache.workload_dim(analysis, "s_query"))
