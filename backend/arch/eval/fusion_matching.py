"""Fusion matching, binding, and run selection.

``fusion`` remains the compatibility facade.  This module owns the graph
questions a fusion plan asks before a rewrite can be materialized: view
chains, boundary views, operand roles, layer seams, graph dispatch
conditions, and the match bindings and run selections the rewrite consumes.
It does not import the rewrite owner.
"""
from __future__ import annotations

from backend.arch.axis_propagation import dim_map
from backend.arch.ops import OP_REGISTRY

from dataclasses import dataclass, field
from typing import (
    Any, ClassVar, Dict, FrozenSet, Iterator, List, Mapping, NamedTuple,
    Optional, Sequence, Tuple,
)

import sympy as sp

from ..activation_formats import ACTIVATION_FORMATS
from .cache import Edges, is_view, main_port
from .dim import exact, is_whole, same_law, value_of, varies
from .launch import FusedNode
from .fusion_program import FusedProgram
from .analysis import Analysis
from .analysis_surface import AnalysisProgramSurface
from .layer import Layer, Rewrite
from .domain import Dependency, within
from .occurrence import Occurrence
from .traffic import TensorReaders, reader_format
from .values import Shape
from .values import product


@dataclass(frozen=True)
class _Taken:
    """What one match takes: the launch's home and the iterations of it the
    launch runs at, and per member which of its iterations each of the
    launch's runs takes (the same one, or for a member of the previous
    layer the writing one) — `Rewrite.taken`."""

    home: int
    iterations: FrozenSet[Optional[int]]
    by_member: Mapping[int, Mapping[Optional[int], Optional[int]]]


@dataclass
class _Runs:
    """The iterations each node still runs at on its own within one
    rewrite — the one statement of how often a node runs, from which every
    count is read (`Rewrite.taken`, `FusedProgram.occurrence_layers`).

    A launch within one iteration takes every run its members have left. A
    launch across a seam takes the runs of the seams it spans
    (`_Binding.pairs`): the reading layer's members at the reading
    iterations, the previous layer's at the writing ones. A member of a
    layer whose first iteration has no seam before it — the norm that opens
    a stack — keeps that run, and so stays in the graph; the next match (or
    pass) takes what is left. Node-level all-or-nothing is what made a seam
    impossible to fuse; this is that answer at iteration grain."""

    program: Any
    left: Dict[int, FrozenSet[Optional[int]]]

    @classmethod
    def of(cls, program: Any) -> "_Runs":
        return cls(program, {})

    def has(self, uid: int) -> FrozenSet[Optional[int]]:
        """The iterations `uid` still runs at on its own."""
        if uid in self.left:
            return self.left[uid]
        return frozenset(self.program.occurrence_layers(uid))

    def take(self, match: _Binding, members: Sequence[int],
             seams: Seams) -> Optional[_Taken]:
        """What `match` takes, None for a match with no run left to take
        or whose members do not run as one launch."""
        if match.pairs is None:
            took = frozenset.intersection(*(self.has(uid) for uid in members))
            if not took:
                return None
            return _Taken(members[0], took, {
                uid: {it: it for it in took} for uid in members})
        # The reading members of one launch run at one set of iterations:
        # each formal read the binding crossed is read by them.
        readers = {seams.readers[key] for key in match.crossed}
        if len({frozenset(self.program.occurrence_layers(uid))
                for uid in readers}) != 1:
            return None
        writers = {source.uid for _it, source in match.pairs}
        if len(writers) != 1:
            return None
        previous = match.previous
        reading = frozenset.intersection(
            *(self.has(uid) for uid in members if uid not in previous))
        writing = frozenset.intersection(
            *(self.has(uid) for uid in members if uid in previous))
        # A launch across a seam runs in the reading layer, after the layer
        # its previous-layer members belong to: a reader in that layer would
        # read a tensor not yet written (the MTP layer's closing add, read by
        # its own shared-head norm before the stack's exit). So a pair whose
        # writing run its own layer reads, outside the launch, stays; the
        # others are taken, and the layers that differ in this fall into
        # iteration classes of their own (`Rewrite.iteration_classes`).
        inside = frozenset(members)
        pairs = [(it, source) for it, source in match.pairs
                 if it in reading and source.iteration in writing
                 and not any(seams.read_in_layer(uid, source.iteration)
                             - inside for uid in previous)]
        if not pairs:
            return None
        home = min(uid for uid, _index in match.crossed)
        return _Taken(home, frozenset(it for it, _source in pairs), {
            uid: ({it: source.iteration for it, source in pairs}
                  if uid in previous else {it: it for it, _source in pairs})
            for uid in members})

    def commit(self, taken: _Taken) -> FrozenSet[int]:
        """Take `taken`'s runs; the members it took every run of."""
        whole: set = set()
        for uid, at in taken.by_member.items():
            rest = self.has(uid) - frozenset(at.values())
            if rest:
                self.left[uid] = rest
            else:
                self.left.pop(uid, None)
                whole.add(uid)
        return frozenset(whole)


def _producers(node: Any,
               edges: Optional[Mapping[int, Tuple]] = None
               ) -> List[Tuple[Optional[int], str]]:
    """`(producer uid, port)` per declared input, uid `None` when the ref is
    unresolved (it names an enclosing scope's input rather than a node).

    `edges` is a boundary view's resolved table (`BoundaryView.edges`): the
    same list with every wrapper producer replaced by the leaf that writes
    the port the input reads."""
    if edges is not None and node.uid in edges:
        return [(src if isinstance(src, int) else None, port)
                for src, port in edges[node.uid]]
    return [(ref.src.uid if ref.src is not None else None,
             ref.port or "out")
            for ref in (node.inputs_obj or ())]


def _producer_ids(node: Any,
                  edges: Optional[Mapping[int, Tuple]] = None
                  ) -> List[Tuple[Any, str]]:
    """`_producers`, with an unresolved ref carrying its IDENTITY instead of
    `None`. An alias names the enclosing scope's tensor (`external_sid`), and
    two operands reading the same alias read the same tensor — treating that
    as "no producer" is how `q_a_proj`/`kv_a_proj`, both fed by the block
    input, could not be grouped as siblings. The same blindness cost `moe_out`
    its second input shape in `traffic`."""
    if edges is not None and node.uid in edges:
        return list(edges[node.uid])
    out: List[Tuple[Any, str]] = []
    for ref in (node.inputs_obj or ()):
        if ref.src is not None:
            out.append((ref.src.uid, ref.port or "out"))
        else:
            out.append((("alias", ref.external_sid), ref.port or "out"))
    return out


@dataclass
class ViewChains:
    """Where a quantised write is the same write made above the views it
    reads through.

    A view moves no bytes: it re-indexes its input (`OpSpec.is_view_op`, a
    view-only component as a whole, `cache.is_view`). So quantising a
    view's output IS quantising its input, wherever the view hands every
    run of elements that share one scale (`ActivationFormat.scale_block`)
    to one such run — the quantised tensor is then the same elements and
    the same scales, only indexed differently. That is a question of the
    view's dim correspondence (`axis_propagation.dim_map`) and the format,
    asked of each leaf view, and of nothing named:

      * it moves as many elements as it is handed — a narrowing or a
        repetition changes what the cast would quantise;
      * its innermost output axis is made of its innermost input axis alone:
        that axis as it was (`from`), the trailing part of it (`split`), or
        a merge ending in it;
      * one scale covers as many elements on both sides, and that run
        divides both innermost extents — a 128-group over a 192-wide row
        straddles rows, so DeepSeek-V3's `q_nope_slice` does not commute.

    The chain also has to be the tensor's only path: every link, and the
    tensor it starts from, is read by the next link alone, and by nothing
    past the graph's edges (`traffic.TensorReaders`, the question the cast
    graft asks before moving a cast above a copy). A second reader of the
    wide tensor keeps the cast out of the producer's launch, as fusion's
    closure does for any member (`Fusion._closed`).

    The serving graph moves a cast above a view only where the view keeps
    the innermost axis whole (`traffic.ElementCopy`); after a view that
    regroups it (`head_merge`) the cast stays on the tensor the GEMM is
    handed, and a standalone cast is measured there. Only fusion, which
    answers what the framework launches, reads through: a plan naming the cast as a member
    of the producer's launch binds the producer across the chain, and the
    chain's views join that launch, which then writes the quantised tensor
    the views re-index.
    """

    program: Any
    #: Each view leaf's tensors ON ONE RANK, by uid: the cast groups the
    #: rank's own tensor, so a scale block must divide the rank's innermost
    #: extent, not the model's. None where the walk is distributed and the
    #: caller handed no per-rank layer.
    shapes: Optional[Mapping[int, Shape]]
    #: Who reads each tensor (`traffic.TensorReaders`).
    tensor_readers: TensorReaders
    _roots: Dict[
        Tuple[int, int],
        Optional[Tuple[int, str, FrozenSet[int]]],
    ] = field(default_factory=dict)

    @classmethod
    def of(cls, program: Any, analysis: Optional[Any],
           local_shapes: Optional[Layer[Shape]] = None,
           graft: Optional[Rewrite] = None) -> "ViewChains":
        """Over the per-rank shapes the caller materialised
        (`layout.physical_kernel_shapes`, which this package may not
        import). A walk that distributes nothing is its own per-rank answer
        (`Rule.is_trivial`: local == global). Who reads a tensor past the
        edges is asked of the graph this fusion pass started from (a fused
        program's base: absorbing nodes changes no such reader), which
        `graft` made from the walked one (`Fusion.rewrite`)."""
        base = program
        while isinstance(base, FusedProgram):
            base = base.base
        readers = TensorReaders.of(analysis, program, graph=base,
                                   rewrite=graft)
        if local_shapes is not None:
            return cls(program, local_shapes.values, readers)
        if analysis is not None and analysis.rule.is_trivial:
            return cls(program, analysis.shapes.values, readers)
        # No rank's tensor to group a quantised write by: either the walk
        # distributes and the caller handed no per-rank layer, or there is
        # no walk at all (a rewrite asked of a graph alone, which is how the
        # matcher's own tests ask what a pattern binds).
        return cls(program, None, readers)

    def root(self, node: Any, index: int
             ) -> Optional[Tuple[int, str, FrozenSet[int]]]:
        """`(producer uid, port, chain)` when input `index` of `node` reaches
        a producer through views its quantised write commutes with — `chain`
        the views' uids, wrappers and leaves — else None."""
        key = (node.uid, index)
        if key not in self._roots:
            self._roots[key] = self._resolve(node, index)
        return self._roots[key]

    def through(self, bound: Sequence[Any]) -> FrozenSet[int]:
        """The views a match reads through: those of a member's input whose
        producer is another member."""
        inside = {member.uid for member in bound}
        out: set = set()
        for member in bound:
            for index in range(len(member.inputs_obj or ())):
                found = self.root(member, index)
                if found is not None and found[0] in inside:
                    out |= found[2]
        return frozenset(out)

    def _resolve(self, node: Any, index: int
                 ) -> Optional[Tuple[int, str, FrozenSet[int]]]:
        fmt = None if isinstance(node, FusedNode) else node.output_format
        refs = tuple(node.inputs_obj or ())
        if fmt is None or not 0 <= index < len(refs):
            return None
        reader, at, link, port = node, index, refs[index].src, refs[index].port
        chain: set = set()
        while link is not None and is_view(link):
            if not self.tensor_readers.only(link, port, [(reader, at)]):
                return None
            leaves = ([link] if not link.children
                      else [leaf for leaf in _descendants(link)
                            if not leaf.children])
            if not all(self._keeps_blocks(leaf, fmt) for leaf in leaves):
                return None
            chain |= {link.uid, *(leaf.uid for leaf in leaves)}
            inputs = tuple(link.inputs_obj or ())
            if len(inputs) != 1:
                return None
            reader, at, link, port = link, 0, inputs[0].src, inputs[0].port
        if not chain or link is None:
            return None
        if not self.tensor_readers.only(link, port, [(reader, at)]):
            return None
        return link.uid, port or "out", frozenset(chain)

    def _keeps_blocks(self, leaf: Any, fmt: Any) -> bool:
        if self.shapes is None:
            raise ValueError(
                f"{leaf.display_path}: whether a cast "
                "commutes with this view is a question of the rank's own "
                "tensor, and this distributed walk was handed no per-rank "
                "shapes (`Framework.rewrite(..., local_shapes=)`)")
        shape = self.shapes.get(leaf.uid)
        if shape is None or len(shape.ins) != 1:
            return False
        handed, written = tuple(shape.ins[0]), tuple(shape.out or ())
        if not handed or not written or not same_law(product(handed),
                                                     product(written)):
            return False
        sources = dim_map(leaf.op, leaf, in_shapes=shape.ins)
        if not sources or len(sources) != len(written):
            return False
        last, inner = sources[-1], (0, len(handed) - 1)
        refs = tuple(last.refs)
        from_inner = (
            (last.kind == "from" and refs == (inner,))
            or (last.kind == "split" and refs == (inner,) and last.part == 1)
            or (last.kind == "merge" and refs and refs[-1] == inner))
        block = fmt.scale_block(handed[-1])
        return (from_inner
                and same_law(block, fmt.scale_block(written[-1]))
                and is_whole(exact(handed[-1]) / exact(block))
                and is_whole(exact(written[-1]) / exact(block)))


def _descendants(node: Any) -> Iterator[Any]:
    for child in node.children or ():
        yield child
        yield from _descendants(child)


def _scopes(program: Any) -> Dict[int, Tuple[str, Optional[int]]]:
    """uid → `(template, parent uid)`, the position a match may not cross.

    A fusion is one kernel launch; its operands live in one component
    instance of one block. Without this constraint the matcher fused
    gemma-4's vision and audio embedders into a single QKV kernel and
    Kimi-K3's once-per-model `add_pe` with a per-layer `norm0` —
    The matcher rejects both as component-boundary crossings, read off
    `component_paths`. Parenthood here is read off the tree itself.
    """
    out: Dict[int, Tuple[str, Optional[int]]] = {}
    for node in program.nodes():
        out.setdefault(node.uid, (node.template, None))
        for child in node.children:
            out[child.uid] = (child.template, node.uid)
    return out


CROSSES = ("component",)


@dataclass(frozen=True)
class BoundaryView:
    """The candidate graph a boundary-crossing plan matches over.

    A framework kernel can span our component boundaries: DeepSeek-V4's
    mHC post+pre launch reads the leaves of `hc_post` and writes those of
    `hc_pre`, and its big-fuse ends in the sublayer RMSNorm, a leaf of the
    block itself. A binding entry says so with `crosses:`; everything else
    keeps matching the template graph exactly as before (`crosses` unset →
    no view, and `_producer_ids` / `_consumers` / `_scopes` answer as they
    always did).

    Two things change for an entry that opts in:

    * **the producer of an edge.** A leaf's declared input names the
      component it reads, not the leaf inside it that writes the port
      (`ffn_norm.in = hc_ffn_pre[out]`). `edges` is that list with every
      wrapper producer replaced by `Program.output_leaf(wrapper, port)` —
      secondary ports included, so `post_exp.in = hc_attn_pre[post]`
      resolves to the `hc_split_sinkhorn` leaf and keeps the port. A formal
      of a nested component needs no resolution: the walk already bound it
      to the outer producer.
    * **the scope a match may not leave.** `scopes` is the BLOCK OCCURRENCE
      (`Program.block_of`) and the repeated instances inside it
      (`Program.repeated_in`), instead of the immediate parent. A node with no
      block occurrence — a model-level component instance, the network-exit
      `hc_head` — is not in the view at all, so a `crosses: component` plan
      cannot reach it.

    `_scopes`'s own false positives stay rejected, and the two the wider
    scope could have let through are the ones it is written against:
    gemma-4's image and video embedders are two occurrences of one template,
    and Kimi-K3's vision tower ends in a norm whose producer resolves into a
    component that runs 27 times. Different block, or different repeat —
    either way, not one launch. `tests/backend/arch/eval/test_eval_fusion.py`
    asserts both, with the legitimate match of the same scheme beside it.
    """

    leaves: Tuple[Any, ...]
    scopes: Mapping[int, Any]
    edges: Mapping[int, Tuple[Tuple[Any, str], ...]]

    @classmethod
    def of(cls, program: Any, leaves: Sequence[Any]) -> "BoundaryView":
        scopes = {}
        for node in leaves:
            block = program.block_of(node.uid)
            if block is not None:
                scopes[node.uid] = ("block", block,
                                    program.repeated_in(node.uid))
        inside = [node for node in leaves if node.uid in scopes]
        edges = {node.uid: tuple(_writing_leaves(program, node))
                 for node in inside}
        return cls(tuple(inside), scopes, edges)


def _writing_leaves(program: Any, node: Any) -> Iterator[Tuple[Any, str]]:
    """`node`'s inputs with every component producer resolved to the leaf
    that writes the port the input reads."""
    for ref in (node.inputs_obj or ()):
        port = ref.port or "out"
        if ref.src is None:
            yield (("alias", ref.external_sid), port)
            continue
        if not ref.src.children:
            yield (ref.src.uid, port)
            continue
        leaf, written = program.output_leaf(ref.src, port)
        yield (leaf.uid, written or "out")


def _input_ports(pattern: Any, bound: Mapping[str, Any]
                 ) -> Dict[Tuple[int, int], str]:
    """`(member uid, input index) -> port`: the `external.<name>` the plan
    declares at each member input (`NaivePattern.input_ports`). A chain
    pattern names every input of a bound node (`_bind` binds a node only
    when its inputs line up with the declared refs); a parallel form names
    each sibling's inputs by `shared_inputs`."""
    out: Dict[Tuple[int, int], str] = {}
    if pattern.parallel is not None:
        names = [ref.partition(".")[2]
                 for ref in pattern.parallel.shared_inputs]
        for node in bound.values():
            for index, name in enumerate(names):
                out[(node.uid, index)] = name
        return out
    for pattern_name, node in bound.items():
        spec = pattern.nodes[pattern_name]
        for index, ref in enumerate((*spec.inputs, *spec.optional_inputs)):
            head, _, tail = ref.partition(".")
            # An edge to an optional node the match does not have reads
            # what that node would have read (`PatternNode.read_through`),
            # as the matcher bound it: a router with no gate temperature
            # reads its logits, the launch's `gating` port.
            while head != "external" and head not in bound:
                through = pattern.nodes[head].read_through()
                if through is None:
                    break
                head, _, tail = through.partition(".")
            if head == "external":
                out[(node.uid, index)] = tail
    return out


def _external_inputs(members: Sequence[Any],
                     ports: Mapping[Tuple[int, int], str],
                     order: Sequence[str],
                     shared: Mapping[str, str],
                     edges: Optional[Mapping[int, Tuple]] = None,
                     internal: FrozenSet[int] = frozenset(),
                     crossed: FrozenSet[Tuple[int, int]] = frozenset(),
                     ) -> List[Tuple[int, int, Any, Tuple[str, ...]]]:
    """`(member_uid, input_index, ref, ports)` for every tensor entering the
    match from outside: one entry per distinct outside producer, named by
    the plan's input ports it fills (`ports`, `_input_ports`), in the plan's
    port order (`order`, `NaivePattern.input_ports`).

    The single source for the fused boundary's input side: `Fusion.rewrite`
    stores the refs and their ports on the `FusedNode` and `rebase_analysis`
    reads the dims off the same list, so the views are aligned by
    construction. Which operand is which is the plan's declaration, not the
    order the members' uids happen to sort in — that order differs between
    a layer and a seam, and between two layers' templates.

    The dedup is the fusion's own semantic — three parallel projections
    fused into one kernel read their shared activation once, and an MLA
    kernel reads the latent that is both its K and its V once — so one
    entry can fill several ports (`{k, v}`). A port that two tensors fill
    is refused: an operand is one tensor. `internal` names further nodes
    inside the launch that no pattern node binds — the views a quantised
    write was read through (`ViewChains.through`) — so an edge out of them
    is no input. `crossed` names the formal reads a match bound across a
    seam (`_Binding.crossed`): their producer is a member of the previous
    iteration, so they are no input either.
    """
    inside = {n.uid for n in members} | set(internal)
    rank = {port: position for position, port in enumerate(order)}
    first: Dict[Any, Tuple[int, int, Any]] = {}
    named: Dict[Any, set] = {}
    by_port: Dict[str, Any] = {}
    for member in sorted(members, key=lambda n: n.uid):
        resolved = (edges or {}).get(member.uid)
        for index, ref in enumerate(tuple(member.inputs_obj or ())):
            if (member.uid, index) in crossed:
                continue
            src = ref.src
            # Membership is judged on the view's producer — the leaf that
            # writes what this input reads — while the ref stays the one the
            # graph declares, because that is what traffic walks.
            producer = (resolved[index][0] if resolved is not None
                        else (src.uid if src is not None else None))
            if isinstance(producer, int) and producer in inside:
                continue
            port = ports.get((member.uid, index))
            if port not in rank:
                raise ValueError(
                    f"{member.display_path or member.name}: input {index} "
                    f"enters the launch from outside but the plan names it "
                    f"{port!r}, not one of its input ports {list(order)!r}")
            key = (
                src.uid if src is not None else (
                    "alias",
                    ref.external_sid or f"{member.uid}:{index}",
                ),
                ref.port or "out",
            )
            if by_port.setdefault(port, key) != key:
                raise ValueError(
                    f"{member.display_path or member.name}: port {port!r} "
                    f"is filled by two tensors in one launch; an operand "
                    f"is one tensor")
            first.setdefault(key, (member.uid, index, ref))
            named.setdefault(key, set()).add(port)
    # A tensor of several ports is read as the one the others are declared
    # to share it with (`NaivePattern.shared_ports`) — listed first, the
    # rest after it in the plan's order (`OpSignature.at_ports`).
    entries = []
    for key, names in named.items():
        if len(names) == 1:
            entries.append((*first[key], tuple(names)))
            continue
        read = [name for name in names if name not in shared]
        if len(read) != 1 or any(shared[name] != read[0]
                                 for name in names if name != read[0]):
            member, index, _ref = first[key]
            raise ValueError(
                f"uid {member} input {index}: one tensor fills the ports "
                f"{sorted(names, key=rank.__getitem__)}, and its plan does "
                f"not declare which it is read as (`shared_ports`: "
                f"{dict(shared)})")
        (read_as,) = read
        rest = sorted(names - {read_as}, key=rank.__getitem__)
        entries.append((*first[key], (read_as, *rest)))
    return sorted(entries, key=lambda entry: rank[entry[3][0]])


def _boundary_outputs(members: Sequence[Any],
                      consumers: Mapping[int, List[int]]
                      ) -> Tuple[Optional[int], Tuple[int, ...]]:
    """`(sink_uid, exposed_uids)` — which member outputs survive the fusion.

    A member the outside still reads (or that nothing reads at all — a graph
    output) keeps its tensor in HBM; the rest were the intermediates the
    kernel exists to not materialise. The LAST surviving member in program
    order is the fused op's own output; the others are boundary ports. The
    closure rule already guaranteed every outside-read member is one the
    scheme exposes, so no scheme knowledge is needed here.
    """
    inside = {n.uid for n in members}
    visible = [
        n.uid for n in sorted(members, key=lambda m: m.uid)
        if any(c not in inside for c, _port in consumers.get(n.uid, ()))
        or not consumers.get(n.uid)
    ]
    if not visible:
        return None, ()
    return visible[-1], tuple(visible[:-1])


def _named_member(pattern: Any, bound: Mapping[str, Any], uid: int) -> int:
    """The member a launch whose output `uid` writes is named for. A grafted
    activation cast (`provenance == "cast"`) is named for the GEMM it
    quantises for (`<gemm>__cast`, `materialize_cast`), so a launch that
    writes its output quantised is named for the member the cast reads,
    read through along the pattern's one internal edge into it, not for
    the GEMM downstream."""
    names = {node.uid: name for name, node in bound.items()}
    name = names.get(uid)
    while name is not None and bound[name].provenance == "cast":
        through = (pattern.nodes or {})[name].internal_inputs()
        if len(through) != 1:
            break
        name = through[0].rsplit(".", 1)[0]
        uid = bound[name].uid
    return uid


def _walked_output(pattern: Any, bound: Mapping[str, Any], head: str,
                   port: str) -> Optional[Tuple[Any, str]]:
    """The walked tensor a match's primary output stands for: the node and
    port `io_mapping` names, an absent optional sink falling through to its
    input (`NaivePattern.port_node`), and a grafted cast read through to the
    member it re-encodes (`_named_member`) — a condition asks the walk about
    the launch's output, and the walk ran no cast."""
    name = pattern.port_node(head, bound)
    if name is None:
        return None
    node = bound[name]
    named = _named_member(pattern, bound, node.uid)
    if name == head and named == node.uid:
        return node, main_port(port)
    return next(n for n in bound.values() if n.uid == named), ""


def _consumers(nodes: Sequence[Any],
               edges: Optional[Mapping[int, Tuple]] = None
               ) -> Dict[int, List[Tuple[int, str]]]:
    """uid → `(reader uid, port read)` pairs. A match may only absorb a node
    whose every consumer is inside the match, or fusing it would cut an edge
    the rest of the graph still reads.

    The port is carried because one leaf can write several (`hc_split_sinkhorn`
    writes `pre` to a reader inside its own component and `post` / `comb` to
    readers outside it): a boundary-crossing match is closed per port
    (`Fusion._closed`)."""
    out: Dict[int, List[Tuple[int, str]]] = {}
    for node in nodes:
        for producer, port in _producers(node, edges):
            if producer is not None:
                out.setdefault(producer, []).append((node.uid, port))
    return out


@dataclass
class OperandRoles:
    """Which operands each node's output becomes — the set of input roles
    (`OpSpec.input_roles`: q, k, v, …) it reaches, unioned over every path
    downstream. Each path stops at the first op that declares roles and
    contributes the role of the position it enters there; a node whose
    output enters a score as K on one path and an apply as V on another
    reaches {k, v} (DeepSeek-V4's shared `kv_pe_rope`).

    This is the identity a fusion port names. `fused_qk_rope` exposes
    `q_out` and `k_out` from two ropes with the same op and no edge between
    them; which one is Q is not in the pair at all, it is in what the pair
    feeds — the attention score reads its query at position 0 and its keys
    at 1, and says so in its registration. A pattern node's `feeds` is
    checked against this.

    Read off the unfused graph. The identity belongs to the model's
    dataflow, and a fusion applied earlier replaces the score with a node
    that declares no roles.
    """

    consumers: Mapping[int, Tuple[Tuple[Any, int], ...]]
    _memo: Dict[int, FrozenSet[str]] = field(
        default_factory=dict, init=False, repr=False)

    @classmethod
    def of(cls, program: Any) -> "OperandRoles":
        while isinstance(program, FusedProgram):
            program = program.base
        consumers: Dict[int, List[Tuple[Any, int]]] = {}
        for node in program.nodes():
            for position, ref in enumerate(node.inputs_obj or ()):
                if ref.src is not None:
                    consumers.setdefault(ref.src.uid, []).append(
                        (node, position))
        return cls({uid: tuple(c) for uid, c in consumers.items()})

    def of_node(self, uid: int) -> FrozenSet[str]:
        if uid in self._memo:
            return self._memo[uid]
        roles: set = set()
        seen: set = set()
        todo = [uid]
        while todo:
            current = todo.pop()
            if current in seen:
                continue
            seen.add(current)
            for consumer, position in self.consumers.get(current, ()):
                declared = tuple(consumer.declaration.input_roles or ()) \
                    if consumer.declaration is not None else ()
                if not declared:
                    todo.append(consumer.uid)
                    continue
                if position < len(declared) and declared[position]:
                    roles.add(declared[position])
        self._memo[uid] = frozenset(roles)
        return self._memo[uid]


@dataclass(frozen=True)
class SeamEdge:
    """One writer a formal read resolves to across the seam between two
    iterations of a layer loop: `producer`'s `port` is what input `index`
    of the reader reads, at the iterations `pairs` names — each
    `(reader iteration, source occurrence)` one seam."""

    producer: int
    port: str
    pairs: FrozenSet[Tuple[Optional[int], Occurrence]]


@dataclass(frozen=True)
class Seams:
    """Where a formal of a layer template is written by the previous
    iteration, read off the walk's references (`Analysis.reference_table`):
    `(reader uid, input) -> SeamEdge` per writer, the iterations it writes
    for in its edge.

    The walk evaluates a template once and binds, beside each value an
    input reads, the occurrences that produced it at every iteration
    (`occurrence.Reference`). The residual a layer reads is the previous
    layer's exit (`Program.threads_loop`), so the norm that opens layer i+1
    and the add that closed layer i are one producer–consumer edge at
    iterations 1..c−1 of a segment, the previous segment's exit at its
    first, and the stack's last exit for the model-level reader after it.
    Nothing here is new: the edge is the walk's, and the matcher follows it
    as it follows a sibling edge (`_dag_bindings`).

    A seam whose two occurrences run on different pipeline stages is a cut,
    not a seam: the value is sent there, and the add runs where it was
    made. The stage is the walk's placement (`Rule.stage_of`), read here
    and asked of no caller."""

    edges: Mapping[Tuple[int, int], Tuple[SeamEdge, ...]]
    #: The walked node whose iterations a reader's runs are: the reader
    #: itself, or the reader a grafted cast reads for.
    readers: Mapping[Tuple[int, int], int] = field(default_factory=dict)
    #: `(writing leaf, iteration) -> the nodes reading that run inside its
    #: own iteration`, as the walk bound them (`Reference.local`).
    in_layer: Mapping[Tuple[int, Any], FrozenSet[int]] = field(
        default_factory=dict)

    def read_in_layer(self, uid: int, iteration: Any) -> FrozenSet[int]:
        """The nodes that read run `iteration` of `uid` inside its own
        iteration."""
        return self.in_layer.get((uid, iteration), frozenset())

    @classmethod
    def of(cls, program: Any, analysis: Any, nodes: Sequence[Any],
           graft: Any = None) -> "Seams":
        # The walk's bound references; a rewrite with no walk behind it (a
        # test's bare program) has no iteration to cross into.
        table = None if analysis is None else analysis.reference_table
        if table is None:
            return cls({}, {}, {})
        # Which pipeline stage each occurrence runs on is the walk's
        # placement (`Rule.stage_of`): a seam a cut separates is a hop, so
        # no caller can make one by forgetting to say where the cut is.
        stage_of = analysis.rule.stage_of(analysis)
        present = {node.uid for node in nodes}

        out: Dict[Tuple[int, int], Tuple[SeamEdge, ...]] = {}
        readers: Dict[Tuple[int, int], int] = {}
        for node in nodes:
            for index, ref in enumerate(node.inputs_obj or ()):
                if ref.src is not None:
                    continue
                key = (node.uid, index)
                if not table.covers(node.uid):
                    # A grafted cast reads what its first reader's input
                    # was bound to (`CastGraft.rewrite`).
                    key = (graft.inputs.get(key) if graft is not None
                           else None)
                    if key is None or not table.covers(key[0]):
                        continue
                if key[1] >= table.arity[key[0]]:
                    continue
                reference = table.at(*key)
                found: Dict[Tuple[int, str], set] = {}
                for it in sorted(program.occurrence_layers(key[0]),
                                 key=lambda i: (i is None, i)):
                    for source in reference.at(it):
                        if not program.threads_loop(key[0], source):
                            continue
                        written, port = source.occurrence, source.port
                        writer = program.by_uid(written.uid)
                        if writer is not None and writer.children:
                            # A layer whose exit is a component's port:
                            # the leaf that writes it (`_writing_leaves`).
                            leaf, leaf_port = program.output_leaf(
                                writer, port or "out")
                            written = Occurrence(leaf.uid, written.iteration)
                            port = leaf_port or "out"
                        if written.uid not in present:
                            continue
                        if stage_of(program, source.occurrence.uid,
                                    written.iteration) \
                                != stage_of(program, node.uid, it):
                            continue
                        found.setdefault((written.uid, port),
                                         set()).add((it, written))
                if found:
                    readers[(node.uid, index)] = key[0]
                    out[(node.uid, index)] = tuple(
                        SeamEdge(uid, port, frozenset(pairs))
                        for (uid, port), pairs in sorted(found.items()))
        # Which runs a node's own layer reads, as the walk bound them: a
        # local reference is a read of the same iteration.
        in_layer: Dict[Tuple[int, Any], set] = {}
        for node in nodes:
            if not table.covers(node.uid):
                # A node a pass grafted reads what its edge names in its own
                # iteration (it stands in its producer's scope), at the runs
                # it declares (`Program.occurrence_layers`: a pipeline hop
                # only at its cut).
                for ref in node.inputs_obj or ():
                    if ref.src is None:
                        continue
                    leaf = (program.output_leaf(ref.src, ref.port or "out")[0]
                            if ref.src.children else ref.src)
                    for it in program.occurrence_layers(node.uid):
                        in_layer.setdefault((leaf.uid, it), set()).add(
                            node.uid)
                continue
            for index in range(table.arity[node.uid]):
                reference = table.at(node.uid, index)
                if not reference.local:
                    continue
                for it in program.occurrence_layers(node.uid):
                    for source in reference.at(it):
                        written = source.occurrence.uid
                        writer = program.by_uid(written)
                        if writer is not None and writer.children:
                            written = program.output_leaf(
                                writer, source.port or "out")[0].uid
                        in_layer.setdefault((written, it), set()).add(
                            node.uid)
        return cls(out, readers, {key: frozenset(found)
                                  for key, found in in_layer.items()})

    def consumers(self) -> Dict[int, List[Tuple[int, str]]]:
        """`_consumers`' entries for the reads across a seam: a writer of
        the previous iteration is read by the formal's readers."""
        out: Dict[int, List[Tuple[int, str]]] = {}
        for (reader, _index), found in self.edges.items():
            for edge in found:
                out.setdefault(edge.producer, []).append((reader, edge.port))
        return out


@dataclass
class _Binding:
    """One partial binding of a pattern: the graph node per pattern node,
    the external operands, which side of a seam each pattern node is on
    (0 the reading iteration, 1 the previous one), and the seams crossed —
    the formal reads bound to a previous-iteration writer and the
    iteration pairs every one of them agrees on."""

    bound: Dict[str, Any] = field(default_factory=dict)
    external: Dict[str, Any] = field(default_factory=dict)
    side: Dict[str, int] = field(default_factory=dict)
    crossed: FrozenSet[Tuple[int, int]] = frozenset()
    pairs: Optional[FrozenSet[Tuple[Optional[int], Occurrence]]] = None

    def copy(self) -> "_Binding":
        return _Binding(dict(self.bound), dict(self.external),
                        dict(self.side), self.crossed, self.pairs)

    def across(self, key: Tuple[int, int], edge: SeamEdge
               ) -> Optional["_Binding"]:
        """This binding with the seam `key` bound to `edge`'s writer: the
        iterations it spans are those every crossed seam spans."""
        pairs = (edge.pairs if self.pairs is None
                 else self.pairs & edge.pairs)
        if not pairs:
            return None
        out = self.copy()
        out.crossed = self.crossed | {key}
        out.pairs = pairs
        return out

    @property
    def previous(self) -> FrozenSet[int]:
        """The members of the previous iteration."""
        return frozenset(node.uid for name, node in self.bound.items()
                         if self.side.get(name, 0))


def _dag_matches(pattern: Any, nodes: Sequence[Any],
                 scopes: Mapping[int, Any],
                 operands: OperandRoles,
                 edges: Optional[Mapping[int, Tuple]] = None,
                 views: Optional[ViewChains] = None,
                 ) -> List[Dict[str, Any]]:
    """`_dag_bindings`' member maps, within one iteration (no seams)."""
    return [binding.bound for binding in _dag_bindings(
        pattern, nodes, scopes, operands, edges, views)]


def _dag_bindings(pattern: Any, nodes: Sequence[Any],
                  scopes: Mapping[int, Any],
                  operands: OperandRoles,
                  edges: Optional[Mapping[int, Tuple]] = None,
                  views: Optional[ViewChains] = None,
                  seams: Optional[Seams] = None,
                  ) -> List[_Binding]:
    """Every occurrence of a declared node-and-edge subgraph.

    Anchored on the pattern's SINKS — the nodes no other pattern node
    consumes — and matched backwards along declared inputs, so each pattern
    node's producers are stated and a candidate either has them or does not.
    One sink is a chain or a fan-in; several sinks (`fused_qk_rope`'s q and k
    ropes) enumerate candidates per sink under one shared binding, which is
    where the external table earns its keep: `external.q_pe` and
    `external.k_pe` must resolve to DIFFERENT producers or the two slots
    would bind one rope twice.

    Every binding is confined to one scope — `(template, parent)` per member,
    all equal — because a fusion is one kernel launch and its operands live
    in one component instance. `_scopes` records the false positives this
    exists to prevent.

    A pattern node that declares `feeds` binds only a node whose output
    becomes that operand (`OperandRoles`), which is what fixes the two ropes
    to `q_rope` and `k_rope` rather than to the order they were met in —
    and not one whose output also becomes another operand some other node of
    the pattern `feeds`: a tensor that turns into both q and k tells the two
    slots apart no better than its op does. One member set found under two
    different bindings is refused: its port names would depend on that order.

    A pattern node declared `optional` may be absent: its reader then binds
    straight to the node's one internal input, and every non-optional node
    must still be bound. One plan thereby covers a kernel whose naive form
    has a step some models fold away (the indexer's head weights). An
    optional SINK that is absent ends the chain one step earlier: its
    internal input is anchored instead (a router with no routed-scaling
    multiply).

    An edge into a node whose quantised write commutes with the views it
    reads through (`views`, `ViewChains`) also binds the producer at the
    other end of those views: quantising after them is quantising before
    them. The views themselves are no pattern node; the rewrite takes them
    into the launch (`ViewChains.through`).

    An input that reads a formal of a layer template the previous iteration
    wrote (`Seams`) binds that writer as a producer, as a sibling edge
    would: the writer and what the pattern binds above it are the previous
    iteration's side of the match, confined to one scope of their own, and
    the binding records the iteration pairs it spans. One seam deep — the
    previous side follows no further seam.
    """
    declared = dict(pattern.nodes or {})
    if len(declared) < 2:
        # A one-node pattern is a rename, not a fusion: it matches every node
        # of that op anywhere in the model. `ParallelPatternForm` rejects the
        # same thing with `min_count >= 2` and calls it degenerate; the chain
        # form had no such check, so `fused_moe` — declared as a single
        # `linear` — matched seven plain projections in a DENSE Llama. The
        # three plans that do this are reachable from no framework binding,
        # which is the other half of the evidence that they are unfinished.
        return []
    consumed = {ref.split(".", 1)[0]
                for spec in declared.values()
                for ref in spec.inputs
                if not ref.startswith("external.")}
    sinks = sorted(name for name in declared if name not in consumed)
    required = {name for name, spec in declared.items() if not spec.optional}
    # The operands the pattern's `feeds` tell apart. A node whose output
    # becomes two of them (DeepSeek-V4's MTP `enorm` / `hnorm`, which feed the
    # whole block after them) is neither one, so it binds neither slot.
    fed = frozenset(spec.feeds for spec in declared.values() if spec.feeds)
    if not sinks:
        return []                       # cyclic: not a subgraph
    by_uid = {n.uid: n for n in nodes}
    crossing = {} if seams is None else seams.edges

    def _bind(pattern_name: str, node: Any, state: _Binding,
              side: int) -> List[_Binding]:
        spec = declared[pattern_name]
        if not spec.accepts_op(node.op):
            return []
        if spec.feeds is not None and (
                spec.feeds not in operands.of_node(node.uid)
                or operands.of_node(node.uid) & (fed - {spec.feeds})):
            return []
        if state.bound.get(pattern_name) not in (None, node):
            return []
        if state.side.get(pattern_name, side) != side:
            return []                   # one node, one iteration
        if any(n.uid == node.uid for k, n in state.bound.items()
               if k != pattern_name):
            return []                   # one graph node per pattern slot
        state = state.copy()
        state.bound[pattern_name] = node
        state.side[pattern_name] = side
        refs = list(spec.inputs)
        optional = list(spec.optional_inputs)
        actual = _producer_ids(node, edges)
        if len(actual) < len(refs) or len(actual) > len(refs) + len(optional):
            return []
        states = [state]
        for index, (ref, (producer, port)) in enumerate(zip(
                refs + optional[:len(actual) - len(refs)], actual,
                strict=True)):
            head, _, tail = ref.partition(".")
            following: List[_Binding] = []
            for current in states:
                if head == "external":
                    if current.external.get(tail, producer) != producer:
                        continue        # two operands claim one producer
                    current = current.copy()
                    current.external[tail] = producer
                    following.append(current)
                    continue
                found = _bind_edge(head, tail, producer, port, current, side)
                if not found:
                    root = None if views is None else views.root(node, index)
                    if root is not None:
                        found = _bind_edge(head, tail, root[0], root[1],
                                           current, side)
                if not found and side == 0:
                    for edge in crossing.get((node.uid, index), ()):
                        for across in _bind_edge(head, tail, edge.producer,
                                                 edge.port, current, 1):
                            joined = across.across((node.uid, index), edge)
                            if joined is not None:
                                found.append(joined)
                following.extend(found)
            states = following
            if not states:
                return []
        return states

    def _bind_edge(head: str, tail: str, producer: Any, port: str,
                   state: _Binding, side: int) -> List[_Binding]:
        """Bind the pattern edge `head.tail` to the graph edge
        `(producer, port)`. A node declared `optional` that the producer
        is not is read through: the edge binds to the node's own one input
        instead, and the node is absent from the match. That input may be
        the pattern's own external operand — a step the kernel folds in
        that stands on the launch's input (a router's gate temperature on
        the logits), absent where the checkpoint does not spell it — and
        the operand then binds to this producer."""
        if not isinstance(producer, int) or producer not in by_uid:
            return []
        if not tail or port == tail:
            found = _bind(head, by_uid[producer], state, side)
            if found:
                return found
        spec = declared[head]
        if not spec.optional or head in state.bound:
            return []
        through = spec.read_through()
        if through is None:
            return []
        through_head, _, through_tail = through.partition(".")
        if through_head == "external":
            if state.external.get(through_tail, producer) != producer:
                return []               # two operands claim one producer
            current = state.copy()
            current.external[through_tail] = producer
            return [current]
        return _bind_edge(through_head, through_tail, producer, port,
                          state, side)

    def _extend(index: int, state: _Binding) -> List[_Binding]:
        if index == len(sinks):
            if not required <= set(state.bound):
                return []
            # One launch, one scope per iteration it spans — the views a
            # member was read through included (`ViewChains.through`): each
            # is placed by its own outermost node, the one whose parent is
            # not itself a view of the chain.
            chain = (frozenset() if views is None
                     else views.through(tuple(state.bound.values())))
            for side in set(state.side.values()):
                placed = {scopes.get(n.uid)
                          for name, n in state.bound.items()
                          if state.side[name] == side}
                if side == 0:
                    placed |= {
                        scopes.get(uid) for uid in chain
                        if scopes.get(uid, (None, None))[1] not in chain}
                if len(placed) > 1:
                    return []
            return [state]
        return _anchor(sinks[index], index, state)

    def _anchor(name: str, index: int, state: _Binding) -> List[_Binding]:
        """Bind the pattern sink `name` to every candidate, then the next
        sink. An optional sink may also be absent: the chain then ends at
        its one internal input, anchored in its place — after the
        candidates WITH the sink, so the larger match is met first."""
        if name in state.bound:
            return _extend(index + 1, state)
        spec = declared[name]
        out: List[_Binding] = []
        taken = {n.uid for n in state.bound.values()}
        for node in nodes:
            if node.uid in taken or not spec.accepts_op(node.op):
                continue
            for found in _bind(name, node, state, 0):
                out.extend(_extend(index + 1, found))
        if spec.optional:
            (through,) = spec.internal_inputs()
            out.extend(_anchor(through.rsplit(".", 1)[0], index, state))
        return out

    matches = _extend(0, _Binding())
    # The members are what a fusion IS, so one member set is one match —
    # and it must bind one way. Two bindings of the same set put the port
    # names on whichever the enumeration met first.
    seen: Dict[FrozenSet[int], Dict[str, int]] = {}
    unique: List[_Binding] = []
    for match in matches:
        bound = match.bound
        key = frozenset(n.uid for n in bound.values())
        binding = {name: n.uid for name, n in bound.items()}
        if key not in seen:
            seen[key] = binding
            unique.append(match)
        elif seen[key] != binding:
            names = {n.uid: n.name for n in bound.values()}
            raise ValueError(
                f"fusion pattern binds {sorted(names.values())!r} two ways "
                f"({ {k: names[u] for k, u in seen[key].items()} !r} and "
                f"{ {k: names[u] for k, u in binding.items()} !r}); its "
                "ports would be named by match order. Declare `feeds:` on "
                "the pattern nodes, or the operand roles downstream.")
    return unique


def _parallel_matches(form: Any, nodes: Sequence[Any],
                      scopes: Mapping[int, Any],
                      program: Any = None,
                      edges: Optional[Mapping[int, Tuple]] = None
                      ) -> List[Dict[str, Any]]:
    """Maximal sibling sets: same op, same producers, one scope, none reading
    another.

    One match per set rather than one per permutation — the siblings are
    interchangeable, and enumerating orders would be `N!` matches describing the
    same fusion. The grouping key carries the alias IDENTITY where a producer
    is the enclosing scope's input (`q_a_proj` and `kv_a_proj` both read the
    block's `x` — same tensor, no uid), and the PARENT MODULE, because the
    kernels these schemes stand for are module wrappers: vLLM's
    `MergedColumnParallelLinear` / `QKVParallelLinear` merge the linears of
    one parent module only — the matcher keys its groups the same way and
    records why (the DSv3 router gate and the shared-expert projections all
    read `post_attention_layernorm`, and are separate kernel launches). The
    parent module is finer than the component tree: DSA's `indexer.wq_b` and
    `q_b_proj` share a component and a producer, and belong to different
    wrappers.
    """
    arity = len(form.shared_inputs or ())
    groups: Dict[Tuple, List[Any]] = {}
    for node in nodes:
        if not form.accepts_op(node.op or ""):
            continue
        ids = tuple(_producer_ids(node, edges))
        # The form declares its arity: a node with a different input count is
        # not an instance of the shape, whatever its op. Without this, two
        # sequential linears written with NO declared inputs (MiMo's
        # `visual.merger.mlp.0/.2`) carry the same empty producer key and
        # pass for siblings.
        if len(ids) != arity:
            continue
        # The parent is the one `_dag_matches` confines a binding to —
        # template and parent node, read off the tree — so both pattern
        # forms give one answer to "which module is this node in". A dotted
        # local name (`indexer.wq_b`) declares a submodule of that parent
        # with no node of its own; its leading segments say which.
        scope = scopes[node.uid]
        submodule = node.name.rpartition(".")[0]
        # An alias names the tensor its own call hands it: two calls of one
        # template (Step-3.7's tower on the global views and on the crops)
        # read two tensors under the one name.
        invocation = program.block_of(node.uid) if program is not None else None
        key = (scope, submodule, invocation, ids)
        groups.setdefault(key, []).append(node)

    out: List[Dict[str, Any]] = []
    lower = form.min_count
    upper = form.max_count
    for siblings in groups.values():
        uids = {n.uid for n in siblings}
        if any(p in uids for n in siblings for p, _ in _producers(n, edges)):
            continue                    # one reads another: not siblings
        if len(siblings) < lower:
            continue
        if upper is not None and len(siblings) > upper:
            continue
        ordered = sorted(siblings, key=lambda n: (n.name or "", n.uid))
        out.append({f"parallel.{i}": n for i, n in enumerate(ordered)})
    return out


class MatchAnswer(NamedTuple):
    """What a graph condition answers of one match: whether every part it
    could decide holds (`decided`), and the conjunction it could not — the
    extents the walk left laws in the workload's counts, each in its values
    (`domain.within`; true for none). The match holds where both do; a
    build decides the second with the entry's card keys as one decision
    (`Fusion.rewrite`, `domain.Answers`)."""
    decided: bool
    undecided: Any = sp.true

    @property
    def holds(self) -> bool:
        """Whether the match holds on the walk as it stands: the undecided
        part is taken as not holding."""
        return self.decided and self.undecided is sp.true

    @property
    def dependencies(self) -> FrozenSet[Dependency]:
        """The decision the walk took off what it did not fix, alone."""
        if not self.decided or self.undecided is sp.true:
            return frozenset()
        return frozenset([Dependency.of(self.undecided, False)])

    def __bool__(self) -> bool:
        # A two-field tuple is always true: a reader that tests the answer
        # rather than `holds` would admit every match.
        raise TypeError("a match answer is read by `holds`, not as a bool")


_REFUSED = MatchAnswer(False)


@dataclass(frozen=True)
class GraphCondition:
    """The part of a framework's dispatch condition the graph answers.

    A framework binding entry may say WHEN its kernel runs (`when:` in
    `framework_bindings/*.yaml`). The deployment answers some of it — a
    server flag, the activation dtype, the device — and the binding settles
    those before the rewrite. What is left is a fact of the model or of the
    matched subgraph, and this object asks it:

    * `architectures` — the framework's own dispatch key, the model class
      (`Program.architectures`): a kernel only one model class calls.
    * `excluded_architectures` — the same key, the other way round: a kernel
      every model class reaches through a shared layer except the ones that
      replace that layer with their own launches (sglang's DeepSeek-V4 class
      rotates q and the latent KV in two separate kernels and never calls
      the shared rotary embedding on the pair).
    * `head_dim` — the `dim` every matched rotation rotates over.
    * `rotation_covers_head` — each matched rotation's `dim` equals the `dim`
      of the matched node it reads: the rotation spans the whole head the
      norm before it normalised (no `rotary_dim` is passed).
    * `dims` — `(name, values)` pairs: every matched node whose walk bound
      the dim `name` (`Analysis.node_dims`, its own or its frame's) ran it at
      one of `values`, and at least one matched node bound it — a dim no
      member carries answers neither way. The fact a framework's kernel
      choice reads off the layer: a convolution's `dilation` (sglang's
      causal-conv kernel takes none), a DeepSeek-V4 attention layer's
      `compress_ratio` (sglang builds `C4Indexer` for 4 / 128 and
      `DeepseekV41Indexer` for 1 / 2), the step's verify width `n_verify`
      (1 is a step that does not speculate, `Workload.walked_as_number`; a
      kernel compiled for 2-8 verified tokens lists them). An extent the walk
      left a law in the workload's counts (the batch, a speculative verify
      width) is decided at no point of the walk: the entry does not bind,
      and the match states that decision (`MatchAnswer.dependencies`), so a
      reader where it holds asks another walk (`domain.WalkDomain`).
    * `phase` — the phase of the walk being rewritten (`Rule.phase`:
      prefill / decode / encode, `dims.PHASES`): a framework that runs one
      subgraph as a chunked kernel in prefill and as one recurrent launch
      in decode binds each launch to its phase. A walk whose rule names no
      phase (the identity rule) admits none.
    * `world_local` — `(world, dim, local_in)`: in the frame of every matched
      node that binds `dim` (at least one must), the walk's degree of rank
      group `world` (`Rule.world_degree`) divides its value, and — when
      `local_in` is not empty — the per-rank value (value / degree) is one
      of `local_in`. Empty `local_in` asks divisibility alone: sglang's
      grouped gated norm runs only while each rank holds whole groups
      (n_groups % tp_size == 0). A set asks the per-rank count a kernel was
      built for: vLLM's Kimi-K3 whole-mixer decode at 12 / 24 / 48 / 96
      local heads. `dim` is a symbol `world` may split
      (`dims.capabilities_of`).
    * `roles` — `{<pattern node>: [<role>, ...]}`: the role the spec declares
      (`Analysis.roles`, `roles.yaml`) for the node this match bound to that
      slot of the pattern is one of these. The same subgraph spelled by two
      modules a framework runs differently is told apart by it, and keyed to
      the node whose role carries the difference rather than to "some member":
      DeepSeek-V4.1 writes its indexer key (`k_norm`, `attention_indexer`) and
      its latent KV (`kv_norm`, `attention` / `attention_swa`) with the same
      norm → rope → re-join, and only those two norms differ — every slice and
      rotation around them is `attention` in both. A question about one named
      node also reads both ways, so each framework states positively which
      chain its kernel runs instead of one of them excluding the other.
    * `readers_eat` — an activation format (`arch/activation_formats/`): the
      tensor the match publishes as its primary output (`io_mapping.output`,
      node and port) has readers, and every one of them eats that format —
      `traffic.reader_format`, the same representations `traffic.derive`
      prices the reader's conversion from. A launch that writes its output
      already quantised, and that the framework picks only when every
      consumer takes that format, says so here (vLLM V4.1's
      `fused_q_kv_rmsnorm_quant`, deepseek_v41/common/ops/query_quant.py).

    * `block_reads_stream` — whether the BLOCK the match sits in declares a
      cross-layer stream read (`BlockGraph.reads`, carried as
      `BlockMeta.stream_reads`): the layer takes a value an earlier layer
      produced, outside its own inputs. It is what tells a SHIFTED sublayer
      schedule from a same-sublayer one where both spell the same arithmetic:
      DeepSeek-V4.1's hyper-connection block collapses the copies with the
      pre-mix the PREVIOUS sublayer published and declares `reads:
      [hc_pre_mix]`, while DeepSeek-V4's and GLM-5.3-Flash's blocks declare
      none and compute theirs in place. The frameworks dispatch on a config
      flag there (`hc_pre_from_prev_sublayer`), which this is the graph's
      statement of; a match with no block occurrence answers neither way.

    * `routed` — whether the match sits inside the dispatch zone, between a
      `permute` and its `combine` (`Program.node_is_routed`): every member
      routed (True) or none (False); a match that straddles the zone answers
      neither. A framework runs the routed experts inside its MoE layer and
      everything else through the module that builds it, so the same
      activation-and-mul is two different launches at the two sites —
      sglang's Kimi-K3 runs `SituAndMul` in its dense and shared MLPs, while
      its MoE runner applies the routed experts' SiTU itself. The fact is the
      graph's topology, not a role: `ffn_moe` names the MoE wrapper, which
      holds a shared expert too wherever the spec does not refine it.

    Empty fields ask nothing. `PROGRAM_FIELDS` are the ones the whole walk
    answers (`admits_program`); every other field asks a match.
    """

    #: The fields `admits_program` asks — the model class and the walk's
    #: phase — as opposed to a match's facts (`admits_match`). The one list
    #: of them: a caller with no match to ask (a primitive row's provider
    #: dispatch, `FrameworkBinding.dispatch_for`) may state only these.
    PROGRAM_FIELDS: ClassVar[Tuple[str, ...]] = (
        "architectures", "excluded_architectures", "phase")

    architectures: Tuple[str, ...] = ()
    excluded_architectures: Tuple[str, ...] = ()
    head_dim: Tuple[int, ...] = ()
    rotation_covers_head: Optional[bool] = None
    dims: Tuple[Tuple[str, Tuple[int, ...]], ...] = ()
    phase: Tuple[str, ...] = ()
    world_local: Optional[Tuple[str, str, Tuple[int, ...]]] = None
    readers_eat: Optional[str] = None
    roles: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    routed: Optional[bool] = None
    block_reads_stream: Optional[bool] = None

    def admits_program(
        self,
        program: AnalysisProgramSurface,
        analysis: Analysis,
        *,
        extra_architectures: FrozenSet[str] = frozenset(),
    ) -> bool:
        """The questions the whole walk answers: the model class, and the
        phase the walk ran (`analysis.rule.phase`). Asked of every walk the
        rewrite is applied to — a prefill walk and a decode walk are two
        walks, each rewritten on its own (`step_eval.Cell` per phase).

        `extra_architectures` adds deployment-supplied serving classes
        (`ServingDeployment.serve_as_architectures`) so counterfactual specs
        can opt into a framework's architecture-gated kernels without mutating
        `config["architectures"]`.
        """
        classes = set(program.architectures) | set(extra_architectures)
        return ((not self.architectures
                 or bool(set(self.architectures) & classes))
                and not set(self.excluded_architectures) & classes
                and (not self.phase or analysis.rule.phase in self.phase))

    def asks_program(self) -> bool:
        """Whether any of `PROGRAM_FIELDS` is stated."""
        return any(vars(self)[name] for name in self.PROGRAM_FIELDS)

    def admits_match(self, bound: Mapping[str, Any], analysis: Any,
                     output: Optional[Tuple[Any, str]] = None
                     ) -> "MatchAnswer":
        """`analysis` is the walk being rewritten. Its `node_dims` give the
        `dim` each node ran at, however the spec bound it — `dim: X`,
        `dims: {dim: X}`, or the enclosing component's frame — read alike
        for the rotation and for the node it reads; its rule gives the
        world degrees (`world_local`). A node grafted after the walk (an
        activation cast) ran at no spec dim and is not asked. `output` is the
        `(member, port)` the match publishes as its primary output
        (`readers_eat`)."""
        node_dims = analysis.node_dims
        members = {node.uid: node for node in bound.values()}
        if self.block_reads_stream is not None:
            blocks = {analysis.program.block_of(uid) for uid in members}
            blocks.discard(None)
            if not blocks:
                return _REFUSED            # no block: answers neither way
            reads = {bool(analysis.program.blocks[b].meta.stream_reads)
                     for b in blocks}
            if reads != {self.block_reads_stream}:
                return _REFUSED
        if self.routed is not None and {
                analysis.program.node_is_routed(node)
                for node in members.values()} != {self.routed}:
            return _REFUSED
        if self.readers_eat is not None and not self._readers_eat(
                output, members, analysis):
            return _REFUSED
        for name, allowed in self.roles:
            asked = bound.get(name)
            if asked is None:
                raise ValueError(
                    f"a binding asks the role of pattern node {name!r}, "
                    f"which this match does not bind")
            if analysis.roles.values.get(asked.uid) not in allowed:
                return _REFUSED
        if self.world_local is not None:
            world, dim, local_in = self.world_local
            degree = analysis.rule.world_degree(world)
            values = [int(value_of(node_dims[node][dim]))
                      for node in members.values()
                      if dim in node_dims.get(node, ())]
            if not values or any(v % degree for v in values):
                return _REFUSED
            if local_in and any(v // degree not in local_in for v in values):
                return _REFUSED
        undecided: List[Tuple[Any, Tuple[int, ...]]] = []
        for name, values in self.dims:
            ran = [value_of(node_dims[node][name]) for node in members.values()
                   if name in node_dims.get(node, ())]
            if not ran:
                return _REFUSED
            for law in ran:
                if varies(law):
                    undecided.append((law, tuple(values)))
                elif law not in values:
                    return _REFUSED
        for node in members.values():
            spec = OP_REGISTRY.get(node.op)
            if spec is None or not spec.rotary_position_axes:
                continue
            width = node_dims[node].get("dim")
            if self.head_dim and width not in self.head_dim:
                return _REFUSED
            if self.rotation_covers_head is not None:
                read = [members[ref.src.uid] for ref in node.inputs_obj
                        if ref.src is not None and ref.src.uid in members]
                widths = [node_dims[r].get("dim") for r in read]
                if width is None or not widths or None in widths:
                    return _REFUSED        # unknown answers neither way
                if all(w == width for w in widths) != self.rotation_covers_head:
                    return _REFUSED
        return MatchAnswer(True, within(undecided))


    def _readers_eat(self, output: Optional[Tuple[Any, str]],
                     members: Mapping[int, Any], analysis: Any) -> bool:
        """Every walked kernel outside the match that reads the output
        tensor (that node, that port) eats the `readers_eat` format; False
        with no reader (unknown answers neither way)."""
        if output is None:
            return False
        node, port = output
        wanted = ACTIVATION_FORMATS[self.readers_eat]
        edges = Edges(analysis)
        readers = [
            reader for reader in analysis.program.walked_nodes()
            if reader.op and not reader.children
            and reader.uid not in members and edges.covers(reader)
            and any(src is not None and src.uid == node.uid
                    and read_port == port
                    for index in range(len(reader.inputs_obj or ()))
                    for src, read_port in edges.reads(reader, index))]
        return bool(readers) and all(
            reader_format(analysis, reader) == wanted for reader in readers)


def pattern_matches_program(
    scheme: Any,
    program: AnalysisProgramSurface,
    *,
    crosses: Optional[str] = None,
) -> bool:
    """Whether `scheme.naive_pattern` has at least one structural match in
    `program`'s walked graph (ignoring `when:` deployment/architecture/card
    gates)."""
    pattern = scheme.naive_pattern
    nodes = [n for n in program.walked_nodes() if n.op and not n.children]
    walked_ops = {n.op for n in nodes}
    if pattern.parallel is not None:
        if not any(pattern.parallel.accepts_op(op) for op in walked_ops):
            return False
    else:
        for spec in pattern.nodes.values():
            if not spec.optional and not any(
                spec.accepts_op(op) for op in walked_ops
            ):
                return False
    if crosses is not None:
        view = BoundaryView.of(program, nodes)
        nodes, scopes, edges = view.leaves, view.scopes, view.edges
    else:
        scopes, edges = _scopes(program), None
    if pattern.parallel is not None:
        return bool(_parallel_matches(
            pattern.parallel, nodes, scopes, program, edges))
    return bool(_dag_bindings(
        pattern, nodes, scopes, OperandRoles.of(program), edges))
