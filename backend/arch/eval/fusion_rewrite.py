"""Fusion rewrite and analysis rebasing.

``fusion`` remains the compatibility facade.  This module owns applying a
matched fusion: scheme and framework transforms, match reporting, fused-tree
materialization, and carrying shapes and analysis layers across a rewrite.
It consumes the matching owner and does not import the facade.
"""
from __future__ import annotations

from backend.arch.ops import (
    OP_REGISTRY, ShapeKind, attention_kernel, repeats_input,
)

from dataclasses import dataclass, field
from typing import (
    Any, Dict, FrozenSet, List, Mapping, Optional, Protocol, Sequence, Tuple,
)

import sympy as sp

from .fusion_order import refuse_tied_preemption
from .analysis import Analysis, OwnCopies
from .cache import cached_node_uids, state_carrier_uids
from .dim import where
from .launch import FusedNode
from .fusion_program import FusedProgram, routed_span
from .analysis_surface import AnalysisProgramSurface
from .domain import Answers, Dependency, WalkDomain
from .layer import Layer, Rewrite
from .program_structure import ResolvedSpecSource
from .program_surface import ProgramSurface
from ..spec_tree import PublishedSpecIRTree
from .fusion_matching import (
    BoundaryView, CROSSES, GraphCondition, MatchAnswer, OperandRoles, Seams,
    ViewChains, _Binding, _Runs, _boundary_outputs, _consumers,
    _dag_bindings, _external_inputs, _input_ports, _named_member,
    _parallel_matches, _scopes, _walked_output,
)
from .values import Cost, Moved, Shape, product


class MaterializationSource(Protocol):
    """The source tree and authored declarations materialization copies."""

    ir: PublishedSpecIRTree
    resolved: ResolvedSpecSource


def _tree_high_water(program: Any) -> int:
    """The next uid the program's tree would hand out. `SpecIRTree.make_node`
    allocates from this counter, so a fused uid at or above it cannot collide
    with a node the tree holds — which is what lets `materialize_tree` mint
    the tree's copy of a fused node under the uid the rewrite already chose.
    The walked nodes alone are not enough: the tree also holds nodes this
    schedule never walks."""
    return int(program.ir.next_uid)


def _exposed_ports(pattern: Any, bound: Mapping[str, Any]
                   ) -> Dict[int, FrozenSet[str]]:
    """Member uid → the ports of ITS OWN output that the fused node
    re-exports, read off `io_mapping`'s targets (`post: split.post` exposes
    `split`'s `post`). The fused node's port NAME is the mapping's key; this
    is the other half, the origin port a reader outside the match asks for."""
    out: Dict[int, set] = {}
    for target in pattern.io_mapping.values():
        head, _, origin = str(target).partition(".")
        if head == "external":
            continue
        name = pattern.port_node(head, bound)
        if name is None:
            continue
        out.setdefault(bound[name].uid, set()).add(origin or "out")
    return {uid: frozenset(ports) for uid, ports in out.items()}


@dataclass(frozen=True)
class Fusion:
    """One fusion scheme, as a `GraphTransform`.

    `closure` is not optional rigour: a match may only absorb a node whose every
    consumer is inside the match or is exposed as a fused output port. The
    naive `add` in `fused_add_rmsnorm` has TWO consumers — the `rmsnorm` beside
    it and the NEXT block's add — and the scheme exposes it as `residual_out`
    for exactly that reason. Absorbing it silently would cut the residual.
    """

    scheme_name: str
    scheme: Any
    #: When the framework runs the kernel, as far as the graph answers it.
    #: None: whenever the pattern matches.
    condition: Optional[GraphCondition] = None
    #: The widest boundary this framework's launch spans (`crosses:` in the
    #: binding entry; `BoundaryView`). None: one component instance, as
    #: every plan matched before boundary-crossing kernels existed.
    crosses: Optional[str] = None
    #: The part of the condition a card answers, as a predicate over the
    #: card's variables (the binding's `card_predicate`); true for none. It
    #: is decided per match whose graph part held, with what the walk left
    #: undecided, through the build's answerer (`rewrite`).
    card: Any = sp.true
    #: Extra model classes the deployment opts into serving as
    #: (`ServingDeployment.serve_as_architectures`), passed into
    #: `GraphCondition.admits_program` alongside `program.architectures`.
    extra_architectures: FrozenSet[str] = frozenset()

    @classmethod
    def named(cls, scheme_name: str, schemes: Mapping[str, Any],
              condition: Optional[GraphCondition] = None,
              crosses: Optional[str] = None,
              card: Any = sp.true,
              extra_architectures: FrozenSet[str] = frozenset()) -> "Fusion":
        # The scheme registry lives in `backend/inference/fusion_plans`;
        # this package must not import it, so the caller passes it in.
        scheme = schemes.get(scheme_name)
        if scheme is None:
            raise KeyError(
                f"unknown fusion scheme {scheme_name!r}; "
                f"declared schemes: {sorted(schemes)}")
        if scheme.output_dtype and scheme_name in OP_REGISTRY:
            # A registered op states its output width once, on the op
            # (`OpSpec.output_dtype`), and the fused node
            # carries that registration; a plan restating it is a second
            # statement of one fact.
            raise ValueError(
                f"fusion scheme {scheme_name!r} states `output_dtype` for a "
                f"registered op; its width is the op's declaration")
        if crosses is not None and crosses not in CROSSES:
            raise ValueError(
                f"fusion scheme {scheme_name!r}: `crosses: {crosses!r}` is "
                f"not a boundary; declared: {list(CROSSES)}")
        return cls(scheme_name, scheme, condition, crosses, card,
                   frozenset(extra_architectures))

    def rewrite(self, program: AnalysisProgramSurface, analysis: Analysis,
                local_shapes: Optional[Layer[Shape]] = None,
                graft: Optional[Rewrite] = None,
                answers: Optional[Answers] = None
                ) -> Tuple[AnalysisProgramSurface, Rewrite]:
        """`analysis` is the walk `program` was evaluated in; a graph
        condition reads the dims each matched node ran at from it.
        `local_shapes` is its per-rank shape layer, which a distributed
        walk's caller materialises (`ViewChains.of`). `graft` is the
        rewrite that made `program` (before any fusion) from the walked
        graph — the serving graph's casts on edges no node writes
        (`inference.CastGraft.rewrite`) — None for none. `answers` is the
        build's recording answerer, over the card's environment. Without
        one, an answerer over no environment: an entry with no card keys
        decides as before, and one with card keys is refused (`Answers`
        binds no card variable) — a caller that holds a card passes it."""
        answers = Answers({}) if answers is None else answers
        if (self.condition is not None
                and not self.condition.admits_program(
                    program, analysis,
                    extra_architectures=self.extra_architectures)):
            return program, Rewrite()
        pattern = self.scheme.naive_pattern
        # The kernels the walk ran: a stack this program does not walk (an
        # encoder, in the language model's step) has nothing to fuse.
        nodes = [n for n in program.walked_nodes()
                 if n.op and not n.children]
        # A boundary-crossing entry matches over the view instead
        # (`BoundaryView`): wrapper producers resolved to the leaf that
        # writes the port, and the block occurrence as the scope.
        view = (None if self.crosses is None
                else BoundaryView.of(program, nodes))
        if view is not None:
            nodes, scopes, edges = view.leaves, view.scopes, view.edges
        else:
            scopes, edges = _scopes(program), None
        is_parallel = pattern.parallel is not None
        views = (None if is_parallel
                 else ViewChains.of(program, analysis, local_shapes, graft))
        # The seams a binding may cross: a formal a layer reads, written by
        # the iteration before it (`Seams`). A parallel form groups siblings
        # of one iteration and crosses none.
        seams = (Seams({}, {}, {}) if is_parallel
                 else Seams.of(program, analysis, nodes, graft))
        matches = ([_Binding(bound=bound) for bound in _parallel_matches(
                       pattern.parallel, nodes, scopes, program, edges)]
                   if is_parallel
                   else _dag_bindings(pattern, nodes, scopes,
                                      OperandRoles.of(program), edges, views,
                                      seams))
        # Per match whose graph part held, one decision: the entry's card
        # keys with what the walk left undecided, through the build's
        # answerer — where an environment takes it otherwise, a reader asks
        # another walk (`WalkDomain`).
        taken: List[Dependency] = []
        if self.condition is not None or self.card is not sp.true:
            head, _, port = str(pattern.io_mapping.get("output", "")
                                ).partition(".")
            kept = []
            for match in matches:
                answer = (MatchAnswer(True) if self.condition is None
                          else self.condition.admits_match(
                              match.bound, analysis,
                              output=_walked_output(pattern, match.bound,
                                                    head, port)))
                if not answer.decided:
                    continue
                truth, dependency = answers.decision(
                    sp.And(self.card, answer.undecided))
                if dependency is not None:
                    taken.append(dependency)
                if truth:
                    kept.append(match)
            matches = kept
        domain = WalkDomain.of(taken)
        if not matches:
            return program, Rewrite(domain=domain)

        consumers = _consumers(nodes, edges)
        for producer, readers in seams.consumers().items():
            consumers.setdefault(producer, []).extend(readers)
        origins: Dict[int, Tuple[int, ...]] = {}
        fused: List[FusedNode] = []
        absorbed: set = set()
        inputs: Dict[Tuple[int, int], Tuple[int, int]] = {}
        # The iterations each node still runs at on its own (`_Runs`), and
        # each launch's (`Rewrite.taken`, `Rewrite.homes`).
        runs = _Runs.of(program)
        taken: Dict[int, Mapping[int, Mapping[Any, Any]]] = {}
        homes: Dict[int, int] = {}
        # A fresh uid past every node of the graph, walked or not: an encode
        # walk's nodes are not the graph's last. It must also clear the
        # TREE's high-water mark: `materialize_tree` asks the tree for each
        # replacement's uid and checks it against the one the rewrite chose,
        # and a tree can hold uids this program does not show — a decode
        # walk's spliced variants leave gaps that `program.nodes()` never
        # reaches. Taking the larger of the two keeps one authority.
        next_uid = max(
            max((n.uid for n in program.nodes()), default=0) + 1,
            _tree_high_water(program))

        for match in matches:
            bound = match.bound
            # The views a quantised member was read through join the launch
            # (`ViewChains`): they are members, priced at nothing as every
            # view is, and the launch writes the tensor they re-index.
            chain = (frozenset() if views is None
                     else views.through(tuple(bound.values())))
            # A view-only wrapper goes with its leaves: every reader of
            # it is in the chain (`TensorReaders.only`), so leaving it
            # would leave an empty component reading the launch.
            inside = {n.uid for n in bound.values()} | set(chain)
            if inside & absorbed:
                continue                # overlapping matches: first wins
            # A parallel fusion re-exports every sibling's output
            # positionally (`output_0..N`, consumers rewired by sort order —
            # the scheme's own contract), so an outside consumer is the
            # NORMAL case, not a cut edge; closure applies to pattern forms
            # whose absorbed intermediates genuinely disappear.
            if not is_parallel and not self._closed(
                    bound, inside, consumers,
                    self._exposed_names(pattern, bound),
                    ports=(_exposed_ports(pattern, bound)
                           if view is not None else None)):
                continue
            took = runs.take(match, tuple(sorted(inside)), seams)
            if took is None:
                continue
            # The home first: every layer that takes a launch's value from
            # one origin (`_first`: its frame, its definitions) takes it
            # from the origin the launch runs with, as `block_of` does.
            members = (took.home, *(uid for uid in sorted(inside)
                                    if uid != took.home))
            member_nodes = tuple(bound.values())
            sink, _exposed = _boundary_outputs(member_nodes, consumers)
            ordered_members = tuple(sorted(member_nodes, key=lambda n: n.uid))
            # A member's SECONDARY output the plan publishes (`post:
            # split.post`), keyed by the member and its port: the main
            # output keeps its place in `output_ports`.
            secondary_ports: Dict[Tuple[int, str], str] = {}
            if is_parallel:
                output_ports = {
                    member.uid: f"output_{index}"
                    for index, member in enumerate(sorted(
                        ordered_members,
                        key=lambda n: (
                            n.display_path or n.name or "",
                            n.uid,
                        ),
                    ))
                }
            else:
                output_ports = {}
                for port_name, target in pattern.io_mapping.items():
                    pattern_name, _, origin_port = str(target).partition(".")
                    if pattern_name == "external":
                        continue
                    pattern_name = pattern.port_node(pattern_name, bound)
                    if pattern_name is None:
                        continue
                    published = "" if port_name == "output" else str(port_name)
                    if origin_port in ("", "out"):
                        output_ports[bound[pattern_name].uid] = published
                    else:
                        secondary_ports[(bound[pattern_name].uid,
                                         origin_port)] = published
            # The widths the plan declares, keyed as `output_ports` names
            # the ports; a declared port this match did not bind is a plan
            # whose topology and width contract disagree.
            output_dtype = {("" if port == "output" else port): dtype
                            for port, dtype in self.scheme.output_dtype.items()}
            missing = sorted(set(output_dtype) - set(output_ports.values())
                             - set(secondary_ports.values()))
            if missing:
                raise ValueError(
                    f"fusion scheme {self.scheme_name!r} declares an "
                    f"output_dtype for port(s) {missing} that this match "
                    f"does not write")
            primary = next(
                (uid for uid, port in output_ports.items() if not port),
                None,
            )
            if primary is not None:
                sink = primary
            named = (sink if sink is None or is_parallel
                     else _named_member(pattern, bound, sink))
            anchor = (
                program.by_uid(named) if named is not None
                else ordered_members[0]
            )
            if is_parallel:
                anchor = sorted(
                    ordered_members,
                    key=lambda n: (
                        n.display_path or n.name or "",
                        n.uid,
                    ),
                )[0]
            sink_node = (
                program.by_uid(named) if named is not None else None
            )
            external = _external_inputs(
                member_nodes, _input_ports(pattern, bound),
                pattern.input_ports(), pattern.shared_ports, edges, chain,
                match.crossed)
            inputs.update(((next_uid, position), (member, index))
                          for position, (member, index, _ref, _ports)
                          in enumerate(external))
            previous = match.previous
            refs = tuple(ref for _m, _i, ref, _p in external)
            operand_ports = tuple(ports for _m, _i, _r, ports in external)
            if previous:
                # A launch across a seam stands in the reading iteration and
                # reads, on the graph, the formal it read there: what the
                # previous iteration's members read is each position's
                # `Rewrite.inputs`, as for any input no node of this graph
                # writes (`cache.Edges.reads`). An edge drawn to the previous
                # iteration's nodes would close a cycle in the template.
                (formal,) = {
                    tuple(program.by_uid(uid).inputs_obj)[index].external_sid
                    for uid, index in match.crossed}
                # Each is a tensor of its own the loop carries across the
                # seam — vLLM's `hidden_states` and `residual` — and enters
                # the drawn layer through the formal (`InputRef.crosses`):
                # that is the edge a graph draws. Its `external_sid` is the
                # tensor's identity, one per carried tensor (one name for
                # two would be one block input of two sizes), an opaque key
                # no reader parses.
                refs = tuple(
                    ref.retarget(
                        src=None,
                        external_sid=(
                            f"{formal}:{ref.src.display_path or ref.src.name}"
                            if ref.src is not None
                            else ref.external_sid),
                        grafted=True, crosses=formal)
                    if member in previous else ref
                    for (member, _i, ref, _p) in external)
            name = anchor.name
            display_path = anchor.display_path or anchor.name or ""
            if previous:
                # Named for the seam it spans: the reading member may keep
                # runs of its own (the norm that opens a stack), and one
                # reader can close two seams — the layer before it in its
                # own template, and the last layer of the template before
                # (DeepSeek-V3's dense → MoE junction) — so the reader's
                # name alone would be two rows' name.
                writers = {program.by_uid(uid).template or ""
                           for uid in previous}
                (writer,) = writers
                suffix = ("__seam" if writer == (anchor.template or "")
                          else f"__seam@{writer or 'model'}")
                name, display_path = name + suffix, display_path + suffix
            node = FusedNode(
                uid=next_uid, op=self.scheme_name, origins=members,
                name=name,
                role=sink_node.role if sink_node is not None else None,
                template=anchor.template or "",
                display_path=display_path,
                stack_name=anchor.stack_name or "",
                component_path=tuple(anchor.component_path or ()),
                component_scope=anchor.component_scope,
                boundary_role=anchor.boundary_role,
                ports={k: (n.uid, "out") for k, n in bound.items()},
                output_ports=output_ports,
                secondary_ports=secondary_ports,
                inputs_obj=refs,
                sink=sink,
                previous_iteration=previous,
                home_uid=took.home,
                operand_ports=operand_ports,
                # Its plan's answer (`NaivePattern.collective`): one fact,
                # which the signatures that measure the launch read too.
                is_comm_op=pattern.collective(),
                in_dispatch_zone=routed_span(program, member_nodes),
                # The fused op's own output contract (`allocates_output` of
                # its plan): this launch writes a buffer of its own.
                allocates_output=bool(self.scheme.allocates_output),
                merges_siblings=is_parallel,
                output_scale_tile=(
                    (self.scheme.output_scale_tile["rows"],
                     self.scheme.output_scale_tile["groups"])
                    if self.scheme.output_scale_tile else None),
                output_dtype=output_dtype)
            fused.append(node)
            origins[next_uid] = members
            absorbed |= runs.commit(took)
            taken[next_uid] = took.by_member
            homes[next_uid] = took.home
            next_uid += 1

        if not fused:
            return program, Rewrite(domain=domain)
        # `dropped` is not redundant with `origins`: `origins` says where a NEW
        # node's value comes from, `dropped` says which old ones stop existing.
        # Leaving it empty keeps the absorbed nodes in every layer alongside the
        # node that replaced them, which double-counts any consumer that sums
        # leaves.
        rewrite = Rewrite(origins=origins, dropped=frozenset(absorbed),
                          inputs=inputs, taken=taken, homes=homes,
                          domain=domain)
        return (FusedProgram(base=program, fused=tuple(fused),
                             absorbed=frozenset(absorbed), rewrite=rewrite),
                rewrite)

    # -- closure ---------------------------------------------------------

    @staticmethod
    def _exposed_names(pattern: Any,
                       bound: Optional[Mapping[str, Any]] = None
                       ) -> FrozenSet[str]:
        """Pattern-node names whose output the fused op re-exports, so a
        consumer outside the match still has something to read. In one match
        (`bound`), a port naming an absent optional sink exposes the node it
        falls through to (`NaivePattern.port_node`)."""
        out: set = set()
        for target in pattern.io_mapping.values():
            head, _, _ = str(target).partition(".")
            if head == "external":
                continue
            name = head if bound is None else pattern.port_node(head, bound)
            if name is not None:
                out.add(name)
        return frozenset(out)

    @staticmethod
    def _closed(bound: Mapping[str, Any], inside: FrozenSet[int],
                consumers: Mapping[int, List[Tuple[int, str]]],
                exposed: FrozenSet[str],
                ports: Optional[Mapping[int, FrozenSet[str]]] = None) -> bool:
        """Whether every edge leaving the match has somewhere to land.

        `ports` is given for a boundary-crossing match, where one member can
        write several tensors: then the test is per port — an outside reader
        of a port the fused node exposes is fine, one of any other port is a
        cut edge. Without it the test is per member, as it was before a plan
        could cross a component (`hc_split_sinkhorn`'s `pre` is read inside
        `hc_pre` and its `post` / `comb` outside, and the two answers differ)."""
        for pattern_name, node in bound.items():
            if ports is None and pattern_name in exposed:
                continue
            allowed = frozenset() if ports is None else ports.get(node.uid,
                                                                  frozenset())
            for consumer, port in consumers.get(node.uid, ()):
                if consumer in inside:
                    continue
                if ports is None or port not in allowed:
                    return False
        return True


@dataclass(frozen=True)
class Framework:
    """The fusions one serving framework actually has, applied in order.

    A `Fusion` is never applied on its own: which kernels exist is a property of
    the framework, and `framework_bindings/<framework>.yaml` is where that
    is declared — each entry anchored to real source
    (`vllm.v1.attention.backends.flash_attn.FlashAttentionImpl`). The vLLM
    binding's own comment records `gated_act_ffn` being REMOVED because vLLM
    ships no such kernel and "the mega-fusion was hiding intermediate HBM
    materialization that vLLM actually performs" — which is exactly the error
    applying plans from the registry directly would reintroduce.

    Order is the binding's, already sorted by `match_order` at load
    time so a generic scheme cannot preempt a larger pattern that contains it.
    """

    name: str
    fusions: Tuple[Fusion, ...] = ()
    #: The card the caller names beside the binding, as the environment a
    #: rewrite with no answerer of its own asks (`inference.
    #: framework_bindings.CardEnvironment`).
    card: Mapping[str, Any] = field(kw_only=True)

    @classmethod
    def of(cls, binding: Any, schemes: Mapping[str, Any],
           card: Mapping[str, Any]) -> "Framework":
        """From a binding OBJECT the caller already holds, plus the scheme
        registry the caller holds alongside it. Both live in `inference`
        (`framework_bindings` / `fusion_plans`); this package never imports
        the registries, so the caller — pipeline, a test — passes them in.

        `binding.dispatched()` is the binding's answer for its deployment:
        `(scheme, GraphCondition | None, crosses, card predicate)` in
        specificity-sorted order, an entry whose server flag or activation
        dtype the deployment does not satisfy already left out; the card
        keys stay a predicate the rewrite decides per match. The kernel name
        and its source anchor are evidence about the framework rather than
        about the graph, so only the scheme and the condition come here.
        `card` is the card the rewrite runs on (an environment over the card
        variables, `inference.framework_bindings.CardEnvironment`; its
        `UNKNOWN_CARD` for none) — named by the caller, never carried by the
        binding, and never defaulted here: this package does not know what
        "no card" binds the card variables to.
        """
        extra_archs = frozenset(binding.deployment.serve_as_architectures)
        return cls(binding.framework,
                   tuple(Fusion.named(op, schemes, condition, crosses, gated,
                                      extra_architectures=extra_archs)
                         for op, condition, crosses, gated
                         in binding.dispatched()),
                   card=card)

    def rewrite(self, program: AnalysisProgramSurface, analysis: Analysis,
                local_shapes: Optional[Layer[Shape]] = None,
                graft: Optional[Rewrite] = None,
                answers: Optional[Answers] = None
                ) -> Tuple[AnalysisProgramSurface, Rewrite]:
        """Every fusion in turn. `answers` is the build's recording answerer
        (`domain.Answers`); none asks the card `of` was named."""
        answers = Answers(self.card) if answers is None else answers
        rewrite = Rewrite()
        for index, fusion in enumerate(self.fusions):
            refuse_tied_preemption(self.name, self.fusions, index, program,
                                   analysis, local_shapes, graft, answers.env)
            program, step = fusion.rewrite(program, analysis, local_shapes,
                                           graft, answers)
            rewrite = rewrite.then(step)
        return program, rewrite


def fusion_matches(source: Any, program: Any, rewrite: Rewrite,
                   schemes: Mapping[str, Any]) -> Tuple[dict, ...]:
    """Final reporting rows for a framework rewrite.

    Matching and value transport stay UID-keyed. Aggregation ids are rendered
    only here, at the delivery boundary that needs them. `schemes` is the
    caller's registry (see `Fusion.named`).
    """
    rows = []
    for node in program.nodes():
        if not isinstance(node, FusedNode):
            continue
        origins = rewrite.sources(node.uid)
        members = []
        for uid in origins:
            origin = source.by_uid(uid)
            if origin is not None:
                members.append(origin.aggregation_id)
        scheme = schemes.get(node.op)
        pattern = scheme.naive_pattern if scheme is not None else None
        rows.append({
            "fused_op": node.op,
            "fused_uid": node.uid,
            "fused_aggregation_id": node.aggregation_id,
            "matched_uids": tuple(origins),
            "matched_aggregation_ids": tuple(members),
            # Every absorbed member the replacement exposes, primary as
            # well as named secondary ports; renderers use this to retarget
            # pre-fusion refs that now name a child of another compound.
            "absorbed_output_ports": tuple(
                (source.by_uid(uid).aggregation_id, port)
                for uid, port in node.output_ports.items()
            ),
            # A member's secondary output the launch publishes, with the
            # origin port a pre-fusion ref names it by (`split.post`).
            "absorbed_secondary_ports": tuple(
                (source.by_uid(uid).aggregation_id, origin, port)
                for (uid, origin), port in node.secondary_ports.items()
            ),
            "is_parallel": bool(
                pattern is not None and pattern.is_parallel()
            ),
            # A launch across a seam: the members that ran a layer earlier,
            # and those it took only some runs of — each keeps a row of its
            # own beside the launch (`Rewrite.taken`).
            "previous_iteration_aggregation_ids": tuple(
                source.by_uid(uid).aggregation_id
                for uid in sorted(node.previous_iteration)),
            "kept_aggregation_ids": tuple(
                source.by_uid(uid).aggregation_id for uid in origins
                if rewrite.partly(uid)),
        })
    return tuple(rows)


def materialize_tree(source: MaterializationSource, program: ProgramSurface,
                     rewrite: Rewrite) -> Any:
    """Render a fused program as a ``SpecIRTree`` for graph delivery.

    This is a structural projection of the rewrite. It creates no evaluated
    result objects and performs no matching of its own.
    """
    import copy

    tree = copy.deepcopy(source.ir)
    if rewrite.is_identity():
        return tree

    def walk():
        def visit(node):
            yield node
            for child in node.children or ():
                yield from visit(child)
        for root in tree.top_level:
            yield from visit(root)
        for _meta, roots in tree.blocks:
            for root in roots:
                yield from visit(root)

    copied = {node.uid: node for node in walk()}
    fused_nodes = [
        node for node in program.nodes() if isinstance(node, FusedNode)
    ]
    model_inputs = source.resolved.spec.model_inputs

    def published_output_kinds(fused: Any) -> Tuple[Tuple[str, str], ...]:
        """The kinds a launch's named output ports publish.

        The port names come from the rewrite; the kind is the origin node's
        output contract. A fusion changes which launch writes an edge, not
        what that edge carries, so materializing the tree keeps the origin's
        answer instead of leaving the named port unstated.
        """
        kinds: Dict[str, str] = {}
        for uid, port in fused.output_ports.items():
            if not port:
                continue
            kind = copied[uid].produced_kind(model_inputs)
            if kind is not None:
                kinds[port] = kind
        for (uid, origin_port), port in fused.secondary_ports.items():
            if not port:
                continue
            kind = copied[uid].produced_kind(model_inputs, origin_port)
            if kind is not None:
                kinds[port] = kind
        return tuple(sorted(kinds.items()))

    replacements: Dict[int, Any] = {}
    absorbed_by: Dict[int, int] = {}
    leaving: set = set()

    def descends_from(node: Any, roots: Sequence[Any]) -> bool:
        while node is not None:
            if any(root.uid == node.uid for root in roots):
                return True
            node = node.parent
        return False

    def ancestors(uid: int) -> List[Any]:
        """The nodes above `uid`, outermost first."""
        out: List[Any] = []
        node = copied[uid].parent
        while node is not None:
            out.append(node)
            node = node.parent
        return out[::-1]

    def root_siblings(origins: set) -> Tuple[list, Any]:
        """Where the launch stands: among the children of its members'
        lowest common ancestor, or — where no node is above them all — in
        the one root list (the model's top level, or a block's roots) they
        all descend from. A launch whose members sit in one component stands
        in it (`FusedNode.component_path` says the same); one over several
        component instances of a layer stands at the block's level, and its
        members leave the wrappers they were in."""
        common = None
        for level in zip(*(ancestors(uid) for uid in origins),
                         strict=False):
            if any(node.uid != level[0].uid for node in level):
                break
            common = level[0]
        if common is not None:
            return common.children, common
        for roots in (tree.top_level, *(roots for _m, roots in tree.blocks)):
            if all(descends_from(copied[uid], roots) for uid in origins):
                return roots, None
        raise ValueError(
            f"fusion origins are not in one root scope: {sorted(origins)!r}"
        )

    for fused in sorted(fused_nodes, key=lambda node: node.uid):
        # A launch across a seam stands among the reading iteration's
        # members; the previous iteration's are another layer's nodes.
        origins = set(rewrite.sources(fused.uid)) - set(
            fused.previous_iteration)
        if not origins:
            continue
        siblings, parent = root_siblings(origins)
        indices = [i for i, node in enumerate(siblings) if node.uid in origins]
        crossing = {siblings[i].uid for i in indices} != origins
        if crossing:
            # A boundary-crossing kernel: the members are spread over the
            # layer's component instances rather than lying side by side.
            # It takes the position of the topmost member's own ancestor in
            # the layer, and every member is removed where it was.
            def ancestor(uid: int) -> Optional[Any]:
                """The member's own ancestor that stands at the layer's
                level, i.e. the first one that IS a block root."""
                node = copied[uid]
                roots = {root.uid for root in siblings}
                while node is not None and node.uid not in roots:
                    node = node.parent
                return node
            tops = {found.uid for uid in origins
                    if (found := ancestor(uid)) is not None}
            indices = [i for i, node in enumerate(siblings)
                       if node.uid in tops]
            if not indices:
                raise ValueError(
                    f"fusion origins are not under one block: "
                    f"{sorted(origins)!r}"
                )
        anchor_uid = fused.sink if fused.sink in origins else min(origins)
        anchor = copied[anchor_uid]
        # A kernel over model-level ops stands in the spine at the last of
        # them; the others are recorded as absorbed there, so the spine's
        # stages still resolve (`SpecIRTree.fused_layers`).
        spine_paths = (sorted(tuple(copied[uid].layer_path)
                              for uid in origins if copied[uid].layer_path)
                       if siblings is tree.top_level else [])
        layer_path = spine_paths[-1] if spine_paths else ()
        for path in spine_paths[:-1]:
            tree.fused_layers[path] = layer_path
        replacement = tree.make_node(
            # The anchor picks the POSITION; the row's identity is the fused
            # node's own (for parallel fusions that is the lexicographically
            # first member, not the sink). Naming the replacement after the
            # anchor gave one fused kernel two aggregation_ids — one on this
            # tree, one on `program` / `fusion_matches` / the timing rows.
            name=fused.name,
            op=fused.op,
            # A fused kernel named after a first-class registration (DSA's
            # reduced `indexer_logits`) carries it; one with no registration
            # (`flash_attention`, `allreduce_fused_rmsnorm`) carries None and
            # its consumers read the span's signature (`FusedNode.is_comm_op`,
            # the fusion scheme) instead.
            declaration=OP_REGISTRY.get(fused.op),
            is_component=False,
            from_custom_op=True,
            role=fused.role,
            template=fused.template,
            stack_name=fused.stack_name,
            component_path=fused.component_path,
            component_scope=fused.component_scope,
            boundary_role=fused.boundary_role,
            secondary_output_kinds=published_output_kinds(fused),
            dims=dict(anchor.dims or {}),
            inputs_obj=(),
            children=[],
            fused_from=fused.op,
            provenance="fusion",
            layer_path=layer_path,
        )
        if replacement.uid != fused.uid:
            raise ValueError(
                f"fusion tree allocated uid {replacement.uid}, expected "
                f"rewrite uid {fused.uid}"
            )
        siblings.insert(min(indices), replacement)
        replacement.parent = parent
        replacements[fused.uid] = replacement
        # A member leaves the tree once a launch took every run of it —
        # after every launch has found its place, since one a launch across
        # a seam took only some runs of (`Rewrite.taken`) stays where it
        # was, and the next launch that takes the rest stands beside it.
        # Each member leaves the component instance it was in. The
        # instances themselves STAY, even one whose every leaf a launch
        # took: a component's cost and bytes are its children's, so an
        # empty one contributes nothing, while removing it would strand
        # every ref that names it — a component reference names the
        # wrapper, which is the whole reason a boundary-crossing view exists.
        for uid in set(rewrite.sources(fused.uid)) & rewrite.dropped:
            absorbed_by[uid] = fused.uid
            leaving.add(uid)

    for uid in leaving:
        holder = copied[uid].parent
        if holder is not None:
            holder.children[:] = [c for c in holder.children
                                  if c.uid != uid]
            continue
        for roots in (tree.top_level, *(roots for _m, roots in tree.blocks)):
            roots[:] = [c for c in roots if c.uid != uid]

    source_by_uid = {node.uid: node for node in program.nodes()}
    live = {node.uid: node for node in walk()}

    def absorbed_port(producer_uid: int, port: str) -> str:
        """The port a ref must name once its producer is absorbed.

        A fusion that publishes only named outputs — `fused_qk_rope`
        maps `q_out`/`k_out` and no main output — leaves the compound
        with no empty-string port. Carrying `port=""` across the rewrite
        points at an output the compound does not have.
        """
        fused_uid = absorbed_by.get(producer_uid)
        if fused_uid is None:
            return port
        published = source_by_uid[fused_uid].published_port(producer_uid, port)
        return port if published is None else published

    def writing_leaf(ref: Any) -> Optional[Tuple[int, str]]:
        """`(leaf uid, port)` a ref that names a COMPONENT resolves to — the
        leaf that writes the port it reads, resolved on the tree as it was
        before the rewrite. A boundary-crossing launch takes leaves out of
        the components they were in, so a surviving consumer that names the
        component has to be rewired to the launch; the component itself is
        no longer a producer of that tensor."""
        node = source_by_uid.get(ref.src.uid)
        if node is None or not node.children:
            return None
        leaf, port = source.output_leaf(node, ref.port or "out")
        return leaf.uid, (port or "out")

    def retarget(ref: Any) -> Optional[Tuple[Any, str]]:
        """`(producer, port)` this ref must name after the rewrite, or None
        when it is unchanged. Either the ref's own producer was absorbed, or
        it names a component whose writing leaf was."""
        if ref.src is None:
            return None
        if ref.src.uid in absorbed_by:
            return (replacements[absorbed_by[ref.src.uid]],
                    absorbed_port(ref.src.uid, ref.port))
        found = writing_leaf(ref)
        if found is None or found[0] not in absorbed_by:
            return None
        leaf_uid, leaf_port = found
        return (replacements[absorbed_by[leaf_uid]],
                absorbed_port(leaf_uid, leaf_port))

    for fused_uid, replacement in replacements.items():
        fused = source_by_uid[fused_uid]
        refs = []
        for ref in fused.inputs_obj or ():
            if ref.src is None:
                refs.append(ref)
                continue
            moved = retarget(ref)
            if moved is not None:
                refs.append(ref.retarget(src=moved[0], port=moved[1]))
                continue
            target = live.get(ref.src.uid)
            if target is None:
                raise ValueError(
                    f"fused input references missing uid {ref.src.uid}"
                )
            refs.append(ref.retarget(src=target))
        replacement.inputs_obj = tuple(refs)

    # Rewire surviving consumers whose producer was absorbed — directly, or
    # through the component instance they name.
    for node in walk():
        if node.uid in replacements:
            continue
        refs = []
        changed = False
        for ref in node.inputs_obj or ():
            moved = retarget(ref)
            if moved is None:
                refs.append(ref)
                continue
            changed = True
            refs.append(ref.retarget(src=moved[0], port=moved[1]))
        if changed:
            node.inputs_obj = tuple(refs)
    return tree


def kept_rows(analysis: Any) -> FrozenSet[int]:
    """The members whose shape row a rewrite keeps even when a kernel
    absorbs them whole (`rebase_shapes(preserve=...)`): what is priced off
    the member's own geometry rather than off the fused node's. A cached
    node (the cache it writes is unchanged), a recurrent state's carrier
    (its per-rank axes come from the carrier's shape), and a lookup (the
    rows it gathers are its output's: `traffic._table_read_fractions`)."""
    return frozenset(cached_node_uids(analysis.program)
                     | state_carrier_uids(analysis)
                     | set(analysis.program.lookups))


def _moves_values(op: Optional[str]) -> bool:
    """Whether a fusion member writes values, or only re-partitions them.

    A view re-indexes (`OpSpec.is_view_op`) and a join re-indexes two
    operands into one frame (`ShapeKind.AXIS_CONCAT`) — both read off the
    op's registration rather than listed here. Neither is free on its own:
    the registry says so for the join in as many words ("`torch.cat` always
    allocates", `ops_declarations.py`), and the naive graph is billed for it.
    What makes the region free is being INSIDE the launch — a plan that
    swallows the `slice`/`concat` pair around a partial rotation is saying
    serving does not re-join q, because the rotary kernel writes the lanes
    it rotated back where it found them. That claim belongs to the plans
    that make it, not to fusion in general, which is why a plan whose
    launch writes a buffer of its own says so and this question is never
    asked of it (`_passed_through`). Here the two kinds are only the
    candidates: a region that crossed nothing but views and joins is a
    region no member of the match wrote. An op the registry does not know
    (a custom op, a component) computes until it says otherwise.
    """
    spec = OP_REGISTRY.get(op or "")
    if spec is None:
        return True
    return not (spec.is_view_op or spec.shape_kind is ShapeKind.AXIS_CONCAT)


def _passed_through(fused: Any, members: Sequence[Any],
                    pre: Mapping[int, Any],
                    sources: Sequence[Tuple[int, int]],
                    output_ports: Mapping[int, str]) -> Any:
    """What a fused boundary publishes but its launch does not move.

    The boundary's two sides are wider than the kernel wherever the match
    absorbed a partition: `fused_qk_rope_partial_q` publishes the whole of
    `q` because it took over the `slice` that cut the rope lanes out of it
    and the `concat` that put them back, and the launch rotates only the
    lanes. The difference is read off the match's own topology — which
    branch reached a member that writes values (`_moves_values`) — and
    never off the plan, which carries no cost arithmetic.

    Both sides are stated as a subtraction from the published tensor rather
    than a sum over the live regions, because a region that reached no
    computing member is the thing this knows: a `broadcast` reads its source
    once and publishes it many times, so summing what the members consume
    would bill a repeat the kernel does in registers.

    Element counts come from `pre`, at whatever granularity the caller's
    shape layer holds — the serving path rebases per-rank shapes, so the
    regions it subtracts are per-rank too.
    """
    if fused.allocates_output or fused.output_dtype:
        # A launch that writes a buffer or a format of its OWN cannot be
        # rewriting a tensor in place: every lane of the output is a new
        # buffer's lane, and every lane of the input has to be read to
        # write it. So the region question does not arise.
        #
        # A launch that quantises its output needs no declaration here: the
        # cast is a member (`quantise_activation`), it moves values
        # (`_moves_values`), and a region reaching it is moved. A launch
        # that allocates its output in the dtype it was handed has no member
        # that says so — the declaration is the only thing that can, and it
        # is the plan's to make (`fusion_plans/fused_inv_rope.yaml`).
        return None

    inside = {node.uid: node for node in members}

    def less(whole: Any, regions: Sequence[Any]) -> Any:
        """A published tensor less the regions nobody moved — and the whole
        of it where that subtraction does not leave a region.

        Two readings it refuses. Overlapping regions: `kv_a` and `kv_b` of
        `fused_overlap_compress_norm_rope_store` are two windows over one
        `external.kv`, and nothing here says two regions of a tensor are
        disjoint, so their sum can exceed it. And a view that publishes MORE
        than it reads: `pad_rows` is a view by registration and its output
        is the LARGER tensor, so subtracting it from the input it came from
        would leave negative bytes. Both are the same answer — a launch
        whose passed-through region cannot be established is billed for the
        tensor it was handed, which is the price before any of this.

        Covering the tensor EXACTLY is not one of them, and stays zero: a
        view the match exposes as a port passes the whole of what it was
        handed through, and the naive graph charges nothing for it either
        (`fused_qk_rmsnorm_rope_gate` publishes a slice of its input as the
        gate). Only a sum that OVERSHOOTS says the regions were not a
        partition of the tensor.

        One formula, not a choice this takes (`dim.where`): at a symbolic
        shape whether the regions cover the tensor is the point's."""
        taken = sum((product(dims) for dims in regions[1:]),
                    product(regions[0]))
        span = product(whole)
        return where(sp.Le, (taken, span), span - taken, span)

    def producer(node: Any, index: int) -> Optional[int]:
        refs = tuple(node.inputs_obj or ())
        if index >= len(refs):
            return None
        src = refs[index].src
        return src.uid if src is not None else None

    def source_key(node: Any, index: int) -> Any:
        """The outside tensor an input names, as `_external_inputs` keys it,
        so the readers of one boundary input can be found together."""
        refs = tuple(node.inputs_obj or ())
        if index >= len(refs):
            return None
        ref = refs[index]
        src = ref.src
        return ((src.uid if src is not None else
                 ("alias", ref.external_sid or f"{node.uid}:{index}")),
                ref.port or "out")

    consumers: Dict[int, List[int]] = {}
    for node in members:
        for index in range(len(tuple(node.inputs_obj or ()))):
            found = producer(node, index)
            if found in inside:
                consumers.setdefault(found, []).append(node.uid)

    reached: Dict[int, bool] = {}

    def reaches_compute(uid: int) -> bool:
        """Whether this member's output is consumed, within the match, by a
        member that writes values — directly or past further views and
        joins. A member nothing inside reads passes its region straight to
        the boundary, so it reaches nothing."""
        if uid in reached:
            return reached[uid]
        reached[uid] = False          # a cycle would be a broken match
        answer = any(
            _moves_values(inside[c].op) or reaches_compute(c)
            for c in consumers.get(uid, ()))
        reached[uid] = answer
        return answer

    def region(uid: int, index: int) -> Optional[Any]:
        """A member slot's dims: its output for `index < 0`, else the tensor
        it reads at that input."""
        row = pre.get(uid)
        if row is None:
            return None
        if index < 0:
            return row.out
        return row.ins[index] if index < len(row.ins) else None

    # -- the read side: regions of a boundary input nothing computed from --
    reads: Dict[int, Any] = {}
    for position, (member_uid, index) in enumerate(sources):
        key = source_key(inside.get(member_uid), index) \
            if member_uid in inside else None
        whole = region(member_uid, index)
        if key is None or whole is None:
            continue
        readers = [(node, i) for node in members
                   for i in range(len(tuple(node.inputs_obj or ())))
                   if source_key(node, i) == key]
        if any(_moves_values(node.op) for node, _ in readers):
            # Something inside reads this tensor as it arrives: nothing of
            # it is merely passed through, whatever else also slices it.
            continue
        regions = []
        for node, _i in readers:
            if repeats_input(node.op or "") or reaches_compute(node.uid):
                # A repeat publishes its source many times over, and a live
                # branch is read: neither is a region nobody touched.
                continue
            if len(tuple(node.inputs_obj or ())) != 1:
                # Only a ONE-input view publishes a region OF the tensor it
                # reads; a join publishes its operands side by side, so its
                # output is no slice of any of them to subtract.
                continue
            exposed = region(node.uid, -1)
            if exposed is None or len(exposed) != len(whole):
                # A region in another axis frame than the tensor it came
                # from is not a slice of it; keep the published tensor.
                regions = None
                break
            regions.append(exposed)
        if regions:
            reads[position] = less(whole, regions)

    # -- the write side: regions of an output port nothing wrote ----------
    def unwritten(uid: int, seen: FrozenSet[int]) -> List:
        """The slots of `uid`'s output region no member of the match wrote,
        each one a `(member, input)` whose dims the shapes can price (or
        `(member, -1)` for a member's whole output)."""
        node = inside[uid]
        if _moves_values(node.op) or uid in seen:
            return []
        seen = seen | {uid}
        spec = OP_REGISTRY.get(node.op or "")
        if spec is not None and spec.shape_kind is ShapeKind.AXIS_CONCAT:
            slots: List = []
            for index in range(len(tuple(node.inputs_obj or ()))):
                found = producer(node, index)
                if found is None or found not in inside:
                    # The branch arrived from outside: it is in HBM already,
                    # written by whoever produced it, and this launch leaves
                    # it where it is.
                    slots.append((uid, index))
                    continue
                # Whatever the branch's own producer left unwritten, in its
                # own slots — they sum to this branch's region.
                slots.extend(unwritten(found, seen))
            return slots
        # A view publishes its source's region: whatever wrote that wrote
        # this. A view over the outside wrote nothing.
        found = producer(node, 0)
        if found is None or found not in inside:
            return [(uid, -1)]
        return unwritten(found, seen)

    writes: Dict[str, Any] = {}
    for member_uid, port in output_ports.items():
        if member_uid not in inside:
            continue
        whole = region(member_uid, -1)
        if whole is None:
            continue
        slots = unwritten(member_uid, frozenset())
        if not slots:
            continue
        regions = [region(uid, index) for uid, index in slots]
        if any(dims is None for dims in regions):
            continue
        writes[port] = less(whole, regions)
    # A member's secondary output the launch publishes: the whole of it is
    # that port's tensor, and what nobody moved is read off the member's
    # inputs exactly as for its main output.
    for (member_uid, origin), port in fused.secondary_ports.items():
        if member_uid not in inside:
            continue
        row = pre.get(member_uid)
        whole = None if row is None else (row.ports or {}).get(origin)
        if whole is None:
            continue
        slots = unwritten(member_uid, frozenset())
        if not slots:
            continue
        regions = [region(uid, index) for uid, index in slots]
        if any(dims is None for dims in regions):
            continue
        writes[port] = less(whole, regions)

    return Moved(reads=reads, writes=writes) if (reads or writes) else None


def rebase_shapes(
    source_program: Any,
    shapes: Any,
    program: Any,
    rewrite: Rewrite,
    *,
    preserve: FrozenSet[int] = frozenset(),
) -> Any:
    """Carry a shape layer across a rewrite using graph boundaries.

    An absorbed member whose output the rest of the graph still reads keeps
    its own row. The rewrite does not touch that tensor — it still lands in
    HBM, now as one of the fused kernel's ports — and the outside consumer's
    ref still names the member: `k_pe_broadcast` reads `k_pe_rope` after
    `fused_qk_rope` absorbs it. A walk that follows the ref (the fan-out a
    `head_broadcast` repeats, the cache pedigree) needs the row: without it
    the fan-out falls back to 1 and the broadcast is billed once per head.
    `preserve` adds what the caller knows beyond that — cached nodes a
    kernel absorbs whole. A kept row is looked up, never billed: its bytes
    are the fused node's (`traffic.derive` walks live nodes only).
    """
    if rewrite.is_identity():
        return Layer(program, dict(shapes.values))
    rebased = shapes.rebase(rewrite, program, Shape.combine)
    pre = shapes.values
    boundary: Dict[int, Shape] = {}
    exposed: set = set()
    for fused_uid, member_uids in (rewrite.origins or {}).items():
        members = [source_program.by_uid(u) for u in member_uids]
        members = [m for m in members if m is not None]
        if not members:
            continue
        fused = program.by_uid(fused_uid)
        if not isinstance(fused, FusedNode):
            raise TypeError(f"rewrite uid {fused_uid} is not a fused node")
        # The boundary's input side has ONE source: the `(member, index)` the
        # rewrite recorded per position when it built the fused node's refs
        # (`Rewrite.inputs`). Recomputing it from the members would answer a
        # different question for a boundary-crossing match, whose view made
        # some of those edges internal — so a fused node that reads anything
        # and recorded nothing is a broken rewrite, not a case to guess at.
        rows = rewrite.inputs or {}
        positions = sorted(pos for uid, pos in rows if uid == fused_uid)
        if not positions and (fused.inputs_obj or ()):
            raise ValueError(
                f"fused uid {fused_uid} ({fused.op}) reads "
                f"{len(fused.inputs_obj)} inputs but the rewrite recorded "
                f"none; its shape row and its refs would disagree")
        ins = []
        # The sources the `ins` built below actually carry, by the position
        # they end up at: `_passed_through` prices BY POSITION, and a source
        # whose row is missing is not one of them.
        sources = []
        for member_uid, index in (rows[(fused_uid, pos)] for pos in positions):
            shape = pre.get(member_uid)
            if shape is None or index >= len(shape.ins):
                # One operand per ref and per named port
                # (`FusedNode.inputs_obj`, `operand_ports`): an operand
                # dropped here would hand every later port the tensor
                # before it.
                raise ValueError(
                    f"fused uid {fused_uid} ({fused.op}): operand "
                    f"{len(ins)} reads input {index} of uid {member_uid}, "
                    f"which has no shape row; its refs and ports would "
                    f"name the operands after it")
            ins.append(shape.ins[index])
            sources.append((member_uid, index))
        output_ports = fused.output_ports
        secondary_ports = fused.secondary_ports
        exposed.update(output_ports)
        exposed.update(uid for uid, _origin in secondary_ports)
        primary = next(
            (uid for uid, port in output_ports.items() if not port),
            None,
        )
        primary_shape = pre.get(primary) if primary is not None else None
        primary_out = primary_shape.out if primary_shape is not None else None
        if primary_out is None:
            # The primary may be a member's SECONDARY output
            # (`output: split.post`): then it is that port's tensor.
            primary_out = next(
                ((pre[uid].ports or {}).get(origin)
                 for (uid, origin), port in secondary_ports.items()
                 if not port and uid in pre),
                None)
        ports = {
            port: pre[uid].out
            for uid, port in output_ports.items()
            if port and uid in pre and pre[uid].out is not None
        }
        for (uid, origin), port in secondary_ports.items():
            dims = (pre[uid].ports or {}).get(origin) if uid in pre else None
            if port and dims is not None:
                ports[port] = dims
        boundary[fused_uid] = Shape(
            out=primary_out,
            ins=tuple(ins),
            ports=ports,
            # The tensors above are what the launch is HANDED; a match that
            # absorbed a partition is handed more than it moves, and the
            # difference is the match's own topology (`_passed_through`).
            moved=_passed_through(fused, members, pre, sources,
                                  output_ports),
        )
    values = {**rebased.values, **boundary}
    # An absorbed attention kernel keeps its row as well: its score matrix is
    # the one tensor that says which of the step's queries the fused kernel
    # scores. Under Ulysses the kernel's boundary carries `s_query / cp` on
    # both sides — the query enters split by sequence, the output leaves
    # split by sequence — while the kernel scores every query for its heads
    # (`traffic._query_share`).
    kernels = frozenset(
        uid for uid in rewrite.dropped
        if (member := source_program.by_uid(uid)) is not None
        and attention_kernel(member.op) is not None)
    for uid in (frozenset(preserve) | exposed | kernels) & rewrite.dropped:
        if uid in pre:
            values.setdefault(uid, pre[uid])
    return Layer(program, values)


def union_consts(parts: Sequence[Mapping[str, float]]) -> Mapping[str, float]:
    """The function constants a fused kernel takes: those its origins took
    (`Analysis.consts`) — the clamped SwiGLU takes the bound its two `clamp`
    origins clamp to. A launch takes one value per constant, so a symbol
    two origins bound to DIFFERENT values has none here: absent, and a
    consumer that has to compute the kernel declines, rather than being
    handed one origin's bound for both."""
    out: Dict[str, float] = {}
    clash: set = set()
    for part in parts:
        for name, value in part.items():
            if name in out and out[name] != value:
                clash.add(name)
            out.setdefault(name, value)
    return {name: value for name, value in out.items() if name not in clash}


def _last_kv_length(parts: Sequence[Any]) -> Any:
    """A fused launch's output carries its surviving endpoint's KV length."""
    return parts[-1]


def _rebased_own_copies(
    analysis: Analysis,
    program: AnalysisProgramSurface,
    rewrite: Rewrite,
) -> Layer[OwnCopies]:
    """Carry own-copy multipliers across a rewrite without inventing a value.

    A fused node keeps its members' multiplier only when they agree; when they
    do not, it is absent rather than defaulted. This is the one layer whose
    rebase can produce no value, so it is stated here rather than hidden behind
    a combiner that pretends every origin has one answer.
    """
    source = analysis.own_copies.values
    values: Dict[int, OwnCopies] = {
        uid: value for uid, value in source.items()
        if uid not in rewrite.dropped and uid not in rewrite.origins
    }
    for new_uid, origins in rewrite.origins.items():
        parts = tuple(
            source[uid] for uid in origins if uid in source)
        if not parts:
            continue
        fused = OwnCopies.fused(parts)
        if fused is not None:
            values[new_uid] = fused
    return Layer(program, values)


def rebase_analysis(analysis: Analysis, program: AnalysisProgramSurface,
                    rewrite: Rewrite) -> Analysis:
    """Carry every layer of an analysis across a graph rewrite.

    Each layer states how its own values combine, which is what a single
    synthesised fused result cannot do: cost sums, shape spans.

    Storage and formats are NOT rebased at all — not dropped, not merged. They
    key on the tensors a compute-graph rewrite never touches: a fused QKV still
    reads three weight matrices from disk, each with its own dtype. Merging them
    would misreport the checkpoint; dropping them loses the reads entirely, and
    the fused node's traffic came out with no weight bytes at all.
    """
    from dataclasses import replace as _replace

    if rewrite.is_identity():
        return analysis
    # A cached tensor's geometry is storage-like. The walk declared the cache
    # on a node a kernel rewrite may absorb — fused qk-rope swallows
    # `k_pe_rope` — but the CACHE the fused kernel writes is unchanged: the
    # same rope'd K lands in the same rows. `rebase_shapes` keeps every
    # absorbed member the outside still reads; this adds the cached ones a
    # kernel may absorb whole, or the footprint derivation finds a cache
    # declaration with no row to bill and refuses (correctly) to price the
    # model. A recurrent state's carrier is kept for the same reason: the
    # state's per-rank axes are projected through the carrier's kernel shape.
    shapes = rebase_shapes(
        analysis.program,
        analysis.shapes,
        program,
        rewrite,
        preserve=kept_rows(analysis) & rewrite.dropped,
    )
    own_copies = _rebased_own_copies(analysis, program, rewrite)
    return _replace(
        analysis,
        program=program,
        cost=analysis.cost.rebase(rewrite, program, Cost.combine),
        # How often each node runs, off the rewrite's one statement of it
        # (`Rewrite.taken`): a launch across a layer seam runs once per seam,
        # and a member it took only some runs of keeps the rest.
        instances=analysis.instances.rebase_counts(rewrite, program),
        shapes=shapes,
        roles=analysis.roles.rebase(rewrite, program, lambda parts: parts[0]),
        consts=analysis.consts.rebase(rewrite, program, union_consts),
        kv_lengths=analysis.kv_lengths.rebase(
            rewrite, program, _last_kv_length),
        # A member keeps its own count across the rewrite; a fused node
        # takes its members' when they agree and has none when they do not
        # (`OwnCopies.fused`) — absent, so a reader is refused rather than
        # handed one member's multiplier.
        own_copies=own_copies,
        # storage / formats deliberately untouched — see above
        rewrite=analysis.rewrite.then(rewrite),
        # The walk this rewrite started from: what a rewrite merges without
        # changing (the expert pools) is read off its layers.
        walked=analysis.walked if analysis.walked is not None else analysis,
        # The references are the walk's, over the walked program
        # (`Analysis.reference_table`); the rewritten program's nodes hold
        # none of their own.
        input_references=None,
    )
