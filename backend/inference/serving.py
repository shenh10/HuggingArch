"""The serving layers a cell's walk is read through (`ServingLayers`):
built once per framework binding, pipeline stage and timed stacks by the
cell that owns them (`step_eval.Cell.serving`), off its walk and per-rank
projections — the graph rewrite, communication nodes and framework fusion,
every layer following each rewrite with its own combine law. Below the
cell, so the cell holds its one builder (`build_serving_layers`); the
reading at a point and the roofline rows are `pipeline`'s.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import sympy as sp
from typing import Any, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

from backend.arch.eval import cache as cache_mod
from backend.arch.eval.analysis import Point
from backend.arch.eval.binding import STEP_LAWS, Definition
from backend.arch.eval.dim import same_law, value_of
from backend.arch.eval.flops import merge_bindings
from backend.arch.eval.fusion import (
    Framework,
    FusedProgram,
    Fusion,
    fusion_matches,
    kept_rows,
    materialize_tree,
    rebase_shapes,
    union_consts,
)
from backend.arch.eval.domain import Answers, pinned_domain
from backend.arch.eval.layer import Layer, Rewrite
from backend.arch.eval.access import LeafAccess, routed_launches
from backend.arch.eval.precision import PrecisionProfile
from backend.arch.eval.program import Program
from backend.arch.eval.transforms import DECODE, PREFILL, Deployment
from backend.arch.eval.values import Cost, Shape
from backend.arch.layout.physical import physical_kernel_shapes
from backend.arch.layout.physical_cost import PhysicalProjection
from backend.arch.layout.stages import StagePlacement
from backend.arch.spec_tree import SpecIRTree

from .card import Card
from .framework_bindings import (
    BEST_FUSION,
    DEFAULT_FRAMEWORK,
    THEORY,
    UNKNOWN_CARD,
    CardEnvironment,
    FrameworkBinding,
    ServingDeployment,
    best_fusion_binding,
    get_binding,
)
from .fusion_plans import FUSION_SCHEMES
from .materialize_cast import (CastGraft, cast_facts, exchange_widths,
                              materialize_casts)
from .parallel_config import ParallelConfig
from .benchmark_identity import scale_dtype_to_bpe
from .row_roofline import LawBook


@dataclass(frozen=True)
class ArchitectureGatedFusion:
    """A fused op whose real serving-graph rewrite (`Fusion.rewrite` on the
    post-comm, post-cast prefill/decode program) would unlock at least one
    new fused launch if its `when: architectures` clause were satisfied.

    `clause_gates` reports the remaining non-architecture clauses grouped
    per matching `when:` alternative (`Tuple[Tuple[Tuple[str, Any], ...], ...]`),
    so every inner tuple has unique keys (`dict(clause)` never drops keys)
    and disjunctive alternatives stay intact.
    """

    fused_op: str
    required_architectures: Tuple[str, ...]
    phases: Tuple[str, ...]
    clause_gates: Tuple[Tuple[Tuple[str, Any], ...], ...] = ()


def _freeze_gate_value(value: Any) -> Any:
    """A hashable spelling of one `when:` value for the diagnostic result."""
    if isinstance(value, dict):
        return tuple((key, _freeze_gate_value(value[key]))
                     for key in sorted(value))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_gate_value(item) for item in value)
    return value


def _clause_gates(when: Any) -> Tuple[Tuple[str, Any], ...]:
    """One `when:` clause's non-architecture gates as a unique-key sorted tuple.

    `DispatchCondition.as_dict` is the authored `when:` spelling.  The two
    clauses the binding loader stamps but that method intentionally does not
    expose as author vocabulary — platform refusal and `block_reads_stream` —
    are added here so a caller can see every additional gate of this clause.
    """
    declared = dict(when.as_dict())
    declared.pop("architectures", None)
    declared.pop("excluded_architectures", None)
    if when.refused_devices:
        declared["refused_devices"] = list(when.refused_devices)
    if when.graph.block_reads_stream is not None:
        declared["block_reads_stream"] = when.graph.block_reads_stream
    return tuple(
        (key, _freeze_gate_value(declared[key]))
        for key in sorted(declared)
    )


def _symbolic_phase_analysis(
    resolved: Any,
    phase: str,
    parallel: ParallelConfig,
    precision: PrecisionProfile,
) -> Any:
    """Symbolic prefill/decode walk matching `Cell.walk` (phase variant
    rebind, sampled-head splice, precision resolution)."""
    dep = Deployment(Program.of(resolved), config=parallel).at(
        batch=1, input_tokens=128, output_tokens=1, logit_positions=1,
    )
    if phase != PREFILL:
        dep = dep.during(phase)
    dep = dep.with_precision(precision)
    workload, _point = dep.workload.symbolic()
    workload = replace(workload, logit_positions=1)
    return replace(dep, workload=workload).analyze()


def architecture_gated_fusions(
    resolved: Any,
    *,
    framework: str = DEFAULT_FRAMEWORK,
    serve_as_architectures: Sequence[str] = (),
    parallel: Optional[ParallelConfig] = None,
    precision: Any = None,
    gpu_sku: Optional[str] = None,
    framework_options: Optional[Mapping[str, Any]] = None,
) -> Tuple[ArchitectureGatedFusion, ...]:
    """Fused ops in `framework` that the real serving-graph pipeline
    (`materialize_comm_tree → materialize_casts → Fusion.rewrite`) would
    unlock on `resolved`'s prefill or decode walk if their `when:
    architectures` clause were satisfied.

    Uses the exact same `Fusion.rewrite` matcher, cast graft, phase variant
    rebinds (both prefill and decode), `ViewChains`, `Seams`, closure check
    (`Fusion._closed`), and `GraphCondition` predicates as serving estimates.
    When `gpu_sku` is provided, card predicates (`device`, compute capability)
    are evaluated against that card; when omitted, card predicates are left
    open and surfaced per matching clause in `clause_gates`.  When
    `framework_options` is provided, deployment flags are checked as well.
    """
    fw = framework or DEFAULT_FRAMEWORK
    if fw == THEORY:
        return ()
    binding = (best_fusion_binding() if fw == BEST_FUSION
               else get_binding(fw))
    if binding is None:
        raise ValueError(f"Unknown framework {fw!r}")

    deployment_spec = ServingDeployment.of(
        serve_as_architectures=serve_as_architectures,
        server_flags=framework_options,
    )
    extra_archs = deployment_spec.serve_as_architectures
    card_env: Optional[CardEnvironment] = None
    if gpu_sku is not None:
        card_env = Card.of(gpu_sku).environment
        binding.check_card(card_env)
    if framework_options is not None:
        binding.deployed(deployment_spec, card=card_env)

    eff_parallel = (parallel or ParallelConfig()).for_program(
        Program.of(resolved))
    eff_parallel = binding.parallel_with_placements(eff_parallel)
    eff_precision = (precision if isinstance(precision, PrecisionProfile)
                     else PrecisionProfile.from_request(precision))
    answers = Answers(card_env) if card_env is not None else Answers({})

    by_op: Dict[str, list] = {}
    for op_name, impl in binding.op_implementations:
        if op_name in FUSION_SCHEMES:
            by_op.setdefault(op_name, []).append(impl)

    from backend.arch.layout.materializer import materialize_comm_tree

    found: Dict[str, Dict[str, set]] = {}
    extra_fs = frozenset(extra_archs)
    for phase in (PREFILL, DECODE):
        analysis = _symbolic_phase_analysis(
            resolved, phase, eff_parallel, eff_precision)
        materialized = materialize_comm_tree(analysis)
        casts = materialize_casts(analysis, materialized)
        pre_program = casts.program
        pre_rewrite = materialized.rewrite.then(casts.rewrite)
        local_shapes = physical_kernel_shapes(analysis)
        phase_dep = ServingDeployment.at(
            activation_dtype=analysis.resolved_precision.model_dtype,
            server_flags=framework_options,
            serve_as_architectures=extra_archs,
        )
        classes = set(analysis.program.architectures) | set(extra_archs)

        for op_name, impls in by_op.items():
            admitted_clauses: list[tuple[Any, Any]] = []
            blocked_clauses: list[tuple[Any, Any]] = []
            for impl in impls:
                if not impl.whens:
                    admitted_clauses.append((impl, None))
                    continue
                for when in impl.whens:
                    if when.graph.phase and phase not in when.graph.phase:
                        continue
                    excluded = set(when.graph.excluded_architectures)
                    if excluded & classes:
                        continue
                    archs = when.graph.architectures
                    if not archs or (set(archs) & classes):
                        if when.holds_for(phase_dep):
                            admitted_clauses.append((impl, when))
                        continue
                    if (framework_options is not None
                            and not when.holds_for(phase_dep)):
                        continue
                    blocked_clauses.append((impl, when))
            if not blocked_clauses:
                continue

            # Track member uids already fused into `op_name` by any currently
            # admitted clause: a mixed ungated+gated op (e.g. `causal_conv1d`)
            # is still architecture-gated when a blocked clause covers nodes
            # that no admitted clause covers.
            covered: set[int] = set()
            for impl, when in admitted_clauses:
                card_pred = (sp.true if (when is None or card_env is None)
                             else when.card_predicate())
                fusion = Fusion.named(
                    op_name, FUSION_SCHEMES,
                    None if when is None else when.graph,
                    impl.crosses, card_pred,
                    extra_architectures=extra_fs,
                )
                _prog, rw = fusion.rewrite(
                    pre_program, analysis, local_shapes, pre_rewrite, answers)
                for members in rw.origins.values():
                    covered.update(members)

            for impl, when in blocked_clauses:
                card_pred = (sp.true if card_env is None
                             else when.card_predicate())
                fusion = Fusion.named(
                    op_name, FUSION_SCHEMES, when.graph,
                    impl.crosses, card_pred,
                    extra_architectures=frozenset(when.graph.architectures),
                )
                _prog, rw = fusion.rewrite(
                    pre_program, analysis, local_shapes, pre_rewrite, answers)
                if any(not (set(members) <= covered)
                       for members in rw.origins.values()):
                    rec = found.setdefault(
                        op_name,
                        {"archs": set(), "phases": set(), "clauses": set()},
                    )
                    rec["archs"].update(when.graph.architectures)
                    rec["phases"].add(phase)
                    rec["clauses"].add(_clause_gates(when))

    return tuple(
        ArchitectureGatedFusion(
            fused_op=op_name,
            required_architectures=tuple(sorted(rec["archs"])),
            phases=tuple(sorted(rec["phases"])),
            clause_gates=tuple(sorted(rec["clauses"], key=repr)),
        )
        for op_name, rec in sorted(found.items())
    )


@dataclass(frozen=True)
class ServingRewrite:
    """Comm injection, then the activation casts, then framework fusion.

    Pipeline and the activation peak both start from this stretch.
    Each still rebases its own layers (cost, access, instances).
    """

    pre_program: Any
    program: Any
    rewrite: Rewrite
    #: The insertions that made `pre_program` (comm, then casts), before any
    #: framework fusion. Layer extensions consume this contract; the final
    #: `rewrite` is its composition with fusion.
    pre_rewrite: Rewrite
    materialized: Any
    #: The casts grafted between comm and fusion (`materialize_casts`); the
    #: pre-fusion program is its. Empty on a deployment whose matmuls all
    #: eat their edges as they arrive.
    casts: CastGraft
    fusion_matches: Tuple[Mapping[str, Any], ...]


def rewrite_serving_graph(
    analysis: Any,
    *,
    framework_binding: Optional[FrameworkBinding] = None,
    stage: Any = None,
    timing_scope: Optional[FrozenSet[str]] = None,
    local_shapes: Optional[Layer[Shape]] = None,
    answers: Optional[Answers] = None,
) -> ServingRewrite:
    """`analysis → materialize_comm → materialize_casts → Framework.rewrite`.

    Peak and pipeline call this once each, with their own analysis
    (different batch/seq). The binding is the fact that says which
    kernels fire; there is no second matcher.

    `local_shapes` is the walk's per-rank kernel shape layer
    (`physical_kernel_shapes`), read by fusion where a launch takes in a
    cast across views (`fusion.ViewChains`): a scale group is the rank's.
    Derived here when the caller holds none. `answers` is the build's
    recording answerer over its card (none: the unknown card, on which no
    card-gated entry fires; the binding carries no card).
    """
    from backend.arch.layout.materializer import materialize_comm_tree

    materialized = materialize_comm_tree(
        analysis,
        stage=stage,
        timing_scope=timing_scope,
    )
    casts = materialize_casts(analysis, materialized)
    # The graft can change what a collective moves (the exchange after a
    # MoE dispatch carries the quantised tokens): its payload is read again
    # off the grafted graph, so the wire and the HBM sides agree.
    materialized = materialized.with_payload_widths(
        exchange_widths(analysis, casts, materialized))
    pre_program = casts.program
    pre_rewrite = materialized.rewrite.then(casts.rewrite)
    if framework_binding is None:
        program, rewrite = pre_program, Rewrite()
    else:
        program, rewrite = Framework.of(
            framework_binding, FUSION_SCHEMES,
            UNKNOWN_CARD if answers is None else answers.env).rewrite(
                pre_program, analysis,
                (physical_kernel_shapes(analysis) if local_shapes is None
                 else local_shapes), pre_rewrite, answers)
    # What a cast on a model input reads is its first reader's input
    # (`CastGraft.rewrite`), across fusion as before it.
    rewrite = pre_rewrite.then(rewrite)
    matches = fusion_matches(pre_program, program, rewrite, FUSION_SCHEMES)
    return ServingRewrite(
        pre_program=pre_program,
        program=program,
        rewrite=rewrite,
        pre_rewrite=pre_rewrite,
        materialized=materialized,
        casts=casts,
        fusion_matches=matches,
    )


def _on_program(layer: Layer[Any], program: Any,
                extra: Layer[Any] | None = None,
                inserted: Rewrite | None = None) -> Layer[Any]:
    """Put `layer` on `program`, extending it only through an insertion.

    An extension without the rewrite that declares its nodes is a second,
    unaudited graph transform. `inserted` is therefore required whenever
    `extra` is supplied.
    """
    if extra is None:
        return Layer(program, layer.values)
    if inserted is None:
        raise ValueError("a layer extension needs its insertion rewrite")
    return Layer(program, layer.values).with_inserted(
        inserted, extra.values)


def _node_definitions(analysis: Any) -> Layer[Any]:
    """The declared definition of each name a node's frame binds by one
    (`binding.Definition`): what the node's op rebinds (`Analysis.
    node_rebinds`), and else each step extent the phase declares
    (`binding.STEP_LAWS`), formed once over the phase's own binding — so a
    frame that narrowed `s_kv` still shows `s_past` as the phase's
    `s_kv − s_query`. A definition whose value is not the value the frame
    binds the name to is a contradiction and is refused. A definition that
    reads the name it defines narrows the frame's own value — a window's
    `s_kv = Min(s_kv, s_query + s_window − 1)` over the context the frame
    binds (`KVPositions.step_named`) — so what the frame must bind is the
    value the law read, not the one it came to."""
    binding = analysis.binding
    phase: Dict[str, Any] = {}
    for name, law in STEP_LAWS.items():
        if name in binding:
            phase[name] = Definition.of(law, binding)
    out: Dict[int, Dict[str, Any]] = {}
    for uid, frame in analysis.node_dims.values.items():
        rebound = analysis.node_rebinds.values.get(uid) or {}
        defs = {name: value for name, value in rebound.items()
                if isinstance(value, Definition)}
        for name, definition in phase.items():
            if name not in defs and name in (frame or {}):
                defs[name] = definition
        for name, definition in defs.items():
            narrows = name in {symbol.name for symbol
                               in definition.law.free_symbols}
            stated = (definition.bindings[name] if narrows
                      else definition.value)
            if not same_law(stated, frame[name]):
                raise ValueError(
                    f"{analysis.program.by_uid(uid).display_path}: `{name}` "
                    f"is declared {definition.law} = {definition.value}"
                    f"{f' at {name} = {stated}' if narrows else ''}, and "
                    f"its frame binds it to {value_of(frame[name])}")
        if defs:
            out[uid] = defs
    return Layer(analysis.program, out)


def _first(parts: Tuple[Any, ...]) -> Any:
    if not parts:
        raise ValueError("cannot combine an empty layer origin")
    return parts[0]


def _sum(parts: Tuple[Any, ...]) -> Any:
    return sum(parts)


def _ratios(active_share: Layer[Any], program: Any,
            comm_instances: Layer[int],
            inserted: Rewrite) -> Layer[float]:
    """`Analysis.active_share` as the float the rows carry.

    The share is the walk's (`Evaluator._routed_share` times the copies that
    run over the copies held); this only reads it. A grafted collective runs
    whole, and the walk never saw it, so it comes in at 1.
    """
    values = {uid: float(value_of(share))
              for uid, share in active_share.values.items()}
    return Layer(None, values).with_inserted(
        inserted, {uid: 1.0 for uid in comm_instances.values}, program)


def _untimed_uids(program: Any, timed: FrozenSet[str],
                  comm_meta: Layer[Any]) -> frozenset[int]:
    """The nodes of stacks that are not timed. A hop across a pipeline cut
    is drawn in its producer's stack but timed by the stacks it serves, and
    the materializer kept only the hops that serve a timed one: an
    encoder's element read by a decoder layer past a cut is a backbone
    row."""
    hops = {uid for uid, meta in comm_meta.values.items()
            if meta.get("cut") is not None}
    return frozenset(
        node.uid for node in program.nodes()
        if program.stack_of(node) not in timed and node.uid not in hops
    )


@dataclass
class ServingLayers:
    """Every layer one step's rows are read from: the walk's physical
    projections, the program with its collectives and the framework's
    fusions, and each layer rebased across them. Built off the walk of the
    workload's symbols (`StepEvaluation.walk`), so each value is a law in
    them; `at` reads them all at one point. One per walk: the points of a
    cell share it."""

    analysis: Any
    pre_tree: Any
    materialized: Any
    pre_program: Any
    program: Any
    rewrite: Rewrite
    fusion_matches: Tuple[Mapping[str, Any], ...]
    post_tree: Any
    #: The counts the walk took as numbers, by symbol name (`Cell.pins`).
    pins: Mapping[str, Any]
    #: The card the build asked (`CardEnvironment`): a point is read with
    #: it beside its counts (`admit`).
    card: Mapping[str, Any]
    pre_cost: Layer[Cost]
    cost: Layer[Cost]
    pre_full_cost: Layer[Cost]
    full_cost: Layer[Cost]
    #: `full_cost` as one data-parallel replica's step
    #: (`Analysis.replica_cost`): the unsharded figure a table quotes.
    replica_cost: Layer[Cost]
    pre_shapes: Layer[Shape]
    shapes: Layer[Shape]
    pre_full_shapes: Layer[Shape]
    full_shapes: Layer[Shape]
    pre_access: Layer[LeafAccess]
    access: Layer[LeafAccess]
    pre_kv_access: Layer[Any]
    kv_access: Layer[Any]
    pre_instances: Layer[int]
    instances: Layer[int]
    pre_ratios: Layer[float]
    ratios: Layer[float]
    comm_bytes: Layer[Any]
    comm_meta: Layer[Any]
    pre_node_dims: Layer[Any]
    node_dims: Layer[Any]
    #: The definitions of the names each node's op rebinds in its frame
    #: (`Analysis.node_rebinds`: `{name: binding.Definition}`), before and
    #: after the rewrite; a fused kernel's are its first origin's, as its
    #: dims are.
    pre_definitions: Layer[Any]
    definitions: Layer[Any]
    pre_consts: Layer[Any]
    consts: Layer[Any]
    pre_flops_bindings: Layer[Any]
    flops_bindings: Layer[Any]
    untimed: FrozenSet[int]
    dispatch: FrozenSet[int]
    pre_members: FrozenSet[int]
    members: FrozenSet[int]
    #: The buffers the access records priced, after the rewrite and before
    #: it (`physical_access_shapes`): a fused attention streams the
    #: rank-local arriving input, not the kernel's gathered one.
    access_shapes: Layer[Shape]
    pre_access_shapes: Layer[Shape]
    #: Each leaf on a MoE dispatch's routed buffer, after the rewrite and
    #: before it, with the launch it runs on the rank — read off the routed
    #: rows that leaf is handed (`Analysis.routed`, `access.routed_launches`).
    pre_routed: Layer[Any]
    routed: Layer[Any]
    #: What a leaf that runs on the step's tokens runs on: the step's rows
    #: (`row_roofline.weight_demand`).
    step_rows: Any
    #: The book every law of the cell is written into and compiled in
    #: (`step_eval.Cell.laws`).
    book: Any
    #: The Ulysses K/V decompression region on the SERVED graph: the rows
    #: the layout rule named (`LayoutPropagation.head_repartition_kv_producers`,
    #: which run on the resident sequence cut before the head exchange), plus
    #: the casts grafted onto their operands — a cast runs on the rows of the
    #: leaf it stands before, so it is in the region exactly when that leaf
    #: is, as a graft is in a MoE dispatch zone exactly when its consumer is.
    kv_region: FrozenSet[int] = frozenset()
    #: The rows' step-loop repetition counts (`Analysis.runtime_layer_counts`:
    #: `1` for ordinary rows; the loop's step expression such as `s_verify - 1`
    #: for rows inside a dynamic `step_loop` block), before and after fusion.
    pre_step_repeats: Optional[Layer[Any]] = None
    step_repeats: Optional[Layer[Any]] = None
    #: Each row's laws as the row carries them, after the rewrite and before
    #: it, by `(uid, whether its operand conversion is dropped on the
    #: card)`: the same at every point of the cell, so written once, by the
    #: first point that prices the row (`phases.compute_per_op_timing`).
    written: Dict[Any, Dict[str, Any]] = field(default_factory=dict)
    pre_written: Dict[Any, Dict[str, Any]] = field(default_factory=dict)

    def admit(self, point: Point) -> None:
        """Refuse `point` where these layers do not answer it: the walk's
        formulas' conditions (`Analysis.admit`) and where its dispatch is
        right (`WalkDomain.admit`, `AnotherWalk`); a count the point leaves
        unset is read at the number the walk pinned it to, and the card at
        the card it was built on. An anchor (`Point.anchor`) still meets the
        formulas' conditions."""
        self.analysis.admit(point.counts)
        point.admit_in(self.rewrite.domain.restrict(self.card), self.pins)

    def at(self, point: Point) -> "LayersAt":
        """The layers read at `point` (`admit`): each layer as a reader asks
        for it (`LayersAt`)."""
        self.admit(point)
        return LayersAt(self, point)


@dataclass
class LayersAt:
    """`ServingLayers` read at one point, layer by layer as a reader asks:
    a layer no reader of the point asks for — the rows' laws the cell
    writes once (`written`), which stay laws — is not read there. Each
    layer is read once (`Point.read`), and two layers that hold one object
    hold the same one read (the point's memo)."""

    _layers: ServingLayers
    _point: Point
    _read: Dict[str, Any] = field(default_factory=dict)

    def __getattr__(self, name: str) -> Any:
        layers = vars(self._layers)
        if name.startswith("_") or name not in layers:
            raise AttributeError(name)
        read = self._read.get(name, _UNREAD)
        if read is _UNREAD:
            read = self._read[name] = self._point.read(
                layers[name], structure=(SpecIRTree, FusedProgram, LawBook))
        return read


#: A layer `LayersAt` has not read yet.
_UNREAD = object()


def build_serving_layers(cell: Any, *,
                          framework_binding: Optional[FrameworkBinding],
                          stage: Optional[int],
                          timed: FrozenSet[str],
                          card: CardEnvironment) -> ServingLayers:
    """A cell's serving layers for one reader configuration
    (`Cell.serving`) on the card `card`, off its walk, its per-rank
    projections (`Cell.physical`) and into its book of laws (`Cell.laws`).
    The readers run under the walk's conditions (`Analysis.assumed`): a
    condition one of them states on the point joins the ones the point is
    checked against.

    Every card fact the build reads — a fusion entry's card keys, a
    launch's, a required edge's, the peak columns a matmul's families need
    — is asked through one recording answerer over `card`
    (`domain.Answers`), and the build's domain is every decision it took
    (`rewrite.domain`): where another card answers them alike, it reads
    this build (`Cell.serving`)."""
    analysis = cell.built_walk()
    answers = Answers(card)
    launches = (framework_binding.precision_launches_for()
                if framework_binding is not None else ())
    unavailable_launches = (
        framework_binding.unavailable_precision_launches_for()
        if framework_binding is not None else ())
    # The output widths the kernels this framework dispatches to require of
    # a declared role (`FrameworkBinding.edge_dtypes_for`), with both halves
    # of each `when:` already answered against this deployment and this walk.
    # Resolved here with the launches, and before them in `edge_dtype`'s
    # order, because an edge is what a launch's operand arrives as.
    required = (framework_binding.edge_dtypes_for(
        analysis.program, analysis, answers)
        if framework_binding is not None else ())
    # One condition, read twice: a launch resolution happens when the
    # framework took one, or when a candidate it declares went unavailable on
    # a card whose capability table participates (an audit gap, never a
    # fallback). Written once so the outer gate and the call below cannot
    # drift apart: with `required` alone pushing the gate open, a second
    # spelling here resolved launches for a cardless walk and invented
    # selector gaps nothing had answered.
    if not card.known:
        # No card was described: a launch its card keys gate is no
        # candidate here (nothing could answer them), and nothing asks.
        launches = tuple(launch for launch in launches
                         if launch.card is sp.true)
    apply_launches = bool(launches) or bool(
        unavailable_launches and card.known)
    # The binding has answered each launch's deployment keys. Materialize
    # the ordered candidates before access reads matmul dtypes: the walk's
    # scheme says what a checkpoint allows, while the card (asked through
    # the answerer) and this list say what the selected launch feeds to
    # hardware, and what each matmul runs at there (`runs_at`). A build on
    # no card asks none.
    precision = analysis.resolved_precision.on_card(
        answers if card.known else None)
    if apply_launches:
        precision = precision.with_launches(
            launches, unavailable_launches=unavailable_launches)
    if required:
        precision = precision.with_required_edge_dtypes(required)
    if card.known or apply_launches or required:
        analysis = replace(analysis, precision=precision)
        projection = PhysicalProjection(analysis)
    else:
        projection = cell.physical()
    pre_tree = cell._pre_tree
    with analysis.assumed():
        from backend.arch.layout.physical import (
            local_definitions, local_node_dims, pairs_share)
        from backend.arch.eval.launch import score_matrix_owner
        from backend.arch.layout.physical_cost import (
            local_symbol_extents,
            physical_access,
            physical_access_after_rewrite,
        )

        # The weights' dominant scale dtype, for the per-row display width.
        scale_dtype_bytes = scale_dtype_to_bpe(
            analysis.dominant_weight_scale_dtype())
        view = (None if stage is None
                else StagePlacement.of(analysis).view(stage))
        selected_instances, raw_step_repeats = analysis.runtime_layer_counts(
            view)
        local_shapes = projection.kernel_shapes
        local_access_shapes = projection.access_shapes
        cost_plan = projection.cost_plan
        local_cost = cost_plan.cost

        serving = rewrite_serving_graph(
            analysis,
            framework_binding=framework_binding,
            stage=view,
            timing_scope=timed,
            local_shapes=local_shapes,
            answers=answers,
        )
        materialized = serving.materialized
        casts = serving.casts
        pre_program = serving.pre_program
        program = serving.program
        rewrite = serving.rewrite
        pre_rewrite = serving.pre_rewrite
        matches = serving.fusion_matches
        pre_cost = _on_program(local_cost, pre_program, materialized.cost,
                               pre_rewrite)
        pre_full_cost = _on_program(
            analysis.cost, pre_program, materialized.cost, pre_rewrite
        )
        pre_shapes = _on_program(
            local_shapes, pre_program, materialized.shapes, pre_rewrite
        )
        pre_access_shapes = _on_program(
            local_access_shapes, pre_program, materialized.shapes, pre_rewrite
        )
        pre_full_shapes = _on_program(
            analysis.shapes, pre_program, materialized.shapes, pre_rewrite
        )
        pre_instances = _on_program(
            selected_instances, pre_program, materialized.instances,
            pre_rewrite
        )
        cast_layers = (
            cast_facts(
                casts,
                local_shapes=pre_shapes,
                full_shapes=pre_full_shapes,
                instances=pre_instances,
            )
            if casts else None
        )
        if cast_layers is not None:
            pre_cost = _on_program(
                pre_cost, pre_program, cast_layers.local_cost, pre_rewrite)
            pre_full_cost = _on_program(
                pre_full_cost, pre_program, cast_layers.full_cost,
                pre_rewrite)
            pre_shapes = _on_program(
                pre_shapes, pre_program, cast_layers.local_shapes,
                pre_rewrite)
            pre_access_shapes = _on_program(
                pre_access_shapes, pre_program, cast_layers.local_shapes,
                pre_rewrite)
            pre_full_shapes = _on_program(
                pre_full_shapes, pre_program, cast_layers.full_shapes,
                pre_rewrite)
            pre_instances = _on_program(
                pre_instances, pre_program, cast_layers.instances,
                pre_rewrite)

        if not pre_rewrite.is_identity():
            # The graft changed the graph the access derivation reads: the
            # cast is a node with its own read and write, the collective is
            # one of its own, and the consumer's conversion number is gone
            # from its row. Deriving over the analysis's program would know
            # neither. An insertion-free rewrite takes the same derivation
            # below.
            pre_access = physical_access_after_rewrite(
                analysis,
                program=pre_program,
                rewrite=pre_rewrite,
                full_cost=pre_full_cost,
                physical_cost=pre_cost,
                full_shapes=pre_full_shapes,
                physical_shapes=pre_access_shapes,
                scale_dtype_bytes=scale_dtype_bytes,
                projection=projection,
            )
        else:
            base_access = physical_access(
                analysis,
                scale_dtype_bytes=scale_dtype_bytes,
                projection=projection,
            )
            pre_access = _on_program(base_access, pre_program)
        pre_kv_access = _on_program(cache_mod.kv_access(analysis), pre_program)

        cost = pre_cost.rebase(rewrite, program, Cost.combine)
        kv_access = pre_kv_access.rebase(
            rewrite, program, cache_mod.KVAccess.union)
        full_cost = pre_full_cost.rebase(rewrite, program, Cost.combine)
        replica_cost = _on_program(
            analysis.replica_cost, pre_program, materialized.cost,
            pre_rewrite
        ).rebase(rewrite, program, Cost.combine)
        # The substitution records ride the same rebase as the costs they
        # describe: a fused node's record is the union of its origins'.
        flops_bindings = _on_program(
            cost_plan.flops_bindings, pre_program,
            None if cast_layers is None else cast_layers.flops_bindings,
            None if cast_layers is None else pre_rewrite,
        ).rebase(rewrite, program, merge_bindings)
        cached = kept_rows(analysis)
        shapes = rebase_shapes(
            pre_program,
            pre_shapes,
            program,
            rewrite,
            preserve=frozenset(cached),
        )
        access_shapes = rebase_shapes(
            pre_program,
            pre_access_shapes,
            program,
            rewrite,
            preserve=frozenset(cached),
        )
        full_shapes = rebase_shapes(
            pre_program,
            pre_full_shapes,
            program,
            rewrite,
            preserve=frozenset(cached),
        )
        # A launch across a seam runs once per seam, and a member it took
        # only some runs of keeps the rest (`Rewrite.taken`).
        stage_of = analysis.rule.stage_of(analysis)
        instances = pre_instances.rebase_counts(
            rewrite, program,
            None if view is None else (
                lambda uid, it: stage_of(pre_program, uid, it) == view.stage))
        # Dynamic `step_loop` repetition counts follow every node inside a
        # step-loop block — original leaves, grafted collectives, grafted
        # casts, and fused kernels inside that block.
        pre_step_repeats, step_repeats = analysis.project_step_repeats(
            raw_step_repeats, pre_program, rewrite, program)
        pre_ratios = _ratios(
            _on_program(analysis.active_share, pre_program),
            pre_program,
            materialized.instances,
            pre_rewrite,
        )
        ratios = pre_ratios.rebase(rewrite, program, min)

        if rewrite.is_identity():
            access = Layer(program, dict(pre_access.values))
        else:
            access = physical_access_after_rewrite(
                analysis,
                program=program,
                rewrite=rewrite,
                full_cost=full_cost,
                physical_cost=cost,
                full_shapes=full_shapes,
                physical_shapes=access_shapes,
                scale_dtype_bytes=scale_dtype_bytes,
                projection=projection,
            )

        # Each leaf on a routed buffer, with the launch it runs on the rank
        # (`Analysis.routed`): what its padded launch is read off. A grafted
        # cast carries the tensor its reader is handed (`CastSite.consumer`),
        # so it runs that reader's launch.
        launches = dict(analysis.routed)
        for site in (casts.sites if casts else ()):
            if site.consumer not in analysis.routed:
                continue
            launch = analysis.routed[site.consumer]
            earlier = launches.setdefault(site.node.uid, launch)
            if earlier != launch:
                # One copy read by several readers (CSE) is one tensor, so
                # one launch: its readers must be handed the same rows.
                raise ValueError(
                    f"{site.node.display_path}: its readers run different "
                    f"routed launches ({earlier!r} vs {launch!r})")
        pre_routed = routed_launches(pre_program, pre_access, launches)
        routed = routed_launches(program, access, launches)

        comm_bytes = materialized.comm_bytes.rebase(rewrite, program, _sum)
        comm_meta = materialized.comm_meta.rebase(rewrite, program, _first)
        pre_node_dims = _on_program(analysis.node_dims, pre_program)
        pre_definitions = _on_program(_node_definitions(analysis),
                                      pre_program)
        # The function constants each launch takes: a fused kernel's are the
        # ones its origins took (`union_consts`).
        pre_consts = _on_program(analysis.consts, pre_program)
        consts = pre_consts.rebase(rewrite, program, union_consts)
        # Binding stays global on Analysis; layout names the cut. Project
        # here so the timing export evaluates weight templates on the same
        # per-rank slot dims FLOPs already uses. Using the unsharded (N, K)
        # next to a sharded `shape_in` is what killed F.linear on TP linears.
        # Symbols that exist only as factors of a merged axis are answered by
        # the weight-axis contracts' proven per-rank extents. Each frame is
        # projected on the node it belongs to, before the rewrite: a fused
        # node's frame is its first origin's (`_first`), and only that
        # origin's axes say what its names are on a rank — the fused node's
        # surfaces join members that run at different per-rank extents of
        # one name (under CP a GDN prep's gates are on the rank's tokens,
        # its q/k/v on the gathered sequence).
        local_symbols_by_uid = local_symbol_extents(analysis)

        def _projected(graph, dims_layer, globals_, locals_):
            projected_dims = {}
            for uid, dims in dims_layer.values.items():
                if dims is None:
                    projected_dims[uid] = None
                    continue
                node = graph.by_uid(uid)
                global_shape = globals_.values.get(uid)
                local_shape = locals_.values.get(uid)
                if node is None or global_shape is None or local_shape is None:
                    # A node's dims are per rank only off its two shapes; a
                    # node that has dims and not both shapes would publish
                    # the global ones under a per-rank name.
                    raise ValueError(
                        f"node {uid} "
                        f"({'not in the graph' if node is None else node.display_path}) "
                        f"has dims but no "
                        f"{'global' if global_shape is None else 'per-rank'} "
                        f"shape to project them by")
                projected_dims[uid] = local_node_dims(
                    node, dims, global_shape, local_shape,
                    local_symbols=local_symbols_by_uid.get(uid), program=graph,
                    pairs_share=_pairs_share(graph, node, globals_, locals_))
            return Layer(graph, projected_dims)

        def _pairs_share(graph, node, globals_, locals_):
            # The share of the score matrix's cells off the matrix's owner
            # (a fused kernel's absorbed attention kernel), the matrix the
            # FLOPs and the gathered pairs are read off.
            owner = score_matrix_owner(node, graph, locals_)
            if owner is None:
                return None
            return pairs_share(owner.op, globals_.values[owner.uid],
                               locals_.values[owner.uid])

        projected_pre_dims = _projected(pre_program, pre_node_dims,
                                        pre_full_shapes, pre_shapes)
        node_dims = projected_pre_dims.rebase(rewrite, program, _first)

        def _projected_definitions(graph, layer, globals_, locals_):
            # Per rank beside the frames `_projected` makes: a definition
            # explains the number its frame binds (`local_definitions`).
            def projected(uid: int, defs: Any):
                owner = score_matrix_owner(graph.by_uid(uid), graph, locals_)
                query_shapes = (
                    None if owner is None
                    else (globals_.values[owner.uid],
                          locals_.values[owner.uid]))
                return local_definitions(
                    defs, share=_pairs_share(graph, graph.by_uid(uid),
                                             globals_, locals_),
                    global_shape=globals_.values[uid],
                    local_shape=locals_.values[uid],
                    analysis=analysis, node=graph.by_uid(uid),
                    query_shapes=query_shapes, query_node=owner)

            return Layer(graph, {
                uid: projected(uid, defs)
                for uid, defs in layer.values.items()})

        pre_definitions = _projected_definitions(
            pre_program, pre_definitions, pre_full_shapes, pre_shapes)
        definitions = pre_definitions.rebase(rewrite, program, _first)

        untimed = set(_untimed_uids(pre_program, timed, materialized.comm_meta))
        for fused_uid, origins in rewrite.origins.items():
            if any(uid in untimed for uid in origins):
                untimed.add(fused_uid)

    # What a leaf that runs on the step's tokens runs on: the walk's batch
    # times its query block; an encode step has no query block, and its
    # tokens are its requests.
    binding = analysis.binding
    step_tokens = value_of(binding["B"]) * (
        value_of(binding["s_query"]) if "s_query" in binding else 1)
    # The cell's one book, for the rows after the rewrite and before it (a
    # fused kernel's absorbed parts read their laws off the rows before)
    # and for every other reader of the cell.
    book = cell.laws
    pre_flops_bindings = _on_program(
        cost_plan.flops_bindings, pre_program,
        None if cast_layers is None else cast_layers.flops_bindings,
        None if cast_layers is None else pre_rewrite)
    # Where the build is right (`WalkDomain`): every decision it took off
    # what it did not fix — the card, asked through its answerer, and the
    # extents the walk left laws — and the counts its walk took as numbers
    # (a pinned count read at another number is another walk). Stated once
    # every layer is built: no card is asked after this.
    rewrite = replace(rewrite, domain=rewrite.domain.meet(
        answers.close()).meet(pinned_domain(cell.pins)))
    return ServingLayers(
        analysis=analysis, pre_tree=pre_tree, materialized=materialized,
        pre_program=pre_program, program=program, rewrite=rewrite,
        fusion_matches=matches,
        post_tree=materialize_tree(pre_program, program, rewrite),
        pins=dict(cell.pins), card=card,
        pre_cost=pre_cost, cost=cost, pre_full_cost=pre_full_cost,
        full_cost=full_cost, replica_cost=replica_cost,
        pre_shapes=pre_shapes, shapes=shapes,
        pre_full_shapes=pre_full_shapes, full_shapes=full_shapes,
        pre_access=pre_access, access=access, pre_kv_access=pre_kv_access,
        kv_access=kv_access, pre_instances=pre_instances,
        instances=instances, pre_step_repeats=pre_step_repeats,
        step_repeats=step_repeats, pre_ratios=pre_ratios, ratios=ratios,
        comm_bytes=comm_bytes, comm_meta=comm_meta,
        pre_node_dims=projected_pre_dims,
        node_dims=node_dims, pre_definitions=pre_definitions,
        definitions=definitions, pre_consts=pre_consts, consts=consts,
        pre_flops_bindings=pre_flops_bindings,
        flops_bindings=flops_bindings, untimed=frozenset(untimed),
        dispatch=program.routed_uids,
        pre_members=pre_program.dispatch_members,
        members=program.dispatch_members,
        access_shapes=access_shapes, pre_access_shapes=pre_access_shapes,
        pre_routed=pre_routed, routed=routed,
        step_rows=step_tokens, book=book,
        kv_region=frozenset(analysis.rule.head_repartition_kv_producers) | {
            site.node.uid for site in (casts.sites if casts else ())
            if site.consumer in analysis.rule.head_repartition_kv_producers})
