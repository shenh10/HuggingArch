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
class ArchitectureGatedClause:
    """One matching `when:` alternative whose `required_architectures` unlock
    the fused op on `phases`, alongside its remaining non-architecture gates."""

    required_architectures: Tuple[str, ...]
    phases: Tuple[str, ...]
    other_gates: Tuple[Tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class ArchitectureGatedFusion:
    """A fused op that the real serving-graph rewrite (`rewrite_serving_graph`
    with `Framework.rewrite` specificity & preemption order) unlocks once one
    of its `required_architectures` is served via `serve_as_architectures`.

    `clauses` preserves exact per-alternative `(required_architectures, phases,
    other_gates)` correspondence; `clause_gates` exposes the deduplicated
    per-clause gate tuples (each inner tuple has unique keys, so `dict(clause)`
    never drops keys).
    """

    fused_op: str
    required_architectures: Tuple[str, ...]
    phases: Tuple[str, ...]
    clause_gates: Tuple[Tuple[Tuple[str, Any], ...], ...] = ()
    clauses: Tuple[ArchitectureGatedClause, ...] = ()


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


def _bind_serving_analysis(
    analysis: Any,
    framework_binding: Optional[FrameworkBinding],
    answers: Answers,
    card: CardEnvironment,
) -> Tuple[Any, bool]:
    """Apply `framework_binding`'s card precision, launches, and required edge
    dtypes to `analysis` — the single owner shared by `build_serving_layers`
    and `architecture_gated_fusions`."""
    launches = (framework_binding.precision_launches_for()
                if framework_binding is not None else ())
    unavailable_launches = (
        framework_binding.unavailable_precision_launches_for()
        if framework_binding is not None else ())
    required = (framework_binding.edge_dtypes_for(
        analysis.program, analysis, answers)
        if framework_binding is not None else ())
    if not card.known:
        launches = tuple(launch for launch in launches
                         if launch.card is sp.true)
    apply_launches = bool(launches) or bool(
        unavailable_launches and card.known)
    precision = analysis.resolved_precision.on_card(
        answers if card.known else None)
    if apply_launches:
        precision = precision.with_launches(
            launches, unavailable_launches=unavailable_launches)
    if required:
        precision = precision.with_required_edge_dtypes(required)
    changed = bool(card.known or apply_launches or required)
    if changed:
        return replace(analysis, precision=precision), True
    return analysis, False


def _symbolic_phase_analysis(
    resolved: Any,
    phase: str,
    parallel: ParallelConfig,
    precision: PrecisionProfile,
) -> Any:
    """Symbolic prefill/decode walk matching `StepEvaluation.as_deployment()`
    and `Cell.walk` (phase variant rebind, sampled-head splice, precision,
    and `dp_attention`)."""
    dep = Deployment(Program.of(resolved), config=parallel).at(
        batch=1, input_tokens=128, output_tokens=1, logit_positions=1,
    )
    if phase != PREFILL:
        dep = dep.during(phase)
    dep = dep.with_precision(precision).with_dims(
        dp_attention=parallel.dp_attention)
    workload, _point = dep.workload.symbolic()
    workload = replace(workload, logit_positions=1)
    return replace(dep, workload=workload).analyze()


def _holds_ignoring_server_flag(when: Any, deployment: ServingDeployment) -> bool:
    """Evaluate every deployment key of `when` (`activation_dtype`,
    `kv_block_size`, `tensor_parallel`, `expert_parallel`) through
    `DispatchCondition.holds_for`, relaxing only `when.server_flag`."""
    if when.server_flag is None:
        return when.holds_for(deployment)
    flag_dep = replace(
        deployment,
        server_flags=tuple(sorted({
            **dict(deployment.server_flags),
            when.server_flag[0]: when.server_flag_value,
        }.items())),
    )
    return when.holds_for(flag_dep)


def _scheme_ops_present(op_name: str, walked_ops: FrozenSet[str]) -> bool:
    """Cheap necessary condition: every non-optional op in `op_name`'s naive
    pattern appears in `walked_ops` (with grafted cast ops always allowed)."""
    scheme = FUSION_SCHEMES.get(op_name)
    if scheme is None:
        return False
    pattern = scheme.naive_pattern
    if pattern.parallel is not None:
        return any(pattern.parallel.accepts_op(op) for op in walked_ops)
    for spec in pattern.nodes.values():
        if not spec.optional and not any(
            spec.accepts_op(op) for op in walked_ops
        ):
            return False
    return True


def _witness_cards_for(
    clauses: Sequence[Any],
    explicit_card: Optional[CardEnvironment],
) -> Tuple[CardEnvironment, ...]:
    """Cards on which to evaluate a candidate architecture.

    When the caller pinned `gpu_sku`, that exact `CardEnvironment` is the only
    card.  Otherwise derive minimal representative witness cards from the
    candidate clauses' declared `(device, compute_capability, requires_peaks)`
    so baseline and candidate always run on the same concrete card environment.
    """
    if explicit_card is not None:
        return (explicit_card,)
    by_dev_cc: Dict[Tuple[Optional[str], int], set[str]] = {}
    for when in clauses:
        devices = when.device or (
            ("cuda",) if "cuda" not in when.refused_devices else (None,)
        )
        for dev in devices:
            if dev is not None and dev in when.refused_devices:
                continue
            if when.min_compute_capability is not None:
                cc = CardEnvironment.capability_of(when.min_compute_capability)
            elif when.below_compute_capability is not None:
                cc = max(
                    0,
                    CardEnvironment.capability_of(
                        when.below_compute_capability) - 10,
                )
            elif dev == "cuda":
                cc = 90
            else:
                cc = 0
            by_dev_cc.setdefault((dev, cc), set()).update(when.requires_peaks)
    if not by_dev_cc:
        return (UNKNOWN_CARD,)
    return tuple(
        CardEnvironment(cc, dev, frozenset(peaks))
        for (dev, cc), peaks in sorted(
            by_dev_cc.items(), key=lambda item: (item[0][0] or "", item[0][1])
        )
    )


def _prepare_pre_fusion(
    raw_analysis: Any,
    deployed_binding: FrameworkBinding,
    card: CardEnvironment,
) -> Tuple[Any, Any, Any, Any, Rewrite, Answers]:
    """Bind precision/launches/edge-dtypes and materialize comm + casts ONCE
    for a `(raw_analysis, precision_signature, card)` tuple."""
    from backend.arch.layout.materializer import materialize_comm_tree

    answers = Answers(card)
    bound_analysis, _changed = _bind_serving_analysis(
        raw_analysis, deployed_binding, answers, card)
    with bound_analysis.assumed():
        local_shapes = PhysicalProjection(bound_analysis).kernel_shapes
        materialized = materialize_comm_tree(bound_analysis)
        casts = materialize_casts(bound_analysis, materialized)
        materialized = materialized.with_payload_widths(
            exchange_widths(bound_analysis, casts, materialized))
        pre_program = casts.program
        pre_rewrite = materialized.rewrite.then(casts.rewrite)
    return (bound_analysis, local_shapes, pre_program, pre_rewrite, answers)


def _fusion_affected(fusion: Any, added_archs: FrozenSet[str]) -> bool:
    cond = fusion.condition
    if cond is None:
        return False
    return bool(
        (set(cond.architectures) & added_archs)
        or (set(cond.excluded_architectures) & added_archs)
    )


def _same_fusion_sans_extra(left: Any, right: Any) -> bool:
    return (
        left.scheme_name == right.scheme_name
        and left.condition == right.condition
        and left.crosses == right.crosses
        and left.card == right.card
    )


def _framework_counts(
    bound_analysis: Any,
    local_shapes: Any,
    pre_program: Any,
    pre_rewrite: Rewrite,
    deployed_binding: FrameworkBinding,
    card: CardEnvironment,
    answers: Answers,
    *,
    prefix_cache: Optional[
        Tuple[Tuple[Any, ...], list, Tuple[bool, ...], FrozenSet[str]]
    ] = None,
) -> Tuple[
    Optional[Dict[str, int]],
    Optional[Tuple[Tuple[Any, ...], list, Tuple[bool, ...], FrozenSet[str]]],
]:
    """Run `Framework.of(deployed_binding).rewrite(...)` on an already-prepared
    pre-fusion graph, reusing the unaffected prefix and skipping baseline-dead
    unaffected fusions when no earlier fusion was excluded by `added_archs`."""
    from backend.arch.eval.fusion_order import refuse_tied_preemption

    fw = Framework.of(deployed_binding, FUSION_SCHEMES, card)
    fusions = fw.fusions
    extra_archs = frozenset(deployed_binding.deployment.serve_as_architectures)
    start_idx = 0
    program = pre_program
    rewrite = Rewrite()
    skip_indices: FrozenSet[int] = frozenset()
    if prefix_cache is not None:
        base_fusions, snapshots, base_matched, base_extra = prefix_cache
        added_archs = extra_archs - base_extra
        limit = min(len(fusions), len(base_fusions))
        first_diff = 0
        while (first_diff < limit
               and _same_fusion_sans_extra(
                   fusions[first_diff], base_fusions[first_diff])
               and not _fusion_affected(fusions[first_diff], added_archs)):
            first_diff += 1
        # Stop before any earlier fusion that could tie on specificity with an
        # affected fusion later in the list (`refuse_tied_preemption`).
        later = fusions[first_diff:]
        start_idx = first_diff
        for idx in range(first_diff):
            pat = fusions[idx].scheme.naive_pattern
            if any(
                r.scheme_name != fusions[idx].scheme_name
                and pat.may_take_same_nodes(r.scheme.naive_pattern)
                for r in later
            ):
                start_idx = idx
                break
        program, rewrite = snapshots[start_idx]

        # Monotonic contraction: if `added_archs` excludes NO baseline fusion
        # (via `excluded_architectures`), adding more fusions only removes
        # unfused nodes, so any unaffected fusion that matched nothing on the
        # baseline graph (and cannot tie with any affected fusion) still
        # matches nothing.
        same_table = (len(fusions) == len(base_fusions)
                      and all(_same_fusion_sans_extra(a, b)
                              for a, b in zip(
                                  fusions, base_fusions, strict=True)))
        has_exclusion = any(
            f.condition is not None
            and bool(set(f.condition.excluded_architectures) & added_archs)
            for f in fusions
        )
        if same_table and not has_exclusion:
            affected = [
                f for f in fusions if _fusion_affected(f, added_archs)
            ]
            skippable: set[int] = set()
            for idx in range(start_idx, len(fusions)):
                f = fusions[idx]
                if base_matched[idx] or _fusion_affected(f, added_archs):
                    continue
                pat = f.scheme.naive_pattern
                if any(
                    a.scheme_name != f.scheme_name
                    and pat.may_take_same_nodes(a.scheme.naive_pattern)
                    for a in affected
                ):
                    continue
                skippable.add(idx)
            skip_indices = frozenset(skippable)

    snapshots_out: Optional[list] = (
        [(pre_program, Rewrite())] if prefix_cache is None else None
    )
    matched_out: Optional[list[bool]] = (
        [] if prefix_cache is None else None
    )
    with bound_analysis.assumed():
        try:
            for index in range(start_idx, len(fusions)):
                if index in skip_indices:
                    continue
                refuse_tied_preemption(
                    fw.name, fusions, index, program, bound_analysis,
                    local_shapes, pre_rewrite, answers.env)
                program, step = fusions[index].rewrite(
                    program, bound_analysis, local_shapes, pre_rewrite,
                    answers)
                rewrite = rewrite.then(step)
                if snapshots_out is not None and matched_out is not None:
                    snapshots_out.append((program, rewrite))
                    matched_out.append(bool(step.origins))
        except ValueError as exc:
            if "equally specific" in str(exc):
                return None, None
            raise
    full_rewrite = pre_rewrite.then(rewrite)
    matches = fusion_matches(pre_program, program, full_rewrite, FUSION_SCHEMES)
    counts: Dict[str, int] = {}
    for row in matches:
        op = row["fused_op"]
        counts[op] = counts.get(op, 0) + 1
    out_prefix = (
        (fusions, snapshots_out, tuple(matched_out), extra_archs)
        if snapshots_out is not None and matched_out is not None else None
    )
    return counts, out_prefix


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
    (`_bind_serving_analysis → rewrite_serving_graph` with full `Framework.rewrite`
    specificity and cross-op preemption order) unlocks on `resolved`'s prefill
    or decode walk once one of their `when: architectures` classes is served
    via `serve_as_architectures`.

    - Always evaluates `activation_dtype`, `kv_block_size`, `tensor_parallel`,
      and `expert_parallel` against the walk's resolved precision and mesh.
    - When `gpu_sku` is provided, evaluates card predicates (`device`, compute
      capability, peaks) on that exact card; when omitted, evaluates minimal
      representative witness cards derived from the candidate clauses so both
      baseline and candidate share one consistent card environment.
    - When `framework_options` is provided, evaluates server flags at those
      exact settings; when omitted (`None`), runs the default-flag pass first
      and probes any remaining `server_flag`-gated candidates separately so a
      default-off flagged fusion cannot preempt a default-on fusion.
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
    errs = eff_parallel.validate()
    if errs:
        raise ValueError("; ".join(errs))
    eff_precision = (precision if isinstance(precision, PrecisionProfile)
                     else PrecisionProfile.from_request(precision))

    by_op: Dict[str, list] = {}
    for op_name, impl in binding.op_implementations:
        if op_name in FUSION_SCHEMES:
            by_op.setdefault(op_name, []).append(impl)

    # Record per (op_name, clause_key) the unlocking archs & phases so
    # `ArchitectureGatedClause` preserves exact per-clause correspondence.
    clause_hits: Dict[
        Tuple[str, Tuple[str, ...], Tuple[Tuple[str, Any], ...]],
        set[str],
    ] = {}

    # A single-token decode step cannot shard its sequence axis under
    # Megatron sequence parallelism (`IndivisibleSequence`); only prefill runs.
    phases = (PREFILL,) if eff_parallel.sequence_parallel else (PREFILL, DECODE)
    for phase in phases:
        raw_analysis = _symbolic_phase_analysis(
            resolved, phase, eff_parallel, eff_precision)
        base_dep = ServingDeployment.at(
            activation_dtype=raw_analysis.resolved_precision.model_dtype,
            kv_block_size=binding.kv_block_size,
            tensor_parallel=eff_parallel.tp_attention,
            expert_parallel=eff_parallel.ep_moe,
            server_flags=framework_options,
            serve_as_architectures=extra_archs,
        )
        classes = set(raw_analysis.program.architectures) | set(extra_archs)

        # Quick necessary-condition op inventory (includes grafted ops so
        # quantised-cast fusions are never filtered out prematurely).
        from .materialize_cast import GRAFTED_OPS
        walked_ops = frozenset(
            n.op for n in raw_analysis.program.walked_nodes()
            if n.op and not n.children
        ) | GRAFTED_OPS

        # Cache pre-fusion prep (PhysicalProjection + comm + casts) keyed on
        # `(card, server_flags, activation_dtype, required_edge_dtypes)` so
        # every candidate architecture with identical precision/edge-dtypes
        # reuses ONE prep, and cache baseline counts + prefix snapshots per
        # `(dep, card)`.
        pre_cache: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
        base_cache: Dict[
            Tuple[ServingDeployment, CardEnvironment],
            Tuple[
                Optional[Dict[str, int]],
                Optional[Tuple[
                    Tuple[Any, ...], list, Tuple[bool, ...], FrozenSet[str]
                ]],
            ],
        ] = {}

        def _get_pre(
            dep: ServingDeployment, card: CardEnvironment
        ) -> Tuple[FrameworkBinding, Tuple[Any, ...]]:
            deployed = binding.deployed(dep, card=card if card.known else None)
            ans = Answers(card)
            req = deployed.edge_dtypes_for(
                raw_analysis.program, raw_analysis, ans)
            pkey = (card, dep.server_flags, dep.activation_dtype, req)
            if pkey not in pre_cache:
                pre_cache[pkey] = _prepare_pre_fusion(
                    raw_analysis, deployed, card)
            return deployed, pre_cache[pkey]

        # Collect candidate clauses per architecture class (separated into
        # default-pass clauses and optional server-flag-only probe clauses).
        # Prune any clause that returns zero matches on the unfused pre_program:
        # fusions only absorb unfused nodes (monotonic contraction), so a clause
        # with zero matches on pre_program can never fire in Framework.rewrite.
        raw_default_clauses: list[Tuple[str, Any, Any]] = []
        raw_flagged_clauses: list[Tuple[str, Any, Any]] = []
        explicit_answers = Answers(card_env) if card_env is not None else None

        for op_name, impls in by_op.items():
            if not _scheme_ops_present(op_name, walked_ops):
                continue
            for impl in impls:
                for when in impl.whens:
                    if when.graph.phase and phase not in when.graph.phase:
                        continue
                    if set(when.graph.excluded_architectures) & classes:
                        continue
                    archs = when.graph.architectures
                    if not archs or (set(archs) & classes):
                        continue
                    if (explicit_answers is not None
                            and not explicit_answers.decide(
                                when.card_predicate())):
                        continue
                    if when.holds_for(base_dep):
                        raw_default_clauses.append((op_name, impl, when))
                    elif (framework_options is None
                          and when.server_flag is not None
                          and _holds_ignoring_server_flag(when, base_dep)):
                        raw_flagged_clauses.append((op_name, impl, when))

        if not raw_default_clauses and not raw_flagged_clauses:
            continue

        # Sound pre_program viability check: test each unique
        # `(op_name, crosses, graph_cond, card)` once against the phase's
        # unfused pre_program.  Only skip pruning for a clause if one of its
        # required architectures actually changes `binding.edge_dtypes_for`.
        arch_affecting_edge_dtypes: FrozenSet[str] = frozenset(
            arch
            for entry in binding.edge_dtypes
            for w in entry.whens
            for arch in (*w.graph.architectures, *w.graph.excluded_architectures)
        )
        viability_cache: Dict[Tuple[str, Optional[str], Any, CardEnvironment], bool] = {}

        def _clause_viable(op_name: str, impl: Any, when: Any) -> bool:
            # Cheap whole-program check first (`routed`, `block_reads_stream`).
            if not when.graph.admits_program(
                raw_analysis.program,
                raw_analysis,
                extra_architectures=frozenset(when.graph.architectures),
            ):
                return False
            if set(when.graph.architectures) & arch_affecting_edge_dtypes:
                return True
            for w_card in _witness_cards_for([when], card_env):
                vkey = (op_name, impl.crosses, when.graph, w_card)
                if vkey not in viability_cache:
                    _dep_b, pre = _get_pre(base_dep, w_card)
                    bound_an, lshapes, pre_prog, pre_rw, _ans = pre
                    fusion = Fusion.named(
                        op_name, FUSION_SCHEMES, when.graph, impl.crosses,
                        sp.true,
                        extra_architectures=frozenset(
                            when.graph.architectures),
                    )
                    with bound_an.assumed():
                        _p, step = fusion.rewrite(
                            pre_prog, bound_an, lshapes, pre_rw,
                            Answers(w_card))
                    viability_cache[vkey] = bool(step.origins)
                if viability_cache[vkey]:
                    return True
            return False

        arch_default_clauses: Dict[str, list[Tuple[str, Any]]] = {}
        arch_flagged_clauses: Dict[str, list[Tuple[str, Any]]] = {}
        for op_name, impl, when in raw_default_clauses:
            if _clause_viable(op_name, impl, when):
                for arch in when.graph.architectures:
                    arch_default_clauses.setdefault(arch, []).append(
                        (op_name, when))
        for op_name, impl, when in raw_flagged_clauses:
            if _clause_viable(op_name, impl, when):
                for arch in when.graph.architectures:
                    arch_flagged_clauses.setdefault(arch, []).append(
                        (op_name, when))

        all_cand_archs = sorted(
            set(arch_default_clauses) | set(arch_flagged_clauses))
        if not all_cand_archs:
            continue

        # Equivalence-group architectures that unlock the exact same clauses on
        # this phase, avoiding redundant full `Framework.rewrite` passes.
        def _arch_sig(arch: str) -> Tuple[Any, Any]:
            d = tuple(sorted(
                (op, _clause_gates(w))
                for op, w in arch_default_clauses.get(arch, ())
            ))
            f = tuple(sorted(
                (op, _clause_gates(w))
                for op, w in arch_flagged_clauses.get(arch, ())
            ))
            return (d, f)

        groups: Dict[Tuple[Any, Any], list[str]] = {}
        for arch in all_cand_archs:
            groups.setdefault(_arch_sig(arch), []).append(arch)

        def _get_base(
            dep: ServingDeployment, card: CardEnvironment
        ) -> Tuple[Optional[Dict[str, int]], Optional[Tuple[Tuple[Any, ...], list]]]:
            key = (dep, card)
            if key not in base_cache:
                deployed, pre = _get_pre(dep, card)
                bound_an, lshapes, pre_prog, pre_rw, ans = pre
                base_cache[key] = _framework_counts(
                    bound_an, lshapes, pre_prog, pre_rw, deployed, card, ans)
            return base_cache[key]

        def _eval_candidate(
            b_dep: ServingDeployment,
            c_dep: ServingDeployment,
            card: CardEnvironment,
        ) -> Tuple[Optional[Dict[str, int]], Optional[Dict[str, int]]]:
            base_c, base_prefix = _get_base(b_dep, card)
            if base_c is None:
                return None, None
            c_deployed, c_pre = _get_pre(c_dep, card)
            _b_deployed, b_pre = _get_pre(b_dep, card)
            bound_an, lshapes, pre_prog, pre_rw, ans = c_pre
            # Reuse baseline prefix snapshots when pre-fusion graph is identical.
            reuse = base_prefix if c_pre is b_pre else None
            cand_c, _ = _framework_counts(
                bound_an, lshapes, pre_prog, pre_rw, c_deployed, card, ans,
                prefix_cache=reuse)
            return base_c, cand_c

        def _record_unlocks(
            unlocked_ops: set[str],
            group_archs: Sequence[str],
            source_clauses: Sequence[Tuple[str, Any]],
            card: CardEnvironment,
        ) -> None:
            card_ans = Answers(card)
            group_set = set(group_archs)
            for op_name, when in source_clauses:
                if op_name not in unlocked_ops:
                    continue
                if card.known and not card_ans.decide(when.card_predicate()):
                    continue
                matched_archs = tuple(sorted(
                    set(when.graph.architectures) & group_set))
                if not matched_archs:
                    continue
                hit_key = (op_name, matched_archs, _clause_gates(when))
                clause_hits.setdefault(hit_key, set()).add(phase)

        for group_archs in groups.values():
            rep_arch = group_archs[0]
            default_src = arch_default_clauses.get(rep_arch, ())
            flagged_src = arch_flagged_clauses.get(rep_arch, ())

            # Pass 1: actual deployment flags (or defaults).
            pass1_unlocked: set[str] = set()
            if default_src:
                cand_dep = replace(
                    base_dep,
                    serve_as_architectures=tuple(sorted(
                        set(extra_archs) | {rep_arch})),
                )
                witnesses = _witness_cards_for(
                    [w for _, w in default_src], card_env)
                for w_card in witnesses:
                    base_c, cand_c = _eval_candidate(base_dep, cand_dep, w_card)
                    if base_c is None or cand_c is None:
                        continue
                    unlocked = {
                        op for op, cnt in cand_c.items()
                        if cnt > base_c.get(op, 0)
                    }
                    if unlocked:
                        pass1_unlocked.update(unlocked)
                        _record_unlocks(unlocked, group_archs, default_src, w_card)

            # Pass 2: only when caller left `framework_options=None`, probe
            # each distinct `server_flag` override separately so default-off
            # flagged fusions cannot preempt Pass-1 default fusions.
            if flagged_src:
                by_flag: Dict[Tuple[str, Any], list[Tuple[str, Any]]] = {}
                for op_name, when in flagged_src:
                    flag_pair = (when.server_flag[0], when.server_flag_value)
                    by_flag.setdefault(flag_pair, []).append((op_name, when))
                for (flag_name, flag_val), flag_clauses in by_flag.items():
                    flag_base_dep = replace(
                        base_dep,
                        server_flags=tuple(sorted({
                            **dict(base_dep.server_flags),
                            flag_name: flag_val,
                        }.items())),
                    )
                    flag_cand_dep = replace(
                        flag_base_dep,
                        serve_as_architectures=tuple(sorted(
                            set(extra_archs) | {rep_arch})),
                    )
                    witnesses = _witness_cards_for(
                        [w for _, w in flag_clauses], card_env)
                    for w_card in witnesses:
                        base_c, cand_c = _eval_candidate(
                            flag_base_dep, flag_cand_dep, w_card)
                        if base_c is None or cand_c is None:
                            continue
                        unlocked = {
                            op for op, cnt in cand_c.items()
                            if cnt > base_c.get(op, 0)
                            and op not in pass1_unlocked
                        }
                        if unlocked:
                            _record_unlocks(
                                unlocked, group_archs, flag_clauses, w_card)

    # Aggregate into ArchitectureGatedFusion per fused_op, preserving exact
    # per-clause `(required_architectures, phases, other_gates)` entries.
    by_op_clauses: Dict[str, Dict[Tuple[Tuple[str, Any], ...], Dict[str, set]]] = {}
    for (op_name, archs, gates), ph_set in clause_hits.items():
        slot = by_op_clauses.setdefault(op_name, {}).setdefault(
            gates, {"archs": set(), "phases": set()})
        slot["archs"].update(archs)
        slot["phases"].update(ph_set)

    out: list[ArchitectureGatedFusion] = []
    for op_name, gate_map in sorted(by_op_clauses.items()):
        clauses = tuple(
            ArchitectureGatedClause(
                required_architectures=tuple(sorted(info["archs"])),
                phases=tuple(sorted(info["phases"])),
                other_gates=gates,
            )
            for gates, info in sorted(gate_map.items(), key=lambda kv: repr(kv[0]))
        )
        all_archs = tuple(sorted({
            a for c in clauses for a in c.required_architectures}))
        all_phases = tuple(sorted({
            p for c in clauses for p in c.phases}))
        all_gates = tuple(c.other_gates for c in clauses)
        out.append(ArchitectureGatedFusion(
            fused_op=op_name,
            required_architectures=all_archs,
            phases=all_phases,
            clause_gates=all_gates,
            clauses=clauses,
        ))
    return tuple(out)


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
    analysis, changed = _bind_serving_analysis(
        analysis, framework_binding, answers, card)
    projection = (PhysicalProjection(analysis) if changed
                  else cell.physical())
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
