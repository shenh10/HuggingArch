"""First-order models for communication/compute overlap.

The serial roofline is the neutral default: a step is the sum of its rows.
SBO/TBO and the feature overlaps are deployment choices that make one rank
issue compute and a collective at the same time; `auto` asks the planner to
choose the better routed schedule. They are modelled as a critical-path
correction to that serial sum, never as a change to the rows' FLOPs, bytes,
or wire volume.
"""
from __future__ import annotations

from dataclasses import dataclass, fields as dataclass_fields
from enum import Enum
from typing import (Any, Iterable, Literal, Mapping, Optional, Sequence,
                    TypedDict, get_args)

from backend.arch.op_names import is_gemm_name, membership_is, op_names


OverlapMode = Literal["none", "sbo", "tbo", "auto"]
OVERLAP_MODES: tuple[str, ...] = get_args(OverlapMode)
DEFAULT_OVERLAP_MODE: OverlapMode = "none"
PUBLIC_OVERLAP_MODE: OverlapMode = "sbo"

#: Communication/compute overlap mechanisms that are independent of the
#: routed-MoE SBO/TBO mode. They default on, as a modern serving plan asks
#: for both of them; an empty list is the explicit serial plan. There is one
#: public TP feature, not separate generic/async-TP toggles: the model prices
#: the overlap category, not a claim that one implementation always wins.
OverlapFeature = Literal["tp_allreduce", "cp_ulysses"]
OVERLAP_FEATURES: tuple[str, ...] = get_args(OverlapFeature)
DEFAULT_OVERLAP_FEATURES: tuple[str, ...] = OVERLAP_FEATURES
PUBLIC_OVERLAP_FEATURES: tuple[str, ...] = OVERLAP_FEATURES


class OverlapPlanAdditiveFields(TypedDict):
    """One named schedule's fields that add across sequential chunks."""

    hidden_comm_s: float
    t_sol_s: Optional[float]
    final_t_sol_s: Optional[float]
    final_hidden_comm_s: float
    final_hidden_by_mode_s: float
    final_hidden_by_features_s: float


class OverlapPlan(OverlapPlanAdditiveFields):
    """One named routed schedule's critical-path detail.

    The `final_*` fields are the endpoint's complete critical path for that
    schedule: mode overlap, non-routed feature overlap, and the global compute
    budget are all applied. The un-prefixed fields remain the mode-only path
    the timeline draws.
    """

    formula: str


class OverlapAdditiveFields(TypedDict):
    """The overlap fields that add across sequential chunks.

    This is the output contract's arithmetic declaration, not a name list:
    a future numeric field joins the fold by being declared here, while a
    ratio or identity field belongs only on `OverlapResult`.
    """

    serial_t_sol_s: Optional[float]
    routed_comm_s: float
    dispatch_comm_s: float
    combine_comm_s: float
    shared_expert_s: float
    routed_expert_s: float
    routed_down_gemm_s: float
    tp_allreduce_comm_s: float
    attention_comm_s: float
    cp_ulysses_comm_s: float
    hidden_comm_s: float
    hidden_by_mode_s: float
    hidden_by_features_s: float
    t_sol_s: Optional[float]


class OverlapResult(OverlapAdditiveFields):
    """The complete overlap block published beside a phase."""

    mode: str
    requested_mode: str
    features: list[str]
    stage_t_sol_s: dict[str, float]
    feature_overlap: dict[str, dict[str, Any]]
    plans: dict[str, OverlapPlan]
    formula: str


class OverlapStage(str, Enum):
    """A row's place in the overlap schedule, derived from walk facts.

    Routed exchanges are classified before their roles because the combine
    row often inherits `ffn_dense`'s role. Fused AllReduce+norm rows stay
    `OTHER`: their communication is already inside the fused kernel priced
    by the fusion plan, so the overlap planner must not hide it a second
    time.
    """

    ATTENTION = "attention"
    DENSE_FFN = "dense_ffn"
    SHARED_EXPERT = "shared_expert"
    ROUTED_EXPERT = "routed_expert"
    ROUTED_EXPERT_DOWN_GEMM = "routed_expert_down_gemm"
    ROUTED_DISPATCH = "routed_dispatch"
    ROUTED_COMBINE = "routed_combine"
    TP_ALL_REDUCE = "tp_all_reduce"
    OTHER = "other"


# The two non-reducing, non-point-to-point collectives the Ulysses plan
# pairs with attention compute. `op_names` states the membership rule so a
# future collective cannot join this classifier unnoticed.
_ULYSSES_COMM_OPS = op_names(
    "all_to_all", "all_gather",
    covers=membership_is(
        "the non-reducing, non-point-to-point collectives Ulysses overlaps",
        lambda _name, spec: bool(spec.is_comm_op)
        and not bool(spec.reduction)
        and str(spec.collective_schedule or "") == "",
    ),
)


def overlap_mode(value: Any) -> OverlapMode:
    """One canonical mode, refusing anything the model cannot price."""
    mode = "none" if value is None else str(value)
    if mode not in OVERLAP_MODES:
        raise ValueError(
            f"overlap_mode must be one of {OVERLAP_MODES}, got {value!r}")
    return mode  # type: ignore[return-value]


def overlap_features(value: Any = None) -> tuple[str, ...]:
    """Canonical feature selection; None is the default all-on plan."""
    if value is None:
        return DEFAULT_OVERLAP_FEATURES
    if isinstance(value, str):
        items: Sequence[Any] = [part for part in value.split(",") if part]
    elif isinstance(value, Iterable):
        items = list(value)
    else:
        items = [value]
    out = []
    for item in items:
        feature = str(item)
        if feature not in OVERLAP_FEATURES:
            raise ValueError(
                "overlap_features entries must be one of "
                f"{OVERLAP_FEATURES}, got {item!r}")
        if feature not in out:
            out.append(feature)
    return tuple(feature for feature in OVERLAP_FEATURES if feature in out)


@dataclass(frozen=True)
class OverlapPolicy:
    """Validated communication/compute overlap policy.

    One cohesive value object for the routed-MoE schedule (`mode`) and the
    non-routed concurrency toggles (`features`). Owns canonicalization,
    critical-path application (`apply`), environment/identity projections,
    and phase-dict hydration so intermediate layers pass one object instead
    of unpacking mode and features everywhere.
    """

    mode: OverlapMode = DEFAULT_OVERLAP_MODE
    features: tuple[str, ...] = DEFAULT_OVERLAP_FEATURES

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", overlap_mode(self.mode))
        object.__setattr__(self, "features", overlap_features(self.features))

    @classmethod
    def serial(cls) -> "OverlapPolicy":
        """Pure serial roofline: neither routed nor non-routed overlap."""
        return cls(mode="none", features=())

    @classmethod
    def default(cls) -> "OverlapPolicy":
        """Estimator default: serial routed schedule, non-routed features on."""
        return cls(mode=DEFAULT_OVERLAP_MODE,
                   features=DEFAULT_OVERLAP_FEATURES)

    @classmethod
    def public(cls) -> "OverlapPolicy":
        """Public frontier default: SBO routed overlap, non-routed features on."""
        return cls(mode=PUBLIC_OVERLAP_MODE,
                   features=PUBLIC_OVERLAP_FEATURES)

    @classmethod
    def flat_field_names(cls) -> tuple[str, ...]:
        """Request/environment field names owned by this policy."""
        return tuple(f"overlap_{f.name}" for f in dataclass_fields(cls))

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any],
        *,
        default_mode: OverlapMode = DEFAULT_OVERLAP_MODE,
        default_features: Optional[Sequence[str]] = None,
    ) -> "OverlapPolicy":
        """Hydrate from an environment/request mapping carrying either an
        ``overlap`` policy object or flat ``overlap_mode`` /
        ``overlap_features`` entries."""
        explicit = mapping.get("overlap")
        has_mode = "overlap_mode" in mapping and mapping["overlap_mode"] is not None
        has_features = "overlap_features" in mapping and mapping["overlap_features"] is not None
        if isinstance(explicit, cls):
            if has_mode or has_features:
                raise TypeError(
                    "pass overlap policy or overlap_mode/overlap_features, "
                    "not both")
            return explicit
        mode_val = mapping.get("overlap_mode")
        feat_val = mapping.get("overlap_features")
        return cls(
            mode=default_mode if mode_val is None else mode_val,
            features=(DEFAULT_OVERLAP_FEATURES if default_features is None
                      else default_features) if feat_val is None else feat_val,
        )

    @classmethod
    def from_phase(cls, phase: Mapping[str, Any]) -> "OverlapPolicy":
        """Hydrate from a serialized phase dictionary's ``overlap`` block."""
        block = phase.get("overlap")
        if isinstance(block, cls):
            return block
        if not isinstance(block, Mapping):
            return cls(mode="none", features=())
        return cls(
            mode=block.get("mode", "none"),
            features=block.get("features"),
        )

    @property
    def is_serial(self) -> bool:
        return self.mode == "none" and not self.features

    @property
    def has_routed_overlap(self) -> bool:
        return self.mode != "none"

    def has_feature(self, name: str) -> bool:
        return name in self.features

    def apply(
        self,
        serial_t_sol_s: Optional[float],
        routed_comm_s: float,
        *,
        combine: Optional[float] = None,
        stages: Optional[Mapping[str, float]] = None,
        stage_comm: Optional[Mapping[str, float]] = None,
        cp_comm: float = 0.0,
    ) -> dict[str, Any]:
        """Apply this policy's critical-path correction to serial step times."""
        return overlap_time(
            serial_t_sol_s,
            routed_comm_s,
            self.mode,
            combine=combine,
            stages=stages,
            stage_comm=stage_comm,
            cp_comm=cp_comm,
            features=self.features,
        )

    def to_environment(self) -> dict[str, Any]:
        return {
            "overlap_mode": self.mode,
            "overlap_features": list(self.features),
        }

    def to_identity_fields(self) -> dict[str, Any]:
        return {
            "overlap_mode": self.mode,
            "overlap_features": self.features,
        }

    def to_response_fields(self) -> dict[str, Any]:
        return {
            "overlap_mode": self.mode,
            "overlap_features": self.features,
        }

    def cache_key_parts(self) -> tuple[str, tuple[str, ...]]:
        return (self.mode, self.features)

    def replace(
        self,
        *,
        mode: Any = None,
        features: Any = None,
    ) -> "OverlapPolicy":
        return OverlapPolicy(
            mode=self.mode if mode is None else mode,
            features=self.features if features is None else features,
        )


def _role_lineage(role: Any) -> tuple[str, ...]:
    """The role registry's lineage, or an empty tuple for an unknown role."""
    try:
        from backend.arch import roles
        return tuple(roles.lineage(role))
    except Exception:
        return ()


def _is_attention(row: Mapping[str, Any]) -> bool:
    try:
        from .sharding import is_attention_role
        return is_attention_role(row.get("role"))
    except Exception:
        return str(row.get("role") or "") == "attention"


def _tp_worlds(parallel: Any) -> set[int]:
    fields = ("tp_attention", "tp_dense_ffn", "tp_moe_expert")
    return {int(getattr(parallel, name, 1) or 1) for name in fields}


def _is_tp_all_reduce(row: Mapping[str, Any], parallel: Any = None) -> bool:
    """A non-fused tensor-parallel linear's tail all-reduce.

    Fused AllReduce+RMSNorm is excluded here (and classified as `OTHER`)
    because the fusion plan already owns its launch and bytes. Vocabulary
    endpoint collectives have no attention/FFN role and are not TP-linear
    tails. An EP fallback all-reduce over the expert world is excluded by
    the row's role and world.
    """
    op = str(row.get("op") or row.get("comm_op") or "")
    if op != "all_reduce" or row.get("comm_route_fanout"):
        return False
    role = row.get("role")
    if role not in ("attention", "ffn_dense"):
        return False
    world = int(row.get("comm_world") or 0)
    return world > 1 and world in _tp_worlds(parallel)


def _is_gemm_row(row: Mapping[str, Any]) -> bool:
    """Whether the row's op declares a GEMM, or a custom op carries one.

    `is_gemm_name` reads the op's own `OpSpec.gemm` declaration. A custom op
    outside that registry can still publish a weight with an output and an
    input axis; that shape fact is the fallback, and a two-axis-or-more weight
    is not a vector norm or a routing table.
    """
    op = str(row.get("op") or "")
    if is_gemm_name(op):
        return True
    weight = row.get("shape_weight")
    return isinstance(weight, (list, tuple)) and len(weight) >= 2


def is_routed_down_gemm(row: Mapping[str, Any]) -> bool:
    """The routed expert GEMM that feeds combine (GEMM2 / down projection).

    This combines the op declaration's GEMM fact with the output shape: a
    routed GEMM whose output returns to the model width is the combine
    producer. The first grouped GEMM writes the expert intermediate width,
    and permute/combine rows are not GEMMs, so neither claims this stage.
    """
    if not row.get("moe_block_member") or not _is_gemm_row(row):
        return False
    dims = row.get("node_dims") or {}
    d_model = dims.get("d_model") if isinstance(dims, Mapping) else None
    out = row.get("shape_out")
    if d_model is None or not isinstance(out, (list, tuple)) or not out:
        return False
    try:
        return int(out[-1]) == int(d_model)
    except (TypeError, ValueError):
        return False




def is_cp_ulysses_comm(row: Mapping[str, Any], parallel: Any = None) -> bool:
    """Whether an attention collective belongs to the Ulysses CP plan.

    PCP's cache all-gathers are a different serving path; the feature named
    `cp_ulysses` does not claim their concurrency.
    """
    if not _is_attention(row) or row.get("comm_route_fanout"):
        return False
    if str(row.get("op") or row.get("comm_op") or "") not in _ULYSSES_COMM_OPS:
        return False
    cp = int(getattr(parallel, "cp", 1) or 1)
    scheme = str(getattr(parallel, "cp_scheme", "pcp") or "pcp")
    return cp > 1 and scheme == "ulysses"


def row_stage(row: Mapping[str, Any], parallel: Any = None) -> OverlapStage:
    """Classify one serving row for the overlap planner.

    The classifier reads only facts the walk already publishes: the routed
    leg, the role registry, `moe_block_member`, the collective's world and
    the routed GEMM's output shape. No model-spec declaration is added.
    """
    leg = row.get("comm_route_leg")
    if leg == "dispatch":
        return OverlapStage.ROUTED_DISPATCH
    if leg == "combine":
        return OverlapStage.ROUTED_COMBINE
    if _is_tp_all_reduce(row, parallel):
        return OverlapStage.TP_ALL_REDUCE
    role = row.get("role")
    if _is_attention(row):
        return OverlapStage.ATTENTION
    if "ffn_moe_shared" in _role_lineage(role):
        return OverlapStage.SHARED_EXPERT
    if is_routed_down_gemm(row):
        return OverlapStage.ROUTED_EXPERT_DOWN_GEMM
    if row.get("moe_block_member"):
        return OverlapStage.ROUTED_EXPERT
    if role == "ffn_dense":
        return OverlapStage.DENSE_FFN
    return OverlapStage.OTHER


def _stage_key(stage: Any) -> OverlapStage:
    return stage if isinstance(stage, OverlapStage) else OverlapStage(str(stage))


def stage_totals(terms: Iterable[Any], parallel: Any = None, *,
                 field: str = "t_op_s",
                 cp_ulysses_only: bool = False) -> dict[str, float]:
    """Sum a row time by `row_stage`, including a draft term's weight.

    `field="t_comm_s"` gives each stage's communication share; the overlap
    planner needs that beside the total so CP/Ulysses can pair attention
    communication with attention compute without hiding attention compute
    twice or calling a compute row a collective.
    """
    out = {stage.value: 0.0 for stage in OverlapStage}
    for term in terms:
        row = term.row if hasattr(term, "row") else term
        weight = int(getattr(term, "weight", 1) or 1)
        stage = row_stage(row, parallel)
        if (cp_ulysses_only
                and not (field == "t_comm_s"
                         and stage == OverlapStage.ATTENTION
                         and is_cp_ulysses_comm(row, parallel))):
            continue
        out[stage.value] += weight * float(row.get(field) or 0.0)
    return out


def _nonnegative(value: Any) -> float:
    return max(0.0, float(value or 0.0))


def _feature_plan(stages: Mapping[str, Any],
                  stage_comm: Mapping[str, Any],
                  cp_comm: float,
                  features: tuple[str, ...]) -> tuple[float, dict[str, Any]]:
    """Non-routed feature hiding, without re-pricing any row.

    `cp_ulysses` pairs CP attention collectives with attention compute.
    `tp_allreduce` pairs non-fused TP tail all-reduces with attention and
    dense-FFN compute. This is the one public TP-overlap category; it does
    not claim that PyTorch Async TP or any other implementation is always
    faster than a plain TP schedule.
    """
    attention_comm = _nonnegative(stage_comm.get(OverlapStage.ATTENTION.value))
    attention = max(0.0, _nonnegative(
        stages.get(OverlapStage.ATTENTION.value)) - attention_comm)
    dense = max(0.0, _nonnegative(
        stages.get(OverlapStage.DENSE_FFN.value))
        - _nonnegative(stage_comm.get(OverlapStage.DENSE_FFN.value)))
    cp = _nonnegative(cp_comm)
    tp = _nonnegative(stages.get(OverlapStage.TP_ALL_REDUCE.value))
    cp_hidden = (min(cp, attention) if "cp_ulysses" in features else 0.0)
    tp_hidden = min(tp, attention + dense) if "tp_allreduce" in features else 0.0
    return cp_hidden + tp_hidden, {
        "cp_ulysses": {
            "selected": "cp_ulysses" in features,
            "eligible_comm_s": cp,
            "hidden_comm_s": cp_hidden,
        },
        "tp_allreduce": {
            "selected": "tp_allreduce" in features,
            "eligible_comm_s": tp,
            "hidden_comm_s": tp_hidden,
        },
    }


def _sbo(stages: Mapping[str, Any]) -> tuple[float, str]:
    dispatch = _nonnegative(stages.get(OverlapStage.ROUTED_DISPATCH.value))
    shared = _nonnegative(stages.get(OverlapStage.SHARED_EXPERT.value))
    combine = _nonnegative(stages.get(OverlapStage.ROUTED_COMBINE.value))
    down = _nonnegative(
        stages.get(OverlapStage.ROUTED_EXPERT_DOWN_GEMM.value))
    hidden = min(dispatch, shared) + min(combine, down)
    formula = ("serial − min(dispatch, shared expert) "
               "− min(combine, routed down GEMM)")
    return hidden, formula


def _tbo(stages: Mapping[str, Any]) -> tuple[float, str]:
    dispatch = _nonnegative(stages.get(OverlapStage.ROUTED_DISPATCH.value))
    combine = _nonnegative(stages.get(OverlapStage.ROUTED_COMBINE.value))
    routed = dispatch + combine
    if routed == 0.0:
        return 0.0, "serial (no routed exchange)"
    before = sum(_nonnegative(stages.get(stage.value))
                 for stage in (OverlapStage.ATTENTION,
                               OverlapStage.DENSE_FFN, OverlapStage.OTHER))
    moe = sum(_nonnegative(stages.get(stage.value))
              for stage in (OverlapStage.SHARED_EXPERT,
                            OverlapStage.ROUTED_EXPERT,
                            OverlapStage.ROUTED_EXPERT_DOWN_GEMM))
    # Two equal microbatches in SGLang's ordered form:
    # A0; D0||A1; E0||D1; C0||E1; C1. This keeps the pipeline's fill/drain
    # terms, unlike a naked max(compute, communication).
    scheduled = 0.5 * (before + max(dispatch, before)
                       + max(moe, dispatch) + max(combine, moe) + combine)
    hidden = max(0.0, sum(_nonnegative(value) for value in stages.values())
                 - scheduled)
    formula = "½(before + max(D,before) + max(MoE,D) + max(C,MoE) + C)"
    return hidden, formula


def overlap_time(serial: Optional[float], routed: float, mode: Any,
                 *, combine: float = 0.0,
                 stages: Optional[Mapping[str, Any]] = None,
                 stage_comm: Optional[Mapping[str, Any]] = None,
                 cp_comm: Any = None,
                 features: Any = None) -> OverlapResult:
    """A step's critical path under the requested overlap plan.

    `stages` is the preferred input: it carries the SGLang stage split
    (`stage_totals`). The old `routed`/`combine` arguments remain for
    callers that have only aggregate data; without stages SBO falls back
    to the conservative old model and TBO to the aggregate two-batch bound.
    """
    requested_mode = overlap_mode(mode)
    selected = overlap_features(features)
    serial = None if serial is None else float(serial)
    routed = max(0.0, float(routed or 0.0))
    stage_times = ({_stage_key(key).value: _nonnegative(value)
                    for key, value in (stages or {}).items()})
    stage_comm_times = ({_stage_key(key).value: _nonnegative(value)
                         for key, value in (stage_comm or {}).items()})
    cp_comm_time = _nonnegative(cp_comm)
    feature_hidden, feature_detail = (
        (0.0, {}) if not stage_times
        else _feature_plan(stage_times, stage_comm_times,
                           cp_comm_time, selected))
    if stage_times:
        combine = stage_times.get(OverlapStage.ROUTED_COMBINE.value, 0.0)
        routed = (stage_times.get(OverlapStage.ROUTED_DISPATCH.value, 0.0)
                  + combine)
    else:
        stage_times = {}

    comm_total = (sum(stage_comm_times.values())
                  if stage_comm_times else
                  routed + stage_times.get(
                      OverlapStage.TP_ALL_REDUCE.value, 0.0) + cp_comm_time)
    compute_budget = (None if serial is None
                      else max(0.0, serial - comm_total))

    if stage_times:
        sbo_hidden, sbo_formula = _sbo(stage_times)
        tbo_hidden, tbo_formula = _tbo(stage_times)
    else:
        non_routed = max(0.0, (serial or 0.0) - routed)
        sbo_hidden = min(combine, non_routed)
        tbo_hidden = min(routed, non_routed)
        sbo_formula = "serial − min(combine, non-routed)"
        tbo_formula = "max(non-routed, routed)"

    def final_time(hidden: float) -> Optional[float]:
        if serial is None or compute_budget is None:
            return None
        return serial - min(hidden + feature_hidden, compute_budget)

    def final_plan(hidden: float) -> tuple[
            Optional[float], float, float, float]:
        time = final_time(hidden)
        if time is None:
            return None, 0.0, 0.0, 0.0
        total_hidden = serial - time
        by_mode = min(hidden, total_hidden)
        return time, total_hidden, by_mode, total_hidden - by_mode

    if requested_mode == "auto":
        # The planner owns the schedule choice: compare the final critical
        # paths after the non-routed features and the global compute budget,
        # not the routed windows alone. SBO wins ties because it is the
        # simpler single-batch schedule.
        sbo_time = final_time(sbo_hidden)
        tbo_time = final_time(tbo_hidden)
        mode = "tbo" if (
            sbo_time is not None and tbo_time is not None
            and tbo_time < sbo_time
        ) else "sbo"
    else:
        mode = requested_mode

    plans: dict[str, Any] = {}
    if stage_times:
        sbo_final = final_plan(sbo_hidden)
        tbo_final = final_plan(tbo_hidden)
        plans = {
            "sbo": {
                "hidden_comm_s": sbo_hidden,
                "t_sol_s": (None if serial is None
                            else serial - sbo_hidden),
                "final_t_sol_s": sbo_final[0],
                "final_hidden_comm_s": sbo_final[1],
                "final_hidden_by_mode_s": sbo_final[2],
                "final_hidden_by_features_s": sbo_final[3],
                "formula": sbo_formula,
            },
            "tbo": {
                "hidden_comm_s": tbo_hidden,
                "t_sol_s": (None if serial is None
                            else serial - tbo_hidden),
                "final_t_sol_s": tbo_final[0],
                "final_hidden_comm_s": tbo_final[1],
                "final_hidden_by_mode_s": tbo_final[2],
                "final_hidden_by_features_s": tbo_final[3],
                "formula": tbo_formula,
            },
        }

    mode_hidden = 0.0
    formula = "serial Σ max(compute, memory, comm, launch)"
    if mode == "sbo" and stage_times:
        mode_hidden, formula = _sbo(stage_times)
    elif mode == "sbo":
        mode_hidden = min(combine, max(0.0, (serial or 0.0) - routed))
        formula = "serial − min(combine, non-routed)"
    elif mode == "tbo" and stage_times:
        mode_hidden, formula = _tbo(stage_times)
    elif mode == "tbo":
        mode_hidden = min(routed, max(0.0, (serial or 0.0) - routed))
        formula = "max(non-routed, routed)"

    hidden = mode_hidden + feature_hidden
    if serial is not None:
        # Every hidden second still needs a second of non-communication work
        # to run beside. This is the global compute budget, not a per-stage
        # one: several collectives may run sequentially beside one compute
        # stream, but no plan may hide more communication than all compute.
        hidden = min(hidden, compute_budget)
        time = serial - hidden
        mode_hidden = min(mode_hidden, hidden)
        feature_hidden = hidden - mode_hidden
    else:
        hidden = mode_hidden = feature_hidden = 0.0
        time = None

    if feature_hidden > 0.0 and mode == "none":
        formula = "serial − non-routed feature overlap (global compute budget)"
    return {
        "mode": mode,
        "requested_mode": requested_mode,
        "features": list(selected),
        "serial_t_sol_s": serial,
        "stage_t_sol_s": dict(stage_times),
        "routed_comm_s": routed,
        "dispatch_comm_s": (
            stage_times.get(OverlapStage.ROUTED_DISPATCH.value, 0.0)
            if stage_times else max(0.0, routed - combine)),
        "combine_comm_s": combine,
        "shared_expert_s": (
            stage_times.get(OverlapStage.SHARED_EXPERT.value, 0.0)
            if stage_times else 0.0),
        "routed_expert_s": (
            stage_times.get(OverlapStage.ROUTED_EXPERT.value, 0.0)
            if stage_times else 0.0),
        "routed_down_gemm_s": (
            stage_times.get(OverlapStage.ROUTED_EXPERT_DOWN_GEMM.value, 0.0)
            if stage_times else 0.0),
        "tp_allreduce_comm_s": (
            stage_times.get(OverlapStage.TP_ALL_REDUCE.value, 0.0)
            if stage_times else 0.0),
        "attention_comm_s": (
            stage_comm_times.get(OverlapStage.ATTENTION.value, 0.0)
            if stage_comm_times else 0.0),
        "cp_ulysses_comm_s": cp_comm_time,
        "hidden_comm_s": hidden,
        "hidden_by_mode_s": mode_hidden,
        "hidden_by_features_s": feature_hidden,
        "feature_overlap": feature_detail,
        "plans": plans,
        "t_sol_s": time,
        "formula": formula,
    }
