"""The public vocabulary shared by serving-law projections and estimates."""

# Keep annotations eagerly evaluated (Python >=3.13) so TypedDict.__optional_keys__
# and __required_keys__ reflect typing.NotRequired[...] at runtime.
from typing import Any, NotRequired, TypedDict


class ServingMemory(TypedDict):
    """The per-rank memory summary published on a serving view."""

    total_bytes: int | float
    usable_bytes: int | float
    weight_bytes_total: int | float
    weight_bytes_per_gpu: int | float
    host_offload_bytes_per_gpu: int | float
    host_offload: bool
    kv_budget_bytes: int | float
    weight_deficit_bytes: int | float
    static_scale_bytes: int | float
    fits: bool
    pp_stage: int | None
    weight_bytes_per_gpu_heaviest_stage: int | float


class ServingKv(TypedDict):
    """The KV-cache subset published on a serving view."""

    attention_type: str | None
    attention_variant: str | None
    is_hybrid_attention: bool
    per_request_kv_bytes: int | float
    effective_storage_tokens_per_request: int
    replication_factor: int | float
    shard_divisor: int | float
    shard_note: str
    static_scale_bytes: int | float
    unique_tokens_multiplier: int | float


class ServingParallel(TypedDict):
    """The parallelism degree fields published on a serving view."""

    pp: int
    tp_attention: int
    tp_dense_ffn: int
    tp_moe_expert: int
    ep_moe: int
    cp: int
    dp_attention: int
    dp_replicas: int


class ServingPhase(TypedDict):
    """One phase (prefill or decode) published on a serving view."""

    phase: str
    batch: int | None
    binding: NotRequired[dict[str, Any]]
    t_sol_s: NotRequired[float | None]
    t_measured_s: float | None
    coverage: dict[str, Any] | None
    throughput: NotRequired[dict[str, Any]]
    time_unpublished_reason: str


class ServingPoint(TypedDict):
    """One served point in the serving projection's public vocabulary."""

    avg_input_tokens: int
    avg_output_tokens: int
    max_batch_per_gpu: int
    max_decode_batch_per_gpu: int
    max_prefill_batch_per_gpu: int
    max_decode_batch_total: int | None
    max_prefill_batch_total: int | None
    max_tokens_per_gpu: int | None
    max_tokens_total: int | None
    num_gpus: int
    cluster_size: int
    parallel: ServingParallel
    gpu_memory_fraction: float
    beyond_max_context: bool
    infeasibility_reason: str | None
    max_context_tokens: int | None
    parallel_warnings: list[Any]
    memory: ServingMemory | None
    kv_cache: ServingKv | None
    phases: dict[str, ServingPhase]


SERVING_POINT_FIELDS: tuple[str, ...] = tuple(ServingPoint.__annotations__)
SERVING_MEMORY_FIELDS: tuple[str, ...] = tuple(ServingMemory.__annotations__)
SERVING_KV_FIELDS: tuple[str, ...] = tuple(ServingKv.__annotations__)
SERVING_PARALLEL_FIELDS: tuple[str, ...] = tuple(ServingParallel.__annotations__)
SERVING_PHASE_FIELDS: tuple[str, ...] = tuple(ServingPhase.__annotations__)


def servingCapacityView(preparation: Any, ceilings: Any) -> dict[str, Any]:
    """The capacity facts a serving projection publishes for one context.

    This is deliberately a subset of `_capacity_fields`: memory and KV facts
    the Scaling surfaces draw, but not activation liveness, formula popovers
    or an Inference plan's report. The producer stores this beside its law;
    a complete estimate is narrowed to the same fields when served.
    """
    memory: ServingMemory = {
        "total_bytes": preparation.mem_total_bytes,
        "usable_bytes": preparation.usable_bytes,
        "weight_bytes_total": preparation.weight_bytes_total,
        "weight_bytes_per_gpu": ceilings.weight_bytes_per_rank,
        "host_offload_bytes_per_gpu": preparation.host_offload_bytes[
            ceilings.pp_stage or 0],
        "host_offload": preparation.host_offload,
        "kv_budget_bytes": ceilings.kv_budget_bytes,
        "weight_deficit_bytes": ceilings.weight_deficit_bytes,
        "static_scale_bytes": ceilings.kv_static_per_rank,
        "fits": ceilings.fits,
        "pp_stage": ceilings.pp_stage,
        "weight_bytes_per_gpu_heaviest_stage": max(
            (stage.weight_bytes for stage in preparation.pp_stages),
            default=ceilings.weight_bytes_per_rank),
    }
    kv = ceilings.kv_per_rank
    return {
        "memory": memory,
        "kv_cache": {name: kv[name] for name in SERVING_KV_FIELDS
                     if name in kv},
        "max_tokens_per_gpu": ceilings.max_tokens,
        "max_tokens_total": ceilings.max_tokens_total,
        "max_batch_total": ceilings.max_batch_total,
        "max_decode_batch_total": ceilings.max_batch_total,
        "max_prefill_batch_total": ceilings.max_prefill_batch_total,
    }


def servingLawPointView(result: Any) -> Any:
    """One point in the serving projection's public vocabulary.

    Both producers pass through here: a complete estimate and a canonical
    StepLaw projection. The direct estimate may know its activation peak,
    memory tree and precision report, but those belong to the Inference plan
    request; carrying them here would make a sweep point a second estimate
    artifact and let the two paths drift.
    """
    if not isinstance(result, dict):
        return result
    phases = result.get("phases")
    memory = result.get("memory")
    kvCache = result.get("kv_cache")
    public = {
        name: result[name]
        for name in SERVING_POINT_FIELDS
        if name in result
    }
    if public.get("parallel") is not None:
        public["parallel"] = {
            field: public["parallel"][field]
            for field in SERVING_PARALLEL_FIELDS
            if field in public["parallel"]
        }
    if memory is not None:
        public["memory"] = {
            field: memory[field] for field in SERVING_MEMORY_FIELDS
            if field in memory
        }
    if kvCache is not None:
        public["kv_cache"] = {
            field: kvCache[field] for field in SERVING_KV_FIELDS
            if field in kvCache
        }
    public |= ({
        "phases": {
            name: {field: phase[field] for field in SERVING_PHASE_FIELDS
                   if field in phase}
            for name, phase in phases.items()
            if phase
        }
    } if phases else {})
    for phase in public.get("phases", {}).values():
        # A serving projection states that it has no measured answer; a
        # measured fold replaces both fields afterwards.
        phase["t_measured_s"] = None
        phase["coverage"] = None
        phase.setdefault("time_unpublished_reason", "")
    return public
