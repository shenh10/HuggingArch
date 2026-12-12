"""Serving view TypedDict contracts reconciled against real estimates and ParallelConfig."""
from __future__ import annotations

import dataclasses
from typing import NotRequired, get_args, get_origin, get_type_hints

import pytest
from pydantic import TypeAdapter

from backend.arch.layout.parallel_config import ParallelConfig
from backend.inference.capacity import (
    estimate_capacity,
    estimate_pending,
)
from backend.inference.serving_view import (
    SERVING_KV_FIELDS,
    SERVING_MEMORY_FIELDS,
    SERVING_PARALLEL_FIELDS,
    SERVING_PHASE_FIELDS,
    SERVING_POINT_FIELDS,
    ServingKv,
    ServingMemory,
    ServingParallel,
    ServingPhase,
    ServingPoint,
    servingCapacityView,
    servingLawPointView,
)
from tests.snapshots import resolve_snapshot, snapshot_config


@pytest.fixture(scope="module")
def live_serving_artifacts():
    model_id = "meta-llama/Llama-3.2-1B"
    config = snapshot_config(model_id)
    resolved = resolve_snapshot(model_id)
    common = dict(
        config=config,
        resolved=resolved,
        gpu_sku="H100-SXM",
        num_gpus=1,
        parallel=ParallelConfig(),
        avg_input_tokens=512,
        avg_output_tokens=128,
        decode_batch_size=4,
        selection_mode="theoretical_only",
    )
    estimate = estimate_capacity(**common)
    pending = estimate_pending(**common)
    capacity_view = servingCapacityView(pending.preparation, pending.ceilings)
    return estimate, capacity_view


def test_serving_field_tuples_derive_from_typeddict_annotations():
    pairs = (
        (SERVING_POINT_FIELDS, ServingPoint),
        (SERVING_MEMORY_FIELDS, ServingMemory),
        (SERVING_KV_FIELDS, ServingKv),
        (SERVING_PARALLEL_FIELDS, ServingParallel),
        (SERVING_PHASE_FIELDS, ServingPhase),
    )
    for fields, typed_dict in pairs:
        assert fields == tuple(typed_dict.__annotations__)
        assert len(fields) == len(set(fields))
        hints = get_type_hints(typed_dict)
        assert tuple(hints) == fields
        hints_with_extras = get_type_hints(typed_dict, include_extras=True)
        assert tuple(hints_with_extras) == fields

    phase_hints = get_type_hints(ServingPhase)
    phase_hints_extras = get_type_hints(ServingPhase, include_extras=True)
    assert set(get_args(phase_hints["batch"])) == {int, type(None)}
    expected_optional = frozenset({"binding", "t_sol_s", "throughput"})
    assert ServingPhase.__optional_keys__ == expected_optional
    assert ServingPhase.__required_keys__ == (
        frozenset(SERVING_PHASE_FIELDS) - expected_optional
    )
    for key in expected_optional:
        assert get_origin(phase_hints_extras[key]) is NotRequired


def test_serving_view_fields_reconcile_with_estimate_capacity(live_serving_artifacts):
    estimate, capacity_view = live_serving_artifacts

    # No dead fields: every declared field exists on the real producer output.
    assert set(SERVING_POINT_FIELDS) <= set(estimate)
    assert set(SERVING_MEMORY_FIELDS) == set(estimate["memory"])
    assert set(SERVING_MEMORY_FIELDS) == set(capacity_view["memory"])
    assert set(SERVING_KV_FIELDS) <= set(estimate["kv_cache"])
    assert set(SERVING_KV_FIELDS) == set(capacity_view["kv_cache"])
    assert set(SERVING_PARALLEL_FIELDS) == set(estimate["parallel"])
    assert set(SERVING_PHASE_FIELDS) <= set(estimate["phases"]["prefill"])
    assert set(SERVING_PHASE_FIELDS) <= set(estimate["phases"]["decode"])
    assert capacity_view["memory"] == estimate["memory"]
    assert capacity_view["kv_cache"] == {
        field: estimate["kv_cache"][field] for field in SERVING_KV_FIELDS
    }
    capacity_scalar_keys = (
        "max_tokens_per_gpu",
        "max_tokens_total",
        "max_batch_total",
        "max_decode_batch_total",
        "max_prefill_batch_total",
    )
    assert set(capacity_view) == {"memory", "kv_cache", *capacity_scalar_keys}
    for key in capacity_scalar_keys:
        assert capacity_view[key] == estimate[key], (
            f"servingCapacityView()[{key!r}]={capacity_view[key]!r} != estimate[{key!r}]={estimate[key]!r}"
        )

    # Projecting the real estimate keeps every declared field and drops extras.
    view = servingLawPointView(estimate)
    assert set(view) == set(SERVING_POINT_FIELDS)
    assert set(view["memory"]) == set(SERVING_MEMORY_FIELDS)
    assert set(view["kv_cache"]) == set(SERVING_KV_FIELDS)
    assert set(view["parallel"]) == set(SERVING_PARALLEL_FIELDS)
    assert set(view["phases"]) == {"prefill", "decode"}
    for phase_name in ("prefill", "decode"):
        assert set(view["phases"][phase_name]) == set(SERVING_PHASE_FIELDS)
    TypeAdapter(ServingPoint).validate_python(view, strict=True)


def test_serving_view_reconciles_infeasible_withheld_phases():
    """Infeasible weight-OOM and KV-OOM points publish withheld phases with
    `batch=None` and without the NotRequired step fields (`binding`, `t_sol_s`,
    `throughput`), matching `ServingPhase` and `ServingPoint` strictly."""
    cases = (
        (
            "kv_oom",
            "meta-llama/Llama-3.2-1B",
            dict(avg_input_tokens=5_000_000, avg_output_tokens=128, decode_batch_size=1),
        ),
        (
            "weight_oom",
            "Qwen/Qwen2.5-72B",
            dict(avg_input_tokens=512, avg_output_tokens=128, decode_batch_size=1),
        ),
    )
    point_adapter = TypeAdapter(ServingPoint)
    phase_adapter = TypeAdapter(ServingPhase)
    expected_omitted = {"binding", "t_sol_s", "throughput"}

    for label, model_id, workload in cases:
        estimate = estimate_capacity(
            config=snapshot_config(model_id),
            resolved=resolve_snapshot(model_id),
            gpu_sku="H100-SXM",
            num_gpus=1,
            parallel=ParallelConfig(),
            selection_mode="theoretical_only",
            **workload,
        )
        view = servingLawPointView(estimate)
        assert isinstance(view["infeasibility_reason"], str) and view["infeasibility_reason"], label
        assert set(view) == set(SERVING_POINT_FIELDS), label
        assert set(view["phases"]) == {"prefill", "decode"}, label
        point_adapter.validate_python(view, strict=True)
        for phase_name in ("prefill", "decode"):
            phase = view["phases"][phase_name]
            phase_adapter.validate_python(phase, strict=True)
            phase_keys = set(phase)
            assert ServingPhase.__required_keys__ <= phase_keys <= set(SERVING_PHASE_FIELDS)
            omitted = set(SERVING_PHASE_FIELDS) - phase_keys
            assert omitted == expected_omitted <= ServingPhase.__optional_keys__
            assert phase["phase"] == phase_name
            assert phase["batch"] is None
            assert phase["t_measured_s"] is None
            assert phase["coverage"] is None
            assert isinstance(phase["time_unpublished_reason"], str) and phase["time_unpublished_reason"]


def test_serving_parallel_fields_reconcile_with_parallel_config():
    config_fields = {f.name for f in dataclasses.fields(ParallelConfig)}
    serving_fields = set(SERVING_PARALLEL_FIELDS)
    assert serving_fields <= config_fields, (
        f"SERVING_PARALLEL_FIELDS names fields absent from ParallelConfig: "
        f"{sorted(serving_fields - config_fields)}"
    )
    assert serving_fields <= set(ParallelConfig().to_dict())
