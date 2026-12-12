"""Serving view TypedDict contracts reconciled against real estimates and ParallelConfig."""
from __future__ import annotations

import dataclasses
from typing import get_type_hints

import pytest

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

    # Projecting the real estimate keeps every declared field and drops extras.
    view = servingLawPointView(estimate)
    assert set(view) == set(SERVING_POINT_FIELDS)
    assert set(view["memory"]) == set(SERVING_MEMORY_FIELDS)
    assert set(view["kv_cache"]) == set(SERVING_KV_FIELDS)
    assert set(view["parallel"]) == set(SERVING_PARALLEL_FIELDS)
    assert set(view["phases"]) == {"prefill", "decode"}
    for phase_name in ("prefill", "decode"):
        assert set(view["phases"][phase_name]) == set(SERVING_PHASE_FIELDS)


def test_serving_parallel_fields_reconcile_with_parallel_config():
    config_fields = {f.name for f in dataclasses.fields(ParallelConfig)}
    serving_fields = set(SERVING_PARALLEL_FIELDS)
    assert serving_fields <= config_fields, (
        f"SERVING_PARALLEL_FIELDS names fields absent from ParallelConfig: "
        f"{sorted(serving_fields - config_fields)}"
    )
    assert serving_fields <= set(ParallelConfig().to_dict())
