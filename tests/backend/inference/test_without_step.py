"""A card that admits no request publishes no step (`capacity.without_step`):
no batch, no per-op rows, no module table, no encode step, no fusion delta."""
import dataclasses
import os
import sys
from typing import Any, Mapping, get_type_hints

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from pydantic import TypeAdapter

import tests.corpus_row as _corpus
from backend.arch.eval.analysis import Point
from backend.arch.layout.parallel_config import ParallelConfig
from backend.inference.batch_sweep import phase_at
from backend.inference.capacity import (
    CAPACITY_FIELDS,
    CapacityField,
    _DISAGG_DECODE_FIELDS,
    _DISAGG_DECODE_ROWS,
    _STEP_ONLY,
    capacity_field_names,
    capacity_fields,
    estimate_capacity,
    estimate_pending,
    withheld_phase,
    without_step,
)
from backend.inference.comm_cost import Fabric
from backend.inference.defaults import (
    COMM_LATENCY_US_DEFAULT,
    LAUNCH_FLOOR_US_DEFAULT,
)
from backend.inference.gpu_specs import get_gpu
from backend.inference.phases import (
    WITHHELD_PIPELINE,
    WITHHELD_TIMES,
    PhaseMetrics,
    PhaseTimingFields,
    PipelineStructureFields,
)
from tests.snapshots import resolve_snapshot, snapshot_config
from tests.sweep_parity import (
    Deployment,
    FixtureBench,
    rescale_rows,
    response_cell,
)

ROWS = ("per_op_timing", "per_op_timing_decode", "per_op_timing_draft")


def _result(reason):
    phase = {"batch": 1, "t_sol_s": None, "flops_by_module": [{"uid": 1}],
             "time_unpublished_reason": reason or ""}
    return {
        "infeasibility_reason": reason, "max_batch_per_gpu": 0 if reason else 4,
        "phases": {"prefill": {"phase": "prefill", **phase},
                   "decode": {"phase": "decode", **phase}},
        "per_op_timing": [{"uid": 1}], "per_op_timing_decode": [{"uid": 1}],
        "vs_naive_delta": {"prefill": {}, "decode": {}},
        "encode": {"batch": 1, "stacks": [{"stack": "vision", "per_op_timing": [{"uid": 2}],
                                           "flops_by_module": [{"uid": 2}]}]},
        "weight_breakdown": {"total": 1},
    }


def test_a_card_that_admits_no_request_publishes_no_step():
    out = without_step(_result("weights do not fit"), ROWS)
    assert out["phases"] == {
        name: withheld_phase(name, "weights do not fit")
        for name in ("prefill", "decode")}
    for key in (*ROWS, "vs_naive_delta", "encode"):
        assert key not in out, key
    # What is not a step stays: the card's verdict and its weights.
    assert out["max_batch_per_gpu"] == 0 and out["weight_breakdown"] == {"total": 1}


def test_the_no_step_phase_states_no_time_under_any_name():
    """The pin on the shape itself, read off the OTHER declaration.

    The assertion above compares the published phase with the producer that
    wrote it, so a key added to `withheld_phase` would appear on both sides
    and stay green. The field it must never grow is a time, and which fields
    are times is stated in `phases.WITHHELD_TIMES`: a step with no batch
    publishes none of them under any name — zero is a duration, and every
    consumer divides tokens by it and calls the quotient a rate.
    """
    phase = without_step(_result("weights do not fit"), ROWS)["phases"]["prefill"]
    assert phase["batch"] is None
    assert not set(phase) & set(WITHHELD_TIMES), sorted(set(phase) & set(WITHHELD_TIMES))


def test_a_card_that_serves_is_published_whole():
    result = _result(None)
    assert without_step(result, ROWS) is result


def _assert_bidirectional_partition(
    observed: set[str],
    part_a: frozenset[str] | set[str],
    part_b: frozenset[str] | set[str],
    *,
    label: str,
) -> None:
    """Assert `(part_a, part_b)` is a disjoint, bidirectional exhaustive
    partition of `observed`: no overlap, no undeclared new key, and no stale
    declaration."""
    overlap = set(part_a) & set(part_b)
    assert not overlap, f"{label}: partition overlap={sorted(overlap)}"
    declared = set(part_a) | set(part_b)
    extra = sorted(observed - declared)
    missing = sorted(declared - observed)
    assert not extra and not missing, (
        f"{label}: partition mismatch extra={extra} missing={missing}"
    )


def test_phases_withheld_tuples_derive_from_typeddict_annotations():
    """`WITHHELD_TIMES` and `WITHHELD_PIPELINE` derive directly from their
    `TypedDict` annotations in exact order, exhaustively partition
    `PhaseMetrics` and `pipeline_time` with type parity, seal
    `batch_sweep.phase_at` against partial-timing leaks on withheld steps, and
    validate non-None measured/partial values on real pp=1 and pp=2 outputs."""
    assert tuple(PhaseTimingFields.__annotations__) == WITHHELD_TIMES
    assert WITHHELD_TIMES == (
        "t_compute_s", "t_memory_s", "t_comm_s", "t_sol_s",
        "t_sol_by_bound", "t_sol_by_bound_share", "t_measured_s",
        "t_partial_s", "partial_measured_share",
    )
    assert tuple(PipelineStructureFields.__annotations__) == WITHHELD_PIPELINE
    assert WITHHELD_PIPELINE == ("stages", "stage", "stage_laws")

    for fields, typed_dict in (
        (WITHHELD_TIMES, PhaseTimingFields),
        (WITHHELD_PIPELINE, PipelineStructureFields),
    ):
        assert len(fields) == len(set(fields))
        assert tuple(get_type_hints(typed_dict)) == fields
        assert typed_dict.__required_keys__ == frozenset(fields)
        assert typed_dict.__optional_keys__ == frozenset()

    # Bidirectional exhaustive partition of all 29 PhaseMetrics fields:
    # adding a new timing (or non-timing) field to PhaseMetrics without
    # classifying it here MUST fail.
    phase_metric_fields = {f.name for f in dataclasses.fields(PhaseMetrics)}
    non_timing_phase_fields = frozenset({
        "phase", "batch", "seq_effective", "kv_cache_length",
        "active_params_per_rank", "flops_per_step", "mem_read_bytes",
        "mem_write_bytes", "total_bytes", "arithmetic_intensity", "note",
        "formulas", "flops_by_module", "binding", "measured_rows",
        "total_rows", "coverage", "time_unpublished_reason", "pipeline_time",
        "note_detail", "overlap",
    })
    _assert_bidirectional_partition(
        phase_metric_fields, set(WITHHELD_TIMES), non_timing_phase_fields,
        label="PhaseMetrics",
    )
    with pytest.raises(AssertionError, match="t_bubble_s"):
        _assert_bidirectional_partition(
            phase_metric_fields | {"t_bubble_s"},
            set(WITHHELD_TIMES), non_timing_phase_fields,
            label="counterfactual_phase_metrics_extra",
        )
    with pytest.raises(AssertionError, match="missing=\\['t_partial_s'\\]"):
        _assert_bidirectional_partition(
            phase_metric_fields - {"t_partial_s"},
            set(WITHHELD_TIMES), non_timing_phase_fields,
            label="counterfactual_phase_metrics_missing",
        )

    # Per-field type annotation parity between PhaseTimingFields and PhaseMetrics.
    phase_metric_hints = get_type_hints(PhaseMetrics)
    timing_hints = get_type_hints(PhaseTimingFields)
    for key in WITHHELD_TIMES:
        assert timing_hints[key] == phase_metric_hints[key], (
            f"PhaseTimingFields[{key!r}]={timing_hints[key]!r} != "
            f"PhaseMetrics[{key!r}]={phase_metric_hints[key]!r}"
        )

    model_id = "meta-llama/Llama-3.2-1B"
    cfg, res = snapshot_config(model_id), resolve_snapshot(model_id)
    timing_adapter = TypeAdapter(PhaseTimingFields)
    pipeline_adapter = TypeAdapter(PipelineStructureFields)
    stripped_pipeline_timing_keys = frozenset({
        "t_compute", "t_memory", "t_comm", "t_sol", "t_sol_by_bound",
        "per_stage",
    })

    served_pp2 = estimate_capacity(
        config=cfg, resolved=res, gpu_sku="H100-SXM", num_gpus=2,
        parallel=ParallelConfig(pp=2), avg_input_tokens=512,
        avg_output_tokens=128, selection_mode="theoretical_only",
    )
    for phase_name in ("prefill", "decode"):
        phase = served_pp2["phases"][phase_name]
        assert set(WITHHELD_TIMES) <= set(phase), phase_name
        timing_subset = {k: phase[k] for k in WITHHELD_TIMES}
        timing_adapter.validate_python(timing_subset, strict=True)
        assert timing_subset["t_sol_s"] is not None, phase_name
        pt = phase["pipeline_time"]
        _assert_bidirectional_partition(
            set(pt), set(WITHHELD_PIPELINE), stripped_pipeline_timing_keys,
            label=f"served_pp2.{phase_name}.pipeline_time",
        )
        pipeline_adapter.validate_python(
            {k: pt[k] for k in WITHHELD_PIPELINE}, strict=True,
        )
    # Counterfactual self-check on pipeline_time partition: an unclassified key
    # added by calibration_overlay / batch_sweep MUST fail.
    served_decode_pt = set(served_pp2["phases"]["decode"]["pipeline_time"])
    with pytest.raises(AssertionError, match="t_bubble"):
        _assert_bidirectional_partition(
            served_decode_pt | {"t_bubble"},
            set(WITHHELD_PIPELINE), stripped_pipeline_timing_keys,
            label="counterfactual_pipeline_time_extra",
        )
    with pytest.raises(AssertionError, match="missing=\\['per_stage'\\]"):
        _assert_bidirectional_partition(
            served_decode_pt - {"per_stage"},
            set(WITHHELD_PIPELINE), stripped_pipeline_timing_keys,
            label="counterfactual_pipeline_time_missing",
        )

    withheld_pp2 = estimate_pending(
        config=cfg, resolved=res, gpu_sku="H100-SXM", num_gpus=2,
        parallel=ParallelConfig(pp=2), avg_input_tokens=5_000_000,
        avg_output_tokens=128, selection_mode="theoretical_only",
    ).finish()
    assert withheld_pp2["infeasibility_reason"]
    fabric = Fabric.of(get_gpu("H100-SXM"), COMM_LATENCY_US_DEFAULT * 1e-6)
    launch_s = LAUNCH_FLOOR_US_DEFAULT * 1e-6
    cell = response_cell()
    for phase_name, row_key in (
        ("prefill", "per_op_timing"),
        ("decode", "per_op_timing_decode"),
    ):
        phase = withheld_pp2["phases"][phase_name]
        timing_subset = {k: phase[k] for k in WITHHELD_TIMES}
        timing_adapter.validate_python(timing_subset, strict=True)
        for key in WITHHELD_TIMES:
            assert timing_subset[key] is None, (phase_name, key)
        pt = phase["pipeline_time"]
        assert set(pt) == set(WITHHELD_PIPELINE), (phase_name, sorted(pt))
        assert not (set(pt) & stripped_pipeline_timing_keys), (
            phase_name, sorted(set(pt) & stripped_pipeline_timing_keys)
        )
        pipeline_adapter.validate_python(pt, strict=True)

        # Runtime consumer gate (`batch_sweep.phase_at`): even if an upstream
        # withheld phase carries stale partial timing fields, re-pricing MUST
        # clear all 9 `WITHHELD_TIMES` keys to None and publish no
        # `throughput.partial` (nor `sol`/`measured`).
        polluted = {
            **phase,
            "t_partial_s": 0.0123,
            "partial_measured_share": 0.65,
        }
        counts = {"B": 2}
        point_rows = rescale_rows(
            withheld_pp2[row_key], counts,
            withheld_pp2["peak_flops_per_sec"],
            withheld_pp2["peak_hbm_bw_bytes_per_sec"],
            fabric, cell, breakdown=True, launch_s=launch_s,
        )
        repriced = phase_at(
            polluted, point_rows, Point(counts),
            withheld_pp2["peak_flops_per_sec"],
            withheld_pp2["peak_hbm_bw_bytes_per_sec"],
            fabric, cell=cell, breakdown=True, launch_s=launch_s,
        )
        assert repriced["time_unpublished_reason"], phase_name
        repriced_timing = {k: repriced[k] for k in WITHHELD_TIMES}
        timing_adapter.validate_python(repriced_timing, strict=True)
        for key in WITHHELD_TIMES:
            assert repriced_timing[key] is None, (
                f"phase_at leaked {key!r} on withheld {phase_name}: "
                f"{repriced_timing[key]!r}"
            )
        assert repriced["throughput"]["sol"] is None, phase_name
        assert repriced["throughput"]["measured"] is None, phase_name
        assert repriced["throughput"]["partial"] is None, phase_name
        assert set(repriced["pipeline_time"]) == set(WITHHELD_PIPELINE), (
            phase_name, sorted(repriced["pipeline_time"])
        )
        pipeline_adapter.validate_python(repriced["pipeline_time"], strict=True)

    # pp=1 real measured + partial-measured outputs: exercise strict TypeAdapter
    # validation with genuine non-None numeric values for `t_measured_s`,
    # `t_partial_s`, and `partial_measured_share` (which remain None at pp=2
    # theoretical_only).
    with FixtureBench() as bench:
        full_measured_pp1 = Deployment(
            model_id, selection_mode="envelope", measurement_scope=bench.scope,
        ).direct(avg_input_tokens=512, prefill_batch=1, decode_batch=4)
    for phase_name in ("prefill", "decode"):
        phase = full_measured_pp1["phases"][phase_name]
        timing_subset = {k: phase[k] for k in WITHHELD_TIMES}
        timing_adapter.validate_python(timing_subset, strict=True)
        for key in WITHHELD_TIMES:
            assert timing_subset[key] is not None, (
                f"full measured pp=1 {phase_name} expected non-None {key!r}"
            )
        assert timing_subset["t_measured_s"] > 0, phase_name
        assert timing_subset["t_partial_s"] > 0, phase_name
        assert timing_subset["partial_measured_share"] == pytest.approx(1.0)

    with FixtureBench(
        lambda key: "missing" if key.signature == "gemm" else "measured"
    ) as bench:
        partial_measured_pp1 = Deployment(
            model_id, selection_mode="envelope", measurement_scope=bench.scope,
        ).direct(avg_input_tokens=512, prefill_batch=1, decode_batch=4)
    for phase_name in ("prefill", "decode"):
        phase = partial_measured_pp1["phases"][phase_name]
        timing_subset = {k: phase[k] for k in WITHHELD_TIMES}
        timing_adapter.validate_python(timing_subset, strict=True)
        assert timing_subset["t_measured_s"] is None, phase_name
        assert timing_subset["t_partial_s"] is not None
        assert timing_subset["t_partial_s"] > 0, phase_name
        assert timing_subset["partial_measured_share"] is not None
        assert 0.0 < timing_subset["partial_measured_share"] < 1.0, phase_name


def test_capacity_field_partition_invariants_and_derivations():
    """`CAPACITY_FIELDS` is an exhaustive disjoint partition that derives
    `_STEP_ONLY`, `_DISAGG_DECODE_ROWS`, and `_DISAGG_DECODE_FIELDS` from one
    declaration and refuses malformed metadata."""
    assert CAPACITY_FIELDS
    assert all(isinstance(spec, CapacityField) for spec in CAPACITY_FIELDS)
    all_names = capacity_field_names()
    assert len(all_names) == len(set(all_names))

    prefill = set(capacity_field_names(disagg_owner="prefill"))
    decode = set(capacity_field_names(disagg_owner="decode"))
    shared = set(capacity_field_names(disagg_owner="shared"))
    assert prefill and decode and shared
    assert not (prefill & decode)
    assert not (prefill & shared)
    assert not (decode & shared)
    assert prefill | decode | shared == set(all_names)

    shared_passthrough = set(
        capacity_field_names(disagg_owner="shared", disagg_merged=False)
    )
    shared_merged = set(
        capacity_field_names(disagg_owner="shared", disagg_merged=True)
    )
    assert shared_passthrough and shared_merged
    assert not (shared_passthrough & shared_merged)
    assert shared_passthrough | shared_merged == shared
    assert not capacity_field_names(disagg_owner="prefill", disagg_merged=True)
    assert not capacity_field_names(disagg_owner="decode", disagg_merged=True)
    assert capacity_field_names(disagg_merged=True) == (
        "phases", "infeasibility_reason", "parallel_warnings",
        "assumptions", "vs_naive_delta",
    )

    row_lists = set(capacity_field_names(row_list_phase=True))
    non_row_lists = set(capacity_field_names(row_list_phase=False))
    assert not (row_lists & non_row_lists)
    assert row_lists | non_row_lists == set(all_names)
    assert row_lists == (
        set(capacity_field_names(row_list_phase="prefill"))
        | set(capacity_field_names(row_list_phase="decode"))
    )
    for spec in capacity_fields(row_list_phase=True):
        assert spec.step_only is True, spec
        assert spec.disagg_owner == spec.row_list_phase, spec

    assert _STEP_ONLY == capacity_field_names(
        step_only=True, row_list_phase=False,
    ) == ("vs_naive_delta", "encode")
    assert _DISAGG_DECODE_ROWS == capacity_field_names(
        row_list_phase="decode",
    ) == ("per_op_timing_decode", "per_op_timing_draft")
    assert _DISAGG_DECODE_FIELDS == capacity_field_names(
        disagg_owner="decode", row_list_phase=False,
    ) == (
        "max_tokens_per_gpu", "max_tokens_total",
        "max_batch_per_gpu", "max_batch_total",
        "max_decode_batch_per_gpu", "max_decode_batch_total",
        "kv_cache", "kv_replication_factor", "memory",
        "unique_tokens_multiplier", "estimated_max_fraction",
    )
    assert capacity_field_names(row_list_phase=True) == ROWS
    assert set(capacity_field_names(step_only=True)) == set(ROWS) | set(_STEP_ONLY)

    # Refusal probes on malformed field metadata and filter queries.
    with pytest.raises(ValueError, match="non-empty"):
        CapacityField("")
    with pytest.raises(ValueError, match="disagg_owner"):
        CapacityField("x", disagg_owner="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="row_list_phase"):
        CapacityField("x", step_only=True, disagg_owner="decode",
                      row_list_phase="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="step_only=True"):
        CapacityField("x", step_only=False, disagg_owner="decode",
                      row_list_phase="decode")
    with pytest.raises(ValueError, match="must match disagg_owner"):
        CapacityField("x", step_only=True, disagg_owner="prefill",
                      row_list_phase="decode")
    with pytest.raises(ValueError, match="requires disagg_owner='shared'"):
        CapacityField("x", disagg_owner="prefill", disagg_merged=True)
    with pytest.raises(ValueError, match="requires disagg_owner='shared'"):
        CapacityField("x", disagg_owner="decode", disagg_merged=True)
    with pytest.raises(ValueError, match="disagg_merged must be bool"):
        CapacityField("x", disagg_owner="shared", disagg_merged="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="step_only must be bool"):
        CapacityField("x", step_only=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="optional must be bool"):
        CapacityField("x", optional=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown disagg_owner"):
        capacity_fields(disagg_owner="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown row_list_phase"):
        capacity_fields(row_list_phase="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="step_only must be bool or None"):
        capacity_fields(step_only=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="disagg_merged must be bool or None"):
        capacity_fields(disagg_merged="true")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="optional must be bool or None"):
        capacity_fields(optional=0)  # type: ignore[arg-type]


def _assert_capacity_keys_partitioned(
    result: Mapping[str, Any],
    *,
    expect_step: bool,
    expected_optional: frozenset[str] = frozenset(),
    expected_measured_rows: frozenset[str] = frozenset(),
    label: str = "",
) -> None:
    """Falsifiable exhaustive gate: `set(result.keys())` must equal the exact
    union of declared partition entries for this branch; any undeclared key or
    missing required key fails loudly."""
    all_declared = (
        set(capacity_field_names(disagg_owner="prefill"))
        | set(capacity_field_names(disagg_owner="decode"))
        | set(capacity_field_names(disagg_owner="shared"))
    )
    assert expected_optional <= set(capacity_field_names(optional=True)), (
        f"{label}: expected_optional contains non-optional field(s): "
        f"{sorted(expected_optional - set(capacity_field_names(optional=True)))}"
    )
    assert expected_measured_rows <= set(capacity_field_names(row_list_phase=True)), (
        f"{label}: expected_measured_rows contains non-row-list key(s): "
        f"{sorted(expected_measured_rows - set(capacity_field_names(row_list_phase=True)))}"
    )
    if expect_step:
        expected = set(capacity_field_names(optional=False)) | set(expected_optional)
    else:
        expected = (
            set(capacity_field_names(step_only=False, optional=False))
            | (set(expected_optional) - set(capacity_field_names(step_only=True)))
        )
    measured_companions = {
        f"{row_list}_measured_by_declaration"
        for row_list in expected_measured_rows
    }
    expected_total = expected | measured_companions
    actual = set(result.keys())
    undeclared = actual - all_declared - measured_companions
    unexpected = actual - expected_total
    missing = expected_total - actual
    assert actual == expected_total, (
        f"{label}: estimate_capacity top-level keys drifted from CAPACITY_FIELDS "
        f"(undeclared={sorted(undeclared)}, unexpected={sorted(unexpected)}, "
        f"missing={sorted(missing)})"
    )


def test_capacity_field_partition_exhaustive():
    """Every top-level key emitted by real `estimate_capacity(...)` runs across
    standard, speculative-draft, encode/media, Ulysses-CP, KV-OOM, weight-OOM,
    and measured-lookup branches is accounted for by `CAPACITY_FIELDS` — and an
    undeclared key injected into a result fails the gate immediately."""
    llama = "meta-llama/Llama-3.2-1B"
    llama_cfg, llama_res = snapshot_config(llama), resolve_snapshot(llama)

    standard = estimate_capacity(
        config=llama_cfg, resolved=llama_res, gpu_sku="H100-SXM", num_gpus=1,
        parallel=ParallelConfig(), avg_input_tokens=512, avg_output_tokens=128,
        decode_batch_size=4, selection_mode="theoretical_only",
    )
    _assert_capacity_keys_partitioned(
        standard, expect_step=True, label="standard",
    )

    # Feature-conditional branch 1: speculative draft -> per_op_timing_draft.
    mimo = "XiaomiMiMo/MiMo-7B-RL"
    with_draft = estimate_capacity(
        config=snapshot_config(mimo), resolved=resolve_snapshot(mimo),
        gpu_sku="H100-SXM", num_gpus=1, parallel=ParallelConfig(),
        avg_input_tokens=512, avg_output_tokens=128, decode_batch_size=4,
        s_verify=3, speculative_draft="recursive",
        selection_mode="theoretical_only",
    )
    _assert_capacity_keys_partitioned(
        with_draft, expect_step=True,
        expected_optional=frozenset({"per_op_timing_draft"}),
        label="speculative_draft",
    )

    # Feature-conditional branch 2: media -> encode.
    with_media = estimate_capacity(
        config=llama_cfg, resolved=llama_res, gpu_sku="H100-SXM", num_gpus=1,
        parallel=ParallelConfig(), avg_input_tokens=512, avg_output_tokens=128,
        decode_batch_size=4, media={"images": [{"width": 560, "height": 560}]},
        selection_mode="theoretical_only",
    )
    _assert_capacity_keys_partitioned(
        with_media, expect_step=True,
        expected_optional=frozenset({"encode"}),
        label="media_encode",
    )

    # Feature-conditional branch 3: Ulysses CP -> head_repartition_kv_producers.
    ds = "deepseek-ai/DeepSeek-V2-Lite"
    with_ulysses = estimate_capacity(
        config=snapshot_config(ds), resolved=resolve_snapshot(ds),
        gpu_sku="H200", num_gpus=4,
        parallel=ParallelConfig(cp=4, cp_scheme="ulysses"),
        avg_input_tokens=512, avg_output_tokens=128, decode_batch_size=1,
        selection_mode="theoretical_only",
    )
    _assert_capacity_keys_partitioned(
        with_ulysses, expect_step=True,
        expected_optional=frozenset({"head_repartition_kv_producers"}),
        label="ulysses_cp",
    )

    # Exact union across all live servable branches == entire CAPACITY_FIELDS
    # (no undeclared keys AND no dead/unreachable declarations).
    observed_union = (
        set(standard) | set(with_draft) | set(with_media) | set(with_ulysses)
    )
    partition_union = (
        set(capacity_field_names(disagg_owner="prefill"))
        | set(capacity_field_names(disagg_owner="decode"))
        | set(capacity_field_names(disagg_owner="shared"))
    )
    assert observed_union == partition_union == set(capacity_field_names())

    # Both infeasible no-step paths (`without_step` and `refused_estimate`) drop
    # every step-only field and preserve every non-step non-optional field.
    kv_oom = estimate_capacity(
        config=llama_cfg, resolved=llama_res, gpu_sku="H100-SXM", num_gpus=1,
        parallel=ParallelConfig(), avg_input_tokens=5_000_000,
        avg_output_tokens=128, decode_batch_size=1,
        selection_mode="theoretical_only",
    )
    assert kv_oom["infeasibility_reason"]
    _assert_capacity_keys_partitioned(kv_oom, expect_step=False, label="kv_oom")

    qwen72 = "Qwen/Qwen2.5-72B"
    weight_oom = estimate_capacity(
        config=snapshot_config(qwen72), resolved=resolve_snapshot(qwen72),
        gpu_sku="H100-SXM", num_gpus=1, parallel=ParallelConfig(),
        avg_input_tokens=512, avg_output_tokens=128, decode_batch_size=1,
        selection_mode="theoretical_only",
    )
    assert weight_oom["infeasibility_reason"]
    _assert_capacity_keys_partitioned(
        weight_oom, expect_step=False, label="weight_oom",
    )

    # Measured lookup adds only `<row_list>_measured_by_declaration` companions.
    measured = estimate_capacity(
        config=llama_cfg, resolved=llama_res, gpu_sku="H100-SXM", num_gpus=1,
        parallel=ParallelConfig(), avg_input_tokens=512, avg_output_tokens=128,
        decode_batch_size=4, selection_mode="measured_first",
        calibration_rows=[
            _corpus.row(model=llama, spec_hash=llama_res.identity_hash(),
                        parallel="tp=1"),
        ],
    )
    _assert_capacity_keys_partitioned(
        measured, expect_step=True,
        expected_measured_rows=frozenset({"per_op_timing", "per_op_timing_decode"}),
        label="measured_lookup",
    )

    # Falsifiability self-check: an undeclared key or dropped required key MUST fail.
    with pytest.raises(AssertionError, match="undeclared_probe_key"):
        _assert_capacity_keys_partitioned(
            {**standard, "undeclared_probe_key": 1},
            expect_step=True, label="counterfactual_undeclared",
        )
    with pytest.raises(AssertionError, match="missing=\\['memory'\\]"):
        _assert_capacity_keys_partitioned(
            {k: v for k, v in standard.items() if k != "memory"},
            expect_step=True, label="counterfactual_missing",
        )
