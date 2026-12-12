"""Unified vocabulary consistency gates for F5 (Frontier / Compare / Gallery).

Every declared vocabulary table exempted in `tools/scoreboard.py` for F5 is
pinned here to its authoritative type / schema / runtime producer:

  * `frontier.AXES`               <-> `CloudPhase` + real `throughput_cloud` 12 rate fields
  * `frontier.LINE_AXES`          <-> `LineAxis` + `POINT_DIMS` + `line_view`
  * `frontier.POINT_FIXES`        <= `POINT_DIMS` + `point_coordinates` / `frontier_view`
  * `sweep_runtime._COMPARE_VIEWS`<= `SweepCloudDim` + `frontier_view`
  * `sweep_grid.GALLERY_LANDING_VENDORS` <= model spec & snapshot vendor slugs
  * `sweep_grid.GALLERY_GPUS`     <= `gpu_specs.csv` (import-time `_series` gate)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

import backend.arch as arch_pkg
from backend.api._models import ParallelFrontierRequest
from backend.api.gallery_overview import _family_of
from backend.api.sweep_runtime import _COMPARE_VIEWS
from backend.arch.snapshots import iter_snapshot_ids
from backend.inference import gallery_axes
from backend.inference.batch_sweep import measure_points
from backend.inference.capacity import CapacitySweepPlan, SweepCloudDim, walk_sweep_cell
from backend.inference.frontier import (
    AXES,
    CloudPhase,
    LINE_AXES,
    LineAxis,
    PHASES,
    POINT_DIMS,
    POINT_FIXES,
    PointDim,
    frontier_view,
    line_view,
)
from backend.inference.gpu_specs import load_gpu_specs
from backend.inference.parallel_config import ParallelConfig
from backend.inference.parallel_sweep import CloudDim, _series
from backend.inference.point_cloud import point_coordinates
from backend.inference.sweep_grid import GALLERY_GPUS, GALLERY_LANDING_VENDORS
from tests.sweep_parity import Deployment, FixtureBench


@pytest.fixture(scope="module")
def measured_throughput_cloud():
    """One real `CapacitySweepPlan.throughput_cloud` with full FixtureBench
    measurements so both phases and all three tracks (`sol`, `measured`,
    `partial`) are populated by the production pipeline."""
    model_id = "meta-llama/Llama-3.2-1B"
    with FixtureBench() as bench:
        dep = Deployment(
            model_id,
            selection_mode="envelope",
            measurement_scope=bench.scope,
        )
        env = dep.env()
        env.pop("avg_input_tokens", None)
        plan = CapacitySweepPlan.of(
            seq_lens=[1024],
            batch_grid=[{"key": "b1", "prefill_batch_size": 1, "decode_batch_size": 1}],
            **env,
        )
        results = [walk_sweep_cell(cell) for cell in plan.cells()]
        per_seq = [seq for cell in results for seq in cell]
        measure_points([pt for seq in per_seq for pt in seq], **plan.measurement())
        estimates = [[pt["sol"] for pt in seq] for seq in per_seq]
        cloud = plan.throughput_cloud(estimates)
    served = [pt for pt in cloud if "refused" not in pt]
    assert served, "expected at least one served point from throughput_cloud"
    return cloud, served, estimates[0][0]


def test_axes_matches_cloud_phase_and_all_12_rates_exist_in_throughput_cloud(
    measured_throughput_cloud,
):
    cloud, served, estimate = measured_throughput_cloud

    assert set(AXES) == set(get_args(CloudPhase)) == set(PHASES)

    # Every phase in AXES declares the exact track keys published by `phase_throughput`.
    for phase, tracks in AXES.items():
        published = estimate["phases"][phase]["throughput"]
        published_tracks = {
            k for k, v in published.items()
            if isinstance(v, dict) and "per_request" in v and "per_gpu" in v
        }
        assert set(tracks) == published_tracks, (phase, tracks, published_tracks)

    rate_fields = [
        field
        for tracks in AXES.values()
        for pair in tracks.values()
        for field in pair
    ]
    assert len(rate_fields) == 12
    assert len(set(rate_fields)) == 12, "AXES rate field names must be unique"

    for pt in served:
        missing = set(rate_fields) - set(pt)
        assert not missing, f"throughput_cloud point missing AXES rate fields: {missing}"
        for field in rate_fields:
            val = pt[field]
            assert isinstance(val, float) and math.isfinite(val) and val > 0, (field, val)

    # Read-path check: every declared (phase, track) renders a non-empty frontier and line.
    for phase, tracks in AXES.items():
        for track in tracks:
            fv = frontier_view(
                cloud, dims=POINT_DIMS, fix={}, group_by=["gpu_sku"],
                phase=phase, track=track,
            )
            assert fv["series"] and fv["series"][0]["frontier"], (phase, track)
            lv = line_view(
                cloud, dims=POINT_DIMS, x="context", fix={}, group_by=["gpu_sku"],
                phase=phase, track=track,
            )
            assert lv["series"] and lv["series"][0]["points"], (phase, track)

    # Falsifiability: the API request model rejects any phase outside CloudPhase.
    with pytest.raises(ValidationError):
        ParallelFrontierRequest.model_validate({
            "sweep": {"model_id": "meta-llama/Llama-3.2-1B", "contexts": [1024], "modes": ["tp_tp"]},
            "phase": "not_a_phase",
        })


def test_line_axes_matches_line_axis_and_maps_into_cloud_dims(
    measured_throughput_cloud,
):
    cloud, served, _estimate = measured_throughput_cloud
    all_cloud_dims = set(POINT_DIMS)
    assert all_cloud_dims == set(get_args(PointDim)) == set(get_args(CloudDim))

    assert set(LINE_AXES) == set(get_args(LineAxis))
    assert set(LINE_AXES.values()) <= all_cloud_dims

    pt = served[0]
    assert set(LINE_AXES) <= set(pt), "every line X key must exist on a served cloud point"
    assert set(LINE_AXES.values()) <= set(pt), "every mapped coordinate must exist on a cloud point"

    for x in LINE_AXES:
        lv = line_view(cloud, dims=POINT_DIMS, x=x, fix={}, group_by=["gpu_sku"])
        assert lv["series"] and lv["series"][0]["points"], x

    # Falsifiability: line_view rejects any X outside LINE_AXES.
    with pytest.raises(ValueError, match="unknown line axis"):
        line_view(cloud, dims=POINT_DIMS, x="not_an_axis", fix={}, group_by=["gpu_sku"])


def test_point_fixes_keys_and_values_within_cloud_dims(measured_throughput_cloud):
    _cloud, served, _estimate = measured_throughput_cloud
    all_cloud_dims = set(POINT_DIMS)

    assert POINT_FIXES
    assert set(POINT_FIXES) <= all_cloud_dims
    for fixer, fixed in POINT_FIXES.items():
        assert fixed, f"POINT_FIXES[{fixer!r}] must name at least one fixed coordinate"
        assert set(fixed) <= all_cloud_dims
        assert fixer not in fixed
        assert len(fixed) == len(set(fixed))

    # Behavioral check: distinct layouts uniquely determine their fixed coordinates
    # and frontier_view attaches those fixed coordinates to each series group.
    sample = served[0]
    deployments = [
        ParallelConfig(),
        ParallelConfig(ep_moe=8, dp_attention=8),
        ParallelConfig(tp_attention=4, tp_dense_ffn=4, tp_moe_expert=4),
    ]
    synthetic = [
        {
            **sample,
            **point_coordinates(
                parallel=cfg, gpu_sku="H100-SXM", context=1024,
                batch_key="b1", draft_tokens=0, acceptance=1.0, ep_load_factor=1.0,
            ),
        }
        for cfg in deployments
    ]
    for fixer, fixed in POINT_FIXES.items():
        seen: dict[object, tuple[object, ...]] = {}
        for pt in synthetic:
            key = pt[fixer]
            vals = tuple(pt[f] for f in fixed)
            if key in seen:
                assert seen[key] == vals
            seen[key] = vals
        fv = frontier_view(synthetic, dims=POINT_DIMS, fix={}, group_by=[fixer])
        assert fv["fixes"][fixer] == list(fixed)
        for line in fv["series"]:
            for coord in fixed:
                assert coord in line["group"], (fixer, coord, line["group"])


def test_compare_views_groupings_within_sweep_cloud_dim(measured_throughput_cloud):
    cloud, _served, _estimate = measured_throughput_cloud
    sweep_dims = set(get_args(SweepCloudDim))
    assert set(POINT_DIMS) < sweep_dims

    assert _COMPARE_VIEWS
    for view_name, grouping in _COMPARE_VIEWS.items():
        assert grouping, f"_COMPARE_VIEWS[{view_name!r}] must not be empty"
        assert set(grouping) <= sweep_dims, (view_name, grouping)
        assert len(grouping) == len(set(grouping)), (view_name, grouping)

    compare_cloud = [{**pt, "row": 0} for pt in cloud]
    dims = get_args(SweepCloudDim)
    for view_name, grouping in _COMPARE_VIEWS.items():
        fv = frontier_view(compare_cloud, dims=dims, fix={}, group_by=grouping)
        assert fv["series"], view_name

    # Falsifiability: grouping by a coordinate outside SweepCloudDim is refused.
    with pytest.raises(ValueError, match="unknown cloud dimension"):
        frontier_view(compare_cloud, dims=dims, fix={}, group_by=("not_a_sweep_dim",))


def test_gallery_landing_vendors_subset_of_spec_vendor_slugs(monkeypatch):
    models_dir = Path(arch_pkg.__file__).resolve().parent / "models"
    spec_vendors = {
        path.stem.split("__", 1)[0].lower()
        for path in models_dir.glob("*.yaml")
        if "__" in path.stem
    }
    snap_vendors = {_family_of(mid) for mid in iter_snapshot_ids()}

    assert GALLERY_LANDING_VENDORS
    assert len(GALLERY_LANDING_VENDORS) == len(set(GALLERY_LANDING_VENDORS))
    assert all(v == v.lower() and v for v in GALLERY_LANDING_VENDORS)
    assert set(GALLERY_LANDING_VENDORS) <= spec_vendors
    assert set(GALLERY_LANDING_VENDORS) <= snap_vendors

    # Falsifiability: an unknown vendor slug is rejected by gallery_axes.
    monkeypatch.setattr(
        gallery_axes, "GALLERY_LANDING_VENDORS",
        [*GALLERY_LANDING_VENDORS, "nonexistent-vendor-slug"],
    )
    with pytest.raises(ValueError, match="nonexistent-vendor-slug"):
        gallery_axes.axes_payload()


def test_gallery_gpus_subset_of_gpu_specs_and_series_gate_rejects_unknown():
    spec_skus = {g.sku for g in load_gpu_specs()}
    assert GALLERY_GPUS
    assert len(GALLERY_GPUS) == len(set(GALLERY_GPUS))
    assert set(GALLERY_GPUS) <= spec_skus
    assert _series(*GALLERY_GPUS) == list(GALLERY_GPUS)

    with pytest.raises(ValueError, match="NOT-A-REAL-GPU"):
        _series("NOT-A-REAL-GPU")
