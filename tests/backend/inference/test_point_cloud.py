"""One point cloud: coordinates, grid rungs, and absent points as data."""
from __future__ import annotations

import pytest
import ast
from itertools import pairwise
import pathlib

from backend.inference.capacity import CapacityKnobs, CapacitySweepPlan
from backend.inference.frontier import (POINT_DIMS, SINGLE_GPU_MODE,
                                        absent_point, frontier_view,
                                        parallel_mode)
from backend.inference.parallel_config import ParallelConfig
from backend.inference.sweep_grid import (CONTEXT_GRID, CURATED_CONTEXTS,
                                          GPU_COUNT_GRID,
                                          SCALING_CONTEXTS,
                                          SCALING_DECODE_LADDER,
                                          SCALING_DEGREES)


def test_only_the_point_cloud_module_makes_points():
    """The vocabulary may live in `frontier`, but point construction — served
    values and absence alike — has one producer interface."""
    root = pathlib.Path(__file__).resolve().parents[3] / "backend"
    offenders = []
    for path in sorted(root.rglob("*.py")):
        if path.name != "point_cloud.py":
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    called = node.func
                    name = (called.id if isinstance(called, ast.Name)
                            else called.attr if isinstance(called, ast.Attribute)
                            else "")
                    if name in {"absent_point", "cloud_point"}:
                        offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert offenders == []


def test_only_the_producer_appends_cloud_points():
    """Adapters may enumerate records; only `produce_cloud` fills a cloud."""
    root = pathlib.Path(__file__).resolve().parents[3] / "backend"
    offenders = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (path.name == "point_cloud.py"
                    and isinstance(node, ast.Attribute)
                    and node.attr == "append"
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "points"):
                continue
            if (isinstance(node, ast.Attribute)
                    and node.attr == "append"
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "points"):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert offenders == []


def test_every_surface_context_is_a_measured_context():
    assert 65536 not in CONTEXT_GRID
    assert set(CURATED_CONTEXTS) <= set(CONTEXT_GRID)
    assert list(CURATED_CONTEXTS) == SCALING_CONTEXTS


def test_the_gpu_and_decode_ladders_are_grid_subsets():
    # The model-level answer's degrees span the full GPU_COUNT_GRID
    # (`SCALING_DEGREES = GPU_COUNT_GRID`, docs/sweep_card_class.md §2.B).
    assert list(GPU_COUNT_GRID) == SCALING_DEGREES
    expected = (1, 8, 16, 32, 64, 128, 256, 512, 1024)
    assert expected == SCALING_DECODE_LADDER


def test_an_absent_point_states_every_coordinate_and_a_closed_reason():
    coords = {name: 0 for name in POINT_DIMS}
    point = absent_point(coords, "capacity", "the cache does not fit")
    assert point["refused"] == "capacity"
    assert point["reason"] == "the cache does not fit"
    with pytest.raises(ValueError, match="missing \\['context'\\]"):
        absent_point({k: v for k, v in coords.items() if k != "context"},
                     "capacity", "missing")
    with pytest.raises(ValueError, match="unknown point refusal"):
        absent_point(coords, "somewhere_else", "not a vocabulary word")
    with pytest.raises(ValueError, match="unknown point refusal"):
        absent_point(coords, "not_enumerated", "no producer writes this word")


def test_a_served_point_also_states_every_coordinate():
    from backend.inference.point_cloud import CloudRecord, produce_cloud

    coords = {name: 0 for name in POINT_DIMS}
    with pytest.raises(ValueError, match="missing=\\['context'\\]"):
        produce_cloud([CloudRecord(
            coordinates={k: v for k, v in coords.items()
                        if k != "context"},
            estimate=_est(0.01))])


def test_the_producer_keeps_each_records_source_token():
    """A Gallery record's coverage index follows its filled point."""
    from backend.inference.point_cloud import CloudRecord, produce_cloud

    coords = {name: 0 for name in POINT_DIMS}
    cloud = produce_cloud([
        CloudRecord(coordinates=coords, estimate=_est(0.01), token="source"),
    ])
    assert cloud.tokens[id(cloud.points[0])] == "source"


def test_a_view_admits_an_absent_point_but_no_front_uses_it():
    coords = {name: 0 for name in POINT_DIMS}
    cloud = [
        {**coords, "gpu_sku": "A", "tok_s_per_user": 10,
         "tok_s_per_gpu": 10},
        absent_point({**coords, "gpu_sku": "A"}, "capacity", "too large"),
    ]
    view = frontier_view(cloud, dims=POINT_DIMS, fix={}, group_by=["gpu_sku"])
    assert len(view["series"][0]["frontier"]) == 1
    assert view["values"]["gpu_sku"] == ["A"]


def test_batch_rung_controls_keep_grid_order():
    base = {name: 0 for name in POINT_DIMS}
    keys = ("b1024", "b128", "b64", "max")
    cloud = [{**base, "batch_key": key} for key in keys]
    view = frontier_view(cloud, dims=POINT_DIMS, fix={}, group_by=["gpu_sku"])
    assert view["values"]["batch_key"] == ["b64", "b128", "b1024", "max"]


def test_parallel_mode_is_the_config_shape_not_a_label():
    assert parallel_mode(None) == "tp1"
    assert parallel_mode(ParallelConfig(tp_attention=1)) == "tp1"
    assert parallel_mode(ParallelConfig(
        dp_attention=8, ep_moe=8)) == "dp_ep"
    assert parallel_mode(ParallelConfig(
        tp_attention=8, tp_dense_ffn=8, ep_moe=8)) == "tp_ep"
    assert parallel_mode(ParallelConfig(tp_attention=3)) == "custom"


def test_a_plan_point_maps_to_the_cloud_coordinates():
    from backend.inference.point_cloud import point_coordinates
    from kernel_bench.plan import PlanPoint

    point = PlanPoint(16384, 8192, 8, 64, 1.5)
    coordinates = point_coordinates(
        parallel=ParallelConfig(tp_attention=2, tp_dense_ffn=2,
                                tp_moe_expert=2), gpu_sku="H100-SXM",
        context=point.seq_len, batch_key="b64",
        draft_tokens=point.s_verify - 1, acceptance=0.8,
        ep_load_factor=point.ep_load_factor)
    assert coordinates == {
        "mode": "tp_tp", "num_gpus": 2, "layout": "TP2", "gpu_sku": "H100-SXM",
        "context": 16384, "batch_key": "b64", "draft_tokens": 7,
        "acceptance": 0.8, "ep_load_factor": 1.5,
    }


def _est(tpot: float, max_batch: int = 64) -> dict:
    # `per_request` is the rate one request sees, as the producer publishes
    # it (`phases.phase_throughput`): the point reads it, it divides nothing.
    return {
        "max_batch_per_gpu": max_batch,
        "phases": {"decode": {"throughput": {"sol": {
            "time_per_output_token_s": tpot,
            "per_request": 1 / tpot,
            "per_gpu": 1 / tpot,
        }, "concurrent_requests": max_batch}}},
    }


def test_an_estimate_cloud_states_coordinates_and_keeps_absences():
    knobs = CapacityKnobs(
        parallel=ParallelConfig(tp_attention=2, tp_dense_ffn=2,
                                tp_moe_expert=2),
        s_verify=3, acceptance_rate=0.7, ep_load_factor=1.5)
    plan = CapacitySweepPlan.of(
        seq_lens=[1024, 2048], config={}, gpu_sku="H100-SXM", knobs=knobs,
        batch_grid=[{"key": "b1", "prefill_batch_size": 1,
                     "decode_batch_size": 1},
                    {"key": "b64", "prefill_batch_size": 64,
                     "decode_batch_size": 64}])
    cloud = plan.throughput_cloud([
        [_est(0.01), _est(0.02, max_batch=2)],
        [_est(0.03), _est(0.04, max_batch=2)],
    ])
    served = cloud[0]
    assert {k: served[k] for k in POINT_DIMS} == {
        "mode": "tp_tp", "num_gpus": 2, "layout": "TP2", "gpu_sku": "H100-SXM",
        "context": 1024, "batch_key": "b1", "draft_tokens": 2,
        "acceptance": 0.7, "ep_load_factor": 1.5,
    }
    absent = cloud[1]
    assert absent["refused"] == "capacity"
    assert absent["context"] == 1024 and absent["batch_key"] == "b64"
    assert len(cloud) == 4


def test_a_max_rung_that_is_an_explicit_batch_is_one_cloud_point():
    """The `max` display alias does not make a second coordinate.

    `max_batch_rung` resolves the sentinel onto the grid's own rung. When
    that rung is a `bN` the cloud already states, the two request keys name
    one estimate; the cloud keeps it once, named by the alias readers
    filter on (`max`).
    """
    knobs = CapacityKnobs(parallel=ParallelConfig(tp_attention=2,
                                                   tp_dense_ffn=2))
    plan = CapacitySweepPlan.of(
        seq_lens=[1024], config={}, gpu_sku="H100-SXM", knobs=knobs,
        batch_grid=[{"key": "b64", "prefill_batch_size": 64,
                     "decode_batch_size": 64},
                    {"key": "max", "prefill_batch_size": 64,
                     "decode_batch_size": None}])
    est = _est(0.01)
    est["phases"]["decode"]["batch"] = 64
    cloud = plan.throughput_cloud([[est, dict(est)]])
    assert len(cloud) == 1
    assert cloud[0]["batch_key"] == "max"


def _cloud_point(gpu: str, mode: str, n: int, ctx: int, key: str, batch: int,
                 per_gpu: float) -> dict:
    return {"mode": mode, "num_gpus": n, "gpu_sku": gpu, "context": ctx,
            "batch_key": key, "draft_tokens": 0, "acceptance": 1.0,
            "ep_load_factor": 1.0, "batch": batch, "layout": f"{mode}{n}",
            "tok_s_per_user": 1000.0 / batch, "tok_s_per_gpu": per_gpu}


def test_a_line_view_keeps_the_best_point_at_each_x_and_says_which():
    """Several points of one line at one X (a dimension neither held nor
    grouped): the line keeps the one with the most tokens/s per GPU, with
    its own coordinates, so a hover can name the deployment."""
    from backend.inference.frontier import line_view
    cloud = [
        _cloud_point("B300", "dp_ep", 8, 1024, "max", 512, 90.0),
        _cloud_point("B300", "tp_tp", 8, 1024, "max", 256, 120.0),
        _cloud_point("B300", "dp_ep", 1, 1024, "max", 64, 50.0),
        _cloud_point("B300", "dp_ep", 8, 4096, "max", 128, 40.0),
        absent_point({name: 0 for name in POINT_DIMS}
                     | {"gpu_sku": "B300", "context": 1024},
                     "capacity", "too large"),
    ]
    v = line_view(cloud, dims=POINT_DIMS, x="num_gpus",
                  fix={"context": [1024]}, group_by=["gpu_sku"])
    (line,) = v["series"]
    assert [(p["num_gpus"], p["mode"]) for p in line["points"]] == [
        (1, "dp_ep"), (8, "tp_tp")]
    # Its controls are `frontier_view`'s: one vocabulary across forms.
    assert v["values"] == frontier_view(
        cloud, dims=POINT_DIMS, fix={"context": [1024]},
        group_by=["gpu_sku"])["values"]


def test_a_line_view_says_which_dimensions_it_kept_the_best_of():
    """Keeping the best at an X drops the rest, and the view owns that: the
    dimensions whose points met there are published as `merged`, so a page
    can say so rather than drawing one deployment's chart and calling it
    the chart of every held value. A dimension the view groups by never
    merges — splitting the lines by one is how a reader sees it — and a
    page cannot work this out from its own request: whether two points
    meet is a fact about the cloud."""
    from backend.inference.frontier import line_view
    cloud = [
        _cloud_point("B300", "dp_ep", 8, 1024, "b8", 8, 40.0),
        _cloud_point("B300", "dp_ep", 8, 1024, "max", 512, 90.0),
        _cloud_point("B300", "tp_tp", 8, 1024, "max", 256, 120.0),
        _cloud_point("B300", "dp_ep", 1, 1024, "max", 64, 50.0),
    ]

    def merged(**kw) -> list:
        return line_view(cloud, dims=POINT_DIMS, x="num_gpus",
                         fix={"context": [1024], **kw.pop("fix", {})},
                         **kw)["merged"]

    # One line for the card: three points meet at 8 GPUs, on the mode, the
    # deployment it names and the batch. The held context merges nothing.
    assert merged(group_by=["gpu_sku"]) == ["mode", "layout", "batch_key"]
    # A line per mode: at one X the mode's deployment comes with it (a
    # layout is one mode at one GPU count), so the batch is what is left.
    assert merged(group_by=["gpu_sku", "mode"]) == ["batch_key"]
    # Nothing meets once the batch is held to one value: every point of a
    # line is at its own X, and the chart is of all of them.
    assert merged(group_by=["gpu_sku", "layout"], fix={"batch_key": ["max"]}) == []


def test_a_line_along_batch_reads_each_points_own_batch():
    """`batch` is the point's per-GPU decode batch: the `max` rung lands on
    its ceiling, and a ladder rung equal to that ceiling is the same X."""
    from backend.inference.frontier import line_view
    cloud = [_cloud_point("H200", "tp_tp", 2, 1024, key, b, per_gpu)
             for key, b, per_gpu in (("b1", 1, 10.0), ("b64", 64, 300.0),
                                     ("max", 64, 300.0), ("max", 96, 320.0))]
    cloud[3]["context"] = 4096
    (line,) = line_view(cloud, dims=POINT_DIMS, x="batch",
                        fix={"context": [1024]}, group_by=["context"])["series"]
    assert [p["batch"] for p in line["points"]] == [1, 64]
    with pytest.raises(ValueError, match="unknown line axis"):
        line_view(cloud, dims=POINT_DIMS, x="batch_key", fix={}, group_by=[])


def test_the_one_gpu_point_is_every_ladders_first_rung_once():
    """One point per deployment: the one-GPU deployment's coordinate is
    `tp1` (`parallel_mode`). A view holds and groups it into every mode with
    a ladder of its own, draws it once in a front over several modes, and
    grows no one-point line for a mode whose every degree past one refused."""
    from backend.inference.frontier import SINGLE_GPU_MODE, line_view
    one = _cloud_point("B300", SINGLE_GPU_MODE, 1, 1024, "max", 64, 50.0)
    cloud = [
        one,
        _cloud_point("B300", "dp_ep", 8, 1024, "max", 512, 90.0),
        _cloud_point("B300", "tp_tp", 8, 1024, "max", 256, 120.0),
        absent_point({**{name: 0 for name in POINT_DIMS}, "mode": "cp_ep",
                      "num_gpus": 8, "gpu_sku": "B300", "context": 1024},
                     "layout", "CP over a recurrent mixer"),
    ]
    held = line_view(cloud, dims=POINT_DIMS, x="num_gpus",
                     fix={"mode": ["dp_ep"], "num_gpus": [1]}, group_by=[])
    assert held["series"][0]["points"] == [one]
    lines = line_view(cloud, dims=POINT_DIMS, x="num_gpus", fix={},
                      group_by=["mode"])
    by_mode = {s["group"]["mode"]: [p["num_gpus"] for p in s["points"]]
               for s in lines["series"]}
    assert by_mode == {"dp_ep": [1, 8], "tp_tp": [1, 8], "cp_ep": []}
    assert lines["values"]["mode"] == ["cp_ep", "dp_ep", "tp_tp"]
    (front,) = frontier_view(cloud, dims=POINT_DIMS, fix={},
                             group_by=["gpu_sku"])["series"]
    assert sum(p is one for p in front["frontier"]) <= 1
    # A cloud with no ladder keeps the one-GPU deployment as its own mode.
    alone = frontier_view([one], dims=POINT_DIMS, fix={}, group_by=["mode"])
    assert [s["group"]["mode"] for s in alone["series"]] == [SINGLE_GPU_MODE]


def test_both_clouds_keep_a_point_past_the_context_that_fits_and_drop_one_that_does_not():
    """One rule for both producers: KV capacity (`capacity.fits`) decides
    whether a point exists; a context past the model's published length
    keeps its values, flagged."""
    knobs = CapacityKnobs(parallel=ParallelConfig(tp_attention=2, tp_dense_ffn=2,
                                                  tp_moe_expert=2))
    plan = CapacitySweepPlan.of(
        seq_lens=[1048576], config={}, gpu_sku="H100-SXM", knobs=knobs,
        batch_grid=[{"key": "b1", "prefill_batch_size": 1, "decode_batch_size": 1},
                    {"key": "b64", "prefill_batch_size": 1, "decode_batch_size": 64}])
    past = lambda est: {**est, "beyond_max_context": True}
    cloud = plan.throughput_cloud([[past(_est(0.01, max_batch=2)),
                                past(_est(0.02, max_batch=2))]])
    kept, dropped = cloud
    assert kept["beyond_max_context"] is True and "refused" not in kept
    assert dropped["refused"] == "capacity"


def _two_phase_estimate(*, tpot: float, batch: int, ttft: float,
                        prompt: int, gpus: int = 1) -> dict:
    """An estimate as the producer publishes it: each phase's rates named
    once (`phases.phase_throughput`), including the rate ONE request sees."""
    def rates(tokens: float, t: float, per_request: float) -> dict:
        return {"sol": {"per_request": per_request, "per_gpu": tokens / t / gpus,
                        "time_per_output_token_s": t / (tokens / batch)},
                "concurrent_requests": batch}
    return {"phases": {
        "decode": {"batch": batch, "t_sol_s": tpot,
                   "throughput": rates(batch, tpot, 1 / tpot)},
        "prefill": {"batch": 1, "t_sol_s": ttft,
                    "coverage": {"measured": 0, "total": 3},
                    "throughput": {"sol": {"per_request": prompt / ttft,
                                           "per_gpu": prompt / ttft / gpus}}}}}


def test_one_point_carries_both_phases_of_one_estimate():
    """A cloud point is a decode rung that also states the deployment's
    prefill: both phases read off the ONE estimate, neither recomputed."""
    from backend.inference.frontier import cloud_point

    pt = cloud_point(_two_phase_estimate(tpot=0.01, batch=8, ttft=0.05,
                                         prompt=1000))
    assert pt["tok_s_per_user"] == pytest.approx(100.0)
    assert pt["tok_s_per_gpu"] == pytest.approx(800.0)
    assert pt["prefill_tok_s_per_user"] == pytest.approx(20000.0)
    assert pt["prefill_tok_s_per_gpu"] == pytest.approx(20000.0)
    assert pt["prefill_batch"] == 1 and pt["prefill_t_s"] == 0.05
    assert pt["prefill_coverage"] == {"measured": 0, "total": 3}
    # A phase the estimate does not carry is simply not on the point.
    decode_only = _two_phase_estimate(tpot=0.01, batch=8, ttft=0.05, prompt=1000)
    decode_only["phases"].pop("prefill")
    assert "prefill_tok_s_per_gpu" not in cloud_point(decode_only)


def _phase_point(**over) -> dict:
    """A cloud point as the PRODUCER emits it, which includes its mode
    coordinate: a one-GPU deployment is ONE deployment whatever mode was
    asked for, and `parallel_mode` stamps it `SINGLE_GPU_MODE`.

    A probe that stamps a one-GPU point `tp_tp` is a cloud shape no
    producer can make, and a view's expansion through `mode_ladders` then
    never runs under the test — which is how `view_forms` came to group on
    the raw coordinate unseen."""
    base = {name: 0 for name in POINT_DIMS}
    base.update(gpu_sku="B300", mode="tp_tp", num_gpus=1, context=1024,
                batch_key="b1", batch=1,
                tok_s_per_user=10.0, tok_s_per_gpu=10.0,
                prefill_tok_s_per_user=900.0, prefill_tok_s_per_gpu=900.0)
    base.update(over)
    if int(base["num_gpus"]) == 1:
        base["mode"] = SINGLE_GPU_MODE
    return base


def test_a_ladder_that_starts_at_the_one_gpu_point_moves_with_num_gpus():
    """Every mode's ladder starts at the one-GPU deployment, which the
    cloud carries once under `SINGLE_GPU_MODE` (`mode_ladders`). Asked on
    the raw mode coordinate, that point is a mode of its own: a mode whose
    only priced degrees are one GPU and one more falls into two groups of
    a single X apiece, nothing "moves", and "vs GPUs" is disabled with the
    untrue sentence "decode does not move with num_gpus here" — a gate
    that lies about the cloud it reads.

    `view_forms` asks through the same expansion every view groups by."""
    from backend.inference.frontier import view_forms

    cloud = [_phase_point(num_gpus=1, tok_s_per_gpu=10.0,
                          prefill_tok_s_per_gpu=900.0),
             _phase_point(num_gpus=2, mode="dp_ep", tok_s_per_gpu=8.0,
                          prefill_tok_s_per_gpu=700.0)]
    assert [p["mode"] for p in cloud] == [SINGLE_GPU_MODE, "dp_ep"]
    forms = view_forms(cloud)
    assert forms["decode"]["num_gpus"] is None, forms["decode"]["num_gpus"]
    assert forms["prefill"]["num_gpus"] is None, forms["prefill"]["num_gpus"]


def test_a_cloud_says_which_phase_moves_with_which_axis():
    """Which (phase, form) pairs a cloud can answer is derived FROM the
    cloud, not declared per phase: prefill is stamped on every decode rung
    of a layout, so a prefill line along the decode batch is flat and is
    refused with that reason, while decode's moves and is a view."""
    from backend.inference.frontier import view_forms

    cloud = [
        _phase_point(batch_key="b1", batch=1, tok_s_per_gpu=10.0),
        _phase_point(batch_key="b8", batch=8, tok_s_per_gpu=50.0),
        _phase_point(num_gpus=2, batch_key="b1", batch=1, tok_s_per_gpu=8.0,
                     prefill_tok_s_per_gpu=700.0),
        _phase_point(num_gpus=2, batch_key="b8", batch=8, tok_s_per_gpu=40.0,
                     prefill_tok_s_per_gpu=700.0),
    ]
    forms = view_forms(cloud)
    assert forms["decode"]["batch"] is None
    assert forms["decode"]["num_gpus"] is None
    assert "same at every batch" in forms["prefill"]["batch"]
    assert forms["prefill"]["num_gpus"] is None
    # The front needs no axis, so it is a view of either phase.
    assert forms["decode"]["frontier"] is None and forms["prefill"]["frontier"] is None
    # One context in this cloud: nothing to run a line along, for either.
    assert "one context" in forms["decode"]["context"]
    assert "one context" in forms["prefill"]["context"]
    # A cloud whose points price no prefill is no view of that phase at all.
    bare = [{k: v for k, v in p.items() if not k.startswith("prefill_")}
            for p in cloud]
    assert all(why == "no point of this sweep prices prefill"
               for why in view_forms(bare)["prefill"].values())


def test_a_line_runs_along_the_context_for_either_phase():
    """`context` is a coordinate of every cloud, so a line along it is a
    view of either phase — the same holds, the phase's own Y."""
    from backend.inference.frontier import line_view

    cloud = [_phase_point(context=1024, tok_s_per_gpu=10.0,
                          prefill_tok_s_per_gpu=900.0),
             _phase_point(context=4096, tok_s_per_gpu=6.0,
                          prefill_tok_s_per_gpu=700.0)]
    for phase, field, want in (("decode", "tok_s_per_gpu", [10.0, 6.0]),
                               ("prefill", "prefill_tok_s_per_gpu", [900.0, 700.0])):
        (line,) = line_view(cloud, dims=POINT_DIMS, x="context", fix={},
                            group_by=["gpu_sku"], phase=phase)["series"]
        assert [p["context"] for p in line["points"]] == [1024, 4096]
        assert [p[field] for p in line["points"]] == want


def test_a_deployments_line_is_its_own_batch_curve_and_drawn_once():
    """Grouped by `layout`, each line is one deployment through its batches
    — the one-GPU deployment once, not once per mode's ladder — and the
    card's envelope (`envelope_by`) is the card drawn as one line: a band
    is a line of a coarser grouping, not a second construction."""
    cloud = [
        _cloud_point("B300", "tp1", 1, 1024, "b1", 1, 10.0),
        _cloud_point("B300", "tp1", 1, 1024, "b8", 8, 40.0),
        _cloud_point("B300", "dp_ep", 8, 1024, "b1", 1, 12.0),
        _cloud_point("B300", "dp_ep", 8, 1024, "b8", 8, 90.0),
        _cloud_point("B300", "tp_tp", 8, 1024, "b1", 1, 8.0),
        _cloud_point("B300", "tp_tp", 8, 1024, "b8", 8, 60.0),
    ]
    v = frontier_view(cloud, dims=POINT_DIMS, fix={"context": [1024]},
                      group_by=["gpu_sku", "layout"], envelope_by=["gpu_sku"])
    lines = {s["group"]["layout"]: [p["batch"] for p in s["frontier"]]
             for s in v["series"]}
    assert lines == {"tp11": [1, 8], "dp_ep8": [1, 8], "tp_tp8": [1, 8]}
    # A group by deployment states what the deployment fixes.
    assert {(s["group"]["mode"], s["group"]["num_gpus"]) for s in v["series"]} \
        == {("tp1", 1), ("dp_ep", 8), ("tp_tp", 8)}
    alone = frontier_view(cloud, dims=POINT_DIMS, fix={"context": [1024]},
                          group_by=["gpu_sku"])
    assert v["envelopes"] == alone["series"]
    with pytest.raises(ValueError, match="whole lines"):
        frontier_view(cloud, dims=POINT_DIMS, fix={}, group_by=["layout"],
                      envelope_by=["gpu_sku"])


def test_a_line_of_several_deployments_is_a_band_over_them():
    """Which lines this applies to is the LINE's own question, answered
    once (`frontier.line_front`), not something each page remembers to ask
    for.

    A line grouped by deployment is one batch ladder, and its curve is its
    front — no vertex of it is between batches. A line grouped by anything
    coarser — a whole card here, a context on the Gallery, a model row on
    Compare — is several ladders, and the chord between two of them is the
    optimistic reading this exists to remove, so such a line is the band
    over its deployments instead. The two are then the same construction
    asked at two grains: the card's line IS the envelope over its layouts'
    lines.
    """
    cloud = [
        _cloud_point("B300", "tp_tp", 8, 1024, "b1", 1, 8.0),
        _cloud_point("B300", "tp_tp", 8, 1024, "b8", 8, 60.0),
        _cloud_point("B300", "tp_tp", 8, 1024, "b64", 64, 100.0),
        _cloud_point("B300", "dp_ep", 16, 1024, "b8", 8, 40.0),
        _cloud_point("B300", "dp_ep", 16, 1024, "b64", 64, 220.0),
    ]
    by_layout = frontier_view(cloud, dims=POINT_DIMS, fix={},
                              group_by=["gpu_sku", "layout"])["series"]
    assert all(not p.get("interpolated")
               for s in by_layout for p in s["frontier"])
    (card,) = frontier_view(cloud, dims=POINT_DIMS, fix={},
                            group_by=["gpu_sku"])["series"]
    assert any(p.get("interpolated") for p in card["frontier"])
    # Every rung the card's line keeps is a point of one of those lines,
    # and the vertices between them name the deployment that owns the
    # stretch — a reader can tell which deployment to run anywhere on it.
    drawn = [p for s in by_layout for p in s["frontier"]]
    for p in card["frontier"]:
        assert p in drawn or (p["layout"] in {"tp_tp8", "dp_ep16"}
                              and p.get("interpolated"))
    # And asked as a band over those same lines, it is the same answer.
    both = frontier_view(cloud, dims=POINT_DIMS, fix={},
                         group_by=["gpu_sku", "layout"],
                         envelope_by=["gpu_sku"])
    assert both["envelopes"] == [card]


def test_an_envelope_rides_its_lines_and_never_cuts_across_them():
    """The band over several deployments is the best any ONE of them
    reaches at each interactivity, so it follows their curves, waits flat
    left of a curve's most-throughput end, and steps down where a
    deployment runs out of batches.

    The front over the POINTS reads otherwise, and optimistically: A ends
    at 110 tok/s per user and the next deployment that serves a faster
    reader, C, tops out at 400 per GPU, so that front slopes from A's last
    rung down to C's first and claims 678 per GPU at 150 per user, where
    nothing reaches more than 400. No deployment is on that slope:
    splitting a fleet between A and C averages their throughput, but a
    user is served by one of them, so interactivity does not average with
    it.
    """
    from backend.inference.frontier import envelope_front, pareto_front

    def pt(user, gpu, layout, batch):
        return {"tok_s_per_user": float(user), "tok_s_per_gpu": float(gpu),
                "layout": layout, "batch": batch, "batch_key": f"b{batch}"}

    a = [pt(100, 1000, "A", 16), pt(110, 900, "A", 8)]
    b = [pt(110, 150, "B", 32), pt(600, 70, "B", 4)]
    c = [pt(200, 400, "C", 64), pt(800, 40, "C", 2)]
    # A line as a view publishes it: what it is, and the front it drew.
    front = envelope_front([{"group": {"layout": name}, "frontier": line}
                            for name, line in (("A", a), ("B", b), ("C", c))])
    drawn = [(p["tok_s_per_user"], p["tok_s_per_gpu"]) for p in front]
    # Most interactive first, like every front of this module — the two
    # vertices at one interactivity are the step down, in drawing order.
    assert drawn == [(800.0, 40.0), (200.0, 400.0), (110.0, 400.0),
                     (110.0, 900.0), (100.0, 1000.0)]
    # The two vertices at 110 are A dropping out: it has no batch that
    # serves one user faster, so the band steps down to what C reaches.
    # Flat from there to C's own first rung, because a deployment that
    # gives every user 200 tok/s also answers a reader who asked for 110.
    flat = [p for p in front if p.get("interpolated")]
    assert [(p["tok_s_per_user"], p["layout"]) for p in flat] == [(110.0, "C")]
    # On the flat part the line IS its most-throughput rung, held: same
    # deployment, same batch, serving a reader who asked for less. So that
    # batch is named, by the coordinate rather than by a phase's count of
    # it. A vertex genuinely between two batches names none, which is how
    # the two kinds are told apart.
    assert flat[0]["batch_key"] == "b64"

    # Second route: the band's value read off the drawn segments against
    # the definition the axes state — at x, the most any ONE deployment
    # outputs while serving every user at least x tokens/s — worked out
    # from the lines themselves, at a hundred interactivities the vertex
    # construction never saw.
    def band(x):
        segments = list(pairwise(reversed(drawn)))
        return max(y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
                   for (x0, y0), (x1, y1) in segments if x0 <= x <= x1)

    def on(line, x):
        """What one deployment reaches for a reader asking for x: its own
        curve where it covers x, its most-throughput rung left of that, and
        nothing once x is past its last rung."""
        if x > line[-1]["tok_s_per_user"]:
            return 0.0
        if x <= line[0]["tok_s_per_user"]:
            return line[0]["tok_s_per_gpu"]
        lo = max((p for p in line if p["tok_s_per_user"] <= x),
                 key=lambda p: p["tok_s_per_user"])
        hi = min((p for p in line if p["tok_s_per_user"] >= x),
                 key=lambda p: p["tok_s_per_user"])
        if hi["tok_s_per_user"] == lo["tok_s_per_user"]:
            return lo["tok_s_per_gpu"]
        share = ((x - lo["tok_s_per_user"])
                 / (hi["tok_s_per_user"] - lo["tok_s_per_user"]))
        return (lo["tok_s_per_gpu"]
                + (hi["tok_s_per_gpu"] - lo["tok_s_per_gpu"]) * share)

    def reachable(x):
        return max(on(line, x) for line in (a, b, c))

    chord = pareto_front([p for line in (a, b, c) for p in line])
    for i in range(1, 100):
        x = 100.0 + i * (800.0 - 100.0) / 100.0
        assert band(x) == pytest.approx(reachable(x), rel=1e-12)
    # Where A drops out, the front over the POINTS slopes from A's last
    # rung down to C's first instead of stepping, and claims 678 tok/s per
    # GPU at 150 per user — two thirds more than anything reaches there.
    assert band(150.0) == 400.0 and reachable(150.0) == 400.0
    points = sorted((p["tok_s_per_user"], p["tok_s_per_gpu"]) for p in chord)
    (x0, y0), (x1, y1) = next(pq for pq in pairwise(points)
                              if pq[0][0] <= 150.0 <= pq[1][0])
    assert y0 + (y1 - y0) * (150.0 - x0) / (x1 - x0) == pytest.approx(677.8, abs=0.1)


def test_a_band_is_the_best_of_its_lines_at_every_interactivity():
    """The property, on two thousand random shapes: read the published
    band anywhere and it equals the best any ONE line reaches there, and
    it never climbs as the reader asks for more.

    The construction walks breakpoints, solves crossings and drops
    vertices that bend nothing; this asks the definition instead, off the
    drawn segments, at forty interactivities per shape. A tie at a rung —
    which is common, the one-GPU deployment being on every mode's ladder —
    once handed a whole interval to a line that was already overtaken
    there, and the band dipped a third below every line before climbing
    back; no shape below bends that way.
    """
    import random
    from backend.inference.frontier import envelope_front

    def reaches(line, x):
        rungs = sorted((p["tok_s_per_user"], p["tok_s_per_gpu"]) for p in line)
        if x > rungs[-1][0]:
            return None
        if x <= rungs[0][0]:
            return rungs[0][1]
        (x0, y0), (x1, y1) = next(pair for pair in pairwise(rungs)
                                  if pair[0][0] <= x <= pair[1][0])
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    def band(front, x):
        drawn = [(p["tok_s_per_user"], p["tok_s_per_gpu"]) for p in front][::-1]
        if len(drawn) == 1:
            return drawn[0][1] if drawn[0][0] == x else None
        return max((y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
                    for (x0, y0), (x1, y1) in pairwise(drawn) if x0 <= x <= x1),
                   default=None)

    rng = random.Random(7)
    for _ in range(2000):
        lines = []
        for n in range(rng.randint(2, 5)):
            xs = sorted(rng.sample(range(1, 9), rng.randint(1, 4)))
            ys = sorted(rng.sample(range(1, 9), len(xs)), reverse=True)
            lines.append({"group": {"layout": f"L{n}"},
                          "frontier": [{"tok_s_per_user": float(x),
                                        "tok_s_per_gpu": float(y),
                                        "layout": f"L{n}", "batch": 1}
                                       for x, y in zip(xs, ys, strict=True)]})
        front = envelope_front(lines)
        drawn = [(p["tok_s_per_user"], p["tok_s_per_gpu"]) for p in front][::-1]
        assert all(y1 <= y0 + 1e-12 for (_, y0), (_, y1) in pairwise(drawn)), \
            f"the band climbs: {drawn} over {lines}"
        lo, hi = drawn[0][0], drawn[-1][0]
        for n in range(41):
            x = lo + (hi - lo) * n / 40
            want = max(v for line in lines
                       if (v := reaches(line["frontier"], x)) is not None)
            assert band(front, x) == pytest.approx(want, rel=1e-9), \
                f"at {x}: {band(front, x)} for {drawn} over {lines}"


def test_a_band_vertex_says_only_what_its_line_declared():
    """A vertex that is no rung carries the line's OWN declaration — its
    group — and nothing read back off its points.

    A line with a single rung has every coordinate constant across it, so
    reading the constants off the points would stamp that rung's batch on
    a vertex that is between batches: a point that says "no batch here"
    and names one. The deployment that owns the stretch is still named,
    because that is what the group says.
    """
    from backend.inference.frontier import envelope_front
    one = {"group": {"layout": "MAX-ONLY", "mode": "dp_ep", "num_gpus": 8},
           "frontier": [{"tok_s_per_user": 300.0, "tok_s_per_gpu": 300.0,
                         "layout": "MAX-ONLY", "batch_key": "max",
                         "batch": 64}]}
    ladder = {"group": {"layout": "B", "mode": "tp_tp", "num_gpus": 8},
              "frontier": [{"tok_s_per_user": 400.0, "tok_s_per_gpu": 40.0,
                            "layout": "B", "batch_key": "b1", "batch": 1},
                           {"tok_s_per_user": 100.0, "tok_s_per_gpu": 200.0,
                            "layout": "B", "batch_key": "b8", "batch": 8}]}
    (flat,) = [p for p in envelope_front([one, ladder])
               if p.get("interpolated") and p["layout"] == "MAX-ONLY"]
    # Its group, the two axes, and the batch it is held at — not the
    # rung's own count of that batch, nor anything else the rung carries.
    assert flat == {**one["group"], "tok_s_per_user": 100.0,
                    "tok_s_per_gpu": 300.0, "interpolated": True,
                    "batch_key": "max"}


def test_a_layout_name_is_one_deployment():
    """`layout` is a coordinate, so two deployments may not share a name:
    every field of `ParallelConfig` a deployment can differ in shows in it."""
    import itertools
    from backend.inference.frontier import layout_label
    names = {}
    for tp, ffn, moe, ep, cp, dcp, dp, rep, pp, sp, scheme in itertools.product(
            (1, 2), (1, 2), (1, 2), (1, 2), (1, 2), (1, 2), (1, 2), (1, 2),
            (1, 2), (False, True), ("pcp", "ulysses")):
        if cp == 1 and scheme != "pcp":
            continue   # a scheme with no context parallel is no deployment
        cfg = ParallelConfig(tp_attention=tp, tp_dense_ffn=ffn,
                             tp_moe_expert=moe, ep_moe=ep, cp=cp, dcp=dcp,
                             dp_attention=dp, dp_replicas=rep, pp=pp,
                             sequence_parallel=sp, cp_scheme=scheme)
        name = layout_label(cfg)
        assert name not in names, (name, names.get(name), cfg)
        names[name] = cfg
    assert layout_label(ParallelConfig()) == "TP1"
    assert layout_label(ParallelConfig(tp_attention=8, tp_dense_ffn=8,
                                       tp_moe_expert=8)) == "TP8"
    assert layout_label(ParallelConfig(tp_attention=2, tp_dense_ffn=2,
                                       dp_attention=4, ep_moe=8)) == "TP2·EP8·DP4"


def test_a_line_that_draws_nothing_carries_its_refusals():
    """A layout the sweep enumerated and could not serve is not the same
    state as one nobody asked about, and on a chart they look identical: a
    missing line. So a group whose every point is absent publishes the
    refusals (`frontier.absences`), and a group that drew something does
    not carry the field at all."""
    from backend.inference.frontier import line_view
    coords = {name: 0 for name in POINT_DIMS}
    served = _cloud_point("H100-SXM", "tp_ep", 32, 4096, "max", 64, 120.0)
    cloud = [
        served,
        absent_point({**coords, "gpu_sku": "H100-SXM", "context": 4096,
                      "mode": "dp_ep", "num_gpus": 32, "layout": "EP32·DP32"},
                     "capacity", "weights exceed usable HBM"),
        absent_point({**coords, "gpu_sku": "H100-SXM", "context": 4096,
                      "mode": "dp_ep", "num_gpus": 64, "layout": "EP64·DP64"},
                     "capacity", "weights exceed usable HBM"),
    ]
    by_mode = {s["group"]["mode"]: s for s in
               frontier_view(cloud, dims=POINT_DIMS, fix={},
                             group_by=["mode"])["series"]}
    assert "absent" not in by_mode["tp_ep"]
    # One refusal, both degrees of it, named once.
    assert by_mode["dp_ep"]["absent"] == [
        {"refused": "capacity", "reason": "weights exceed usable HBM",
         "points": 2}]
    lines = {s["group"]["mode"]: s for s in
             line_view(cloud, dims=POINT_DIMS, x="num_gpus", fix={},
                       group_by=["mode"])["series"]}
    assert lines["dp_ep"]["points"] == []
    assert lines["dp_ep"]["absent"][0]["reason"] == "weights exceed usable HBM"


def test_a_line_that_stops_early_carries_its_refusals():
    """A non-empty line that still holds refused points publishes `absent`
    in both `frontier_view` and `line_view`, with the count of points each
    refusal took. Only a group with zero refusals omits the field."""
    from backend.inference.frontier import line_view
    coords = {name: 0 for name in POINT_DIMS}
    cloud = [
        _cloud_point("H100-SXM", "tp_ep", 8, 4096, "max", 64, 120.0),
        absent_point({**coords, "gpu_sku": "H100-SXM", "context": 4096,
                      "mode": "tp_ep", "num_gpus": 16, "layout": "TP16·EP16"},
                     "card", "exceeds card domain"),
        absent_point({**coords, "gpu_sku": "H100-SXM", "context": 4096,
                      "mode": "tp_ep", "num_gpus": 32, "layout": "TP32·EP32"},
                     "card", "exceeds card domain"),
        _cloud_point("H100-SXM", "dp_ep", 8, 4096, "max", 32, 90.0),
    ]
    expected_absent = [
        {"refused": "card", "reason": "exceeds card domain", "points": 2},
    ]

    by_mode = {s["group"]["mode"]: s for s in
               frontier_view(cloud, dims=POINT_DIMS, fix={},
                             group_by=["mode"])["series"]}
    assert len(by_mode["tp_ep"]["frontier"]) == 1
    assert by_mode["tp_ep"]["absent"] == expected_absent
    assert "absent" not in by_mode["dp_ep"]

    lines = {s["group"]["mode"]: s for s in
             line_view(cloud, dims=POINT_DIMS, x="num_gpus", fix={},
                       group_by=["mode"])["series"]}
    assert [p["num_gpus"] for p in lines["tp_ep"]["points"]] == [8]
    assert lines["tp_ep"]["absent"] == expected_absent
    assert "absent" not in lines["dp_ep"]


def test_a_deployment_that_serves_no_request_is_an_absent_point():
    """A layout whose weights do not fit is legal — the layout walk accepts
    it — so it is not a refused degree; it simply has no rung, and a rung is
    what a decode point is made of. It must still reach the cloud: the
    capacity verdict the card computed (`infeasibility_reason`) is published
    as an absent point rather than dropped with the empty ladder."""
    from backend.inference.point_cloud import parallel_records

    class _Plan:
        cells = ()
        contexts = (4096,)
        gpu_skus = ("H100-SXM",)
        requested_batch_key = "max"

        def coordinates(self, parallel, gpu, *, context, batch_key):
            return {name: 0 for name in POINT_DIMS} | {
                "gpu_sku": gpu, "context": context, "batch_key": batch_key,
                "layout": "EP32·DP32", "mode": "dp_ep", "num_gpus": 32}

    class _Cell:
        x = 32
        modes = ("dp_ep",)
        parallel = ParallelConfig(dp_attention=32, ep_moe=32)

    plan = _Plan()
    plan.cells = (_Cell(),)
    reason = ("weights (147.81 GiB) exceed usable HBM (72.00 GiB) on "
              "H100-SXM at this parallel config.")
    (record,) = parallel_records(plan, [{"cards": {"H100-SXM": [
        {"context": 4096, "ladder": [],
         "sol": {"max_batch_per_gpu": 0, "infeasibility_reason": reason}}]}}])
    assert record.refusal == "capacity"
    assert record.reason == reason

    # Missing producer reason must fail loud rather than inventing fallback text.
    for bad_sol in (
        {"max_batch_per_gpu": 0},
        {"max_batch_per_gpu": 0, "infeasibility_reason": None},
        {"max_batch_per_gpu": 0, "infeasibility_reason": ""},
        {"max_batch_per_gpu": 0, "infeasibility_reason": "   \t\n "},
    ):
        with pytest.raises(ValueError, match="infeasibility_reason"):
            list(parallel_records(plan, [{"cards": {"H100-SXM": [
                {"context": 4096, "ladder": [], "sol": bad_sol}]}}]))

    # Surrounding whitespace on a real reason is stripped cleanly.
    (padded,) = parallel_records(plan, [{"cards": {"H100-SXM": [
        {"context": 4096, "ladder": [],
         "sol": {"max_batch_per_gpu": 0,
                 "infeasibility_reason": f"  {reason}  "}}]}}])
    assert padded.refusal == "capacity"
    assert padded.reason == reason


def test_absences_counts_and_sorts_multiple_refusals_in_one_group():
    """Within one group, `absences` counts each distinct `(refused, reason)`
    pair (keeping identical wording under different refusal owners apart) and
    orders by descending point count, then `(refused, reason)` ascending."""
    from backend.inference.frontier import absences, line_view

    coords = {name: 0 for name in POINT_DIMS}
    base = {**coords, "gpu_sku": "H100-SXM", "mode": "tp_ep", "context": 4096}
    cloud = [
        _cloud_point("H100-SXM", "tp_ep", 4, 4096, "max", 32, 80.0),
        # 3 points: card refusal (most frequent -> first)
        absent_point({**base, "num_gpus": 16, "layout": "TP16·EP16"},
                     "card", "exceeds card domain"),
        absent_point({**base, "num_gpus": 32, "layout": "TP32·EP32"},
                     "card", "exceeds card domain"),
        absent_point({**base, "num_gpus": 64, "layout": "TP64·EP64"},
                     "card", "exceeds card domain"),
        # 2 points each: tie broken by `refused` ("capacity" < "layout")
        absent_point({**base, "num_gpus": 2, "layout": "TP2·EP2"},
                     "layout", "mode unsupported"),
        absent_point({**base, "num_gpus": 128, "layout": "TP128·EP128"},
                     "layout", "mode unsupported"),
        absent_point({**base, "num_gpus": 1, "layout": "TP1"},
                     "capacity", "weights exceed usable HBM"),
        absent_point({**base, "num_gpus": 8, "layout": "TP8·EP8"},
                     "capacity", "weights exceed usable HBM"),
        # 1 point each: tie broken by `(refused, reason)`, keeping identical
        # wording under different `refused` words distinct.
        absent_point({**base, "num_gpus": 24, "layout": "TP24·EP24"},
                     "card", "shared wording"),
        absent_point({**base, "num_gpus": 12, "layout": "TP12·EP12"},
                     "capacity", "shared wording"),
        absent_point({**base, "num_gpus": 6, "layout": "TP6·EP6"},
                     "capacity", "KV budget too small"),
    ]
    expected = [
        {"refused": "card", "reason": "exceeds card domain", "points": 3},
        {"refused": "capacity", "reason": "weights exceed usable HBM", "points": 2},
        {"refused": "layout", "reason": "mode unsupported", "points": 2},
        {"refused": "capacity", "reason": "KV budget too small", "points": 1},
        {"refused": "capacity", "reason": "shared wording", "points": 1},
        {"refused": "card", "reason": "shared wording", "points": 1},
    ]
    assert absences(cloud) == expected
    front = frontier_view(cloud, dims=POINT_DIMS, fix={}, group_by=["mode"])
    assert front["series"][0]["absent"] == expected
    line = line_view(cloud, dims=POINT_DIMS, x="num_gpus", fix={},
                     group_by=["mode"])
    assert line["series"][0]["absent"] == expected


def test_real_sweep_capacity_refusals_reach_cloud_and_views():
    """End-to-end through the real sweep producer: both weight overflow and
    KV-budget exhaustion emit producer `infeasibility_reason`s, enter
    `throughput_cloud` as `capacity` absent points verbatim, and surface on
    both empty and half-drawn series in `frontier_view` and `line_view`."""
    import dataclasses
    from backend.inference.parallel_sweep import (
        ParallelSweepPlan, cloud_view, run_layout_cell,
    )
    from tests.snapshots import snapshot_config

    cfg = snapshot_config("Qwen/Qwen3-30B-A3B")
    env = dict(
        config=cfg, gpu_sku="RTX-4090", gpu_memory_fraction=0.9,
        num_gpus=8, avg_output_tokens=256, parallel=None,
        selection_mode="theoretical_only", model_id="Qwen/Qwen3-30B-A3B",
    )
    plan = ParallelSweepPlan.of(
        mode="dp_ep", contexts=[4096, 131072], gpu_skus=["RTX-4090"],
        base_env=env,
    )
    # Three real cells span every capacity outcome without walking all eight
    # degrees: 1 GPU (weights exceed HBM at both contexts), 8 GPUs (4K fits,
    # 128K exhausts KV budget), and 16 GPUs (both contexts fit cleanly).
    sub_plan = dataclasses.replace(
        plan, cells=tuple(c for c in plan.cells if c.x in (1, 8, 16)),
    )
    raw_results = [run_layout_cell(cell) for cell in sub_plan.cells]

    # Inspect the raw producer entries directly: empty ladder coincides with
    # max_batch_per_gpu == 0 and a non-empty producer `infeasibility_reason`.
    producer_reasons = {}
    for cell, res in zip(sub_plan.cells, raw_results, strict=True):
        for ctx, entry in zip(sub_plan.contexts, res["cards"]["RTX-4090"],
                              strict=True):
            sol = entry["sol"]
            if not entry["ladder"]:
                assert sol["max_batch_per_gpu"] == 0
                reason = sol["infeasibility_reason"]
                assert reason and reason.strip() == reason
                producer_reasons[(cell.x, ctx)] = reason
            else:
                assert sol["max_batch_per_gpu"] > 0
                assert not sol.get("infeasibility_reason")

    # Producer emitted both failure modes on RTX-4090:
    # - weights exceed HBM at 1 GPU (both contexts)
    # - KV budget too small for one request at 8 GPUs at 128K (while 4K fits)
    assert set(producer_reasons) == {(1, 4096), (1, 131072), (8, 131072)}
    assert "exceed usable HBM" in producer_reasons[(1, 4096)]
    assert "KV budget" in producer_reasons[(8, 131072)]

    sweep = sub_plan.assemble(raw_results)
    # Every infeasible sweep point is in throughput_cloud as a `capacity`
    # absent point carrying the producer's exact reason.
    cloud = sweep["throughput_cloud"]
    cloud_absent = {
        (p["num_gpus"], p["context"]): p
        for p in cloud if p.get("refused") == "capacity"
    }
    assert set(cloud_absent) == set(producer_reasons)
    for key, expected_reason in producer_reasons.items():
        assert cloud_absent[key]["reason"] == expected_reason

    # `frontier_view`: empty weight-overflow line, half-drawn KV-overflow
    # line, and clean served line.
    front = cloud_view(cloud, form="frontier",
                       fix={"gpu_sku": ["RTX-4090"]},
                       group_by=["gpu_sku", "layout"])
    by_layout = {s["group"]["layout"]: s for s in front["series"]}
    assert by_layout["TP1"]["frontier"] == []
    assert by_layout["TP1"]["absent"] == [{
        "refused": "capacity",
        "reason": producer_reasons[(1, 4096)],
        "points": 2,
    }]
    assert len(by_layout["EP8·DP8"]["frontier"]) > 0
    assert by_layout["EP8·DP8"]["absent"] == [{
        "refused": "capacity",
        "reason": producer_reasons[(8, 131072)],
        "points": 1,
    }]
    assert len(by_layout["EP16·DP16"]["frontier"]) > 0
    assert "absent" not in by_layout["EP16·DP16"]

    # `line_view` (default `vs batch` grouping by gpu_sku × context at 8 GPUs):
    # 4K draws its batch rungs cleanly; 128K is empty and states its KV reason.
    vs_batch = cloud_view(
        cloud, form="line", x="batch",
        fix={"gpu_sku": ["RTX-4090"], "mode": ["dp_ep"], "num_gpus": [8]},
        group_by=["gpu_sku", "context"],
    )
    by_ctx = {s["group"]["context"]: s for s in vs_batch["series"]}
    assert len(by_ctx[4096]["points"]) > 0
    assert "absent" not in by_ctx[4096]
    assert by_ctx[131072]["points"] == []
    assert by_ctx[131072]["absent"] == [{
        "refused": "capacity",
        "reason": producer_reasons[(8, 131072)],
        "points": 1,
    }]

    # `line_view` (vs GPUs at 128K): half-drawn line carries both weight and
    # KV capacity refusals alongside its drawn higher degrees.
    vs_gpus = cloud_view(
        cloud, form="line", x="num_gpus",
        fix={"gpu_sku": ["RTX-4090"], "batch_key": ["max"], "context": [131072]},
        group_by=["gpu_sku"],
    )
    (gpu_line,) = vs_gpus["series"]
    assert [p["num_gpus"] for p in gpu_line["points"]] == [16]
    assert gpu_line["absent"] == [
        {"refused": "capacity", "reason": producer_reasons[(8, 131072)],
         "points": 1},
        {"refused": "capacity", "reason": producer_reasons[(1, 131072)],
         "points": 1},
    ]
