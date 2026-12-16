"""One canonical SOL walk record serving every public surface."""
from __future__ import annotations

import asyncio
import dataclasses

import pytest

from backend.code_trace.provider import recording
from backend.measure.cache import KeyedCache, MemoryBackend
from backend.inference.sol_data import (ServingLawPool, ServingWalkFacts,
                                        StepLawKey)
from backend.inference.framework_bindings import DEFAULT_SWEEP_FRAMEWORK
from backend.inference.sol_pool import SolPool
from backend.inference.parallel_config import ParallelConfig
from tests.snapshots import snapshot_config
from tests.sweep_parity import diff, report


MODEL = "meta-llama/Llama-3.2-3B"
PARALLEL = ParallelConfig(
    tp_attention=2, tp_dense_ffn=2, tp_moe_expert=2).to_dict()


def test_a_refused_card_merges_with_a_serving_card():
    """One bundle's refusal is the absence of that bundle's cards, not the
    whole cell's: another bundle's cards can still serve the same
    deployment."""
    from backend.api.sweep_runtime import _absentCards, _mergeBundleCards

    refused = {"cards": _absentCards(
        {"refused": "the roomiest card does not fit"}, ["B200"], 2)}
    served = {"cards": {"H100-SXM": [
        {"sol": {"max_batch_per_gpu": 8}},
        {"sol": {"max_batch_per_gpu": 6}},
    ]}}
    merged = _mergeBundleCards(refused, served)
    assert set(merged["cards"]) == {"B200", "H100-SXM"}
    assert all(entry["refused"] == "layout" for entry in merged["cards"]["B200"])
    assert merged["cards"]["H100-SXM"] == served["cards"]["H100-SXM"]


def _record_name(gallery, view, layout):
    """The producer's record name, derived through the same key owner."""
    stored = gallery._Stored(MODEL, gallery._resolve_one(MODEL)[2])
    walk_key = stored.serving_key(view)
    return StepLawKey.of_layout(walk_key, layout).record_name



@pytest.fixture(autouse=True)
def _one_computation():
    """Each test drives the worker side of a Gallery job directly — the
    fold, the read, a bundle written — so each is one recorded computation,
    as the job it stands in for is (Gallery wraps `_layout_law` in
    `code_trace.provider.run_recorded`). What it keeps is stored with the
    global code trace."""
    with recording():
        yield

@pytest.fixture
def shared(monkeypatch, tmp_path):
    """A Gallery-produced canonical walk and a one-cell Scaling request."""
    snapshot_config(MODEL)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    import backend.api.gallery_frontier as gallery
    import backend.api.sweep_runtime as scaling

    pool = SolPool(tmp_path / "sol-pool")
    monkeypatch.setattr(gallery, "sharedSolPool", pool)
    monkeypatch.setattr(scaling, "sharedSolPool", pool)
    monkeypatch.setattr(scaling, "_SWEEP", KeyedCache(
        "sweep", MemoryBackend(), single_flight=True))
    monkeypatch.setattr(scaling, "_SWEEP_STEP", KeyedCache(
        "sweep-step", MemoryBackend()))
    view = gallery.FrontierView("H100-SXM")
    cards = view.walk_cards()
    laws = gallery._layout_laws(
        (MODEL, cards, 0.9, gallery._GALLERY_PRECISION.canonical(), PARALLEL))
    stored = gallery._Stored(MODEL, gallery._resolve_one(MODEL)[2])
    assert gallery.sharedSolPool.write(
        stored.walk_identity(view),
        gallery.walkRecords(stored.serving_key(view), PARALLEL, laws),
        metadata={
            "cards": list(cards),
            "viewLayoutsByCard": {sku: [PARALLEL] for sku in cards},
            "facts": ServingWalkFacts.producer().to_json(),
            "recordSchema": gallery.walkRecordSchema,
        })

    calls = {"cells": 0}
    realPlan = scaling._PARALLEL.plan
    realSteps = scaling._PARALLEL.steps

    def oneCell(req):
        # The layout the record holds (the ladder's first cell is one GPU).
        full = realPlan(req)
        return dataclasses.replace(full, cells=tuple(
            c for c in full.cells if c.parallel.to_dict() == PARALLEL))

    def counted(cell, prices):
        calls["cells"] += 1
        yield from realSteps(cell, prices)

    monkeypatch.setattr(scaling, "_PARALLEL", dataclasses.replace(
        scaling._PARALLEL, plan=oneCell, steps=counted))
    return gallery, scaling, pool, calls


def _request(scaling, **changes):
    from backend.api._models import InferenceParallelSweepRequest

    body = {
        "model_id": MODEL,
        "gpu_sku": "",
        # Two contexts: the projection and the direct cell each price the
        # second by substitution off one walk.
        "contexts": [1024, 4096],
        "modes": ["tp_tp"],
        "gpu_skus": ["H100-SXM"],
        "avg_output_tokens": 256,
        "gpu_memory_fraction": 0.9,
        "selection_mode": "envelope",
        "framework": DEFAULT_SWEEP_FRAMEWORK,
        "sol_only": True,
    }
    return InferenceParallelSweepRequest(**{**body, **changes})


def _estimateRequest(scaling, **changes):
    from backend.api._models import BatchPoint, InferenceEstimateSweepRequest
    from backend.inference.sweep_grid import (
        GALLERY_SEQ_LENS,
        SCALING_BATCH_GRID,
    )

    body = {
        "model_id": MODEL,
        "gpu_sku": "H100-SXM",
        "parallel": PARALLEL,
        "seq_lens": list(GALLERY_SEQ_LENS),
        "batch_grid": [BatchPoint(**point) for point in SCALING_BATCH_GRID],
        "avg_output_tokens": 256,
        "framework": DEFAULT_SWEEP_FRAMEWORK,
        "gpu_memory_fraction": 0.9,
        "selection_mode": "envelope",
        "sol_only": True,
    }
    return InferenceEstimateSweepRequest(**{**body, **changes})


SERVED_SEQ_LENS = [1024, 4096, 16384]


def assertProjection(got, want, path="point"):
    """Every field the projection serves matches the complete estimate."""
    if isinstance(got, dict):
        assert set(got) == set(want), (
            f"{path}: projection fields {sorted(got)} != estimate fields "
            f"{sorted(want)}")
        for name in got:
            assertProjection(got[name], want[name], f"{path}.{name}")
        return
    if isinstance(got, (int, float)) and not isinstance(got, bool):
        assert got == pytest.approx(want, rel=1e-12, abs=0), path
    else:
        assert got == want


def assertProjectionPoint(got, want):
    assertProjection(got, want)


def test_scaling_projects_the_gallery_record_without_a_cell(shared, monkeypatch):
    _gallery, scaling, pool, calls = shared
    req = _request(scaling)

    reused = asyncio.run(scaling.compute_parallel_sweep_cached(req))
    assert calls["cells"] == 0
    assert pool.recordIds(
        scaling.sweep_theory_identity("parallel", req).key) is None

    monkeypatch.setattr(scaling, "_SWEEP", KeyedCache(
        "sweep", MemoryBackend(), single_flight=True))
    monkeypatch.setattr(scaling, "sharedSolPool", SolPool(
        pool.root.parent / "empty-pool"))
    direct = asyncio.run(scaling.compute_parallel_sweep_cached(req))
    assert calls["cells"] == 1
    assert scaling.sharedSolPool.recordIds(
        scaling.sweep_theory_identity("parallel", req).key) is None
    differences = diff(reused, direct)
    assert not differences, report(differences, limit=80)


def test_a_point_outside_the_producer_anchor_runs_its_own_cell(shared):
    _gallery, scaling, _pool, _calls = shared
    req = _request(scaling, avg_output_tokens=128)
    assert scaling._sharedWalkResults(
        scaling._PARALLEL, scaling._PARALLEL.plan(req)) == {}


def test_a_context_off_the_routine_grid_is_refused_at_the_request(shared):
    """The sweep's contexts are the routine grid's: bounded work, and every
    one a canonical record carries, so none forces a walk."""
    from pydantic import ValidationError

    _gallery, scaling, _pool, _calls = shared
    with pytest.raises(ValidationError, match="routine grid"):
        _request(scaling, contexts=[4096, 6144])


@pytest.mark.regression
def test_the_canonical_bundle_holds_every_scaling_layout(shared):
    """Scaling's ladder does not become direct cells beside the Gallery pool."""
    _gallery, scaling, _pool, _calls = shared
    assert asyncio.run(_gallery.keepSharedWalk(MODEL, "H100-SXM"))
    req = _request(scaling, contexts=[1024], gpu_skus=["H100-SXM"])
    plan = scaling._PARALLEL.plan(req)
    assert len(plan.cells) >= 1
    assert set(scaling._sharedWalkResults(
        scaling._PARALLEL, plan)) == set(range(len(plan.cells)))


def test_a_decode_batch_outside_the_public_grid_is_substituted(shared):
    from backend.api._models import BatchPoint

    _gallery, scaling, _pool, _calls = shared
    req = _estimateRequest(
        scaling, seq_lens=[4096],
        batch_grid=[BatchPoint(key="b3", prefill_batch_size=1,
                               decode_batch_size=3)])
    assert set(scaling._sharedWalkResults(
        scaling._ESTIMATE, scaling._estimate_plan(req))) == {0}


def test_nondefault_floors_are_substituted(shared):
    """Floors are law inputs, substituted by the one request owner."""
    _gallery, scaling, _pool, _calls = shared
    estimate = _estimateRequest(scaling, comm_latency_us=3.0)
    assert set(scaling._sharedWalkResults(
        scaling._ESTIMATE, scaling._estimate_plan(estimate))) == {0}
    parallel = scaling._parallel_plan(_request(scaling, launch_floor_us=2.0))
    # The record's layout, wherever the ladder puts it (one GPU comes first).
    held = {i for i, c in enumerate(parallel.cells)
            if c.parallel.to_dict() == PARALLEL}
    assert len(held) == 1
    assert set(scaling._sharedWalkResults(scaling._PARALLEL, parallel)) == held


def test_a_paired_prefill_batch_is_substituted(shared):
    """Prefill batching is a law input, not a second walk."""
    from backend.api._models import BatchPoint

    _gallery, scaling, _pool, _calls = shared
    req = _estimateRequest(
        scaling,
        batch_grid=[BatchPoint(key="paired", prefill_batch_size=16,
                               decode_batch_size=16)])
    assert set(scaling._sharedWalkResults(
        scaling._ESTIMATE, scaling._estimate_plan(req))) == {0}


def test_context_batch_projects_the_law_without_a_cell(shared, monkeypatch):
    _gallery, scaling, _pool, calls = shared
    calls["estimateCells"] = 0
    realSteps = scaling._ESTIMATE.steps

    def counted(cell, prices):
        calls["estimateCells"] += 1
        yield from realSteps(cell, prices)

    monkeypatch.setattr(scaling, "_ESTIMATE", dataclasses.replace(
        scaling._ESTIMATE, steps=counted))
    originalPool = scaling.sharedSolPool
    for req in (_estimateRequest(scaling),
                _estimateRequest(scaling, comm_latency_us=3.0)):
        before = calls["estimateCells"]
        reused = asyncio.run(scaling.compute_estimate_sweep_cached(req))
        assert calls["estimateCells"] == before

        monkeypatch.setattr(scaling, "_SWEEP", KeyedCache(
            "sweep", MemoryBackend(), single_flight=True))
        monkeypatch.setattr(scaling, "_SWEEP_STEP", KeyedCache(
            "sweep-step", MemoryBackend()))
        monkeypatch.setattr(scaling, "sharedSolPool", SolPool(
            originalPool.root.parent / "empty-estimate-pool"))
        direct = asyncio.run(scaling.compute_estimate_sweep_cached(req))
        monkeypatch.setattr(scaling, "sharedSolPool", originalPool)
        assert calls["estimateCells"] == before + 1
        for key, points in reused["results_by_batch"].items():
            for got, want in zip(points, direct["results_by_batch"][key],
                                 strict=True):
                assertProjectionPoint(got, want)
    assert calls["estimateCells"] == 2


def test_compare_rows_read_the_same_context_batch_projection(shared):
    _gallery, scaling, _pool, _calls = shared
    requests = [_estimateRequest(scaling, gpu_sku=gpu)
                for gpu in ("H100-SXM", "H200")]
    projections = [scaling._sharedWalkResults(
        scaling._ESTIMATE, scaling._estimate_plan(req)) for req in requests]
    assert all(set(projection) == {0} for projection in projections)


def test_gallery_and_scaling_name_the_same_producer_anchor(shared):
    from backend.api.estimate_env import resolve_estimate_environment
    from backend.inference.sol_data import ServingWalkFacts

    gallery, _scaling, _pool, _calls = shared
    req = gallery._layout_request(
        MODEL, "H100-SXM", 0.9, gallery._GALLERY_PRECISION.canonical(), PARALLEL)
    assert (ServingWalkFacts.from_environment(resolve_estimate_environment(req))
            == ServingWalkFacts.producer())


def test_gallery_and_scaling_compile_the_same_law_graph_once(
        shared, monkeypatch):
    """A page subset and a Scaling ladder read one compiled law graph."""
    import backend.inference.sol_law as law

    gallery, scaling, _pool, _calls = shared
    view = gallery.FrontierView("H100-SXM")
    stored = gallery._Stored(MODEL, gallery._resolve_one(MODEL)[2])
    walk = stored.shared_walk(view)
    assert walk is not None
    # The compiler the arithmetic mode selects (`_compiledLaw`): both the
    # prefill's evaluation and the decode's floor terms are built with it.
    compiled = law._compiledLaw
    compiled.cache_clear()
    # The decode step is read off its floor terms (`_FloorTerms`), whose
    # program is compiled once per law like the prefill's graph.
    law._floorTerms.cache_clear()
    # Projections are cached too (`SERVING_PROJECTION`): a cold one per test,
    # so what this one compiles is its own.
    import backend.inference.serving_projection as projection
    projection.SERVING_PROJECTION.clear()
    before = compiled.cache_info().misses
    gallery._restamp(MODEL, walk, "H100-SXM", view)
    # Prefill and decode of each of the layout's two walks — plain decode's
    # and the speculating one's — a graph the two share compiled once.
    compiledByGallery = compiled.cache_info().misses - before
    assert 2 <= compiledByGallery <= 4
    restamped = gallery._restamp(MODEL, walk, "H100-SXM", view)
    assert "_laws" not in restamped
    assert "_law" not in restamped["_theory"][0]

    req = _estimateRequest(scaling, gpu_sku="H100-SXM")
    assert set(scaling._sharedWalkResults(
        scaling._ESTIMATE, scaling._estimate_plan(req))) == {0}
    # Scaling compiles nothing of its own.
    assert compiled.cache_info().misses - before == compiledByGallery

    monkeypatch.setattr(
        law.LawGraph, "evaluate",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError(
            "a serving entry re-evaluated its law")))
    assert gallery._at_view(restamped["_theory"][0], view) is not None

    nondefault = gallery.FrontierView("H100-SXM", gpu_memory_fraction=.8)
    gallery._restamp(MODEL, walk, "H100-SXM", nondefault)
    assert compiled.cache_info().misses - before == compiledByGallery


def test_gallery_and_scaling_reuse_the_same_projected_rows(
        shared, monkeypatch):
    """The public surfaces' differing slices read one projected envelope."""
    import backend.inference.serving_projection as projection

    gallery, scaling, _pool, _calls = shared
    view = gallery.FrontierView("H100-SXM")
    stored = gallery._Stored(MODEL, gallery._resolve_one(MODEL)[2])
    walk = stored.shared_walk(view)
    assert walk is not None
    req = _request(
        scaling, contexts=list(projection.GALLERY_SEQ_LENS),
        gpu_skus=["H100-SXM"])
    projection.SERVING_PROJECTION.clear()
    calls = []
    realRows = projection.servingLawPoints

    def counted(*args, **kwargs):
        calls.append((tuple(kwargs["contexts"]),
                      tuple(kwargs["decodeBatches"])))
        return realRows(*args, **kwargs)

    monkeypatch.setattr(projection, "servingLawPoints", counted)
    galleryEntry = gallery._restamp(MODEL, walk, "H100-SXM", view)
    # The Gallery projects plain decode and each K of the verify alone, all
    # over the one public envelope.
    assert len(calls) == 1 + len(gallery.SPEC_DRAFT_TOKENS)
    galleryCalls = len(calls)
    sweepCells = scaling._sharedWalkResults(
        scaling._PARALLEL, scaling._parallel_plan(req))

    # Scaling's plain sweep reads the Gallery's projection: no call of its own.
    assert len(calls) == galleryCalls
    assert len(sweepCells) == 1
    for contexts, batches in calls:
        assert contexts == tuple(projection.GALLERY_SEQ_LENS)
        assert batches == tuple(
            point["decode_batch_size"]
            for point in projection.FRONTIER_BATCH_GRID)
    assert not galleryEntry.get("error")
    assert next(iter(sweepCells.values()))


def test_a_fresh_walk_carries_the_digests_the_pool_wrote(shared):
    """The first Gallery build and a later pool reader name one projection."""
    gallery, _scaling, pool, _calls = shared
    view = gallery.FrontierView("H100-SXM")
    stored = gallery._Stored(MODEL, gallery._resolve_one(MODEL)[2])
    walk = stored.shared_walk(view)
    assert walk is not None
    for item in walk["layouts"]:
        item.pop("recordDigest", None)

    assert stored.keep_walk(view, walk)
    walk_key = stored.serving_key(view)
    for item in walk["layouts"]:
        name = gallery.StepLawKey.of_layout(walk_key, item["parallel"]).record_name
        assert item["recordDigest"] == pool.record_digest(
            walk_key.identity.key, name)


def test_an_unserved_public_context_is_read_from_its_step_law(shared):
    """A serving projection owns an unserved point's status, not its time."""
    from backend.inference.sweep_grid import GALLERY_SEQ_LENS, SCALING_BATCH_GRID

    _gallery, scaling, _pool, _calls = shared
    req = _estimateRequest(scaling, seq_lens=list(GALLERY_SEQ_LENS))
    reused = scaling._sharedWalkResults(
        scaling._ESTIMATE, scaling._estimate_plan(req))
    assert set(reused) == {0}
    rows = list(reused[0])
    assert len(rows) == len(GALLERY_SEQ_LENS)
    assert all(len(row) == len(SCALING_BATCH_GRID) for row in rows)
    assert [row[0]["sol"]["beyond_max_context"] for row in rows] == [
        context >= 262144 for context in GALLERY_SEQ_LENS]


def test_an_infeasible_rtx_context_has_no_step_on_either_path(
        monkeypatch, tmp_path):
    """RTX-4090 TP2 at 1M context: no B=1 fallback, on either estimate path."""
    from backend.api._models import BatchPoint, InferenceEstimateSweepRequest

    snapshot_config(MODEL)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    import backend.api.gallery_frontier as gallery
    import backend.api.sweep_runtime as scaling

    gpu = "RTX-4090"
    pool = SolPool(tmp_path / "producer-pool")
    monkeypatch.setattr(gallery, "sharedSolPool", pool)
    monkeypatch.setattr(scaling, "sharedSolPool", pool)
    monkeypatch.setattr(scaling, "_SWEEP", KeyedCache(
        "sweep", MemoryBackend(), single_flight=True))
    monkeypatch.setattr(scaling, "_SWEEP_STEP", KeyedCache(
        "sweep-step", MemoryBackend()))
    view = gallery.FrontierView(gpu)
    cards = view.walk_cards()
    law = gallery._layout_law(
        (MODEL, cards, 0.9, gallery._GALLERY_PRECISION.canonical(), PARALLEL))
    stored = gallery._Stored(MODEL, gallery._resolve_one(MODEL)[2])
    record_name = _record_name(gallery, view, PARALLEL)
    assert pool.write(
        stored.walk_identity(view),
        [(record_name, {"parallel": PARALLEL, "walk": law})],
        metadata={
            "cards": list(cards),
            "viewLayoutsByCard": {sku: [PARALLEL] for sku in cards},
            "facts": ServingWalkFacts.producer().to_json(),
            "recordSchema": gallery.walkRecordSchema,
        })

    for floor_change in ({}, {"comm_latency_us": 3.0}):
        req = InferenceEstimateSweepRequest(
            model_id=MODEL, gpu_sku=gpu, parallel=PARALLEL,
            seq_lens=[1048576],
            batch_grid=[
                BatchPoint(key="b1", prefill_batch_size=1,
                           decode_batch_size=1),
                BatchPoint(key="max", prefill_batch_size=1,
                           decode_batch_size=None),
                ],
                avg_output_tokens=256, gpu_memory_fraction=0.9,
                selection_mode="envelope", sol_only=True,
                framework=DEFAULT_SWEEP_FRAMEWORK, **floor_change)
        reused = scaling._sharedWalkResults(
            scaling._ESTIMATE, scaling._estimate_plan(req))
        assert set(reused) == {0}
        fast = [point["sol"] for row in reused[0] for point in row]

        monkeypatch.setattr(scaling, "sharedSolPool", SolPool(
            pool.root.parent / "empty-pool"))
        monkeypatch.setattr(scaling, "_SWEEP", KeyedCache(
            "sweep", MemoryBackend(), single_flight=True))
        monkeypatch.setattr(scaling, "_SWEEP_STEP", KeyedCache(
            "sweep-step", MemoryBackend()))
        direct_response = asyncio.run(
            scaling.compute_estimate_sweep_cached(req))
        monkeypatch.setattr(scaling, "sharedSolPool", pool)
        direct = [point for points
                  in direct_response["results_by_batch"].values()
                  for point in points]

        assert len(fast) == len(direct) == 2
        for got, want in zip(fast, direct, strict=True):
            assertProjectionPoint(got, want)
            assert got["max_decode_batch_per_gpu"] == 0
            reason = want["infeasibility_reason"]
            assert reason
            assert got["beyond_max_context"] is True
            for phase in got["phases"].values():
                assert phase["batch"] is None
                assert "t_sol_s" not in phase
                assert phase["time_unpublished_reason"] == reason


def test_the_producer_bundle_covers_every_parallelism_cell(shared):
    from backend.inference.parallel_sweep import ALL_MODES, config_for_degree
    from backend.inference.sweep_grid import SCALING_DEGREES

    gallery, scaling, _pool, _calls = shared
    resolved = gallery._resolve_one(MODEL)[1]
    view = gallery.FrontierView("H100-SXM")
    produced = {_record_name(gallery, view, layout) for layout in
                gallery._walk_plan(resolved, view)["layouts"]}
    req = _request(scaling, gpu_skus=None)
    plan = scaling._parallel_plan(req)
    assert plan.cells
    assert {_record_name(gallery, view, cell.parallel)
            for cell in plan.cells} <= produced
    assert {_record_name(gallery, view, config_for_degree(mode, degree))
            for mode in ALL_MODES
            for degree in SCALING_DEGREES} <= produced


def test_a_gallery_request_does_not_pay_for_scaling_tail_rungs(shared):
    """A cold Gallery request walks the layouts the page draws; the ladder's
    rungs past the frontier are the warm's to keep.

    One plan answers both (`_walk_plan`): `drawLayouts` is what a request
    pays for and a view draws, `layouts` is what the environment's bundle
    holds. The sets used to be two plans a caller chose between with a
    flag, and the narrower one, written first, stood."""
    gallery, _scaling, _pool, _calls = shared
    resolved = gallery._resolve_one(MODEL)[1]
    view = gallery.FrontierView("H100-SXM")
    plan = gallery._walk_plan(resolved, view)
    assert all(gallery.ParallelConfig.from_dict(layout).cluster_size <= 64
               for layout in plan["drawLayouts"])
    drawn_ids = {_record_name(gallery, view, layout)
                 for layout in plan["drawLayouts"]}
    held_ids = {_record_name(gallery, view, layout)
                for layout in plan["layouts"]}
    assert drawn_ids < held_ids


def test_a_card_of_another_environment_reads_its_own_bundle(shared, monkeypatch):
    """A Hopper bundle — even one whose manifest claims B200 among its cards
    — is not B200's to read: B200 (compute capability 10.0) is another card
    environment, whose rows differ, and it names its own environment's
    bundle. With none
    kept for it the cell runs rather than pricing B200 off Hopper rows; a
    series of Hopper cards alone still projects."""
    gallery, scaling, pool, _calls = shared
    claims = SolPool(pool.root.parent / "claims-b200")
    monkeypatch.setattr(gallery, "sharedSolPool", claims)
    monkeypatch.setattr(scaling, "sharedSolPool", claims)
    stored = gallery._Stored(MODEL, gallery._resolve_one(MODEL)[2])
    hopper = gallery.FrontierView("H100-SXM")
    # The layout's every record: plain decode's walk, the speculating walk
    # and its measure tables (`walkRecords`).
    records = list(pool.records(stored.walk_identity(hopper).key))
    cards = [*hopper.walk_cards(), "B200"]
    assert claims.write(
        stored.walk_identity(hopper),
        records,
        metadata={
            "cards": list(cards),
            "viewLayoutsByCard": {sku: [PARALLEL] for sku in cards},
            "facts": ServingWalkFacts.producer().to_json(),
            "recordSchema": gallery.walkRecordSchema,
        })
    same = _request(scaling, gpu_skus=["H100-SXM", "H200"])
    assert set(scaling._sharedWalkResults(
        scaling._PARALLEL, scaling._PARALLEL.plan(same))) == {0}
    mixed = _request(scaling, gpu_skus=["H100-SXM", "B200"])
    assert scaling._sharedWalkResults(
        scaling._PARALLEL, scaling._PARALLEL.plan(mixed)) == {}
    blackwell = _estimateRequest(scaling, gpu_sku="B200")
    assert scaling._sharedWalkResults(
        scaling._ESTIMATE, scaling._estimate_plan(blackwell)) == {}
    # The Gallery reads B200's own environment's bundle, not this one.
    assert stored.shared_walk(gallery.FrontierView("B200")) is None
    assert stored.shared_walk(hopper) is not None


@pytest.mark.regression  # walks a model's Gallery layouts on two cards, twice
def test_cards_walked_together_keep_what_each_walked_alone_keeps(
        monkeypatch, tmp_path):
    """Oracle: a model's card bundles kept in one pass
    (`keepSharedWalks`: each layout one job for every bundle, the serving
    build read across the cards whose decisions agree) hold, record for
    record, what each card's bundle kept alone (`keepSharedWalks` per card)
    holds — the same names and the same values. Every job starts cold, as a
    warm worker's does (`offload.clear_offline_worker_caches`), so the
    bundles kept alone share nothing; and the pass that keeps them together does
    build fewer serving layers — Llama-3.2-3B's decisions agree on H100 and
    B200 — or it would test no reuse at all."""
    import json

    import backend.api.gallery_frontier as gallery
    from backend.api import offload
    from backend.inference import step_eval
    from backend.inference.card import Card

    snapshot_config(MODEL)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    cards = ["H100-SXM", "B200"]
    job = gallery._layoutLawsOnCards

    def cold_job(item):
        offload.clear_offline_worker_caches()
        return job(item)

    monkeypatch.setattr(gallery, "_layoutLawsOnCards", cold_job)
    built = []
    build = step_eval.build_serving_layers
    monkeypatch.setattr(step_eval, "build_serving_layers",
                        lambda *a, **k: built.append(1) or build(*a, **k))

    def kept(pool, together):
        monkeypatch.setattr(gallery, "sharedSolPool", pool)
        built.clear()
        if together:
            assert asyncio.run(gallery.keepSharedWalks(
                MODEL, cards)) == len(cards)
        else:
            for card in cards:
                assert asyncio.run(gallery.keepSharedWalks(
                    MODEL, [card])) == 1
        out = {}
        stored = gallery._Stored(MODEL, gallery._resolve_one(MODEL)[2])
        for card in cards:
            key = stored.serving_key(gallery.FrontierView(card)).identity.key
            for name in pool.recordIds(key):
                out[(Card.of(card).environment.key(), name)] = json.dumps(
                    pool.record(key, name), sort_keys=True, default=str)
        return out, len(built)

    alone, built_alone = kept(ServingLawPool(SolPool(tmp_path / "alone")),
                              together=False)
    together, built_together = kept(ServingLawPool(SolPool(
        tmp_path / "together")),
                                    together=True)
    assert alone and set(together) == set(alone)
    assert [name for name in alone if together[name] != alone[name]] == []
    assert 0 < built_together < built_alone, (built_together, built_alone)


def test_a_gallery_view_reads_a_bundle_kept_with_the_scaling_ladder(
        monkeypatch, tmp_path):
    """A bundle kept with the Scaling ladder's layouts beside the Gallery's
    (`keepSharedWalks`: one bundle holds what every reader of its
    environment asks for) is read by a Gallery view as its own frontier: the
    layouts the Gallery draws (`viewLayoutsByCard`, not the ladder's), each
    found, and priced (`_restamp`)."""
    import backend.api.gallery_frontier as gallery

    snapshot_config(MODEL)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.setattr(gallery, "sharedSolPool", SolPool(tmp_path / "pool"))
    assert asyncio.run(gallery.keepSharedWalks(MODEL, ["H100-SXM"])) == 1
    view = gallery.FrontierView("H100-SXM")
    stored = gallery._Stored(MODEL, gallery._resolve_one(MODEL)[2])
    walk = stored.shared_walk(view)
    assert walk is not None
    plan = gallery._walk_plan(gallery._resolve_one(MODEL)[1], view)
    assert (walk["viewLayoutsByCard"]["H100-SXM"]
            == plan["viewLayoutsByCard"]["H100-SXM"])
    entry = gallery._restamp(MODEL, walk, "H100-SXM", view)
    assert entry["layouts"]


@pytest.mark.regression  # a model's Gallery layouts on two cards, twice
def test_a_layouts_content_is_one_whichever_card_walks_it(monkeypatch,
                                                           tmp_path):
    """Oracle (docs R6): a layout's laws are kept once, under what they are a
    function of (`sol_data.contentDigest`), and each environment's bundle
    links to them. Kept with the cards in opposite orders — each job cold,
    as a warm worker's — every bundle's record links the same content bundle
    and reads the same bytes; and cards that answer the walk's recorded
    decisions alike link one content bundle between them though their
    environments differ (Llama-3.2-3B on B200 and B300: H100 would not, its
    attention provider is FlashAttention 3, gated at [9.0, 10.0)), so the
    second card walked nothing — counted, since each card walking its own
    would keep the same bytes."""
    import backend.api.gallery_frontier as gallery
    from backend.api import offload

    snapshot_config(MODEL)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    job = gallery._layoutLawsOnCards

    def cold_job(item):
        offload.clear_offline_worker_caches()
        return job(item)

    monkeypatch.setattr(gallery, "_layoutLawsOnCards", cold_job)
    walked = []
    walk = gallery._layout_laws
    monkeypatch.setattr(gallery, "_layout_laws",
                        lambda item: walked.append(item) or walk(item))
    stored = gallery._Stored(MODEL, gallery._resolve_one(MODEL)[2])

    def kept(pool, order):
        monkeypatch.setattr(gallery, "sharedSolPool", pool)
        walked.clear()
        assert asyncio.run(gallery.keepSharedWalks(
            MODEL, order)) == len(order)
        # The second card reads the first's walk (`_layoutLawsOff`): one
        # walk per layout, not one per environment. Equal content alone would
        # not show it — each card walking its own keeps the same bytes.
        layouts = {str(item[4]) for item in walked}
        assert len(walked) == len(layouts), (len(walked), len(layouts))
        out = {}
        for card in order:
            key = stored.serving_key(gallery.FrontierView(card)).identity.key
            for name in pool.recordIds(key):
                out[(card, name)] = (pool.content_key(key, name),
                                     pool.record_digest(key, name))
        return out

    forward = kept(ServingLawPool(SolPool(tmp_path / "forward")),
                   ["B200", "B300"])
    backward = kept(ServingLawPool(SolPool(tmp_path / "backward")),
                    ["B300", "B200"])
    assert forward and forward == backward
    shared = [name for (card, name), (content, _digest) in forward.items()
              if card == "B200" and content is not None
              and forward.get(("B300", name), (None,))[0] == content]
    assert shared, "no layout's content is shared between the cards"



@pytest.mark.regression  # a model's Gallery layouts walked on one card
def test_the_request_path_reads_another_cards_kept_walk(monkeypatch,
                                                        tmp_path):
    """The Gallery's request path walks with the warm's producer
    (`_layoutLawsOnCards`): a view whose environment has no bundle reads the
    walk a sibling bundle kept where its card answers every recorded decision
    alike — Llama-3.2-3B on B200 off B300's — and walks nothing; a view at
    another HBM fraction reads no kept bundle (they are the producer
    fraction's) and walks."""
    import backend.api.gallery_frontier as gallery

    snapshot_config(MODEL)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.setattr(gallery, "sharedSolPool",
                        ServingLawPool(SolPool(tmp_path / "pool")))
    assert asyncio.run(gallery.keepSharedWalks(MODEL, ["B300"])) == 1
    walked = []
    walk = gallery._layout_laws
    monkeypatch.setattr(gallery, "_layout_laws",
                        lambda item: walked.append(item) or walk(item))

    def frontier(view):
        walked.clear()
        # What the read hands a view it cannot draw (`_frontier_read`).
        got = {"walk": gallery._walk_plan(gallery._resolve_one(MODEL)[1],
                                          view)}
        entry = asyncio.run(gallery._compute_frontier(
            MODEL, view, (gallery.NO_MEASUREMENTS, "none"), got))
        assert not entry.get("error"), entry
        return len(walked)

    assert frontier(gallery.FrontierView("B200")) == 0
    assert frontier(gallery.FrontierView("B200",
                                         gpu_memory_fraction=0.8)) > 0


@pytest.mark.regression  # two producers of one entry, one model, one card
def test_the_warm_and_a_cold_request_build_one_entry(monkeypatch, tmp_path):
    """Oracle: the entry a warm produces for a card equals the entry a cold
    request produces for it — the layouts it lists and each context's
    frontier points.

    The two producers walk different sets: the warm walks the environment's
    whole bundle (the Scaling ladder's rungs past the Gallery's 64-GPU
    frontier included) and a request walks what the page draws. Only the
    DRAWN set may reach the entry (`_restamp` reads `viewLayoutsByCard`);
    with both read off the walked set, the warm's entry carried the ladder's
    rungs and a request's did not, under one entry key. The repo's other
    fixtures stub every layout source to one layout, so they cannot tell the
    two sets apart.
    """
    import backend.api.gallery_frontier as gallery

    snapshot_config(MODEL)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    view = gallery.FrontierView("H100-SXM")
    resolved = gallery._resolve_one(MODEL)[1]
    plan = gallery._walk_plan(resolved, view)
    assert len(plan["layouts"]) > len(plan["drawLayouts"]), (
        "the bundle must hold more than the page draws for this to test "
        "anything")

    def entry_of(layouts):
        monkeypatch.setattr(gallery, "sharedSolPool",
                            ServingLawPool(SolPool(tmp_path / str(len(layouts)))))
        base = (MODEL, list(plan["cards"]), float(view.gpu_memory_fraction),
                gallery._GALLERY_PRECISION.canonical())
        with recording():
            results = [gallery._layout_laws((*base, p)) for p in layouts]
            return gallery._finish_frontier(MODEL, view, plan, results,
                                            layouts)

    warmed = entry_of(plan["layouts"])          # the warm's set
    asked = entry_of(plan["drawLayouts"])       # a cold request's set
    assert ([row["parallel"] for row in warmed["layouts"]]
            == [row["parallel"] for row in asked["layouts"]])
    assert warmed["frontier"] == asked["frontier"]
