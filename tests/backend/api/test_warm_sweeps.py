"""Warm/serve parity — the death-gate for the sweep warm job.

Two independent axes are pinned:

1. **Key parity against the frontend's literal body.** `warm_sweeps` must write
   the SAME cache key a first visitor's Scaling-panel POST produces. The panel
   body is hardcoded here from `web/src/pages/ScalingPanel.tsx` (fetch body) +
   `web/src/pages/Inference.tsx` (seeded state defaults); if warm's request
   builder or the panel body drift on any keyed field, the keys diverge and this
   test fails — which is exactly the production-miss the reviewers caught.

2. **Hit, not recompute.** After warming, serving the same request returns the
   warmed value without recomputing.

Offline: the spec fingerprint resolves from a snapshot, the expensive sweep is
stubbed to a marker, Supabase is off, and the cache is a fresh in-memory tier.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
import tomllib

import pytest
import yaml

from backend.measure.cache import KeyedCache, MemoryBackend
from backend.inference.sol_pool import SolPool
from tests.snapshots import snapshot_config

MODEL = "Qwen/Qwen3-30B-A3B"  # MoE → EP modes produce real series; bf16 weights


def test_cache_budget_defaults_and_deployment_overrides_agree():
    """The code default and both deployment spellings say the same 4 GiB
    budget, so a local warm and a deployed warm evict on the same rule."""
    import backend.api.gallery_overview as gallery_overview
    import backend.sweep_cache_artifact as sweep_cache_artifact

    assert gallery_overview._GALLERY_DISK_BYTES == 4 << 30
    assert sweep_cache_artifact.sweep_disk_bytes() == 4 << 30

    root = Path(__file__).resolve().parents[3]
    fly = tomllib.loads((root / "fly.toml").read_text())["env"]
    compose = yaml.safe_load(
        (root / "deploy/self-hosted/docker-compose.yml").read_text()
    )["services"]["app"]["environment"]
    assert fly["HA_GALLERY_CACHE_BYTES"] == "4GiB"
    assert fly["HA_SWEEP_CACHE_BYTES"] == "4GiB"
    assert compose["HA_GALLERY_CACHE_BYTES"] == "4GiB"
    assert compose["HA_SWEEP_CACHE_BYTES"] == "4GiB"


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """Offline + isolated: real spec fingerprint from the snapshot, a fresh
    in-memory sweep cache, Supabase off, a deterministic weight-bytes seed, and
    a stubbed (fast, counted) compute."""
    snapshot_config(MODEL)  # skips when the snapshot is not checked out
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)

    import backend.api.routes.inference as inf
    import backend.api.sweep_runtime as sweep_rt
    import backend.api.warm as warm

    async def fakeSharedWalks(_models, _gpus):
        return 0

    monkeypatch.setattr(warm, "ensureSharedWalks", fakeSharedWalks)

    # Real key path, no network: fingerprint resolves from the snapshot config.
    # The key builder (`sweep_runtime.resolved_spec_for`) reads its own import.
    monkeypatch.setattr(sweep_rt, "fetch_config",
                        lambda m, overlay_dir=None: snapshot_config(MODEL))

    # Isolate the cache from ~/.cache / Supabase. Compute lives in
    # sweep_runtime (shared with the route), so the patch lands there.
    cache = KeyedCache("sweep", MemoryBackend(), single_flight=True)
    monkeypatch.setattr(sweep_rt, "_SWEEP", cache)
    monkeypatch.setattr(inf, "_SWEEP", cache)
    monkeypatch.setattr(sweep_rt, "sharedSolPool", SolPool(tmp_path / "sol-pool"))

    calls = {"n": 0}

    class _FakeParallelPlan:
        """A sweep with no cells whose answer is a marker; counts plans."""
        cells = ()

        @classmethod
        def of(cls, *, modes, contexts, batch, gpu_skus, base_env,
               ep_load_factor=1.0):
            calls["n"] += 1
            plan = cls()
            plan.modes, plan.contexts = list(modes), list(contexts)
            return plan

        def measurement(self):
            return {"selection_mode": "theoretical_only"}

        def assemble(self, results):
            return {"results": ["marker"], "modes": self.modes,
                    "contexts": self.contexts}

    monkeypatch.setattr(sweep_rt, "ParallelSweepPlan", _FakeParallelPlan)

    class _FakeCapacityPlan:
        @classmethod
        def of(cls, *, seq_lens, batch_grid=None, **_kw):
            calls["sweep"] = calls.get("sweep", 0) + 1
            plan = cls()
            plan.seq_lens, plan.gridded = list(seq_lens), bool(batch_grid)
            return plan

        def measurement(self):
            return {"selection_mode": "theoretical_only"}

        def cells(self):
            return []

        def shape(self, results):
            if self.gridded:
                return {"max": [{"marker": "batch"} for _ in self.seq_lens]}
            return [{"marker": "kv"} for _ in self.seq_lens]

        def throughput_cloud(self, results):
            return []

    monkeypatch.setattr(sweep_rt, "CapacitySweepPlan", _FakeCapacityPlan)
    monkeypatch.setattr(sweep_rt, "resolve_estimate_environment", lambda req: {"env": "stub"})
    return inf, warm, calls


def _frontend_first_visitor_body(model_id: str) -> dict:
    """The literal SOL POST body the Scaling panel sends on first load — mirrored
    from web/src/pages/ScalingPanel.tsx (fetch body) + Inference.tsx (seeded
    defaults: frac 0.9, selection 'envelope', and Plan's output length
    `outTok` = 256, the routine grid's; precision as shipped, which the panel sends as no
    `precision` at all). The framework is the panel's empty-framework fallback:
    the post-fusion `best_fusion` graph mode. Its contexts are the shared grid (`GALLERY_SEQ_LENS`),
    whichever context its dropdown shows. The panel sends neither gpu_skus nor
    the ignored gpu_sku: the server's curated card series is part of the
    answer."""
    return {
        "model_id": model_id,
        "contexts": [1024, 4096, 16384, 131072, 262144, 1048576],
        "modes": ["dp_ep", "cp_ep", "tp_ep", "tp_tp"],
        "gpu_memory_fraction": 0.9,
        "avg_output_tokens": 256,
        "selection_mode": "envelope",
        "framework": "best_fusion",
        "sol_only": True,
    }


def test_warm_request_matches_frontend_first_visitor_key(isolated):
    """Anti-drift anchor: warm's request key == the frontend first-visitor key."""
    inf, warm, _ = isolated
    from backend.api._models import InferenceParallelSweepRequest

    warm_req = warm.default_scaling_sweep_request(MODEL)
    frontend_req = InferenceParallelSweepRequest(
        **_frontend_first_visitor_body(MODEL)
    )
    warm_key = inf._sweep_cache_key("parallel", warm_req)
    frontend_key = inf._sweep_cache_key("parallel", frontend_req)
    assert warm_key is not None
    assert warm_key == frontend_key, (
        "warm and the Scaling panel disagree on a keyed field — a warmed entry "
        "would land on a key production traffic never reads"
    )


def test_scaling_warm_produces_each_missing_card_environment_once(monkeypatch):
    """The producer fills canonical walks before projecting Scaling cells."""
    import backend.api.warm as warm

    calls = []

    async def fakeKeep(model, cards):
        calls.append((model, list(cards)))
        return len(cards)

    monkeypatch.setattr(warm, "keepSharedWalks", fakeKeep)
    assert asyncio.run(warm.ensureSharedWalks(
        ["test/Model"], ["RTX-4090", "B200", "GB200"])) == 2
    # One pass over the model's card environments: each one's walk card once.
    assert calls == [("test/Model", ["RTX-4090", "GB200"])]


def test_warm_then_serve_is_a_hit_not_a_recompute(isolated):
    _inf, warm, calls = isolated
    import backend.api.sweep_runtime as sweep_rt
    from backend.api._models import InferenceParallelSweepRequest

    ok = asyncio.run(warm.warm_sweeps(
        models=[MODEL],
    ))
    assert ok == 1  # one model-level answer
    assert calls["n"] == 1
    assert calls.get("sweep", 0) == 0

    frontend_req = InferenceParallelSweepRequest(
        **_frontend_first_visitor_body(MODEL)
    )
    # A stored answer starts no work, so the rate limiter (which counts
    # starts, `offload.set_start_hook`) is not charged for serving it.
    import backend.api.offload as offload
    starts = []
    previous_hook = offload._start_hook
    offload.set_start_hook(lambda: starts.append(1))
    try:
        served = asyncio.run(sweep_rt.compute_parallel_sweep_cached(frontend_req))
    finally:
        offload.set_start_hook(previous_hook)
    assert starts == []
    assert served["results"] == ["marker"]
    assert served["code_version"]
    assert calls["n"] == 1

    # The panel's KV section is a local slice of this answer, so there is no
    # second Context × Batch key to warm: no sweep plan ran.


def test_parallel_assemble_carries_the_cells_max_rows():
    """The API layer attaches the model-level max row without changing the
    inference plan's engine-stable answer: the point carries the very `sol`
    object the cell produced, so KV storage slices one datum, not a copy or a
    re-derivation."""
    import backend.api.sweep_runtime as sweep_rt
    from types import SimpleNamespace

    sol = {"max_batch_per_gpu": 7, "kv_cache": {"per_request_kv_bytes": 11}}
    plan = SimpleNamespace(
        contexts=(1024,),
        cells=(SimpleNamespace(modes=("dp_ep",), x=8),),
        assemble=lambda _results: {"by_mode": {"dp_ep": {"series": [
            {"gpu_sku": "B200", "points": [
                {"x": 8, "context": 1024, "feasible": True}]}]}}},
    )
    out = sweep_rt._parallel_assemble(
        plan, [{"cards": {"B200": [{"context": 1024, "sol": sol}]}}])
    point = out["by_mode"]["dp_ep"]["series"][0]["points"][0]
    assert point["sol"] is sol


def test_pool_only_warm_bakes_laws_without_response_documents(isolated, monkeypatch):
    """An image build keeps canonical SOL laws, not request-shaped answers."""
    _inf, warm, calls = isolated

    async def laws(_models, _gpus):
        return 1

    monkeypatch.setattr(warm, "ensureSharedWalks", laws)
    monkeypatch.setattr(warm, "poolOnly", True)
    assert asyncio.run(warm.warm_sweeps(models=[MODEL])) == 1
    assert calls["n"] == 0
    assert calls.get("sweep", 0) == 0


def test_parallel_jobs_sweep_every_model_once_default_first(monkeypatch):
    """The sweeps cover EVERY model the Gallery warms — a swept model costs
    no extra walk, its projections read the frontier's canonical one — with
    the default landing model (DeepSeek-V3) first, and ONE parallel sweep
    per model that prices the shared context grid (the decode cloud's
    contexts, `GALLERY_SEQ_LENS`), not one sweep per dropdown context."""
    import backend.api.warm as warm
    from backend.inference.sweep_grid import DEFAULT_INFER_MODEL, GALLERY_SEQ_LENS

    monkeypatch.setattr(
        "backend.api.warm.iter_snapshot_ids",
        lambda: iter(["org/Featured-A", DEFAULT_INFER_MODEL, "org/Featured-B"]),
    )
    jobs = [(label, req) for kind, label, req in warm.scaling_jobs()]
    models = [req.model_id for _, req in jobs]
    assert models[0] == DEFAULT_INFER_MODEL              # default first
    assert models.count(DEFAULT_INFER_MODEL) == 1        # deduped (once)
    assert len(models) == 3                              # every model, once
    for _, req in jobs:
        assert req.contexts == list(GALLERY_SEQ_LENS)
        assert 65536 not in req.contexts                 # no unmeasured 64K rung
        assert 1048576 in req.contexts                   # upper bound is 1M


def test_scaling_jobs_are_model_level_only():
    """`--sweeps` fills the one POST the panel sends. GPU, mode, degree and
    KV storage are slices of that answer, not further request axes."""
    import backend.api.warm as warm
    from backend.inference.parallel_sweep import ALL_MODES

    jobs = warm.scaling_jobs(models=[MODEL])
    kinds = {k for k, _, _ in jobs}
    assert kinds == {"parallel"}
    assert len(jobs) == 1
    assert jobs[0][2].modes == list(ALL_MODES)
    assert jobs[0][2].gpu_skus is None


def test_an_explicit_gpu_narrows_the_model_level_answer():
    """`--gpu` narrows the request and the walks together; the default body
    stays byte-identical to the panel's (no `gpu_skus`)."""
    import backend.api.warm as warm

    (job,) = warm.scaling_jobs(models=[MODEL], gpus=["H200"])
    assert job[2].gpu_skus == ["H200"]


def test_warm_sweeps_passes_the_gpu_narrowing(monkeypatch):
    """The CLI's explicit --gpu reaches the request builder; the default body
    is not silently widened back to the full curated series."""
    import backend.api.warm as warm

    seen: list[list[str] | None] = []
    monkeypatch.setattr(warm, "ensureSharedWalks",
                        lambda *_args, **_kwargs: 1)
    monkeypatch.setattr(
        warm, "scaling_jobs",
        lambda models=None, gpus=None: seen.append(gpus) or [
            ("parallel", "m/x", object())])

    async def compute(_req):
        return {}

    monkeypatch.setattr(warm, "compute_parallel_sweep_cached", compute)
    monkeypatch.setattr(warm.pool, "jobs_enabled", lambda: False)
    assert asyncio.run(warm.warm_sweeps(
        models=["m/x"], gpus=["H200"], walks=1)) == 1
    assert seen == [["H200"]]


def test_only_an_answer_that_reads_no_measurement_is_keyed(monkeypatch):
    """The SOL answer is keyed on the theory's identity alone: whatever the
    lake holds, whatever the mode, a `sol_only` body and a `theoretical_only`
    one are one entry. An answer that reads measurements has no key — it is
    made live from the theory half — and neither has one whose model has no
    spec now."""
    import backend.api.routes.inference as inf
    import backend.api.sweep_runtime as sweep_rt
    from backend.api._models import InferenceEstimateSweepRequest, InferenceParallelSweepRequest
    from backend.measure.scope import MeasurementScope

    monkeypatch.setattr(sweep_rt, "result_version", lambda r: "rv")
    monkeypatch.setattr(sweep_rt, "resolved_spec_for", lambda m: object())

    def scoped(r, shared):
        return r.model_copy(update={"measurement_scope": MeasurementScope(
            None, "lake", 100, shared, "rules")})

    def req(mode=None, shared=1, **kw):
        if mode:
            kw["selection_mode"] = mode
        return scoped(InferenceEstimateSweepRequest(
            model_id="x/y", gpu_sku="H100-SXM", seq_lens=[4096], **kw), shared)

    k_sol = inf._sweep_cache_key("sweep", req("theoretical_only"))
    assert k_sol is not None
    for mode in (None, "latest", "envelope", "theoretical_only"):
        for shared in (1, 2):
            assert inf._sweep_cache_key("sweep", req(mode, shared, sol_only=True)) == k_sol
    for mode in (None, "latest", "envelope"):
        assert inf._sweep_cache_key("sweep", req(mode)) is None
    # Posted rows reach no cached answer: the SOL answer reads none.
    assert inf._sweep_cache_key("sweep", req("latest", sol_only=True,
                                             calibration_rows=[{"op": "x"}])) == k_sol

    def par(mode, shared, **kw):
        return scoped(InferenceParallelSweepRequest(
            model_id="x/y", gpu_sku="", contexts=[4096], modes=["dp_ep"],
            selection_mode=mode, **kw), shared)
    assert inf._sweep_cache_key("parallel", par("latest", 1)) is None
    assert inf._sweep_cache_key("parallel", par("latest", 1, sol_only=True)) == inf._sweep_cache_key(
        "parallel", par("theoretical_only", 2))

    # Unresolvable spec → no key at all (computed uncached, never shared).
    monkeypatch.setattr(sweep_rt, "resolved_spec_for", lambda m: None)
    assert inf._sweep_cache_key("sweep", req("theoretical_only")) is None


def test_a_model_pays_for_result_version_once_per_config(tmp_path, monkeypatch):
    """A model's model-level and direct row requests share one
    `result_version`.

    Memoisation belongs to `backend.fingerprint` (not to a raw-config read in
    `sweep_runtime`): repeated `sweep_cache_key` calls for the same loaded
    spec and config hit `_FOOTPRINTS` without re-serializing the spec or
    re-walking its program, a config edit misses the fast memo, and a real
    overlay/spec change produces a distinct sweep cache key.
    """
    from pathlib import Path
    import backend.code_trace.engine_hash as engine_hash
    import backend.fingerprint as fp
    import backend.api.sweep_runtime as sweep_rt
    from backend.api._models import InferenceEstimateSweepRequest
    from backend.arch.loader import SpecLoader
    from tests.snapshots import snapshot_config

    model = "Qwen/Qwen3-8B"
    loader = SpecLoader()
    base_cfg = snapshot_config(model)
    edited_cfg = {**base_cfg, "num_hidden_layers": base_cfg["num_hidden_layers"] + 1}
    gqa_attn = (
        Path(engine_hash.ROOT)
        / "arch" / "components" / "library" / "gqa_attention.yaml"
    ).read_text(encoding="utf-8")

    def _attach_demo(name: str, draft_name: str, note: str) -> None:
        root = tmp_path / name
        (root / "models").mkdir(parents=True)
        (root / "components" / "drafts").mkdir(parents=True)
        (root / "components" / "drafts" / f"{draft_name}.yaml").write_text(
            gqa_attn.replace("Plain Grouped-Query Attention", note, 1),
            encoding="utf-8")
        (root / "models" / "warm-demo.yaml").write_text(
            "base: qwen2\n"
            f"drafts:\n  - {draft_name}\n"
            "match: {model_id: [my-org/warm-demo]}\n"
            "components:\n"
            f"  attention: {draft_name}\n"
            "  ffn_dense: swiglu_ffn\n"
            "  norm: rmsnorm\n"
            "  block: pre_norm\n",
            encoding="utf-8")
        assert loader.attach_overlay(str(root)) is True

    _attach_demo("ov1", "warm_block_v1", "warm v1")
    fp._FOOTPRINTS.clear()
    spec_fp_calls = 0
    real_spec_fp = fp.spec_fingerprint

    def counted_spec_fp(spec):
        nonlocal spec_fp_calls
        spec_fp_calls += 1
        return real_spec_fp(spec)

    monkeypatch.setattr(fp, "spec_fingerprint", counted_spec_fp)
    monkeypatch.setattr(sweep_rt, "resolved_spec_for",
                        lambda _m: loader.match(base_cfg, model_id="my-org/warm-demo"))
    req = InferenceEstimateSweepRequest(
        model_id=model, gpu_sku="H100-SXM", seq_lens=[4096],
        sol_only=True)

    try:
        first = sweep_rt.sweep_cache_key("sweep", req)
        after_first = spec_fp_calls
        second = sweep_rt.sweep_cache_key("sweep", req)
        assert first is not None and first == second
        assert after_first > 0
        assert spec_fp_calls == after_first

        # A config edit misses the fast memo and re-checks the footprint.
        monkeypatch.setattr(
            sweep_rt, "resolved_spec_for",
            lambda _m: loader.match(edited_cfg, model_id="my-org/warm-demo"))
        sweep_rt.sweep_cache_key("sweep", req)
        after_config_edit = spec_fp_calls
        assert after_config_edit > after_first

        # A real overlay change produces a genuinely new sweep cache key.
        _attach_demo("ov2", "warm_block_v2", "warm v2")
        monkeypatch.setattr(
            sweep_rt, "resolved_spec_for",
            lambda _m: loader.match(base_cfg, model_id="my-org/warm-demo"))
        changed = sweep_rt.sweep_cache_key("sweep", req)
        assert changed is not None and changed != first
        assert spec_fp_calls > after_config_edit
    finally:
        fp._FOOTPRINTS.clear()


def test_parallel_key_carries_every_field_a_point_reads(monkeypatch):
    """The parallel sweep's key drops only the fields each point sets for
    itself. The output length sizes every request's KV (decode batch ceiling
    94 vs 33 for Qwen3-8B on an H100 at 4K in, 256 vs 8192 out), so two
    requests that differ only there must not share an entry; the dropped
    fields must not split one."""
    import backend.api.sweep_runtime as sweep_rt
    from backend.api._models import InferenceParallelSweepRequest

    monkeypatch.setattr(sweep_rt, "result_version", lambda r: "rv")
    monkeypatch.setattr(sweep_rt, "resolved_spec_for", lambda m: object())

    def key(**kw):
        body = {"model_id": "x/y", "gpu_sku": "H100-SXM", "contexts": [4096],
                "modes": ["tp_tp"], "selection_mode": "theoretical_only", **kw}
        return sweep_rt.sweep_cache_key(
            "parallel", InferenceParallelSweepRequest(**body))

    assert key(avg_output_tokens=256) != key(avg_output_tokens=8192)
    base = key(avg_output_tokens=256)
    assert key(avg_output_tokens=256, gpu_sku="B200", num_gpus=8,
               avg_input_tokens=65536, parallel={"tp_attention": 4}) == base


def test_routing_imbalance_keys_both_sweeps_and_reaches_every_point(monkeypatch):
    """ρ = `ep_load_factor` moves every MoE point's number, so two sweeps that
    differ only in ρ never share a cached result — the parallel sweep carries
    it as a request field (its `parallel` is per-point and dropped from the
    key), the batch sweep inside its preset — and each point is estimated
    under it, a workload input beside the deployment."""
    import backend.api.sweep_runtime as sweep_rt
    from backend.api._models import (
        InferenceEstimateSweepRequest, InferenceParallelSweepRequest)

    monkeypatch.setattr(sweep_rt, "result_version", lambda r: "rv")
    monkeypatch.setattr(sweep_rt, "resolved_spec_for", lambda m: object())

    def par(**kw):
        return InferenceParallelSweepRequest(
            model_id="x/y", gpu_sku="H100-SXM", contexts=[4096],
            modes=["dp_ep"], selection_mode="theoretical_only", **kw)

    assert (sweep_rt.sweep_cache_key("parallel", par(ep_load_factor=1.5))
            != sweep_rt.sweep_cache_key("parallel", par()))
    assert (sweep_rt.sweep_cache_key("parallel", par(ep_load_factor=1.0))
            == sweep_rt.sweep_cache_key("parallel", par()))
    with pytest.raises(ValueError):
        par(ep_load_factor=0.9)

    def batch(preset):
        return InferenceEstimateSweepRequest(
            model_id="x/y", gpu_sku="H100-SXM", seq_lens=[4096],
            selection_mode="theoretical_only", parallel_preset=preset)

    assert (sweep_rt.sweep_cache_key("sweep", batch(
                {"mode": "dp_ep", "degree": 8, "ep_load_factor": 1.5}))
            != sweep_rt.sweep_cache_key("sweep", batch(
                {"mode": "dp_ep", "degree": 8})))
    # An explicit balanced ρ is the omitted one: same deployment, same entry.
    assert (sweep_rt.sweep_cache_key("sweep", batch(
                {"mode": "dp_ep", "degree": 8, "ep_load_factor": 1.0}))
            == sweep_rt.sweep_cache_key("sweep", batch(
                {"mode": "dp_ep", "degree": 8})))
    assert (sweep_rt.sweep_cache_key("sweep", batch(
                {"mode": "dp_ep", "degree": 8, "ep_load_factor": "1.5"}))
            == sweep_rt.sweep_cache_key("sweep", batch(
                {"mode": "dp_ep", "degree": 8, "ep_load_factor": 1.5})))
    for bad in (0.9, "abc"):
        with pytest.raises(ValueError):
            batch({"mode": "dp_ep", "degree": 8, "ep_load_factor": bad})

    # The compute side: every point is estimated under the request's ρ,
    # beside its deployment rather than inside it.
    seen = {}
    monkeypatch.setattr(sweep_rt, "resolve_estimate_environment", lambda req: {})

    class _SeenParallel:
        @staticmethod
        def of(**kw):
            seen["parallel"] = kw["ep_load_factor"]

    class _SeenCapacity:
        @staticmethod
        def of(**kw):
            seen["preset"] = kw["parallel"]
            seen["preset_rho"] = kw["ep_load_factor"]

    monkeypatch.setattr(sweep_rt, "ParallelSweepPlan", _SeenParallel)
    monkeypatch.setattr(sweep_rt, "CapacitySweepPlan", _SeenCapacity)
    sweep_rt._parallel_plan(par(ep_load_factor=1.5))
    sweep_rt._estimate_plan(
        batch({"mode": "dp_ep", "degree": 8, "ep_load_factor": 1.5}))
    assert seen["parallel"] == 1.5
    assert seen["preset_rho"] == 1.5
    assert seen["preset"].ep_moe == 8


def test_a_preset_and_no_precision_share_one_sweep_key(isolated):
    """The sweep key holds a precision profile by its key: as shipped named
    and as shipped implied are one entry, and another profile is another."""
    inf, _warm, _ = isolated
    from backend.api._models import InferenceParallelSweepRequest
    body = _frontend_first_visitor_body(MODEL)
    plain = InferenceParallelSweepRequest(**body)
    named = InferenceParallelSweepRequest(
        **body, precision={"preset": "as_shipped"})
    fp8 = InferenceParallelSweepRequest(**body, precision={"preset": "kv_fp8"})
    key = inf._sweep_cache_key
    assert key("parallel", plain) == key("parallel", named)
    assert key("parallel", plain) != key("parallel", fp8)


def test_scaling_walk_cards_covers_every_environment_of_default_scaling_sweep():
    """`scaling_walk_cards(None)` must span every card environment that
    `default_scaling_sweep_request`'s framework enumerates (including Ascend
    NPUs under `best_fusion`), or `_sharedWalkResults` misses on cell 0 and
    falls back to re-walking every GPU from scratch."""
    import backend.api.warm as warm
    from backend.inference.card import Card
    from backend.inference.parallel_sweep import default_sweep_gpus

    req = warm.default_scaling_sweep_request(MODEL)
    sweep_cards = default_sweep_gpus(req.framework)
    walk_cards = warm.scaling_walk_cards(None)
    sweep_envs = {Card.of(sku).environment.key() for sku in sweep_cards}
    walk_envs = {Card.of(sku).environment.key() for sku in walk_cards}
    assert sweep_envs <= walk_envs, (
        f"missing card environments in scaling_walk_cards: "
        f"{sorted(sweep_envs - walk_envs)}")


def test_non_gallery_environments_keep_no_speculating_gallery_names(
        monkeypatch, tmp_path):
    """Non-Gallery card environments (A100, RTX-4090, Ascend) are read by
    Scaling alone and never served by `/gallery/frontier`, so their bundles
    keep no Gallery speculating layouts (`galleryNames == set()`)."""
    import backend.api.gallery_frontier as gf
    from backend.inference.sol_pool import SolPool

    snapshot_config(MODEL)
    monkeypatch.setattr(gf, "sharedSolPool", SolPool(tmp_path / "pool"))
    _cfg, resolved, version = gf._resolve_one(MODEL)
    for sku in ("A100-80G-SXM", "RTX-4090", "Ascend-910C-A3", "Ascend-950DT"):
        bundle = gf._CardBundle(MODEL, sku, resolved, version)
        assert bundle.galleryNames == set(), (sku, bundle.galleryNames)
    for sku in ("H200", "GB200", "GB300"):
        bundle = gf._CardBundle(MODEL, sku, resolved, version)
        assert bundle.galleryNames, sku


def test_layout_laws_on_cards_reuses_gallery_walk_for_scaling_only_bundle(
        monkeypatch):
    """`_layoutLawsOnCards` walks Gallery bundles (`gallery=True`) before
    Scaling-only ones (`gallery=False`) and reuses a kept Gallery walk for a
    Scaling-only bundle whose decisions agree, regardless of input order."""
    import backend.api.gallery_frontier as gf

    walked = []
    reused = []
    fake_law = {
        "schema": gf.walkRecordSchema,
        "verifyWidth": 2,
        "phases": {
            "prefill": {"cardDomain": [], "dispatchDomain": []},
            "decode": {"cardDomain": [], "dispatchDomain": []},
        },
    }

    monkeypatch.setattr(gf, "_siblingLaws", lambda *_a, **_k: iter(()))
    monkeypatch.setattr(
        gf, "_layout_laws",
        lambda item: walked.append(("laws", item[1])) or dict(fake_law))
    monkeypatch.setattr(
        gf, "_layout_law",
        lambda item: walked.append(("law", item[1])) or dict(fake_law))
    monkeypatch.setattr(
        gf, "_layoutLawsOff",
        lambda item, gallery, law: (
            reused.append((item[1], gallery))
            or {**law, "reused_for": item[1]}))

    out = gf._layoutLawsOnCards((
        MODEL,
        [(["RTX-4090"], False), (["H200"], True)],
        0.9,
        {},
        {},
        [],
    ))
    assert walked == [("laws", ["H200"])]
    assert reused == [(["RTX-4090"], False)]
    assert out[0]["reused_for"] == ["RTX-4090"]
    assert "reused_for" not in out[1]
