"""Fill the gallery and Scaling-panel caches from a separate process.

Same stores the `/gallery/models`, `/gallery/frontier` and
`/inference/estimate-parallel-sweep` endpoints read (`KeyedCache` in
`backend.measure.cache`, memory → disk → remote) — this is not a second cache. The server does not warm itself: a warm inside the
web process competes with user requests for the GIL and the sweep pool.
Run this next to the server instead (the local `ha` supervisor starts it
once the server reports healthy), or once per engine/spec at image build:

    python -m backend.warm_caches              # Gallery + Scaling, full public grids
    python -m backend.warm_caches --gallery    # every Gallery GPU only
    python -m backend.warm_caches --gpu H200   # facts + that Gallery GPU
    python -m backend.warm_caches --sweeps     # Scaling only (model-level)
    python -m backend.warm_caches --landing    # homepage view only
    python -m backend.warm_caches --landing --sweeps

Process knobs (flag, else env, else default):

    --nice N      HA_WARM_NICE           10   lowest CPU priority it runs at
    --workers N   HA_WARM_WORKERS        min(32, cpu-2) its own sweep pool
    --pidfile P   —                      —    written at start, removed at exit

Cache locations are the server's: `HA_GALLERY_CACHE_DIR`,
`HA_SOL_POOL_DIR`, and `HA_SWEEP_CACHE_DIR`.
Running as `python -m backend.warm_caches` imports `backend.api`, which binds
the Supabase remote tier when `SUPABASE_*` is configured; remote reads and
writes follow the same `remote_ok` / `remote_if` gates as the endpoints, and
queued remote writes are drained before the process exits.

The gallery has no precision axis: every model is shown as shipped.
The warm walks first (`warm_walks_first`): models in parallel, each model's
card environments together (`ensureCardWalks`, `gallery_frontier.
keepSharedWalks`: a layout is one job for every bundle, and bundles whose
cards answer the walk's recorded decisions alike share its serving build),
each environment's bundle kept. The views follow, one chain per
environment ranked in Gallery order, each reading its environment's
bundle — so the landing view is drawn once the walks are done,
not first. A view's own walk (a bundle not kept) still hands its missing
model × layout walks to one ranked queue (parameter count × layout GPUs,
largest first).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import pathlib
import sys
import time
from typing import Any, Callable

from backend.fingerprint import engine_version
from backend.measure.cache import WRITE_BEHIND
from backend.measure.timing import log_timing
from backend.api._models import InferenceParallelSweepRequest
from backend.arch.snapshots import iter_snapshot_ids
from backend.api.gallery_overview import (
    _GALLERY_CACHE_DIR,
    build_model_facts,
)
from backend.api.gallery_frontier import (
    FrontierView, keepSharedWalks, warm_frontier,
)
from backend.api.sweep_runtime import (
    _SWEEP_CACHE_DIR,
    compute_parallel_sweep_cached,
    poolOnly,
    sharedSolPool,
)
from backend.api import offload
from backend.measure import pool
from backend.inference import gpu_specs
from backend.inference.card import Card
from backend.inference.framework_bindings import DEFAULT_SWEEP_FRAMEWORK
from backend.inference.parallel_sweep import (
    ALL_MODES,
    default_sweep_gpus,
    environment_cards,
)
from backend.inference.sweep_grid import (
    DEFAULT_INFER_MODEL,
    GALLERY_GPUS,
    GALLERY_LANDING_GPU,
    GALLERY_SEQ_LENS,
    ROUTINE_OUTPUT_TOKENS,
)

logger = logging.getLogger(__name__)




def _gallery_gpus() -> list[str]:
    """The gallery picker's GPUs (`GALLERY_GPUS` — not the sweep series,
    which also carries the Kernel Bench card), the landing GPU first so the
    homepage default view is the first one filled. Their three environments
    are three bundles per model (`parallel_sweep.environment_cards`)."""
    return [GALLERY_LANDING_GPU,
            *(g for g in GALLERY_GPUS if g != GALLERY_LANDING_GPU)]


def _gpu_list(
    *, gpus: list[str] | None, all_gpus: bool,
    default: Callable[[], list[str]] | list[str] | None = None,
) -> list[str]:
    """`default` may be a callable: the fallback series is the one the
    framework runs on, and asking for it reads the spec sheet."""
    if all_gpus:
        # Module import (not `from ... import load_gpu_specs`) so test_warm's
        # `monkeypatch.setattr("backend.inference.gpu_specs.load_gpu_specs", ...)`
        # is seen: the name is resolved on the module at call time.
        return [s.sku for s in gpu_specs.load_gpu_specs()]
    if gpus:
        # Preserve order, drop dupes from repeated --gpu.
        out, seen = [], set()
        for sku in gpus:
            if sku not in seen:
                out.append(sku)
                seen.add(sku)
        return out
    if default:
        return list(default() if callable(default) else default)
    return [GALLERY_LANDING_GPU]


# ---------------------------------------------------------------------------
# Scaling-panel sweeps (the durable-DB-tier target).
# ---------------------------------------------------------------------------


# The Scaling panel's model-level POST, mirrored field-for-field so a warmed entry lands
# on the EXACT cache key production traffic reads. Sources:
#   web/src/pages/ScalingPanel.tsx  — the one model-level parallel fetch body
#   web/src/pages/Inference.tsx     — seeded state defaults (0.9 / "envelope")
# The framework is the backend's sweep default (`DEFAULT_SWEEP_FRAMEWORK`),
# mirrored by ScalingPanel's empty-framework fallback: post-fusion union.
# Precision is not mirrored: the panel's default is as shipped, and the
# sweep key holds a precision profile by its key (`sweep_cache_key`), so a
# request naming as shipped and one naming nothing share one entry.
_SCALING_FRAC = 0.9                  # Inference.tsx useState(0.9)
_SCALING_SELECTION_MODE = "envelope"  # Inference.tsx useState("envelope")
_SCALING_FRAMEWORK = DEFAULT_SWEEP_FRAMEWORK
# The Scaling panel's model-level SOL POST sends Plan's output length: the request
# length `in + out` sizes the KV, so it is a keyed field. Its default is the
# routine grid's, which is also the canonical serving records' — another
# output length is not projected and walks its own cells.
_PLAN_OUTPUT_TOKENS = ROUTINE_OUTPUT_TOKENS  # Inference.tsx useState(SWEEP_OUTPUT_TOKENS) (outTok)


def _scaling_models(models: list[str] | None) -> list[str]:
    if models:
        return list(models)
    # Every model the Gallery warms — the one declaration of the corpus
    # (`iter_snapshot_ids`, what `build_model_facts` lists) — because a
    # swept model costs no extra walk: its projections read the canonical
    # walk the frontier already produced. The default landing model stays
    # first (the single most common first hit). The featured set no longer
    # narrows this: a visitor to the Scaling panel can pick any model, and
    # a warm that leaves 58 of them to live computation is a warm that
    # times out for exactly the models nobody benchmarked.
    every = sorted(iter_snapshot_ids())
    return [DEFAULT_INFER_MODEL] + [m for m in every if m != DEFAULT_INFER_MODEL]


def default_scaling_sweep_request(model_id: str,
                                  gpu_skus: list[str] | None = None):
    """The exact `InferenceParallelSweepRequest` a first visitor to the Scaling
    panel produces for a model — so warm writes the key the endpoint reads.
    One request serves every context the panel draws: the sweep prices the
    shared context grid (`GALLERY_SEQ_LENS`, the throughput cloud's contexts and
    the Prefill chart's) whichever context the panel's dropdown shows. See the field-source comment above; `gpu_sku` is inherited-but-ignored
    in the parallel key, and `gpu_skus=None` matches the panel (which does not
    send it → the server's curated default series)."""
    return InferenceParallelSweepRequest(
        model_id=model_id,
        gpu_sku="",
        contexts=list(GALLERY_SEQ_LENS),
        modes=list(ALL_MODES),
        gpu_memory_fraction=_SCALING_FRAC,
        avg_output_tokens=_PLAN_OUTPUT_TOKENS,
        selection_mode=_SCALING_SELECTION_MODE,
        framework=_SCALING_FRAMEWORK,
        gpu_skus=list(gpu_skus) if gpu_skus is not None else None,
        batch=None,  # each config's max
        sol_only=True,  # the panel's first POST; its measured one is live
    )


def scaling_jobs(
    models: list[str] | None = None,
    gpus: list[str] | None = None,
) -> list[tuple[str, str, object]]:
    """Every Scaling-panel POST as shipped: one model-level parallel POST per
    model. The panel's GPU, parallel and GPU-count selectors slice that answer
    locally; a Context × Batch selection no longer names a request to warm.

    `kind` is always `parallel`. `gpus=None` is the panel's body (the server's
    curated default series); an explicit list narrows both the answer and the
    environment bundles it needs.
    """
    mids = _scaling_models(models)
    return [("parallel", mid, default_scaling_sweep_request(mid, gpu_skus=gpus))
            for mid in mids]


def scaling_walk_cards(gpus: list[str] | None) -> list[str]:
    """The walk card of every environment the Scaling series spans, in
    series order: the card each environment's canonical bundle is asked on."""
    series = list(gpus or default_sweep_gpus(_SCALING_FRAMEWORK))
    return list(dict.fromkeys(environment_cards(gpu, series)[0] for gpu in series))


def _run_sweep_job(index: int, kind: str, label: str, req: Any
                   ) -> tuple[bool, str, float]:
    """Run one whole sweep POST in a pool worker.

    The offline warm is not serving requests, so a POST can be the pool's
    unit. This keeps the parent process off the GIL while a worker derives
    the request's version and reads its projections.
    """
    started = time.perf_counter()
    succeeded = True
    error = ""

    async def run() -> None:
        nonlocal succeeded, error
        try:
            await compute_parallel_sweep_cached(req)
        except Exception as exc:  # one POST never aborts the warm
            succeeded = False
            error = str(exc)

    asyncio.run(run())
    elapsed = time.perf_counter() - started
    log_timing(
        "sweep", kind=kind, label=label,
        model=getattr(req, "model_id", None),
        gpu=getattr(req, "gpu_sku", None), index=index,
        elapsed_s=elapsed, succeeded=succeeded)
    return succeeded, error, elapsed


async def ensureSharedWalks(models: list[str] | None,
                            gpus: list[str] | None,
                            walk_cards: list[str] | None = None) -> int:
    """Produce the canonical environment bundles a Scaling warm will consume.

    The Gallery warm fills its public cards' bundles. A Scaling-only card (the
    measured RTX-4090) still needs one producer-side bundle before its cells
    can be projections; this walks only environments whose complete record
    bundle is absent. The anchor spans every Scaling context, so this is once
    per model and card environment, not once per request matrix cell.
    `walk_cards` narrows it to those environments (`scaling_walk_cards`);
    None is every one.
    """
    representatives = (scaling_walk_cards(gpus) if walk_cards is None
                       else list(walk_cards))
    return await ensureCardWalks(_scaling_models(models), representatives)


async def ensureCardWalks(models: list[str], cards: list[str]) -> int:
    """Every model's canonical bundle on the environment of each of `cards`,
    one model at a time per pool slot, all its bundles together
    (`gallery_frontier.keepSharedWalks`): a layout is walked once for every
    bundle whose cards answer its recorded decisions alike, not once per
    bundle.
    Returns the bundles kept."""
    wanted = list(dict.fromkeys(models))
    total = len(wanted) * len(cards)
    window = asyncio.Semaphore(max(1, pool.worker_count()))

    async def run_model(index: int, model: str) -> int:
        async with window:
            print(f"[walks {index}/{len(wanted)}] {model} · "
                  f"{', '.join(cards)}", flush=True)
            started = time.perf_counter()
            kept, failure = 0, None
            try:
                kept = int(await keepSharedWalks(model, cards))
            except Exception as e:
                failure = str(e)
                print(f"  fail walks {model}: {e}", flush=True)
            # What this stage cost, per model. The walks are the warm's
            # largest stage and the only one that logged nothing: its cost
            # had to be guessed from the start lines of a 12-way queue,
            # which measures when a model STARTED, not what it cost (one
            # such guess read Llama-3.2-1B as 62 minutes against a measured
            # 0.9, 2026-12-05).
            log_timing("walks", model=model, cards=list(cards), index=index,
                       bundles=kept, elapsed_s=time.perf_counter() - started,
                       failure=failure)
            return kept

    answers = await asyncio.gather(*[
        asyncio.create_task(run_model(index, model))
        for index, model in enumerate(wanted, 1)
    ])
    ok = sum(answers)
    print(f"canonical walks ensured {ok}/{total}", flush=True)
    return ok


async def warm_sweeps(
    models: list[str] | None = None,
    gpus: list[str] | None = None,
    job_concurrency: int | None = None,
    walks: int | None = None,
) -> int:
    """Fill the sweep cache through the same model-level POST the Scaling
    panel sends: one answer per model, every card/mode/degree/context inside,
    its max rows included for the panel's local KV slice.

    The canonical walks are the facts; this answer is the rendered view. A
    measured POST still computes live and never enters the shared tier.
    Per-model failures are isolated. `walks` is the count a caller already
    ensured (`warm_walks_first`); None ensures them here first."""
    if walks is None:
        walks = await ensureSharedWalks(models, gpus)
    if poolOnly:
        print("SOL answer cache disabled: canonical walks kept only", flush=True)
        return int(walks > 0)
    jobs = scaling_jobs(models, gpus)
    indexed = list(enumerate(jobs, 1))
    print(f"sweep engine version: {engine_version()}", flush=True)
    print(f"warming {len(jobs)} model-level sweeps", flush=True)
    # The no-pool fallback keeps a bounded window of model-level answer jobs in
    # flight. The pool-enabled path below submits each answer as one pool job,
    # so the parent only schedules and reports progress.
    window = asyncio.Semaphore(
        max(1, job_concurrency or pool.worker_count()))
    progress = asyncio.Lock()
    state = {"done": 0, "ok": 0}

    async def run_job(index: int, kind: str, label: str, req: Any) -> bool:
        async with window:
            print(f"[{index}/{len(jobs)}] {kind} {label}", flush=True)
            started = time.perf_counter()
            try:
                await compute_parallel_sweep_cached(req)
                succeeded = True
            except Exception as e:  # isolate: one model never aborts warm
                print(f"  fail {kind} {label}: {e}", flush=True)
                succeeded = False
            log_timing(
                "sweep", kind=kind, label=label,
                model=getattr(req, "model_id", None),
                gpu=getattr(req, "gpu_sku", None), index=index,
                elapsed_s=time.perf_counter() - started,
                succeeded=succeeded)
        async with progress:
            state["done"] += 1
            state["ok"] += int(succeeded)
            if (state["done"] % 10 == 0
                    or state["done"] == len(jobs)):
                print(f"progress {state['done']}/{len(jobs)}", flush=True)
        return succeeded

    async def run_pool_job(index: int, kind: str, label: str,
                           req: Any) -> None:
        """One POST as a pool job, with the same live progress contract."""
        try:
            future = pool.submit(_run_sweep_job, index, kind, label, req)
            succeeded, error, _elapsed = await asyncio.wrap_future(future)
        except Exception as exc:
            succeeded = False
            error = str(exc)
        if not succeeded:
            print(f"  fail {kind} {label}: {error}", flush=True)
        async with progress:
            state["done"] += 1
            state["ok"] += int(succeeded)
            if (state["done"] % 10 == 0
                    or state["done"] == len(jobs)):
                print(f"progress {state['done']}/{len(jobs)}", flush=True)

    if pool.jobs_enabled():
        # One model-level POST is one pool job: its worker owns the answer's
        # projections and writes the shared cache, while the parent only
        # schedules and reports progress.
        await asyncio.gather(*[
            asyncio.create_task(run_pool_job(index, *job))
            for index, job in indexed
        ])
    else:
        await asyncio.gather(*[
            asyncio.create_task(run_job(index, kind, label, req))
            for index, (kind, label, req) in indexed
        ])
    ok = state["ok"]
    print(f"warmed {ok}/{len(jobs)} sweeps", flush=True)
    return ok


class WarmProcess:
    """The OS-level footing of a warm run: CPU priority, sweep-pool size,
    pidfile, and flushing queued remote writes before exit. The warm runs
    next to a live server and must yield to it."""

    _DRAIN_TIMEOUT_S = 120.0

    def __init__(self, *, nice: int, workers: int, pidfile: str | None):
        self.nice = nice
        self.workers = workers
        self.pidfile = pathlib.Path(pidfile) if pidfile else None

    @staticmethod
    def default_nice() -> int:
        return int(os.environ.get("HA_WARM_NICE", "10"))

    @staticmethod
    def default_workers() -> int:
        """`HA_WARM_WORKERS`, its own knob — not the API's pool size
        (`HA_SWEEP_POOL_WORKERS`): the warm runs beside the API's pool in one
        container, so it is budgeted apart (fly.toml) — else min(32, cpu-2):
        run offline, a cold warm is thousands of independent layout walks,
        and a 4-worker pool left a 112-core box idle for hours. The CPUs are
        the ones this process may use (`pool.usable_cpus`: affinity and
        cgroup quota), not the machine's: a 112-core box capped at 12
        CPUs runs 10."""
        raw = os.environ.get("HA_WARM_WORKERS", "").strip()
        if raw:
            return int(raw)
        return max(0, min(32, pool.usable_cpus() - 2))

    def __enter__(self) -> "WarmProcess":
        current = os.nice(0)
        if self.nice > current:
            os.nice(self.nice - current)  # pool workers inherit it
        # Read by `pool._max_workers` when the pool is first built,
        # which happens after this point (first warm job).
        os.environ["HA_SWEEP_POOL_WORKERS"] = str(self.workers)
        # Every heavy job — each gallery model, each model-level answer — runs in
        # the pool, as in the server. The pool is budgeted beside the API's
        # in one container (fly.toml).
        if self.workers >= 1:
            # It answers no request (`offload.run_off_process`).
            offload.run_off_process()
        if self.pidfile is not None:
            self.pidfile.parent.mkdir(parents=True, exist_ok=True)
            self.pidfile.write_text(f"{os.getpid()}\n")
        print(f"warm pid {os.getpid()} · nice {os.nice(0)} · "
              f"pool workers {self.workers}", flush=True)
        return self

    def __exit__(self, *exc) -> None:
        offload.stop_serving()
        if not WRITE_BEHIND.drain(self._DRAIN_TIMEOUT_S):
            print("remote cache writes still pending at exit; dropped",
                  file=sys.stderr, flush=True)
        pool.shutdown()
        if (self.pidfile is not None and self.pidfile.exists()
                and self.pidfile.read_text().strip() == str(os.getpid())):
            self.pidfile.unlink(missing_ok=True)


async def warm_walks_first(gallery_gpus: list[str], sweep_gpus: list[str] | None,
                        models: list[str] | None,
                        model_params: dict[str, int | None], *,
                        scaling: bool) -> tuple[bool, int]:
    """Every Gallery view and, with `scaling`, the Scaling series' walks.

    The walks come first, one model at a time over all its card
    environments (`ensureCardWalks`): a model's layout is walked once for
    every bundle whose cards answer its recorded decisions alike, and each
    environment's bundle is kept. Every Gallery model's on the Gallery's
    cards — every bundle holding what every reader of its environment asks
    for, the public ladder's layouts included
    (`gallery_frontier._walk_plan`); with `scaling`, the environments only
    the Scaling series covers (`ensureSharedWalks`, which for the rest is a
    read). Then
    the views, one chain per environment side by side, ranked in Gallery
    order (`offload.offline_rank`): each reads its environment's kept bundle
    and prices it on its card. Returns
    whether any Gallery view drew a model, and the Scaling walks ensured."""
    # Every bundle holds what every reader of its environment asks for
    # (`gallery_frontier._walk_plan`), so this stage writes the ladder's
    # layouts too and the Scaling stage below only walks the environments
    # the Gallery's cards do not cover.
    await ensureCardWalks(sorted(iter_snapshot_ids()), list(gallery_gpus))
    ensured = await ensureSharedWalks(models, sweep_gpus) if scaling else 0
    chains: dict[Any, list[str]] = {}
    for gpu in gallery_gpus:
        chains.setdefault(Card.of(gpu).environment.key(), []).append(gpu)

    async def chain(rank: int, views: list[str]) -> bool:
        offload.offline_rank(rank)
        drew = False
        for gpu in views:
            print(f"warming the decode frontier on {gpu}", flush=True)
            if _report_payload(await warm_frontier(FrontierView(gpu),
                                                   model_params)):
                drew = True
        return drew

    answers = await asyncio.gather(*[
        asyncio.create_task(chain(rank, views))
        for rank, views in enumerate(chains.values())])
    return any(answers), ensured


def _warm_frontier(gpu: str,
                   model_params: dict[str, int | None]) -> bool:
    """Every model's decode Pareto frontier on `gpu` (`/gallery/frontier`):
    one GPU view spans every layout the frontier prices, so it is one job
    per GPU. The first GPU of an environment walks each model for every
    card of it (`gallery_frontier._layout_law`); the environment's other
    GPUs price that walk."""
    print(f"warming the decode frontier on {gpu}", flush=True)
    return _report_payload(asyncio.run(warm_frontier(FrontierView(gpu),
                                                     model_params)))


def _warm_model_facts() -> dict[str, int | None]:
    """Every model's own facts (`/gallery/models`) — the half of the
    gallery that shows before any GPU view has computed. Cheap; run before
    the frontier so a first visitor sees the page at once."""
    print(f"gallery cache dir: {_GALLERY_CACHE_DIR}", flush=True)
    payload = asyncio.run(build_model_facts())
    models = payload.get("models") or []
    print(f"model facts: {len(models) - payload.get('errors_count', 0)}"
          f"/{len(models)} models", flush=True)
    return {model.get("model_id", ""): model.get("total_params")
            for model in models}


def _report_payload(payload: dict) -> bool:
    models = payload.get("models") or []
    ok = sum(1 for m in models if not m.get("error"))
    print(f"  {ok}/{len(models)} models", flush=True)
    if payload.get("errors_count"):
        for m in models:
            if m.get("error"):
                print(f"  fail {m.get('model_id')}: {m['error']}", flush=True)
    return ok > 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-compute gallery / Scaling-panel results into the "
                    "server's caches, from a separate low-priority process.",
    )
    parser.add_argument(
        "--gpu", action="append", dest="gpus", metavar="SKU",
        help="SKU to warm (repeatable). Default: the gallery's GPUs, landing "
             "GPU first (the Scaling sweeps: the parallel-chart series).",
    )
    parser.add_argument(
        "--all-gpus", action="store_true",
        help="Warm every SKU in gpu_specs.csv. Only the Scaling sweeps take "
             "it: the gallery frontier serves the gallery's GPUs alone.",
    )
    parser.add_argument(
        "--landing", action="store_true",
        help="Warm only the homepage's default view (model facts plus the "
             "decode frontier on the landing GPU).",
    )
    parser.add_argument(
        "--gallery", action="store_true",
        help="Warm the Gallery without the Scaling sweeps. With no surface "
             "flag at all, both surfaces are warmed.",
    )
    parser.add_argument(
        "--sweeps", action="store_true",
        help="Warm every Scaling-panel POST — one model-level parallel sweep "
             "per model — into the sweep cache (memory→disk→Supabase). GPU "
             "list defaults to the panel's curated series. --gpu narrows the "
             "answer and its walks; --all-gpus ensures every spec-table walk "
             "class while keeping the panel's default answer. Alone it "
             "replaces the gallery warm; with --landing it runs after it.",
    )
    parser.add_argument(
        "--model", action="append", dest="models", metavar="MODEL_ID",
        help="With --sweeps: model id to warm (repeatable). Default: featured set.",
    )
    parser.add_argument(
        "--nice", type=int, default=None,
        help="Run at least this niceness (env HA_WARM_NICE, default 10).",
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Sweep pool size for this process (env HA_WARM_WORKERS, "
             "default min(32, cpu-2)).",
    )
    parser.add_argument(
        "--show-config", action="store_true",
        help="Print the cache directories this process writes, and exit.",
    )
    parser.add_argument(
        "--pidfile", default=None,
        help="Write this process's pid here; removed on a clean exit.",
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    log_timing("warm_start", engine=engine_version(), workers=(
        args.workers if args.workers is not None
        else WarmProcess.default_workers()))
    if args.show_config:
        print(f"gallery cache dir: {_GALLERY_CACHE_DIR}")
        print(f"SOL pool dir:      {sharedSolPool.root}")
        print(f"sweep cache dir:   {_SWEEP_CACHE_DIR}")
        return 0

    process = WarmProcess(
        nice=args.nice if args.nice is not None else WarmProcess.default_nice(),
        workers=(args.workers if args.workers is not None
                 else WarmProcess.default_workers()),
        pidfile=args.pidfile,
    )
    with process:
        rc = 0
        gallerySelected = bool(
            args.landing or args.gallery or args.gpus or args.all_gpus)
        warmScaling = bool(args.sweeps or not gallerySelected)
        warmGallery = bool(
            not args.sweeps or args.landing or args.gallery or args.gpus)
        if warmGallery:
            model_params = _warm_model_facts()
        sweep_gpus = _gpu_list(
            gpus=args.gpus, all_gpus=args.all_gpus,
            default=lambda: default_sweep_gpus(_SCALING_FRAMEWORK),
        )
        # The panel sends no gpu_skus; only an explicit --gpu narrows the
        # model-level answer. --all-gpus is the default series, already None.
        request_gpus = list(args.gpus) if args.gpus else None
        walks = None  # the Scaling walks, once a chain ensured them
        if args.landing and warmGallery:
            print("warming the homepage default view", flush=True)
            if not _warm_frontier(GALLERY_LANDING_GPU, model_params):
                print("landing warm produced no successful entries",
                      file=sys.stderr)
                rc = 1
        elif warmGallery:
            gpus = _gpu_list(gpus=args.gpus, all_gpus=False,
                             default=_gallery_gpus())
            # The Gallery and the Scaling walks, one chain per environment
            # (`warm_walks_first`); the sweeps project off them after.
            any_ok, ensured = asyncio.run(warm_walks_first(
                gpus, sweep_gpus, args.models, model_params,
                scaling=warmScaling))
            if gpus and not any_ok:
                print("warm produced no successful entries", file=sys.stderr)
                rc = 1
            if warmScaling:
                walks = ensured
        if warmScaling and not asyncio.run(warm_sweeps(
                models=args.models, gpus=request_gpus, walks=walks)):
            rc = 1
    log_timing("warm_end", elapsed_s=time.perf_counter() - started)
    return rc


if __name__ == "__main__":
    # Reads only the process env. `python -m backend.warm_caches` is the
    # entry point that loads `.env` first.
    raise SystemExit(main())
