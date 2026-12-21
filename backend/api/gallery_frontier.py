"""Gallery decode Pareto frontier — tokens/s per user against tokens/s per GPU.

The InferenceMax-style view of decode: for each model on one GPU type, every
layout up to `FRONTIER_MAX_GPUS` (`parallel_sweep.frontier_layouts`: one
GPU, then 2 … 64 GPUs under every split of them it prices), each at every
per-GPU decode batch of `FRONTIER_BATCH_GRID`, at every Gallery context. A
point is one (layout, batch): how fast one request's tokens come out
(interactivity) and how many tokens each GPU outputs per second. The frontier at a context is the
points no other point beats on both.

Every number is the estimate's own: a point reads its decode phase's
`throughput.sol` (`phases.phase_throughput` — `time_per_output_token_s`,
`per_gpu`), and whether it exists is `capacity.point_served`
(`capacity.served_points`). A layout is one walk, every (context, batch)
of it by substitution (`capacity.sweep_points`), each its own compute job.

The walk does not depend on the GPU, only on the decisions it recorded of
the card's environment (`card.Card.environment`: what a framework's
dispatch reads of the card and the dtypes it lists a peak for — what
changes a walk's rows; `arch.eval.domain.WalkDomain`). A model has one CSE
SOL law per layout and environment bundle (`_layout_law`, the shared SOL
pool), its content stored once and shared by every card it is right on
(`sol_data.contentDigest`); each card's entry substitutes that law at its
peaks, bandwidth, fabric, floors and capacity facts (`_restamp`). A view at
another HBM fraction walks its own card alone and keeps no bundle.

The SOL half is cached under scope `none`. Kernel Bench's measured plan is an
explicit later layer, never a reason to expand the canonical law into rows.
One request reads the lake's version once (`frontier_track`), is
identified by that answer (`frontier_request_key`) and draws every model
under it (`build_frontier`): a whole response drawn while the lake was
unavailable is never served once it answers. A track the lake cannot give —
its version unanswered, or its rows' lookup failing mid-request — draws the
SOL drawing, labelled "unavailable": one drawing per view, kept under scope
`none` (`_Stored.view_key`), so a lake that flaps reads it back rather than
drawing again off the entry, and a lake that answers again folds its rates.

The lake's answer reaches the projection, never the law. A kept law carries
no measurement scope (`_Stored.walk_identity` under `none`), so a lake outage
neither re-walks a bundle nor leaves a law under an outage's key.

A model's frontier entry on one GPU is kept on disk and in the remote tier
(`gallery_overview._FRONTIER`), keyed on its `result_version` and the
render config: its points — each only what the read path reads
(`_theory_item`), their decode phase, step forms and canonical
measure-record name. One GPU view spans every
layout up to `FRONTIER_MAX_GPUS`. A page reads drawings: each view's, and
per Kernel Bench snapshot the entry's measured rates with each folded
point's coverage, in `gallery_overview._FRONTIER_VIEWS` (`_Stored`; for
DeepSeek-V3 on H100 a drawing is ~21 KB and the measured rates ~300 KB, most
of it the 2,545 distinct unmeasured keys the coverage panel names). A view already drawn reads
no entry; another view reads the points and their named records
(`_frontier_read`).

Each point's step is cached as a function of the two floors (`FloorForm`,
the projection's own form of the law: `sol_law._FloorTerms`), at every K
of `SPEC_DRAFT_TOKENS` too, counted two ways: the target's verify alone
(`target`, every model) and, for a model with an MTP draft, the draft's K
forwards with it (`draft`) — projected once when the entry is built (the
warm builds it), one law per layout with every K and both counts read off
it by substitution. So the entry is keyed on the walk alone (`entry_key`):
a view's floors, K, count and acceptance are substituted when it is drawn
(`_at_view`); none of them walks or projects. A K whose step failed to
price is published with the views at that K (`draft_errors`).
"""
from __future__ import annotations

import asyncio
import dataclasses
import copy
import hashlib
import json
import logging
import statistics
import functools
import time
from dataclasses import dataclass
from typing import (Any, Callable, Dict, Iterator, List, Mapping, NamedTuple,
                    Optional, Sequence, Set, Tuple)

from backend.api._models import BatchPoint, InferenceEstimateSweepRequest
from backend.api.estimate_env import resolve_estimate_environment
from backend.api.gallery_overview import (
    _FRONTIER,
    _FRONTIER_VIEWS,
    _model_concurrency,
    _resolve_one,
)
from backend.api.offload import (
    PrioritySlots,
    ensure_spec_generation,
    map_off_loop,
    report_degraded,
    report_partial,
    report_progress,
    run_off_loop,
    run_ranked,
    spec_generation,
    urgency,
)
from backend.arch.eval.precision import AS_SHIPPED
from backend.arch.snapshots import iter_snapshot_ids
from backend.inference.batch_sweep import measure_points
from backend.inference.capacity import max_batch_rung, point_served
from backend.inference.card import Card
from backend.inference.framework_bindings import DEFAULT_SWEEP_FRAMEWORK
from backend.inference.pricing_policy import PricingPolicy
from backend.measure import lookup as _measure_lookup
from backend.measure.measured import DECLINED, STATES, blend
from backend.measure.lookup import MeasurementsUnavailable
from backend.inference.defaults import GPU_MEMORY_FRACTION_DEFAULT
from backend.inference.gpu_specs import NoPeakForDtype
from backend.inference.parallel_config import ParallelConfig
from backend.inference.phases import Speculation, phase_throughput, step_tokens
from backend.inference.row_roofline import FloorForm
from backend.inference.speculative_draft import SpeculativeDraft
from backend.arch.eval.program import Program
from backend.arch.eval.refusal import LayoutRefusal
from backend.inference.parallel_sweep import (
    ALL_MODES,
    DEFAULT_SWEEP_GPUS,
    environment_cards,
    frontier_layouts_on,
    frontier_layouts,
    layout_label,
    layout_verdict,
    parallel_configs_for_mode,
    sweep_caps,
)
from backend.inference.frontier import (POINT_DIMS, frontier_view,
                                       pareto_front as _pareto_front)
from backend.inference.sweep_grid import (
    SPEC_ACCEPTANCE_DEFAULT,
    FRONTIER_BATCH_GRID,
    SPEC_DRAFT_TOKENS,
    FRONTIER_MAX_GPUS,
    GALLERY_GPUS,
    GALLERY_OUTPUT_TOKENS,
    GALLERY_SEQ_LENS,
    ROUTINE_SEQ_LENS,
    SWEEP_MAX_GPUS,
)
from backend.inference.sol_data import (
    StepLawKey,
    ServingWalkFacts,
    ServingWalkKey,
    measureViewRecordName,
    walkManifestIsValid,
    walkRecordSchema,
)
from backend.inference.sol_data import sharedSolPool
from backend.code_trace.provider import recording, run_recorded
from backend.measure.timing import log_timing
from backend.arch.eval.domain import Dependency
from backend.arch.eval.transforms import Workload
from backend.inference.sol_law import (
    measureView,
    servingMeasureMatrix,
    joinMeasureViews,
    lawDomain,
    servingLawCapacity,
    servingLawOnCards,
    servingLawPoints,
    servingLawRecord,
    sheetCards,
    splitMeasureViews,
)
from backend.inference.point_cloud import (CloudRecord, point_coordinates,
                                           produce_cloud)
from backend.inference.serving_projection import (
    PublicServingLawRequest,
    projectServingLawPoints,
)
from backend.measure.scope import NONE as NO_MEASUREMENTS, of_render

logger = logging.getLogger(__name__)

# Compatibility for callers that learned the front function from this module;
# the implementation and every new caller read `frontier.pareto_front`.
pareto_front = _pareto_front

# Payload-schema stamps folded into the frontier's keys — bump on edit of
# the fields of what each keys (the grid constants sit under the engine
# version): the entry, and what views read off it (the measured rates and a
# drawn view). A drawing's fields change without the entry's, and an entry is
# priced again only when its own do.
_FRONTIER_SCHEMA = "gallery-frontier-v19"
_DRAWING_SCHEMA = "gallery-frontier-drawing-v9"
_GALLERY_SELECTION = "envelope"
#: The precision profile every frontier is priced under: as shipped.
_GALLERY_PRECISION = AS_SHIPPED
#: How many of a coverage state's keys a frontier's coverage lists, most
#: needed first (`frontier_coverage`; the count is of all of them).
COVERAGE_KEYS_LISTED = 10


@dataclass(frozen=True, init=False)
class FrontierView:
    """What one frontier is priced under besides the models: the GPU, the
    HBM fraction a deployment budgets, the step-pricing policy (time floors
    and communication/compute overlap), and any speculative decoding view.
    One GPU view at the defaults is what the page opens on and the warm fills."""
    gpu_sku: str
    gpu_memory_fraction: float = GPU_MEMORY_FRACTION_DEFAULT
    #: Projection-only pricing policy (floors + overlap). The producer walk is
    #: policy-independent; this keys drawings and requests, not walk content.
    pricing: PricingPolicy = dataclasses.field(default_factory=PricingPolicy.public)
    #: Speculative decoding: K drafted tokens per step (0 is plain decode;
    #: one of `SPEC_DRAFT_TOKENS`) kept at `acceptance_rate`, the step the
    #: target's verify alone or, with `count_draft`, the model's MTP draft's
    #: K forwards with it. Read off the entry like the floors.
    draft_tokens: int = 0
    acceptance_rate: float = SPEC_ACCEPTANCE_DEFAULT
    count_draft: bool = False

    def __init__(
        self,
        gpu_sku: str,
        gpu_memory_fraction: float = GPU_MEMORY_FRACTION_DEFAULT,
        *,
        pricing: Optional[PricingPolicy] = None,
        draft_tokens: int = 0,
        acceptance_rate: float = SPEC_ACCEPTANCE_DEFAULT,
        count_draft: bool = False,
        **flat_pricing: Any,
    ) -> None:
        allowed_flat = set(PricingPolicy.flat_field_names())
        unknown = sorted(set(flat_pricing) - allowed_flat)
        if unknown:
            raise TypeError(
                f"FrontierView() got unexpected keyword argument(s): "
                f"{', '.join(unknown)}")
        ns: Dict[str, Any] = dict(flat_pricing)
        if pricing is not None:
            ns["pricing"] = pricing
        resolved_pricing, _ = PricingPolicy.resolve_from_kwargs(
            ns, base=PricingPolicy.public())
        object.__setattr__(self, "gpu_sku", gpu_sku)
        object.__setattr__(self, "gpu_memory_fraction", gpu_memory_fraction)
        object.__setattr__(self, "pricing", resolved_pricing)
        object.__setattr__(self, "draft_tokens", draft_tokens)
        object.__setattr__(self, "acceptance_rate", acceptance_rate)
        object.__setattr__(self, "count_draft", count_draft)

    @property
    def comm_latency_us(self) -> float:
        return self.pricing.comm_latency_us

    @property
    def launch_floor_us(self) -> float:
        return self.pricing.launch_floor_us

    @property
    def overlap_mode(self) -> str:
        return self.pricing.overlap_mode

    @property
    def overlap_features(self) -> tuple[str, ...]:
        return self.pricing.overlap_features

    def _replace(self, **changes: Any) -> "FrontierView":
        pricing_keys = set(PricingPolicy.flat_field_names()) | {"pricing"}
        pricing_changes = {k: v for k, v in changes.items() if k in pricing_keys}
        other_changes = {k: v for k, v in changes.items() if k not in pricing_keys}
        if pricing_changes:
            next_pricing, _ = PricingPolicy.resolve_from_kwargs(
                pricing_changes, base=self.pricing)
        else:
            next_pricing = self.pricing
        return FrontierView(
            gpu_sku=other_changes.pop("gpu_sku", self.gpu_sku),
            gpu_memory_fraction=other_changes.pop(
                "gpu_memory_fraction", self.gpu_memory_fraction),
            pricing=next_pricing,
            draft_tokens=other_changes.pop("draft_tokens", self.draft_tokens),
            acceptance_rate=other_changes.pop(
                "acceptance_rate", self.acceptance_rate),
            count_draft=other_changes.pop("count_draft", self.count_draft),
            **other_changes,
        )

    def walk_parts(self) -> List[Any]:
        """What a model's cached entry is priced under: not the floors —
        each point carries its step as a function of them (`FloorForm`)."""
        return [self.gpu_sku, _GALLERY_PRECISION.key,
                float(self.gpu_memory_fraction)]

    def walk_facts(self) -> ServingWalkFacts:
        """The workload facts a walk for this view answers: the producer's,
        at this view's HBM fraction (each card's ceiling batch is walked on
        that card at that fraction, so a bundle's content depends on it:
        its public points and the ones `outside` leaves out)."""
        return dataclasses.replace(
            ServingWalkFacts.producer(),
            gpu_memory_fraction=float(self.gpu_memory_fraction))

    def keeps_walk(self) -> bool:
        """Whether the view's walk is a kept one: its facts are the
        producer's (`walk_facts`; `_Stored.serving_key` names no bundle for
        any other). A view at another fraction walks its own card alone
        (`walk_cards`), kept nowhere."""
        return self.walk_facts() == ServingWalkFacts.producer()

    def _servingLawEnvironment(self) -> dict[str, Any]:
        return {
            **ServingWalkFacts.producer().to_environment(),
            "gpu_memory_fraction": self.gpu_memory_fraction,
            **self.pricing.to_environment(),
        }

    def _servingLawAxes(self, *, draft_tokens: int = 0) -> dict[str, Any]:
        batches = tuple(
            point["decode_batch_size"] for point in FRONTIER_BATCH_GRID)
        return {
            "contexts": tuple(GALLERY_SEQ_LENS),
            "decode_batches": batches,
            "prefill_batches": (1,) * len(batches),
            "prefix_tokens": (0,) * len(GALLERY_SEQ_LENS),
            "verify_widths": (Speculation(draft_tokens).s_verify,)
            * len(GALLERY_SEQ_LENS),
        }

    def servingLawRequest(self, walk: ServingWalkKey, layout: Any, *,
                          draft_tokens: int = 0, count_draft: bool = False
                          ) -> PublicServingLawRequest:
        return PublicServingLawRequest(
            walk=walk, card=self.gpu_sku, layout=layout,
            environment=self._servingLawEnvironment(),
            draft_tokens=draft_tokens, count_draft=count_draft,
            **self._servingLawAxes(draft_tokens=draft_tokens))

    def speculation(self) -> Speculation:
        """The view's speculation: K, α and whether the draft is counted
        (never at K = 0, where nothing is drafted)."""
        k = int(self.draft_tokens)
        return Speculation(k, float(self.acceptance_rate),
                           bool(self.count_draft) and k > 0)

    def step(self) -> Tuple[int, bool]:
        """Which stored step the view reads, as a key: K and whether the
        draft is counted."""
        spec = self.speculation()
        return spec.draft_tokens, spec.count_draft

    def entry_view(self) -> "FrontierView":
        """The view a model's entry is projected under: this one at the
        default floors under plain decode. Every point carries its step as
        a function of the floors and each K's beside it, so neither the
        floors nor the draft enter the entry (`walk_parts` keys it); a view
        substitutes its own when it is drawn (`_at_view`)."""
        return FrontierView(self.gpu_sku, self.gpu_memory_fraction)

    def walk_cards(self) -> List[str]:
        """The cards one walk serves this view from, the walk card first:
        the cards of the GPU's environment (`parallel_sweep.environment_cards`)
        when the view keeps the walk, else the GPU alone. The kept walk is the
        canonical bundle both consumers read — the Gallery and the Scaling
        panel, whose series is every card of the sheet (`DEFAULT_SWEEP_GPUS`)
        — so it carries every card of the environment the wider one prices: a
        card missing
        from it has no capacity fact and cannot be projected."""
        return (environment_cards(self.gpu_sku, DEFAULT_SWEEP_GPUS)
                if self.keeps_walk() else [self.gpu_sku])

    def key_parts(self) -> List[Any]:
        return [*self.walk_parts(), *self.pricing.cache_key_parts(),
                *self.step(),
                float(self.acceptance_rate) if self.draft_tokens else None]

    def floors_s(self) -> Tuple[float, float]:
        """The two floors in seconds: link latency, launch floor."""
        return self.pricing.floors_s


def _batch_key(batch: Any) -> str:
    """A decode batch's frontier-grid rung (`max` for a card's ceiling)."""
    for point in FRONTIER_BATCH_GRID:
        if point["decode_batch_size"] == batch:
            return str(point["key"])
    return "max"


def _theory_item(seq: str, parallel: ParallelConfig,
                 batch_key: str, per: dict, measure_record: Optional[str],
                 floors: Optional[dict],
                 routed_floors: Optional[dict] = None,
                 combine_floors: Optional[dict] = None,
                 stage_terms: Optional[dict] = None,
                 stage_comm_terms: Optional[dict] = None,
                 cp_comm_terms: Optional[dict] = None) -> dict:
    """One cached point: what the read path reads of it and nothing else.
    The frontier draws decode, so the point keeps its decode phase alone
    (priced on the entry's card), its step as a function of the floors, and
    — when the canonical record carries concrete measure keys — the name of
    that record. The key table itself belongs to the record and is never
    copied into the entry."""
    return {"seq": seq, "parallel": parallel.to_dict(),
            "batch_key": batch_key,
            "sol": {"phases": {"decode": per["phases"]["decode"]}},
            "floors": floors,
            **({} if routed_floors is None else
                {"routedFloors": routed_floors}),
            **({} if combine_floors is None else
                {"combineFloors": combine_floors}),
            **({} if stage_terms is None else
                {"stageTerms": dict(stage_terms)}),
            **({} if stage_comm_terms is None else
                {"stageCommTerms": dict(stage_comm_terms)}),
            **({} if cp_comm_terms is None else
                {"cpCommTerms": dict(cp_comm_terms)}),
            **({} if measure_record is None else
                {"measureRecord": measure_record})}


def _layout_request(model_id: str, gpu_sku: str, fraction: float,
                    precision: dict, parallel: dict
                    ) -> InferenceEstimateSweepRequest:
    """The sweep one layout of a model is priced by on `gpu_sku` under the
    precision profile `precision` (canonical): every Gallery context at
    every frontier batch, at the default floors (the view's are applied
    when the entry is read, `_at_view`)."""
    defaults = FrontierView(gpu_sku)
    return InferenceEstimateSweepRequest(
        model_id=model_id,
        gpu_sku=gpu_sku,
        parallel=parallel,
        precision={"canonical": precision},
        gpu_memory_fraction=fraction,
        **defaults.pricing.to_environment(),
        avg_output_tokens=GALLERY_OUTPUT_TOKENS,
        seq_lens=list(GALLERY_SEQ_LENS),
        batch_grid=[BatchPoint(**bp) for bp in FRONTIER_BATCH_GRID],
        framework=DEFAULT_SWEEP_FRAMEWORK,
        # Keys on each point so Kernel Bench rows can fold later; the walk
        # itself reads no measurements (`measurement_scope` stays none).
        selection_mode=_GALLERY_SELECTION,
    )


def _layout_law(item: Tuple[str, List[str], float, dict, dict]) -> dict:
    """One layout's SOL laws, walked once and stored without point payloads."""
    model_id, cards, fraction, precision, parallel = item
    cfg = (parallel if isinstance(parallel, ParallelConfig)
           else ParallelConfig.from_dict(parallel))
    request = _layout_request(model_id, cards[0], fraction, precision,
                              cfg.to_dict())
    try:
        environment = resolve_estimate_environment(request)
        # Plain decode at verify width 1, the number: what the pool's facts
        # ask (`ServingWalkFacts.producer`), walked as they state it.
        record = servingLawRecord(
            environment,
            gpu_sku=cards[0], anchorContext=GALLERY_SEQ_LENS[0],
            outputTokens=GALLERY_OUTPUT_TOKENS, parallel=cfg,
            capacityCards=cards, capacityContexts=ROUTINE_SEQ_LENS)
        return record
    except Exception as e:
        return _walkFailure(model_id, cfg, e)


def _walkFailure(model_id: str, cfg: ParallelConfig, e: Exception) -> dict:
    """A layout's walk that raised, said as the layout's answer: its
    refusal (`layout_verdict`), a dtype the card lists no peak for, or the
    error."""
    try:
        layout_verdict(_resolve_one(model_id)[1], cfg)
    except LayoutRefusal as reason:
        return {"refused": str(reason)}
    except Exception as diagnostic:
        logger.warning(
            "gallery frontier: law for %s under %s failed (%s); layout "
            "verdict also failed (%s)", model_id, layout_label(cfg), e,
            diagnostic)
        return {"error": str(e), "diagnostic": str(diagnostic)}
    if isinstance(e, NoPeakForDtype):
        return {"no_peak": [e.dtype, e.kind]}
    logger.warning("gallery frontier: law for %s under %s failed: %s",
                   model_id, layout_label(cfg), e)
    return {"error": str(e)}


def _layout_laws(item: Tuple[str, List[str], float, dict, dict]) -> dict:
    """A Gallery layout's law: one walk at a speculative verify width (the
    symbol), so plain decode and every K, both counts (the target's verify
    alone, and with the model's MTP draft when it has one), read off it —
    unless its domain leaves out a public plain-decode point that fixing the
    width brings in (`_plainAsks`), or it serves nothing (its draft's
    weights or graph refused): then plain decode is walked at width 1
    (`_layout_law`), and the speculating walk's answer is kept beside it
    (`speculating`). Plain decode never rests on the draft."""
    model_id, cards, fraction, precision, parallel = item
    cfg = (parallel if isinstance(parallel, ParallelConfig)
           else ParallelConfig.from_dict(parallel))
    request = _layout_request(model_id, cards[0], fraction, precision,
                              cfg.to_dict())
    try:
        # The plain capacity on every sheet card (the law's public points,
        # `servingLawRecord`), of which the bundle's cards' is the record's.
        sheetCapacity = servingLawCapacity(
            resolve_estimate_environment(request), gpu_sku=cards[0],
            parallel=cfg, capacityCards=sheetCards(),
            capacityContexts=ROUTINE_SEQ_LENS)
        capacity = [fact for card in cards for fact in sheetCapacity
                    if fact["gpu_sku"] == card]
        spec = _speculatingRequest(request, model_id)
        speculating = servingLawRecord(
            resolve_estimate_environment(spec),
            gpu_sku=cards[0], anchorContext=GALLERY_SEQ_LENS[0],
            outputTokens=GALLERY_OUTPUT_TOKENS, parallel=cfg,
            capacityCards=cards, capacityContexts=ROUTINE_SEQ_LENS,
            publicCapacity=capacity, publicPointCapacity=sheetCapacity)
    except Exception as e:
        speculating = _walkFailure(model_id, cfg, e)
    if _speculates(speculating) and not _plainAsks(speculating):
        return speculating
    plain = _layout_law(item)
    if not _speculates(plain):
        return plain
    return {**plain, "speculating": speculating}


def _speculatingRequest(request: Any, model_id: str) -> Any:
    """A Gallery layout's request walked at a speculative verify width, with
    the model's MTP draft when it has one (`_layout_laws`)."""
    return request.model_copy(update={
        "speculative_draft_tokens": 1,
        "speculative_draft": ("recursive" if draft_refusal(model_id) is None
                              else None),
        "acceptance_rate": SPEC_ACCEPTANCE_DEFAULT,
        "selection_mode": "theoretical_only",
    })


def _layoutLawsOff(item: Tuple[str, List[str], float, dict, dict],
                   gallery: bool, walked: Mapping[str, Any]
                   ) -> Optional[dict]:
    """`item`'s laws (`_layout_laws` with `gallery`, else `_layout_law`) off
    `walked` — the same producer's answer for the same layout on cards of
    another environment — where every law of it is right on `item`'s cards
    (`sol_law.servingLawOnCards`: its content, these cards' facts, no walk).
    None where one is not, or `walked` serves nothing (walk it)."""
    model_id, cards, fraction, precision, parallel = item
    cfg = (parallel if isinstance(parallel, ParallelConfig)
           else ParallelConfig.from_dict(parallel))
    if not _served(walked):
        return None
    plain = {k: v for k, v in walked.items() if k != "speculating"}
    nested = walked.get("speculating")
    request = _layout_request(model_id, cards[0], fraction, precision,
                              cfg.to_dict())
    environment = resolve_estimate_environment(request)
    onCards = functools.partial(
        servingLawOnCards, gpu_sku=cards[0],
        outputTokens=GALLERY_OUTPUT_TOKENS, capacityCards=cards,
        capacityContexts=ROUTINE_SEQ_LENS)
    if not gallery:
        return onCards(plain, environment)
    capacity = servingLawCapacity(
        environment, gpu_sku=cards[0], parallel=cfg, capacityCards=cards,
        capacityContexts=ROUTINE_SEQ_LENS)
    speculating = resolve_estimate_environment(
        _speculatingRequest(request, model_id))
    if nested is None:
        # Plain decode rests on the speculating walk (`_plainAsks`).
        return onCards(plain, speculating, publicCapacity=capacity)
    law = onCards(plain, environment)
    drafted = onCards(nested, speculating, publicCapacity=capacity)
    if law is None or drafted is None:
        return None
    return {**law, "speculating": drafted}


def _plainAsks(law: Mapping[str, Any]) -> bool:
    """Whether a speculating walk leaves out a public plain-decode point
    (`outside`, as its producer found it) that fixing the verify width
    brings in: every dependency that point takes otherwise reads the width
    alone. A point a batch dependency leaves out is no plain-decode walk's
    either (stage 1b)."""
    width = {Workload.symbols()["s_verify"].name}
    plain = measureView(0, False)
    return any(view == plain and all(
                   Dependency.from_json(d).variables() <= width
                   for d in refused)
               for view, _context, _batch, refused
               in law["phases"]["decode"]["outside"])


def draft_refusal(model_id: str) -> Optional[str]:
    """Why the model's frontier has no speculative view (it drafts with
    no MTP stack, `SpeculativeDraft.refusal`), or None when it has one."""
    resolved = _resolve_one(model_id)[1]
    if resolved is None:
        return "no spec resolves for this model"
    return SpeculativeDraft.refusal(Program.of(resolved))


def _restamp_layout(walked: dict, gpu_sku: str, cfg: ParallelConfig,
                    walk_key: Optional[ServingWalkKey] = None,
                    view: Optional[FrontierView] = None,
                    recordDigest: str = "unverified-record",
                    speculatingDigest: str = "unverified-record") -> dict:
    """One layout's serving law on `gpu_sku`, one of the bundle's
    cards: `{"theory": [point…], "draft_errors": […]}` — each point served
    on the card, its decode step as a function of the floors there, and its
    step at every K: the verify alone (`target`) and, for a model with an
    MTP draft, with the draft counted (`draft`) — or the walk's refusal or
    error, said on this card."""
    if walked.get("schema") == walkRecordSchema:
        card = Card.of(gpu_sku)
        view = (view if view is not None else FrontierView(gpu_sku)).entry_view()
        layoutStarted = time.perf_counter()

        theory: List[dict] = []
        draftErrors: List[dict] = []
        byPoint: Dict[Tuple[str, int], dict] = {}
        label = layout_label(cfg)
        measureRecord = (StepLawKey.of_layout(walk_key, cfg).record_name
                         if walk_key is not None else None)

        def rows(record: dict, *, draft_tokens: int = 0,
                 count_draft: bool = False,
                 digest: str = recordDigest) -> list[list[dict | None]]:
            if walk_key is None:
                return servingLawPoints(
                    record, card=card, contexts=list(GALLERY_SEQ_LENS),
                    decodeBatches=[point["decode_batch_size"]
                                   for point in FRONTIER_BATCH_GRID],
                    outputTokens=GALLERY_OUTPUT_TOKENS, prefillBatches=1,
                    prefixCached=0,
                    draftTokens=draft_tokens, countDraft=count_draft,
                    acceptanceRate=SPEC_ACCEPTANCE_DEFAULT,
                    pricing=view.pricing,
                    servedOnly=True, floorForms=True)
            request = view.servingLawRequest(
                walk_key, record["parallel"], draft_tokens=draft_tokens,
                count_draft=count_draft)
            return projectServingLawPoints(
                record, request, floorForms=True, publicEnvelope=True,
                recordDigest=digest)

        def form(served: dict) -> dict:
            """The point's decode step as a function of the floors, moved
            off its decode phase onto the point (`_theory_item`)."""
            return served["phases"]["decode"].pop("floors")

        def routedForm(served: dict) -> dict:
            """The routed-exchange share of that step, as its own function
            of the same floors (`overlap_time`)."""
            return served["phases"]["decode"].pop("routedFloors")

        def combineForm(served: dict) -> dict:
            """The combine leg of that routed share, SBO's own hook."""
            return served["phases"]["decode"].pop("combineFloors")

        def stageTerms(served: dict) -> dict:
            """The overlap-stage term indices of that step."""
            return served["phases"]["decode"].pop("stageTerms")

        def stageCommTerms(served: dict) -> dict:
            """Which of those terms are communication, by stage."""
            return served["phases"]["decode"].pop("stageCommTerms")

        def cpCommTerms(served: dict) -> dict:
            """Which attention terms are Ulysses CP communication."""
            return served["phases"]["decode"].pop("cpCommTerms")

        try:
            points = rows(walked)
        except Exception as e:
            logger.warning("gallery frontier law for %s on %s failed: %s",
                           label, gpu_sku, e)
            return {"error": str(e)}
        for seq, row in zip(GALLERY_SEQ_LENS, points, strict=True):
            for batchPoint, served in zip(FRONTIER_BATCH_GRID, row, strict=True):
                if served is None:
                    continue
                if not point_served(
                        max_batch_per_gpu=served["max_batch_per_gpu"],
                        beyond_max_context=served["beyond_max_context"],
                        requests=batchPoint["decode_batch_size"] or 1):
                    continue
                seen = byPoint.get((str(seq), served["phases"]["decode"]["batch"]))
                if seen is not None:
                    if batchPoint["key"] != "max":
                        continue
                    # A `max` rung that coincides with a `bN` rung is that
                    # point once, named by the display alias readers filter on.
                    theory.remove(seen)
                item = _theory_item(
                    str(seq), cfg, str(batchPoint["key"]), served,
                    measureRecord, form(served), routedForm(served),
                    combineForm(served), stageTerms(served),
                    stageCommTerms(served), cpCommTerms(served))
                theory.append(item)
                byPoint[(str(seq), served["phases"]["decode"]["batch"])] = item
        # A layout no card serves has no point a draft could extend; its K
        # projections are absent, not errors, and are not priced at all.
        # Every K is read off the speculating walk (`_layout_law`) with the
        # verify alone; a model with an MTP draft also with it counted.
        # The law every K is read off: the speculating walk kept beside a
        # plain decode walked at width 1, or the one law when it answers
        # every K itself (`_layout_laws`); and the record its measures are
        # read from (`_measureReader`).
        separate = not _answersEveryK(walked)
        speculating = ((walked.get("speculating") or {}) if separate
                       else walked)
        speculatingRecord = (
            None if walk_key is None or not _speculates(speculating)
            else StepLawKey.of_layout(walk_key, cfg).speculating_record_name
            if separate else measureRecord)
        stepViews = ([(k, False) for k in SPEC_DRAFT_TOKENS]
                     + ([(k, True) for k in SPEC_DRAFT_TOKENS]
                        if speculating.get("speculative") else [])
                     if theory else [])
        for k, countDraft in stepViews:
            textK = str(k)
            try:
                if "schema" not in speculating:
                    raise ValueError(
                        speculating.get("error") or speculating.get("refused")
                        or "the layout has no speculating walk")
                draftPoints = rows(speculating, draft_tokens=k,
                                   count_draft=countDraft,
                                   digest=(speculatingDigest if separate
                                           else recordDigest))
            except Exception as exc:
                draftErrors.append({
                    "layout": label, "draft_tokens": k,
                    "count_draft": countDraft, "error": str(exc),
                })
                continue
            for seq, row in zip(GALLERY_SEQ_LENS, draftPoints, strict=True):
                for batchPoint, served in zip(FRONTIER_BATCH_GRID, row,
                                              strict=True):
                    if served is None:
                        continue
                    if not point_served(
                            max_batch_per_gpu=served["max_decode_batch_per_gpu"],
                            beyond_max_context=served["beyond_max_context"],
                            requests=batchPoint["decode_batch_size"] or 1):
                        continue
                    batch = served["phases"]["decode"]["batch"]
                    stepForm = form(served)
                    stepRoutedForm = routedForm(served)
                    stepCombineForm = combineForm(served)
                    item = byPoint.get((str(seq), batch))
                    if item is None:
                        # A batch only the draft's capacity admits: a
                        # K-step point, with no plain step (`_at_view`).
                        item = _theory_item(
                            str(seq), cfg,
                            ("max" if batch == max_batch_rung(
                                served["max_decode_batch_per_gpu"])
                             else _batch_key(batch)),
                            served,
                            None, None, None, None,
                            stageTerms(served), stageCommTerms(served),
                            cpCommTerms(served))
                        theory.append(item)
                        byPoint[(str(seq), batch)] = item
                    item.setdefault(_stepForms(countDraft), {})[textK] = stepForm
                    item.setdefault(
                        _routedStepForms(countDraft), {})[textK] = stepRoutedForm
                    item.setdefault(
                        _combineStepForms(countDraft), {})[textK] = stepCombineForm
                    if speculatingRecord is not None:
                        item["speculatingRecord"] = speculatingRecord
        return {
            "theory": theory,
            "draft_errors": draftErrors,
            "timings": {"layout_s": time.perf_counter() - layoutStarted},
        }
    # The walk's own answer for a layout it does not deploy: a refusal, an
    # error, or a dtype the card lists no peak for — said on this card.
    if "refused" in walked or "error" in walked:
        return {k: walked[k] for k in ("refused", "error") if k in walked}
    if "no_peak" in walked:
        return {"error": str(NoPeakForDtype(gpu_sku, *walked["no_peak"]))}
    raise ValueError(
        f"{layout_label(cfg)}: not a {walkRecordSchema} record "
        f"(schema {walked.get('schema')!r})")


def _restamp(model_id: str, walk: dict, gpu_sku: str,
             view: Optional[FrontierView] = None) -> dict:
    """A model's frontier entry on `gpu_sku` off its environment's bundle
    (one serving-law record per layout any card of the bundle prices): the
    layouts a Gallery view of this card DRAWS (`viewLayoutsByCard`, the
    plan's `drawLayouts`), each priced on it (`_restamp_layout`) and folded
    (`_fold`). No walk.

    Not `layoutsByCard`: that is what the bundle HOLDS, which for a warm's
    walk is the environment's full set — the ladder's rungs past the
    Gallery's frontier included. Pricing those into the entry gave the warm
    and a cold request two different entries under one entry key."""
    walked: Dict[str, dict] = {}
    digests: Dict[str, str] = {}
    for w in walk["layouts"]:
        layout = json.dumps(w["parallel"], sort_keys=True)
        walked[layout] = w["walk"]
        digests[layout] = (str(w.get("recordDigest", "unverified-record")),
                           str(w.get("speculatingDigest",
                                     "unverified-record")))
    layouts = [ParallelConfig.from_dict(p)
               for p in walk["viewLayoutsByCard"][gpu_sku]]
    walk_key = (None if view is None else
                _Stored(model_id, _resolve_one(model_id)[2]).serving_key(view))
    results = [_restamp_layout(
                   walked[json.dumps(cfg.to_dict(), sort_keys=True)],
                   gpu_sku, cfg, walk_key, view,
                   recordDigest=digests[
                       json.dumps(cfg.to_dict(), sort_keys=True)][0],
                   speculatingDigest=digests[
                       json.dumps(cfg.to_dict(), sort_keys=True)][1])
              for cfg in layouts]
    entry = _fold(model_id, layouts, results)
    if walk_key is not None:
        entry["_measurePool"] = walk_key.identity.key
    # Why a speculative view draws nothing for this model (no MTP draft).
    entry["draft_unavailable"] = draft_refusal(model_id)
    return entry


def _fold(model_id: str, layouts: List[ParallelConfig], results: List[dict]) -> dict:
    """A model's frontier entry from its layouts' points: the frontier at
    each context, what each layout answered, and every layout's failed
    speculative K (`draft_errors`)."""
    summary: List[dict] = []
    theory: List[dict] = []
    draft_errors: List[dict] = []
    for cfg, res in zip(layouts, results, strict=True):
        row: Dict[str, Any] = {"layout": layout_label(cfg), "parallel": cfg.to_dict()}
        if "theory" in res:
            row["points"] = len(res["theory"])
            theory.extend(res["theory"])
            draft_errors.extend(res.get("draft_errors") or [])
        else:
            row.update({k: res[k] for k in ("refused", "error") if k in res})
        summary.append(row)
    failed = [r for r in summary if "error" in r]
    layoutTimings: Dict[str, float] = {}
    for res in results:
        for key, value in (res.get("timings") or {}).items():
            layoutTimings[key] = layoutTimings.get(key, 0.0) + value
    return {
        "model_id": model_id,
        "layouts": summary,
        "_theory": theory,
        "_draft_errors": draft_errors,
        "_measure_timings": layoutTimings,
        # Every layout failing (not refused) is the model's failure.
        "error": (failed[0]["error"] if failed and len(failed) == len(summary)
                  else None),
    }


def _frontier_scope() -> Tuple[Any, str]:
    """The shared rows' scope, or `none` / `unavailable` when there is
    nothing to fold."""
    try:
        scope = _measure_lookup.resolve_scope(reads=True, owner=None)
    except MeasurementsUnavailable:
        return NO_MEASUREMENTS, "unavailable"
    return scope, ("reads" if scope.reads else "none")


def _public_entry(entry: dict) -> dict:
    """The entry without what each view reads its own part of (`_theory`,
    `_draft_errors`)."""
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _at_view(item: dict, view: FrontierView,
             fold: Optional[Mapping[str, Any]] = None) -> Optional[dict]:
    """A theory point with its decode step under the view: the step as a
    function of the two floors (`FloorForm`) — the plain step's, or with
    K drafted tokens the speculative step's at that K — at the view's
    floors, the one place a view's floors enter a frontier; the tokens a
    step keeps at the view's acceptance (`phases.step_tokens`), and its
    throughput off those (`phases.phase_throughput`, the estimate's own
    reading). The decode binding is the one owner of which step a stored
    point is (`speculative_draft_tokens`): None when the point has no step
    at the view's K (its projection failed, `draft_errors`), or under
    plain decode for a point stored from a K-step — a batch the draft's
    smaller capacity ceiling admits but plain decode does not. A plain
    point stored without its form is not an entry of this schema.

    `fold` is what the measured fold said of the point's step at the view's
    K (`_measured_rates`): its measured total, which no floor moves, and the
    partial track (`auto_sweep.blend`) — the measured terms' SOL read off the
    form at the view's floors (`FloorForm.terms_at`)."""
    k, countDraft = view.step()
    sol = item["sol"]
    dec = dict(sol["phases"]["decode"])
    stepForm = _stepForm(item, k, countDraft)
    if stepForm is None:
        return None
    serial = stepForm.at(*view.floors_s())
    stageTerms = item.get("stageTerms")
    stageCommTerms = item.get("stageCommTerms")
    if stageTerms:
        stageTimes = {
            stage: stepForm.terms_at(*view.floors_s(), terms)
            for stage, terms in stageTerms.items()
        }
        stageCommTimes = {
            stage: stepForm.terms_at(*view.floors_s(), terms)
            for stage, terms in (stageCommTerms or {}).items()
        }
        cpCommTime = stepForm.terms_at(
            *view.floors_s(),
            (item.get("cpCommTerms") or {}).get("attention", ()))
        routed = (stageTimes.get("routed_dispatch", 0.0)
                  + stageTimes.get("routed_combine", 0.0))
        combine = stageTimes.get("routed_combine", 0.0)
        overlap = view.pricing.overlap.apply(
            serial, routed, combine=combine,
            stages=stageTimes, stage_comm=stageCommTimes,
            cp_comm=cpCommTime)
    else:
        routedForm = _stepRoutedForm(item, k, countDraft)
        routed = (0.0 if routedForm is None
                  else routedForm.at(*view.floors_s()))
        combineForm = _stepCombineForm(item, k, countDraft)
        combine = (0.0 if combineForm is None
                   else combineForm.at(*view.floors_s()))
        overlap = view.pricing.overlap.apply(
            serial, routed, combine=combine)
    dec["t_sol_s"] = overlap["t_sol_s"]
    dec["overlap"] = overlap
    if fold is not None:
        dec["t_measured_s"] = fold["t_measured_s"]
        partial = blend(dec["t_sol_s"],
                        stepForm.terms_at(*view.floors_s(),
                                          _terms(fold["measured_terms"])),
                        fold["measured_part_s"])
        dec["t_partial_s"] = partial["t_s"]
        dec["partial_measured_share"] = partial["measured_share"]
    if k:
        binding = dict(dec["binding"])
        tokens, formula = step_tokens(
            "decode", int(dec["batch"]), binding["tokens_per_step"],
            view.speculation())
        binding.update(effective_tokens_per_step=tokens,
                       effective_tokens_formula=formula,
                       speculative_draft_tokens=k,
                       acceptance_rate=float(view.acceptance_rate))
        dec["binding"] = binding
    # The groups and GPUs the step's own rates were taken over, as the
    # measured fold re-reads them (`batch_sweep.apply_measured`).
    dec["throughput"] = phase_throughput(
        dec, unique_tokens_multiplier=dec["throughput"]["groups"],
        num_gpus=dec["throughput"]["num_gpus"])
    return {**item, "sol": {**sol, "phases": {**sol["phases"], "decode": dec}}}


def _routedStepForms(countDraft: bool) -> str:
    """Where a point keeps the routed share of its K steps (`_stepForms`)."""
    return "routedDraft" if countDraft else "routedTarget"


def _combineStepForms(countDraft: bool) -> str:
    """Where a point keeps SBO's combine leg of its K steps."""
    return "combineDraft" if countDraft else "combineTarget"


def _stepForms(countDraft: bool) -> str:
    """Where a point keeps its K steps: with the draft counted (`draft`) or
    the target's verify alone (`target`) — the pages' two labels."""
    return "draft" if countDraft else "target"


def _stepRoutedForm(item: Mapping[str, Any], k: int,
                    countDraft: bool = False) -> Optional[FloorForm]:
    """The stored point's routed-exchange step at K, beside `_stepForm`."""
    if not k:
        form = item.get("routedFloors")
        return None if form is None else FloorForm.from_json(form)
    form = (item.get(_routedStepForms(countDraft)) or {}).get(str(k))
    return None if form is None else FloorForm.from_json(form)


def _stepCombineForm(item: Mapping[str, Any], k: int,
                     countDraft: bool = False) -> Optional[FloorForm]:
    """The stored point's routed combine leg at K, beside `_stepForm`."""
    if not k:
        form = item.get("combineFloors")
        return None if form is None else FloorForm.from_json(form)
    form = (item.get(_combineStepForms(countDraft)) or {}).get(str(k))
    return None if form is None else FloorForm.from_json(form)


def _stepForm(item: Mapping[str, Any], k: int,
              countDraft: bool = False) -> Optional[FloorForm]:
    """The stored point's step at K = `k` as a function of the floors: the
    plain step's form at 0, its K's otherwise — the verify alone, or with
    the draft counted. None when the point has no such step (a K whose
    projection failed, a model with no draft; under plain decode, a point
    stored from a K-step). A plain point stored without its form is not an
    entry of this schema."""
    if not k:
        if _stepDraftTokens(item["sol"]["phases"]["decode"]):
            return None
        form = item.get("floors")
        if form is None:
            raise ValueError(
                f"frontier point {item.get('label')} at {item.get('seq')} "
                "carries no step form: not a "
                f"{_FRONTIER_SCHEMA} entry")
        return FloorForm.from_json(form)
    form = (item.get(_stepForms(countDraft)) or {}).get(str(k))
    return None if form is None else FloorForm.from_json(form)


def _termMask(terms: Sequence[int]) -> str:
    """Step-term indices as a hex bit mask (bit k set: term k), the compact
    form a fold keeps per point."""
    mask = 0
    for k in terms:
        mask |= 1 << int(k)
    return format(mask, "x")


def _terms(mask: str) -> List[int]:
    """`_termMask` read back."""
    value = int(mask, 16)
    return [k for k in range(value.bit_length()) if value >> k & 1]


def _stepDraftTokens(dec: Mapping[str, Any]) -> int:
    """The decode binding's K: the one statement of whether a step drafts."""
    return int((dec.get("binding") or {}).get("speculative_draft_tokens") or 0)


def _view_scope(view: FrontierView) -> Tuple[Any, str]:
    """The measurement scope a view's measured track reads, and its state:
    the shared rows' (`_frontier_scope`); a speculative view reads the K-aware
    measure table its record carries. A request reads it once and draws every
    model under it (`build_frontier`)."""
    return _frontier_scope()


#: `(scope, state)` of `_view_scope`, as one request read it.
Track = Tuple[Any, str]


def _labelled(drawing: dict, state: str) -> dict:
    """A drawing of no measured rates under the track state it is served
    with: "unavailable" draws exactly what "none" does (`_draw` reads no
    rates for either), so one drawing serves both."""
    if drawing["measured_track"]["state"] == state:
        return drawing
    return {**drawing, "measured_track": {"state": state}}


def _measureRecordOf(point: Mapping[str, Any],
                     view: FrontierView) -> Optional[str]:
    """The pool record a point's measures under `view` are read from: that
    view's table (`walkRecords`) of the law that answers it — plain
    decode's (`measureRecord`), or at K the speculating one
    (`speculatingRecord`, the same law when it answers every K)."""
    law = point.get("speculatingRecord" if view.step()[0]
                    else "measureRecord")
    return (None if law is None else
            measureViewRecordName(law, measureView(*view.step())))


def _measureReader(core: dict, gpu_sku: str, view: FrontierView,
                   timings: Optional[Dict[str, Any]] = None) -> Callable[
                       [int, dict], Optional[dict]]:
    """Read points' measures from the canonical records they name.

    The entry carries only a record name per point and the pool bundle's key;
    the records' deduplicated key tables remain their one copy. Each record is
    read and projected once per fold. No `PointMeasure` is materialized per
    Gallery point: the fold reads the record's point × term matrix.
    """
    timings = {} if timings is None else timings
    bundle = core.get("_measurePool")
    wanted: Dict[str, List[Tuple[int, int, int, bool]]] = {}
    for point in core.get("_theory") or []:
        name = _measureRecordOf(point, view)
        at = _at_view(point, view)
        if at is None:
            continue
        dec = at["sol"]["phases"]["decode"]
        if _stepDraftTokens(dec) != int(view.draft_tokens):
            raise MeasurementFoldMismatch(
                f"frontier point {point.get('label')} binds K="
                f"{_stepDraftTokens(dec)}, not the requested K={view.draft_tokens}")
        if name is not None:
            wanted.setdefault(str(name), []).append(
                (int(point["seq"]), int(dec["batch"]), *view.step()))
    if not wanted:
        raise MeasurementFoldMismatch(
            f"the entry has no K={view.draft_tokens} point with a measure record")
    matrices: Dict[str, Any] = {}
    points: Dict[Tuple[str, str, int, int, int, bool], tuple[Any, int]] = {}

    def read(_i: int, point: dict) -> Optional[dict]:
        name = _measureRecordOf(point, view)
        if bundle is None or name is None:
            raise MeasurementFoldMismatch(
                "a frontier point that can be drawn carries no measure record")
        name = str(name)
        dec = point["sol"]["phases"]["decode"]
        if _stepDraftTokens(dec) != int(view.draft_tokens):
            raise MeasurementFoldMismatch(
                f"frontier point {point.get('label')} binds K="
                f"{_stepDraftTokens(dec)}, not the requested K={view.draft_tokens}")
        at = (name, gpu_sku, int(point["seq"]), int(dec["batch"]),
              *view.step())
        if at not in points:
            if name not in matrices:
                started = time.perf_counter()
                stored = sharedSolPool.record(str(bundle), name)
                timings["measure_record_read_s"] = (
                    timings.get("measure_record_read_s", 0.0)
                    + time.perf_counter() - started)
                timings["measure_records"] = len(matrices) + 1
                if stored is None:
                    raise MeasurementFoldMismatch(
                        f"the serving-law record {name} is not readable")
                # A pool record is `{parallel, walk}`; the law is its walk.
                record = stored.get("walk", stored)
            started = time.perf_counter()
            try:
                matrix = servingMeasureMatrix(
                    record, card=Card.of(gpu_sku),
                    points=wanted.get(name) or [])
            except (KeyError, ValueError) as e:
                raise MeasurementFoldMismatch(
                    f"record {name} has no measure at {gpu_sku}: {e}"
                ) from e
            timings["measure_point_read_s"] = (
                timings.get("measure_point_read_s", 0.0)
                + time.perf_counter() - started)
            matrices[name] = matrix
            for coordinates, row in matrix.point_rows.items():
                points[(name, gpu_sku, *coordinates)] = (matrix, row)
        matrix = matrices[name]
        matrix, row = points[at]
        return {"matrix": matrix, "row": row, "terms": [],
                "phase": "decode"}

    read.timings = timings
    return read


def _measured_rates(core: dict,
                    measureAt: Callable[[int, dict], Optional[dict]],
                    view: FrontierView,
                    scope: Any) -> dict:
    """What the measured fold (`batch_sweep.measure_points`) says of each
    point's step at the view's K under `scope`, by the point's index in the
    entry (`rates`): its measured total (`t_measured_s`, None unless every
    term is measured), which step terms are measured (`measured_terms`, a
    `_termMask`) and the formula's share of them (`measured_part_s`) — and
    its decode coverage (`coverage`, `_PointCoverage`). K selects this
    view's measure table; no floor and no acceptance moves any of these, so
    every view at that K reads them, and the view's floors and acceptance
    enter where it draws (`_at_view`)."""
    index: List[int] = []
    items: List[dict] = []
    timings: Dict[str, Any] = {}
    for i, t in enumerate(core.get("_theory") or []):
        at = _at_view(t, view)
        if at is None:
            continue
        m = measureAt(i, at)
        if m is None:
            raise MeasurementFoldMismatch(
                f"frontier point {t.get('label')} has no K={view.draft_tokens} measure")
        index.append(i)
        items.append({"sol": copy.deepcopy(at["sol"]),
                      "measures": {"decode": m}})
    timings["measure_points"] = len(items)
    total = time.monotonic()
    if items:
        measure_points(items, selection_mode=_GALLERY_SELECTION,
                       measurement_scope=scope, timings=timings,
                       blend_terms=True)
    timings["total_s"] = time.monotonic() - total
    rates: Dict[str, dict] = {}
    coverage = _PointCoverage()
    for i, item in zip(index, items, strict=True):
        dec = item["sol"]["phases"]["decode"]
        if "measured_terms" not in dec:
            raise MeasurementFoldMismatch(
                f"the fold stated no measured terms for point {i}")
        # The form's terms are the measured formula's, by index: the step's
        # (or, at plain decode of a record that carries a draft, its terms
        # past the plain step's weigh 0 and are not stored). A form with a
        # term past the formula's is another step — refused here, where a
        # mismatch is an engine error the drawing survives, not at draw.
        terms = int(dec["total_rows"])
        stepForm = _stepForm(core["_theory"][i], *view.step())
        if (stepForm is None or stepForm.width < terms
                or any(k >= terms for k in stepForm.index)):
            raise MeasurementFoldMismatch(
                f"frontier point {i}: its step form is not over the "
                f"measured formula's {terms} terms")
        rates[str(i)] = {"t_measured_s": dec.get("t_measured_s"),
                         "measured_terms": _termMask(dec["measured_terms"]),
                         "measured_part_s": dec["measured_part_s"]}
        coverage.add(i, dec["coverage"])
    timings.update(getattr(measureAt, "timings", {}))
    return {"rates": rates, "coverage": coverage.to_json(),
            "timings": timings}


class _PointCoverage:
    """Each folded point's decode coverage (`MeasuredTrack.coverage`) as
    the measured rates keep it: `[measured, total, key indices]` per point,
    each non-measured key named once for the entry (`keys`: `[state, key]`,
    or `[state, key, reason]` when declined). A model's points share most of
    their keys, so each is kept once rather than once per point: DeepSeek-V3
    on H100 has 2,545 of them (~231 KB) and the per-point index lists
    ~69 KB. Kept exact rather than grouped by op signature (~30 KB), because
    what the panel lists is the shape to measure next."""

    def __init__(self) -> None:
        self.keys: List[list] = []
        self.index: Dict[tuple, int] = {}
        self.points: Dict[str, list] = {}

    def add(self, i: int, cov: dict) -> None:
        held: List[int] = []
        for name, items in (cov.get("states") or {}).items():
            for it in items:
                k = ((name, it["key"], it["reason"]) if name == DECLINED
                     else (name, it))
                if k not in self.index:
                    self.index[k] = len(self.keys)
                    self.keys.append(list(k))
                held.append(self.index[k])
        self.points[str(i)] = [cov["measured"], cov["total"], held]

    def to_json(self) -> dict:
        return {"keys": self.keys, "points": self.points}


def frontier_coverage(points: List[list], keys: List[list]) -> dict:
    """How much of one context's SOL frontier Kernel Bench has measured,
    from each frontier point's folded coverage (`_PointCoverage`:
    `[measured, total, key indices]` into `keys`): how many points, how
    many are fully measured (those draw a measured point), the best point's
    `{measured, total}` and the median share of rows measured, and per
    state of a row not measured (`auto_sweep.STATES`) how many distinct
    keys are in it and the `COVERAGE_KEYS_LISTED` most needed, each with
    how many frontier points need it — what to measure next. A key names
    one physical shape, so a model's frontier misses hundreds (DeepSeek-V3
    on H100: 142–279 per context): the list is cut, the count is not."""
    shares = [m / t for m, t, _ in points if t]
    best = max(points, key=lambda p: p[0] / p[1] if p[1] else 0.0, default=None)
    needed: Dict[str, Dict[tuple, int]] = {}
    for _m, _t, held in points:
        for k in held:
            state, *rest = keys[k]
            by_key = needed.setdefault(state, {})
            by_key[tuple(rest)] = by_key.get(tuple(rest), 0) + 1
    states: Dict[str, dict] = {}
    for name in STATES:
        if name not in needed:
            continue
        rows = sorted(needed[name].items(), key=lambda kv: (-kv[1], kv[0]))
        states[name] = {"keys": len(rows), "top": [
            {"key": k[0], **({"reason": k[1]} if name == DECLINED else {}), "points": n}
            for k, n in rows[:COVERAGE_KEYS_LISTED]]}
    return {
        "points": len(points),
        "complete": sum(1 for m, t, _ in points if t and m == t),
        "best": None if best is None else {"measured": best[0], "total": best[1]},
        "median": statistics.median(shares) if shares else None,
        **({"states": states} if states else {}),
    }


def _draw(core: dict, view: FrontierView, state: str,
          rates: Optional[dict]) -> dict:
    """A model's entry drawn under `view`: every theory point at the view's
    floors and draft (`_at_view`), the SOL frontier through them, and the
    measured one through the points' measured rates (`_measured_rates`,
    None when the track reads none), and how much of each context's SOL
    frontier Kernel Bench covers (`measured_track.coverage`,
    `frontier_coverage`; only when the track reads). Under a draft, the
    layouts whose step at that K failed, with why (`draft_errors`; none
    under plain decode). The entry is not mutated."""
    out = _public_entry(core)
    out["draft_errors"] = [e for e in core.get("_draft_errors") or []
                           if view.draft_tokens
                           and (e["draft_tokens"], e["count_draft"])
                           == view.step()]
    out["measured_track"] = {"state": state}
    records: list[CloudRecord] = []
    # The entry index each drawn point was read off, for its coverage.
    for i, point in enumerate(core.get("_theory") or []):
        coordinates = point_coordinates(
            parallel=ParallelConfig.from_dict(point["parallel"]),
            gpu_sku=view.gpu_sku, context=int(point["seq"]),
            batch_key=point.get("batch_key", "max"),
            draft_tokens=int(view.draft_tokens),
            acceptance=float(view.acceptance_rate), ep_load_factor=1.0)
        item = _at_view(point, view,
                        (rates or {}).get("rates", {}).get(str(i)))
        if item is None:
            records.append(CloudRecord.unanswered(
                coordinates, "layout",
                "this layout has no step at the view's draft width",
                token=i))
            continue
        dec = item["sol"]["phases"]["decode"]
        records.append(CloudRecord(
            coordinates=coordinates,
            estimate={"phases": {"decode": dec}},
            token=i))

    cloud = produce_cloud(records)

    def fronts(track: str) -> Dict[str, List[dict]]:
        """The one `frontier_view`, one line per context: the best any ONE
        of the model's deployments reaches at each interactivity
        (`frontier.line_front`), which rides their batch curves and bends
        where two of them hand over — not a front over all their points,
        whose chords join rungs of two deployments nobody runs between."""
        drawn = frontier_view(cloud.points, dims=POINT_DIMS, fix={},
                              group_by=["context"], track=track)
        answer = {str(seq): [] for seq in GALLERY_SEQ_LENS}
        for series in drawn["series"]:
            answer[str(series["group"]["context"])] = series["frontier"]
        return answer

    out["frontier"] = fronts("sol")
    out["frontier_measured"] = fronts("measured")
    out["frontier_partial"] = fronts("partial")
    if state == "reads":
        cov = rates["coverage"]
        out["measured_track"]["timings"] = rates.get("timings") or {}
        out["measured_track"]["timings"].update(
            core.get("_measure_timings") or {})
        # Coverage is a rung's: it counts the rows a priced point is made
        # of. A line of a whole context is the best any one deployment
        # reaches (`frontier.line_front`), so it also bends where two of
        # them hand over — those vertices are no point of the cloud and
        # have no rows to measure.
        out["measured_track"]["coverage"] = {
            sk: frontier_coverage([_point_coverage(cov, cloud.tokens[id(p)],
                                                   core)
                                   for p in pts if not p.get("interpolated")],
                                  cov["keys"])
            for sk, pts in out["frontier"].items()}
    return out


class MeasurementFoldMismatch(ValueError):
    """A kept SOL entry and the current measurement fold disagree on points.

    This is an engine bug, not a lake state: the SOL drawing remains valid,
    but the degraded measured drawing is neither cached nor labelled as if
    Kernel Bench had been unreadable.
    """


def _point_coverage(cov: dict, i: int, core: dict) -> list:
    """Frontier point `i`'s folded coverage. A point the fold had no
    measure for would carry the walk's unread coverage — no row in any
    state — which is not a coverage of zero: refused rather than counted
    as one."""
    got = cov["points"].get(str(i))
    if got is None:
        t = core["_theory"][i]
        decode = t["sol"]["phases"]["decode"]
        raise MeasurementFoldMismatch(
            f"frontier point {t['label']} at {t['seq']} "
            f"batch {decode.get('batch')} (K={_stepDraftTokens(decode)}) "
            "has no decode measure to fold")
    return got


def _rates_cover(core: dict, rates: dict, view: FrontierView) -> bool:
    """Whether a rates entry folds every point of this view.

    A draft-only capacity point is a K-step stored for K views; its binding
    is the one statement of which step it is, and the requested view is the
    only obligation of its measured rates.
    """
    try:
        coverage = rates.get("coverage") or {}
        for i, point in enumerate(core.get("_theory") or []):
            at = _at_view(point, view)
            if at is None:
                continue
            decode = at["sol"]["phases"]["decode"]
            if _stepDraftTokens(decode) == int(view.draft_tokens):
                _point_coverage(coverage, i, core)
    except (MeasurementFoldMismatch, KeyError, TypeError):
        return False
    return True


class _Stored(NamedTuple):
    """Where one model's frontier is kept under one walk (`FrontierView.
    walk_parts`) — its entry in `_FRONTIER`, and what views read off it in
    `_FRONTIER_VIEWS` — or nowhere, for a
    model with no `result_version`."""
    model_id: str
    version: Optional[str]

    def _key(self, kind: str, parts: List[Any], scope: Any,
             schema: str = _FRONTIER_SCHEMA) -> str:
        return of_render(kind, self.version, [schema, self.model_id,
                                              *parts], scope).key

    def serving_key(self, view: FrontierView) -> Optional[ServingWalkKey]:
        """The key of this model's serving-walk bundle for the view's card's
        environment, built of the view's own facts (`FrontierView.
        walk_facts`; `ServingWalkKey.of_card` — the one place a card enters
        a projection key) — None for a view whose facts are not the
        producer's: only those bundles are kept, so such a view names none
        and no caller has to remember to ask (`keeps_walk`)."""
        if not view.keeps_walk():
            return None
        return ServingWalkKey.of_card(
            self.version, model=self.model_id,
            card=Card.of(view.gpu_sku), facts=view.walk_facts())

    def walk_identity(self, view: FrontierView):
        """The shared identity of this model's serving-walk bundle for the
        view's card's environment (`serving_key`), or None where the view
        names none."""
        key = self.serving_key(view)
        return None if key is None else key.identity

    def keep_walk(self, view: FrontierView, walk: dict,
                  traces: Optional[List[Any]] = None) -> bool:
        """Keep a model's bundle, when the view's is the kept one; each
        layout's record with the trace of the job that walked it (`traces`,
        in layout order)."""
        walk_key = self.serving_key(view)
        if not self.version or walk_key is None:
            return False
        perLayout = [walkRecords(walk_key, item["parallel"], item["walk"])
                     for item in walk["layouts"]]
        # The manifest states the bundle's cards and what a Gallery view
        # draws; which layouts it HOLDS is the records' own answer.
        drawnByCard = walk["viewLayoutsByCard"]
        records = [record for layout in perLayout for record in layout]
        wrote = sharedSolPool.write(
            walk_key.identity, records,
            traces=({name: trace
                     for layout, trace in zip(perLayout, traces, strict=True)
                     for name, _record in layout}
                    if traces is not None else None),
            metadata={
                "cards": list(walk["cards"]),
                "viewLayoutsByCard": drawnByCard,
                "contexts": list(GALLERY_SEQ_LENS),
                "facts": ServingWalkFacts.producer().to_json(),
                "recordSchema": walkRecordSchema,
            })
        if not wrote:
            return False
        # The fresh walk and a later pool reader must name the same projected
        # rows. Attach the digests the pool just wrote before the entry is
        # priced from the in-memory records.
        for item in walk["layouts"]:
            step = StepLawKey.of_layout(walk_key, item["parallel"])
            for field, name in (("recordDigest", step.record_name),
                                ("speculatingDigest",
                                 step.speculating_record_name)):
                digest = sharedSolPool.record_digest(
                    walk_key.identity.key, name)
                if digest is not None:
                    item[field] = digest
        return True

    def shared_walk(self, view: FrontierView) -> Optional[dict]:
        """The kept bundle from the local SOL pool, or None on any miss.

        The pool's manifest carries the non-record walk plan. Records are
        read one layout at a time; only the model's walk being drawn enters
        objects, not every model in the pool.
        """
        walk_key = self.serving_key(view)
        if walk_key is None:
            return None
        bundle_key = walk_key.identity.key
        manifest = sharedSolPool.manifest(bundle_key)
        if not walkManifestIsValid(manifest):
            return None
        metadata = manifest.get("metadata") or {}
        # A canonical bundle holds every public layout (Gallery's frontier ∪
        # Scaling's ladder). The Gallery draws its own subset, which every
        # producer states (`viewLayoutsByCard`, part of a valid manifest).
        galleryLayouts = metadata["viewLayoutsByCard"]
        if view.gpu_sku not in galleryLayouts:
            return None
        wanted = {(step := StepLawKey.of_layout(walk_key, layout)).record_name:
                  step for layout in galleryLayouts[view.gpu_sku]}
        recordIds = sharedSolPool.recordIds(bundle_key)
        if recordIds is None:
            return None
        layouts = []
        for record_name in recordIds:
            if record_name not in wanted:
                continue
            record = _readWalkRecord(bundle_key, wanted[record_name],
                                     speculating=True)
            if record is None:
                return None
            layouts.append(record)
        if len(layouts) != len(wanted):
            return None                       # a Gallery layout not kept
        # Both facts come off the manifest as they are: what the bundle
        # holds (`layoutsByCard`) and what a view draws
        # (`viewLayoutsByCard`, which `_restamp` prices).
        return {**metadata, "layouts": layouts}

    def entry_key(self, view: FrontierView) -> str:
        """The entry's: under the constant scope `none` (SOL: no
        measurement moves it), under the walk alone (`FrontierView.
        walk_parts`) — not the floors, K or acceptance: each point carries
        its step as a function of the floors, at every K (`entry_view`)."""
        return self._key("gallery-frontier", view.walk_parts(),
                         NO_MEASUREMENTS)

    def steps_key(self, view: FrontierView) -> str:
        """The entry's part a speculative view reads beside it: every
        point's step at the view's K and count (`_splitSteps`), so a view
        parses its own K's forms and no other's."""
        return self._key("gallery-frontier-steps",
                         [*view.walk_parts(), *view.step()], NO_MEASUREMENTS)

    def entry(self, view: FrontierView) -> Optional[dict]:
        """The kept entry as `view` reads it: plain decode's points, and at
        K the part with their step there (`_withSteps`); None on a miss."""
        core = _FRONTIER.get(self.entry_key(view), remote_ok=True)
        if core is None or not view.step()[0]:
            return core
        steps = _FRONTIER.get(self.steps_key(view), remote_ok=True)
        return None if steps is None else _withSteps(core, view, steps)

    def rates_key(self, view: FrontierView, scope: Any) -> str:
        """The measured rates': the selection that picks each key's row
        (`_GALLERY_SELECTION`) is the fold's, and K selects a different
        `PointMeasure` formula. Neither floors nor acceptance move what the
        rates keep (step times and measured terms); a view's enter where it
        draws (`_at_view`)."""
        return self._key("gallery-frontier-measured",
                         [*view.walk_parts(), *view.step(),
                          _GALLERY_SELECTION], scope,
                         _DRAWING_SCHEMA)

    def view_key(self, view: FrontierView, scope: Any, state: str) -> str:
        """The drawing's. A track the lake could not give ("unavailable")
        is the SOL drawing (`_labelled`), kept once under scope `none`
        whatever the outage: a lake that flaps between answering and not
        reads both drawings back, and draws neither again off the entry."""
        if state == "unavailable":
            scope, state = NO_MEASUREMENTS, "none"
        return self._key("gallery-frontier-view",
                         [*view.key_parts(), state, _GALLERY_SELECTION],
                         scope, _DRAWING_SCHEMA)

    def kept(self, view: FrontierView, track: Track) -> Optional[dict]:
        """The drawing kept for `view` under `track`, or None."""
        hit = _FRONTIER_VIEWS.get(self.view_key(view, *track))
        return None if hit is None else _labelled(hit, track[1])

    def drawn(self, view: FrontierView, core: dict,
              track: Optional[Track] = None) -> Optional[dict]:
        """`core` drawn under `view` (`_draw`) and `track` (the request's
        lake answer; read here when not given), its measured rates read off
        the cache or folded from the records the entry names. The drawing is
        kept under the view.

        A fold the lake fails mid-request — its version answered (the view
        reads a measured track) but the rows' lookup did not — draws the
        SOL drawing (`measured_track.state` "unavailable") rather than
        failing the whole frontier. It is kept where every unavailable
        track's is (`view_key`), never under the measured track's: a retry
        the lake answers folds the rates."""
        scope, state = track if track is not None else _view_scope(view)
        rates = None
        if state == "reads":
            key = self.rates_key(view, scope) if self.version else None
            rates = _FRONTIER_VIEWS.get(key) if key else None
            if rates is not None and not _rates_cover(core, rates, view):
                rates = None
            if rates is None:
                try:
                    timings: Dict[str, Any] = {}
                    rates = _measured_rates(
                        core, _measureReader(core, view.gpu_sku, view, timings),
                        view, scope)
                    if rates is None or not _rates_cover(core, rates, view):
                        raise MeasurementFoldMismatch(
                            "the fold did not cover every frontier point")
                except MeasurementsUnavailable as e:
                    logger.warning("gallery frontier: %s: measured track "
                                   "dropped: %s", self.model_id, e)
                    scope, state = NO_MEASUREMENTS, "unavailable"
                except MeasurementFoldMismatch as e:
                    logger.error(
                        "gallery frontier engine bug: %s: measured fold "
                        "did not cover the plain frontier: %s", self.model_id,
                        e, exc_info=e)
                    out = _draw(core, view, "engine_error", None)
                    out["measured_track"]["error"] = str(e)
                    return _labelled(out, "engine_error")
                else:
                    if key:
                        _FRONTIER_VIEWS.put(key, rates)
        out = _draw(core, view, "none" if state == "unavailable" else state,
                    rates)
        if self.version:
            _FRONTIER_VIEWS.put(self.view_key(view, scope, state), out)
        return _labelled(out, state)

    def store(self, view: FrontierView, entry: dict) -> dict:
        """Keep a built entry, and return what `view` reads of it — its
        plain points and its own K's steps, not every K's (`_splitSteps`):
        the job draws with no more of the entry than a reader holds."""
        plain, parts = _splitSteps(entry)
        if self.version:
            # Shareable (no user calibration rows) unless the entry is an
            # error: one box's transient failure must not fan out globally.
            shared = not entry.get("error")
            _FRONTIER.put(self.entry_key(view), plain, remote_ok=True,
                          remote_if=lambda _part: shared)
            for step, steps in parts.items():
                _FRONTIER.put(
                    self.steps_key(view._replace(
                        draft_tokens=step[0], count_draft=step[1])),
                    steps, remote_ok=True, remote_if=lambda _part: shared)
        if not view.step()[0]:
            return plain
        return _withSteps(plain, view,
                          parts.get(view.step()) or _stepsPart(plain, {}, {}, {}))


def _pointsDigest(theory: Sequence[Mapping[str, Any]]) -> str:
    """Which plain points a K part was split off (`_splitSteps`): their
    identities in order, so a part is never put back on another build's
    points (a part and its entry are written apart, `_FRONTIER`)."""
    return hashlib.sha256(json.dumps(
        [[p.get("seq"), p.get("parallel"), p.get("batch_key"),
          ((p.get("sol") or {}).get("phases") or {}).get("decode", {})
          .get("batch")] for p in theory],
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _stepsPart(plain: Mapping[str, Any], steps: dict,
               routedSteps: dict, combineSteps: dict) -> dict:
    """A K part as it is kept: its points' steps by index, their routed
    shares, and the plain points they belong to (`_pointsDigest`)."""
    return {"plain": _pointsDigest(plain.get("_theory") or []),
            "steps": steps, "routedSteps": routedSteps,
            "combineSteps": combineSteps}


def _splitSteps(entry: dict) -> Tuple[dict, Dict[Tuple[int, bool], dict]]:
    """An entry as it is kept: plain decode's points (`_theory`, no K step
    on them), and one part per K and count — each point's step there by
    its index (`_stepForms`). A view reads the first and its own part
    (`_Stored.entry`)."""
    stepForms = {countDraft: (_stepForms(countDraft),
                              _routedStepForms(countDraft),
                              _combineStepForms(countDraft))
                 for countDraft in (False, True)}
    plain = dict(entry)
    plain["_theory"] = []
    steps: Dict[Tuple[int, bool], dict] = {}
    routedSteps: Dict[Tuple[int, bool], dict] = {}
    combineSteps: Dict[Tuple[int, bool], dict] = {}
    for i, item in enumerate(entry.get("_theory") or []):
        plain["_theory"].append({k: v for k, v in item.items()
                                 if k not in {where for triple
                                              in stepForms.values()
                                              for where in triple}})
        for countDraft, (where, routedWhere, combineWhere) in stepForms.items():
            for textK, form in (item.get(where) or {}).items():
                steps.setdefault((int(textK), countDraft), {})[str(i)] = form
            for textK, form in (item.get(routedWhere) or {}).items():
                routedSteps.setdefault(
                    (int(textK), countDraft), {})[str(i)] = form
            for textK, form in (item.get(combineWhere) or {}).items():
                combineSteps.setdefault(
                    (int(textK), countDraft), {})[str(i)] = form
    return plain, {
        step: _stepsPart(plain, forms, routedSteps.get(step, {}),
                         combineSteps.get(step, {}))
        for step, forms in steps.items()}


def _withSteps(core: dict, view: FrontierView, part: dict) -> Optional[dict]:
    """A kept entry's plain points with each one's step at the view's K and
    count put back (`_splitSteps` read back), as `_at_view` reads it; None
    when the part was split off other points (a miss)."""
    if part.get("plain") != _pointsDigest(core.get("_theory") or []):
        return None
    k, countDraft = view.step()
    where, routedWhere, combineWhere = (
        _stepForms(countDraft), _routedStepForms(countDraft),
        _combineStepForms(countDraft))
    steps = part["steps"]
    routedSteps = part.get("routedSteps") or {}
    combineSteps = part.get("combineSteps") or {}
    theory = [
        {**item,
         **({where: {str(k): steps[str(i)]}} if str(i) in steps else {}),
         **({routedWhere: {str(k): routedSteps[str(i)]}}
            if str(i) in routedSteps else {}),
         **({combineWhere: {str(k): combineSteps[str(i)]}}
            if str(i) in combineSteps else {})}
        for i, item in enumerate(core.get("_theory") or [])]
    return {**core, "_theory": theory}


def _read_entry(entry: dict, view: FrontierView) -> dict:
    """A built entry, in hand, drawn under `view` (`_draw`), its measured
    rates folded off its own points' measures. Nothing is kept."""
    return _Stored(entry.get("model_id", ""), None).drawn(view, entry)


def frontier_request_key(view: FrontierView, track: Track) -> str:
    """The identity of one frontier response: the view, the spec generation
    and the measured track it is drawn under (`frontier_track`: the lake's
    scope and its state). Concurrent requests for one view under one lake
    answer join one build, and a response held for a retry
    (`offload.within_deadline`) is only ever served under the track it was
    drawn under: one drawn while the lake was unavailable is not the answer
    once the lake answers, nor one of an older snapshot after a new one."""
    scope, state = track
    return of_render("gallery-frontier-request", spec_generation(),
                     [*view.key_parts(), state], scope).key


async def frontier_track(view: FrontierView) -> Track:
    """The measured track a request for `view` is answered under
    (`_view_scope`), read once per request, before its identity
    (`frontier_request_key`) — one `/internal/bench/version`, off the
    event loop and outside the compute pool (it is a request, not
    compute)."""
    return await asyncio.to_thread(_view_scope, view)


def _kept_drawing(model_id: str, resolved: Any, version: Optional[str],
                  view: FrontierView, track: Track) -> Optional[dict]:
    """What a model under `view` and `track` reads without pricing
    anything: the drawing kept for them, or the drawing of a model no spec
    resolves; None when only pricing answers it."""
    if resolved is None:
        return _draw({"model_id": model_id, "layouts": [],
                      "error": "no spec resolves for this model"},
                     view, "none", None)
    if version is None:
        return None
    return _Stored(model_id, version).kept(view, track)


def _kept_drawings(model_ids: List[str], view: FrontierView,
                   track: Track) -> Dict[str, dict]:
    """Every model of `model_ids` whose drawing `_kept_drawing` reads, by
    id — one job of cache reads alone, so a view already drawn comes back
    whole in one quick job, whatever the pool is pricing."""
    out = {}
    for model_id in model_ids:
        _config, resolved, version = _resolve_one(model_id)
        hit = _kept_drawing(model_id, resolved, version, view, track)
        if hit is not None:
            out[model_id] = hit
    return out


def _frontier_read(model_id: str, view: FrontierView,
                   track: Optional[Track] = None) -> dict:
    """One model under `view` and `track` (the request's lake answer; read
    here when not given), as far as the caches answer it: `{"drawn":
    …}` — the view's drawing kept (`_kept_drawing`), else drawn off the
    kept entry (its named measure records read only when the view's
    measured rates are not kept) — else priced off the model's bundle
    kept for the view's card (`_restamp`) — or `{"walk": plan}`: the cards
    and layouts a bundle walks (`FrontierView.walk_cards`,
    `frontier_layouts_on`, and per card the layouts its frontier
    prices). A whole entry is never read for a view already drawn, and its
    measure records never for floors, K or acceptance.

    Past the kept drawing this prices — a measured fold, a restamp — so it
    is compute: callers run it in a ranked slot (`run_ranked`).
    Runs where the compute runs: what crosses back is the drawing."""
    _config, resolved, version = _resolve_one(model_id)
    stored = _Stored(model_id, version)
    track = track if track is not None else _view_scope(view)
    hit = _kept_drawing(model_id, resolved, version, view, track)
    if hit is not None:
        return {"drawn": hit}
    if version is not None:
        core = stored.entry(view)
        if core is not None:
            drawn = stored.drawn(view, core, track)
            return {"drawn": drawn}
        walk = stored.shared_walk(view)
        if walk is not None and view.gpu_sku in walk["viewLayoutsByCard"]:
            return {"drawn": _keep_and_draw(
                stored, view, _restamp(model_id, walk, view.gpu_sku, view),
                track)}
    try:
        plan = _walk_plan(resolved, view)
    except Exception as e:
        return {"drawn": _draw({"model_id": model_id, "layouts": [],
                                "error": str(e)}, view, "none", None)}
    return {"walk": plan}


def _scalingLayouts(caps: Any, cards: List[str]) -> List[ParallelConfig]:
    """Every layout Scaling's public ladder prices, each once.

    The Gallery's frontier ends at 64 GPUs; the Scaling ladder continues to
    the product bound (`sweep_grid.SWEEP_MAX_GPUS`) in its four canonical
    modes. Every model's bundle holds them — the panel answers for every
    model and every card of the sheet (`_walk_plan`), so there is no bundle
    these rungs are no reader of.
    """
    out = list(frontier_layouts_on(caps, cards))
    for mode in ALL_MODES:
        out += [cfg for _x, cfg in parallel_configs_for_mode(
            mode, caps, x_max=SWEEP_MAX_GPUS) if cfg not in out]
    return out


def _walk_plan(resolved: Any, view: FrontierView) -> dict:
    """What a model's canonical walk for `view` covers.

    `cards` is the view card's environment (`FrontierView.walk_cards`, the
    walk card first): a bundle states facts for one environment's cards, and
    another environment reads its content only where the walk's recorded
    decisions are right there (`sol_data.contentDigest`).

    `layouts` is every layout a READER OF THIS ENVIRONMENT asks for: the
    Gallery frontier's (`frontier_layouts_on`) and the public ladder's
    (`_scalingLayouts`). Both, always — the Scaling panel's series is every
    card of the sheet (`parallel_sweep.DEFAULT_SWEEP_GPUS`) and the
    Gallery's cards are a subset of it, so the panel reads every
    environment there is and no bundle exists that the ladder is no reader
    of. This used to be a caller's flag: the warm asked for the Gallery's
    set in its first stage and the ladder's in its second, and the first
    writer's narrower answer stood — the ladder's layouts were walked and
    dropped every warm, and the panel's top rungs were computed per request
    for want of them.

    `viewLayoutsByCard` is the narrower set a GALLERY VIEW draws, which is
    also what a cold Gallery request walks: a request pays for the page it
    answers, never for the ladder, and the bundle it writes is grown by the
    warm (`sol_pool.SolPool.write`)."""
    cards = view.walk_cards()
    caps = sweep_caps({}, resolved=resolved)
    frontierByCard = {
        sku: [cfg.to_dict() for cfg in frontier_layouts(caps, sku)]
        for sku in cards
    }
    drawn = [cfg.to_dict() for cfg in frontier_layouts_on(caps, cards)]
    layouts = [cfg.to_dict() for cfg in _scalingLayouts(caps, cards)]
    return {"cards": cards,
            "layoutsByCard": {sku: layouts for sku in cards},
            "viewLayoutsByCard": {sku: drawn for sku in cards},
            "galleryLayoutsByCard": frontierByCard,
            "layouts": layouts,
            "drawLayouts": drawn}


def _keep_and_draw(stored: _Stored, view: FrontierView, entry: dict,
                   track: Optional[Track]) -> dict:
    """A model's entry on the view's card kept (`_Stored.store`) and drawn
    under `view` and `track` (the request's one lake answer)."""
    core = stored.store(view, entry)
    return stored.drawn(view, core, track)


def _finish_frontier(model_id: str, view: FrontierView, plan: dict,
                     results: List[dict], layouts: List[dict],
                     track: Optional[Track] = None,
                     traces: Optional[List[Any]] = None) -> dict:
    """A model's layout laws (`_layout_law`, one per layout of `plan`) as its
    environment's bundle, kept (`_Stored.keep_walk`), projected on the view's card
    (`_restamp`), kept and drawn under `view` and `track`. One job, so the
    entry is built, kept and drawn in one process and only the drawing
    crosses back.

    The walk is kept before the card's entry is priced, and per model: a
    build no request waits on any more is cancelled (`offload.UNWATCHED_S`)
    and what it had kept stays kept, so the models it got through are a
    walk every card of the environment reads — including the card the user
    switched to, which is the request that cancelled this one.

    It takes `results` over: once kept and priced, the walks are released,
    so the job draws holding the entry alone."""
    # `layouts` answers ONE question: which layouts this caller walked, so
    # its `results` pair up and the bundle holds those records. What a view
    # DRAWS is the plan's to say (`drawLayouts` / `viewLayoutsByCard`) —
    # with both read off the walked set, the warm (which walks the
    # environment's full set) and a cold request (which walks what the page
    # shows) built two different entries under one entry key, the warm's
    # carrying the ladder's rungs past the Gallery's 64-GPU frontier.
    walked = list(layouts)
    walk = {**plan,
            "layoutsByCard": {sku: walked for sku in plan["cards"]},
            "viewLayoutsByCard": plan["viewLayoutsByCard"],
            "layouts": [{"parallel": p, "walk": r} for p, r in
                        zip(walked, results, strict=True)]}
    stored = _Stored(model_id, _resolve_one(model_id)[2])
    stored.keep_walk(view, walk, traces)
    entry = _restamp(model_id, walk, view.gpu_sku, view)
    # The walks are kept; the job draws holding the entry alone.
    walk.clear()
    results.clear()
    return _keep_and_draw(stored, view, entry, track)


def walkRecords(walk_key: ServingWalkKey, layout: Any,
                result: dict) -> List[Tuple[str, dict]]:
    """The shared pool's records of one layout's walks (`_layout_law`,
    `_layout_laws`), by name: the law that answers plain decode, the
    speculating walk beside it when plain decode is another walk
    (`StepLawKey.speculating_record_name`), and each law's measure tables,
    one record per view (`splitMeasureViews`, `measureViewRecordName`) — a
    fold reads one view's table alone. Each is the shape every reader of an
    environment's bundle opens (`record["walk"]`). Every producer of a bundle record
    builds them here; `_readWalkRecord` is their one reader."""
    step = StepLawKey.of_layout(walk_key, layout)

    def law(name: str, walk: dict) -> List[Tuple[str, dict]]:
        if not _speculates(walk):
            # A refusal or an error, kept as the walk's answer.
            return [(name, walkRecord(layout, walk))]
        kept, views = splitMeasureViews(walk)
        return [(name, walkRecord(layout, kept)),
                *((measureViewRecordName(name, view), walkRecord(layout, table))
                  for view, table in views.items())]

    plain = {k: v for k, v in result.items() if k != "speculating"}
    records = law(step.record_name, plain)
    if "speculating" in result:
        records += law(step.speculating_record_name, result["speculating"])
    return records


def walkRecord(layout: Any, walk: dict) -> dict:
    """One pool record of one walk: the shape every reader of an
    environment's bundle opens (`record["walk"]`)."""
    parallel = (layout.to_dict() if hasattr(layout, "to_dict")
                else dict(layout))
    return {"parallel": parallel, "walk": walk}


def _speculates(walk: Mapping[str, Any]) -> bool:
    """Whether a layout's walk serves (a law, not a refusal or an error)."""
    return walk.get("schema") == walkRecordSchema


def _answersEveryK(walk: Mapping[str, Any]) -> bool:
    """Whether a served law answers the speculative views itself — walked
    at a speculative verify width — or plain decode alone (width 1, the
    number), its speculating walk kept beside it (`_layout_laws`)."""
    return not Workload.walked_as_number("s_verify", int(walk["verifyWidth"]))


def _readWalkRecord(bundle_key: str, step: StepLawKey,
                    speculating: bool) -> Optional[dict]:
    """One layout's walk as `walkRecords` kept it, its speculating walk
    nested back under `speculating` when asked for and plain decode is
    another walk, each record's digest beside it (`recordDigest`,
    `speculatingDigest`); None on any miss. A layout whose law serves
    nothing (a refusal), or answers every K itself, has no speculating walk
    to miss."""
    plain = sharedSolPool.record_with_digest(bundle_key, step.record_name)
    if plain is None:
        return None
    value, digest = plain
    out = {**value, "recordDigest": digest}
    if (speculating and _speculates(value["walk"])
            and not _answersEveryK(value["walk"])):
        spec = sharedSolPool.record_with_digest(
            bundle_key, step.speculating_record_name)
        if spec is None:
            return None
        specValue, specDigest = spec
        out["walk"] = {**value["walk"], "speculating": specValue["walk"]}
        out["speculatingDigest"] = specDigest
    return out


async def keepSharedWalk(model_id: str, gpu_sku: str) -> bool:
    """`keepSharedWalks` for the environment of one card."""
    return bool(await keepSharedWalks(model_id, [gpu_sku]))


async def keepSharedWalks(model_id: str, gpu_skus: List[str]) -> int:
    """`_keptSharedWalks` as one recorded computation
    (`code_trace.provider.recording`): the bundles of the environments of
    `gpu_skus` kept, how many of them are."""
    with recording():
        return await _keptSharedWalks(model_id, gpu_skus)


class _CardBundle:
    """One card environment's canonical bundle of a model, as a producer
    fills it: its key, its plan (every layout any reader of the bundle asks), the
    records it already holds and the ones each layout needs."""

    def __init__(self, model_id: str, gpu_sku: str, resolved: Any,
                 version: str) -> None:
        self.view = FrontierView(gpu_sku)
        self.walk_key = _Stored(model_id, version).serving_key(self.view)
        self.bundle_key = self.walk_key.identity.key
        recordIds = sharedSolPool.recordIds(self.bundle_key)
        # Every layout a reader of the bundle asks: the Gallery's, and with
        # `scaling` the public ladder's past it (`_scalingLayouts`, the
        # featured cohort's).
        self.plan = _walk_plan(resolved, self.view)
        # The layouts a Gallery view of each card draws (`shared_walk`).
        self.viewLayoutsByCard = self.plan["viewLayoutsByCard"]
        self.stepKeys = [StepLawKey.of_layout(self.walk_key, layout)
                         for layout in self.plan["layouts"]]
        # A Gallery layout keeps its speculating walk beside plain decode's
        # (`_layout_laws`); a layout only Scaling's ladder reads has plain
        # decode alone (Scaling reads no speculating walk). Only cards the
        # Gallery actually serves (`GALLERY_GPUS`) need speculating walks; an
        # environment with no Gallery card (A100, RTX-4090, Ascend) is read by
        # Scaling alone and never needs speculative / MTP walks.
        galleryCards = set(GALLERY_GPUS)
        self.galleryNames = {
            StepLawKey.of_layout(self.walk_key, layout).record_name
            for sku, layouts in self.plan["galleryLayoutsByCard"].items()
            if sku in galleryCards
            for layout in layouts}
        self.existing: Dict[str, Any] = {}
        self.traces: Dict[str, Any] = {}
        self.valid = (recordIds is not None and walkManifestIsValid(
            sharedSolPool.manifest(self.bundle_key)))
        self.namesOf: Dict[str, List[str]] = {}
        for key in self.stepKeys:
            plain = self._kept(key.record_name)
            names = self._lawNames(key.record_name)
            # A Gallery layout whose plain decode is its own walk keeps its
            # speculating walk beside it (`_layout_laws`); one not yet kept
            # is walked whole below.
            if key.record_name in self.galleryNames and (
                    plain is None or (_speculates(plain["walk"])
                                      and not _answersEveryK(plain["walk"]))):
                names += self._lawNames(key.speculating_record_name)
            self.namesOf[key.record_name] = names
        wanted = {name for names in self.namesOf.values() for name in names}
        if self.valid:
            for name in wanted:
                record = self._kept(name)
                if record is not None:
                    self.existing[name] = record
                    self.traces[name] = sharedSolPool.recordTrace(
                        self.bundle_key, name)
        # Which layouts a bundle holds is the RECORDS' answer (`_kept` read
        # every one this plan names), not a second table beside them: the
        # manifest used to publish a layout list that a narrower writer
        # could shrink while `SolPool.write` kept the records themselves.
        self.complete = (self.valid and len(self.existing) == len(wanted))
        self.computed: Dict[str, List[Tuple[str, Any]]] = {}

    def _kept(self, name: str) -> Optional[dict]:
        # A record whose code changed reads as a miss (`SolPool.record`):
        # only it is walked again. A refusal is an answer too: the manifest
        # is the current record schema, so a stored refusal is this code's
        # refusal. Walking it again every warm cannot change it, and the
        # complete bundle would not take the result anyway.
        record = (sharedSolPool.record(self.bundle_key, name)
                  if self.valid else None)
        walked = (record or {}).get("walk") or {}
        return (record if walked.get("schema") == walkRecordSchema
                or "refused" in walked else None)

    def _lawNames(self, name: str) -> List[str]:
        # A law and its measure tables, one record per view (`walkRecords`).
        law = ((self._kept(name) or {}).get("walk") or {})
        return [name, *(measureViewRecordName(name, view)
                        for view in law.get("measureViews") or ())]

    def missing(self) -> List[Tuple[dict, bool]]:
        """Each layout one of whose records is missing — walked again,
        whole — with whether it is a Gallery layout (its speculating walk
        beside it, `_layout_laws`) or Scaling's alone (`_layout_law`)."""
        out = []
        for layout in self.plan["layouts"]:
            name = StepLawKey.of_layout(self.walk_key, layout).record_name
            if any(n not in self.existing for n in self.namesOf[name]):
                out.append((layout, name in self.galleryNames))
        return out

    def take(self, layout: dict, result: Any, trace: Any) -> None:
        records = walkRecords(self.walk_key, ParallelConfig.from_dict(layout),
                              result)
        self.computed[records[0][0]] = records
        for name, _record in records:
            self.traces[name] = trace

    def write(self) -> bool:
        return sharedSolPool.write(
            self.walk_key.identity,
            (record
             for key in self.stepKeys
             for record in (self.computed.get(key.record_name)
                            or [(name, self.existing[name])
                                for name in self.namesOf[key.record_name]])),
            traces=self.traces,
            metadata={
                "cards": list(self.plan["cards"]),
                "viewLayoutsByCard": self.viewLayoutsByCard,
                "contexts": list(GALLERY_SEQ_LENS),
                "facts": ServingWalkFacts.producer().to_json(),
                "recordSchema": walkRecordSchema,
            })


def _layoutLawsOnCards(item: Tuple[str, List[Tuple[List[str], bool]],
                                     float, dict, dict, List[Any]]
                         ) -> List[Any]:
    """One layout's laws on each bundle's cards `item` names (`(cards,
    gallery)`: the cards of one environment, and whether its Gallery's
    speculating walk is kept, `_layout_laws`, or Scaling's plain decode
    alone, `_layout_law`), in one job: the walk is taken once and every
    bundle whose cards answer its recorded decisions alike reads its serving
    build (`step_eval.Cell.serving`), so a model's environments cost one
    walk where those decisions agree, not one each. Every bundle's records
    carry the job's one trace — the union of the code the bundles ran: it
    can only invalidate a record too often, never too rarely, where a trace
    per bundle would miss the build a later bundle read off an earlier
    one's."""
    model_id, groups, fraction, precision, parallel, siblings = item
    out: List[Any] = [None] * len(groups)
    kept: Dict[bool, List[Any]] = {}
    # Walk Gallery bundles before Scaling-only ones so a Scaling-only bundle
    # whose cards answer the Gallery walk's decisions alike reuses that walk
    # directly (`_layoutLawsOff`) instead of walking plain decode first and
    # forcing the Gallery bundle to walk again with speculation.
    order = sorted(range(len(groups)), key=lambda i: not groups[i][1])
    for index in order:
        cards, gallery = groups[index]
        one = (model_id, cards, fraction, precision, parallel)
        # A bundle whose cards answer an earlier bundle's walk alike — this
        # job's, or one a sibling bundle kept — takes its laws with its own
        # cards' facts and walks nothing (`_layoutLawsOff`): of several,
        # the first in the one order of kept walks (`lawDomain`), whichever
        # bundle walked first. A Scaling-only bundle (`gallery=False`) can
        # also reuse a Gallery bundle's kept walk (its plain/speculating law
        # answers plain decode without walking again).
        inJob = (kept.get(True, ()) if gallery
                 else (*kept.get(False, ()), *kept.get(True, ())))
        earlier = sorted(
            (law for law in [*inJob,
                             *_siblingLaws(siblings, parallel, gallery)]
             if _served(law)),
            key=lambda law: lawDomain(law).canonical_key())
        result = next((law for walked in earlier
                       if (law := _layoutLawsOff(one, gallery, walked))
                       is not None), None)
        if result is None:
            result = (_layout_laws if gallery else _layout_law)(one)
            if _speculates({k: v for k, v in result.items()
                            if k != "speculating"}):
                kept.setdefault(gallery, []).append(result)
        out[index] = result
    return out


def _served(law: Mapping[str, Any]) -> bool:
    """Whether a kept layout's laws all serve — plain decode's and, kept
    beside it, the speculating walk's (`_layout_laws`): only those have a
    content another environment may read (`_layoutLawsOff`)."""
    nested = law.get("speculating")
    return (_speculates({k: v for k, v in law.items() if k != "speculating"})
            and (nested is None or _speculates(nested)))


def _siblingBundles(model_id: str, version: str, own: Set[str]
                    ) -> List[ServingWalkKey]:
    """The bundle keys of every card environment of the sheet for a model
    but `own` (bundle keys): the bundles whose kept walks a layout's job may
    read where its cards answer them alike (`_siblingLaws`)."""
    stored = _Stored(model_id, version)
    bundleKeys = {key.identity.key: key for key in (
        stored.serving_key(FrontierView(sku)) for sku in sheetCards())}
    return [key for bundleKey, key in bundleKeys.items()
            if bundleKey not in own]


def _siblingLaws(siblings: List[ServingWalkKey], parallel: Any,
                 gallery: bool) -> Iterator[dict]:
    """The laws a layout's record holds in each of `siblings` (other card
    environments' bundle keys of the model), with their measure tables put
    back — the answer that bundle's producer kept (`_readWalkRecord`), whose
    content another environment's cards may read (`_layoutLawsOff`)."""
    cfg = (parallel if isinstance(parallel, ParallelConfig)
           else ParallelConfig.from_dict(parallel))
    for walkKey in siblings:
        step = StepLawKey.of_layout(walkKey, cfg)
        bundle = walkKey.identity.key
        name = step.record_name
        record = _readWalkRecord(bundle, step, speculating=gallery)
        if record is None or "walk" not in record:
            continue
        walk = record["walk"]
        law = _withViews(bundle, name, {k: v for k, v in walk.items()
                                         if k != "speculating"})
        if law is None:
            continue
        if "speculating" in walk:
            nested = _withViews(bundle, step.speculating_record_name,
                                walk["speculating"])
            if nested is None:
                continue
            law = {**law, "speculating": nested}
        yield law


def _withViews(bundle: str, name: str, law: Mapping[str, Any]
               ) -> Optional[dict]:
    """A kept law with its measure tables, one record per view
    (`walkRecords`), put back (`joinMeasureViews`); None on a miss."""
    if not _speculates(law):
        return dict(law)
    views = {}
    for view in law.get("measureViews") or ():
        table = sharedSolPool.record(bundle, measureViewRecordName(name, view))
        if table is None:
            return None
        views[view] = table["walk"]
    return joinMeasureViews(law, views)


async def _keptSharedWalks(model_id: str, gpu_skus: List[str]) -> int:
    """The canonical bundles of the environments of `gpu_skus` for a model,
    kept.

    A page need not be rendered for a card to contribute canonical facts:
    the Scaling series includes RTX-4090 while the Gallery picker does not.
    Existing complete bundles are left alone; immutable records are never
    rewritten or migrated. A layout missing from several bundles is walked
    for all of them in one job (`_layoutLawsOnCards`). Returns how many
    bundles are kept."""
    _config, resolved, version = _resolve_one(model_id)
    if resolved is None or version is None:
        return 0
    bundles: Dict[str, _CardBundle] = {}
    for sku in gpu_skus:
        bundle = _CardBundle(model_id, sku, resolved, version)
        bundles.setdefault(bundle.bundle_key, bundle)
    pending = [bundle for bundle in bundles.values() if not bundle.complete]
    byLayout: Dict[str, List[Tuple[_CardBundle, bool]]] = {}
    layouts: Dict[str, dict] = {}
    for bundle in pending:
        for layout, gallery in bundle.missing():
            key = json.dumps(layout, sort_keys=True)
            layouts[key] = layout
            byLayout.setdefault(key, []).append((bundle, gallery))
    order = list(byLayout)
    fraction = float(GPU_MEMORY_FRACTION_DEFAULT)
    results = await map_off_loop(
        functools.partial(run_recorded, _layoutLawsOnCards),
        [(model_id, [(list(bundle.plan["cards"]), gallery)
                     for bundle, gallery in byLayout[key]],
          fraction, _GALLERY_PRECISION.canonical(),
          ParallelConfig.from_dict(layouts[key]),
          _siblingBundles(model_id, version,
                          {bundle.bundle_key for bundle, _g in byLayout[key]}))
         for key in order])
    for key, (laws, trace) in zip(order, results, strict=True):
        for (bundle, _gallery), result in zip(byLayout[key], laws,
                                              strict=True):
            bundle.take(layouts[key], result, trace)
    kept = len(bundles) - len(pending)
    for bundle in pending:
        kept += int(bool(bundle.write()))
    return kept


async def frontier_model(model_id: str, view: FrontierView,
                         track: Optional[Track] = None, *,
                         compute: Optional[PrioritySlots] = None) -> dict:
    """`_frontier_model` as one recorded computation
    (`code_trace.provider.recording`): the read, the layout jobs and the fold
    (each a worker job whose trace comes back to it), so every part it
    keeps is stored with the code that made it."""
    with recording():
        return await _frontier_model(model_id, view, track, compute=compute)


async def _frontier_model(model_id: str, view: FrontierView,
                          track: Optional[Track] = None, *,
                          compute: Optional[PrioritySlots] = None) -> dict:
    """One model's frontier under `view` and `track`: read off the caches —
    the view's drawing, its entry, or its environment's bundle priced on its
    card — or each layout of the bundle its own compute job and the fold
    (`_finish_frontier`). Kernel Bench rows fold on after the SOL entry is
    in hand, so the lake's answer reaches the pricing and never the walk.

    The read may price (a measured fold, a restamp), so it queues in a
    ranked slot (`run_ranked`) like every step: a client's view on screen
    prices before a view it left, and never waits in the pool's queue
    behind the left view's reads. Only a model that walks holds one of
    `compute` (the frontier's model slots). Both rank at the model's
    urgency (`offload.urgency`): the model a client picked, or has on
    screen, before the rest. A model already drawn for the view is read
    before any of this (`build_frontier`, `_kept_drawings`)."""
    got = await run_ranked(_frontier_read, model_id, view, track,
                           name=model_id)
    if "drawn" in got:
        return got["drawn"]
    if compute is None:
        return await _compute_frontier(model_id, view, track, got)
    async with compute.hold(urgency(model_id)):
        return await _compute_frontier(model_id, view, track, got)


async def _compute_frontier(model_id: str, view: FrontierView,
                            track: Optional[Track], got: dict) -> dict:
    """The frontier of a model its read did not answer: each layout a job,
    then the fold."""
    plan = got["walk"]
    # Each layout is its own recorded job, so the record it becomes names
    # only the code that walked it (`SolPool.write`): the warm's producer
    # (`_layoutLawsOnCards`) for the view's one bundle, reading what
    # another bundle kept where its cards answer it alike — kept bundles are
    # walked at the producer's HBM fraction, so only a view there reads them
    # (`FrontierView.keeps_walk`).
    _config, _resolved, version = _resolve_one(model_id)
    # A view that names no kept bundle (`_Stored.serving_key`: another HBM
    # fraction) reads none.
    own = _Stored(model_id, version).serving_key(view) if version else None
    siblings = ([] if own is None else
                _siblingBundles(model_id, version, {own.identity.key}))
    # What the page draws; the ladder's rungs are the warm's to keep
    # (`_walk_plan`), and this bundle is grown rather than replaced.
    drawn = plan["drawLayouts"]
    recorded = await map_off_loop(
        functools.partial(run_recorded, _layoutLawsOnCards),
        [(model_id, [(plan["cards"], True)], float(view.gpu_memory_fraction),
          _GALLERY_PRECISION.canonical(), p, siblings)
         for p in drawn], name=model_id)
    results = [value for (value,), _trace in recorded]
    traces = [trace for _value, trace in recorded]
    return await run_ranked(_finish_frontier, model_id, view, plan, results,
                            drawn, track, traces, name=model_id)


async def build_frontier(view: FrontierView,
                         track: Optional[Track] = None) -> dict:
    """Every model's decode frontier under `view`, `_model_concurrency`
    models computing at a time, reporting how many have finished and
    publishing each as it lands (`report_partial`), so a page draws it
    without waiting for the slowest. Every drawing the view already has is
    read first, together, in one job of cache reads (`_kept_drawings`):
    that job prices nothing, so a view drawn before — the GPU a client
    switches back to — lands whole while another view prices, rather than
    model by model behind that view's jobs. Which model
    computes next is the client's order (`offload.urgency`: picked, then on
    screen). Every model is drawn under one lake answer, `track` — the one
    the request's identity names (`frontier_request_key`), read here
    (`frontier_track`) when the caller has none (the warm): one response
    reads one lake, and an unanswering lake costs one timeout rather than
    one per model. A model whose fold the lake fails mid-request is drawn
    "unavailable" under a "reads" track; such a response is not that
    track's answer, so it is handed to the requests waiting on it and held
    for none (`offload.report_degraded`). A spec refined meanwhile serves
    nothing (`ensure_spec_generation`)."""
    generation = spec_generation()
    model_ids = sorted(iter_snapshot_ids())
    head = _frontier_head(view)
    report_partial(head=head)
    if track is None:
        track = await frontier_track(view)
    slots = PrioritySlots(_model_concurrency())
    kept = await run_off_loop(_kept_drawings, model_ids, view, track)
    for mid in model_ids:
        if mid in kept:
            report_partial(kept[mid])
    done = len(kept)
    print(f"frontier {view.gpu_sku}: {done}/{len(model_ids)} kept", flush=True)
    report_progress(done, len(model_ids))

    async def one(mid: str) -> dict:
        nonlocal done
        if mid in kept:
            return kept[mid]
        if track[1] == "reads":
            # SOL is a first-class partial answer: publish and keep it before
            # any measurement lookup or fold is allowed to delay the page.
            sol = await frontier_model(
                mid, view, (NO_MEASUREMENTS, "none"), compute=slots)
            report_partial(sol)
            entry = await frontier_model(mid, view, track, compute=slots)
            report_partial(entry)
        else:
            entry = await frontier_model(mid, view, track, compute=slots)
        done += 1
        print(f"frontier {view.gpu_sku}: {done}/{len(model_ids)} · {mid}",
              flush=True)
        report_progress(done, len(model_ids))
        report_partial(entry)
        return entry

    models = list(await asyncio.gather(*[one(m) for m in model_ids]))
    ensure_spec_generation(generation)
    if track[1] != "unavailable" and any(
            (m.get("measured_track") or {}).get("state") == "unavailable"
            for m in models):
        report_degraded()
    return {
        **head,
        "models": models,
        "errors_count": sum(1 for m in models if m.get("error")),
    }


@dataclass(frozen=True)
class _WarmLayoutWork:
    """One offline layout job, with the cost that ordered it in the queue."""

    model_id: str
    gpu: str
    layout_index: int
    cost: int
    item: tuple[Any, ...]


def _warm_layout_works(
        walks: list[tuple[str, dict]], view: FrontierView,
        model_params: Mapping[str, Any]) -> list[_WarmLayoutWork]:
    """Every missing model × layout job, most expensive first.

    The cost is the existing main-model parameter fact times the layout's GPU
    count. It is a scheduling estimate, not a persisted fact and not a second
    identity: its only owner is this offline queue.
    """
    out: list[_WarmLayoutWork] = []
    for model_id, plan in walks:
        params = int(model_params.get(model_id) or 0)
        for index, layout in enumerate(plan["layouts"]):
            gpus = ParallelConfig.from_dict(layout).cluster_size
            out.append(_WarmLayoutWork(
                model_id=model_id, gpu=view.gpu_sku, layout_index=index,
                cost=max(1, params) * int(gpus),
                item=(model_id, plan["cards"],
                      float(view.gpu_memory_fraction),
                      _GALLERY_PRECISION.canonical(), layout)))
    return sorted(out, key=lambda work: (-work.cost, work.model_id,
                                          work.layout_index))


def _layout_job(work: _WarmLayoutWork) -> tuple[dict, Any]:
    """One offline layout walk, isolated to that layout's own answer."""
    started = time.perf_counter()
    try:
        return run_recorded(_layout_law, work.item)
    except Exception as exc:
        return ({"error": str(exc)}, None)
    finally:
        log_timing("layout_compute", model_id=work.model_id, gpu=work.gpu,
                   layout_index=work.layout_index,
                   elapsed_s=time.perf_counter() - started)


async def warm_frontier(view: FrontierView,
                        model_params: Mapping[str, Any]) -> dict:
    """Warm one card by putting every model's layouts in one ranked queue.

    This is the offline shape of `build_frontier`, not its request path. All
    missing layouts are submitted together through the existing `run_ranked`
    cell slots, largest first; a model's entry is finished only after every
    one of its layouts has landed, then `_finish_frontier` stores the same
    walk and Gallery entry the interactive path stores.
    """
    generation = spec_generation()
    overall_started = time.perf_counter()
    model_ids = sorted(iter_snapshot_ids())
    head = _frontier_head(view)
    report_partial(head=head)
    # Every job of the offline queue holds a ranked cell slot (`run_ranked`),
    # the reads too: a warm running several of these at once ranks them
    # (`offload.offline_rank`), and a read waiting for a worker is ranked
    # with the walks, not queued behind every cell of a later batch.
    track = await run_ranked(_view_scope, view)

    read_slots = asyncio.Semaphore(_model_concurrency())
    reads_done = 0
    reads_started = 0

    async def read_one(model_id: str) -> dict:
        nonlocal reads_done, reads_started
        reads_started += 1
        read_started = time.perf_counter()
        if reads_started <= 10 or reads_started % 10 == 0:
            print(f"frontier {view.gpu_sku}: start read "
                  f"{reads_started}/{len(model_ids)} · {model_id}",
                  flush=True)
        async with read_slots:
            try:
                return await run_ranked(
                    _frontier_read, model_id, view, track, name=model_id)
            except Exception as exc:
                return {"drawn": _draw(
                    {"model_id": model_id, "layouts": [], "error": str(exc)},
                    view, "none", None)}
            finally:
                reads_done += 1
                elapsed = time.perf_counter() - read_started
                log_timing("read", model_id=model_id, gpu=view.gpu_sku,
                           elapsed_s=elapsed)
                if (reads_done <= 10 or reads_done % 10 == 0
                        or elapsed >= 30):
                    print(f"frontier {view.gpu_sku}: done read "
                          f"{reads_done}/{len(model_ids)} · {model_id} · "
                          f"{elapsed:.1f}s", flush=True)

    reads = list(await asyncio.gather(*[read_one(mid) for mid in model_ids]))
    drawings: dict[str, dict] = {}
    walks: list[tuple[str, dict]] = []
    for model_id, got in zip(model_ids, reads, strict=True):
        if "drawn" in got:
            drawings[model_id] = got["drawn"]
        else:
            walks.append((model_id, got["walk"]))

    works = _warm_layout_works(walks, view, model_params)
    started_at = time.perf_counter()
    log_timing("gpu_start", gpu=view.gpu_sku, models=len(walks),
               layouts=len(works))
    top_works = ", ".join(
        f"{work.model_id}#{work.layout_index}({work.cost:,})"
        for work in works[:5])
    print(f"frontier {view.gpu_sku}: {len(walks)} models to walk · "
          f"{len(works)} layouts · largest first · top {top_works}",
          flush=True)
    outcomes: dict[str, list[tuple[dict, Any] | None]] = {
        model_id: [None] * len(plan["layouts"])
        for model_id, plan in walks
    }
    remaining = {model_id: len(plan["layouts"]) for model_id, plan in walks}
    finish_tasks: dict[str, Any] = {}
    layouts_done = 0
    models_done = 0
    layout_seconds: dict[str, float] = {
        model_id: 0.0 for model_id, _plan in walks}
    report_progress(0, len(works))

    async def heartbeat() -> None:
        """Say where the queue is even while a long layout owns a worker."""
        while True:
            await asyncio.sleep(60)
            elapsed = time.perf_counter() - started_at
            print(f"frontier {view.gpu_sku}: {layouts_done}/{len(works)} "
                  f"layouts · {models_done}/{len(walks)} models · "
                  f"{elapsed / 60:.1f}m", flush=True)

    heartbeat_task = asyncio.create_task(heartbeat())

    async def finish_one(model_id: str, plan: dict) -> dict:
        if outcomes[model_id]:
            answers, traces = zip(*(outcomes[model_id]), strict=True)
            answers, traces = list(answers), list(traces)
        else:
            answers, traces = [], []
        try:
            finish_started = time.perf_counter()
            out = await run_ranked(
                # The warm walks the environment's full set, the queue
                # above included (`_warm_layout_works`).
                _finish_frontier, model_id, view, plan, answers,
                plan["layouts"], track, traces, name=model_id)
            finish_elapsed = time.perf_counter() - finish_started
            nonlocal models_done
            models_done += 1
            log_timing(
                "model", model_id=model_id, gpu=view.gpu_sku,
                wall_s=time.perf_counter() - overall_started,
                finish_s=finish_elapsed, layouts=len(plan["layouts"]),
                layout_s=layout_seconds[model_id])
            print(f"frontier {view.gpu_sku}: {models_done}/{len(walks)} · "
                  f"{model_id}", flush=True)
            return out
        except Exception as exc:
            log_timing(
                "model", model_id=model_id, gpu=view.gpu_sku,
                wall_s=time.perf_counter() - overall_started,
                finish_s=0.0, layouts=len(plan["layouts"]),
                layout_s=layout_seconds[model_id], error=str(exc))
            return _draw({"model_id": model_id, "layouts": [],
                          "error": str(exc)}, view, "none", None)

    def maybe_finish(model_id: str, plan: dict) -> None:
        if remaining[model_id] == 0:
            finish_tasks[model_id] = asyncio.create_task(
                finish_one(model_id, plan))

    for model_id, plan in walks:
        maybe_finish(model_id, plan)

    async def layout(work: _WarmLayoutWork) -> None:
        nonlocal layouts_done
        layout_started = time.perf_counter()
        try:
            outcomes[work.model_id][work.layout_index] = await run_ranked(
                _layout_job, work, name=work.model_id)
        except Exception as exc:
            outcomes[work.model_id][work.layout_index] = (
                {"error": str(exc)}, None)
        remaining[work.model_id] -= 1
        layouts_done += 1
        elapsed = time.perf_counter() - layout_started
        layout_seconds[work.model_id] += elapsed
        log_timing(
            "layout", model_id=work.model_id, gpu=view.gpu_sku,
            layout_index=work.layout_index, elapsed_s=elapsed)
        if layouts_done <= 10 or layouts_done % 10 == 0 or elapsed >= 30:
            print(f"frontier {view.gpu_sku}: done layout "
                  f"{layouts_done}/{len(works)} · {work.model_id}#"
                  f"{work.layout_index} · {elapsed:.1f}s", flush=True)
        report_progress(layouts_done, len(works))
        for model_id, plan in walks:
            if model_id == work.model_id:
                maybe_finish(model_id, plan)
                break

    try:
        await asyncio.gather(*[asyncio.create_task(layout(work))
                               for work in works])
    finally:
        heartbeat_task.cancel()
        try:
            await heartbeat_task
        except asyncio.CancelledError:
            pass
    finished = (await asyncio.gather(
        *(finish_tasks[model_id] for model_id in sorted(finish_tasks)))
        if finish_tasks else [])
    by_model = dict(zip(sorted(finish_tasks), finished, strict=True))
    models = [drawings.get(mid) or by_model[mid] for mid in model_ids]
    for model_id in model_ids:
        if model_id in drawings:
            log_timing("model", model_id=model_id, gpu=view.gpu_sku,
                       kept=True, wall_s=0.0, finish_s=0.0, layouts=0,
                       layout_s=0.0)
    log_timing("gpu_end", gpu=view.gpu_sku, models=len(walks),
               layouts=len(works),
               elapsed_s=time.perf_counter() - overall_started)
    ensure_spec_generation(generation)
    return {
        **head,
        "models": models,
        "errors_count": sum(1 for model in models if model.get("error")),
    }


def _frontier_head(view: FrontierView) -> dict:
    """What every model of a frontier response is drawn under: the view's
    config and the contexts. The same head frames a partial answer
    (`report_partial`) and the whole one."""
    return {
        "config": {
            "gpu_sku": view.gpu_sku,
            **view.pricing.to_environment(),
            "draft_tokens": view.draft_tokens,
            "acceptance_rate": (view.acceptance_rate if view.draft_tokens
                                else None),
            "count_draft": view.step()[1],
            "max_gpus": FRONTIER_MAX_GPUS,
            "output_tokens": GALLERY_OUTPUT_TOKENS,
            "precision": _GALLERY_PRECISION.to_json(),
        },
        "seq_lens": list(GALLERY_SEQ_LENS),
    }
