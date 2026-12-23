"""The neutral identity shared by every SOL walk producer and consumer.

The pool stores walk facts, not a page payload. This module is the one place
that names those facts: a walk belongs to a model/engine version, a layout, a
card environment, a precision profile, and the workload anchor its rows were taken
at. Gallery, Scaling, and Compare may project such a record; none of them owns
its spelling.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

from backend.arch.eval.precision import AS_SHIPPED
from backend.inference.card import Card
from backend.inference.defaults import GPU_MEMORY_FRACTION_DEFAULT
from backend.inference.sol_pool import defaultPool, recordId
from backend.inference.sweep_grid import (
    GALLERY_OUTPUT_TOKENS,
    ROUTINE_SEQ_LENS,
)
from backend.measure.scope import ResultIdentity, of_walk


#: The schema of a canonical law record and of the bundle manifest that lists
#: it — one name for both. v2 named the card it was walked on (`walked_on`)
#: and made a bundle one walk class's (`ServingWalkKey`; since card classes
#: were retired, one card environment's, `CardEnvironment.key`). v3 made a record a
#: real CSE graph. v4 carries the serving capacity view and the effective
#: parallel config beside that graph. v7 names each step term in the graph
#: (`term_<k>`): the decode floor form is kept per term, so a reader can
#: swap a measured term out of it (`auto_sweep.blend`).
# v8: a kept bundle carries every card of its environment the Scaling series
# prices (`FrontierView.walk_cards`), not only the Gallery's.
# v9: its measure table (`measure-points-v8`) names no card — one entry per
# point for the whole bundle, the card stamped by the reader.
# v12: `draftDomain` is the draft walk's whole domain, asked at the draft's
# own point (`SpeculativeDraft.forward_point`).
# v13: a bundle states the layouts a Gallery view of each card draws
# (`viewLayoutsByCard`) beside every layout it holds (`layoutsByCard`).
# v14: an environment's bundle links each layout to a content bundle keyed by what
# its laws are a function of (`ServingLawPool`, docs R6); a law states its
# whole card domain (`cardDomain`) and its providers' (`dispatchDomain`).
# v15: a record's card facts are one key (`cards`: capacity, draft_capacity),
# which the pool moves; content bundles hold the record without it.
# v17: each phase names its routed-exchange terms (`routedTerms`) and the
# subset that is the combine leg (`combineTerms`), so overlap modes project
# the routed and non-routed stage critical paths apart.
# v18: each phase also names its overlap-stage terms (`stageTerms`) and the
# communication subset of each stage (`stageCommTerms`), so SBO/TBO and the
# TP/CP feature projections read the same stage split the direct estimate does.
# v19: a speculative record states its draft's execution shape on the decode
# phase (`draftMode`), and each dynamic `step_loop` row carries its repetition
# law (`step_repeats_law`) beside the concrete point count (`step_repeats`).
# v16: a record states whether its walk took the verify width as its NUMBER
# (`fixesVerifyWidth`) instead of leaving it a law, so a reader asks the
# record which widths it answers rather than inferring it from the width's
# value (`gallery_frontier._answersEveryK`).
walkRecordSchema = "serving-law-v19"
servingContexts = tuple(ROUTINE_SEQ_LENS)
defaultPrefillChunkSize = 8192

# The capacity row is not part of the public decode ladder. It binds both
# phases at each card's own ceiling, which is what a deployment-scale sweep's
# default point reads.
capacityBatchPoint = {
    "key": "capacity",
    "prefill_batch_size": -1,
    "decode_batch_size": None,
}


@dataclass(frozen=True)
class ServingWalkFacts:
    """The workload facts a canonical serving record answers: each record's
    law is read there through its walk's domain (`domain.WalkDomain`).

    The walk behind a record need not be taken at them: a Gallery layout is
    walked once at a speculative verify width, the speculative draft walked
    beside it when the model has one, and that one law answers these facts
    (verify width 1, no draft) wherever its domain admits them — plain decode
    is walked at width 1 only where it does not (`gallery_frontier.
    _layout_laws`). The record states what it was walked at (`verifyWidth`,
    `speculative`); these facts state what every record of the bundle
    answers.

    Floors, selection mode, measurement scope, and a card's own HBM are
    deliberately absent: they are read when a record is projected, not when
    it is walked. The two JSON views are the existing artifact spellings:
    a manifest's ``facts`` block, and the walk identity's ``anchor``.
    """
    output_tokens: int
    gpu_memory_fraction: float
    precision: str
    prefix_cached_tokens: int
    verify_width: int
    acceptance_rate: float
    speculative_draft: str | None
    include_aux_weights: bool
    host_offload: bool
    framework: str
    framework_options: tuple[tuple[str, Any], ...]
    kv_block_size: int | None
    prefill_chunk_size: int | None
    expert_load_factor: float
    serve_as_architectures: tuple[str, ...] = ()

    @classmethod
    def producer(cls) -> "ServingWalkFacts":
        # The public Scaling/Gallery producer walks the post-fusion graph
        # union; direct single-model estimates still name their own concrete
        # framework.
        from backend.inference.framework_bindings import DEFAULT_SWEEP_FRAMEWORK
        return cls(
            output_tokens=GALLERY_OUTPUT_TOKENS,
            gpu_memory_fraction=GPU_MEMORY_FRACTION_DEFAULT,
            precision=AS_SHIPPED.key,
            prefix_cached_tokens=0,
            verify_width=1,
            acceptance_rate=1.0,
            speculative_draft=None,
            include_aux_weights=False,
            host_offload=True,
            framework=DEFAULT_SWEEP_FRAMEWORK,
            framework_options=(),
            kv_block_size=None,
            prefill_chunk_size=defaultPrefillChunkSize,
            expert_load_factor=1.0,
            serve_as_architectures=(),
        )

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> "ServingWalkFacts":
        """Facts read back from an artifact, refusing a partial spelling."""
        from backend.inference.framework_bindings import ServingDeployment
        required = {
            "outputTokens", "gpuMemoryFraction", "precision",
            "prefixCachedTokens", "verifyWidth", "acceptanceRate",
            "speculativeDraft", "includeAuxWeights", "hostOffload",
            "framework", "frameworkOptions", "kvBlockSize",
            "prefillChunkSize", "expertLoadFactor",
        }
        optional = {"serveAsArchitectures"}
        keys = set(value)
        if not (required <= keys <= (required | optional)):
            raise ValueError("serving walk facts are not the record vocabulary")
        block_size = value["kvBlockSize"]
        chunk_size = value["prefillChunkSize"]
        serve_as = ServingDeployment.of(
            serve_as_architectures=value.get("serveAsArchitectures")
        ).serve_as_architectures
        return cls(
            output_tokens=int(value["outputTokens"]),
            gpu_memory_fraction=float(value["gpuMemoryFraction"]),
            precision=str(value["precision"]),
            prefix_cached_tokens=int(value["prefixCachedTokens"]),
            verify_width=int(value["verifyWidth"]),
            acceptance_rate=float(value["acceptanceRate"]),
            speculative_draft=value["speculativeDraft"],
            include_aux_weights=bool(value["includeAuxWeights"]),
            host_offload=bool(value["hostOffload"]),
            framework=str(value["framework"]),
            framework_options=tuple(sorted(
                (str(name), option)
                for name, option in dict(value["frameworkOptions"]).items()
            )),
            kv_block_size=None if block_size is None else int(block_size),
            prefill_chunk_size=(None if chunk_size is None
                                else int(chunk_size)),
            expert_load_factor=float(value["expertLoadFactor"]),
            serve_as_architectures=serve_as,
        )

    @classmethod
    def from_environment(cls, environment: Mapping[str, Any]) -> "ServingWalkFacts":
        from backend.inference.framework_bindings import ServingDeployment
        precision = environment.get("precision")
        block_size = environment.get("kv_block_size")
        chunk_size = environment.get("prefill_chunk_size")
        serve_as = ServingDeployment.of(
            serve_as_architectures=environment.get("serve_as_architectures")
        ).serve_as_architectures
        return cls(
            output_tokens=int(environment["avg_output_tokens"]),
            gpu_memory_fraction=float(environment["gpu_memory_fraction"]),
            precision=str(getattr(precision, "key", precision)),
            prefix_cached_tokens=int(environment.get("s_prefix_cached") or 0),
            verify_width=int(environment.get("s_verify") or 1),
            acceptance_rate=float(environment.get("acceptance_rate") or 1.0),
            speculative_draft=environment.get("speculative_draft"),
            include_aux_weights=bool(environment.get("include_aux_weights", False)),
            host_offload=bool(environment.get("host_offload", True)),
            framework=str(environment.get("framework") or ""),
            framework_options=tuple(sorted(
                (str(name), value)
                for name, value in (environment.get("framework_options") or {}).items()
            )),
            kv_block_size=None if block_size is None else int(block_size),
            prefill_chunk_size=(None if chunk_size is None
                                else int(chunk_size)),
            expert_load_factor=float(environment.get("ep_load_factor") or 1.0),
            serve_as_architectures=serve_as,
        )

    def to_environment(self) -> dict[str, Any]:
        """The request-side spelling of these facts.

        Floors are deliberately absent: they bind a projection, not a walk.
        `from_environment(to_environment(facts))` is the identity, so a
        consumer can ask one owner both what the producer walked and what a
        request asked for.
        """
        return {
            "avg_output_tokens": self.output_tokens,
            "gpu_memory_fraction": self.gpu_memory_fraction,
            "precision": self.precision,
            "s_prefix_cached": self.prefix_cached_tokens,
            "s_verify": self.verify_width,
            "acceptance_rate": self.acceptance_rate,
            "speculative_draft": self.speculative_draft,
            "include_aux_weights": self.include_aux_weights,
            "host_offload": self.host_offload,
            "framework": self.framework,
            "framework_options": dict(self.framework_options),
            "kv_block_size": self.kv_block_size,
            "prefill_chunk_size": self.prefill_chunk_size,
            "ep_load_factor": self.expert_load_factor,
            "serve_as_architectures": self.serve_as_architectures,
        }

    def to_json(self) -> dict[str, Any]:
        """The manifest's facts block (its schema is the manifest's own)."""
        out = {
            "outputTokens": self.output_tokens,
            "gpuMemoryFraction": self.gpu_memory_fraction,
            "precision": self.precision,
            "prefixCachedTokens": self.prefix_cached_tokens,
            "verifyWidth": self.verify_width,
            "acceptanceRate": self.acceptance_rate,
            "speculativeDraft": self.speculative_draft,
            "includeAuxWeights": self.include_aux_weights,
            "hostOffload": self.host_offload,
            "framework": self.framework,
            "frameworkOptions": dict(self.framework_options),
            "kvBlockSize": self.kv_block_size,
            "prefillChunkSize": self.prefill_chunk_size,
            "expertLoadFactor": self.expert_load_factor,
        }
        if self.serve_as_architectures:
            out["serveAsArchitectures"] = list(self.serve_as_architectures)
        return out

    def to_anchor(self) -> dict[str, Any]:
        """The walk identity's anchor: a record kind and schema beside them."""
        return {"kind": "serving-law", "schema": walkRecordSchema,
                **self.to_json()}


@dataclass(frozen=True)
class ServingWalkKey:
    """The identity owner of one card environment's serving-law bundle.

    A card enters here as its environment's key (`CardEnvironment.key`) and
    nowhere else in a projection key. The facts and precision are checked against each other because the
    existing artifact carries precision in both places; a caller cannot
    assemble two spellings that disagree.
    """
    version: str
    model: str
    card: str
    facts: ServingWalkFacts

    @property
    def precision(self) -> str:
        """The walk's precision, owned by its facts and never restated."""
        return self.facts.precision

    @classmethod
    def of_card(cls, version: str, *, model: str, card: Card,
                facts: ServingWalkFacts | None = None) -> "ServingWalkKey":
        return cls(
            version=version,
            model=model,
            card=card.environment.key(),
            facts=(facts if facts is not None
                   else ServingWalkFacts.producer()),
        )

    @property
    def identity(self) -> ResultIdentity:
        return of_walk(
            self.version,
            model=self.model,
            layout=None,
            card=self.card,
            precision=self.precision,
            pp_stage=None,
            anchor=self.facts.to_anchor())


@dataclass(frozen=True)
class StepLawKey:
    """One layout's law record: its bundle's walk key plus its layout.

    The layout is held in its canonical serialized form — a deployment and
    its dict round-trip to the same key, and a mapping field's order is not
    a fact of the deployment. Its hashes are derived, never stored: the
    record name at the pool's edge, the identity when a cache wants one.
    """
    walk: ServingWalkKey
    layout_json: str
    schema: str = walkRecordSchema

    @classmethod
    def of_layout(cls, walk: ServingWalkKey, layout: Any) -> "StepLawKey":
        encoded = layout.to_dict() if hasattr(layout, "to_dict") else layout
        return cls(
            walk=walk,
            layout_json=json.dumps(
                encoded, sort_keys=True, separators=(",", ":")))

    @property
    def layout(self) -> dict[str, Any]:
        return json.loads(self.layout_json)

    @property
    def record_name(self) -> str:
        """The record's stable name inside its bundle (`SolPool`): the
        layout's law that answers plain decode."""
        return recordId("layout", self.layout)

    @property
    def speculating_record_name(self) -> str:
        """The name of the layout's speculating walk when plain decode is
        another walk (`gallery_frontier._layout_laws`) — another walk, so
        another record: a reader of plain decode never parses it."""
        return recordId("layout", self.layout, "speculating")

    @property
    def bundle_key(self) -> str:
        """The bundle's cache key — the walk identity's, read once here so
        callers do not re-spell the derivation."""
        return self.walk.identity.key

    @property
    def identity(self) -> ResultIdentity:
        """One law record's own identity: its walk's facts with its layout
        bound, not a re-implementation of either half."""
        return of_walk(
            self.walk.version,
            model=self.walk.model,
            layout=self.layout,
            card=self.walk.card,
            precision=self.walk.precision,
            pp_stage=None,
            anchor={"kind": "serving-law-step", "schema": self.schema,
                    **self.walk.facts.to_json()})


def measureViewRecordName(law_record_name: str, view: str) -> str:
    """One view's measure-table record beside a law's record
    (`sol_law.splitMeasureViews`; `measureView` names the view), by the
    law record's name — a point keeps that name, not the layout's key."""
    return recordId(law_record_name, "measure", view)


def walkManifestIsValid(manifest: Mapping[str, Any] | None) -> bool:
    """Whether a manifest really is the current canonical walk record."""
    if manifest is None:
        return False
    metadata = manifest.get("metadata") or {}
    try:
        facts = ServingWalkFacts.from_record(metadata.get("facts") or {})
    except (KeyError, TypeError, ValueError):
        return False
    return (
        metadata.get("recordSchema") == walkRecordSchema
        and facts == ServingWalkFacts.producer()
        and bool(metadata.get("cards"))
        and bool(metadata.get("viewLayoutsByCard"))
    )


def contentDigest(walks: Mapping[str, Mapping[str, Any]]) -> str:
    """What one layout's laws are a function of beyond the model, the layout
    and the producer facts, by record name: every phase's whole recorded
    domain (`cardDomain`, the card's decisions included), its stored
    providers' (`dispatchDomain`) and the residual its points and tables are
    (`domain`, `draftDomain`). Two cards that answer the first two alike and
    leave the same residual read the same bytes (docs R6), so this names
    them: whoever walks first writes the same content."""
    text = json.dumps({
        name: {phase: [part[field]
                       for field in ("cardDomain", "dispatchDomain",
                                     "domain", "draftDomain")]
               for phase, part in sorted(walk["phases"].items()) if part}
        for name, walk in sorted(walks.items())}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:32]


class ServingLawPool:
    """The serving-law pool: an environment's bundle holds, per layout, a
    link to the content bundle that answers it and the per-card facts of
    the environment's cards (the record's `cards`, its producer's nesting of
    them, `sol_law._lawCardFacts`); a content bundle holds one layout's
    laws — plain decode, the speculating walk, their measure tables — keyed
    by what they are a function of (`contentDigest`), so environments whose
    cards answer a walk's recorded decisions alike share it, and a second
    writer of the same content writes nothing new (docs R6).

    The same reads and writes as the bare pool (`SolPool`): a record read
    through an environment's bundle is the law with its cards' facts beside
    it, as the producer made it. A layout whose records are not all served
    laws (a refusal, an error) or whose layout is pipelined (its rows are
    one stage's, which a card's HBM picks) is kept inline in the
    environment's bundle."""

    def __init__(self, pool: Any) -> None:
        self.pool = pool

    # -- writing ------------------------------------------------------------

    def write(self, identity: ResultIdentity, records: Any, *,
              traces: Mapping[str, Any] | None = None,
              metadata: Mapping[str, Any] | None = None) -> bool:
        records = list(records)
        groups: dict[str, list[tuple[str, Any]]] = {}
        for name, value in records:
            groups.setdefault(json.dumps(value["parallel"], sort_keys=True),
                              []).append((name, value))
        out: list[tuple[str, Any]] = []
        for group in groups.values():
            out.extend(self._linked(identity, group, traces) or group)
        return self.pool.write(identity, out, traces=traces,
                               metadata=metadata)

    def _linked(self, identity: ResultIdentity,
                group: list[tuple[str, Any]],
                traces: Mapping[str, Any] | None) -> list | None:
        """One layout's records as links to its content bundle, the content
        written; None to keep them inline."""
        parallel = group[0][1]["parallel"]
        laws = {name: value["walk"] for name, value in group
                if "phases" in value["walk"]
                and "cardDomain" in (value["walk"]["phases"].get("decode")
                                     or {})}
        served = all(value["walk"].get("schema") == walkRecordSchema
                     for _name, value in group)
        if (not served or not laws
                or int(parallel.get("pp", 1) or 1) > 1):
            return None
        content = identity.content
        contentIdentity = of_walk(
            identity.version, model=content["model"], layout=parallel,
            card="domain:" + contentDigest(laws),
            precision=content["precision"], pp_stage=None,
            anchor=content["anchor"])
        body = [(name, {"parallel": parallel, "walk": {
                     k: v for k, v in value["walk"].items() if k != "cards"}})
                for name, value in group]
        if not self.pool.write(contentIdentity, body, traces=traces):
            return None
        return [(name, {"parallel": parallel, "link": contentIdentity.key,
                        **({"cards": value["walk"]["cards"]}
                           if "cards" in value["walk"] else {})})
                for name, value in group]

    # -- reading ------------------------------------------------------------

    def record_with_digest(self, key: str, recordId: str
                           ) -> tuple[Any, str] | None:
        stored = self.pool.record_with_digest(key, recordId)
        if stored is None:
            return None
        value, digest = stored
        if "link" not in value:
            return value, digest
        content = self.pool.record_with_digest(value["link"], recordId)
        if content is None:
            return None
        law, lawDigest = content
        joined = {**law, "walk": {**law["walk"], **({"cards": value["cards"]}
                                                    if "cards" in value
                                                    else {})}}
        return joined, hashlib.sha256(
            f"{lawDigest}:{digest}".encode()).hexdigest()

    def record(self, key: str, recordId: str) -> Any:
        answer = self.record_with_digest(key, recordId)
        return None if answer is None else answer[0]

    def record_digest(self, key: str, recordId: str) -> str | None:
        answer = self.record_with_digest(key, recordId)
        return None if answer is None else answer[1]

    def content_key(self, key: str, recordId: str) -> str | None:
        """The content bundle an environment's record links to; None for one kept
        inline (or missing)."""
        stored = self.pool.record(key, recordId)
        return None if stored is None else stored.get("link")

    #: What an environment's bundle holds under one record name, as stored:
    #: a LINK to the content bundle that holds the law, the record HELD
    #: there itself (a refusal, an error, a pipelined layout's law, a
    #: measure table beside one), or bytes no reader can answer from.
    STORED_KINDS = ("link", "held", "unreadable")

    def storedKind(self, key: str, recordId: str) -> str:
        """Which of `STORED_KINDS` a record of this bundle is, as stored.

        Not as its name suggests: a name is a function of its layout
        (`StepLawKey.record_name`), and one layout is served on one card
        (linked) and refused on another (held), under that same name. Only
        the record says.

        A previous release's records answer `content_key` with None whatever
        they hold, their code having moved, so an audit across generations
        (`tools/sol_formula_diff.py`) asks here — and gets a kind, never a
        number. `unreadable` is its own answer and not folded into `held`:
        the bytes of a link and of a law are compared differently, so a
        record whose bytes cannot be read is one the audit must name rather
        than assume about.
        """
        stored = self.pool.storedRecord(key, recordId)
        if not isinstance(stored, dict):
            return "unreadable"
        return "link" if stored.get("link") else "held"

    def manifest(self, key: str) -> Any:
        return self.pool.manifest(key)

    def recordIds(self, key: str) -> Any:
        return self.pool.recordIds(key)

    def recordTrace(self, key: str, recordId: str) -> Any:
        return self.pool.recordTrace(key, recordId)

    @property
    def root(self) -> Any:
        """The bare pool's directory: content bundles live beside the
        environment bundles that link them, so an artifact of the directory holds both."""
        return self.pool.root

    def liveKeys(self) -> set[str]:
        """The bundles a reader of this code can reach: every environment
        bundle whose manifest is the current canonical walk record
        (`walkManifestIsValid`) AND out of which some record reads, plus
        every content bundle those records link to.

        Both halves are needed, and the second is the one a directory
        predicate cannot answer. A manifest states the record schema and
        the producer's facts, neither of which moves with the ENGINE
        version, while a record is answered only to the code that computed
        it (`SolPool.record`: a trace that went stale reads as a miss). So
        an earlier engine's bundle has a valid manifest and not one
        readable record — live by the manifest alone, it would be shipped
        whole while the content it links, which no record could name, was
        pruned beside it. The reader is the judge of what a reader can
        reach."""
        live: set[str] = set()
        for key in self.pool.bundleKeys():
            if not walkManifestIsValid(self.pool.manifest(key)):
                continue
            linked: set[str] = set()
            read = False
            for _recordId, value in self.pool.records(key):
                read = True
                if isinstance(value, dict) and value.get("link"):
                    linked.add(value["link"])
            if read:
                live.add(key)
                live |= linked
        return live

    def prune(self) -> tuple[int, int]:
        """Delete every bundle `liveKeys` does not name; `(kept, removed)`.
        Refused while nothing is live — before a warm of this code has
        produced its bundles, pruning would leave readers nothing at all."""
        live = self.liveKeys()
        if not live:
            raise ValueError(
                f"no current bundle under {self.root}: warm this code first, "
                "then prune what it does not read")
        removed = sum(int(self.pool.delete(key))
                      for key in self.pool.bundleKeys() if key not in live)
        return len(live), removed


# One process reads and writes one pool. Distinct wrappers around the same
# directory would still be correct on disk, but they would split the hot record
# cache and make the data layer harder to reason about.
sharedSolPool = ServingLawPool(defaultPool())
