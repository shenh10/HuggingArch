"""The process-wide registry of walks shared by estimate and plan.

A `StepCells` value is the in-process owner of one model/deployment/precision
family's symbolic walks. Capacity uses one for every point of an estimate; the
Kernel Bench planner needs the same family when it turns those walks into
physical measurement jobs. Before this module each entry point constructed its
own `StepCells`, so a plan and an estimate in the same process could hold two
walks for the same facts even though both were careful to walk only once
*within* their own call.

This is deliberately not the durable `WalkKey` tier (`measure.scope.of_walk`):
it is a bounded, in-process derivation registry. It names the model's result
version, the checkpoint config a binding may read, the deployment and the
precision profile — the facts `StepCells` is a function of — and never a
point, card price, framework view or measurement.
Framework bindings, pipeline stages and timed-stack projections are readers
attached to a cell (`Cell.serving`, keyed there by exactly those facts), so a
plan's measurable-launch projection and an estimate's served view share the
symbolic walk without being forced to expose the same row subset.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass, field
import threading
from typing import Any, Callable, FrozenSet, Optional, Tuple

from backend.fingerprint import data_version
from backend.measure.cache import (KeyedCache, MemoryBackend, per_job,
                                        deep_size_of, reachable_ids)
from backend.measure.scope import make_key

from .step_eval import StepCells


@dataclass(frozen=True)
class WalkCellKey:
    """What a family of shared walks is a function of."""
    model_id: Optional[str]
    version: str
    config: str
    parallel: str
    precision: str
    shipped_dtype: Tuple[Optional[str], Optional[str]] = (None, None)

    def key(self) -> str:
        return make_key("walk-cells", self.model_id, self.version, self.config,
                        self.parallel, self.precision, self.shipped_dtype)


@dataclass
class SharedWalkCells:
    """One registry entry: the resolved spec, its cells, and derived readers.

    `readers` holds the expensive whole-family projections that sit above the
    symbolic walks but below a consumer (capacity's placement/budget basis).
    A reader is named by its owner and built only by the function that owns the
    concept; the registry provides identity and memoisation, not a second
    derivation.
    """
    resolved: Any
    cells: StepCells
    key: WalkCellKey
    cache_key: str
    _readers: dict[str, Any] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def reader(self, name: str, build: Callable[[], Any]) -> Any:
        """A named projection of this one walk family, built once."""
        with self._lock:
            built = name not in self._readers
            if built:
                self._readers[name] = build()
            reader = self._readers[name]
        # The family grows when a reader is BUILT — it walked and attached
        # state to `cells` that the cache sized this entry before. A read of
        # a reader already built grows nothing, so it re-accounts nothing.
        if built:
            self.account()
        return reader

    def account(self) -> bool:
        """Re-measure this family under `WALK_CELLS`' byte budget."""
        return WALK_CELLS.resize(self.cache_key, self)


#: A family's size is its OWN bytes: everything reachable from the entry
#: minus everything the resolved spec already reaches (`reachable_ids`),
#: which every family of that model shares. The plain rule charged a family
#: the spec it merely references — 19MB for a family whose own state
#: measured 1MB — and a budget on that rule evicted on accounting, not on
#: memory. Measured over the corpus's families: ~1MB own state each
#: (row metadata; almost no expression objects), so the whole corpus of
#: model x mode x degree families is a few GB of walk state plus one spec
#: per model.
#: The ids a resolved spec reaches, by the spec's content version: every
#: family of one model shares the spec's objects, but a caller hands each
#: family its own equal instance of the spec, so an id-keyed memo missed on
#: all of them and each family store walked the spec's ninety-five thousand
#: objects again — the accounting must not outweigh what it accounts for.
#: `data_version` is the same content fingerprint the family key already
#: names the spec by, measured at ~1ms.
#: Bounded, and not only by the job it belongs to: the warm drops it
#: between jobs (`per_job`) but a server installs no such hook, and one
#: entry holds its model's whole spec (~19MB). A spec is reached by the
#: families of one model, which a reader asks for together, so the few most
#: recently asked cover the working set; the cap is the declared upper
#: bound a lifetime alone does not give.
_SPEC_IDS_MAX = 8
_SPEC_IDS: "OrderedDict[str, Tuple[Any, FrozenSet[int]]]" = OrderedDict()
#: One lock over get / insert / move / evict: `MemoryBackend` calls
#: `size_of` outside its own lock, so two threads measure families at once
#: and a `move_to_end` beside another thread's `popitem` would raise in the
#: middle of the memory accounting. `_KEPT_OVERLAYS` holds its own the same
#: way.
_SPEC_IDS_LOCK = threading.RLock()


def _family_size(family: SharedWalkCells) -> int:
    """One family's charge against the byte budget: its own bytes, not the
    spec every family of its model shares (`resolved`).

    The rule is over the family a caller puts, whatever the tier holds it
    inside — `KeyedCache` hands this what was put (`size_of`), on both the
    put and the re-account path. It once read a `resolved` off what the tier
    stores, which is an entry of the cache's own making and has none, so the
    discount never applied and every family was charged the whole spec it
    merely references: the plain rule this one was written to replace.
    """
    resolved = family.resolved
    version = data_version(resolved)
    with _SPEC_IDS_LOCK:
        held = _SPEC_IDS.get(version)
        if held is not None:
            _SPEC_IDS.move_to_end(version)
    if held is None:
        # The spec is held beside its ids: an id in the memo names this
        # very object, whatever else equal content later replaces it. Walked
        # outside the lock — it is the expensive half — and the loser of a
        # race holds an equal answer, so either may stand.
        held = (resolved, reachable_ids(resolved))
        with _SPEC_IDS_LOCK:
            _SPEC_IDS[version] = held
            _SPEC_IDS.move_to_end(version)
            while len(_SPEC_IDS) > _SPEC_IDS_MAX:
                _SPEC_IDS.popitem(last=False)   # the least recently asked
    return deep_size_of(family, ignore=held[1])


# A process-local memo, not an estimate-result cache: every model/deployment
# family the process has asked for, and at most this much of their own walk
# state. `StepCells` and the readers attached to each cell provide the
# finer-grained bounds below this entry; a family larger than the whole
# budget is returned to its caller but not retained. The caps once held
# sixteen families and 768MB, and measured on the plain rule they looked
# right: the true cost of a family was a tenth of what the accounting
# charged, so the corpus now fits with room to spare.
WALK_CELLS_MEMORY_BYTES = 6 * 1024 * 1024 * 1024
WALK_CELLS_MAX_FAMILIES = 4096
WALK_CELLS = KeyedCache(
    "walk_cells",
    MemoryBackend(max_entries=WALK_CELLS_MAX_FAMILIES,
                  max_bytes=WALK_CELLS_MEMORY_BYTES),
    single_flight=True,
    size_of=_family_size)
# Both registries are one job's model's: the families it walked, and the
# spec whose objects they share (`per_job`, dropped between a warm worker's
# jobs). A held spec is ~19MB and nothing but its own model's families reads
# it.
def _forget_spec_ids() -> None:
    """Drop every held spec and its ids (`per_job`)."""
    with _SPEC_IDS_LOCK:
        _SPEC_IDS.clear()


# Each registry declares the clear of what THIS PROCESS holds
# (`clear_local`, never `clear`: the shared tier is every process's).
per_job(WALK_CELLS.clear_local)
per_job(_forget_spec_ids)


def shared_walk_cells(resolved: Any, parallel: Any, precision: Any, *,
                      model_id: Optional[str] = None) -> SharedWalkCells:
    """The `StepCells` for one model, deployment and precision.

    `parallel` and `precision` are their canonical domain objects
    (`ParallelConfig`, `PrecisionProfile`), not request dictionaries: this is
    below the HTTP boundary, where spelling has already been resolved once.
    The raw config is named beside the engine version because a framework
    binding may read checkpoint fields (the Mamba scan chunk, for example)
    that the model footprint digest does not change.
    """
    key = WalkCellKey(model_id=model_id, version=data_version(resolved),
                      config=json.dumps(resolved.config, sort_keys=True,
                                        default=str, separators=(",", ":")),
                      parallel=repr(parallel), precision=precision.key,
                      shipped_dtype=resolved.shipped_dtype())

    def build() -> SharedWalkCells:
        return SharedWalkCells(resolved, StepCells(), key, key.key())

    entry = WALK_CELLS.get_or_compute(key.key(), build)
    return entry
