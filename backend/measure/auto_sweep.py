"""Sweeps: one walk per cell, substitution per point, one Kernel Bench lookup
per sweep (docs/auto_sweep.md).

A sweep asks one estimate question at many points. A *cell* is what changes
the program the engine walks (model, parallel layout, context, phase,
pipeline stage); walking it is the expensive part, so it happens once. A
*point* inside a cell differs only in what the cell's laws take as symbols
(the batch, the card), so it is priced by substituting into them. Every point
names the Kernel Bench keys of its rows; the sweep looks the union up once.

This module is the engine and knows nothing about models. What a cell's walk
produces, what the roofline law is, which key a row has and how a measured
row is selected are the estimator's (`backend.inference`), which calls in
with them; the boundary is plain data — law text, numbers, key tuples — so a
cell can be walked in a worker process and the lookup made in the API's.

  * `Cell` — one walk and the points it prices; `walk_cells` maps a walk over
    cells (the pool's `map_cells`, or the caller's mapper: the API passes
    its deadline-bound one).
  * `evaluate` / `compiled` — law text at a point's binding, compiled once
    per text, exactly (the one compiler: the estimator's row and step laws
    compile here too).
  * The measured side: `PointMeasure` (one phase of one point before any
    measurement: each row's key or why it has none, its launches per step,
    its structural weight), `sweep_keys` (the union of every point's keys),
    `look_up` (the one lookup), `MeasuredFormula` (the measured total
    Σ w_k·n_k·T_k as law text, written by the estimator's one step
    aggregation, read at one point or over a matrix of points) and
    `MeasuredTrack` (the fold and its coverage).

The measured total is all or nothing. Each row is in exactly one coverage
state (`STATES`); the total exists only when every row is `measured`, and a
point that has none reports how many rows are measured and which keys or ops
are in each other state. A row with zero cost — its own FLOPs, access bytes
and comm bytes all 0 — is measured at 0: it is not a symbol and never
missing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import (Any, Callable, Dict, Iterable,
                    List, Mapping, Optional, Sequence, Tuple)

from . import lookup as _lookup
from .lookup import Key
from .measure_matrix import MeasureMatrix
from .measured import (  # noqa: F401 - re-exported for callers of auto_sweep
    AMBIGUOUS,
    DECLINED,
    DECLINED_REASON,
    MEASURED,
    MISSING,
    MISSING_PROJECTION,
    MISSING_SIGNATURE,
    PIPELINE_STAGE,
    STATES,
    UNPLACED,
    UNPLACED_REASONS,
    ZERO_LAUNCH,
    MeasuredFormula,
    MeasuredTrack,
    _ExactPrinter,
    _FloatPrinter,
    _SCALAR_ONLY,
    _VectorPrinter,
    _compiled_law,
    _eachLawInOrder,
    _each_law_once,
    _exact_div,
    blend,
    compile_law,
    compile_law_float,
    compile_law_vector,
    evaluate,
    exact_div,
    key_label,
    partial_of,
)
from .pool import map_cells
from .scope import MeasurementScope

@dataclass(frozen=True)
class PointMeasure:
    """One phase of one point before measurement — plain data a worker hands
    back: per row its lookup key (None when it has none), its launches per
    step, and what it is when it is not looked up (`measured` for a zero-cost
    row, `unplaced` / `declined` for a row with no key, with `labels` /
    `reasons` saying which); the phase's formula; and what the selection of a
    measured row reads (`context`: the strategy, the framework, the card —
    the estimator's, opaque here)."""

    keys: Tuple[Optional[Key], ...]
    launches: Tuple[float, ...]
    unkeyed: Tuple[Optional[str], ...]
    labels: Tuple[str, ...]
    reasons: Tuple[str, ...]
    formula: MeasuredFormula
    context: Any = None
    #: What the selection reads of each row beside its key (the estimator's,
    #: opaque here; plain data), or empty when it reads nothing.
    inputs: Tuple[Any, ...] = ()
    #: Per-row selection contexts. Empty uses `context` for every row; a
    #: chunk fold retains an unsafe duplicate-key group whose contexts differ.
    contexts: Tuple[Any, ...] = ()
    #: The per-op row's aggregation id, kept parallel to every other row field.
    #: Empty means an older serialized measure; it has no structured details.
    aggregation_ids: Tuple[str, ...] = ()
    #: Each term's SOL time at the point — one occurrence, before the
    #: formula's weight, the leaf the SOL total adds (`StepSum.total` over
    #: `t_op`) — or None where the producer has none (a pipeline stage not
    #: walked here). Empty when the producer states none: a pool point,
    #: whose SOL is a function of the floors its reader picks
    #: (`row_roofline.FloorForm.terms_at`).
    sol: Tuple[Optional[float], ...] = ()

    def __post_init__(self) -> None:
        n = len(self.keys)
        if self.inputs and len(self.inputs) != n:
            raise ValueError("a point measure states every field once per row")
        if self.contexts and len(self.contexts) != n:
            raise ValueError("a point measure states every field once per row")
        if not (len(self.launches) == len(self.unkeyed) == len(self.labels)
                == len(self.reasons) == len(self.formula.zero_cost) == n):
            raise ValueError("a point measure states every field once per row")
        if self.aggregation_ids and len(self.aggregation_ids) != n:
            raise ValueError("a point measure states every field once per row")
        if self.sol and len(self.sol) != n:
            raise ValueError("a point measure states every field once per row")
        for k, u, z in zip(self.keys, self.unkeyed, self.formula.zero_cost, strict=True):
            if z and u != MEASURED:
                raise ValueError("a zero-cost row is measured at 0")
            if not z and (k is None) == (u is None):
                raise ValueError("a row has a key, or a state saying why it has none")
        for _key, state, reason, zero in zip(
                self.keys, self.unkeyed, self.reasons,
                self.formula.zero_cost, strict=True):
            structured = bool(self.aggregation_ids)
            if zero and reason not in (*(("",) if not structured else ()),
                                       ZERO_LAUNCH):
                raise ValueError("a zero-cost row says why it was measured at 0")
            if (state == UNPLACED
                    and reason not in (*(("",) if not structured else ()),
                                       *UNPLACED_REASONS)):
                raise ValueError(
                    f"unknown unplaced reason {reason!r}; one of {UNPLACED_REASONS}")

    def key_set(self) -> List[Key]:
        """The keys this point looks up."""
        return [k for k, z in zip(self.keys, self.formula.zero_cost, strict=True)
                if k is not None and not z]

    def fold(self, select: Callable[[Key, Any, str, Any], Tuple[Optional[float], str, Any]]
             ) -> Any:
        """The measurement at this point, as one row of a `MeasureMatrix`.

        `select(key, context,
        label, inputs)` is the estimator's selection over the sweep's one
        lookup (`label` the row's own, which a kernel pin reads; `inputs`
        what it reads of the row): one launch's time, `measured` and what it
        says of the measurement (`detail`, opaque), or None, `missing` /
        `ambiguous` and None."""
        return MeasureMatrix.of_measures([self]).fold(select)[0]

    def to_json(self) -> Dict[str, Any]:
        """Plain data, compact: every string (key fields, labels) once in a
        table, each key and label an index into it — a point's keys repeat
        their card, phase and dtype environment on every row."""
        table: Dict[str, int] = {}

        def ix(text: str) -> int:
            return table.setdefault(text, len(table))
        return {"strings": None,  # filled below, after every index is taken
                "keys": [[ix(f) for f in k] if k is not None else None for k in self.keys],
                "labels": [ix(label) for label in self.labels],
                "launches": list(self.launches), "unkeyed": list(self.unkeyed),
                "reasons": list(self.reasons),
                **({"aggregation_ids": list(self.aggregation_ids)}
                   if self.aggregation_ids else {}),
                "zero_cost": list(self.formula.zero_cost),
                "formula": self.formula.text, "context": self.context,
                "inputs": list(self.inputs),
                **({"contexts": list(self.contexts)}
                   if self.contexts else {}),
                **({"sol": list(self.sol)} if self.sol else {})} | {"strings": list(table)}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "PointMeasure":
        strings = d["strings"]
        return cls(tuple(Key(*(strings[i] for i in k)) if k is not None else None
                         for k in d["keys"]),
                   tuple(float(n) for n in d["launches"]), tuple(d["unkeyed"]),
                   tuple(strings[i] for i in d["labels"]), tuple(d["reasons"]),
                   MeasuredFormula(d["formula"], tuple(d["zero_cost"])),
                   d.get("context"), tuple(d.get("inputs") or ()),
                   tuple(d.get("contexts") or ()),
                   tuple(d.get("aggregation_ids") or ()),
                   tuple(None if v is None else float(v)
                         for v in d.get("sol") or ()))


@dataclass(frozen=True)
class Folded:
    """A point measure at one point: per term `(state, measured time per
    step or None, label, detail)` — `detail` the selection's word on a
    measured row, the reason on a declined one — and the totals the one
    formula gives: the whole (`track`) and any part (`subtotal`)."""

    measure: PointMeasure
    rows: Tuple[Tuple[str, Optional[float], str, Any], ...]
    times: Tuple[Optional[float], ...]

    @property
    def track(self) -> MeasuredTrack:
        """The coverage of every term, and the formula's total at full
        coverage."""
        # The verdict rides in the selection's badge, which is where the
        # row's own `cross_check` arrives (`op_calibration`'s measured
        # badge). A measured row with no badge is one nothing was looked up
        # for — a zero-cost term — and has nothing to be unchecked.
        unchecked = sum(
            1 for state, _t, _label, detail in self.rows
            if state == MEASURED and isinstance(detail, dict)
            and ((detail.get("source_badge") or {}).get("cross_check")
                 or "passed") != "passed")
        track = MeasuredTrack.of(
            ((state, label, detail if state in (DECLINED, UNPLACED) else "")
             for state, _t, label, detail in self.rows),
            unchecked=unchecked,
            aggregation_ids=self.measure.aggregation_ids)
        if not track.complete:
            return track
        return track.with_total(self.measure.formula.at(self.measure.launches, self.times))

    @property
    def measured_terms(self) -> Tuple[int, ...]:
        """The terms with a measured time (a zero-cost term among them)."""
        return tuple(k for k, row in enumerate(self.rows) if row[0] == MEASURED)

    @property
    def measured_part_s(self) -> float:
        """The formula's share of the measured terms: what the partial
        track puts in place of their SOL."""
        return self.measure.formula.at(self.measure.launches, self.times,
                                       self.measured_terms)

    def partial(self, t_sol: Optional[float]) -> Optional[Dict[str, float]]:
        """The partial track off the measure's own SOL leaves
        (`partial_of`)."""
        return partial_of(self.measure.formula, self.measured_terms,
                          self.measured_part_s, self.measure.sol, t_sol)

    def subtotal(self, terms: Iterable[int]) -> Optional[float]:
        """The formula's share of `terms` — a draft's forwards, a module's
        subtree — only when every one of them is measured; else None."""
        terms = list(terms)
        if not terms or any(self.rows[k][0] != MEASURED for k in terms):
            return None
        return self.measure.formula.at(self.measure.launches, self.times, terms)


def sweep_keys(measures: Iterable[PointMeasure]) -> List[Key]:
    """Every key the sweep's points look up, each once, in first-seen order."""
    return list(dict.fromkeys(k for m in measures for k in m.key_set()))


def look_up(scope: MeasurementScope, keys: Sequence[Key]) -> _lookup.Lookup:
    """The sweep's one lookup: the candidate rows of every key under `scope`
    (`measure.lookup.lookup`; `NONE` asks nothing)."""
    return _lookup.lookup(scope, keys)


# ---------------------------------------------------------------------------
# Cells.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    """One walk and the points it prices: `walk` is the plain data the
    estimator's walk reads (picklable — it may run in a worker), `points`
    the coordinates substituted inside it."""

    walk: Any
    points: Tuple[Any, ...] = field(default=())


def walk_cells(walk: Callable[[Cell], Any], cells: Sequence[Cell], *,
               mapper: Callable[[Callable[[Cell], Any], List[Cell]], List[Any]] = map_cells
               ) -> List[Any]:
    """One walk per cell, in cell order: `walk` mapped over `cells` — across
    the process pool by default (`pool.map_cells`), or by the caller's
    mapper. `walk` must be a top-level function."""
    return list(mapper(walk, list(cells)))
