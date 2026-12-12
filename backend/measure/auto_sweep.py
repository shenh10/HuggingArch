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
  * `sweep_keys` (the union of every point's keys) and `look_up` (the one
    lookup over `MeasurementScope`).

Shared measured data primitives (`PointMeasure`, `MeasuredFormula`,
`MeasuredTrack`, `Folded`, coverage `STATES`, `blend`, `partial_of`) live in
`measured.py`; symbolic law compilation/evaluation lives in `law_compile.py`;
record-level matrix folds (`MeasureMatrix`, `fold_point`) live in
`measure_matrix.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, List, Sequence, Tuple

from . import lookup as _lookup
from .lookup import Key
from .measured import PointMeasure
from .pool import map_cells
from .scope import MeasurementScope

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
