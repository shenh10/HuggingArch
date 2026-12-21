"""Canonical SOL laws: one walked formula, every serving point substituted.

This layer is deliberately smaller than an estimate: it carries a phase's
SOL account and time as SymPy laws over workload and card symbols, with the
common subexpressions named once. Per-op rows, module tables, shapes and
display formulas belong to an explicit breakdown request and are not stored
here.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import sympy as sp

from backend.arch.law_text import read_walk_law
from backend.arch.eval.analysis import Point
from backend.measure.law_compile import (
    _ExactPrinter, _eachLawInOrder, compile_law_float, compile_law_vector,
    exact_div,
)
from backend.measure.measured import MeasuredFormula, PointMeasure

from .capacity import (
    OtherCard,
    max_batch_rung,
    CapacityKnobs,
    capacity_ceilings,
    _restamp_gpu,
    _capacity_pending,
    _capacity_preparation,
    _point_rows,
    point_served,
    without_step,
)
from backend.arch.eval.domain import EVERYWHERE, AnotherWalk, WalkDomain
from backend.arch.eval.transforms import Workload
from .card import Card
from .comm_cost import CollectiveSignature
from .gpu_specs import hbm_bytes, load_gpu_specs, peak_flops_for_dtype, peak_hbm_bw
from .phases import Speculation, phase_binding, phase_throughput, step_tokens
from .parallel_config import ParallelConfig
from .prefill_geometry import PrefillChunkSchedule, PrefillEndpointGeometry
from backend.measure.measure_matrix import (MeasureMatrix, stored_context,
                                           stored_key)
from .row_roofline import (FloorForm, FloorTerm, StepSum, candidate_symbols,
                           floor_of, law_symbol)
from .overlap import (OverlapPolicy, OverlapStage,
                        is_cp_ulysses_comm, row_stage)
from .pricing_policy import PricingPolicy, RooflineFloors
from .sol_data import walkRecordSchema as servingLawSchema
from .calibration_overlay import point_keys
from .speculative_draft import SpeculativeDraft
from .serving_view import servingCapacityView
from backend.code_trace.memo import memoize
from .sweep_grid import (
    FRONTIER_BATCH_GRID,
    SPEC_DRAFT_TOKENS,
    GALLERY_SEQ_LENS,
)
from .batch_sweep import point_measures


#: A step law's per-term outputs are `term_<k>`, k the step term's index
#: (`StepSum.terms`, the measured formula's), each its share of `t_sol_s`.
_TERM = "term_"
_MEASURE_POINTS_SCHEMA = "measure-points-v9"

# One draft law serves every speculative K and both ways a step is counted:
# the walk says which draft stack exists, and this symbol how many of its
# forwards a point runs — K when the draft is counted (draft + target), 0 when
# the step is the target's verify alone (`_lawPoint`).
draftForwardsLaw = law_symbol("draft_forwards")


def _csePreservingExtrema(values: Sequence[sp.Expr]):
    """CSE without asking SymPy to compare the arms of a `Max`/`Min`.

    A roofline extremum is written as-written: its arms can hold `Cases`, so
    SymPy cannot order them until every axis is numeric. CSE rebuilds function
    applications by calling their constructors again, and ``Max(...)``'s
    constructor tries that comparison. An inert application therefore stands in
    for the extremum's *constructor* while CSE runs; its arguments stay visible,
    so the shape and byte subterms repeated by many extrema are still named
    once. The restored graph still prints the law language's as-written
    ``Max`` / ``Min``.
    """
    extrema: dict[sp.Expr, sp.Expr] = {}

    def mask(expr: sp.Expr) -> sp.Expr:
        if not isinstance(expr, sp.Basic) or not expr.args:
            return expr
        args = tuple(mask(arg) for arg in expr.args)
        if isinstance(expr, sp.Max):
            inert = _InertMaximum(*args)
        elif isinstance(expr, sp.Min):
            inert = _InertMinimum(*args)
        else:
            if not args:
                return expr
            return expr.func(*args)
        extrema[inert] = expr
        return inert

    # Every node is rebuilt as written; one context for the whole walk, as
    # entering and leaving `evaluate(False)` clears SymPy's cache each time.
    with sp.evaluate(False):
        masked = [mask(value) for value in values]
    definitions, reduced = sp.cse(
        masked, symbols=sp.numbered_symbols("u"), order="canonical", list=True)

    def restore(expr: sp.Expr) -> sp.Expr:
        if expr in extrema:
            return extrema[expr]
        if isinstance(expr, _InertMaximum):
            args = tuple(restore(arg) for arg in expr.args)
            with sp.evaluate(False):
                return sp.Max(*args)
        if isinstance(expr, _InertMinimum):
            args = tuple(restore(arg) for arg in expr.args)
            with sp.evaluate(False):
                return sp.Min(*args)
        if not isinstance(expr, sp.Basic) or not expr.args:
            return expr
        args = tuple(restore(arg) for arg in expr.args)
        if all(new is old for new, old in zip(args, expr.args, strict=True)):
            return expr
        return expr.func(*args)

    return ([(symbol, restore(value)) for symbol, value in definitions],
            [restore(value) for value in reduced])


class _InertMaximum(sp.Function):
    """`Max` during CSE: an application, never a comparison."""

    @classmethod
    def eval(cls, *_args):
        return None


class _InertMinimum(sp.Function):
    """`Min` during CSE: an application, never a comparison."""

    @classmethod
    def eval(cls, *_args):
        return None


def _withoutITE(expr: sp.Expr) -> sp.Expr:
    """Rewrite SymPy's printed ITE as the law language's Piecewise."""
    if not isinstance(expr, sp.Basic) or not expr.args:
        return expr
    old_args = expr.args
    args = [_withoutITE(arg) for arg in old_args]
    if expr.func == sp.ITE:
        return sp.Piecewise((args[1], args[0]), (args[2], sp.true))
    if any(new is not old for new, old in zip(args, old_args, strict=True)):
        return expr.func(*args)
    return expr


def _replaceKeepingShape(expr: sp.Expr, rule: Mapping[sp.Expr, sp.Expr]):
    """Substitute without rebuilding an unevaluated parent eagerly.

    A graph is as-written: `Max` may hold `Cases` that are not orderable until
    a point is numeric. Plain `xreplace` rebuilds changed parents with global
    evaluation on; this walks the tree and constructs changed parents under
    `evaluate(False)`.
    """
    if expr in rule:
        return rule[expr]
    if not isinstance(expr, sp.Basic) or not expr.args:
        return expr
    args = tuple(_replaceKeepingShape(arg, rule) for arg in expr.args)
    if all(new is old for new, old in zip(args, expr.args, strict=True)):
        return expr
    with sp.evaluate(False):
        return expr.func(*args)


@memoize(maxsize=32768)
def _read(text: str, local: frozenset[str]) -> sp.Expr:
    def symbol(name: str) -> sp.Symbol:
        if name in local:
            return sp.Symbol(name)
        return law_symbol(name)

    return read_walk_law(text, symbol=symbol)


@memoize(maxsize=1024)
def _compiledGraphFloat(inputs: tuple[str, ...],
                        definitions: tuple[tuple[str, str], ...],
                        outputs: tuple[tuple[str, str], ...]):
    """EXPERIMENT (exp/float-projection): `_compiledGraph`'s float twin —
    the same parse and CSE discipline, compiled for machine floats."""
    localNames: set[str] = set()
    byDefinition: dict[sp.Expr, sp.Expr] = {}
    exprs: list[sp.Expr] = []
    internalNames: set[str] = set()
    for index, (name, text) in enumerate(definitions):
        expr = _replaceKeepingShape(
            _read(text, frozenset(localNames)), byDefinition)
        variable = sp.Symbol(f"_law{index}")
        byDefinition[sp.Symbol(name)] = variable
        internalNames.add(variable.name)
        localNames.add(name)
        exprs.append(expr)
    for _name, text in outputs:
        exprs.append(_replaceKeepingShape(
            _read(text, frozenset(localNames)), byDefinition))
    by_name = {symbol.name: symbol for expr in exprs
               for symbol in expr.free_symbols}
    return compile_law_float(
        [by_name.get(name, sp.Symbol(name)) for name in inputs]
        and exprs, inputs)


@memoize(maxsize=1024)
def _compiledGraphVector(inputs, definitions, outputs):
    """`_compiledGraph`'s numpy twin: every input may be an array, every
    output an array of the broadcast shape. For the whole-grid projection."""
    localNames = set()
    byDefinition = {}
    exprs = []
    internalNames = set()
    for index, (name, text) in enumerate(definitions):
        expr = _replaceKeepingShape(
            _read(text, frozenset(localNames)), byDefinition)
        variable = sp.Symbol(f"_law{index}")
        byDefinition[sp.Symbol(name)] = variable
        internalNames.add(variable.name)
        localNames.add(name)
        exprs.append(expr)
    for _name, text in outputs:
        exprs.append(_replaceKeepingShape(
            _read(text, frozenset(localNames)), byDefinition))
    return compile_law_vector(exprs, inputs)


@memoize(maxsize=1024)
def _compiledGraph(inputs: tuple[str, ...],
                   definitions: tuple[tuple[str, str], ...],
                   outputs: tuple[tuple[str, str], ...]):
    """One CSE graph as one exact program, compiled once.

    Each definition becomes an assignment to the variable every later
    expression reads. A point no longer interprets the graph node by node;
    it substitutes into the same immutable program.
    """
    localNames: set[str] = set()
    byDefinition: dict[sp.Expr, sp.Expr] = {}
    exprs: list[sp.Expr] = []
    internalNames: set[str] = set()
    for index, (name, text) in enumerate(definitions):
        expr = _replaceKeepingShape(
            _read(text, frozenset(localNames)), byDefinition)
        variable = sp.Symbol(f"_law{index}")
        byDefinition[sp.Symbol(name)] = variable
        internalNames.add(variable.name)
        localNames.add(name)
        exprs.append(expr)
    for _name, text in outputs:
        exprs.append(_replaceKeepingShape(
            _read(text, frozenset(localNames)), byDefinition))
    by_name = {symbol.name: symbol for expr in exprs
               for symbol in expr.free_symbols}
    stray = sorted(set(by_name) - set(inputs) - internalNames)
    if stray:
        raise ValueError(f"laws read {stray}, which the point does not bind "
                         f"(it binds {sorted(inputs)})")
    return sp.lambdify(
        [by_name.get(name, sp.Symbol(name)) for name in inputs],
        list(exprs),
        modules=[{"math": math, "Fraction": Fraction,
                  "_law_div": exact_div}],
        printer=_ExactPrinter,
        cse=_eachLawInOrder)


#: EXPERIMENT (exp/float-projection): read once; the exact program stays
#: the default and the oracle.
_FLOAT_LAWS = os.environ.get("HA_SOL_LAW_FLOAT", "1").strip() != "0"

#: The one compiler a scalar law program is built with — exact or float,
#: chosen by `_FLOAT_LAWS` here and nowhere else. A point's evaluation
#: (`LawGraph.evaluate`) and a step's floor terms (`_floorTerms`) both read
#: it, so the knob governs the whole serving path, not half of it.
_compiledLaw = _compiledGraphFloat if _FLOAT_LAWS else _compiledGraph


@dataclass(frozen=True)
class LawGraph:
    """A CSE graph: external inputs, local definitions, named outputs."""

    inputs: tuple[str, ...]
    definitions: tuple[tuple[str, str], ...]
    outputs: dict[str, str]

    @classmethod
    def of(cls, exprs: Mapping[str, sp.Expr]) -> "LawGraph":
        names = list(exprs)
        values = [_withoutITE(exprs[name]) for name in names]
        replacements, reduced = _csePreservingExtrema(values)
        outputs = {
            name: sp.sstr(value)
            for name, value in zip(names, reduced, strict=True)
        }
        inputs = tuple(sorted(
            {symbol.name for expr in values for symbol in expr.free_symbols}))
        definitions = tuple((symbol.name, sp.sstr(expr))
                            for symbol, expr in replacements)
        return cls(inputs, definitions, outputs)

    def to_json(self) -> dict[str, Any]:
        return {"inputs": list(self.inputs),
                "definitions": [[name, text] for name, text in self.definitions],
                "outputs": self.outputs,
                }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "LawGraph":
        if "program" in value:
            raise ValueError("a law graph carries law text only")
        return cls(tuple(value["inputs"]),
                   tuple((name, text) for name, text in value["definitions"]),
                   dict(value["outputs"]))

    def termOutputs(self, terms: Sequence[int] | None = None
                    ) -> tuple[str, ...]:
        """The step's term outputs (`term_0`, `term_1`, …), in term order:
        each the term's share of `t_sol_s` (`StepSum.term_laws`). A subset
        names the routed exchanges an overlap mode acts on."""
        count = sum(1 for name in self.outputs if name.startswith(_TERM))
        if not count:
            raise ValueError(
                "the law names no step term: not a law of this schema")
        if terms is None:
            return tuple(self.outputs[f"{_TERM}{k}"] for k in range(count))
        if any(k < 0 or k >= count for k in terms):
            raise ValueError(f"term indices {terms} are outside 0..{count - 1}")
        return tuple(self.outputs[f"{_TERM}{k}"] for k in terms)

    def floorForm(self, point: Mapping[str, Any],
                  floorCard: "FloorCard", *,
                  terms: Sequence[int] | None = None) -> FloorForm:
        """The step at `point` on a card as a function of the two floors,
        each step term kept apart under its index (`_FloorTerms`,
        `FloorForm.termwise`): the one form every floor is substituted
        into, and the one a measured term is swapped out of."""
        return _floorTerms(self.inputs, self.definitions,
                           self.termOutputs(terms)).form(
            point, floorCard.zero, floorCard.unit, self.inputs)

    def floorForm_batch(self, points: Sequence[Mapping[str, Any]],
                        floorCard: "FloorCard", *,
                        terms: Sequence[int] | None = None) -> list["FloorForm"]:
        """Every point's floor form in one numpy call pair."""
        return _floorTerms(self.inputs, self.definitions,
                           self.termOutputs(terms)).form_batch(
            points, floorCard.zero, floorCard.unit, self.inputs)

    def evaluate(self, binding: Mapping[str, Any]) -> dict[str, Any]:
        # EXPERIMENT: HA_SOL_LAW_FLOAT=1 prices a point in machine floats
        # (the exact program stays the oracle).
        program = _compiledLaw(
            self.inputs, self.definitions, tuple(self.outputs.items()))
        values = program(*(binding[name] for name in self.inputs))
        firstOutput = len(self.definitions)
        if len(values) != firstOutput + len(self.outputs):
            raise ValueError("a law program does not return its graph outputs")
        return dict(zip(
            self.outputs,
            values[firstOutput:firstOutput + len(self.outputs)],
            strict=True))


@dataclass(frozen=True)
class _FloorTerms:
    """A step law's terms by the floor each waits on, compiled once per law.

    A step's time is `Σ_k w_k x Max(arms_k)` (`StepSum`, `build_row_exprs`):
    each arm is a row's compute, memory, collective or launch time, and
    only the last two read a floor — a collective's fixed time is its link
    traversals times the link latency, plus its cross-node traversals'
    RDMA latency (`COMM_LATENCY_S_<collective>`, affine in the floor), a
    launch is `LAUNCH_S`. This is that sum read off the law's own CSE graph
    — one graph output per step term (`term_k`, `StepSum.term_laws`) —
    every weight and arm an output of one program over the graph's
    definitions; `FloorForm` is it at one point with the floors left free,
    each step term under its own index. Nothing here is a second statement
    of the law: a term whose floors sit anywhere but an affine arm of one
    max — or, for a collective's envelope, a minimum of such arms — is
    refused."""
    program: Any
    #: The same graph compiled for numpy arrays (whole-grid projection).
    program_v: Any
    firstOutput: int
    #: How many step terms the law names (`term_<k>` outputs).
    width: int
    #: Floor-free parts: (step term, weight output, value output).
    constants: tuple[tuple[int, int, int], ...]
    #: Per max: its step term, weight output and per arm (outputs, floor
    #: or None) — one output, or one per algorithm of a collective's
    #: envelope, the arm their minimum.
    terms: tuple[tuple[int, int, tuple[tuple[tuple[int, ...], Optional[str]], ...]], ...]

    def form(self, point: Mapping[str, Any], zero: Mapping[str, float],
             unit: Mapping[str, float], inputs: Sequence[str]) -> FloorForm:
        """The step's `FloorForm` at `point` on the card `zero` / `unit`
        bind with both floors 0 and 1 s: each arm read at the two (it is
        affine in its one floor), weighted, each step term apart
        (`FloorForm.termwise`)."""
        at0 = self.program(*({**point, **zero}[n] for n in inputs))
        at1 = self.program(*({**point, **unit}[n] for n in inputs))
        base = self.firstOutput
        return self._formOf(lambda index: float(at0[base + index]),
                            lambda index: float(at1[base + index]))

    def form_batch(self, points: Sequence[Mapping[str, Any]],
                   zero: Mapping[str, float],
                   unit: Mapping[str, float],
                   inputs: Sequence[str]) -> list[FloorForm]:
        """`form` at every point, the program run twice for the whole batch
        (`program_v`, each input a column across the points) and each
        point's outputs read as `form` reads them. Both arms of a `Cases`
        evaluate; the unselected one's inf/nan is discarded by `np.where`."""
        import numpy as np
        n = len(points)

        def column(name: str, floors: Mapping[str, float]):
            if name in floors:
                return floors[name]
            return np.array([point[name] for point in points])

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            at0 = [np.broadcast_to(v, (n,)) for v in
                   self.program_v(*(column(name, zero) for name in inputs))]
            at1 = [np.broadcast_to(v, (n,)) for v in
                   self.program_v(*(column(name, unit) for name in inputs))]
        base = self.firstOutput
        return [self._formOf(lambda index, i=i: float(at0[base + index][i]),
                             lambda index, i=i: float(at1[base + index][i]))
                for i in range(n)]

    def _formOf(self, at0: Callable[[int], float],
              at1: Callable[[int], float]) -> FloorForm:
        """The form off one point's outputs, `at0(k)` / `at1(k)` being
        output `k` with both floors 0 and 1 s."""
        fixed: dict[int, float] = {}
        for k, weight, value in self.constants:
            fixed[k] = fixed.get(k, 0.0) + at0(weight) * at0(value)
        maxed: dict[int, FloorTerm] = {}
        for k, weightIndex, arms in self.terms:
            w = at0(weightIndex)
            if w < 0:
                raise ValueError(
                    f"a step term is weighted {w}: a max of its arms is not "
                    "the arms' max weighted")
            a = n = 0.0
            pairs: tuple[tuple[float, float], ...] = ()
            for indices, floor in arms:
                if floor is None:
                    a = max(a, *(w * at0(index) for index in indices))
                elif floor == "latency":
                    # One pair per algorithm of the envelope; one the card
                    # cannot run never finishes and is left out
                    # (`FloorTerm.of`).
                    pairs = tuple(
                        (w * at0(index), w * (at1(index) - at0(index)))
                        if math.isfinite(at0(index)) else (math.inf, math.inf)
                        for index in indices)
                else:
                    (index,) = indices
                    v0, v1 = at0(index), at1(index)
                    if v0 != 0:
                        raise ValueError(
                            f"a launch arm is {v0} s with no launch floor")
                    n = w * v1
            if k in maxed:
                raise ValueError(f"step term {k} adds two maxima")
            maxed[k] = FloorTerm.of(a, pairs, n)
        for k, value in fixed.items():
            if value and k in maxed:
                raise ValueError(
                    f"step term {k} adds a floor-free part to a max of "
                    "floored arms: not one term of a floor form")
        return FloorForm.termwise(
            ((k, maxed.get(k) or FloorTerm(fixed.get(k, 0.0), (), 0.0))
             for k in sorted({*fixed, *maxed})), self.width)


@memoize(maxsize=1024)
def _floorTerms(inputs: tuple[str, ...],
                definitions: tuple[tuple[str, str], ...],
                outputs: tuple[str, ...]) -> _FloorTerms:
    """The term outputs' laws split into `_FloorTerms` (its docstring)."""
    exprs: dict[str, sp.Expr] = {}
    local: set[str] = set()
    for name, text in definitions:
        exprs[name] = _read(text, frozenset(local))
        local.add(name)
    floorsOf: dict[str, frozenset[str]] = {}

    def floors(expr: sp.Expr) -> frozenset[str]:
        out: set[str] = set()
        for symbol in expr.free_symbols:
            if symbol.name in exprs:
                if symbol.name not in floorsOf:
                    floorsOf[symbol.name] = floors(exprs[symbol.name])
                out |= floorsOf[symbol.name]
            else:
                kind = floor_of(symbol.name)
                if kind is not None:
                    out.add(kind)
        return frozenset(out)

    def affine(expr: sp.Expr) -> bool:
        """Whether `expr` is affine in the floors it reads: sums, products
        with one floored factor, cases over floor-free conditions."""
        if not floors(expr):
            return True
        if isinstance(expr, sp.Symbol):
            return (affine(exprs[expr.name]) if expr.name in exprs
                    else floor_of(expr.name) is not None)
        if isinstance(expr, sp.Add):
            return all(affine(arg) for arg in expr.args)
        if isinstance(expr, sp.Mul):
            floored = [arg for arg in expr.args if floors(arg)]
            return len(floored) == 1 and affine(floored[0])
        if isinstance(expr, sp.Piecewise):
            return all(not floors(cond) and affine(value)
                       for value, cond in expr.args)
        return False

    emitted: list[str] = []

    def emit(expr: Any) -> int:
        emitted.append(sp.sstr(expr))
        return len(emitted) - 1

    constants: list[tuple[int, int, int]] = []
    terms: list[tuple[int, int, tuple[tuple[tuple[int, ...], Optional[str]], ...]]] = []
    step = [0]

    def body(expr: sp.Expr) -> sp.Expr:
        while isinstance(expr, sp.Symbol) and expr.name in exprs:
            expr = exprs[expr.name]
        return expr

    def arm(expr: sp.Expr) -> tuple[tuple[int, ...], Optional[str]]:
        kinds = floors(expr)
        inner = body(expr)
        if isinstance(inner, sp.Min) and kinds == {"latency"}:
            # A collective's envelope: the minimum over its algorithms,
            # each affine in the link latency (`comm_cost.Envelope`).
            parts = [arm(part) for part in inner.args]
            if any(kind not in (None, "latency") for _i, kind in parts):
                raise ValueError(
                    f"a collective's envelope waits on a launch: {expr}")
            return tuple(i for indices, _k in parts for i in indices), "latency"
        if len(kinds) > 1 or not affine(expr):
            raise ValueError(
                f"a step term's arm is not affine in one floor: {expr}")
        return (emit(expr),), next(iter(kinds), None)

    def split(expr: sp.Expr, weight: tuple[sp.Expr, ...]) -> None:
        w = sp.Mul(*weight) if weight else sp.Integer(1)
        if not floors(expr):
            constants.append((step[0], emit(w), emit(expr)))
        elif isinstance(expr, sp.Symbol) and expr.name in exprs:
            split(exprs[expr.name], weight)
        elif isinstance(expr, sp.Add):
            for term in expr.args:
                split(term, weight)
        elif isinstance(expr, sp.Mul):
            floored = [arg for arg in expr.args if floors(arg)]
            if len(floored) != 1:
                raise ValueError(
                    f"a step term multiplies {len(floored)} floored factors")
            split(floored[0], (*weight, *(
                arg for arg in expr.args if arg is not floored[0])))
        elif isinstance(expr, sp.Max):
            arms = tuple(arm(a) for a in expr.args)
            if sum(1 for _i, kind in arms if kind == "latency") > 1 or sum(
                    1 for _i, kind in arms if kind == "launch_floor") > 1:
                raise ValueError(
                    "a step term waits on one collective and one launch")
            terms.append((step[0], emit(w), arms))
        else:
            # A term whose max SymPy folded to its one floored arm.
            terms.append((step[0], emit(w), (arm(expr),)))

    for k, output in enumerate(outputs):
        step[0] = k
        split(_read(output, frozenset(local)), ())
    floor_outputs = tuple((f"_floor{i}", text) for i, text in enumerate(emitted))
    program = _compiledLaw(inputs, definitions, floor_outputs)
    program_v = _compiledGraphVector(inputs, definitions, floor_outputs)
    return _FloorTerms(program, program_v, len(definitions), len(outputs),
                       tuple(constants), tuple(terms))


def _collectives(rows: Iterable[Mapping[str, Any]]) -> tuple[str, ...]:
    """Every collective the rows price, once, as its signature
    (`comm_cost.CollectiveSignature.key`): what `cardBinding` prices on a
    card the record is re-read on."""
    out: list[str] = []
    seen: set[str] = set()
    for row in rows:
        sig = CollectiveSignature.of(row)
        if sig is None:
            continue
        if sig.key not in seen:
            seen.add(sig.key)
            out.append(sig.key)
    return tuple(out)


def _measurePointsToJson(
        items: Sequence[tuple[int, int, int, PointMeasure]]
) -> dict[str, Any]:
    """One decode grid's concrete lookups as ordinary JSON tables.

    Every distinct string and physical key is named once. Launches and term
    metadata are properties of the step's rows, held by a term variant rather
    than repeated at every point. A point names only the looked-up terms and
    the key entry each reads. The grid is a walk's, shared by every card it
    is right on: its measures name no card (`_measurePointTables`), and a reader stamps its own
    (`measure_matrix.stored_key`).
    """
    strings: list[str] = []
    at_string: dict[str, int] = {}
    contexts: list[Any] = []
    at_context: dict[str, int] = {}
    variants: list[dict[str, Any]] = []
    at_variant: dict[str, int] = {}
    keys: list[list[int]] = []
    at_key: dict[tuple[Any, ...], int] = {}
    anchors: list[Any] = []
    at_anchor: dict[str, int] = {}
    dispatches: list[Any] = []
    at_dispatch: dict[str, int] = {}
    shapeAxes: list[str] = []
    at_axis: dict[str, int] = {}
    shapeTemplates: list[list[int]] = []
    at_template: dict[tuple[int, ...], int] = {}
    shapes: list[list[Any]] = []
    at_shape: dict[str, int] = {}

    def text(value: str) -> int:
        got = at_string.get(value)
        if got is None:
            got = at_string[value] = len(strings)
            strings.append(value)
        return got

    def indexed(table: list[Any], at: dict[str, int], value: Any) -> int:
        canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
        got = at.get(canonical)
        if got is None:
            got = at[canonical] = len(table)
            table.append(value)
        return got

    def variant(measure: PointMeasure) -> int:
        value = {
            "unkeyed": [text(v) for v in measure.unkeyed],
            "labels": [text(v) for v in measure.labels],
            "reasons": [text(v) for v in measure.reasons],
            "zero_cost": list(measure.formula.zero_cost),
            "launches": list(measure.launches),
            "formula": text(measure.formula.text),
        }
        return indexed(variants, at_variant, value)

    def key(value: Any, read: Any) -> int:
        if value is None or read is None:
            raise ValueError("a looked-up term states its key and selection read")
        decoded = json.loads(value.shape_json)
        template = tuple(indexed(shapeAxes, at_axis, axis)
                         for axis in decoded)
        templateIndex = at_template.get(template)
        if templateIndex is None:
            templateIndex = at_template[template] = len(shapeTemplates)
            shapeTemplates.append(list(template))
        shapeRow = [templateIndex, *(decoded[axis] for axis in decoded)]
        canonicalShape = json.dumps(decoded, sort_keys=True,
                                    separators=(",", ":"))
        if canonicalShape != value.shape_json:
            raise ValueError("a physical key's shape is not canonical JSON")
        shape = at_shape.get(canonicalShape)
        if shape is None:
            shape = at_shape[canonicalShape] = len(shapes)
            shapes.append(shapeRow)
        if value.gpu:
            raise ValueError("a walk's shared measure key names a card")
        fields = [text(value.signature), shape, text(value.dtype_env_json),
                  text(value.phase)]
        anchor = indexed(anchors, at_anchor, read.get("anchor"))
        dispatch = indexed(dispatches, at_dispatch, read.get("dispatch"))
        canonical = (*fields, anchor, dispatch)
        got = at_key.get(canonical)
        if got is None:
            got = at_key[canonical] = len(keys)
            keys.append([*fields, anchor, dispatch])
        return got

    points = []
    for context, batch, draft_tokens, count_draft, measure in items:
        keyed = []
        for i, (physical, read) in enumerate(
                zip(measure.keys, measure.inputs, strict=True)):
            if physical is None or measure.formula.zero_cost[i]:
                continue
            keyed.append((i, key(physical, read)))
        selection = dict(measure.context or {})
        if selection.pop("gpu", ""):
            raise ValueError("a walk's shared selection context names a card")
        points.append({
            "context": int(context), "batch": int(batch),
            "draftTokens": int(draft_tokens),
            "countDraft": bool(count_draft),
            "variant": variant(measure),
            "contextIndex": indexed(contexts, at_context, selection),
            "keyedTerms": [term for term, _key in keyed],
            "keyedKeys": [entry for _term, entry in keyed],
        })
    return {"schema": _MEASURE_POINTS_SCHEMA, "strings": strings,
            "contexts": contexts, "variants": variants,
            "keyColumns": [list(column) for column in zip(*keys, strict=True)]
            if keys else [],
            "shapeAxes": shapeAxes, "shapeTemplates": shapeTemplates,
            "shapes": shapes,
            "anchors": anchors,
            "dispatches": dispatches, "points": points}


def _measurePointAt(table: Mapping[str, Any], *, gpu_sku: str,
                    context: int, batch: int, draft_tokens: int = 0,
                    count_draft: bool = False,
                    as_object: bool = False) -> dict[str, Any]:
    """One stored table row as the `PointMeasure` a fold reads on
    `gpu_sku`."""
    point = next((candidate for candidate in table["points"]
                  if int(candidate["context"]) == int(context)
                  and int(candidate["batch"]) == int(batch)
                  and int(candidate["draftTokens"]) == int(draft_tokens)
                  and bool(candidate["countDraft"]) == bool(count_draft)),
                 None)
    if point is None:
        raise KeyError(f"the serving law has no measured point for {gpu_sku} "
                       f"at {context} tokens and batch {batch}")

    strings = table["strings"]
    stored = table["variants"][point["variant"]]
    count = len(stored["zero_cost"])
    physical: list[Any] = [None] * count
    inputs: list[Any] = [None] * count
    for term, entry in zip(point["keyedTerms"], point["keyedKeys"],
                           strict=True):
        physical[term], inputs[term] = stored_key(table, entry, gpu=gpu_sku)
    selectionContext = stored_context(table, point["contextIndex"],
                                      gpu=gpu_sku)
    measureObject = PointMeasure(
        tuple(physical), tuple(float(v) for v in stored["launches"]),
        tuple(strings[i] for i in stored["unkeyed"]),
        tuple(strings[i] for i in stored["labels"]),
        tuple(strings[i] for i in stored["reasons"]),
        MeasuredFormula(strings[stored["formula"]],
                        tuple(stored["zero_cost"])),
        selectionContext, tuple(inputs), (), (),
    )
    # Gallery/Scaling SOL points carry no per-op row table. The measured fold
    # updates their phase totals and coverage; term-to-row mapping is
    # breakdown-only and is not a pool fact.
    return {"measure": measureObject if as_object
            else measureObject.to_json(),
            "terms": [], "phase": "decode"}


def measureView(draft_tokens: int, count_draft: bool) -> str:
    """The name of one public view's measure table in a record
    (`measurePoints.views`): its K and whether the draft is counted."""
    return f"{int(draft_tokens)}/{int(bool(count_draft))}"


def _measureTable(record: Mapping[str, Any], draft_tokens: int,
                  count_draft: bool) -> Mapping[str, Any]:
    """A record's measure table for one view: each view is its own table,
    so a fold parses the view it reads and no other (`splitMeasureViews`)."""
    stored = record.get("phases", {}).get("decode", {}).get("measurePoints")
    if stored is None:
        raise ValueError("the serving law carries no measured points")
    view = measureView(draft_tokens, count_draft)
    table = (stored.get("views") or {}).get(view)
    if table is None:
        raise KeyError(f"the serving law has no measured view {view}")
    if table.get("schema") != _MEASURE_POINTS_SCHEMA:
        raise ValueError(
            f"a serving law measure table must be {_MEASURE_POINTS_SCHEMA}, "
            f"got {table.get('schema')!r}")
    return table


def splitMeasureViews(record: Mapping[str, Any]
                      ) -> Tuple[dict, Dict[str, dict]]:
    """A record as it is kept apart from its measure tables: the law with
    the names of its views (`measureViews`), and one record per view
    holding that view's table alone — what a fold of the view reads."""
    decode = record["phases"]["decode"]
    views = dict((decode.get("measurePoints") or {}).get("views") or {})
    law = {**record, "measureViews": sorted(views),
           "phases": {**record["phases"],
                      "decode": {k: v for k, v in decode.items()
                                 if k != "measurePoints"}}}
    return law, {
        view: {"schema": record.get("schema"),
               "phases": {"decode": {"measurePoints": {"views": {view: table}}}}}
        for view, table in views.items()}


def servingMeasurePoint(record: Mapping[str, Any], *, card: Card,
                        context: int, batch: int,
                        draft_tokens: int = 0,
                        count_draft: bool = False) -> dict[str, Any]:
    """A record's stored decode measurement at one public point.

    The producer derived every key through `calibration_overlay.point_keys`.
    This read is a table lookup; it neither replays a law nor walks.
    """
    table = _measureTable(record, draft_tokens, count_draft)
    return _measurePointAt(
        table, gpu_sku=card.sku, context=int(context), batch=int(batch),
        draft_tokens=int(draft_tokens), count_draft=bool(count_draft))


def servingMeasureMatrix(record: Mapping[str, Any], *, card: Card,
                         points: Sequence[Tuple[int, int, int, bool]]) -> MeasureMatrix:
    """A record's measured points of one view as the matrix its fold
    reads."""
    views = {(int(k), bool(count)) for _c, _b, k, count in points}
    if len(views) != 1:
        raise ValueError(
            f"a measure matrix reads one view's table, asked {sorted(views)}")
    [(k, count)] = views
    return MeasureMatrix.of_record(_measureTable(record, k, count),
                                   card=card, wanted=points)


def _measurePointTables(pending: Any, preparation: Any,
                        base: Mapping[str, Any],
                        plain_capacity: Sequence[Mapping[str, Any]],
                        draft_capacity: Optional[Sequence[Mapping[str, Any]]] = None, *,
                        outputTokens: int,
                        cards: Sequence[str],
                        contexts: Sequence[int],
                        batchGrid: Sequence[Mapping[str, Any]]
                        ) -> Tuple[Dict[str, dict[str, Any]], list[list[Any]],
                                   WalkDomain]:
    """Every public point's `PointMeasure`, derived once while the walk is live.

    Each point uses the same road a plan and a live estimate use:
    `capacity._point_rows` moves the walked rows to the point and card, then
    `calibration_overlay.point_keys` derives what the lake is asked. The
    resulting `PointMeasure`s are plain data; a pool reader never replays a
    symbolic row key. The public pool carries the decode measured track:
    prefill and custom plan points walk and ask `point_keys` there.

    Returns the tables, the public points the walk's domain leaves out, and
    the card decisions the tables' providers took (`PointRow.
    dispatch_domain`, their union): where a card answers them alike, the
    tables name its providers.
    """
    base_phases = base.get("phases") or {}
    base = {name: rows for name, rows in base.items()
            if name in ("per_op_timing_decode", "per_op_timing_draft")}

    byPhase: Dict[str, list[tuple[int, int, int, bool, PointMeasure]]] = {}
    # The public points the walk's domain leaves out, with the dependencies
    # each takes otherwise: another walk's (`gallery_frontier._layout_laws`).
    outside: list[list[Any]] = []
    dispatched: set = set()
    speculative = preparation.draft is not None
    draft_phase = dict(base_phases.get("decode") or {})
    plain_phase = {key: value for key, value in draft_phase.items()
                   if key != "speculative_draft"}
    if speculative and "speculative_draft" not in draft_phase:
        raise ValueError("the walked decode phase does not state its draft")
    draft_mode = preparation.draft.mode if speculative else "per_token"
    # A walk at width 1 (the number) is plain decode alone. A walk at a
    # speculative width (the symbol) is plain decode and every K of the
    # target's verify alone and, with a draft graph, every K with its draft
    # counted — each point but one where a dispatch question the walk could
    # not decide holds, which is another walk's (`_checkPoint`).
    views = [(0, False)]
    if not Workload.walked_as_number("s_verify", preparation.s_verify):
        views += [(k, False) for k in SPEC_DRAFT_TOKENS]
        if speculative:
            views += [(k, True) for k in SPEC_DRAFT_TOKENS]
    domain = pending.walk_of_rows["per_op_timing_decode"].analysis.domain
    draftDomain = _draftDomain(pending)
    for context in contexts:
        for k, countDraft in views:
            facts = {(str(fact["gpu_sku"]), int(fact["context"])): fact
                     for fact in servedCapacity(plain_capacity, draft_capacity,
                                                countDraft)}
            cardFacts = [(gpu_sku, facts.get((gpu_sku, int(context))))
                         for gpu_sku in cards]
            cardFacts = [pair for pair in cardFacts if pair[1] is not None]
            if not cardFacts:
                continue
            wanted = {int(batchPoint["decode_batch_size"])
                      for batchPoint in batchGrid
                      if batchPoint["decode_batch_size"] is not None}
            # The `max` public point resolves through the rung like every
            # other max shape (`max_batch_rung`, docs/sweep_card_class.md
            # §2.C): the stored table's max point is the rung the panels
            # draw, and the exact ceiling stays a capacity fact.
            wanted.update(max_batch_rung(pair[1]["max_decode_batch"])
                          for pair in cardFacts)
            phase = plain_phase if not countDraft else {
                **draft_phase,
                "speculative_draft": {
                    **draft_phase["speculative_draft"],
                    **SpeculativeDraft(k, preparation.draft.stacks,
                                       draft_mode).to_wire(),
                },
            }
            # The rows are priced on the card they were walked on: the keys
            # read no card (`point_keys` with none) and the points are every
            # card's of `cards`.
            spec = Speculation(k, count_draft=countDraft)
            onCard = replace(preparation, s_verify=spec.s_verify)
            for decodeBatch in sorted(wanted):
                if decodeBatch <= 0:
                    continue
                at = _lawPoint({}, batch=decodeBatch, context=int(context),
                               outputTokens=outputTokens, prefixCached=0,
                               verifyWidth=spec.s_verify)
                refused = domain.refusals(at) + (
                    draftDomain.refusals(SpeculativeDraft.forward_point(
                        at, mode=draft_mode))
                    if countDraft else [])
                if refused:
                    outside.append([measureView(k, countDraft), int(context),
                                    decodeBatch,
                                    [d.to_json() for d in refused]])
                    continue
                if not any(point_served(
                        max_batch_per_gpu=fact["max_decode_batch"],
                        beyond_max_context=fact["beyond_max_context"],
                        requests=decodeBatch or 1)
                        for _gpu_sku, fact in cardFacts):
                    continue
                pointBase = (
                    base if countDraft
                    else {n: r for n, r in base.items()
                          if n != "per_op_timing_draft"}
                )
                batches = {"per_op_timing_decode": decodeBatch}
                if countDraft:
                    batches["per_op_timing_draft"] = decodeBatch
                rows = _point_rows(
                    pointBase, onCard, batches, pending,
                    Point({"s_input": int(context)}), breakdown=False,
                    costs=False)
                # The rows are the bundle's (`onCard`), so the keys are too:
                # derived once per point with no card at all (`gpu_sku`
                # empty) — what a key reads of a card cannot be written
                # here, and the writer refuses a key that names one. A
                # reader stamps its own card (`measure_matrix.stored_key`).
                keyed: Dict[str, list[Any]] = {}
                for name, walk in pending.walk_of_rows.items():
                    if name not in pointBase:
                        continue
                    keyed[name] = point_keys(
                        walk.analysis, rows.get(name) or [], walk.workload,
                        replace(walk.deployment, gpu_sku=""),
                        model_id=walk.model_id, spec_hash=walk.spec_hash)
                    dispatched.update(
                        dependency for row in keyed[name]
                        for dependency in row.dispatch_domain.dependencies)
                measures = point_measures(
                    pending, rows, keyed, {"decode": phase},
                    gpu_sku="", as_objects=True)
                for phase_name, measure in measures.items():
                    byPhase.setdefault(phase_name, []).append(
                        (int(context), decodeBatch, k, countDraft,
                         measure["measure"]))
    # One table per view (`measureView`): a fold reads one view's.
    out: Dict[str, dict[str, Any]] = {}
    for phase, items in byPhase.items():
        byView: Dict[str, list] = {}
        for item in items:
            byView.setdefault(measureView(item[2], item[3]), []).append(item)
        out[phase] = {"views": {view: _measurePointsToJson(viewItems)
                                for view, viewItems in byView.items()}}
    return out, outside, WalkDomain.of(dispatched)



def _draftDomain(pending: Any) -> WalkDomain:
    """Where the step's draft forwards are right: their walk's domain, whole.
    It is asked at the draft's own point (`SpeculativeDraft.forward_point`),
    not the step's."""
    walk = pending.walk_of_rows.get("per_op_timing_draft")
    return EVERYWHERE if walk is None else walk.analysis.domain


def _phase(rows: list[Mapping[str, Any]],
           *, parallel: Any = None,
           mla_absorbed: bool = False,
           draft_rows: Iterable[Mapping[str, Any]] = (),
           draft_forwards: int = 0,
           domain: WalkDomain = EVERYWHERE,
           draft_domain: WalkDomain = EVERYWHERE,
           card_domain: WalkDomain = EVERYWHERE) -> dict[str, Any]:
    """One phase's law and every collective its summed terms name.

    Draft rows are terms of this same step (`StepSum.of`): their collectives
    enter the phase law at their own count — commonly 3, while the backbone
    rows name 1, 8 or 39 — so the sidecar must collect them here too. The law
    and its binding signatures are one fact of `_phase`, never of a reader.
    """
    draft_rows = tuple(draft_rows)
    step = StepSum.of(rows, draft_rows=draft_rows,
                      draft_forwards=draft_forwards)
    # The step's time is its terms' sum, stated once: each term an output
    # (`term_<k>`, what a reader prices one by one) and `t_sol_s` their sum.
    terms = step.term_laws("t_op")
    graph = LawGraph.of({
        "t_sol_s": sp.Add(*terms),
        **{f"{_TERM}{k}": term for k, term in enumerate(terms)},
    })
    routedTerms = [k for k, row in enumerate((*rows, *draft_rows))
                   if row.get("comm_route_fanout")]
    combineTerms = [k for k, row in enumerate((*rows, *draft_rows))
                    if row.get("comm_route_leg") == "combine"]
    stageTerms = {stage.value: [] for stage in OverlapStage}
    stageCommTerms = {stage.value: [] for stage in OverlapStage}
    cpCommTerms = {stage.value: [] for stage in OverlapStage}
    for k, row in enumerate((*rows, *draft_rows)):
        stage = row_stage(row, parallel)
        stageTerms[stage.value].append(k)
        if float(row.get("t_comm_s") or 0.0) > 0.0:
            stageCommTerms[stage.value].append(k)
        if is_cp_ulysses_comm(row, parallel):
            cpCommTerms[OverlapStage.ATTENTION.value].append(k)
    return {"law": graph.to_json(),
            "routedTerms": routedTerms,
            "combineTerms": combineTerms,
            "stageTerms": stageTerms,
            "stageCommTerms": stageCommTerms,
            "cpCommTerms": cpCommTerms,
            "collectives": list(_collectives((*rows, *draft_rows))),
            "terms": len(rows) + len(draft_rows),
            "mla_absorbed": bool(mla_absorbed),
            # Where the walk is right (`WalkDomain`) — its rows' and, apart,
            # its draft's: a point outside is another walk (`_checkPoint`).
            "domain": domain.to_json(),
            "draftDomain": draft_domain.to_json(),
            # Every decision the phase's walks took, the card's included
            # (`rewrite.domain`, unrestricted): which cards this record is
            # right on (`recordOn`).
            "cardDomain": card_domain.to_json(),
            # The card decisions its stored providers took
            # (`_measurePointTables`, which writes the decode phase's).
            "dispatchDomain": []}


def _capacityFacts(preparation: Any, outputTokens: int, *,
                   cards: Sequence[str], contexts: Sequence[int],
                   prefillChunkSize: Optional[int] = None
                   ) -> list[dict[str, Any]]:
    """One preparation's public capacity facts, by card and context.

    This is the only construction; `servingLawCapacity` publishes it, and a
    speculative serving record receives the plain answer as `publicCapacity`
    rather than recomputing it.

    Any card: a card's facts are its price (`_restamp_gpu`); whether the
    walk's rows are its own is the record's to say (`recordOn`).
    """
    def recordCard(cardSku: str) -> Any:
        return _restamp_gpu(preparation, Card.of(cardSku))

    if preparation.refusal_reason is not None:
        refusedOn = recordCard

        return [{
            "gpu_sku": cardSku, "context": int(context),
            "max_decode_batch": 0, "max_prefill_batch": 0,
            "beyond_max_context": int(context) > int(
                preparation.max_context or 0),
            "infeasibility_reason": preparation.refusal_reason,
            **servingCapacityView(refusedOn(cardSku), capacity_ceilings(
                refusedOn(cardSku), avg_input_tokens=int(context),
                avg_output_tokens=int(outputTokens),
                prefill_chunk_size=prefillChunkSize)),
        } for cardSku in cards for context in contexts]
    out: list[dict[str, Any]] = []
    for cardSku in cards:
        onCard = recordCard(cardSku)
        for context in contexts:
            ceilings = capacity_ceilings(
                onCard, avg_input_tokens=int(context),
                avg_output_tokens=int(outputTokens),
                prefill_chunk_size=prefillChunkSize,
                prefill_capacity=True)
            out.append({
                "gpu_sku": cardSku, "context": int(context),
                "max_decode_batch": int(ceilings.max_batch),
                "max_prefill_batch": int(ceilings.max_prefill_batch),
                "beyond_max_context": bool(ceilings.beyond_max_context),
                "infeasibility_reason": ceilings.infeasibility_reason,
                **servingCapacityView(onCard, ceilings),
            })
    return out


def servingLawRecord(environment: Mapping[str, Any], *, gpu_sku: str,
                     anchorContext: int, outputTokens: int,
                     parallel: Any,
                     capacityCards: Sequence[str] = (),
                     capacityContexts: Sequence[int] = (),
                     measureContexts: Sequence[int] | None = None,
                     measureBatchGrid: Sequence[Mapping[str, Any]] | None = None,
                     publicCapacity: Sequence[Mapping[str, Any]] | None = None,
                     publicPointCapacity: Sequence[Mapping[str, Any]] | None = None,
                     ) -> dict[str, Any]:
    """Walk one layout once and keep its SOL laws, no expanded points.

    `capacityCards` are the cards whose capacity the record carries (its
    environment's, `cards`); the public points its tables hold and the ones
    it leaves out are every sheet card's (`sheetCards`), so the law is the
    same content whichever environment's card walks it. `publicCapacity` /
    `publicPointCapacity`: those two, plain, when the caller holds them
    (a speculating walk states the plain capacity, `_layout_laws`)."""
    knobs = CapacityKnobs.from_kwargs(environment, envelope=frozenset({
        "config", "gpu_sku", "avg_output_tokens", "prefill_batch_size",
        "decode_batch_size", "prefill_chunk_size"}))
    preparation = _capacity_preparation(
        config=environment["config"], gpu_sku=gpu_sku, knobs=knobs)
    facts = _lawCardFacts(preparation, environment, outputTokens,
                          cards=capacityCards or (gpu_sku,),
                          contexts=capacityContexts or (1024,),
                          publicCapacity=publicCapacity)
    if "refused" in facts:
        return facts

    pending = _capacity_pending(
        preparation,
        avg_input_tokens=anchorContext,
        avg_output_tokens=outputTokens,
        prefill_batch_override=1,
        decode_batch_override=1,
        breakdown=False,
        fold_prefill_chunks=False,
        prefill_capacity=False,
        # The law's rows are read at every public point (`servingLawPoints`,
        # `_measurePointTables`), each through the walk's domain; batch 1 is
        # only where they are walked.
        anchor=True,
    )
    prefillWalk = pending.walk_of_rows["per_op_timing"]
    decodeWalk = pending.walk_of_rows["per_op_timing_decode"]
    prefillRows = prefillWalk.analysis.per_op_timing
    decodeRows = decodeWalk.analysis.per_op_timing
    draftWalk = pending.walk_of_rows.get("per_op_timing_draft")
    draftRows = (draftWalk and draftWalk.analysis.per_op_timing) or ()

    # The draft's forwards are the law's own input (`draftForwardsLaw`), so
    # one walk answers each K both with and without the draft counted.
    draftForwards = 0 if preparation.draft is None else draftForwardsLaw
    phases = {
        "prefill": _phase(
            prefillRows,
            parallel=preparation.parallel,
            mla_absorbed=bool(prefillWalk.step_eval.mla_absorbed),
            domain=prefillWalk.analysis.domain,
            card_domain=prefillWalk.analysis.rewrite.domain),
        "decode": {
            **_phase(
                decodeRows,
                parallel=preparation.parallel,
                mla_absorbed=bool(decodeWalk.step_eval.mla_absorbed),
                draft_rows=draftRows,
                draft_forwards=draftForwards,
                domain=decodeWalk.analysis.domain,
                draft_domain=_draftDomain(pending),
                card_domain=decodeWalk.analysis.rewrite.domain.meet(
                    EVERYWHERE if draftWalk is None
                    else draftWalk.analysis.rewrite.domain)),
            **({} if preparation.draft is None
               else {"draftMode": preparation.draft.mode}),
        },
    }
    base = pending.finish()
    # The walk's public points (plain decode at width 1; at a speculative
    # width every K, each way it is counted) are point views over this one
    # walk, each keyed through the same `point_keys` road a plan uses. The
    # table's K and count fields are the only difference between the views;
    # its strings, shapes and physical keys remain record-level deduplicated
    # facts.
    # The public points are every card's of the sheet, not the bundle's:
    # a law's tables and the points it leaves out are content any card that
    # answers its decisions alike reads (docs R6), so they name no card set.
    sheet = sheetCards()
    pointFacts = (list(publicPointCapacity)
                  if publicPointCapacity is not None else _capacityFacts(
                      preparation, outputTokens, cards=sheet,
                      contexts=capacityContexts or (1024,),
                      prefillChunkSize=environment.get("prefill_chunk_size")))
    pointDraftFacts = (None if preparation.draft is None else _capacityFacts(
        preparation, outputTokens, cards=sheet,
        contexts=capacityContexts or (1024,),
        prefillChunkSize=environment.get("prefill_chunk_size")))
    measures, outside, dispatchDomain = _measurePointTables(
        pending, preparation, base, pointFacts, pointDraftFacts,
        outputTokens=outputTokens,
        cards=sheet,
        contexts=GALLERY_SEQ_LENS if measureContexts is None
        else measureContexts,
        batchGrid=FRONTIER_BATCH_GRID if measureBatchGrid is None
        else measureBatchGrid)
    for name, table in measures.items():
        phases[name]["measurePoints"] = table
    phases["decode"]["outside"] = outside
    # The card decisions the stored providers took (`dispatch_for`).
    phases["decode"]["dispatchDomain"] = dispatchDomain.to_json()
    # The record's producer is the boundary at which the lazily built walk is
    # complete; re-account its shared family before publishing the record.
    if preparation.account_cells is not None:
        preparation.account_cells()
    return {
        "schema": servingLawSchema,
        "framework": str(knobs.framework or ""),
        "parallel": preparation.parallel.to_dict(),
        "speculative": preparation.draft is not None,
        # The verify width the walk was taken at: which widths its law
        # answers (`_checkVerifyWidth`).
        "verifyWidth": int(preparation.s_verify),
        "gpu_memory_fraction": knobs.gpu_memory_fraction,
        "max_context_tokens": preparation.max_context,
        "parallel_warnings": preparation.wb.get("parallel_warnings", []),
        "phases": phases,
        **facts,
    }


def _lawCardFacts(preparation: Any, environment: Mapping[str, Any],
                  outputTokens: int, *, cards: Sequence[str],
                  contexts: Sequence[int],
                  publicCapacity: Sequence[Mapping[str, Any]] | None = None
                  ) -> dict[str, Any]:
    """A law record's facts of its cards (`cards`) off its preparation — each card's capacity (`publicCapacity` when the caller
    holds the plain one), and with a draft its drafted capacity — or the
    record's refusal: the preparation's own, or no card of them admitting a
    request. One statement for a walked record (`servingLawRecord`) and one
    another card's walk answers (`servingLawOnCards`)."""
    if preparation.refusal_reason is not None:
        return {"refused": preparation.refusal_reason}
    chunk = environment.get("prefill_chunk_size")
    capacity = (list(publicCapacity) if publicCapacity is not None else
                _capacityFacts(preparation, outputTokens, cards=cards,
                               contexts=contexts, prefillChunkSize=chunk))
    if all(int(fact["max_decode_batch"] or 0) <= 0
           and int(fact["max_prefill_batch"] or 0) <= 0
           for fact in capacity):
        return {"refused": next(
            fact.get("infeasibility_reason") or "layout admits no request"
            for fact in capacity)}
    out: dict[str, Any] = {"capacity": capacity}
    if preparation.draft is not None:
        out["draft_capacity"] = _capacityFacts(
            preparation, outputTokens, cards=cards, contexts=contexts,
            prefillChunkSize=chunk)
    # One key, the record's facts of its cards: what a bundle keeps of a law
    # whose content another environment's cards may share (`sol_data.
    # ServingLawPool`).
    return {"cards": out}


def servingLawOnCards(record: Mapping[str, Any],
                      environment: Mapping[str, Any], *, gpu_sku: str,
                      outputTokens: int, capacityCards: Sequence[str],
                      capacityContexts: Sequence[int],
                      publicCapacity: Sequence[Mapping[str, Any]] | None = None
                      ) -> dict[str, Any] | None:
    """The record a walk of `environment` on `gpu_sku` would publish for
    `capacityCards`, off `record` — a served law another card walked — where
    that walk is right on `gpu_sku` (`_lawOn`: `record` states another
    environment's facts, which this replaces): the law's content, these cards'
    facts (`_lawCardFacts`, a preparation and no walk). None where it is
    not (walk it)."""
    # Every card the record would state facts for, not one standing for
    # them: a group need not be one environment for its laws to be right on
    # each (`_lawOn`).
    try:
        content = _lawOn(record, Card.of(gpu_sku))
        for sku in capacityCards:
            _lawOn(record, Card.of(sku))
    except OtherCard:
        return None
    knobs = CapacityKnobs.from_kwargs(environment, envelope=frozenset({
        "config", "gpu_sku", "avg_output_tokens", "prefill_batch_size",
        "decode_batch_size", "prefill_chunk_size"}))
    preparation = _capacity_preparation(
        config=environment["config"], gpu_sku=gpu_sku, knobs=knobs)
    facts = _lawCardFacts(preparation, environment, outputTokens,
                          cards=capacityCards, contexts=capacityContexts,
                          publicCapacity=publicCapacity)
    if "refused" in facts:
        return facts
    return {**content, **facts}


def joinMeasureViews(law: Mapping[str, Any],
                     views: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """A law kept apart from its measure tables (`splitMeasureViews`) with
    them put back: `views` by view, each the record `splitMeasureViews`
    made."""
    decode = dict(law["phases"]["decode"])
    decode["measurePoints"] = {"views": {
        view: table["phases"]["decode"]["measurePoints"]["views"][view]
        for view, table in views.items()}}
    return {**{k: v for k, v in law.items() if k != "measureViews"},
            "phases": {**law["phases"], "decode": decode}}


def sheetCards() -> Tuple[str, ...]:
    """Every card of the sheet a walk can be priced on (it states its
    memory): the cards a law's public points are every one of
    (`servingLawRecord`)."""
    return tuple(gpu.sku for gpu in load_gpu_specs()
                 if hbm_bytes(gpu) is not None)


def servingLawCapacity(environment: Mapping[str, Any], *, gpu_sku: str,
                       parallel: Any,
                       capacityCards: Sequence[str] = (),
                       capacityContexts: Sequence[int] = ()) -> list[Any]:
    """The plain (non-speculative) capacity facts without a phase law: what
    a speculating walk's record states as its `capacity`
    (`servingLawRecord(publicCapacity=)`), its preparation also loading the
    draft stack (`draft_capacity`)."""
    knobs = CapacityKnobs.from_kwargs(environment, envelope=frozenset({
        "config", "gpu_sku", "avg_output_tokens", "prefill_batch_size",
        "decode_batch_size", "prefill_chunk_size"}))
    preparation = _capacity_preparation(
        config=environment["config"], gpu_sku=gpu_sku, knobs=knobs)
    return _capacityFacts(
        preparation, int(environment["avg_output_tokens"]),
        cards=capacityCards or (gpu_sku,),
        contexts=capacityContexts or (1024,),
        prefillChunkSize=environment.get("prefill_chunk_size"))


def _capacityAt(record: Mapping[str, Any], card: Card, context: int):
    for item in record["cards"]["capacity"]:
        if item["gpu_sku"] == card.sku and item["context"] == context:
            return item
    raise KeyError(
        f"the serving law has no capacity fact for {card.sku} at {context}")


def _resolveSpeculation(
    *,
    verifyWidth: int | None,
    draftTokens: int | None,
    acceptanceRate: float,
    countDraft: bool,
) -> Speculation:
    """Resolve one point's `Speculation` from `(verifyWidth, draftTokens)`.

    `verifyWidth` and `draftTokens` describe the same quantity (`s_verify == K + 1`):
    - both omitted: plain autoregressive decode (`draft_tokens=0`);
    - only `draftTokens`: `Speculation(draftTokens, acceptanceRate, count_draft=countDraft)`;
    - only `verifyWidth`: validated `>= 1`, derived via `Speculation.verifying(...)`;
    - both given: must agree (`int(verifyWidth) == Speculation(draftTokens).s_verify`),
      else `ValueError`.
    """
    if verifyWidth is not None and int(verifyWidth) < 1:
        raise ValueError(f"verifyWidth must be >= 1, got {verifyWidth}")
    if verifyWidth is None and draftTokens is None:
        return Speculation(0, acceptanceRate, count_draft=countDraft)
    if verifyWidth is None:
        assert draftTokens is not None
        return Speculation(draftTokens, acceptanceRate, count_draft=countDraft)
    if draftTokens is None:
        return Speculation.verifying(
            int(verifyWidth), acceptanceRate, count_draft=countDraft)
    spec = Speculation(draftTokens, acceptanceRate, count_draft=countDraft)
    if int(verifyWidth) != spec.s_verify:
        raise ValueError(
            f"verifyWidth={verifyWidth} contradicts draftTokens={draftTokens} "
            f"(Speculation({draftTokens}).s_verify == {spec.s_verify})")
    return spec


def _resolveSpeculations(
    count: int,
    *,
    verifyWidth: int | Sequence[int] | None,
    draftTokens: int | Sequence[int] | None,
    acceptanceRate: float,
    countDraft: bool,
) -> list[Speculation]:
    if verifyWidth is None:
        widths: list[int | None] = [None] * count
    elif isinstance(verifyWidth, int):
        widths = [verifyWidth] * count
    elif len(verifyWidth) == count:
        widths = [int(w) for w in verifyWidth]
    else:
        raise ValueError("verifyWidth must name one width per context")
    if draftTokens is None:
        drafts: list[int | None] = [None] * count
    elif isinstance(draftTokens, int):
        drafts = [draftTokens] * count
    elif len(draftTokens) == count:
        drafts = [int(d) for d in draftTokens]
    else:
        raise ValueError("draftTokens must name one draft count per context")
    return [
        _resolveSpeculation(
            verifyWidth=w, draftTokens=d,
            acceptanceRate=acceptanceRate, countDraft=countDraft)
        for w, d in zip(widths, drafts, strict=True)
    ]


def servingLawPhaseView(record: Mapping[str, Any], name: str, *, batch: int,
                        time: float, context: int, outputTokens: int,
                        prefixCached: int, speculation: Speculation,
                        groups: int,
                        num_gpus: int,
                        overlap: Mapping[str, Any] | None = None) -> dict[str, Any]:
    phaseBinding = phase_binding(
        phase=name, avg_input_tokens=context,
        avg_output_tokens=outputTokens, s_prefix_cached=prefixCached,
        s_verify=speculation.s_verify)
    tokensPerStep = float(phaseBinding["tokens_per_step"])
    if name == "decode" and speculation.draft_tokens:
        effectiveTokens, effectiveFormula = step_tokens(
            "decode", batch, tokensPerStep, speculation)
    else:
        effectiveTokens = tokensPerStep * batch
        effectiveFormula = {
            "symbolic": (
                "B × s_query" if name == "prefill" else "B × 1"),
            "substituted": f"{batch} × {tokensPerStep:g}",
        }
    phase = {
        "phase": name,
        "batch": batch,
        "binding": {
            **{key: value for key, value in phaseBinding.items()
               if key != "phase"},
            "effective_tokens_per_step": effectiveTokens,
            "effective_tokens_formula": effectiveFormula,
            "speculative_draft_tokens": (
                speculation.draft_tokens if name == "decode" else 0),
            "acceptance_rate": (
                speculation.acceptance_rate if name == "decode" else 1.0),
            "mla_absorbed": bool(
                record["phases"][name].get("mla_absorbed")),
        },
        "t_sol_s": time,
        "time_unpublished_reason": "",
        "t_measured_s": None,
        "coverage": None,
        "overlap": dict(overlap or {"mode": "none"}),
        "stageTerms": dict(
            record["phases"][name].get("stageTerms") or {}),
        "stageCommTerms": dict(
            record["phases"][name].get("stageCommTerms") or {}),
        "cpCommTerms": dict(
            record["phases"][name].get("cpCommTerms") or {}),
    }
    phase["throughput"] = phase_throughput(
        phase, unique_tokens_multiplier=groups, num_gpus=num_gpus)
    return phase


def _lawPoint(cardValues: Mapping[str, float], *, batch: int, context: int,
              outputTokens: int, prefixCached: int, verifyWidth: int,
              draftForwards: int = 0) -> dict:
    """The binding a phase's law is evaluated at: the card, then the
    request's batch, context, output length, prefix, verify width and the
    draft forwards a step runs (`draftForwardsLaw`)."""
    return {
        **cardValues, "B": max(1, batch), "s_input": context,
        "s_output": outputTokens, "s_prefix": int(prefixCached),
        "s_verify": verifyWidth, "draft_forwards": int(draftForwards),
        "rho": 1,
    }


def _draftMode(record: Mapping[str, Any]) -> Optional[str]:
    """How a record's speculative draft executes (`per_token` or
    `block_parallel`): stored on the decode phase by `servingLawRecord`.
    None is the draftless shape; a record that says it has a draft but
    states no mode, or states one outside the vocabulary, is refused rather
    than silently read as per-token."""
    decode = record.get("phases", {}).get("decode") or {}
    mode = decode.get("draftMode")
    nested = decode.get("speculative_draft") or {}
    if mode is None and nested:
        mode = nested.get("mode")
    if mode is None:
        if nested or record.get("speculative", False):
            raise ValueError(
                "a speculative serving-law record states no draft mode")
        return None
    if mode not in SpeculativeDraft.MODES:
        raise ValueError(
            f"a serving-law record states an unknown draft mode: {mode!r}")
    return str(mode)


def _draftForwards(record: Mapping[str, Any], speculation: Speculation) -> int:
    """Draft forwards a step runs for `record` under `speculation`: `0` when
    the draft is not counted, `1` for a `block_parallel` draft (which runs
    one wide forward over `s_verify` tokens and repeats any internal
    `step_loop` body by `s_verify - 1`), and `K` for a `per_token` draft."""
    if not speculation.count_draft:
        return 0
    mode = _draftMode(record)
    if mode is None:
        raise ValueError(
            "a draftless serving-law record cannot count a speculative draft")
    return SpeculativeDraft.forwards_of(
        mode, speculation.draft_tokens, count_draft=True)


def _checkPoint(record: Mapping[str, Any], name: str,
                point: Mapping[str, Any], *, countDraft: bool = False) -> None:
    """Refuse reading a phase's law at a point its walk is not right at
    (`WalkDomain.admit`, the draft's too when it is counted): a count the
    walk took as a number read at another (a width-1 walk at a speculative
    width), or a point it dispatches otherwise — another walk.
    `batch_sweep.rows_at` refuses the same move of rows."""
    phase = record["phases"][name]
    WalkDomain.from_json(phase["domain"]).admit(point)
    if countDraft:
        WalkDomain.from_json(phase["draftDomain"]).admit(
            SpeculativeDraft.forward_point(point, mode=_draftMode(record)))


def servedCapacity(plain: Any, drafted: Any, countDraft: bool) -> Any:
    """The capacity facts a point is served under: the drafted ones when the
    draft is counted — its stack's cache is kept beside the backbone's —
    else the plain ones. The one answer to "which capacity"; counting a
    draft there are no drafted facts for is refused."""
    if not countDraft:
        return plain
    if drafted is None:
        raise ValueError(
            "the serving law has no draft graph: a step with the draft "
            "counted has nothing to price it with")
    return drafted


def _capacityRecord(record: Mapping[str, Any],
                    countDraft: bool) -> Mapping[str, Any]:
    """`servedCapacity` of a record, as `_capacityAt` reads it."""
    cards = record["cards"]
    return {"cards": {"capacity": servedCapacity(
        cards["capacity"], cards.get("draft_capacity"), countDraft)}}


def _resolveServingPricing(
    pricing: Optional[PricingPolicy],
    *,
    comm_latency_us: Optional[float],
    launch_floor_us: Optional[float],
    overlapMode: Optional[str],
    overlapFeatures: Any,
) -> PricingPolicy:
    has_flat = (
        comm_latency_us is not None
        or launch_floor_us is not None
        or overlapMode is not None
        or overlapFeatures is not None
    )
    if pricing is not None:
        if has_flat:
            raise TypeError(
                "pass pricing=PricingPolicy(...) or flat floor/overlap "
                "arguments, not both")
        return pricing
    if comm_latency_us is None or launch_floor_us is None:
        raise TypeError(
            "pass pricing=PricingPolicy(...) or both comm_latency_us and "
            "launch_floor_us")
    return PricingPolicy.of(
        comm_latency_us=comm_latency_us,
        launch_floor_us=launch_floor_us,
        overlap_mode="none" if overlapMode is None else overlapMode,
        overlap_features=overlapFeatures,
    )


def _servingLawPoint(record: Mapping[str, Any], *, facts: Mapping[str, Any],
                     cardValues: Mapping[str, float],
                     floorCard: "FloorCard",
                     precomputedForm: Optional[tuple[Any, Any, Any]] = None,
                     graphs: Mapping[str, LawGraph], context: int,
                     outputTokens: int, decodeBatch: int | None,
                     prefillBatch: int | None, prefixCached: int,
                     speculation: Speculation,
                     prefillTimes: dict[tuple[int, int, int, int],
                                         tuple[float, dict[str, float],
                                               dict[str, float],
                                               dict[str, float]]],
                     floorForms: bool = False,
                     overlap: Optional[OverlapPolicy] = None) -> dict:
    overlap_policy = OverlapPolicy.default() if overlap is None else overlap
    # The `max` sentinel resolves through the rung like every other max
    # shape (`max_batch_rung`): the point the panels draw is the rung,
    # the exact ceiling stays a capacity fact.
    decodeB = (int(decodeBatch) if decodeBatch is not None
               else max_batch_rung(facts["max_decode_batch"]))
    prefillB = (int(prefillBatch) if prefillBatch is not None
               else max_batch_rung(facts["max_prefill_batch"]))
    phases = {}
    parallel = ParallelConfig.from_dict(record["parallel"])
    groups = parallel.dp_attention * parallel.dp_replicas
    num_gpus = parallel.cluster_size
    for name, batch in (("prefill", prefillB), ("decode", decodeB)):
        graph = graphs[name]
        point = _lawPoint(cardValues, batch=batch, context=context,
                          outputTokens=outputTokens,
                          prefixCached=prefixCached,
                          verifyWidth=speculation.s_verify,
                          draftForwards=_draftForwards(record, speculation))
        _checkPoint(record, name, point,
                    countDraft=speculation.count_draft and name == "decode")
        if name == "prefill":
            key = (int(context), int(prefixCached), prefillB,
                   speculation.s_verify)
            if key not in prefillTimes:
                schedule = PrefillChunkSchedule.materialize(
                    PrefillEndpointGeometry(
                        int(context), int(prefixCached), 1, max(1, batch)),
                    prefill_chunk_size=8192)
                serial = 0.0
                stageTimes = {stage.value: 0.0 for stage in OverlapStage}
                stageCommTimes = {stage.value: 0.0 for stage in OverlapStage}
                cpCommTimes = {stage.value: 0.0 for stage in OverlapStage}
                for chunk in schedule.chunks:
                    repeat = (schedule.endpoint_batch // chunk.launch_batch
                              if len(schedule.chunks) > 1 else 1)
                    chunkValues = graph.evaluate({
                        **point, "B": chunk.launch_batch,
                        "s_input": chunk.end, "s_prefix": chunk.start,
                    })
                    serial += float(chunkValues["t_sol_s"]) * repeat
                    for stage, terms in (
                            record["phases"][name].get("stageTerms")
                            or {}).items():
                        stageTimes[stage] += sum(
                            float(chunkValues[f"{_TERM}{k}"])
                            for k in terms) * repeat
                    for stage, terms in (
                            record["phases"][name].get("stageCommTerms")
                            or {}).items():
                        stageCommTimes[stage] += sum(
                            float(chunkValues[f"{_TERM}{k}"])
                            for k in terms) * repeat
                    for stage, terms in (
                            record["phases"][name].get("cpCommTerms")
                            or {}).items():
                        cpCommTimes[stage] += sum(
                            float(chunkValues[f"{_TERM}{k}"])
                            for k in terms) * repeat
                prefillTimes[key] = (serial, stageTimes, stageCommTimes,
                                     cpCommTimes)
            serial, stageTimes, stageCommTimes, cpCommTimes = prefillTimes[key]
            routed = (stageTimes.get("routed_dispatch", 0.0)
                      + stageTimes.get("routed_combine", 0.0))
            overlap_result = overlap_policy.apply(
                serial, routed, stages=stageTimes,
                stage_comm=stageCommTimes,
                cp_comm=cpCommTimes.get(OverlapStage.ATTENTION.value, 0.0))
            t = overlap_result["t_sol_s"]
        else:
            # The decode step is its floor form at the request's floors:
            # one road to the time, whichever floors a reader substitutes.
            # The routed terms have their own form, so an overlap mode can
            # be substituted at the same floors without another walk.
            routedTerms = record["phases"][name].get("routedTerms", ())
            combineTerms = record["phases"][name].get("combineTerms", ())
            if precomputedForm is not None:
                form, routedForm, combineForm = precomputedForm
            else:
                form = graph.floorForm(point, floorCard)
                routedForm = graph.floorForm(
                    point, floorCard, terms=routedTerms)
                combineForm = graph.floorForm(
                    point, floorCard, terms=combineTerms)
            serial = form.at(*floorCard.floors_s)
            routed = routedForm.at(*floorCard.floors_s)
            combine = combineForm.at(*floorCard.floors_s)
            stageTimes = {
                stage: form.terms_at(
                    *floorCard.floors_s, record["phases"][name].get(
                        "stageTerms", {}).get(stage, ()))
                for stage in (record["phases"][name].get("stageTerms") or {})
            }
            stageCommTimes = {
                stage: form.terms_at(
                    *floorCard.floors_s, record["phases"][name].get(
                        "stageCommTerms", {}).get(stage, ()))
                for stage in (record["phases"][name].get("stageCommTerms") or {})
            }
            cpCommTime = form.terms_at(
                *floorCard.floors_s, record["phases"][name].get(
                    "cpCommTerms", {}).get(
                        OverlapStage.ATTENTION.value, ()))
            overlap_result = overlap_policy.apply(
                serial, routed, combine=combine,
                stages=stageTimes, stage_comm=stageCommTimes,
                cp_comm=cpCommTime)
            t = overlap_result["t_sol_s"]
        phases[name] = servingLawPhaseView(
            record, name, batch=batch, time=t, context=context,
            outputTokens=outputTokens, prefixCached=int(prefixCached),
            speculation=speculation,
            groups=groups, num_gpus=num_gpus, overlap=overlap_result)
        if name == "decode" and floorForms:
            phases[name]["floors"] = form.to_json()
            phases[name]["routedFloors"] = routedForm.to_json()
            phases[name]["combineFloors"] = combineForm.to_json()
    return {
        "avg_input_tokens": context,
        "avg_output_tokens": outputTokens,
        "max_batch_per_gpu": facts["max_decode_batch"],
        "max_decode_batch_per_gpu": facts["max_decode_batch"],
        "max_prefill_batch_per_gpu": facts["max_prefill_batch"],
        "max_decode_batch_total": facts.get("max_decode_batch_total"),
        "max_prefill_batch_total": facts.get("max_prefill_batch_total"),
        "max_tokens_per_gpu": facts.get("max_tokens_per_gpu"),
        "max_tokens_total": facts.get("max_tokens_total"),
        "num_gpus": num_gpus,
        "cluster_size": parallel.cluster_size,
        "parallel": record["parallel"],
        "gpu_memory_fraction": record.get("gpu_memory_fraction"),
        "beyond_max_context": facts["beyond_max_context"],
        "infeasibility_reason": facts["infeasibility_reason"],
        "max_context_tokens": record.get("max_context_tokens"),
        "parallel_warnings": list(record.get("parallel_warnings") or []),
        "memory": facts.get("memory"),
        "kv_cache": facts.get("kv_cache"),
        "phases": phases,
    }


def servingLawPoint(record: Mapping[str, Any], *, card: Card,
                    context: int, outputTokens: int,
                    decodeBatch: int | None = None,
                    prefillBatch: int | None = 1,
                    prefixCached: int = 0,
                    verifyWidth: int | None = None,
                    draftTokens: int | None = None,
                    countDraft: bool = False,
                    acceptanceRate: float = 1.0,
                    pricing: Optional[PricingPolicy] = None,
                    comm_latency_us: Optional[float] = None,
                    launch_floor_us: Optional[float] = None,
                    overlapMode: Optional[str] = None,
                    overlapFeatures: Any = None) -> dict:
    """One served point on `card`, derived from the law and the card's
    capacity facts. `card` must walk as the record's walk card does
    (`cardBinding`, the one place a card enters a law). `countDraft` counts
    the draft's K forwards in the step (draft + target); off, the step is the
    target's verify alone. `verifyWidth` and `draftTokens` resolve to a single
    `Speculation` (omitting either derives it from the other; passing
    contradictory values raises `ValueError`)."""
    policy = _resolveServingPricing(
        pricing,
        comm_latency_us=comm_latency_us,
        launch_floor_us=launch_floor_us,
        overlapMode=overlapMode,
        overlapFeatures=overlapFeatures,
    )
    speculation = _resolveSpeculation(
        verifyWidth=verifyWidth, draftTokens=draftTokens,
        acceptanceRate=acceptanceRate, countDraft=countDraft)
    facts = _capacityAt(
        _capacityRecord(record, speculation.count_draft), card, context)
    return _servingLawPoint(
        record, facts=facts,
        cardValues=cardBinding(record, card, floors=policy.floors),
        floorCard=FloorCard.of(record, card, floors=policy.floors),
        graphs={name: LawGraph.from_json(record["phases"][name]["law"])
                for name in ("prefill", "decode")},
        context=context, outputTokens=outputTokens, decodeBatch=decodeBatch,
        prefillBatch=prefillBatch, prefixCached=prefixCached,
        speculation=speculation, prefillTimes={}, overlap=policy.overlap)


def servingLawCapacityFacts(record: Mapping[str, Any], *, card: Card,
                            contexts: Sequence[int],
                            countDraft: bool = False) -> dict[int, dict[str, Any]]:
    """The capacity facts a serving projection needs, by context.

    The law is not read here: this is the cheap existence half of a
    projection, asked before any point is priced.
    """
    capacityRecord = _capacityRecord(record, countDraft)
    return {int(context): dict(_capacityAt(capacityRecord, card, int(context)))
            for context in contexts}


def servingLawPoints(record: Mapping[str, Any], *, card: Card,
                     contexts: Sequence[int], decodeBatches: Sequence[int | None],
                     outputTokens: int,
                     prefillBatches: int | Sequence[int | None] = 1,
                     prefixCached: int | Sequence[int] = 0,
                     verifyWidth: int | Sequence[int] | None = None,
                     draftTokens: int | Sequence[int] | None = None,
                     countDraft: bool = False,
                     acceptanceRate: float = 1.0,
                     pricing: Optional[PricingPolicy] = None,
                     comm_latency_us: Optional[float] = None,
                     launch_floor_us: Optional[float] = None,
                     servedOnly: bool = False,
                     floorForms: bool = False,
                     overlapMode: Optional[str] = None,
                     overlapFeatures: Any = None
                     ) -> list[list[dict | None]]:
    """A context-by-batch projection of one serving-law record.

    This is not a second walk: it reads the same two graphs as
    ``servingLawPoint``. The grid only changes what is shared — the card
    binding, each context's capacity fact and each context's prefill chunk
    schedule — and binds each context's prefix and verify width. A point
    outside the law's walk domain (`_checkPoint`) is None: another walk's to
    answer, the rest of the grid read. With
    ``servedOnly``, capacity is asked before the law is evaluated; a missing
    capacity fact is an absent point, as a reader of one point already
    treats its exception as absence. With ``floorForms``, each point's
    decode phase also publishes its step as a function of the two floors
    (`floors`, `FloorForm.to_json`), the form its `t_sol_s` is read off.
    """
    policy = _resolveServingPricing(
        pricing,
        comm_latency_us=comm_latency_us,
        launch_floor_us=launch_floor_us,
        overlapMode=overlapMode,
        overlapFeatures=overlapFeatures,
    )
    cardValues = cardBinding(record, card, floors=policy.floors)
    floorCard = FloorCard.of(record, card, floors=policy.floors)
    if (not isinstance(prefillBatches, int)
            and len(prefillBatches) != len(decodeBatches)):
        raise ValueError("prefillBatches must name one batch per decode batch")
    if isinstance(prefixCached, int):
        prefixes = [prefixCached] * len(contexts)
    elif len(prefixCached) == len(contexts):
        prefixes = list(prefixCached)
    else:
        raise ValueError("prefixCached must name one prefix per context")
    speculations = _resolveSpeculations(
        len(contexts), verifyWidth=verifyWidth, draftTokens=draftTokens,
        acceptanceRate=acceptanceRate, countDraft=countDraft)
    graphs = {name: LawGraph.from_json(record["phases"][name]["law"])
              for name in ("prefill", "decode")}
    capacityRecord = _capacityRecord(record, countDraft)
    prefillTimes: dict[tuple[int, int, int, int],
                       tuple[float, dict[str, float],
                             dict[str, float],
                             dict[str, float]]] = {}
    out: list[list[dict | None]] = []
    # Every decode point's floor form, the program run once per floor
    # setting for the whole grid (`floorForm_batch`), keyed by the point's
    # (context, batch) indices; the per-point loop reads it there.
    decodeKeys: list[tuple[int, int]] = []
    decodePoints: list[dict] = []
    for context_index, context in enumerate(contexts):
        try:
            facts = _capacityAt(capacityRecord, card, int(context))
        except KeyError:
            continue    # the loop below answers a missing capacity fact
        for batch_index, decodeBatch in enumerate(decodeBatches):
            if servedOnly and not point_served(
                    max_batch_per_gpu=facts["max_decode_batch"],
                    beyond_max_context=bool(facts["beyond_max_context"]),
                    requests=(int(decodeBatch) if decodeBatch is not None
                              else 1)):
                continue
            decodeKeys.append((context_index, batch_index))
            spec = speculations[context_index]
            decodePoints.append(_lawPoint(
                cardValues,
                batch=(int(decodeBatch) if decodeBatch is not None
                       else max_batch_rung(facts["max_decode_batch"])),
                context=int(context), outputTokens=outputTokens,
                prefixCached=int(prefixes[context_index]),
                verifyWidth=spec.s_verify,
                draftForwards=_draftForwards(record, spec)))
    decodeForms = dict(zip(
        decodeKeys,
        ((form, routedForm, combineForm)
         for form, routedForm, combineForm in zip(
            graphs["decode"].floorForm_batch(decodePoints, floorCard),
            graphs["decode"].floorForm_batch(
                decodePoints, floorCard,
                terms=record["phases"]["decode"].get("routedTerms", ())),
            graphs["decode"].floorForm_batch(
                decodePoints, floorCard,
                terms=record["phases"]["decode"].get("combineTerms", ())),
            strict=True))
        if decodePoints else (), strict=True))
    for context_index, context in enumerate(contexts):
        prefixCached = int(prefixes[context_index])
        spec = speculations[context_index]
        try:
            facts = _capacityAt(capacityRecord, card, int(context))
        except KeyError:
            if servedOnly:
                out.append([None] * len(decodeBatches))
                continue
            raise
        row: list[dict | None] = []
        for i, decodeBatch in enumerate(decodeBatches):
            requests = int(decodeBatch) if decodeBatch is not None else 1
            if servedOnly and not point_served(
                    max_batch_per_gpu=facts["max_decode_batch"],
                    beyond_max_context=bool(facts["beyond_max_context"]),
                    requests=requests):
                row.append(None)
                continue
            prefillBatch = (
                prefillBatches if isinstance(prefillBatches, int)
                else prefillBatches[i])
            try:
                point = _servingLawPoint(
                    record, facts=facts, cardValues=cardValues,
                    floorCard=floorCard,
                    graphs=graphs, context=int(context),
                    outputTokens=outputTokens,
                    decodeBatch=decodeBatch, prefillBatch=prefillBatch,
                    prefixCached=prefixCached, speculation=spec,
                    prefillTimes=prefillTimes,
                    floorForms=floorForms,
                    overlap=policy.overlap,
                    precomputedForm=decodeForms[(context_index, i)])
            except AnotherWalk:
                # Not this law's point: absent here, another walk's to
                # answer — the rest of the grid stands.
                row.append(None)
                continue
            row.append(without_step(point, ())
                       if facts.get("infeasibility_reason") else point)
        out.append(row)
    return out


@dataclass(frozen=True)
class FloorCard:
    """A card's binding of a law with the two floors apart: the card's
    values at both floors 0 (`zero`) and at both 1 s (`unit`) — a
    collective's fixed time is affine in the link latency
    (`comm_cost.collective_latency`), a launch is `LAUNCH_S` — and the
    floors a point is read at (`floors_s`: link latency, launch floor)."""
    zero: Mapping[str, float]
    unit: Mapping[str, float]
    floors_s: tuple[float, float]

    @classmethod
    def of(cls, record: Mapping[str, Any], card: Card, *,
           floors: Optional[RooflineFloors] = None,
           comm_latency_us: Optional[float] = None,
           launch_floor_us: Optional[float] = None) -> "FloorCard":
        resolved = _resolveFloors(
            floors, comm_latency_us=comm_latency_us,
            launch_floor_us=launch_floor_us)
        oneSecondUs = 1e6
        return cls(
            cardBinding(record, card, floors=RooflineFloors.zero()),
            cardBinding(record, card, floors=RooflineFloors(
                comm_latency_us=oneSecondUs, launch_floor_us=oneSecondUs)),
            resolved.as_seconds)


def recordOn(record: Mapping[str, Any], card: Card) -> Mapping[str, Any]:
    """`record` read on `card` — or `OtherCard` unless it states `card`'s
    facts (`cards`, its producer's cards) and its laws are right there
    (`_lawOn`). The one road a card enters a record (`cardBinding`, the
    projections and the measure reader go through it)."""
    if card.sku not in {fact["gpu_sku"]
                        for fact in record["cards"]["capacity"]}:
        raise OtherCard(
            f"the record states no capacity on {card.sku}: another environment's")
    _lawOn(record, card)
    return record


def lawDomain(record: Mapping[str, Any]) -> WalkDomain:
    """Where every walk `record`'s laws are read off is right — each
    phase's decisions and its stored providers' (`cardDomain`,
    `dispatchDomain`), and a nested speculating record's: what a producer
    orders kept records by (`WalkDomain.canonical_key`)."""
    out = WalkDomain()
    for phase in record["phases"].values():
        if phase:
            out = out.meet(WalkDomain.from_json(phase["cardDomain"])).meet(
                WalkDomain.from_json(phase["dispatchDomain"]))
    nested = record.get("speculating")
    return out.meet(lawDomain(nested)) if nested else out


def _lawOn(record: Mapping[str, Any], card: Card) -> dict[str, Any]:
    """`record`'s laws — its content, without its cards' facts (`cards`, its
    producer's: no caller can read another environment's facts off this
    value) — read on `card`, or `OtherCard` unless the card answers every decision the
    record's walks and stored providers took alike (`cardDomain`,
    `dispatchDomain`) and leaves the residual the record publishes
    (`domain`, `draftDomain`: its points and tables are that residual's).
    What a producer asks of another card's record whose content it would
    publish with its own cards' facts (`servingLawOnCards`); a reader of
    the record's numbers asks `recordOn`. Shares `WalkDomain.restrict`
    with the estimate's gate (`capacity.walks_on`)."""
    env = card.environment
    for name, phase in record["phases"].items():
        if not phase:
            continue
        whole = WalkDomain.from_json(phase["cardDomain"])
        provided = WalkDomain.from_json(phase["dispatchDomain"])
        published = WalkDomain.from_json(phase["domain"]).meet(
            WalkDomain.from_json(phase["draftDomain"]))
        if (whole.contradicts(env) or provided.contradicts(env)
                or whole.restrict(env) != published):
            raise OtherCard(
                f"the record's {name} walk took {whole.to_json()} "
                f"(providers {provided.to_json()}), which {card.sku} answers "
                f"otherwise ({env}): another record")
    return {k: v for k, v in record.items() if k != "cards"}


def _resolveFloors(
    floors: Optional[RooflineFloors],
    *,
    comm_latency_us: Optional[float],
    launch_floor_us: Optional[float],
) -> RooflineFloors:
    if floors is not None:
        if comm_latency_us is not None or launch_floor_us is not None:
            raise TypeError(
                "pass floors=RooflineFloors(...) or comm_latency_us/"
                "launch_floor_us, not both")
        return floors
    if comm_latency_us is None or launch_floor_us is None:
        raise TypeError(
            "pass floors=RooflineFloors(...) or both comm_latency_us and "
            "launch_floor_us")
    return RooflineFloors(
        comm_latency_us=comm_latency_us,
        launch_floor_us=launch_floor_us,
    )


def cardBinding(record: Mapping[str, Any], card: Card, *,
                floors: Optional[RooflineFloors] = None,
                comm_latency_us: Optional[float] = None,
                launch_floor_us: Optional[float] = None,
                dtypes: Sequence[str] = ()) -> dict[str, float]:
    """The card half of a law graph's inputs — `card`'s peaks, bandwidth and
    fabric — for a card the record is right on (`recordOn`), refused for any
    other: a law's terms are one walk's rows, and a card that answers one of
    its decisions otherwise runs other rows (another kernel, another
    activation format). Its symbols would bind and the number would look
    right."""
    resolved = _resolveFloors(
        floors, comm_latency_us=comm_latency_us,
        launch_floor_us=launch_floor_us)
    recordOn(record, card)
    gpu = card.spec
    fabric = card.fabric(resolved.comm_latency_s)
    out: dict[str, float] = {
        "PEAK_BW": float(peak_hbm_bw(gpu) or math.inf),
        "COMM_S_PER_BYTE": 0.0,
        "COMM_LATENCY_S": 0.0,
        "LAUNCH_S": resolved.launch_floor_s,
    }
    wanted = set(dtypes)
    for phase in record["phases"].values():
        graph = LawGraph.from_json(phase["law"])
        for name in graph.inputs:
            if name == "PEAK_FLOPS":
                out[name] = float(peak_flops_for_dtype(gpu, "") or math.inf)
            elif name.startswith("PEAK_FLOPS_"):
                dtype = name[len("PEAK_FLOPS_"):]
                wanted.add(dtype)
                out[name] = float(
                    peak_flops_for_dtype(gpu, dtype) or math.inf)

    def collectiveValues(signature: str) -> None:
        # Each algorithm of the collective's envelope on this card, under
        # the name the step's law reads it by (`row_roofline.collective_symbol`:
        # the family, the signature, then the algorithm's own suffix).
        sig = CollectiveSignature.from_key(signature)
        envelope = sig.envelope(fabric)
        base = sig.symbol_suffix
        for candidate, values in zip(envelope.candidates,
                                     envelope.law_values(), strict=True):
            for family, symbol, value in zip(
                    ("COMM_S_PER_BYTE", "COMM_LATENCY_S"),
                    candidate_symbols(candidate.algorithm), values,
                    strict=True):
                out[f"{family}{base}{symbol.name[len(family):]}"] = float(value)

    seen: set[str] = set()
    for phase in record["phases"].values():
        for signature in phase["collectives"]:
            if signature not in seen:
                seen.add(signature)
                collectiveValues(signature)
    return out
