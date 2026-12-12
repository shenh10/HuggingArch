"""Measured coverage vocabulary, law compilation/evaluation, and formula folds.

Shared primitives depended on by both `measure_matrix` (record-level matrix
folds) and `auto_sweep` (the sweep engine and `PointMeasure`). Placing them
here keeps the package strictly layered:
`lookup` -> `measured` -> `measure_matrix` -> `auto_sweep`.
"""
from __future__ import annotations

from collections.abc import Mapping as ABCMapping
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
import inspect
import math
import re
from typing import (Any, Callable, ClassVar, Dict, Iterable,
                    List, Mapping, Optional, Sequence, Tuple)

import sympy as sp
from sympy.printing.lambdarepr import LambdaPrinter

from backend.arch.law_text import read_walk_law

from .lookup import Key

# ---------------------------------------------------------------------------
# Coverage states: one per row.
# ---------------------------------------------------------------------------

#: A measurement was selected for the row's key — or the row costs nothing.
MEASURED = "measured"
#: The row has a key and a declared exact implementation, but Kernel Bench has
#: no candidate for that identity.
MISSING = "missing"
#: `latest` has no unique framework dispatch (undeclared, inactive, or
#: multi-active). Not a corpus gap to measure: declare/pin one, or read the
#: envelope.
AMBIGUOUS = "ambiguous"
#: The row has no key: no measurement signature, or no measurable shape.
UNPLACED = "unplaced"
#: The key could not be stated exactly (a dtype the corpus has no token for,
#: an identity the walk could not state); shown with its reason.
DECLINED = "declined"

#: The coverage vocabulary — the one definition; every row's state is one of
#: these.
STATES = (MEASURED, MISSING, AMBIGUOUS, UNPLACED, DECLINED)

# Why a row without a lookup key has no key. This vocabulary is closed: the
# frontend and reports consume these names without parsing display text.
# `zero_launch` is not an unplaced reason in the coverage state sense, but it
# rides PointMeasure.reasons as the closed per-row explanation of measured@0.
ZERO_LAUNCH = "zero_launch"
DECLINED_REASON = "declined"
MISSING_SIGNATURE = "missing_signature"
MISSING_PROJECTION = "missing_projection"
# Pipeline stages outside the rank's own walk are structural unplaced rows.
# They are deliberately not called a missing signature or projection.
PIPELINE_STAGE = "pipeline_stage"
UNPLACED_REASONS = (MISSING_SIGNATURE, MISSING_PROJECTION, PIPELINE_STAGE)


@dataclass(frozen=True)
class MeasuredTrack:
    """The measured track of a set of rows: its coverage, and its total —
    which the one measured formula gives (`MeasureMatrix.fold`), and which
    exists only at full coverage.

    The coverage counts rows, not launches, and lists the rows in each state
    other than `measured`: `missing` / `ambiguous` by key, `unplaced` by op,
    `declined` by key with its reason. Without every row measured there is
    no total: a sum that put the roofline in for the rows Kernel Bench has
    not measured would be SOL under the measured name."""

    measured_rows: int = 0
    total_rows: int = 0
    missing: Tuple[str, ...] = ()
    ambiguous: Tuple[str, ...] = ()
    unplaced: Tuple[str, ...] = ()
    declined: Tuple[Tuple[str, str], ...] = ()
    #: The same unplaced rows as `unplaced`, without collapsing rows that share
    #: an op name. Each detail carries the row's closed reason and aggregation
    #: id; `states.unplaced` remains the existing string[] contract.
    unplaced_details: Tuple[Dict[str, str], ...] = ()
    #: How many of `measured_rows` rest on a measurement NOBODY CHECKED —
    #: a corpus row whose `cross_check` is not `passed`, almost always
    #: `no_reference`: the fp32 oracle could not be built for that cell, so
    #: the kernel's number was recorded unverified. 40,591 rows of the
    #: 2,469,869 measured are in that state (1.6%), and for the biggest
    #: attention shapes it is unavoidable — an O(S²) fp32 score matrix does
    #: not fit beside the kernel on one card.
    #:
    #: Counted because the alternative readings are both wrong. Refusing
    #: those rows would drop the only measurements the biggest cells have
    #: and fall back to the roofline, which is further from the truth than
    #: an unverified measurement. Saying nothing leaves a reader unable to
    #: tell a total built on checked numbers from one built on unchecked
    #: ones — the per-row badge has carried the verdict all along, and
    #: nothing added it up.
    unchecked_rows: int = 0
    #: Rows per non-measured state. The lists above name each key (or op)
    #: once, however many rows share it — the thing to measure — so their
    #: lengths do not add up to `total_rows - measured_rows`; these do.
    rows_by_state: Tuple[Tuple[str, int], ...] = ()
    #: The formula's total, set only at full coverage.
    total_s: Optional[float] = None

    @classmethod
    def of(cls, rows: Iterable[Tuple[str, str, str]], *,
           unchecked: int = 0,
           aggregation_ids: Sequence[str] = ()) -> "MeasuredTrack":
        """The coverage of `(state, label, reason)` per row: `label` its key
        (or op, when unplaced), `reason` its closed unplaced reason or why it
        was declined.

        `unchecked` is how many of the measured rows carry a cross-check
        verdict other than `passed`. The caller counts it because the
        caller is what holds each row's verdict (`Folded.track` reads the
        selection's badge); this records it.
        """
        n, measured = 0, 0
        lists: Dict[str, List[Any]] = {s: [] for s in STATES if s != MEASURED}
        details: List[Dict[str, str]] = []
        rows = list(rows)
        with_ids = len(aggregation_ids) > 0
        if with_ids and len(aggregation_ids) != sum(1 for _ in rows):
            raise ValueError("a coverage detail states every row once")
        for i, (state, label, reason) in enumerate(rows):
            if state not in STATES:
                raise ValueError(f"unknown coverage state {state!r}; one of {STATES}")
            n += 1
            if state == MEASURED:
                measured += 1
            elif state == DECLINED:
                lists[DECLINED].append((label, reason))
            elif state == UNPLACED:
                # Empty/None is the pre-structured form. A producer that can
                # name the row's aggregation must also name its closed reason.
                allowed_legacy = ("", None) if not with_ids else ()
                if reason not in (*allowed_legacy, *UNPLACED_REASONS):
                    raise ValueError(
                        f"unknown unplaced reason {reason!r}; one of {UNPLACED_REASONS}")
                lists[UNPLACED].append(label)
                if with_ids:
                    details.append({"op": label, "aggregation_id": aggregation_ids[i],
                                    "reason": reason})
            else:
                lists[state].append(label)
        if unchecked > measured:
            raise ValueError(
                f"{unchecked} unchecked rows of {measured} measured: a row "
                f"that was not measured has no verdict to be unchecked")
        return cls(measured, n, *(tuple(dict.fromkeys(lists[s]))
                                  for s in (MISSING, AMBIGUOUS, UNPLACED, DECLINED)),
                   unchecked_rows=int(unchecked),
                   unplaced_details=tuple(details),
                   rows_by_state=tuple((s, len(lists[s])) for s in lists
                                       if lists[s]))

    @classmethod
    def unread(cls, rows: int) -> "MeasuredTrack":
        """`rows` rows nothing was looked up for (a theory estimate, or a
        point before its sweep's lookup): no row in any state."""
        return cls(0, int(rows))

    def with_total(self, total_s: float) -> "MeasuredTrack":
        if not self.complete:
            raise ValueError("a measured total exists only at full coverage")
        return replace(self, total_s=float(total_s))

    @property
    def complete(self) -> bool:
        return self.total_rows > 0 and self.measured_rows == self.total_rows

    @property
    def t_s(self) -> Optional[float]:
        """The measured total, at full coverage only."""
        return self.total_s if self.complete else None

    def coverage(self) -> Dict[str, Any]:
        """The coverage as a response states it: `{measured, total, states}`
        (`states` holds only the non-empty lists; `declined` as
        `{key, reason}`). `unplaced_details` is additive and parallel to
        `states.unplaced`; consumers must not parse the latter's op strings."""
        states: Dict[str, Any] = {}
        for name, items in ((MISSING, self.missing), (AMBIGUOUS, self.ambiguous),
                            (UNPLACED, self.unplaced)):
            if items:
                states[name] = list(items)
        if self.declined:
            states[DECLINED] = [{"key": k, "reason": r} for k, r in self.declined]
        return {"measured": self.measured_rows, "total": self.total_rows,
                **({"unchecked": self.unchecked_rows}
                   if self.unchecked_rows else {}),
                **({"unplaced_details": [dict(d) for d in self.unplaced_details]}
                   if self.unplaced_details else {}),
                **({"states": states, "rows_by_state": dict(self.rows_by_state)}
                   if states else {})}


# ---------------------------------------------------------------------------
# Substitution: law text at a point.
# ---------------------------------------------------------------------------


class _ExactPrinter(LambdaPrinter):
    """Prints a law's rationals as `Fraction`s, so a compiled law adds and
    floors exactly and turns into a float only where a float value (a card's
    rate, a measured time) enters it. Terms print in the order the
    expression holds them (`order="none"`): an exact sum is the same sum in
    any order, and sorting them for print costs more than the rest of the
    compile."""

    _default_settings: ClassVar[dict] = {**LambdaPrinter._default_settings, "order": "none"}

    def _print_Rational(self, expr: sp.Rational) -> str:
        return f"Fraction({expr.p}, {expr.q})"

    def _print_Cases(self, expr: Any) -> str:
        # Only the case the point selects is evaluated: the other may
        # divide by what is zero there (`dim.ratio`).
        condition, then, otherwise = expr.args
        return (f"(({self._print(then)}) if ({self._print(condition)}) "
                f"else ({self._print(otherwise)}))")

    def _print_Quotient(self, expr: Any) -> str:
        # The quotient is taken only where its divisor is not zero.
        condition, empty, part, whole = expr.args
        return (f"(({self._print(empty)}) if ({self._print(condition)}) "
                f"else (_law_div({self._print(part)}, "
                f"{self._print(whole)})))")


def _each_law_once(exprs: Sequence[Any]
                   ) -> Tuple[List[Tuple[sp.Symbol, Any]], List[Any]]:
    """The laws of one compiled list, each computed once (`lambdify`'s
    `cse` hook): a law is its own variable, and a later law that holds an
    earlier one whole — a row's step time holds its FLOPs and bytes — reads
    that variable rather than printing and computing it again. Only whole
    laws of the list are named, never a part of one: each is computed
    anyway, in the list's order, so no part of a case is computed where
    the case does not select it (`_print_Cases`)."""
    named: Dict[Any, sp.Symbol] = {}
    assigned: List[Tuple[sp.Symbol, Any]] = []
    out: List[Any] = []
    # Rebuilt as written: a `Max` of a variable is not compared again. One
    # context for the list: entering and leaving `evaluate(False)` clears
    # SymPy's cache each time.
    with sp.evaluate(False):
        for i, expr in enumerate(exprs):
            if not isinstance(expr, sp.Basic) or expr.is_Atom:
                out.append(expr)
                continue
            if expr in named:
                out.append(named[expr])
                continue
            variable = sp.Symbol(f"_law{i}")
            if named:
                expr = expr.xreplace(named)
            assigned.append((variable, expr))
            named[expr] = variable
            out.append(variable)
    return assigned, out


def compile_law(exprs: Sequence[Any], names: Tuple[str, ...]
                ) -> Callable[..., Any]:
    """Laws compiled over `names`, in that order, exactly (`_ExactPrinter`):
    one function returning their values in order — every point of a sweep
    substituting into it. A name a law reads that is not in `names`
    raises."""
    by_name = {sym.name: sym for expr in exprs for sym in expr.free_symbols}
    stray = sorted(set(by_name) - set(names))
    if stray:
        raise ValueError(f"laws read {stray}, which the point does not bind "
                         f"(it binds {sorted(names)})")
    return sp.lambdify([by_name.get(n, sp.Symbol(n)) for n in names],
                       list(exprs),
                       modules=[{"math": math, "Fraction": Fraction,
                                 "_law_div": exact_div}],
                       printer=_ExactPrinter,
                       cse=_each_law_once)


class _FloatPrinter(_ExactPrinter):
    """EXPERIMENT (exp/float-projection): the same law graph, evaluated in
    machine floats — a rational prints as one division, `_law_div` is the
    plain `/`. Only `_print_Rational` changes: `Cases`/`Quotient` keep their
    select-only-the-taken-arm shape (that is semantics, not precision)."""

    def _print_Rational(self, expr: sp.Rational) -> str:
        return f"({expr.p}/{expr.q})"


def _eachLawInOrder(exprs: Sequence[Any]
                    ) -> Tuple[List[Tuple[sp.Symbol, Any]], List[Any]]:
    """Like `_each_law_once`, but every expression is assigned (even a repeat
    or an atom), because a CSE graph's later expressions read the variables
    the earlier ones define."""
    assigned: List[Tuple[sp.Symbol, Any]] = []
    out: List[Any] = []
    for index, expr in enumerate(exprs):
        variable = sp.Symbol(f"_law{index}")
        assigned.append((variable, expr))
        out.append(variable)
    return assigned, out


def compile_law_float(exprs: Sequence[Any], names: Tuple[str, ...]
                      ) -> Callable[..., Any]:
    """EXPERIMENT: `compile_law`'s float twin — same graph, same names,
    float arithmetic. For measuring the projection's exact-arithmetic cost,
    not for shipping."""
    by_name = {sym.name: sym for expr in exprs for sym in expr.free_symbols}
    return sp.lambdify([by_name.get(n, sp.Symbol(n)) for n in names],
                       list(exprs),
                       modules=[{"math": math, "_law_div": lambda a, b: a / b}],
                       printer=_FloatPrinter,
                       cse=_eachLawInOrder)


class _VectorPrinter(_FloatPrinter):
    """The same law graph, printed for numpy: every input may be an array.
    `Cases` becomes `np.where` (both arms evaluate, the unselected one's
    inf/nan is discarded), `Quotient` the same; `Max`/`Min`, `Piecewise` and
    the logic connectives print as numpy's element-wise forms, since Python's
    `max`/`and` ask an array for one truth value; `math.*` resolves to
    numpy's functions of the same names (`compile_law_vector`)."""

    def _print_Cases(self, expr: Any) -> str:
        condition, then, otherwise = expr.args
        return (f"np.where({self._print(condition)}, {self._print(then)}, "
                f"{self._print(otherwise)})")

    def _print_Quotient(self, expr: Any) -> str:
        condition, empty, part, whole = expr.args
        return (f"np.where({self._print(condition)}, {self._print(empty)}, "
                f"({self._print(part)}) / ({self._print(whole)}))")

    def _print_Piecewise(self, expr: Any) -> str:
        # The pieces in order, the first true one taken: a fold of
        # `np.where` from the last piece in. A final piece is its own
        # default; with no `True` piece the uncovered points are nan.
        pieces = list(expr.args)
        last_value, last_condition = pieces[-1]
        out = (self._print(last_value) if last_condition == sp.true
               else f"np.where({self._print(last_condition)}, "
                    f"{self._print(last_value)}, np.nan)")
        for value, condition in reversed(pieces[:-1]):
            out = (f"np.where({self._print(condition)}, "
                   f"{self._print(value)}, {out})")
        return out

    def _elementwise(self, func: str, args: Sequence[Any]) -> str:
        printed = [self._print(arg) for arg in args]
        out = printed[0]
        for arg in printed[1:]:
            out = f"{func}({out}, {arg})"
        return out

    def _print_Max(self, expr: Any) -> str:
        return self._elementwise("np.maximum", expr.args)

    def _print_Min(self, expr: Any) -> str:
        return self._elementwise("np.minimum", expr.args)

    def _print_And(self, expr: Any) -> str:
        return self._elementwise("np.logical_and", expr.args)

    def _print_Or(self, expr: Any) -> str:
        return self._elementwise("np.logical_or", expr.args)

    def _print_Not(self, expr: Any) -> str:
        return f"np.logical_not({self._print(expr.args[0])})"


def compile_law_vector(exprs: Sequence[Any], names: Tuple[str, ...]
                       ) -> Callable[..., Any]:
    """A law compiled for numpy arrays: the same graph, but every input
    may be an array and every output is an array of the broadcast shape.
    Both arms of a `Cases` evaluate (the unselected one's inf/nan is
    discarded by `np.where`); callers suppress the divide warnings."""
    import numpy as np
    by_name = {sym.name: sym for expr in exprs for sym in expr.free_symbols}
    program = sp.lambdify([by_name.get(n, sp.Symbol(n)) for n in names],
                          list(exprs),
                          modules=[{"np": np, "math": np,
                                    "_law_div": lambda a, b: a / b}],
                          printer=_VectorPrinter,
                          cse=_eachLawInOrder)
    # A construct `_VectorPrinter` does not print element-wise falls back to
    # Python's, which asks a whole array for one truth value: refused here,
    # where the law is compiled, not where a batch first reaches it.
    scalar = _SCALAR_ONLY.search(inspect.getsource(program))
    if scalar:
        raise ValueError(f"a law prints {scalar.group(0)!r}, which is not "
                         "element-wise: `_VectorPrinter` needs its numpy form")
    return program


#: Python constructs that read one truth value or compare whole operands.
_SCALAR_ONLY = re.compile(r"\b(?:if|else|and|or|not)\b|\b(?:max|min)\(")


def exact_div(part: Any, whole: Any) -> Any:
    """A quotient of two whole numbers stays exact in compiled law text.

    Python's ``/`` always makes a float, even for ``int / int``; a law's
    `Quotient` is exact until a card's float rate enters it, like every other
    rational in the law language.
    """
    if isinstance(part, int) and isinstance(whole, int):
        return Fraction(part, whole)
    return part / whole


# Compatibility for readers that learned the runtime helper by its old name.
_exact_div = exact_div


@lru_cache(maxsize=8)
def _compiled_law(text: str, names: Tuple[str, ...]) -> Any:
    return compile_law([read_walk_law(text)], names)


def evaluate(text: str, binding: Mapping[str, Any]) -> Any:
    """Law `text` at a point: every symbol it reads bound by `binding`
    (name → number). Exact where no float enters."""
    names = tuple(sorted(binding))
    return _compiled_law(str(text), names)(
        *(binding[n] for n in names))[0]


# ---------------------------------------------------------------------------
# The measured side.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeasuredFormula:
    """A measured total over its terms as law text, Σ_k w_k·n_k·T_k — the
    estimator writes it (one aggregation with the SOL total; the weights,
    a draft's forwards or a pipeline's stages, are in the text) — and which
    terms cost nothing (0 in the text, no symbol). `n_k` (launches per step)
    and `T_k` (one launch's measured time) are bound per point."""

    text: str
    zero_cost: Tuple[bool, ...]

    def at(self, launches: Sequence[float], times: Sequence[Optional[float]],
           terms: Optional[Iterable[int]] = None) -> float:
        """The total at a point — or, with `terms`, the same formula's share
        of those terms alone (every other term's time bound to 0): one
        formula, one compiled form, whatever part of it is asked."""
        only = None if terms is None else set(terms)
        binding: Dict[str, float] = {}
        for k, z in enumerate(self.zero_cost):
            if not z:
                binding[f"n_{k}"] = float(launches[k])
                binding[f"T_{k}"] = (0.0 if only is not None and k not in only
                                     else float(times[k]))
        return float(evaluate(self.text, binding)) if binding else 0.0

    def at_many(self, launches: Any, times: Any) -> Any:
        """The same law at many points, with two-dimensional bindings.

        The expression is the one declaration `at` reads; only its bindings
        are columns. This is the record-level fold's total, not a second
        Gallery formula.
        """
        count = len(self.zero_cost)
        if not isinstance(launches, ABCMapping):
            launches = {
                f"n_{i}": launches[:, i] for i in range(count)}
        if not isinstance(times, ABCMapping):
            times = {f"T_{i}": times[:, i] for i in range(count)}
        return evaluate(self.text, {**launches, **times})


def blend(t_sol: float, sol_measured: float, measured_part_s: float
          ) -> Dict[str, float]:
    """The partial track — its one definition: the step's SOL total
    `t_sol` with the measured terms' SOL (`sol_measured`, the same terms
    the SOL total weights) swapped for their measured share `measured_part_s`.
    The SOL total and the measured formula are one aggregation
    (`StepSum.total` over `t_op` and over `n·T`), so a term's two shares
    are interchangeable. `t_s` is the blend, `measured_share` the part of
    it that is measured. Whoever holds the SOL states `sol_measured`: a
    walk's priced rows (`Folded.partial`), or a pool point's floor form at
    the reader's floors (`row_roofline.FloorForm.terms_at`)."""
    t_s = float(t_sol) - float(sol_measured) + float(measured_part_s)
    return {"t_s": t_s, "measured_part_s": float(measured_part_s),
            "measured_share": (float(measured_part_s) / t_s
                               if t_s > 0 else 0.0)}


def partial_of(formula: "MeasuredFormula", measured_terms: Sequence[int],
               measured_part_s: float, sol: Sequence[Optional[float]],
               t_sol: Optional[float]) -> Optional[Dict[str, float]]:
    """The partial track (`blend`) off a measure's own SOL leaves
    (`PointMeasure.sol`), weighted by `formula` as the SOL total weights
    them: the one reading both folds (`Folded`, `MatrixFold`) share. None
    when the step has no SOL total, or the measure states no SOL — a pool
    point, whose SOL is a function of the floors its reader picks
    (`row_roofline.FloorForm.terms_at`). At full coverage the blend is the
    measured total by construction: the SOL total is its terms' sum."""
    if t_sol is None or not sol:
        return None
    live = [k for k in measured_terms if not formula.zero_cost[k]]
    unpriced = [k for k in live if k >= len(sol) or sol[k] is None]
    if unpriced:
        raise ValueError(
            f"measured terms {unpriced[:5]} have no SOL leaf: a measured "
            "term is a priced row of this walk")
    width = len(formula.zero_cost)
    leaves = [0.0 if v is None else float(v) for v in sol]
    leaves += [0.0] * (width - len(leaves))
    return blend(t_sol, formula.at([1.0] * width, leaves, live),
                 measured_part_s)


def key_label(key: Key) -> str:
    """A key as the coverage lists it."""
    return f"{key.signature} {key.shape_json}"
