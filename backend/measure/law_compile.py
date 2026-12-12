"""Symbolic law compilation and evaluation.

Compiles SymPy walk/roofline law expressions over point bindings into callable
Python/NumPy functions: exact rational arithmetic (`compile_law`, `evaluate`),
float projection (`compile_law_float`), and vectorized NumPy projection
(`compile_law_vector`).
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import inspect
import math
import re
from typing import Any, Callable, ClassVar, Dict, List, Mapping, Sequence, Tuple

import sympy as sp
from sympy.printing.lambdarepr import LambdaPrinter

from backend.arch.law_text import read_walk_law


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


@lru_cache(maxsize=8)
def _compiled_law(text: str, names: Tuple[str, ...]) -> Any:
    return compile_law([read_walk_law(text)], names)


def evaluate(text: str, binding: Mapping[str, Any]) -> Any:
    """Law `text` at a point: every symbol it reads bound by `binding`
    (name → number). Exact where no float enters."""
    names = tuple(sorted(binding))
    return _compiled_law(str(text), names)(
        *(binding[n] for n in names))[0]
