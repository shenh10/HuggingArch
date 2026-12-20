"""Ownership contracts for the evaluator's mutable walk state."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

from backend.arch.eval import evaluator, walk
from backend.arch.eval.evaluator import Evaluator, Walk


def test_walk_state_has_one_owner_outside_the_evaluator() -> None:
    """`Walk` owns the run's result maps; `Evaluator` owns the traversal."""
    assert evaluator.Walk is walk.Walk
    assert evaluator.CarryEntry is walk.CarryEntry
    assert evaluator.PassEntry is walk.PassEntry
    assert evaluator.share is walk.share
    assert Evaluator is evaluator.Evaluator
    assert Path(inspect.getsourcefile(Walk)).name == "walk.py"

    source = Path(inspect.getsourcefile(Evaluator)).read_text()
    tree = ast.parse(source)
    assert not any(
        node.name in {"CarryEntry", "PassEntry", "Walk"}
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef))
    assert "from .walk import CarryEntry, PassEntry, Walk, share" in source
