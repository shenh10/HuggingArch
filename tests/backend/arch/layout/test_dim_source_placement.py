"""Falsifiable vocabulary gates for `DIM_SOURCE_PLACEMENT` and `DIM_SOURCE_KINDS`."""
from __future__ import annotations

import ast
import inspect
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend.arch.axis_propagation import DIM_SOURCE_KINDS, DimSource, DimSourceKind
from backend.arch.layout import geometry
from backend.arch.layout.edge import EdgeState
from backend.arch.layout.geometry import DIM_SOURCE_PLACEMENT, geometry_from_dim_map
from backend.arch.layout.parallel_config import ParallelConfig
from backend.arch.layout.propagation import LayoutPropagation


def _extract_string_values(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.IfExp):
        return _extract_string_values(node.body) | _extract_string_values(node.orelse)
    return set()


def _constructed_dim_source_kinds() -> set[str]:
    src = Path(inspect.getsourcefile(DimSource)).read_text(encoding="utf-8")
    tree = ast.parse(src)
    kinds: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "DimSource"
        ):
            kind_node = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "kind"),
                None,
            )
            if kind_node is not None:
                kinds |= _extract_string_values(kind_node)
    return kinds


def _handled_geometry_placements() -> set[str]:
    src = Path(inspect.getsourcefile(geometry_from_dim_map)).read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "geometry_from_dim_map"
    )
    handled: set[str] = set()
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and node.left.id == "placement"
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.Eq)
            and len(node.comparators) == 1
            and isinstance(node.comparators[0], ast.Constant)
            and isinstance(node.comparators[0].value, str)
        ):
            handled.add(node.comparators[0].value)
    return handled


class TestDimSourcePlacementGate(unittest.TestCase):
    def test_dim_source_placement_keys_subset_of_dim_source_kinds(self):
        self.assertEqual(DIM_SOURCE_KINDS, frozenset(k.value for k in DimSourceKind))
        self.assertLessEqual(set(DIM_SOURCE_PLACEMENT), DIM_SOURCE_KINDS)
        self.assertEqual(_constructed_dim_source_kinds(), set(DIM_SOURCE_KINDS))
        with self.assertRaisesRegex(ValueError, "unknown DimSource.kind"):
            DimSource("not_a_real_kind")

    def test_dim_source_placement_values_covered_by_geometry_from_dim_map(self):
        handled = _handled_geometry_placements()
        self.assertEqual(set(DIM_SOURCE_PLACEMENT.values()), handled)

    def test_unmapped_dim_source_kind_refused_in_geometry_from_dim_map(self):
        rule = LayoutPropagation.of(ParallelConfig(), "prefill")
        node = SimpleNamespace(uid=1, op="custom_op", display_path="test_node")
        state = EdgeState((rule.replicated(),))
        with (
            mock.patch.object(geometry, "dim_map", return_value=(DimSource("const"),)),
            self.assertRaisesRegex(ValueError, "is not a layout transfer"),
        ):
            geometry_from_dim_map(rule, node, [state], [(4,)])


if __name__ == "__main__":
    unittest.main()
