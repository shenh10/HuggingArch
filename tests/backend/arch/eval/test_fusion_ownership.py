"""Ownership and compatibility contracts for the split fusion owners."""

from __future__ import annotations

import ast
import inspect
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.arch.eval import fusion, fusion_matching, fusion_rewrite
from backend.arch.eval.analysis import Analysis
from backend.arch.eval.layer import Layer, Rewrite
from tests.snapshots import shared_program


MATCHING_CONTRACTS = (
    fusion_matching.ViewChains,
    fusion_matching.BoundaryView,
    fusion_matching.OperandRoles,
    fusion_matching.SeamEdge,
    fusion_matching.Seams,
    fusion_matching.MatchAnswer,
    fusion_matching.GraphCondition,
)
MATCHING_FUNCTIONS = (
    fusion_matching._producers,
    fusion_matching._producer_ids,
    fusion_matching._descendants,
    fusion_matching._scopes,
    fusion_matching._writing_leaves,
    fusion_matching._input_ports,
    fusion_matching._external_inputs,
    fusion_matching._boundary_outputs,
    fusion_matching._named_member,
    fusion_matching._walked_output,
    fusion_matching._consumers,
    fusion_matching._Taken,
    fusion_matching._Runs,
    fusion_matching._Binding,
    fusion_matching._dag_matches,
    fusion_matching._dag_bindings,
    fusion_matching._parallel_matches,
)
REWRITE_CONTRACTS = (fusion_rewrite.Fusion, fusion_rewrite.Framework)
REWRITE_FUNCTIONS = (
    fusion_rewrite.fusion_matches,
    fusion_rewrite.materialize_tree,
    fusion_rewrite.kept_rows,
    fusion_rewrite._moves_values,
    fusion_rewrite._passed_through,
    fusion_rewrite.rebase_shapes,
    fusion_rewrite.union_consts,
    fusion_rewrite._last_kv_length,
    fusion_rewrite.rebase_analysis,
    fusion_rewrite._tree_high_water,
    fusion_rewrite._exposed_ports,
)


def test_fusion_owners_have_one_source_module() -> None:
    """Matching and rewrite definitions no longer live in the facade."""
    for owner, moved in (
        (fusion_matching, MATCHING_CONTRACTS + MATCHING_FUNCTIONS),
        (fusion_rewrite, REWRITE_CONTRACTS + REWRITE_FUNCTIONS),
    ):
        for public in moved:
            assert fusion.__dict__[public.__name__] is public, public.__name__
            assert Path(inspect.getsourcefile(public)).name == Path(
                inspect.getsourcefile(owner)
            ).name, public.__name__

    source = Path(inspect.getsourcefile(fusion)).read_text()
    tree = ast.parse(source)
    moved_names = {
        public.__name__
        for public in (
            MATCHING_CONTRACTS + MATCHING_FUNCTIONS
            + REWRITE_CONTRACTS + REWRITE_FUNCTIONS
        )
    }
    assert not any(
        node.name in moved_names
        for node in ast.walk(tree)
        if isinstance(
            node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        )
    )
    assert "from .fusion_matching import (" in source
    assert "from .fusion_rewrite import (" in source


def test_matching_imports_without_rewrite_or_facade() -> None:
    """The matching owner has no import-time dependency on rewriting."""
    root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import backend.arch.eval.fusion_matching; "
                "assert 'backend.arch.eval.fusion' not in sys.modules; "
                "assert 'backend.arch.eval.fusion_rewrite' not in sys.modules"
            ),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_rewrite_imports_without_the_facade() -> None:
    """The rewrite owner may consume matching, but not the facade."""
    root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import backend.arch.eval.fusion_rewrite; "
                "assert 'backend.arch.eval.fusion' not in sys.modules"
            ),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_legacy_fusion_import_surface_remains_available() -> None:
    """The compatibility facade preserves the old module namespace."""
    for name in (
        "CROSSES",
        "ViewChains",
        "BoundaryView",
        "OperandRoles",
        "Seams",
        "GraphCondition",
        "Fusion",
        "Framework",
        "fusion_matches",
        "materialize_tree",
        "rebase_shapes",
        "rebase_analysis",
        "_dag_bindings",
        "_passed_through",
    ):
        assert hasattr(fusion, name), name


def test_matching_and_rewrite_contracts_keep_their_laws() -> None:
    assert fusion.CROSSES == ("component",)
    assert fusion.MatchAnswer(True).holds
    assert not fusion.MatchAnswer(False).holds
    with pytest.raises(TypeError):
        bool(fusion.MatchAnswer(True))

    scheme = SimpleNamespace(output_dtype=None)
    transform = fusion.Fusion.named("scheme", {"scheme": scheme})
    assert transform.scheme is scheme
    with pytest.raises(ValueError, match="not a boundary"):
        fusion.Fusion.named(
            "scheme", {"scheme": scheme}, crosses="stack")

    program = shared_program("meta-llama__Llama-3.2-1B")
    empty = SimpleNamespace(nodes=lambda: iter(()))
    assert fusion.fusion_matches(empty, empty, Rewrite(), {}) == ()

    analysis = Analysis(program=program, cost=Layer(), shapes=Layer())
    assert fusion.rebase_analysis(analysis, program, Rewrite()) is analysis
