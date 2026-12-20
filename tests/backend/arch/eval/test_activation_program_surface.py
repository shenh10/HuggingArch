"""Activation-edge evaluation consumes its own narrow program protocol."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional, Tuple, get_type_hints

from backend.arch.eval.activation_edges import (
    iteration_classes, leaf_input_ids,
)
from backend.arch.eval.activation_surface import ActivationProgramSurface
from backend.arch.eval.fusion import FusedProgram
from backend.arch.eval.layer import Rewrite
from backend.arch.eval.program import Program
from backend.arch.spec_tree import SpecIRNode, SpecIRTree
from backend.arch.spec_tree.finalization import RawSpecIRTree


PROJECT_ROOT = Path(__file__).resolve().parents[4]
ACTIVATION_EDGES = (
    PROJECT_ROOT / "backend/arch/eval/activation_edges.py")
LAYER = PROJECT_ROOT / "backend/arch/eval/layer.py"

ACTIVATION_MEMBERS = frozenset({
    "blocks", "occurrence_layers", "block_of", "output_leaf",
    "walked_nodes",
})


class _Block:
    def __init__(self, nodes: Tuple[Any, ...]) -> None:
        self.layer_indices = (0, 1)
        self._nodes = nodes

    def nodes(self) -> Tuple[Any, ...]:
        return self._nodes


class _SurfaceProgram:
    """Only the facts the activation-edge walk names in its protocol.

    It is deliberately not a `Program`, and has no `ir`, `resolved`, or
    `spec`; if the consumer reaches past the surface this test fails with
    an `AttributeError`.
    """

    def __init__(self) -> None:
        self.ref = SimpleNamespace(src=SimpleNamespace(uid=2), port=None)
        self.node = SimpleNamespace(
            uid=1,
            children=(),
            inputs_obj=(self.ref,),
            display_path="surface.leaf",
        )
        self.producer = SimpleNamespace(uid=2)
        self.blocks = (_Block((self.node,)),)

    def occurrence_layers(self, uid: int) -> Tuple[Optional[int], ...]:
        return (0, 1) if uid == 1 else ()

    def block_of(self, uid: int) -> Optional[int]:
        return 0 if uid == 1 else None

    def walked_nodes(self) -> Iterator[Any]:
        return iter((self.node,))

    def output_leaf(self, node: Any, port: str = "out") -> Tuple[Any, str]:
        return self.producer, "out"


def _program() -> Program:
    """A published one-node tree, enough to runtime-check `Program` itself."""
    node = SpecIRNode("leaf", "identity", False, uid=1)
    resolved = SimpleNamespace(
        spec=SimpleNamespace(
            custom_ops={}, model=[],
            stream_names=lambda: SimpleNamespace(produced=set()),
        ),
        site=None,
    )
    ir = RawSpecIRTree(SpecIRTree(top_level=[node]), resolved).finalize()
    return Program(resolved=resolved, ir=ir)


def _rewrite_iteration_classes() -> ast.FunctionDef:
    tree = ast.parse(LAYER.read_text())
    rewrite = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "Rewrite")
    return next(node for node in rewrite.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "iteration_classes")


def _program_members(function: ast.AST) -> set[str]:
    return {
        node.attr for node in ast.walk(function)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "program"
    }


def test_the_activation_protocol_declares_only_activation_facts() -> None:
    assert set(ActivationProgramSurface.__protocol_attrs__) == (
        ACTIVATION_MEMBERS
    )
    assert "ir" not in ACTIVATION_MEMBERS
    assert "resolved" not in ACTIVATION_MEMBERS
    assert "spec" not in ACTIVATION_MEMBERS


def test_program_and_fused_program_implement_the_activation_surface() -> None:
    surface = _SurfaceProgram()
    program = _program()
    fused = FusedProgram(base=surface)

    assert isinstance(surface, ActivationProgramSurface)
    assert isinstance(program, ActivationProgramSurface)
    assert isinstance(fused, ActivationProgramSurface)


def test_activation_edges_boundaries_take_the_activation_surface() -> None:
    for function in (iteration_classes, leaf_input_ids):
        hints = get_type_hints(function)
        assert hints["program"] is ActivationProgramSurface
    assert get_type_hints(Rewrite.iteration_classes)["program"] is (
        ActivationProgramSurface
    )


def test_activation_edges_do_not_name_program_internals() -> None:
    activation_tree = ast.parse(ACTIVATION_EDGES.read_text())
    rewrite_method = _rewrite_iteration_classes()

    for source in (activation_tree, rewrite_method):
        private_fields = {
            node.attr for node in ast.walk(source)
            if isinstance(node, ast.Attribute)
            and node.attr in {"ir", "resolved", "spec"}
        }
        assert private_fields == set()
        assert _program_members(source) <= ACTIVATION_MEMBERS

    imports = {
        imported.name
        for node in ast.walk(activation_tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "backend.arch.eval.program_surface"
        for imported in node.names
    }
    assert imports == set()


def test_activation_edges_run_from_a_surface_without_program_internals() -> None:
    surface = _SurfaceProgram()

    assert iteration_classes(surface, Rewrite(), 1) == (
        frozenset({0, 1}),
    )
    assert leaf_input_ids(surface) == {
        1: {frozenset({0, 1}): [2]},
    }
