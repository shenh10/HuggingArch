"""The explicit Program surface a fused view exposes.

Fusion used to answer unknown attributes by reflecting into the wrapped
program. These tests pin the replacement: the members are declared, their
Program/FusedProgram shapes agree, unknown members fail, and the transform
boundaries accept the same surface rather than the concrete `Program` class.
"""
from __future__ import annotations

import ast
import functools
import inspect
from pathlib import Path
from typing import Any, Tuple, get_args, get_type_hints

import pytest

from backend.arch.eval.fusion import (
    FusedProgram, Framework, Fusion, rebase_analysis,
)
from backend.arch.eval.analysis import Analysis
from backend.arch.eval.analysis_surface import AnalysisProgramSurface
from backend.arch.eval.launch import FusedNode
from backend.arch.eval import fusion as fusion_module
from backend.arch.eval import fusion_program
from backend.arch.eval.layer import Rewrite
from backend.arch.eval.program import Program
from backend.arch.eval.program_surface import (
    LookupSite as SurfaceLookupSite,
    ProgramNode,
    ProgramSurface,
    ProgramValue,
    TiedRead as SurfaceTiedRead,
)
from backend.arch.eval.program import LookupSite, TiedRead
from backend.arch.eval.transforms import Annotation, GraphTransform
from tests.snapshots import shared_program


EXPECTED_MEMBERS = frozenset({
    "ir", "resolved", "architectures", "base_binding", "blocks",
    "contributions", "encoder_uids", "handoffs",
    "inner_streams_read_after_their_stack", "language_nodes", "lookups",
    "model_inputs", "read_aliases", "stacks", "walked_inputs",
    "walked_stack_names", "whole_stream_pairings", "evaluating_stage",
    "final_inner_stream", "in_zone", "node_is_routed", "output_leaf",
    "stack_of", "threads_loop", "routed_uids", "dispatch_members", "nodes",
    "walked_nodes", "by_uid", "occurrence_layers", "block_of", "repeated_in",
})


class _SurfaceProgram:
    """The protocol's call answers, distinct enough to see a wrong member."""

    class _Node:
        uid = 1
        parent = None

    def __init__(self) -> None:
        self.ir = "ir"
        self.resolved = "resolved"
        self.architectures = ("arch",)
        self.base_binding = "base-binding"
        self.blocks = ("block",)
        self.contributions = ("contribution",)
        self.encoder_uids = frozenset({11})
        self.handoffs = ("handoff",)
        self.lookups = {15: "lookup"}
        self.model_inputs = {"input": 2}
        self.read_aliases = {13: {14: "alias"}}
        self.stacks = ("stack",)
        self.walked_inputs = ("walked-input",)
        self.walked_stack_names = frozenset({"stack"})
        self.whole_stream_pairings = ("pairing",)
        self.routed_uids = frozenset({17})
        self.dispatch_members = frozenset({19})
        self.node = object()
        self.program_node = self._Node()
        self.source = object()
        self.stage = object()

    def inner_streams_read_after_their_stack(self):
        return {"reader": {"stream": "occurrence"}}

    def language_nodes(self):
        return iter(("language-node",))

    def evaluating_stage(self, uid: int):
        return self.stage, self.node

    def final_inner_stream(self, at, name: str):
        return ("final", at, name)

    def in_zone(self, node: Any) -> bool:
        return node is self.node

    def node_is_routed(self, node: Any) -> bool:
        return node is not self.node

    def output_leaf(self, node: Any, port: str = "out"):
        return node, port

    def stack_of(self, node: Any) -> str:
        return "stack-of-node"

    def threads_loop(self, reader: int, source: Any) -> bool:
        return reader == 1 and source is self.source

    def nodes(self):
        return iter((self.program_node,))

    def walked_nodes(self):
        return iter((self.program_node,))

    def by_uid(self, uid: int):
        return self.node if uid == 1 else None

    def occurrence_layers(self, uid: int):
        return (uid, None)

    def block_of(self, uid: int):
        return uid + 1

    def repeated_in(self, uid: int):
        return (uid,)

    @property
    def spec(self):
        return "spec"

    def block_index(self, template):
        return 21

    def stack_blocks(self, aux_kind=None):
        return ("analysis-stack-block",)

    def reads(self, node):
        return frozenset({"analysis-read"})

    @property
    def has_dispatch_zone(self):
        return True

    def is_routed(self, uid: int):
        return uid == 17

    def multiplicity(self, counts=None, *, source_counts=None):
        return "multiplicity"

    @property
    def dynamic_step_node_uids(self):
        return frozenset({23})

    @property
    def copy_factors(self):
        return "copy-factors"


METHOD_CALLS = {
    "evaluating_stage": (1,),
    "final_inner_stream": ((1,), "stream"),
    "in_zone": (object(),),
    "language_nodes": (),
    "node_is_routed": (object(),),
    "output_leaf": (object(), "port"),
    "stack_of": (object(),),
    "threads_loop": (1, object()),
    "nodes": (),
    "walked_nodes": (),
    "by_uid": (1,),
    "occurrence_layers": (2,),
    "block_of": (2,),
    "repeated_in": (2,),
    "inner_streams_read_after_their_stack": (),
}
VALUE_MEMBERS = tuple(sorted(EXPECTED_MEMBERS - frozenset(METHOD_CALLS)))


def test_the_protocol_declares_exactly_the_fused_program_surface() -> None:
    assert set(ProgramSurface.__protocol_attrs__) == EXPECTED_MEMBERS
    assert get_type_hints(FusedProgram)["base"] is AnalysisProgramSurface


def test_the_fused_view_has_one_ownership_module() -> None:
    """The view is owned outside matching and materialization."""
    assert fusion_module.FusedProgram is fusion_program.FusedProgram
    assert Path(inspect.getsourcefile(FusedProgram)).name == (
        "fusion_program.py")

    fusion_source = Path(inspect.getsourcefile(Fusion)).read_text()
    fusion_tree = ast.parse(fusion_source)
    assert not any(
        node.name == "FusedProgram"
        for node in ast.walk(fusion_tree)
        if isinstance(node, ast.ClassDef))
    assert "from .fusion_program import FusedProgram" in fusion_source


def test_program_and_fused_program_agree_on_member_shapes() -> None:
    """A property on one side and a method on the other is a protocol break,
    even when a property happens to return the other side's bound method."""
    def shape(owner: type, name: str) -> str:
        try:
            member = inspect.getattr_static(owner, name)
        except AttributeError:
            return "instance-field"
        if isinstance(member, (property, functools.cached_property)):
            return "value"
        return "method"

    # `Program` holds `ir` and `resolved` as instance fields; the fused view
    # necessarily exposes them as forwarding properties.
    fields = {"ir", "resolved"}
    for name in EXPECTED_MEMBERS - fields:
        assert shape(Program, name) == shape(FusedProgram, name), name


def test_a_fused_view_forwards_the_declared_surface() -> None:
    base = _SurfaceProgram()
    fused = FusedProgram(base=base)

    assert isinstance(base, ProgramSurface)
    assert isinstance(fused, ProgramSurface)
    for name in VALUE_MEMBERS:
        assert getattr(fused, name) == getattr(base, name), name

    for name, args in METHOD_CALLS.items():
        actual = getattr(fused, name)(*args)
        expected = getattr(base, name)(*args)
        if name in {"language_nodes", "nodes", "walked_nodes"}:
            actual, expected = list(actual), list(expected)
        assert actual == expected, name


def test_language_nodes_stay_the_authored_projection_after_fusion() -> None:
    """A launch is a graph node, not an authored language node.

    Cache derivation deliberately reaches the authored component (and an
    absorbed cache-producing leaf) through the base projection: a fused launch
    has no component graph or checkpoint scope of its own.
    """
    program = shared_program("meta-llama/Llama-3.2-1B")
    origin = next(program.language_nodes())
    launch = FusedNode(
        uid=max(node.uid for node in program.nodes()) + 1,
        op="fused_language_projection_probe",
        origins=(origin.uid,),
        home_uid=origin.uid,
    )
    view = FusedProgram(
        base=program,
        fused=(launch,),
        absorbed=frozenset({origin.uid}),
    )

    assert launch in view.nodes()
    assert launch not in view.language_nodes()
    assert list(view.language_nodes()) == list(program.language_nodes())


def test_an_unknown_program_member_is_not_reflected_into_the_base() -> None:
    fused = FusedProgram(base=_SurfaceProgram())
    with pytest.raises(AttributeError, match="no_such_program_member"):
        _ = fused.no_such_program_member


def test_fusion_has_no_reflective_delegation_method() -> None:
    source = Path(inspect.getsourcefile(FusedProgram))
    assert source is not None
    reflective = [
        node for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "__getattr__"
    ]
    assert reflective == []


def test_rewrite_boundaries_take_the_program_surface() -> None:
    for method in [
        GraphTransform.rewrite,
        Fusion.rewrite,
        Framework.rewrite,
    ]:
        hints = get_type_hints(method)
        assert hints["program"] is AnalysisProgramSurface
        assert hints["analysis"] is Analysis
        assert hints["return"] == Tuple[AnalysisProgramSurface, Rewrite]


def test_the_analysis_rebase_boundary_takes_the_program_surface() -> None:
    hints = get_type_hints(rebase_analysis)
    assert hints["program"] is AnalysisProgramSurface
    assert hints["analysis"] is Analysis
    assert hints["return"] is Analysis


def test_annotation_boundaries_take_the_program_surface() -> None:
    assert get_type_hints(Annotation.annotate)["program"] is ProgramSurface


def test_the_program_surface_is_fully_typed() -> None:
    """The forwarding contract cannot fall back to `Any` at its boundary."""
    surface_source = Path(inspect.getsourcefile(ProgramSurface))
    assert surface_source is not None
    tree = ast.parse(surface_source.read_text())
    assert not any(
        (isinstance(node, ast.Name) and node.id == "Any")
        or (isinstance(node, ast.Attribute) and node.attr == "Any")
        for node in ast.walk(tree)
    )


def test_the_fused_program_forwarding_surface_is_fully_typed() -> None:
    """The view implements the typed surface without reintroducing `Any`."""
    fused_source = Path(inspect.getsourcefile(FusedProgram))
    assert fused_source is not None
    tree = ast.parse(fused_source.read_text())
    assert not any(
        (isinstance(node, ast.Name) and node.id == "Any")
        or (isinstance(node, ast.Attribute) and node.attr == "Any")
        for node in ast.walk(tree)
    )


def test_program_surface_does_not_import_its_implementations() -> None:
    """The contract stays below the compatibility facade and fused view."""
    surface_source = Path(inspect.getsourcefile(ProgramSurface))
    assert surface_source is not None
    text = surface_source.read_text()
    assert "from .program import" not in text
    assert "from .fusion_program import" not in text


def test_program_surface_value_types_keep_one_owner() -> None:
    """The compatibility imports and the surface owner are the same objects."""
    assert LookupSite is SurfaceLookupSite
    assert TiedRead is SurfaceTiedRead


def test_program_surface_names_the_post_walk_node_shapes() -> None:
    """A fused view exposes authored nodes and launches, not unknown nodes."""
    from backend.arch.eval.launch import FusedNode
    from backend.arch.eval.node import Evaluable
    from backend.arch.spec_tree import SpecIRNode

    assert ProgramNode == SpecIRNode | FusedNode
    assert ProgramValue == Evaluable | FusedNode


def test_node_facing_members_take_the_post_walk_node_union() -> None:
    """`nodes()` and `by_uid()` expose launches, so a caller handing one back
    to a graph query is inside the contract, not an annotation-only error."""
    members = [
        (owner, name)
        for owner in (ProgramSurface, Program, FusedProgram)
        for name in ("in_zone", "node_is_routed", "output_leaf", "stack_of")
    ]
    for owner, name in members:
        hints = get_type_hints(getattr(owner, name))
        assert hints["node"] is ProgramNode, (owner, name)

    for owner in (ProgramSurface, Program, FusedProgram):
        returned = get_type_hints(owner.output_leaf)["return"]
        assert get_args(returned) == (ProgramNode, str), owner

    members_hint = get_type_hints(fusion_program.routed_span)["members"]
    assert get_args(members_hint) == (ProgramNode,)


def test_a_fused_view_answers_queries_about_its_own_launches() -> None:
    """The typed contract is real: a launch returned by `by_uid()` can be
    handed straight back to the graph and leaf queries."""
    program = shared_program("Qwen__Qwen3.8-Flash-Next")
    origin = next(
        node for node in program.nodes() if program.stack_of(node) == "vision"
    )
    first_uid = max(node.uid for node in program.nodes()) + 1
    launch = FusedNode(
        uid=first_uid,
        op="fused_surface_probe",
        origins=(origin.uid,),
        home_uid=origin.uid,
    )
    view = FusedProgram(
        base=program,
        fused=(launch,),
        absorbed=frozenset({origin.uid}),
    )

    assert view.by_uid(first_uid) is launch
    assert view.output_leaf(launch) == (launch, "out")
    assert view.in_zone(launch) is launch.in_dispatch_zone
    assert view.node_is_routed(launch) == (
        launch.uid in view.routed_uids or launch.in_dispatch_zone
    )
    assert view.stack_of(launch) == "vision"


def test_a_chained_fused_view_keeps_launch_identity() -> None:
    """A later pass wraps an earlier one; each view must return its own
    launch rather than delegating the identity away."""
    program = shared_program("Qwen__Qwen3.8-Flash-Next")
    origin = next(
        node for node in program.nodes() if program.stack_of(node) == "vision"
    )
    first_uid = max(node.uid for node in program.nodes()) + 1
    first = FusedNode(
        uid=first_uid,
        op="fused_surface_probe",
        origins=(origin.uid,),
        home_uid=origin.uid,
    )
    first_view = FusedProgram(
        base=program,
        fused=(first,),
        absorbed=frozenset({origin.uid}),
    )
    second = FusedNode(
        uid=first_uid + 1,
        op="fused_surface_probe_outer",
        origins=(first_uid,),
        home_uid=origin.uid,
    )
    second_view = FusedProgram(
        base=first_view,
        fused=(second,),
        absorbed=frozenset({first_uid}),
    )

    assert second_view.by_uid(second.uid) is second
    assert second_view.by_uid(first.uid) is first
    assert fusion_program.routed_span(
        second_view, (first, second)) is first.in_dispatch_zone


def test_routed_span_rejects_a_mixed_dispatch_zone() -> None:
    """A launch cannot stand for members that would run in two zones."""
    program = shared_program("Qwen__Qwen3.8-Flash-Next")
    origin = next(
        node for node in program.nodes() if program.stack_of(node) == "vision"
    )
    first_uid = max(node.uid for node in program.nodes()) + 1
    routed = FusedNode(
        uid=first_uid,
        op="fused_dispatch_probe",
        origins=(origin.uid,),
        home_uid=origin.uid,
        in_dispatch_zone=True,
    )
    local = FusedNode(
        uid=first_uid + 1,
        op="fused_local_probe",
        origins=(origin.uid,),
        home_uid=origin.uid,
        in_dispatch_zone=False,
    )
    view = FusedProgram(
        base=program,
        fused=(routed, local),
        absorbed=frozenset({origin.uid}),
    )

    assert fusion_program.routed_span(view, (routed, routed)) is True
    with pytest.raises(ValueError, match="straddles the dispatch zone"):
        fusion_program.routed_span(view, (routed, local))


def test_stack_of_distinguishes_layer_label_from_program_stack() -> None:
    """A launch's authored layer label is not its Program stack coordinate."""
    program = shared_program("Qwen__Qwen3.8-Flash-Next")
    backbone = next(
        node for node in program.nodes() if program.stack_of(node) == ""
    )
    launch_uid = max(node.uid for node in program.nodes()) + 1
    launch = FusedNode(
        uid=launch_uid,
        op="fused_backbone_probe",
        origins=(backbone.uid,),
        home_uid=backbone.uid,
        stack_name="layers",
    )
    view = FusedProgram(
        base=program,
        fused=(launch,),
        absorbed=frozenset({backbone.uid}),
    )

    assert launch.stack_name == "layers"
    assert view.stack_of(launch) == ""
