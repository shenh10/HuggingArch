"""The analysis program field is a post-walk surface, not a concrete class."""
from __future__ import annotations

from typing import get_type_hints

from backend.arch.eval.analysis import Analysis
from backend.arch.eval.analysis import OwnCopies
from backend.arch.eval.analysis_surface import AnalysisProgramSurface
from backend.arch.eval.fusion import FusedProgram, rebase_analysis
from backend.arch.eval.fusion_rewrite import _rebased_own_copies
from backend.arch.eval.launch import FusedNode
from backend.arch.eval.layer import Layer, Rewrite
from backend.arch.eval.program import Program
from backend.arch.eval.program_surface import ProgramSurface
from backend.arch.eval.transforms import Deployment
from backend.inference.framework_bindings import (
    CardEnvironment, get_binding,
)
from backend.inference.fusion_plans import FUSION_SCHEMES
from backend.inference.gpu_specs import get_gpu
from backend.arch.eval.fusion import Framework
from tests.snapshots import shared_program, shared_walk


def _framework() -> Framework:
    binding = get_binding("vllm")
    assert binding is not None
    return Framework.of(binding, FUSION_SCHEMES, CardEnvironment.of(get_gpu(None)))


def test_the_analysis_program_field_takes_the_program_surface() -> None:
    assert get_type_hints(Analysis)["program"] is AnalysisProgramSurface
    assert set(AnalysisProgramSurface.__protocol_attrs__) == (
        set(ProgramSurface.__protocol_attrs__) | {
            "spec", "block_index", "stack_blocks", "reads",
            "has_dispatch_zone", "is_routed", "multiplicity",
            "dynamic_step_node_uids", "copy_factors",
        }
    )


def test_rebase_analysis_takes_and_returns_the_analysis_owner() -> None:
    hints = get_type_hints(rebase_analysis)
    assert hints["analysis"] is Analysis
    assert hints["return"] is Analysis
    assert hints["program"] is AnalysisProgramSurface


def test_own_copies_rebase_is_partial_not_defaulted() -> None:
    """A fused node keeps its members' multiplier only when they agree."""
    program = shared_program("meta-llama__Llama-3.2-1B")
    one = OwnCopies(1, 1)
    two = OwnCopies(2, 2)
    three = OwnCopies(3, 3)
    analysis = Analysis(
        program=program,
        cost=Layer(),
        shapes=Layer(),
        own_copies=Layer(program, {1: one, 2: two, 3: three}),
    )
    rewrite = Rewrite(
        origins={10: (1, 2), 11: (3,)},
        dropped=frozenset({1, 2}),
    )

    rebased = _rebased_own_copies(analysis, program, rewrite)

    assert 10 not in rebased
    assert rebased[11] == three
    assert rebased[3] == three


def test_a_rebased_analysis_carries_the_fused_program() -> None:
    program = shared_program("meta-llama__Llama-3.2-1B")
    analysis = shared_walk(Deployment(program).at(input_tokens=128))
    fused, rewrite = _framework().rewrite(analysis.program, analysis)
    rebased = rebase_analysis(analysis, fused, rewrite)

    assert isinstance(program, ProgramSurface)
    assert isinstance(program, AnalysisProgramSurface)
    assert isinstance(fused, FusedProgram)
    assert isinstance(fused, AnalysisProgramSurface)
    assert isinstance(rebased.program, ProgramSurface)
    assert rebased.program is fused
    assert isinstance(rebased.program, FusedProgram)
    assert not isinstance(rebased.program, Program)
    launch = next(node for node in fused.nodes() if isinstance(node, FusedNode))
    assert rebased.program.by_uid(launch.uid) is launch
    assert rebased.program.spec is program.spec
    template = program.blocks[0]
    assert rebased.program.block_index(template) == program.block_index(template)
    assert rebased.program.stack_blocks() == program.stack_blocks()
    assert rebased.program.reads(template.roots[0]) == program.reads(
        template.roots[0])
    assert rebased.program.has_dispatch_zone == program.has_dispatch_zone
    assert rebased.program.is_routed(launch.uid) == (
        launch.uid in rebased.program.routed_uids)
    multiplicity = rebased.program.multiplicity()
    assert multiplicity.program is rebased.program
    assert launch.uid in multiplicity
    assert rebased.layer_multiplicity().program is rebased.program
    recount = rebased.recount(
        rebased.instances, rebased.layer_multiplicity())
    assert recount.program is rebased.program
    assert rebased.program.dynamic_step_node_uids == (
        program.dynamic_step_node_uids)
    assert rebased.program.copy_factors == program.copy_factors


def test_a_routed_fused_launch_answers_is_routed_from_the_postwalk_graph() -> None:
    program = shared_program("Qwen__Qwen3-30B-A3B")
    analysis = shared_walk(Deployment(program).at(input_tokens=128))
    fused, _rewrite = _framework().rewrite(analysis.program, analysis)
    launch = next(
        node for node in fused.nodes()
        if isinstance(node, FusedNode) and node.uid in fused.routed_uids
    )

    assert fused.is_routed(launch.uid) is True
    assert fused.node_is_routed(launch) is True
