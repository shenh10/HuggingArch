"""Ownership and compatibility tests for the transforms split.

The transform owners are direct modules, not private sections of the facade.
These tests pin that split without turning the compatibility re-exports into a
second implementation.
"""
from __future__ import annotations

import ast
import inspect
import subprocess
import sys
from pathlib import Path
from types import ModuleType

from backend.arch.eval import (
    transforms,
    transforms_callsite,
    transforms_deployment,
    transforms_workload,
)
from backend.arch.eval.transforms import (
    DECODE, ENCODE, PREFILL, CallSite, Deployment, Parallelism, Phase,
    Workload,
)
from backend.arch.eval.layer import Rewrite
from backend.arch.eval.precision import PrecisionProfile

PROJECT_ROOT = Path(__file__).resolve().parents[4]
EVAL_DIR = PROJECT_ROOT / "backend" / "arch" / "eval"

WORKLOAD_NAMES = {
    "Workload",
    "Phase",
    "tp_divides",
    "Parallelism",
    "_decode_form",
    "splice_sampled_head",
    "_spliced_sampled_head",
    "phase_form",
    "rebind_decode_variants",
}
DEPLOYMENT_NAMES = {
    "GraphTransform",
    "Annotation",
    "Deployment",
    "_declared",
    "_handed_by",
}
CALLSITE_NAMES = {
    "CallSite",
    "_layers_label",
    "isolate_resolved",
    "_read_stream_declarations",
    "analyze_isolated",
}


def _definitions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }


def _moved_objects(owner: ModuleType, names: set[str]) -> list[object]:
    return [getattr(owner, name) for name in sorted(names)]


EXPECTED_FACADE_NAMES = frozenset({
    "AS_SHIPPED",
    "Annotation",
    "Any",
    "Binding",
    "BlockGraph",
    "CallSite",
    "DECODE",
    "Definition",
    "Deployment",
    "Dict",
    "Dim",
    "Domain",
    "ENCODE",
    "EngineGap",
    "Evaluator",
    "FormatPolicy",
    "Formats",
    "Fraction",
    "FrozenSet",
    "FusedProgram",
    "GraphNode",
    "GraphTransform",
    "HandedTensor",
    "IndivisibleHeadRepartition",
    "Iterable",
    "LayoutPropagation",
    "List",
    "Mapping",
    "ModelLayer",
    "OP_REGISTRY",
    "Optional",
    "PREFILL",
    "ParallelConfig",
    "Parallelism",
    "Phase",
    "Point",
    "Program",
    "ProgramSurface",
    "Protocol",
    "ResolvedPrecision",
    "ResolvedSpec",
    "Rewrite",
    "STEP_LAWS",
    "Sequence",
    "SpecRefusal",
    "Stack",
    "StreamLaw",
    "StreamSpec",
    "Tuple",
    "Workload",
    "analyze_isolated",
    "annotations",
    "binding_of",
    "cached_node_uids",
    "dataclass",
    "declared_workload",
    "degree_in_phase",
    "dims",
    "eval_dim_expr",
    "expr_of",
    "field",
    "fields",
    "get_default_loader",
    "isolate_resolved",
    "legal_cp_degrees",
    "maximum",
    "minimum",
    "module_path",
    "names_of",
    "nearest",
    "phase_form",
    "produced_width",
    "ratio_symbol",
    "rebase_analysis",
    "rebind_decode_variants",
    "replace",
    "replicated_encoders",
    "resolve_block_input_ports",
    "sp",
    "specialize_block",
    "splice_sampled_head",
    "tp_divides",
    "value_of",
})


def test_transform_owners_define_their_exact_surface() -> None:
    assert _definitions(
        EVAL_DIR / "transforms_workload.py") == WORKLOAD_NAMES
    assert _definitions(
        EVAL_DIR / "transforms_deployment.py") == DEPLOYMENT_NAMES
    assert _definitions(
        EVAL_DIR / "transforms_callsite.py") == CALLSITE_NAMES
    assert _definitions(EVAL_DIR / "transforms.py") == set()


def test_transform_facade_reexports_owner_identity() -> None:
    for owner, names in (
        (transforms_workload, WORKLOAD_NAMES),
        (transforms_deployment, DEPLOYMENT_NAMES),
        (transforms_callsite, CALLSITE_NAMES),
    ):
        for name in sorted(names):
            assert getattr(transforms, name) is getattr(owner, name), name


def test_transform_facade_preserves_the_old_import_surface() -> None:
    """The complete pre-split public namespace stays importable."""
    public = {
        name for name in vars(transforms) if not name.startswith("_")
    }
    assert public == EXPECTED_FACADE_NAMES

    assert transforms.PREFILL is transforms_workload.PREFILL
    assert transforms.Binding.__module__ == "backend.arch.eval.binding"
    assert transforms.Program is sys.modules[
        "backend.arch.eval.program"].Program


def test_transform_workload_imports_without_later_owners() -> None:
    code = (
        "import sys; import backend.arch.eval.transforms_workload; "
        "assert 'backend.arch.eval.transforms' not in sys.modules; "
        "assert 'backend.arch.eval.transforms_deployment' not in sys.modules; "
        "assert 'backend.arch.eval.transforms_callsite' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT,
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_transform_deployment_imports_without_callsite_or_facade() -> None:
    code = (
        "import sys; import backend.arch.eval.transforms_deployment; "
        "assert 'backend.arch.eval.transforms' not in sys.modules; "
        "assert 'backend.arch.eval.transforms_callsite' not in sys.modules; "
        "assert 'backend.arch.eval.transforms_workload' in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT,
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_transform_callsite_imports_without_the_facade() -> None:
    code = (
        "import sys; import backend.arch.eval.transforms_callsite; "
        "assert 'backend.arch.eval.transforms' not in sys.modules; "
        "assert 'backend.arch.eval.transforms_deployment' in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT,
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_workload_phase_and_parallelism_behavior_stays_local() -> None:
    workload, values = Workload(
        batch=3, input_tokens=11, output_tokens=2, s_verify=4,
    ).symbolic()

    assert values == {
        "B": 3, "s_input": 11, "s_output": 2, "s_prefix": 0,
        "s_verify": 4, "rho": 1,
    }
    assert workload.batch.free_symbols.pop().name == "B"

    resolved = Phase(DECODE, cache_len=17).resolve(
        Workload(input_tokens=11, s_verify=4))
    assert resolved["s_query"] == 4
    assert resolved["s_kv"] == 20
    assert resolved["s_pairs"] == 74

    config = Parallelism(tp=4).as_parallel_config()
    assert config.tp_attention == 4
    assert config.tp_dense_ffn == 4


def test_deployment_composition_and_callsite_projection_stay_local() -> None:
    class _Transform:
        def rewrite(self, program, analysis):
            return program, Rewrite()

    deployment = Deployment(
        program=object(),
        workload=Workload(batch=2),
        phase=Phase(PREFILL),
    )
    profile = PrecisionProfile()
    assert deployment.with_precision(profile).precision is profile
    assert deployment.during(DECODE).phase.kind == DECODE
    transform = _Transform()
    assert deployment.fused(transform).fusions == (transform,)

    site = CallSite(
        address="layers.3.vision", role=None, stack="encoder", formats=None,
        call="3/vision", label="encoder · vision",
        handed=(("prefill", ((1, 512),)),), encoder=ENCODE,
    )
    assert site.where_made.phase == ENCODE
    assert site.described() == "3/vision (encoder · vision) [1, 512]"


def test_transform_owner_source_files_are_direct() -> None:
    """`inspect` must land on the owner, proving these are not wrapper copies."""
    for owner, names in (
        (transforms_workload, WORKLOAD_NAMES),
        (transforms_deployment, DEPLOYMENT_NAMES),
        (transforms_callsite, CALLSITE_NAMES),
    ):
        for obj in _moved_objects(owner, names):
            assert Path(inspect.getsourcefile(obj)).parent == EVAL_DIR
            assert inspect.getmodule(obj) is owner
