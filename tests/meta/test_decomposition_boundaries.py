"""Ratchets for the architecture-decomposition course correction.

Phase 2 must stop growing the old extraction pattern: functions moved into
new files and reattached to a class at module bottom, plus one bespoke
Protocol per extracted file.  These tests freeze the current debt exactly;
growth fails, and a real reduction requires lowering the ratchet in the
same commit.
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARCH = REPO / "backend/arch"
OP_CONTRACT = ARCH / "op_contract.py"

EXPECTED_CLASS_MUTATIONS: set[str] = set()

EXPECTED_PROTOCOLS = set(['backend/arch/eval/activation_surface.py:ActivationProgramSurface',
 'backend/arch/eval/analysis_surface.py:AnalysisProgramSurface',
 'backend/arch/eval/cache_access.py:AccessAnalysis',
 'backend/arch/eval/cache_access.py:AccessFacts',
 'backend/arch/eval/cache_access.py:AccessProgram',
 'backend/arch/eval/cache_context.py:ContextAnalysis',
 'backend/arch/eval/cache_context.py:ContextEdges',
 'backend/arch/eval/cache_context.py:ContextFacts',
 'backend/arch/eval/cache_context.py:ContextNode',
 'backend/arch/eval/cache_context.py:ContextPrecision',
 'backend/arch/eval/cache_context.py:ContextProgram',
 'backend/arch/eval/cache_context.py:OpDeclaration',
 'backend/arch/eval/fusion_rewrite.py:MaterializationSource',
 'backend/arch/eval/layer.py:LayerProgramSurface',
 'backend/arch/eval/node.py:Evaluable',
 'backend/arch/eval/node.py:Identified',
 'backend/arch/eval/node.py:InputRef',
 'backend/arch/eval/program_index/contracts.py:BlockTemplateLike',
 'backend/arch/eval/program_structure.py:ComponentCallSiteSource',
 'backend/arch/eval/program_structure.py:ResolvedSpecSource',
 'backend/arch/eval/program_surface.py:ProgramSurface',
 'backend/arch/eval/transforms_deployment.py:Annotation',
 'backend/arch/eval/transforms_deployment.py:GraphTransform',
 'backend/arch/ops_base.py:OpView',
 'backend/arch/shape_node.py:ShapeNode',
 'backend/arch/shape_node.py:ShapeRef'])

EXPECTED_STRUCTURAL_ACCESS = {'getattr:alt_shape_in': 1,
 'getattr:gather_source': 2,
 'getattr:input_kinds': 2,
 'getattr:input_roles': 2,
 'getattr:input_usages': 2,
 'getattr:output_kind': 5,
 'getattr:preserves_input_kind': 6,
 'getattr:preserving_sources': 3,
 'getattr:secondary_output_kinds': 2,
 'getattr:secondary_outputs': 2}


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return path.relative_to(root).as_posix()


def _arch_class_names(root: Path) -> set[str]:
    names: set[str] = set()
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                names.add(node.name)
    return names


def _class_attribute_mutations(root: Path = ARCH) -> set[str]:
    """All runtime class-surface mutations AST can see in ``root``.

    This covers public and private direct assignment, augmented assignment,
    ``setattr``, and ``Class.__dict__`` mutation.  A dynamic site is recorded
    as ``Class.*``; the goal is to stop new sites, not to bless the current
    loop's spelling.
    """
    class_names = _arch_class_names(root)
    sites: set[str] = set()
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign)
                    else [node.target])
                for target in targets:
                    if (isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id in class_names):
                        sites.add(
                            f"{_relative(path, root)}:"
                            f"{target.value.id}.{target.attr}")
                    if (isinstance(target, ast.Subscript)
                            and isinstance(target.value, ast.Attribute)
                            and target.value.attr == "__dict__"
                            and isinstance(target.value.value, ast.Name)
                            and target.value.value.id in class_names):
                        sites.add(
                            f"{_relative(path, root)}:"
                            f"{target.value.value.id}.*")
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "setattr"
                    and node.args
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id in class_names):
                sites.add(
                    f"{_relative(path, root)}:{node.args[0].id}.*")
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "update"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "__dict__"
                    and isinstance(node.func.value.value, ast.Name)
                    and node.func.value.value.id in class_names):
                sites.add(
                    f"{_relative(path, root)}:"
                    f"{node.func.value.value.id}.*")
    return sites


def _protocol_aliases(tree: ast.AST) -> tuple[set[str], set[str]]:
    aliases = {"Protocol"}
    prefixes: set[str] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.ImportFrom)
                and node.module in {"typing", "typing_extensions"}):
            for alias in node.names:
                if alias.name == "Protocol":
                    aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in {"typing", "typing_extensions"}:
                    prefixes.add(alias.asname or alias.name)
    return aliases, prefixes


def _is_protocol_base(
    base: ast.expr, aliases: set[str], prefixes: set[str]
) -> bool:
    if isinstance(base, ast.Name):
        return base.id in aliases
    if isinstance(base, ast.Attribute):
        return (base.attr == "Protocol"
                and isinstance(base.value, ast.Name)
                and base.value.id in prefixes)
    if isinstance(base, ast.Subscript):
        return _is_protocol_base(base.value, aliases, prefixes)
    return False


def _protocol_classes(root: Path = ARCH) -> set[str]:
    classes: set[str] = set()
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases, prefixes = _protocol_aliases(tree)
        for node in ast.walk(tree):
            if (isinstance(node, ast.ClassDef)
                    and any(_is_protocol_base(base, aliases, prefixes)
                            for base in node.bases)):
                classes.add(f"{_relative(path, root)}:{node.name}")
    return classes


def _structural_access_counts(path: Path = OP_CONTRACT) -> Counter[str]:
    counts: Counter[str] = Counter()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = (
            node.func.id if isinstance(node.func, ast.Name)
            else node.func.attr if isinstance(node.func, ast.Attribute)
            else None)
        if function not in {"getattr", "hasattr", "attrgetter"}:
            continue
        field = "<dynamic>"
        if function == "attrgetter":
            if (node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)):
                field = node.args[0].value
        elif (len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)):
            field = node.args[1].value
        counts[f"{function}:{field}"] += 1
    return counts


def test_runtime_class_attribute_mutation_is_frozen() -> None:
    sites = _class_attribute_mutations()
    assert sites == EXPECTED_CLASS_MUTATIONS, (
        "class attribute mutation changed. New extraction must own its "
        "collaborator explicitly rather than attaching functions back to "
        "Program/Evaluator/Analysis; a real reduction must lower this "
        f"ratchet: added={sorted(sites - EXPECTED_CLASS_MUTATIONS)}, "
        f"removed={sorted(EXPECTED_CLASS_MUTATIONS - sites)}"
    )


def test_arch_protocol_population_is_frozen() -> None:
    classes = _protocol_classes()
    assert classes == EXPECTED_PROTOCOLS, (
        "backend/arch Protocol population changed. Do not add another "
        "per-file private dispatch protocol; model the real collaborator or "
        "stateless function instead. A real reduction must lower this "
        f"ratchet: added={sorted(classes - EXPECTED_PROTOCOLS)}, "
        f"removed={sorted(EXPECTED_PROTOCOLS - classes)}"
    )


def test_op_contract_structural_access_is_frozen() -> None:
    counts = _structural_access_counts()
    assert dict(counts) == EXPECTED_STRUCTURAL_ACCESS, (
        "op_contract.py structural access changed. Consume one explicit "
        "declaration protocol instead of adding lookup calls; a real "
        "reduction must lower this ratchet. "
        f"actual={dict(sorted(counts.items()))}"
    )


def test_scanner_detects_public_dynamic_and_dict_class_mutations(
        tmp_path: Path) -> None:
    source = (
        "class Probe:\n"
        "    pass\n"
        "Probe.public = public\n"
        "setattr(Probe, name, value)\n"
        "Probe.__dict__['other'] = other\n"
        "Probe.__dict__.update(more)\n"
    )
    (tmp_path / "probe.py").write_text(source, encoding="utf-8")
    assert _class_attribute_mutations(tmp_path) == {
        "probe.py:Probe.public",
        "probe.py:Probe.*",
    }


def test_scanner_detects_generic_and_aliased_protocols(
        tmp_path: Path) -> None:
    source = (
        "from typing import Protocol as P\n"
        "class Outer:\n"
        "    class Generic(P[int]):\n"
        "        pass\n"
    )
    (tmp_path / "protocol.py").write_text(source, encoding="utf-8")
    assert _protocol_classes(tmp_path) == {
        "protocol.py:Generic",
    }


def test_scanner_counts_structural_access_by_ast(tmp_path: Path) -> None:
    source = (
        "getattr(obj, 'field')\n"
        "hasattr(obj, 'other')\n"
        "operator.attrgetter('third')\n"
        "# getattr('comment', 'not-counted')\n"
    )
    path = tmp_path / "access.py"
    path.write_text(source, encoding="utf-8")
    assert dict(_structural_access_counts(path)) == {
        "attrgetter:third": 1,
        "getattr:field": 1,
        "hasattr:other": 1,
    }
