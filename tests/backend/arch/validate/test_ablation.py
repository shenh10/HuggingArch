"""Falsifiable gates for `validate()` guard-ablation levers and Finding.lever."""
from __future__ import annotations

import ast
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

from backend.arch.cache_formats import CacheFormat
from backend.arch.loader import ResolvedSpec
from backend.arch.schema import ArchSpec, BlockGraph, GraphNode, ModelLayer
from backend.arch.validate import (
    _ablation,
    _cache_writes,
    _orchestrator,
    _structural,
)
from backend.arch.validate._ablation import (
    AblationLever,
    ENV_VAR,
    lever_disabled,
    parse_disabled,
)
from backend.arch.validate._finding import Finding
from backend.arch.structural import StructOp, compare

PROJECT_ROOT = Path(__file__).resolve().parents[4]
ORCHESTRATOR_PATH = PROJECT_ROOT / "backend" / "arch" / "validate" / "_orchestrator.py"


def _lever_arg(node: ast.Call, pos: int) -> ast.AST | None:
    if len(node.args) > pos:
        return node.args[pos]
    for kw in node.keywords:
        if kw.arg == "lever":
            return kw.value
    return None


def _enum_member_value(expr: ast.AST) -> str | None:
    if (
        isinstance(expr, ast.Attribute)
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "AblationLever"
        and expr.attr in AblationLever.__members__
    ):
        return AblationLever[expr.attr].value
    return None


def _is_finding_lever_fallback(expr: ast.AST) -> bool:
    """Recognize the typed Finding.lever dispatch:
    `w.lever if w.lever is not None else AblationLever.<MEMBER>`."""
    if not isinstance(expr, ast.IfExp):
        return False
    if not (isinstance(expr.body, ast.Attribute) and expr.body.attr == "lever"):
        return False
    return _enum_member_value(expr.orelse) is not None


def _scan_ablation_lever_calls(source: str) -> tuple[set[str], list[str]]:
    """Collect every lever literal passed to `off(...)`, `_off(...)`, or
    `lever_disabled(..., ...)` in `source`, plus any unexpected dynamic call."""
    tree = ast.parse(source)
    parent_of: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_of[child] = parent

    literals: set[str] = set()
    unexpected: list[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in ("off", "_off"):
            arg = _lever_arg(node, 0)
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                literals.add(arg.value)
            elif arg is not None and _enum_member_value(arg) is not None:
                literals.add(_enum_member_value(arg))
            elif arg is not None and _is_finding_lever_fallback(arg):
                continue
            else:
                unexpected.append(f"line {node.lineno}: {ast.unparse(node)}")
        elif (
            (isinstance(func, ast.Name) and func.id == "lever_disabled")
            or (isinstance(func, ast.Attribute) and func.attr == "lever_disabled")
        ):
            arg = _lever_arg(node, 1)
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                literals.add(arg.value)
            elif arg is not None and _enum_member_value(arg) is not None:
                literals.add(_enum_member_value(arg))
            elif (
                isinstance(arg, ast.Name)
                and isinstance(parent_of.get(node), ast.Lambda)
                and any(
                    p.arg == arg.id for p in parent_of[node].args.args
                )
            ):
                # `_off = lambda lever: lever_disabled(_disabled, lever)`
                continue
            else:
                unexpected.append(f"line {node.lineno}: {ast.unparse(node)}")
    return literals, unexpected


def _synthetic_resolved() -> ResolvedSpec:
    """Minimal self-contained spec with a roleless component and dead-end node."""
    roleless = BlockGraph(
        inputs=["x"],
        graph={
            "proj": GraphNode(
                op="linear", inputs=["x"],
                dims={"in": "d_model", "out": "d_model"},
            ),
        },
        outputs=["proj"],
    )
    block = BlockGraph(
        inputs=["x"],
        graph={
            "sub": GraphNode(op="roleless_comp", inputs=["x"]),
            "dead": GraphNode(op="rmsnorm", inputs=["x"], dim="d_model"),
        },
        outputs=["sub"],
    )
    spec = ArchSpec(
        name="ablation_demo",
        model_inputs={"input_ids": {"kind": "tokens"}},
        dims={"d_model": "config.hidden_size"},
        model=[
            ModelLayer(
                name="embed", op="embedding", inputs=["input_ids"],
                boundary_role="input_embedding",
                dims={"n_vocab": "d_model", "d_model": "d_model"},
            ),
            ModelLayer(
                name="layers", template="block", repeat="n_layers",
                inputs=["embed"],
            ),
        ],
        blocks={"block": block},
        components={"roleless_comp": roleless},
    )
    return ResolvedSpec(
        spec,
        {"d_model": 16, "n_layers": 1},
        {"hidden_size": 16, "torch_dtype": "bfloat16"},
        {},
    )


class TestOrchestratorAblationLiterals(unittest.TestCase):
    def test_orchestrator_lever_literals_equal_ablation_lever_enum(self):
        """Every `_off("...")` / `off("...")` / `lever_disabled(..., "...")`
        literal in `_orchestrator.py` must match `{m.value for m in AblationLever}`
        exactly — neither a typo/undeclared lever nor a dead enum member can
        survive."""
        literals, unexpected = _scan_ablation_lever_calls(
            ORCHESTRATOR_PATH.read_text(encoding="utf-8")
        )
        self.assertEqual(
            unexpected, [],
            f"unverified dynamic lever calls in _orchestrator.py: {unexpected}",
        )
        expected = {m.value for m in AblationLever}
        self.assertEqual(
            literals, expected,
            f"missing from _orchestrator.py: {sorted(expected - literals)}; "
            f"undeclared in AblationLever: {sorted(literals - expected)}",
        )

    def test_scanner_is_falsifiable_on_extra_missing_and_dynamic_calls(self):
        expected = {m.value for m in AblationLever}
        all_calls = "\n".join(f'off("{v}")' for v in sorted(expected))

        lits, unexp = _scan_ablation_lever_calls(all_calls + '\n_off("phantom")\n')
        self.assertEqual(unexp, [])
        self.assertEqual(lits - expected, {"phantom"})

        lits, unexp = _scan_ablation_lever_calls(
            all_calls + '\nlever_disabled(disabled, "bogus")\n'
        )
        self.assertEqual(unexp, [])
        self.assertEqual(lits - expected, {"bogus"})

        partial = "\n".join(
            f'off("{v}")' for v in sorted(expected - {"analysis"})
        )
        lits, unexp = _scan_ablation_lever_calls(partial)
        self.assertEqual(unexp, [])
        self.assertEqual(expected - lits, {"analysis"})

        _, unexp = _scan_ablation_lever_calls("off(dynamic_name)\n")
        self.assertEqual(len(unexp), 1)


class TestAblationLeverSemantics(unittest.TestCase):
    def test_ablation_module_uses_enum_and_drops_string_tables(self):
        self.assertTrue(issubclass(AblationLever, str))
        self.assertTrue(issubclass(AblationLever, Enum))
        self.assertFalse(hasattr(_ablation, "SOURCE_DIFF_KINDS"))
        self.assertFalse(hasattr(_ablation, "_KNOWN"))

        self.assertTrue(_ablation._IMPLIES)
        for parent, subs in _ablation._IMPLIES.items():
            self.assertIsInstance(parent, AblationLever)
            self.assertIsInstance(subs, frozenset)
            self.assertTrue(subs)
            for sub in subs:
                self.assertIsInstance(sub, AblationLever)

    def test_parse_disabled_empty_and_unknown_tokens(self):
        self.assertEqual(parse_disabled(""), frozenset())
        with mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop(ENV_VAR, None)
            self.assertEqual(parse_disabled(), frozenset())
        self.assertEqual(parse_disabled("nonexistent, typo"), frozenset())
        self.assertEqual(
            parse_disabled("  Source , BOGUS , shape "),
            frozenset({AblationLever.SOURCE, AblationLever.SHAPE}),
        )

    def test_parse_disabled_expands_parent_implications(self):
        self.assertEqual(
            parse_disabled("weight"),
            frozenset({AblationLever.WEIGHT, AblationLever.PACKING}),
        )
        self.assertEqual(
            parse_disabled("structural"),
            frozenset({AblationLever.STRUCTURAL, AblationLever.SCHEDULE}),
        )
        self.assertEqual(
            parse_disabled("axiom"),
            frozenset({AblationLever.AXIOM, AblationLever.SWA_WINDOW}),
        )
        # Sub-levers never imply their parent.
        self.assertEqual(
            parse_disabled("packing"), frozenset({AblationLever.PACKING})
        )
        self.assertEqual(
            parse_disabled("schedule"), frozenset({AblationLever.SCHEDULE})
        )
        self.assertEqual(
            parse_disabled("swa_window"), frozenset({AblationLever.SWA_WINDOW})
        )

    def test_lever_disabled_accepts_enum_or_str_and_rejects_unknown(self):
        disabled = parse_disabled("weight")
        self.assertTrue(lever_disabled(disabled, AblationLever.WEIGHT))
        self.assertTrue(lever_disabled(disabled, "weight"))
        self.assertTrue(lever_disabled(disabled, "packing"))
        self.assertFalse(lever_disabled(disabled, "source"))
        self.assertFalse(lever_disabled(disabled, AblationLever.SOURCE))
        with self.assertRaises(ValueError):
            lever_disabled(frozenset(), "not_a_lever")


class TestFindingLeverTaggingAndAblation(unittest.TestCase):
    def test_finding_normalizes_lever_and_keeps_wire_dict_unchanged(self):
        f = Finding(kind="k", detail="d", lever="source")
        self.assertIs(f.lever, AblationLever.SOURCE)
        self.assertEqual(f.as_dict(), {"kind": "k", "detail": "d"})
        with self.assertRaises(ValueError):
            Finding(kind="k", detail="d", lever="not_a_lever")

    def test_structural_diff_tags_all_comparator_warnings_as_source(self):
        resolved = _synthetic_resolved()
        fwd_ops = [
            StructOp(kind="call", name="a"),
            StructOp(kind="call", name="b"),
            StructOp(kind="call", name="only_in_fwd"),
            StructOp(kind="add", name="residual"),
            StructOp(kind="branch_detected", name="if"),
        ]
        spec_ops = [
            StructOp(kind="call", name="b"),
            StructOp(kind="call", name="a"),
            StructOp(kind="call", name="only_in_spec"),
        ]
        diff_check = lambda _fwd, _block: compare(fwd_ops, spec_ops)
        out = _structural._structural_diff_warnings(
            diff_check, object(), resolved, ["block", "missing_tmpl"]
        )
        by_kind = {w.kind: w for w in out}
        expected_source_kinds = {
            "add_count_mismatch",
            "forward_call_missing_in_spec",
            "spec_call_not_in_forward",
            "call_order_mismatch",
            "forward_has_branches",
        }
        self.assertEqual(set(by_kind), expected_source_kinds | {"unknown_template"})
        for kind in expected_source_kinds:
            self.assertIs(by_kind[kind].lever, AblationLever.SOURCE, kind)
        self.assertIs(by_kind["unknown_template"].lever, AblationLever.STRUCTURAL)

        # Branch dedup across multiple templates preserves `lever=SOURCE`.
        deduped = _structural._dedupe_branch_warnings(
            [by_kind["forward_has_branches"], by_kind["forward_has_branches"]],
            ["block_a", "block_b"],
        )
        self.assertEqual(len(deduped), 1)
        self.assertIs(deduped[0].lever, AblationLever.SOURCE)

    def test_structural_unlocated_and_topology_warnings_declare_levers(self):
        resolved = _synthetic_resolved()
        with mock.patch.object(
            _structural, "describe_forward_source",
            return_value={"files": [], "paths": []},
        ):
            no_files = _structural._run_structural_checks("demo/model", resolved)
        self.assertEqual([w.kind for w in no_files], ["forward_block_unlocated"])
        self.assertIs(no_files[0].lever, AblationLever.SOURCE)

        with (
            mock.patch.object(
                _structural, "describe_forward_source",
                return_value={
                    "files": [{"path": "m.py", "text": "x = 1\n"}],
                    "paths": ["m.py"],
                },
            ),
            mock.patch.object(
                _structural, "locate_layer_forward",
                return_value=(None, ["Top"], "no layer"),
            ),
        ):
            unlocated = _structural._run_structural_checks("demo/model", resolved)
        by_kind = {w.kind: w for w in unlocated}
        self.assertIs(by_kind["forward_block_unlocated"].lever, AblationLever.SOURCE)
        for topo_kind in (
            "component_missing_role",
            "component_missing_description",
            "low_role_coverage",
            "dead_end_node",
        ):
            self.assertIn(topo_kind, by_kind)
            self.assertIs(by_kind[topo_kind].lever, AblationLever.STRUCTURAL, topo_kind)

    def test_cache_write_findings_declare_source_lever(self):
        src = (
            "class Attn:\n"
            "    def __init__(self):\n"
            "        self.register_buffer('kv_cache', None)\n"
            "    def forward(self, kv):\n"
            "        act_quant(kv, 64)\n"
            "        self.kv_cache[:, 0] = kv\n"
        )
        bf16 = CacheFormat.plain("BF16")
        with (
            mock.patch.object(
                _cache_writes, "recorded_forward_files",
                return_value=[{"path": "m/model.py", "text": src}],
            ),
            mock.patch.object(
                _cache_writes, "_stored_formats",
                return_value=iter([(bf16, False, "kv")]),
            ),
        ):
            findings = _cache_writes.run_cache_write_check("demo/model", None)
        self.assertTrue(findings)
        for f in findings:
            self.assertEqual(f.kind, "cache_write_quantised_unmodelled")
            self.assertIs(f.lever, AblationLever.SOURCE)

    def test_ablate_warnings_filters_structural_warnings_by_declared_lever(self):
        def _make_checks():
            return SimpleNamespace(
                shape_mismatches=[],
                axiom_warnings=[],
                selection_read_errors=[],
                type_contract_warnings=[],
                cross_layer_warnings=[],
                module_exec_warnings=[],
                rotary_position_errors=[],
                attention_mask_errors=[],
                unread_parameter_errors=[],
                dead_end_projection_errors=[],
                param_config_errors=[],
                packing_errors=[],
                analysable_errors=[],
                structural_warnings=[
                    Finding(kind="add_count_mismatch", lever=AblationLever.SOURCE),
                    Finding(
                        kind="cache_write_quantised_unmodelled",
                        lever=AblationLever.SOURCE,
                    ),
                    # Synthetic new source-diff kind — proves ablation needs no
                    # hardcoded kind table.
                    Finding(
                        kind="future_source_diff_warning",
                        lever=AblationLever.SOURCE,
                    ),
                    Finding(kind="dead_end_node", lever=AblationLever.STRUCTURAL),
                    Finding(kind="check_crashed"),
                ],
            )

        def _run(env: str) -> list[str]:
            disabled = parse_disabled(env)
            checks = _make_checks()
            _orchestrator._ablate_warnings(
                checks, ([], 0, [], []), lambda lv: lever_disabled(disabled, lv)
            )
            return [w.kind for w in checks.structural_warnings]

        self.assertEqual(
            _run(""),
            [
                "add_count_mismatch",
                "cache_write_quantised_unmodelled",
                "future_source_diff_warning",
                "dead_end_node",
                "check_crashed",
            ],
        )
        self.assertEqual(_run("source"), ["dead_end_node", "check_crashed"])
        self.assertEqual(
            _run("structural"),
            [
                "add_count_mismatch",
                "cache_write_quantised_unmodelled",
                "future_source_diff_warning",
            ],
        )
        self.assertEqual(_run("source,structural"), [])


if __name__ == "__main__":
    unittest.main()
