"""Ownership and behavior contracts for traffic format questions."""
from __future__ import annotations

import ast
import inspect
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints

from backend.arch.eval import traffic, traffic_formats
from backend.arch.eval.traffic import (
    Streamed, Written, matmul_operands, multiplies_weight,
    read_representations, reader_format, streamed_formats, streamed_sources,
    weight_promotion, weight_promotions, widest_format,
)


class _Rep:
    """A one-segment stand-in for `Representations`."""

    def __init__(self, logical_dtype: str) -> None:
        self.resident = SimpleNamespace(logical_dtype=logical_dtype)

    def __iter__(self):
        return iter((self,))


    def split_at_load(self, _format):
        return self


def test_traffic_formats_have_one_owner_module() -> None:
    """The representation/promotion surface lives outside byte derivation."""
    identities = {
        "Written": Written,
        "Streamed": Streamed,
        "_borrowed_sources": traffic._borrowed_sources,
        "read_representations": read_representations,
        "reader_format": reader_format,
        "streamed_sources": streamed_sources,
        "widest_format": widest_format,
        "streamed_formats": streamed_formats,
        "multiplies_weight": multiplies_weight,
        "weight_promotion": weight_promotion,
        "weight_promotions": weight_promotions,
        "matmul_operands": matmul_operands,
    }
    for name, public in identities.items():
        assert getattr(traffic, name) is public
        assert getattr(traffic_formats, name) is public
        assert Path(inspect.getsourcefile(public)).name == (
            "traffic_formats.py"), name

    source = Path(inspect.getsourcefile(traffic)).read_text()
    tree = ast.parse(source)
    assert not any(
        node.name in set(identities)
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef))
    assert not any(
        node.name in set(identities)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))


def test_traffic_formats_import_without_derivation() -> None:
    """The format owner must not load traffic derivation."""
    root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import backend.arch.eval.traffic_formats as formats; "
            "import sys; "
            "assert 'backend.arch.eval.traffic' not in sys.modules",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_streamed_resolves_type_hints_and_split_rows() -> None:
    hints = get_type_hints(Streamed)
    assert set(hints) == {"own", "borrowed", "split", "precision"}

    streamed = Streamed(
        own={7: Fraction(1, 3)}, borrowed=(), split=frozenset({7}),
        precision=object())
    assert streamed.piece_rows(7, 6) == 2


def test_widest_and_streamed_formats_prefer_owned_representations() -> None:
    wide = _Rep("F32")
    narrow = _Rep("BF16")
    formats = {7: [wide], 9: [narrow]}
    streamed = Streamed(
        own={7: 1}, borrowed=(9,), split=frozenset(), precision=object())

    assert widest_format((narrow, wide)).logical_dtype == "F32"
    assert streamed_formats(formats, streamed) == (wide,)
    assert read_representations(formats, streamed, 8) == (wide,)


def test_weight_promotion_uses_the_widest_unquantized_weight() -> None:
    rep = _Rep("F32")
    formats = {7: [rep]}
    streamed = Streamed(
        own={7: 1}, borrowed=(), split=frozenset(), precision=object())
    node = SimpleNamespace(role="weight", display_path="wide")
    program = SimpleNamespace(stack_of=lambda _node: "backbone")
    precision = SimpleNamespace(edge_bytes=lambda *_args: 2.0)

    promoted = weight_promotion(
        node, streamed, multiplies=True, formats=formats,
        precision=precision, program=program)
    assert promoted == Written(4.0, "F32")


def test_borrowed_sources_and_gemms_are_format_owners() -> None:
    identity = SimpleNamespace(
        uid=1, is_component=False, op="parameter_tensor",
        inputs_obj=())
    reader = SimpleNamespace(
        uid=2, is_component=False, op="add",
        inputs_obj=(SimpleNamespace(src=identity),))
    program = SimpleNamespace(nodes=lambda: iter((identity, reader)))
    assert traffic._borrowed_sources(program) == {2: (1,)}

    gemm = SimpleNamespace(
        uid=3, declaration=SimpleNamespace(is_linear_map=True))
    program = SimpleNamespace(
        nodes=lambda: iter((gemm,)),
        by_uid=lambda uid: gemm if uid == 3 else None)
    assert multiplies_weight(program, (3,))
