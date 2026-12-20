"""Ownership and compatibility contracts for public traffic records."""
from __future__ import annotations

import ast
import inspect
import subprocess
import sys
from dataclasses import fields
from dataclasses import replace
from pathlib import Path
from typing import Tuple, get_type_hints

from backend.arch.eval import traffic, traffic_contracts
from backend.arch.eval.traffic import TableRead, Traffic, TrafficGeometry


def test_traffic_contracts_have_one_owner() -> None:
    """The derivation does not define the records it exchanges."""
    assert traffic.TableRead is traffic_contracts.TableRead
    assert traffic.Traffic is traffic_contracts.Traffic
    assert traffic.TrafficGeometry is traffic_contracts.TrafficGeometry
    assert Path(inspect.getsourcefile(Traffic)).name == (
        "traffic_contracts.py")

    source = Path(inspect.getsourcefile(traffic)).read_text()
    tree = ast.parse(source)
    owned = {
        "TableRead", "Traffic", "TrafficGeometry", "_EdgeRead",
        "CastLaunch", "_PortWrite", "_EdgeBranchRead", "_EdgePartRead",
    }
    assert not any(
        node.name in owned
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef))


def test_traffic_reexports_the_term_records_and_resolves_annotations() -> None:
    """Old traffic imports and `Traffic`'s term annotations stay usable."""
    assert traffic._EdgeRead is traffic_contracts._EdgeRead
    assert traffic.CastLaunch is traffic_contracts.CastLaunch
    assert traffic._PortWrite is traffic_contracts._PortWrite
    assert traffic._EdgeBranchRead is traffic_contracts._EdgeBranchRead
    assert traffic._EdgePartRead is traffic_contracts._EdgePartRead

    hints = get_type_hints(Traffic)
    assert hints["table"] == TableRead | None
    assert hints["in_edges"] == Tuple[traffic_contracts._EdgeRead, ...]
    assert hints["out_terms"] == Tuple[traffic_contracts._PortWrite, ...]
    assert hints["cast"] == traffic_contracts.CastLaunch | None


def test_traffic_contracts_import_without_traffic_derivation() -> None:
    """The contract owner must not depend on the traffic derivation module."""
    root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        [sys.executable, "-c", (
            "import backend.arch.eval.traffic_contracts; import sys; "
            "assert 'backend.arch.eval.traffic' not in sys.modules"
        )],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_table_read_scaling_and_borrowing() -> None:
    read = TableRead(weight=10, metadata=2, lookups=4, rows=20)

    assert read.scaled(3) == TableRead(
        weight=30, metadata=6, lookups=4, rows=20)
    borrowed = replace(read, borrowed=True)
    assert borrowed.scaled(3) is borrowed


def test_traffic_combines_scales_and_reports_intensity() -> None:
    left = Traffic(
        weight_reads=10, metadata_reads=1, act_reads=2, act_writes=3,
        kv_reads=4, convert_bytes=5, borrowed_weight_reads=6,
        borrowed_metadata_reads=1, weight_elems=7,
        borrowed_weight_elems=8, table=TableRead(
            weight=10, metadata=2, lookups=4, rows=20))
    right = Traffic(
        weight_reads=1, metadata_reads=2, act_reads=3, act_writes=4,
        kv_reads=5, convert_bytes=6, borrowed_weight_reads=7,
        borrowed_metadata_reads=8, weight_elems=9,
        borrowed_weight_elems=10)

    combined = left + right
    assert combined == Traffic.sum((left, right))
    assert combined.total == 68
    assert left.scaled(3).total == 3 * left.total
    assert Traffic(act_reads=100).intensity(400) == 4
    assert Traffic().intensity(400) == 0


def test_traffic_geometry_declares_its_physical_inputs() -> None:
    assert {field.name for field in fields(TrafficGeometry)} == {
        "shapes", "storage", "formats", "cache", "whole_shapes",
        "cache_view_frame_divisor",
    }
