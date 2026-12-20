"""Ownership and compatibility contracts for traffic read settlement."""

from __future__ import annotations

import ast
import inspect
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from backend.arch.eval import traffic, traffic_reads


MOVED_READ_OWNERS = (
    "ElementCopy",
    "_leaves_of",
    "_keeps_rows",
    "_moves_what_it_is_handed",
    "declared_output",
    "_port_of",
    "_copied",
    "_promoted",
    "_Fanout",
    "_head_axes",
    "_NotHead",
    "_carries_heads",
    "_head_extent",
    "_own_fanout",
    "_fanout",
    "_fanout_factor",
    "_always",
    "_is_one",
    "_repeats_nothing",
    "_elements",
    "_wider",
    "_ContextPart",
    "_ContextSplit",
    "_split_context",
    "_branch_fresh_rows",
    "_part_written",
    "_feature_part_shares",
    "_feature_part_reads",
    "_cache_view_frame_divisor",
    "_net_of_fanout",
    "_spans_in_whole_frame",
    "_activation_reads",
    "_one_cache_law",
    "produced_width",
    "produced_dtype",
    "_written_formats",
    "_record_width",
    "_inner_of",
    "_format_width",
    "_settle_gathered_live_reads",
    "_gathered_reads",
    "_query_rows",
    "_query_share",
)


def test_traffic_reads_have_one_owner_module() -> None:
    """Read settlement lives outside byte-derivation orchestration."""
    for name in MOVED_READ_OWNERS:
        owner = getattr(traffic_reads, name)
        assert traffic.__dict__[name] is owner, name
        assert Path(inspect.getsourcefile(owner)).name == "traffic_reads.py", name

    traffic_source = Path(inspect.getsourcefile(traffic)).read_text()
    traffic_tree = ast.parse(traffic_source)
    assert not any(
        node.name in MOVED_READ_OWNERS
        for node in ast.walk(traffic_tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    )
    assert "from .traffic_reads import (" in traffic_source


def test_traffic_reads_import_without_derivation() -> None:
    """The read owner does not load traffic derivation at import time."""
    root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import backend.arch.eval.traffic_reads; "
                "assert 'backend.arch.eval.traffic' not in sys.modules"
            ),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_legacy_traffic_import_surface_remains_available() -> None:
    """The old traffic namespace keeps the read dependencies it exposed."""
    for name in (
        "_EdgeBranchRead",
        "_EdgePartRead",
        "ContextBranch",
        "ContextCoverage",
        "FusedNode",
        "SpecRefusal",
        "attention_kernel",
        "ceil_div",
        "gather_source",
        "score_matrix_owner",
    ):
        assert hasattr(traffic, name), name


def test_read_settlement_numeric_laws_are_preserved() -> None:
    """The moved settlement helpers retain their element and width laws."""
    assert traffic_reads._elements((2, 3)) == 6
    assert traffic_reads._elements(None) == 0
    assert traffic_reads._wider(2, 5) == 5


def test_identity_source_activation_reads_returns_three_tuple() -> None:
    from types import SimpleNamespace

    node = SimpleNamespace(op="parameter_vector")
    reads, seeds, edges = traffic_reads._activation_reads(
        node, 0, None, in_override=None, precision=None, program=None,
        edges=None, shapes={}, cached_uids=frozenset(), context_srcs={},
        cache_laws={}, whole_shapes={},
    )
    assert (reads, seeds, edges) == (0, {}, [])
    assert traffic_reads._wider(7, 3) == 7
    assert bool(traffic_reads._is_one(1))
    assert not bool(traffic_reads._is_one(2))
    assert bool(traffic_reads._repeats_nothing(0))
    assert bool(traffic_reads._repeats_nothing(1))
    assert not bool(traffic_reads._repeats_nothing(2))
    assert traffic_reads._inner_of((2, 3)) == 3
    assert traffic_reads._inner_of(()) is None

    promoted = traffic_reads._promoted(
        (None, traffic.Written(1, "BF16"), traffic.Written(4, "F32"))
    )
    assert promoted == traffic.Written(4, "F32")


def test_format_width_counts_partial_scale_groups() -> None:
    """A partial per-group scale row still writes one scale."""
    fmt = SimpleNamespace(
        name="F8",
        dtype="F32",
        scale_dtype="F32",
        scale_granularity="per-group",
        group=8,
    )

    # Four rows of one element each have one scale per row, not half a scale.
    width = traffic_reads._format_width(fmt, 4, 1)
    assert width == 8
