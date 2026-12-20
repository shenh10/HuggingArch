"""Ownership, compatibility, and input contracts for cache context."""

from __future__ import annotations

import ast
import inspect
import subprocess
import sys
from pathlib import Path
from typing import get_protocol_members
from types import SimpleNamespace

from backend.arch.cache_formats import CacheFormat
from backend.arch.eval import cache as cache_module
from backend.arch.eval import cache_context
from backend.arch.eval.cache import (
    ContextBranch,
    ContextCoverage,
    ContextSpanGap,
    EdgePort,
    KVPartLineage,
    KVPartSpec,
    KVRowSchema,
    context_span_gaps,
    context_sources,
    covered_context_source,
    is_view,
    materialized,
    producer_fresh_rows,
)
from backend.arch.eval.cache_contracts import CachedTensor


MOVED_CONTRACTS = (
    ContextBranch,
    ContextCoverage,
    ContextSpanGap,
    EdgePort,
    KVPartLineage,
    KVPartSpec,
    KVRowSchema,
)
MOVED_FUNCTIONS = (
    context_sources,
    context_span_gaps,
    covered_context_source,
    is_view,
    materialized,
    producer_fresh_rows,
)


def test_cache_context_has_one_owner_module() -> None:
    """Context records and walks live outside cache derivation."""
    for contract in MOVED_CONTRACTS:
        assert cache_module.__dict__[contract.__name__] is contract
        assert Path(inspect.getsourcefile(contract)).name == ("cache_context.py")
    for function in MOVED_FUNCTIONS:
        assert cache_module.__dict__[function.__name__] is function
        assert Path(inspect.getsourcefile(function)).name == ("cache_context.py")

    cache_source = Path(inspect.getsourcefile(cache_module)).read_text()
    cache_tree = ast.parse(cache_source)
    moved_names = {contract.__name__ for contract in MOVED_CONTRACTS} | {
        function.__name__ for function in MOVED_FUNCTIONS
    }
    assert not any(
        node.name in moved_names
        for node in ast.walk(cache_tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    )
    assert "from .cache_context import (" in cache_source


def test_cache_context_is_importable_without_cache_derivation() -> None:
    """The context owner has no import-time dependency on `cache.py`."""
    root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import backend.arch.eval.cache_context; "
                "assert 'backend.arch.eval.cache' not in sys.modules"
            ),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_context_input_faces_stay_narrow() -> None:
    """The protocol members are the whole context owner input surface."""
    assert set(get_protocol_members(cache_context.ContextFacts)) == {
        "cached_node_uids",
        "context_edges",
        "resident",
        "workload_dim",
    }
    assert set(get_protocol_members(cache_context.ContextAnalysis)) == {
        "_cache_context_facts",
        "kv_lengths",
        "program",
        "resolved_precision",
        "shapes",
    }
    assert set(get_protocol_members(cache_context.ContextEdges)) == {
        "absorbed",
        "analysis",
        "covers",
        "port_read",
        "program",
        "source",
        "sources",
    }


def test_context_sources_consumes_the_published_facts_protocol() -> None:
    """A seed record can be built without loading the cache derivation."""
    tensor = CachedTensor(
        node=7,
        name="k",
        elements=4,
        format=CacheFormat.plain("float32"),
        inner=4,
        rows=1,
    )
    node = SimpleNamespace(
        uid=7,
        children=(),
        inputs_obj=(),
        display_path="block.k",
        declaration=None,
    )
    program = SimpleNamespace(nodes=lambda: (node,), by_uid=lambda _uid: node)
    analysis = SimpleNamespace(
        program=program,
        kv_lengths={7: SimpleNamespace(read=64)},
        resolved_precision=object(),
    )
    facts = SimpleNamespace(
        cached_node_uids=lambda _program: frozenset({7}),
        resident=lambda _analysis: {"7:k": (None, None, tensor)},
    )
    analysis._cache_context_facts = facts
    edges = SimpleNamespace(
        analysis=analysis,
        program=program,
        covers=lambda _node: True,
        sources=lambda _reader, _index: (),
        absorbed=lambda: (),
    )

    coverage = cache_context.context_sources(edges, frozenset({7}))

    assert set(coverage) == {7}
    found = coverage[7]
    assert found.rows == 64
    assert found.seeds == frozenset({7})
    assert not found.mixed
    part = found.branches[0].parts[0]
    assert part.spec.elements == 4
    assert part.spec.inner == 4
    assert part.spec.format == CacheFormat.plain("float32")
    assert part.seed == 7
    assert part.source is tensor


def test_context_records_preserve_part_aware_semantics() -> None:
    spec = KVPartSpec(elements=4, inner=4, rows=1)
    cached = KVPartLineage(
        part_index=0,
        spec=spec,
        producer=1,
        seed=1,
        law_node=7,
    )
    live = KVPartLineage(
        part_index=1,
        spec=KVPartSpec(elements=2, inner=2, rows=1),
        producer=2,
        law_node=7,
    )
    branch = ContextBranch(rows=4, parts=(cached, live))
    coverage = ContextCoverage((branch,), disjoint=False)

    assert coverage.mixed
    assert coverage.seeds == frozenset({1})
    assert coverage.rows == 4
    assert not branch.schema.compatible(
        KVRowSchema((KVPartSpec(elements=3, inner=3, rows=1),))
    )
