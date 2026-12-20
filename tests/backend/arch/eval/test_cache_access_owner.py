"""Ownership, compatibility, and input contracts for cache access views."""

from __future__ import annotations

import ast
import inspect
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import get_protocol_members

from backend.arch.cache_formats import CacheFormat
from backend.arch.eval import cache as cache_module
from backend.arch.eval import cache_access
from backend.arch.eval.cache import (
    CacheRef,
    KVAccess,
    borrowed_by_call,
    borrowed_reads,
    kv_access,
    live_covered,
    live_covered_by_call,
    owned_by_call,
    owned_in_subtree,
    resident,
)
from backend.arch.eval.cache_contracts import Cache, CachedTensor


MOVED_CONTRACTS = (CacheRef, KVAccess)
MOVED_FUNCTIONS = (
    resident,
    kv_access,
    borrowed_reads,
    borrowed_by_call,
    owned_in_subtree,
    owned_by_call,
    live_covered,
    live_covered_by_call,
)


def test_cache_access_has_one_owner_module() -> None:
    """Access records and read views live outside cache derivation."""
    for contract in MOVED_CONTRACTS:
        assert cache_module.__dict__[contract.__name__] is contract
        assert Path(inspect.getsourcefile(contract)).name == "cache_access.py"
    for function in MOVED_FUNCTIONS:
        assert cache_module.__dict__[function.__name__] is function
        assert Path(inspect.getsourcefile(function)).name == "cache_access.py"

    cache_source = Path(inspect.getsourcefile(cache_module)).read_text()
    cache_tree = ast.parse(cache_source)
    moved_names = {contract.__name__ for contract in MOVED_CONTRACTS} | {
        function.__name__ for function in MOVED_FUNCTIONS
    }
    assert not any(
        node.name in moved_names
        for node in cache_tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    )
    assert "from .cache_access import (" in cache_source


def test_cache_access_is_importable_without_cache_derivation() -> None:
    """The access owner has no import-time dependency on `cache.py`."""
    root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import backend.arch.eval.cache_access; "
                "assert 'backend.arch.eval.cache' not in sys.modules"
            ),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_cache_access_input_faces_stay_narrow() -> None:
    """The protocol members are the access owner's explicit input surface."""
    assert set(get_protocol_members(cache_access.AccessFacts)) == {
        "context_edges",
        "holders",
    }
    assert set(get_protocol_members(cache_access.AccessAnalysis)) == {
        "_cache_access_facts",
        "_cache_context_facts",
        "cache_positions",
        "kv_lengths",
        "program",
        "resolved_precision",
        "shapes",
    }


def test_resident_consumes_the_published_facts_protocol() -> None:
    """Only persisting component tensors become resident records."""
    tensor = CachedTensor(
        node=7,
        name="k",
        elements=4,
        format=CacheFormat.plain("float32"),
        inner=4,
        rows=1,
    )
    dropped = CachedTensor(
        node=9,
        name="encoder_k",
        elements=4,
        format=CacheFormat.plain("float32"),
        inner=4,
        rows=1,
    )
    persisting = Cache(component=7, tensors=(tensor,), persists=True)
    transient = Cache(component=9, tensors=(dropped,), persists=False)
    analysis = SimpleNamespace(
        _cache_access_facts=SimpleNamespace(
            holders=lambda _analysis, _geometry=None: (
                (SimpleNamespace(uid=7), persisting),
                (SimpleNamespace(uid=9), transient),
            )
        )
    )

    found = cache_access.resident(analysis)

    assert set(found) == {CacheRef(7, "k")}
    assert found[CacheRef(7, "k")][2] is tensor


def test_borrowed_and_owned_views_partition_resident_lineage() -> None:
    """The access views answer external versus subtree-owned lineage."""
    owned_tensor = CachedTensor(
        node=8,
        name="owned",
        elements=4,
        format=CacheFormat.plain("float32"),
        inner=4,
        rows=1,
    )
    external_tensor = CachedTensor(
        node=99,
        name="external",
        elements=4,
        format=CacheFormat.plain("float32"),
        inner=4,
        rows=1,
    )
    leaf = SimpleNamespace(uid=11, children=(), inputs_obj=())
    call = SimpleNamespace(uid=7, children=(leaf,))
    owned_ref = CacheRef(7, "owned")
    external_ref = CacheRef(90, "external")
    held = {
        owned_ref: (SimpleNamespace(uid=7), Cache(7), owned_tensor),
        external_ref: (SimpleNamespace(uid=90), Cache(90), external_tensor),
    }
    access = KVAccess(reads=frozenset((external_ref, owned_ref)))
    layer = SimpleNamespace(values={11: access})
    analysis = SimpleNamespace()

    borrowed = cache_access.borrowed_reads(analysis, call, access=layer, held=held)
    owned = cache_access.owned_in_subtree(analysis, call, held=held)

    assert borrowed == {external_ref: external_tensor}
    assert owned == {owned_ref: owned_tensor}
    assert set(borrowed).isdisjoint(owned)


def test_kv_access_union_combines_fused_member_access() -> None:
    first = KVAccess(
        writes=frozenset((CacheRef(1, "k"),)),
        key_slots=frozenset(("kv",)),
        publishes=True,
    )
    second = KVAccess(reads=frozenset((CacheRef(1, "k"),)))

    union = KVAccess.union((first, second))

    assert union == KVAccess(
        writes=frozenset((CacheRef(1, "k"),)),
        reads=frozenset((CacheRef(1, "k"),)),
        key_slots=frozenset(("kv",)),
        publishes=True,
    )
