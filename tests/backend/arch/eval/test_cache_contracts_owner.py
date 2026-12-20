"""Ownership and compatibility contracts for public cache data classes."""
from __future__ import annotations

import ast
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

from backend.arch.cache_formats import CacheFormat
from backend.arch.eval import cache as cache_module
from backend.arch.eval import cache_contracts
from backend.arch.eval.cache import Cache, CacheGeometry, CachedTensor
from backend.arch.eval.values import CACHE_LEN


def test_cache_contracts_have_one_owner_module() -> None:
    """The published data contracts live outside cache derivation."""
    assert cache_module.Cache is cache_contracts.Cache
    assert cache_module.CacheGeometry is cache_contracts.CacheGeometry
    assert cache_module.CachedTensor is cache_contracts.CachedTensor
    for contract in (Cache, CacheGeometry, CachedTensor):
        assert Path(inspect.getsourcefile(contract)).name == (
            "cache_contracts.py")

    cache_source = Path(inspect.getsourcefile(cache_module)).read_text()
    cache_tree = ast.parse(cache_source)
    assert not any(
        node.name in {"Cache", "CacheGeometry", "CachedTensor"}
        for node in ast.walk(cache_tree)
        if isinstance(node, ast.ClassDef))
    assert "from .cache_contracts import (" in cache_source or (
        "from .cache_contracts import Cache, CacheGeometry, CachedTensor"
        in cache_source)


def test_cache_contracts_are_importable_without_derivation() -> None:
    """The contract owner must not depend on cache derivation."""
    root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        [sys.executable, "-c", (
            "import backend.arch.eval.cache_contracts; import sys; "
            "assert 'backend.arch.eval.cache' not in sys.modules"
        )],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_cache_geometry_rejects_non_positive_position_ownership() -> None:
    with pytest.raises(ValueError, match="position ownership degree"):
        CacheGeometry(shapes=object(), state_shapes=object(), positions_over=0)


def test_cached_tensor_contract_math_stays_self_contained() -> None:
    tensor = CachedTensor(
        node=7,
        name="k",
        elements=2,
        format=CacheFormat(dtype="float32"),
        inner=2,
        rows=1,
    )

    assert tensor.dtype == "float32"
    assert tensor.format_name == "FP32"
    assert tensor.element_bytes == 4.0
    assert tensor.position_bytes == 8.0
    assert tensor.positions(8) == CACHE_LEN.subs({"s_kv": 8})
    assert tensor.bytes_at(8) == 64.0
    assert tensor.is_growing


def test_cache_aggregates_tensors_and_merges_matching_groups() -> None:
    def tensor(name: str) -> CachedTensor:
        return CachedTensor(
            node=len(name),
            name=name,
            elements=2,
            format=CacheFormat(dtype="float32"),
            inner=2,
            rows=1,
        )

    cache = Cache(component=3, tensors=(tensor("k"), tensor("v")))

    assert cache.bytes_at(8) == 128.0
    assert cache.groups() == [(CACHE_LEN, 16.0, ["k", "v"])]
