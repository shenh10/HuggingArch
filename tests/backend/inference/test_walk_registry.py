"""The estimate and Kernel Bench planner read one walk-family registry."""
from __future__ import annotations

import inspect

import pytest

from backend.inference import walk_registry
from backend.measure.cache import deep_size_of


def test_capacity_and_plan_have_no_private_step_cells():
    """No entry point creates its own `StepCells` family."""
    from backend.inference import capacity
    from kernel_bench import plan

    for module, name in ((capacity, "_model_cells"), (plan, "_build_jobs_over_points")):
        source = inspect.getsource(getattr(module, name))
        assert "StepCells()" not in source, name
    assert "shared_walk_cells(" in inspect.getsource(capacity._model_cells)
    assert "shared_walk_cells(" in inspect.getsource(
        plan._build_jobs_over_points)


def test_a_walk_family_key_names_no_point_card_price_or_measurement():
    fields = tuple(walk_registry.WalkCellKey.__dataclass_fields__)
    assert fields == (
        "model_id", "version", "config", "parallel", "precision",
        "shipped_dtype",
    )


def test_walk_families_are_bound_by_their_own_bytes_not_the_shared_spec():
    """The budget measures a family's own state — everything it reaches
    minus everything its resolved spec reaches (shared by every family of
    the model) — because the plain rule charged the spec it merely
    references: 19MB against 1MB of own state, and a budget evicted on
    accounting, not on memory.

    Measured through the production tier, which is what the discount has to
    reach: asserted on `_family_size` alone, this passed while every family
    was charged the whole spec, because the hook was handed what the cache
    stores rather than the family put into it."""
    backend = walk_registry.WALK_CELLS._backend
    assert backend._max == walk_registry.WALK_CELLS_MAX_FAMILIES
    assert backend._max_bytes == walk_registry.WALK_CELLS_MEMORY_BYTES

    shared = {"rows": [{"law": "B * s"} for _ in range(4)]}
    own = {"cells": [1, 2, 3], "label": "family own state"}
    family = walk_registry.SharedWalkCells(
        resolved=shared, cells=own,
        key=walk_registry.WalkCellKey("m", "v", "{}", "parallel", "p"),
        cache_key="test-family")
    # A fake spec has no content fingerprint; the memo keys one (the real
    # entry's `data_version`), so the test states its own.
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(walk_registry, "data_version", lambda r: "test-spec")
    try:
        walk_registry.WALK_CELLS.put("test-family", family)
        charged = backend._sizes["test-family"]
    finally:
        monkeypatch.undo()
        walk_registry.WALK_CELLS.clear_local()
        walk_registry._SPEC_IDS.clear()
    assert charged < deep_size_of(family)   # the shared spec is not charged
    assert charged >= deep_size_of(own)


def test_the_held_specs_are_bounded():
    """The spec-id memo holds a whole spec per content version (~19MB) and
    the server installs no per-job hook, so its cap is the bound. Red if the
    eviction goes: a long-lived process would then hold every version it
    ever measured."""
    monkey = pytest.MonkeyPatch()
    monkey.setattr(walk_registry, "data_version", lambda r: r["version"])
    try:
        walk_registry._SPEC_IDS.clear()
        for index in range(walk_registry._SPEC_IDS_MAX + 3):
            walk_registry._family_size(walk_registry.SharedWalkCells(
                resolved={"version": str(index)},
                cells=walk_registry.StepCells(),
                key=walk_registry.WalkCellKey("m", "v", "{}", "p", "p"),
                cache_key="cache-key"))
        assert len(walk_registry._SPEC_IDS) == walk_registry._SPEC_IDS_MAX
        assert "0" not in walk_registry._SPEC_IDS      # the least recent went
        assert str(walk_registry._SPEC_IDS_MAX + 2) in walk_registry._SPEC_IDS
    finally:
        monkey.undo()
        walk_registry._SPEC_IDS.clear()


def test_a_reader_that_grows_a_walk_family_reaccounts_its_byte_budget():
    """A family that grew is charged what it grew to, by the time the tier
    decides what it holds.

    Measuring an object graph costs a fifth of the walk that built it, and
    the size answers one question: must something be evicted. So growth is
    remembered and measured at the next decision — the assertion is that the
    budget is enforced on the grown size, not that the walk happens where
    the growth did. Red if growth is never charged: the family then costs
    its empty size forever and the budget bounds nothing."""
    from backend.measure.cache import KeyedCache, MemoryBackend

    backend = MemoryBackend(max_bytes=1024 * 1024)
    cache = KeyedCache("test-walk-cells", backend, size_of=deep_size_of)
    monkey = pytest.MonkeyPatch()
    monkey.setattr(walk_registry, "WALK_CELLS", cache)
    try:
        shared = walk_registry.SharedWalkCells(
            resolved={}, cells=walk_registry.StepCells(),
            key=walk_registry.WalkCellKey("m", "v", "{}", "parallel", "p"),
            cache_key="cache-key")
        cache.put("cache-key", shared)
        empty = backend._bytes
        grown = deep_size_of(shared.reader("grown",
                                           lambda: bytearray(256 * 1024)))
        assert empty < grown
        assert cache.get("cache-key") is shared
        # The next decision charges it: 256KiB of a 1MiB budget, so it is
        # charged and kept, and a second family of its size would not fit
        # beside it.
        cache.put("other", walk_registry.SharedWalkCells(
            resolved={}, cells=walk_registry.StepCells(),
            key=walk_registry.WalkCellKey("m2", "v", "{}", "parallel", "p"),
            cache_key="other"))
        assert backend._bytes >= grown
        assert backend._sizes["cache-key"] == deep_size_of(shared)
    finally:
        monkey.undo()
