"""Explicit snapshots and restore contexts for process-global registries."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterator, Mapping

from .dims import LOCAL, LocalSymbolLayer, pending_overlay_entries
from .ops_base import OP_REGISTRY, _CANONICAL_DIMS
from .registry_projection import CONFIG_NAME_TO_OP
from .registry_lock import REGISTRY_LOCK


@dataclass(frozen=True)
class RegistrySnapshot:
    """An immutable point-in-time copy of the process-global registry state.

    The values are shallow, and that is now the whole contract: an
    `OpSpec` is immutable (frozen dataclass, nested maps read-only), so
    sharing it with the live registry is safe. Snapshot restore isolates
    mapping membership (adding and removing ops), while a declaration's
    fields cannot be mutated by anyone, live or through the snapshot.
    """

    ops: Mapping[str, object]
    config_names: Mapping[str, str]
    canonical_dims: Mapping[str, object]
    pending_dims: Mapping[str, Mapping[str, object]]
    local_dims: Mapping[int, LocalSymbolLayer]

    def install(self) -> None:
        """Replace process-global state with this explicit snapshot."""
        with REGISTRY_LOCK:
            OP_REGISTRY.clear()
            OP_REGISTRY.update(self.ops)
            CONFIG_NAME_TO_OP.clear()
            CONFIG_NAME_TO_OP.update(self.config_names)
            _CANONICAL_DIMS.clear()
            _CANONICAL_DIMS.update(self.canonical_dims)
            LOCAL.restore(self.local_dims)
            _install_pending_overlay(self.pending_dims)


@dataclass(frozen=True)
class RegistryConfiguration:
    """A computed environment configuration and its resulting snapshot."""

    names: tuple[str, ...]
    snapshot: RegistrySnapshot


def registry_snapshot() -> RegistrySnapshot:
    """Copy the op, config, canonical, pending, and local-dim registries."""
    with REGISTRY_LOCK:
        return RegistrySnapshot(
            ops=MappingProxyType(dict(OP_REGISTRY)),
            config_names=MappingProxyType(dict(CONFIG_NAME_TO_OP)),
            canonical_dims=MappingProxyType(dict(_CANONICAL_DIMS)),
            pending_dims=MappingProxyType(
                {name: MappingProxyType(dict(entry))
                 for name, entry in pending_overlay_entries().items()}),
            local_dims=LOCAL.layers_snapshot(),
        )


@contextmanager
def registry_context() -> Iterator[RegistrySnapshot]:
    """Run a body against global registries and restore the prior snapshot.

    The lock is held across the whole body, not merely snapshot and restore.
    While global readers still address `OP_REGISTRY` directly, releasing the
    lock mid-body would let another thread install a different experiment
    into the same mappings, including a spec-local dim layer.
    """
    with REGISTRY_LOCK:
        before = registry_snapshot()
        try:
            yield before
        finally:
            before.install()


def _install_pending_overlay(
        entries: Mapping[str, Mapping[str, object]]) -> None:
    """Restore the pending overlay under the registry lock."""
    from .dims import overlay_pending

    overlay_pending(dict(entries) if entries else None)
