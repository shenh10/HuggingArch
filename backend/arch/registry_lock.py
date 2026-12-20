"""The one lock for process-global architecture registry mutation.

The op table, config-name map, canonical symbol table, and pending dim
overlay are still read through module-level names. Until those readers take
snapshots explicitly, every mutation and every snapshot/restore boundary
must serialize on this lock. Keeping the lock in a dependency-free module
lets `ops_base`, `dims`, and `ops_registry` share it without an import cycle.
"""
from __future__ import annotations

import threading


REGISTRY_LOCK = threading.RLock()
