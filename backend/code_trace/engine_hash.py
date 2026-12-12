"""The engine's global code hash: the one `GlobalHash` traces are.

Under `GlobalHash` a trace is one item, the hash of every engine `.py`
(`provider.ENGINE_ITEM`), so the provider must be able to answer what that
hash is in the code this process runs — a record read against the wrong
answer is a silent miss, and a whole warmed SOL pool reads as cold. The
answer is produced here, beside the provider that is its only shape, and
`backend.fingerprint` reads it (`engine_code_version`, `engine_version`:
the same chunks plus the engine's data files).

Reading the engine trees is not importing them: this module opens their
`.py` files and hashes their normalized source (`source.
normalized_py_source`), so it stays stdlib-only and below every package it
describes, which is what lets the provider ask for the hash instead of
waiting to be handed one.
"""
from __future__ import annotations

import hashlib
import pathlib
from functools import lru_cache
from typing import Any, Iterator, Tuple

from .source import normalized_py_source

#: `backend/`, under which the engine trees live.
ROOT = pathlib.Path(__file__).resolve().parents[1]

#: The engine trees, in the order their files are hashed: the one
#: declaration of them (`tests/backend/code_trace/test_provider.py` pins
#: `engine_files()`/`code_chunks()` against them, and
#: `tests/backend/test_fingerprint.py` copies them).
#:
#: Narrower than `provider.TRACED_TREES`, which adds `backend.measure` and
#: `backend.hf`: that names what a *verifying* trace may name, down to the
#: storage and loading code a result is read through, while the global hash
#: names what computes a result. An edit to `backend/measure` therefore
#: leaves this hash where it was — the semantics `engine_version` has had
#: since before traces, and what keeps a release's artifact paths stable
#: across a cache-plumbing edit.
TREES = ("inference", "arch")


def engine_files(suffixes: Tuple[str, ...]) -> Iterator[pathlib.Path]:
    """Every file of the engine trees with one of `suffixes`, in one order.

    A tree that is not there is refused rather than walked: `rglob` of a
    missing directory yields nothing, and a hash of nothing is an answer —
    `e3b0c44298fc1c14`, under which every warmed record reads as stale,
    which is the failure this module exists to remove. An engine with no
    source is never a state to carry on from."""
    for sub in TREES:
        tree = ROOT / sub
        if not tree.is_dir():
            raise ValueError(
                f"the engine tree {tree} is not there: the code hash every "
                "cached result is keyed on cannot be read")
        for p in sorted(tree.rglob("*")):
            if p.suffix in suffixes and p.is_file():
                yield p


@lru_cache(maxsize=1)
def code_chunks() -> Tuple[bytes, ...]:
    """What the engine's code hash is of, in order: each engine `.py`'s path
    and its normalized source. Normalizing parses every file (seconds), and
    both `engine_code_version` and `fingerprint.engine_version` hash it:
    read once per process, like the versions themselves."""
    chunks = []
    for p in engine_files((".py",)):
        chunks.append(p.relative_to(ROOT).as_posix().encode())
        raw = p.read_bytes()
        try:
            chunks.append(normalized_py_source(raw.decode("utf-8")).encode())
        except UnicodeDecodeError:
            # A non-UTF-8 engine file (encoding cookie) still hashes
            # distinctly — semantics we cannot parse we take verbatim.
            chunks.append(b"\x00raw-bytes\x00" + raw)
    if not chunks:
        raise ValueError(
            f"no engine source under {ROOT} / {TREES}: the code hash every "
            "cached result is keyed on cannot be read")
    return tuple(chunks)


def hash_code(h: Any) -> None:
    """Fold the engine's code into `h` (a `hashlib` hash)."""
    for chunk in code_chunks():
        h.update(chunk)


@lru_cache(maxsize=1)
def engine_code_version() -> str:
    """Semantic hash of the engine's code alone: the normalized source of
    every `.py` under `backend/inference` and `backend/arch`. Global by
    nature — code is shared, and which functions one model's run reaches is
    not something a key can enumerate.

    A test that wants this answered over a copy of the engine points `ROOT`
    at the copy and clears the two caches here (`tests/backend/
    test_fingerprint.py`); patching this function is followed by nobody —
    `GlobalHash` holds it, not a lambda over it."""
    h = hashlib.sha256()
    hash_code(h)
    return h.hexdigest()[:16]
