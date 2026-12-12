"""Engine and spec identity hashes — the one definition, except the
engine's code alone: the engine trees' own hash is produced where the trace
provider can read it too (`backend.code_trace.engine_hash`), and read from
here.

`engine_version()` is a semantic hash of the estimation engine's source and
all its data; `spec_fingerprint(resolved)` is a content hash of one resolved
spec. A cached result for one model is keyed on `result_version(resolved)`:
the engine's code, the data every model shares, and only the data that model
can read (`ModelFootprint`), so an edit to one model's components or to a
fusion plan another model cannot match leaves the other models' results
cached. Every result cache's key folds one of these in (the caches are
`backend.measure.cache`'s; the keys their callers') and the analysis replay memo of validate (`backend.inference.analysable`)
build their keys from here; `engine_version()` stays the stamp for what
spans every model (the gallery frontier request, `code_version`).
"""
from __future__ import annotations

from backend.arch.yaml_load import load_yaml
import hashlib
import json
import pathlib
import weakref
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any, ClassVar, Dict, FrozenSet, Optional, Tuple


from backend.arch.eval.program import Program
from backend.code_trace import engine_hash
from backend.arch.eval.transforms import (rebind_decode_variants,
                                          splice_sampled_head)
from backend.arch.loader import ResolvedSpec, strip_machine_paths
from backend.arch.ops import OP_REGISTRY
from backend.inference.framework_bindings import (FRAMEWORK_BINDINGS,
                                                  _FRAMEWORK_BINDINGS_DIR)
from backend.inference.fusion_plans import FUSION_SCHEMES
from backend.inference.materialize_cast import GRAFTED_OPS


# ---------------------------------------------------------------------------
# Versioning / keying — the single source of truth.
# ---------------------------------------------------------------------------




def _hash_data(h: Any, skipped: FrozenSet[str]) -> None:
    for p in engine_hash.engine_files((".yaml", ".yml", ".csv")):
        rel = p.relative_to(engine_hash.ROOT)
        if rel.parts[1] in skipped:
            continue
        h.update(rel.as_posix().encode())
        h.update(p.read_bytes())


def engine_code_version() -> str:
    """Semantic hash of the engine's code alone: the engine trees own it
    (`code_trace.engine_hash.engine_code_version`, where `GlobalHash` reads
    it too), this names it among the versions a key is built from."""
    return engine_hash.engine_code_version()


@lru_cache(maxsize=1)
def shared_data_version() -> str:
    """Hash of the engine data every model reads, or may read in a way its
    spec does not name: the dims / roles / cache-family / migration
    registries, the quant schemes (a request's dtype override can reach any
    of them) and the GPU table. Everything outside `ModelFootprint.DATA_DIRS`
    lands here, so a new data file is shared until shown otherwise."""
    h = hashlib.sha256()
    _hash_data(h, ModelFootprint.DATA_DIRS)
    return h.hexdigest()[:16]


@lru_cache(maxsize=1)
def engine_version() -> str:
    """Semantic hash of the estimation/rendering engine: normalized source of
    every ``.py`` under ``backend/inference`` and ``backend/arch`` (see
    ``normalized_py_source``) plus the raw bytes of the shared engine data
    files. Any result-affecting edit (a new cost term, a KV formula, a walk
    fix, a component/dims/binding data change) flips this, so every cached
    result keyed on it is transparently superseded — while comment,
    docstring and formatting edits no longer do. A *genuinely global*
    signal: engine changes affect every model. Computed once per process —
    the source can't change under a live server, and ``ha restart``
    re-imports and recomputes."""
    h = hashlib.sha256()
    engine_hash.hash_code(h)
    # Engine data (component library, dims/roles, quant schemes, fusion
    # plans, GPU table). Per-model specs (models/, snapshots/) invalidate one
    # model at a time via spec_fingerprint.
    _hash_data(h, frozenset({"models", "snapshots"}))
    return h.hexdigest()[:16]


def spec_fingerprint(resolved: Any) -> str:
    """Per-model spec identity: a content hash of a *resolved* spec — its own
    params + inlined components, config-independent. Identical specs collide (as
    they should); a refined or regenerated spec for one model flips only that
    model's fingerprint, so a new spec never busts another model's cache. Live:
    it reflects the loader's current state, so after an
    ``invalidate_default_loader()`` + re-match it moves on its own."""
    spec = resolved.spec if isinstance(resolved, ResolvedSpec) else resolved
    if spec is None:
        # A model with no spec has no spec fingerprint. Returning a sentinel
        # made "no spec" a cache key — and a transient failure upstream
        # (HF timeout) that left `resolved` None got persisted as an error
        # entry under it. The caller decides what to do without a key.
        raise ValueError("spec_fingerprint: no spec to fingerprint")
    # A spec that does not serialize is a bug in the schema, not a reason to
    # hash `repr(resolved)` (which carries an object address: a permanent miss).
    # `source_path` fields are absolute CHECKOUT paths — stripping them makes
    # the fingerprint reproducible across machines, which is the whole point
    # of the shared remote cache tier (CI warms, every deployment hits).
    blob = json.dumps(
        strip_machine_paths(spec.model_dump(mode="json")), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ModelFootprint:
    """The engine data one model's results read, beyond the code and the
    shared data: its spec, the decode twin its spec names, the fusion plans
    that can match its graph, and the binding entries for those plans.

    Each is enumerated from the resolved spec alone, and each inclusion is
    sound only because what is left out cannot reach the model:

    - the spec's `ArchSpec` carries every component it binds (the loader
      copies the transitive closure in) and their claims (`axioms`); the one
      component a run reads besides is a `decode_variant` twin, fetched from
      the library at decode (a sparse attention's at prefill too — the same
      twin, `phase_form`), so the decode-rebound spec is hashed too;
    - a plan fires only where every pattern node's op is a leaf of the
      program it is matched against (`eval.fusion`), and that program is the
      walked one — the spec or its twin, lowered, with the sampled head
      spliced — plus the collectives layout inserts, the activation casts
      `materialize_casts` grafts, and the fused ops a rewrite writes
      (`ops`). A plan with a node no op of `ops` satisfies cannot fire here,
      and neither can its binding entries.
    """

    resolved: Any

    #: The engine data directories whose files reach a result only through
    #: what this class hashes: specs and snapshots, the component library
    #: and its claims, fusion plans, framework bindings.
    DATA_DIRS: ClassVar[FrozenSet[str]] = frozenset({
        "models", "snapshots", "components", "claims", "fusion_plans",
        "framework_bindings"})

    @cached_property
    def specs(self) -> Tuple[Any, ...]:
        """The spec, and its decode form when it declares one."""
        twin = rebind_decode_variants(self.resolved)
        return (self.resolved,) if twin is None else (self.resolved, twin)

    @cached_property
    def walked_ops(self) -> FrozenSet[str]:
        """The leaf ops of every program this model's runs walk."""
        out = set()
        for spec in self.specs:
            for walked in (spec, splice_sampled_head(spec)):
                if walked is None:
                    continue
                program = Program.of(walked).lowered()
                out.update(node.op for node in program.nodes()
                           if node.op and not node.children)
        return frozenset(out)

    @cached_property
    def ops(self) -> FrozenSet[str]:
        """Every op a program this model is fused on can hold: the walked
        leaves, the collectives layout inserts, the activation casts and
        stored-transform ops a deployment can graft, and the fused ops a
        rewrite writes.

        `GRAFTED_OPS` rather than `OpSpec.never_authored`, which is a
        different question: this one asks what a deployment can ADD, and
        `hadamard_transform` is both addable here and writable in a spec.
        `never_authored` asks what an author may not write, which is what
        lets a layout law leave an op out."""
        return (self.walked_ops | frozenset(FUSION_SCHEMES)
                | frozenset(name for name, spec in OP_REGISTRY.items()
                           if spec.is_comm_op)
                | GRAFTED_OPS)

    def admits(self, scheme: Any) -> bool:
        """Whether every node of `scheme`'s pattern has an op in `ops`."""
        pattern = scheme.naive_pattern
        forms = ((pattern.parallel,) if pattern.parallel is not None
                 else tuple(pattern.nodes.values()))
        return all(({form.op} if form.op else set(form.op_choices))
                   & self.ops for form in forms)

    @cached_property
    def plans(self) -> Dict[str, Any]:
        """The fusion plans that can match this model, as loaded."""
        return {name: scheme.model_dump(mode="json")
                for name, scheme in sorted(FUSION_SCHEMES.items())
                if self.admits(scheme)}

    @cached_property
    def bindings(self) -> Dict[str, Any]:
        """Per framework, its audit tag and the entries this model can
        reach, in the order the binding tries them. An entry is reached when
        its plan can match, or when a walked leaf's op already is its fused
        op (a row is labelled fused by that name)."""
        out: Dict[str, Any] = {}
        for framework, binding in sorted(FRAMEWORK_BINDINGS.items()):
            entries = _binding_entries(framework)
            out[framework] = {
                "audited_at": [binding.audited_at.repo,
                               binding.audited_at.tag,
                               binding.audited_at.commit],
                "entries": [[op, entries[op]]
                            for op in binding.fused_ops()
                            if op in self.plans or op in self.walked_ops],
            }
        return out

    @cached_property
    def digest(self) -> str:
        blob = json.dumps({
            "specs": [spec_fingerprint(spec) for spec in self.specs],
            "plans": self.plans,
            "bindings": self.bindings,
        }, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


@lru_cache(maxsize=None)
def _binding_entries(framework: str) -> Dict[str, Any]:
    """One binding file's entries as parsed: comments do not move them.

    A list-valued op is the multi-implementation spelling and stays a list in
    the fingerprint (including its order). The common single mapping remains
    a mapping, so existing footprints do not move merely because the loader
    learned the list spelling.
    """
    path = pathlib.Path(_FRAMEWORK_BINDINGS_DIR) / f"{framework}.yaml"
    with path.open(encoding="utf-8") as f:
        return {
            op: (raw if isinstance(raw, list) and len(raw) > 1
                 else (raw[0] if isinstance(raw, list) and raw else raw))
            for op, raw in ((load_yaml(f) or {}).get("op_implementations")
                            or {}).items()
        }


_FOOTPRINTS_MAX = 4096


class _FootprintCache(dict):
    """Two-tier bounded cache for model footprint digests:

    - `self` (`Dict[str, str]`): content-keyed `inputs_digest -> digest`,
      computed from the fingerprints of a spec and its decode twin plus the
      config/dims payload digest.
    - `self.by_resolved`: loader-owned fast memo keyed on
      `(id(spec), id(loader), loader_revision, payload_digest)` with weakrefs
      to `(spec, loader)` so repeated `result_version(resolved)` calls skip
      decode-twin rebinding and Pydantic spec serialization.

    Calling `.clear()` resets both tiers together.
    """

    def __init__(self) -> None:
        super().__init__()
        self.by_resolved: Dict[
            Tuple[int, int, int, str],
            Tuple[str, weakref.ReferenceType[Any], weakref.ReferenceType[Any]],
        ] = {}

    def clear(self) -> None:
        super().clear()
        self.by_resolved.clear()

    def put_content(self, key: str, digest: str) -> None:
        if len(self) >= _FOOTPRINTS_MAX:
            super().clear()
        self[key] = digest

    def get_resolved(
        self, key: Tuple[int, int, int, str], spec: Any, loader: Any
    ) -> Optional[str]:
        entry = self.by_resolved.get(key)
        if entry is not None and entry[1]() is spec and entry[2]() is loader:
            return entry[0]
        return None

    def put_resolved(
        self, key: Tuple[int, int, int, str], digest: str, spec: Any, loader: Any
    ) -> None:
        if len(self.by_resolved) >= _FOOTPRINTS_MAX:
            self.by_resolved.clear()
        self.by_resolved[key] = (digest, weakref.ref(spec), weakref.ref(loader))


#: Bounded footprint memo (`_FootprintCache`). Calling `_FOOTPRINTS.clear()`
#: resets both the content tier and the loader-owned fast tier.
_FOOTPRINTS = _FootprintCache()


def _key_code() -> str:
    """The code half of a cache key: the engine's code hash."""
    return engine_code_version()


def result_version(resolved: Any) -> str:
    """The engine identity one model's cached result is keyed on: the code
    (`_key_code`), the shared data, and that model's own footprint
    (`ModelFootprint`)."""
    return hashlib.sha256("\x00".join((
        _key_code(), shared_data_version(),
        _footprint_digest(resolved))).encode()).hexdigest()[:16]


def cache_engine_version() -> str:
    """The engine identity an artifact path names, spanning every model."""
    return engine_version()


def data_version(resolved: Any) -> str:
    """`result_version` without the code: the shared data and the model's
    footprint. What a key names when the code half is answered elsewhere —
    a process-local memo, whose code cannot change under it, or an entry
    stored beside its trace and checked against the running engine when it
    is read (`backend.code_trace.provider`)."""
    return hashlib.sha256("\x00".join((
        shared_data_version(), _footprint_digest(resolved))).encode()
    ).hexdigest()[:16]


def _resolved_payload_digest(resolved: Any) -> str:
    """Content digest of the config and dim bindings one resolved spec carries."""
    return hashlib.sha256(json.dumps(
        [resolved.config, resolved.dim_values],
        sort_keys=True, default=str).encode()).hexdigest()


def _footprint_digest(resolved: Any) -> str:
    """`ModelFootprint(resolved).digest`, memoised by what it is a function
    of."""
    payload = _resolved_payload_digest(resolved)
    loader = (resolved.declared_by
              if isinstance(resolved, ResolvedSpec) and resolved.spec is not None
              else None)
    if loader is not None:
        rev = loader.current_revision()
        fast_key = (id(resolved.spec), id(loader), rev, payload)
        cached = _FOOTPRINTS.get_resolved(fast_key, resolved.spec, loader)
        if cached is not None:
            return cached
    footprint = ModelFootprint(resolved)
    if loader is not None:
        # Pair revision read and decode-variant binding under the loader's
        # mutation lock so an in-flight or rolled-back overlay cannot leak
        # transient state into the fast memo.
        rev_at_read, specs = loader.snapshot_read(lambda: footprint.specs)
    else:
        rev_at_read, specs = None, footprint.specs
    inputs = hashlib.sha256(json.dumps([
        [spec_fingerprint(spec) for spec in specs],
        payload,
    ], sort_keys=True).encode()).hexdigest()
    digest = _FOOTPRINTS.get(inputs)
    if digest is None:
        digest = footprint.digest
        _FOOTPRINTS.put_content(inputs, digest)
    if (loader is not None and rev_at_read is not None
            and loader.current_revision() == rev_at_read):
        fast_key = (id(resolved.spec), id(loader), rev_at_read, payload)
        _FOOTPRINTS.put_resolved(fast_key, digest, resolved.spec, loader)
    return digest
