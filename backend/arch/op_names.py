"""Sets of op names, and the declaration each one's membership comes from.

A module-level `frozenset` of op names is a branch condition written as data,
and it fails in two ways data cannot report.

A name NOBODY REGISTERED matches nothing, forever, while reading exactly like
a live rule. Four sets were in that state — `_ACT_OPS` naming three
activations that do not exist, `_STORAGE_WALKTHROUGH_OPS` two view ops,
`_RANK_STRICT` a `matmul`, `_TENSOR_MATH_OPS` an `activation`.

A registered op the set OMITS is the same failure read backwards, and it is
the worse of the two: the op is silently outside the law, and whoever
registered it had no way to know the law existed. `head_repeat` is declared in
four of the five tables that key a layout law by op name; nothing said which
one it was missing from.

The second failure needs something the first does not: a SECOND ROUTE to the
set. So `covers` is required — the rule, in terms the OPS THEMSELVES declare,
that generates this membership. `verify_all()` then runs it both ways: a name
that is not an op, and an op the rule covers that the set omits.

Where absence is not a gap but a declared default — a key not in
`HOMOMORPHISM_REGISTRY` has no passthrough law and its Partials finalize
first, which is correct for every op that will ever exist — say so with
`absence_is_declared(...)`. It is a positive claim about the consumer, not an
exemption for an op, and the sentence is what a reviewer reads.

Verification is deferred rather than done at construction because the universe
is not fully known at import time: primitives come from `ops.OP_REGISTRY`,
compound names come from the component YAML, and the loader that reads them
imports several of the modules declaring these sets.
"""
from __future__ import annotations

from backend.arch.yaml_load import load_yaml
from backend.code_trace.memo import memoize
import dataclasses
import inspect
import linecache
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Tuple

#: A rule over the registry: `(name, spec) -> bool`.
Covers = Callable[[str, Any], bool]


@dataclasses.dataclass(frozen=True)
class Declared:
    """One registered set of op names, with the rule that generates it."""
    module: str
    label: str
    names: FrozenSet[str]
    covers: Covers

    @property
    def where(self) -> str:
        return f"{self.module}.{self.label}"


#: Every set declared through `op_names` / `op_keyed`, in import order.
_DECLARED: List[Declared] = []


def absence_is_declared(reason: str) -> Covers:
    """A `covers` rule for a table whose ABSENCE is a declared default.

    The set is then checked for dead names only, because there is nothing to
    be missing from it: `reason` is the claim that an op this table does not
    name gets a correct answer anyway, and names what that answer is. Use it
    when the consumer's fallback is the whole story — a style class that
    falls back to the node's role, a label that falls back to the op name, a
    rank rule whose absence reports None rather than a guess.

    Do NOT use it to park an op the law should handle: that is the failure
    this module exists to report, and the fix is to name the op or to make
    the rule derive it.
    """
    if not reason or not reason.strip():
        raise ValueError(
            "absence_is_declared needs the sentence that says what an op "
            "this table does not name gets instead")

    def covers(name: str, spec: Any) -> bool:
        return False

    covers.absence_reason = reason  # type: ignore[attr-defined]
    return covers


def _caller(depth: int = 2) -> Tuple[str, str]:
    """`(module, label)` of the assignment this was called from.

    The label is read off the caller's own source line so a complaint names
    the constant a reader greps for, rather than only its module.
    """
    frame = inspect.currentframe()
    for _ in range(depth):
        frame = frame.f_back if frame is not None else None
    if frame is None:
        return "?", "?"
    module = frame.f_globals.get("__name__", "?")
    line = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
    label = line.split("=")[0].strip().split(":")[0].strip() if "=" in line else ""
    return module, (label or "<unnamed>")


def _register(names: FrozenSet[str], covers: Covers, depth: int) -> None:
    if not callable(covers):
        raise TypeError(
            "covers must be a rule over the registry — `(name, spec) -> "
            "bool` — or `absence_is_declared(reason)`")
    module, label = _caller(depth + 1)
    _DECLARED.append(Declared(module, label, names, covers))


def op_names(*names: str, covers: Covers) -> FrozenSet[str]:
    """A set of op names, with the rule its membership comes from.

    Use for any constant whose members are matched against `node.op` — the
    caller gets a plain `frozenset` and `verify_all` gets both directions to
    check.
    """
    declared = frozenset(names)
    _register(declared, covers, depth=2)
    return declared


def op_keyed(table: Dict[str, object], *, covers: Covers) -> Dict[str, object]:
    """A dispatch table KEYED by op name, registered for the same check.

    Same two failures as a set — a key nobody registered dispatches for
    nothing, an op nobody keyed is dispatched by nothing — and the same fix,
    without asking the caller to restate its keys.
    """
    _register(frozenset(table), covers, depth=2)
    return table


def _component_graphs() -> Dict[str, Dict]:
    """`{component name: its graph}`, read off the library on disk.

    A component's name is its FILE STEM — `spec_parsing._RETIRED_IDENTITY_KEYS` says
    so, and retired the `name:` line that used to repeat it. Both readers below
    scan for the same thing, so they ask here rather than each carrying its own
    idea of what a component file looks like.
    """
    import yaml

    graphs: Dict[str, Dict] = {}
    for path in (Path(__file__).resolve().parent / "components").rglob("*.yaml"):
        try:
            doc = load_yaml(path.read_text()) or {}
        except yaml.YAMLError as e:
            # A malformed component would silently vanish from universe(),
            # making any spec that uses it look like an unknown op. Fail
            # loudly, naming the file. (tests/meta/test_component_yaml_parses
            # gates this at the source, so it can't fire on shipped data.)
            raise ValueError(
                f"component library YAML {path} is malformed: {e}"
            ) from e
        graph = doc.get("graph") if isinstance(doc, dict) else None
        if isinstance(graph, dict) and graph:
            graphs[path.stem] = graph
    return graphs


def universe() -> FrozenSet[str]:
    """Every name a spec node's `op` may legally hold: registered primitives
    plus every compound the component library declares."""
    from backend.arch.ops import OP_REGISTRY

    return frozenset(set(OP_REGISTRY) | set(_component_graphs()))


@memoize(maxsize=1)
def view_only_components() -> FrozenSet[str]:
    """Components whose every node is a view op, so bytes pass through them.

    Derived, and it has to be: the hand-kept set this replaced held
    `head_split` and `head_broadcast` and not `head_merge`, which is
    `transpose` + `view_merge` — two view ops, the same shape of thing as its
    two siblings, and the only one of the three that a storage walk stopped
    at. Nothing distinguished them but which names someone had typed.

    Cached, because it reads the component library off disk.
    """
    from backend.arch.ops import OP_REGISTRY

    found = set()
    for name, graph in _component_graphs().items():
        ops = [n.get("op") for n in graph.values() if isinstance(n, dict)]
        if ops and all(o in OP_REGISTRY and OP_REGISTRY[o].is_view_op
                       for o in ops):
            found.add(name)
    return frozenset(found)


def is_view_name(op: str) -> bool:
    """True if `op` re-indexes rather than rewrites.

    A primitive answers from `OpSpec.is_view_op`. A component answers if
    every node inside it is a view (`view_only_components`). One function
    so a compute-graph absorb and a traffic walk cannot disagree on the
    same name.
    """
    from backend.arch.ops import OP_REGISTRY

    spec = OP_REGISTRY.get(op)
    if spec is not None:
        return bool(spec.is_view_op)
    return op in view_only_components()


def is_join_name(op: str) -> bool:
    """True if `op` lays several tensors end to end along one axis.

    The property a caller wants from this is that the op READS EVERY BRANCH
    and makes nothing new — so whatever is true of all its inputs is true of
    its output. Which axis they are joined on does not enter into it:
    `concat` packs features, `kv_stream_concat` unions cache positions, and
    both hand a reader all of what they were handed.

    Asked of the registry rather than matched against a name, because a
    literal `op == "concat"` is a rule that silently narrows every time a
    second join is registered, and the way it narrows is invisible: an
    attention reading two cache streams through one union reads, as far as
    such a rule can tell, no cache at all.
    """
    from backend.arch.ops import OP_REGISTRY, ShapeKind

    spec = OP_REGISTRY.get(op)
    return spec is not None and spec.shape_kind is ShapeKind.AXIS_CONCAT


def verify_all() -> Dict[str, List[str]]:
    """`{where: [one sentence per disagreement]}`, empty when every declared
    set agrees with the registry in both directions.

    Three disagreements, all of them the same fact read differently — the set
    and the rule that is supposed to generate it:

      * a name that is not an op at all (dead name);
      * an op the set's own rule covers and the set does not name (the op is
        silently outside the law);
      * a name the set holds that its rule does not cover (the rule has
        drifted from the set, so neither can be trusted).
    """
    from backend.arch.ops import OP_REGISTRY

    known = universe()
    bad: Dict[str, List[str]] = {}
    for entry in _DECLARED:
        out: List[str] = [f"{name!r} is not a registered op or component"
                          for name in sorted(entry.names - known)]
        if hasattr(entry.covers, "absence_reason"):
            # A table that declared what its absence means has no second
            # route to compare against, by its own claim: there is nothing
            # for an op to be missing from. Dead names are still checked.
            if out:
                bad.setdefault(entry.where, []).extend(out)
            continue
        covered = frozenset(
            name for name, spec in OP_REGISTRY.items()
            if entry.covers(name, spec))
        out.extend(
            f"{name!r} is an op this set's own rule covers, and the set does "
            f"not name it — the op is outside this law and nothing but this "
            f"check says so"
            for name in sorted(covered - entry.names))
        out.extend(
            f"{name!r} is named here but this set's rule does not cover it — "
            f"the rule and the set disagree, so neither states the membership"
            for name in sorted(entry.names & frozenset(OP_REGISTRY) - covered))
        if out:
            bad.setdefault(entry.where, []).extend(out)
    return bad


def inventory() -> List[Tuple[str, int, str]]:
    """`(where, size, rule)` for every declared set — what a reviewer reads
    to see which laws key themselves by op name and how each one's
    membership is generated."""
    return [
        (entry.where, len(entry.names),
         getattr(entry.covers, "absence_reason", None)
         or getattr(entry.covers, "rule_text", "<derived>"))
        for entry in _DECLARED
    ]
