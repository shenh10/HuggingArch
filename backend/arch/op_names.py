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
set. So every set states a `Rule` — in terms the OPS THEMSELVES declare — and
`verify_all()` runs it in whichever directions the rule states.

A rule may bind in one direction only. `must_name` is the lower bound (every
op satisfying it has to be in the set), which is what a dispatch table of
hand-written rules can honestly say: a `view_split` whose templates state no
output axis MUST have a hand-written DimMap, while an op that has one is not
thereby wrong. `only_names` is the upper bound (every name in the set has to
satisfy it), which is what an override table can say: a row whose value the
declarations already generate is a patch.

What a set may NOT do is state nothing. The predecessor of this module let it:
`absence_is_declared(reason)` took a sentence, `verify_all` skipped the set,
and a sentence nothing evaluates cannot be wrong. The one that was wrong —
`_CALL_SITE_DIMS`'s "an op not named here puts no requirement on a call site's
`dims:`" — stayed wrong for as long as it was only a sentence, while
`view_split`'s DimMap read those very `dims:` and a stray `out:` there became
the name of its outer axis. So a rule with neither bound is refused at
registration, and a `must_name` that selects no registered op is reported: a
claim about nothing is the same escape hatch wearing a predicate.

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
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

#: A rule over the registry: `(name, spec) -> bool`.
Covers = Callable[[str, Any], bool]


@dataclasses.dataclass(frozen=True)
class Rule:
    """What a set of op names claims about the registry.

    `why` is the sentence a reviewer reads. `must_name` and `only_names` are
    the two directions it can be contradicted in; a rule states at least one.
    """
    why: str
    must_name: Optional[Covers] = None
    only_names: Optional[Covers] = None


@dataclasses.dataclass(frozen=True)
class Declared:
    """One registered set of op names, with the rule that generates it."""
    module: str
    label: str
    names: FrozenSet[str]
    rule: Rule

    @property
    def where(self) -> str:
        return f"{self.module}.{self.label}"


#: Every set declared through `op_names` / `op_keyed`, in import order.
_DECLARED: List[Declared] = []


def membership_is(why: str, rule: Covers) -> Rule:
    """The set IS the ops `rule` selects — both bounds, the strongest form.

    Use when the law's coverage is a declared property of the ops: the ops
    with a layout handler are the ops the walk can place
    (`not engine_grafted`), the ops `AXIS_USE` must tag are the ops that
    declare a coupled axis and hand the HOW to nobody else.
    """
    return Rule(why, must_name=rule, only_names=rule)


def must_cover(why: str, rule: Covers) -> Rule:
    """Every op `rule` selects has to be named; a name it does not select is
    not thereby wrong.

    The lower bound is what a table of HAND-WRITTEN rules can honestly state.
    `_EXPLICIT_DM` is the case: an op whose operand templates state no output
    axis cannot have its DimMap derived, so it must have a hand-written one —
    while an op whose templates do state it may still have a hand map,
    because the templates can be right about the axes and wrong about where
    they come from.
    """
    return Rule(why, must_name=rule)


def may_only_cover(why: str, rule: Covers) -> Rule:
    """Every name in the set has to satisfy `rule`; an op it selects that the
    set omits is not thereby wrong.

    The upper bound is what an OVERRIDE table over a declared fallback can
    state: the renderer's `STYLE_BY_OP` may hold the words no declaration
    generates, and a row that restates one (five rows said `view` for five
    ops that declare `is_view_op`, while eleven other view ops got no row at
    all) is a patch the fallback should be making.
    """
    return Rule(why, only_names=rule)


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


def _register(names: FrozenSet[str], rule: Rule, depth: int) -> None:
    if not isinstance(rule, Rule):
        raise TypeError(
            "a set of op names states a Rule — `membership_is(why, rule)`, "
            "`must_cover(why, rule)` or `may_only_cover(why, rule)`, each "
            "rule being `(name, spec) -> bool` over the registry")
    if rule.must_name is None and rule.only_names is None:
        raise TypeError(
            "a Rule binds in at least one direction: `must_name` so an op "
            "the law misses can go red, `only_names` so a row the "
            "declarations already generate can. A rule that binds in "
            "neither is a sentence nothing evaluates")
    if not rule.why or not rule.why.strip():
        raise ValueError("a Rule carries the sentence a reviewer reads")
    module, label = _caller(depth + 1)
    _DECLARED.append(Declared(module, label, names, rule))


def op_names(*names: str, covers: Rule) -> FrozenSet[str]:
    """A set of op names, with the rule its membership comes from.

    Use for any constant whose members are matched against `node.op` — the
    caller gets a plain `frozenset` and `verify_all` gets the rule to check
    it against.
    """
    declared = frozenset(names)
    _register(declared, covers, depth=2)
    return declared


def op_keyed(table: Dict[str, object], *, covers: Rule) -> Dict[str, object]:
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
    set agrees with the registry in the directions its rule binds.

    Four disagreements, all of them the same fact read differently — the set
    and the rule that is supposed to generate it:

      * a name that is not an op at all (dead name);
      * an op the set's `must_name` rule selects and the set does not name
        (the op is silently outside the law);
      * a name the set holds that its `only_names` rule does not select (the
        rule has drifted from the set, so neither states the membership);
      * a `must_name` rule that selects no registered op — it can never
        contradict the set, which is the escape hatch this module's
        predecessor had in prose form.
    """
    from backend.arch.ops import OP_REGISTRY

    known = universe()
    bad: Dict[str, List[str]] = {}
    for entry in _DECLARED:
        out: List[str] = [f"{name!r} is not a registered op or component"
                          for name in sorted(entry.names - known)]
        rule = entry.rule
        if rule.must_name is not None:
            covered = frozenset(
                name for name, spec in OP_REGISTRY.items()
                if rule.must_name(name, spec))
            if not covered:
                out.append(
                    "this set's `must_name` rule selects no registered op, "
                    "so nothing it claims can be contradicted — state the "
                    "rule the law really has")
            out.extend(
                f"{name!r} is an op this set's own rule covers, and the set "
                f"does not name it — the op is outside this law and nothing "
                f"but this check says so"
                for name in sorted(covered - entry.names))
        if rule.only_names is not None:
            allowed = frozenset(
                name for name, spec in OP_REGISTRY.items()
                if rule.only_names(name, spec))
            out.extend(
                f"{name!r} is named here but this set's rule does not cover "
                f"it — the rule and the set disagree, so neither states the "
                f"membership"
                for name in sorted(entry.names & frozenset(OP_REGISTRY)
                                   - allowed))
        if out:
            bad.setdefault(entry.where, []).extend(out)
    return bad


def inventory() -> List[Tuple[str, int, str, str]]:
    """`(where, size, bounds, why)` for every declared set — what a reviewer
    reads to see which laws key themselves by op name, in which directions
    each one can be contradicted, and on what claim."""
    return [
        (entry.where, len(entry.names),
         "+".join(filter(None, (
             "must_name" if entry.rule.must_name is not None else "",
             "only_names" if entry.rule.only_names is not None else ""))),
         entry.rule.why)
        for entry in _DECLARED
    ]
