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
hand-written positional laws can honestly say: an op whose DimMap merges two
axes (`view_merge`, `spatial_merge`) MUST be in `GEOMETRY_POSITIONS`, while an
op that couples by position for another reason (`scatter_rows_*`) is not
thereby wrong. `only_names` is the upper bound (every name in the set has to
satisfy it), which is what an override table can say: a row whose value the
declarations already generate is a patch.

What a set may NOT do is state nothing. The predecessor of this module let it:
`absence_is_declared(reason)` took a sentence, `verify_all` skipped the set,
and a sentence nothing evaluates cannot be wrong. The one that was wrong —
`_CALL_SITE_DIMS`'s "an op not named here puts no requirement on a call site's
`dims:`" — stayed wrong for as long as it was only a sentence, while
`view_split`'s DimMap read those very `dims:` and a stray `out:` there became
the name of its outer axis. So a `Rule` is ONE predicate plus a direction
(`Bound`), which leaves no way to write a rule that binds nowhere — not a
refusal at registration but an unrepresentable state — and a `must_name`
that selects no registered op is reported: a claim about nothing is the same
escape hatch wearing a predicate.

One thing the check cannot do is judge a set whose MEMBERS the rule already
generated: `_TENSOR_MATH_OPS` is spelled as a comprehension over the very
predicate it is checked against, so it agrees by construction and the check
is only asserting that a comprehension ran. That is the right form — nothing
to drift — but it is not evidence, so `inventory()` marks those sets
`derived` by reading the registration's own source, and a reviewer counting
checked sets does not count them as checks.

Verification is deferred rather than done at construction because the universe
is not fully known at import time: primitives come from `ops.OP_REGISTRY`,
compound names come from the component YAML, and the loader that reads them
imports several of the modules declaring these sets.
"""
from __future__ import annotations

from backend.arch.yaml_load import load_yaml
from backend.code_trace.memo import memoize
import ast
import dataclasses
import enum
import inspect
import linecache
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

#: A rule over the registry: `(name, spec) -> bool`.
Covers = Callable[[str, Any], bool]


class Bound(enum.Enum):
    """Which way a rule can be contradicted — one predicate, three readings.

    `EXACTLY` both ways; `AT_LEAST` only "an op the rule covers is missing";
    `AT_MOST` only "a name the rule does not cover is here".
    """
    EXACTLY = "must_name+only_names"
    AT_LEAST = "must_name"
    AT_MOST = "only_names"


@dataclasses.dataclass(frozen=True)
class Rule:
    """What a set of op names claims about the registry.

    `why` is the sentence a reviewer reads, `covers` the predicate over the
    registry, `bound` which direction(s) it is checked in. ONE predicate and
    one direction, rather than two optional predicate slots, so that "a rule
    binding in no direction" — the escape hatch this module exists to
    remove — cannot be written down: both fields are required, and the
    direction is an enum with no empty member.
    """
    why: str
    covers: Covers
    bound: Bound

    @property
    def must_name(self) -> Optional[Covers]:
        """The lower bound, or None if this rule does not claim one."""
        return (self.covers if self.bound in (Bound.EXACTLY, Bound.AT_LEAST)
                else None)

    @property
    def only_names(self) -> Optional[Covers]:
        """The upper bound, or None if this rule does not claim one."""
        return (self.covers if self.bound in (Bound.EXACTLY, Bound.AT_MOST)
                else None)


@dataclasses.dataclass(frozen=True)
class Declared:
    """One registered set of op names, with the rule that generates it."""
    module: str
    label: str
    names: FrozenSet[str]
    rule: Rule
    #: The file and line the registration was written at, kept so
    #: `inventory()` can read HOW the names were spelled.
    source: Tuple[str, int]

    @property
    def where(self) -> str:
        return f"{self.module}.{self.label}"

    @property
    def derived(self) -> bool:
        """Whether the registration COMPUTES its names rather than typing
        them, so the rule generated them and cannot contradict them.

        Read off the source rather than declared, because a flag saying "I
        am derived" is one more thing to keep true.
        """
        return _names_are_computed(*self.source)


#: Every set declared through `op_names` / `op_keyed`, in import order.
_DECLARED: List[Declared] = []


def membership_is(why: str, rule: Covers) -> Rule:
    """The set IS the ops `rule` selects — both bounds, the strongest form.

    Use when the law's coverage is a declared property of the ops: the ops
    with a layout handler are the ops the walk can place
    (`not never_authored`), the ops `AXIS_USE` must tag are the ops that
    declare a coupled axis and hand the HOW to nobody else.
    """
    return Rule(why, rule, Bound.EXACTLY)


def must_cover(why: str, rule: Covers) -> Rule:
    """Every op `rule` selects has to be named; a name it does not select is
    not thereby wrong.

    The lower bound is what a table of HAND-WRITTEN positional laws can
    honestly state. `GEOMETRY_POSITIONS` is the case: an op whose DimMap
    merges axes regroups them by position and MUST be named there, while a
    row scatter that couples by position without merging may sit alongside it.
    """
    return Rule(why, rule, Bound.AT_LEAST)


def may_only_cover(why: str, rule: Covers) -> Rule:
    """Every name in the set has to satisfy `rule`; an op it selects that the
    set omits is not thereby wrong.

    The upper bound is what an OVERRIDE table over a declared fallback can
    state: the renderer's `STYLE_BY_OP` may hold the words no declaration
    generates, and a row that restates one (five rows said `view` for five
    ops that declare `is_view_op`, while eleven other view ops got no row at
    all) is a patch the fallback should be making.
    """
    return Rule(why, rule, Bound.AT_MOST)


def _caller(depth: int = 2) -> Tuple[str, str, Tuple[str, int]]:
    """`(module, label, (file, line))` of the assignment this was called
    from.

    The label is read off the caller's own source line so a complaint names
    the constant a reader greps for, rather than only its module; the file
    and line let `Declared.derived` read how the names were spelled.
    """
    frame = inspect.currentframe()
    for _ in range(depth):
        frame = frame.f_back if frame is not None else None
    if frame is None:
        return "?", "?", ("?", 0)
    module = frame.f_globals.get("__name__", "?")
    path, lineno = frame.f_code.co_filename, frame.f_lineno
    line = linecache.getline(path, lineno)
    label = line.split("=")[0].strip().split(":")[0].strip() if "=" in line else ""
    return module, (label or "<unnamed>"), (path, lineno)


@memoize(maxsize=None)
def _names_are_computed(path: str, lineno: int) -> bool:
    """Whether the registration at `path:lineno` COMPUTES its names instead
    of typing them out.

    The second route to "is this set its own rule restated": not what the
    author says about the set, but what the file says. A comprehension over
    the registry (`_TENSOR_MATH_OPS`) or a registry reader (`op_labels()`)
    produces exactly what the rule selects, so the check can only confirm
    that the comprehension ran — the right form, and not evidence. A typed
    literal is the case the check has something to say about.
    """
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False
    typed = (ast.Dict, ast.Set, ast.List, ast.Tuple)
    for node in ast.walk(tree):
        if (not isinstance(node, ast.Call) or node.end_lineno is None
                or not node.lineno <= lineno <= node.end_lineno
                or not isinstance(node.func, ast.Name)
                or node.func.id not in ("op_names", "op_keyed")
                or not node.args):
            continue
        first = node.args[0]
        if isinstance(first, ast.Starred):
            first = first.value
        return not isinstance(first, typed)
    return False


def _register(names: FrozenSet[str], rule: Rule, depth: int) -> None:
    if not isinstance(rule, Rule):
        raise TypeError(
            "a set of op names states a Rule — `membership_is(why, rule)`, "
            "`must_cover(why, rule)` or `may_only_cover(why, rule)`, each "
            "rule being `(name, spec) -> bool` over the registry")
    if not rule.why or not rule.why.strip():
        raise ValueError("a Rule carries the sentence a reviewer reads")
    module, label, source = _caller(depth + 1)
    _DECLARED.append(Declared(module, label, names, rule, source))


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


def is_gemm_name(op: str) -> bool:
    """Whether an op's own declaration says it is a GEMM.

    A consumer classifying a row should ask this shared reader rather than
    importing the registry: the fact belongs to `OpSpec.gemm`, and the
    boundary keeps inference from rebuilding a registry lookup of its own.
    """
    from backend.arch.ops import OP_REGISTRY

    spec = OP_REGISTRY.get(op)
    return spec is not None and bool(spec.gemm)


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
      * a rule that cannot contradict the set in the direction it binds —
        a `must_name` selecting no registered op, or an `only_names`
        selecting every one of them. Either is the escape hatch this
        module's predecessor had in prose form, now wearing a predicate.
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
            if allowed >= frozenset(OP_REGISTRY):
                out.append(
                    "this set's `only_names` rule covers every registered "
                    "op, so no name in the set can contradict it — state "
                    "the rule the table really has")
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
    each one can be contradicted, and on what claim.

    A set whose names the rule itself generated reads `derived`, not a pair
    of bounds: its agreement is a tautology, and counting it as a checked
    set overstates what is checked.
    """
    return [
        (entry.where, len(entry.names),
         "derived" if entry.derived else entry.rule.bound.value,
         entry.rule.why)
        for entry in _DECLARED
    ]
