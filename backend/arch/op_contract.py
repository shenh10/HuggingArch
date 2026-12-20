"""The single owner of primitive and custom-op declaration contracts.

An op declaration is more than data: its closed vocabularies, defaults, and
cross-field rules are the contract every downstream consumer reads. Primitive
`OpSpec` and schema-facing `CustomOpSpec` both delegate to this module so a
new edge kind, input usage, role, or secondary-port rule changes one owner
and focused tests, not both declaration kinds.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import (Any, Callable, Iterable, List, Literal, Mapping,
                    Optional, Sequence, Tuple, Union, get_args)

from pydantic import BaseModel, model_validator


class ShapeKind(str, Enum):
    PRESERVE = "preserve"
    """Output identical to first input (rmsnorm, silu, …)."""

    BROADCAST = "broadcast"
    """Standard trailing-axis broadcast across every input (add, mul)."""

    AXIS_REPLACE = "axis_replace"
    """One axis dim swapped to dims[out_key] (linear, slice, …)."""

    AXIS_SELECT = "axis_select"
    """One axis becomes a bounded selection index:
    `min(input_axis, dims[out_key])` (top-k)."""

    AXIS_CONCAT = "axis_concat"
    """One axis dim = sum of inputs' axis dims (concat)."""

    PERMUTE = "permute"
    """Axes reordered, dims unchanged (transpose)."""

    CONTRACT = "contract"
    """2-input bilinear contraction over a shared axis:
    `(..., M, d_reduce) · (..., d_reduce, d_out) → (..., M, d_out)`. Generalizes matmul
    and `attention_apply` (A · V). The contracted d_reduce axis is
    eliminated; output prefix comes from input[0], last dim from
    input[1]. (Note: `attention_score` looks like contract but
    needs an implicit Kᵀ — registered as `EXPLICIT` instead.)
    """

    EXPLICIT = "explicit"
    """Irregular geometry written as a DimMap (view_split, permute,
    attention_score, …)."""

    SOURCE = "source"
    """Zero-input op whose shape is the bound dims named by `shape_out`
    (parameter_vector, rotary_inv_freq_buffer)."""


# Accept either the enum member or the legacy string when registering
# an op, so existing `shape_kind="preserve"` call sites keep working
# without a sweep through 60+ register_op calls.
ShapeKindLike = Union[ShapeKind, str]

# Edge semantics vocabulary (7.1): what flows along an edge, not just its
# shape. `activation` is the default — a tensor in the forward stream;
# `tokens` is an integer id tensor produced or consumed at a model boundary;
# `state` is a recurrent/cache state read or written; `mask` is a
# selection (top-k indices, attention mask, position ids); `cache` is a
# KV cache tensor. Declared on OpSpec (`input_kinds` per input position,
# `output_kind` for the op's product); BlockGraph validation checks every
# edge's producer kind against the consumer's expectation.
EdgeKind = Literal["activation", "tokens", "state", "mask", "cache"]
EDGE_KIND_VOCABULARY = frozenset(get_args(EdgeKind))

# How a reader uses an input, distinct from what kind of edge carries it.
# `value` is the default: the operand is a value the op computes on.
# `shape` says the operand is metadata about a value (the rows an `unpad`
# keeps), not the value the op re-indexes.
INPUT_USAGE_VOCABULARY = frozenset({"value", "shape"})


def declared_input_kind(declaration: Any, position: int) -> str:
    """The edge kind a declaration expects at `position`."""
    kinds = getattr(declaration, "input_kinds", ()) or ()
    if 0 <= position < len(kinds):
        return kinds[position]
    return "activation"


def declared_input_usage(declaration: Any, position: int) -> str:
    """The usage a declaration gives operand `position`."""
    usages = getattr(declaration, "input_usages", ()) or ()
    if 0 <= position < len(usages):
        return usages[position]
    return "value"


def preserved_input_position(declaration: Any) -> Optional[int]:
    """The operand whose kind a preserving view follows.

    A view is not entitled to operand 0 by accident. It follows the one
    preserving source its declaration names. Usages, roles, and gather laws
    remain what they describe; none of them selects the source implicitly.
    """
    if not getattr(declaration, "preserves_input_kind", False):
        return None
    sources = getattr(declaration, "preserving_sources", ()) or ()
    return sources[0] if len(sources) == 1 else None


def is_preserving_source(declaration: Any, position: int) -> bool:
    """Whether `position` is one of the declaration's source concepts."""
    return position in (getattr(declaration, "preserving_sources", ()) or ())


def is_preserving_view_source(declaration: Any, position: int) -> bool:
    """Whether `position` is the source a preserving view follows.

    This is the one owner of the graph-side rule that such an input is
    polymorphic: its kind is not checked at the reader slot, because the
    output is checked against the next consumer with the concept this edge
    actually carries. Other preserving sources remain ordinary edges except
    for the declared activation/cache residency exception.
    """
    return (getattr(declaration, "preserves_input_kind", False)
            and position == preserved_input_position(declaration))


def preserving_source_declaration_gap(declaration: Any) -> Optional[str]:
    """The first invalid preserving-source declaration, or None.

    This is the one owner of the declaration contract. Both primitive and
    custom declarations call it, so a source cannot be inferred from a role,
    a gather law, or an operand count in any consumer.
    """
    raw_sources = getattr(declaration, "preserving_sources", ()) or ()
    try:
        sources = list(raw_sources)
    except TypeError:
        return (f"preserving_sources {raw_sources!r} must name input "
                "positions as a sequence of integers")
    if any(isinstance(source, bool) or not isinstance(source, int)
           for source in sources):
        return (f"preserving_sources {sources!r} must name input positions "
                "as integers")
    seen: List[int] = []
    for source in sources:
        if source in seen:
            return f"preserving_sources names position(s) {sources!r} twice"
        seen.append(source)
    arity = declaration.arity()
    out_of_range = [
        position for position in sources if not 0 <= position < arity]
    if out_of_range:
        return (f"preserving_sources names position(s) {out_of_range!r}, "
                f"outside the op's {arity} input(s)")
    def value_operand_gap(position: int, field: str) -> Optional[str]:
        if declaration.input_usage(position) == "shape":
            return (f"{field} at position {position} is shape metadata, "
                    "not the value whose concept is preserved")
        roles = getattr(declaration, "input_roles", ()) or ()
        role = roles[position] if position < len(roles) else None
        if role in INPUT_SELECTION_ROLES:
            return (f"{field} at position {position} is a selection "
                    f"({role!r}), not the value whose concept is preserved")
        return None

    for position in sources:
        gap = value_operand_gap(position, "preserving source")
        if gap is not None:
            return gap
    if getattr(declaration, "preserves_input_kind", False):
        if len(sources) != 1:
            return ("preserves_input_kind needs exactly one declared "
                    "preserving_sources position")
        gather_source = getattr(declaration, "gather_source", None)
        if gather_source is not None and gather_source != sources[0]:
            return (f"gather_source {gather_source!r} disagrees with "
                    f"preserving_sources {sources[0]!r}")
    gather_source = getattr(declaration, "gather_source", None)
    if gather_source is not None:
        if (isinstance(gather_source, bool)
                or not isinstance(gather_source, int)
                or not 0 <= gather_source < arity):
            return (f"gather_source {gather_source!r} is not one of the "
                    f"op's {arity} input(s)")
        gap = value_operand_gap(gather_source, "gather_source")
        if gap is not None:
            return gap
    return None


def resolve_declared_output_kind(
    declaration: Any,
    source_kind: Callable[[int], Optional[str]],
    port: str = "",
    where: str = "",
) -> Optional[str]:
    """The kind a declaration's output port carries.

    This is the declaration-side owner of the output rule: a secondary port
    answers from its declared kind, a non-preserving op answers its static
    kind, and a preserving view asks its caller only for the kind at the one
    source position the declaration selects. Graph, model-spine, and IR walks
    supply how their representation resolves that source; none of them
    re-derives what the output declaration means.
    """
    if port and port != "out":
        return declared_secondary_output_kind(declaration, port)
    if not getattr(declaration, "preserves_input_kind", False):
        return getattr(declaration, "output_kind", None)
    position = preserved_input_position(declaration)
    if position is None:
        raise ValueError(
            f"{where or 'declaration'} preserves input kind but its "
            "declaration does not select a value operand")
    return source_kind(position)


def declared_secondary_output_kind(declaration: Any, port: str) -> Optional[str]:
    """The kind a declaration's secondary port carries, or None unstated."""
    kinds = getattr(declaration, "secondary_output_kinds", {}) or {}
    return kinds.get(port)


def secondary_output_kinds_declaration_gap(
    declaration: Any, prefix: str = ""
) -> Optional[str]:
    """The first invalid secondary-port kind declaration, or None.

    Primitive, custom-op, and component declarations state the same invariant:
    every declared secondary port has exactly one kind, and that kind is in
    the closed edge-kind vocabulary. This function owns that invariant; those
    declarations only report the gap in their own error context.
    """
    ports = dict(getattr(declaration, "secondary_outputs", {}) or {})
    kinds = dict(getattr(declaration, "secondary_output_kinds", {}) or {})
    if set(kinds) != set(ports):
        return (
            f"{prefix}secondary_output_kinds keys {sorted(kinds)} do not "
            f"match secondary_outputs keys {sorted(ports)}")
    unknown = sorted(set(kinds.values()) - EDGE_KIND_VOCABULARY)
    if unknown:
        return (
            f"{prefix}secondary_output_kinds uses unknown kind(s) {unknown}; "
            f"valid: {sorted(EDGE_KIND_VOCABULARY)}")
    return None


def edge_kinds_compatible(declaration: Any, position: int,
                          produced: str, expected: str) -> bool:
    """Whether one edge's producer and reader kinds agree.

    Equality is the rule. A declared preserving source may carry either this
    step's live activation or cache-resident rows, so that one concept — not
    a role or a KV flag — owns the activation/cache compatibility.
    """
    if produced == expected:
        return True
    if {produced, expected} != {"activation", "cache"}:
        return False
    return is_preserving_source(declaration, position)


class _FrozenMapping(dict):
    """A dict every declaration consumer may read and nobody may write.

    Subclasses `dict` so pydantic serializes it like any mapping; refuses
    every mutation so a frozen declaration's nested maps cannot be edited
    in flight through the registry's shared objects.
    """

    def _frozen(self, *args, **kwargs):
        raise TypeError(
            "declaration maps are frozen: construct a new declaration "
            "instead of mutating a registered one")

    __setitem__ = _frozen
    __delitem__ = _frozen
    __ior__ = _frozen
    pop = _frozen
    popitem = _frozen
    clear = _frozen
    update = _frozen
    setdefault = _frozen

    def __copy__(self):
        return _FrozenMapping(self)

    def __deepcopy__(self, memo):
        from copy import deepcopy
        return _FrozenMapping(
            {deepcopy(key, memo): deepcopy(value, memo)
             for key, value in self.items()})


def frozen_mapping(value):
    """One owner for read-only declaration maps (see `_FrozenMapping`)."""
    return _FrozenMapping(value)


def completed_output_kind(declaration: Any) -> Optional[str]:
    """The primary-output kind a constructor completes an unstated one to.

    An unstated primary kind means `activation` unless the declaration is a
    preserving view. In that case `None` is meaningful: the kind follows the
    one preserving source selected by `preserving_sources`. Pure on
    purpose — the declaration's own constructor applies the answer, so
    frozen declarations have no public mutation entry point.
    """
    if (getattr(declaration, "output_kind", None) is None
            and not getattr(declaration, "preserves_input_kind", False)):
        return "activation"
    return getattr(declaration, "output_kind", None)


def declared_arity(declaration: Any) -> int:
    """The largest operand count any declared form can reach.

    A primitive may add an optional operand only in `alt_shape_in`; its
    primary arity is the minimum a call site must supply, not the ceiling for
    per-position declarations. Custom declarations currently have one
    signature, so this is their ordinary arity.
    """
    arity = declaration.arity()
    for form in getattr(declaration, "alt_shape_in", ()) or ():
        if form and isinstance(form[0], (tuple, list)):
            arity = max(arity, len(form))
        elif form:
            arity = max(arity, 1)
    return arity


def secondary_output_ports_declaration_gap(
        declaration: Any, prefix: str = "") -> Optional[str]:
    """Reject secondary port names that cannot be referenced distinctly."""
    invalid_ports = sorted(
        name for name in dict(getattr(declaration, "secondary_outputs", {})
                              or {})
        if not str(name).strip() or name == "out"
    )
    if invalid_ports:
        return (
            f"{prefix}secondary_outputs uses invalid port name(s) "
            f"{invalid_ports}; names must be non-empty and `out` is the "
            "reserved main-output port")
    return None


def declaration_contract_gap(
        declaration: Any,
        *,
        where: str,
        field_prefix: str = "",
        enforce_position_counts: bool = True,
) -> Optional[str]:
    """The first shared declaration-contract violation, or None.

    `OpSpec` and `CustomOpSpec` call this one walk. `where` is the primitive
    error context; `field_prefix` lets the schema-facing model keep its
    field-qualified messages. The distinction is presentation only: the rule
    and its vocabulary have this one owner.

    Primitive declarations may describe an optional graph operand without a
    template (`permute`'s routing input), so they pass
    `enforce_position_counts=False` until that declaration debt is closed.
    Closed vocabularies and cross-field consistency rules are still shared;
    position-count enforcement is the one explicitly declared difference.
    """
    roles = tuple(getattr(declaration, "input_roles", ()) or ())
    named = tuple(role for role in roles if role is not None)
    unknown_roles = sorted(set(named) - INPUT_ROLE_VOCABULARY)
    if unknown_roles:
        if field_prefix:
            return (f"{field_prefix}input_roles: unknown role(s) "
                    f"{unknown_roles}; valid: {sorted(INPUT_ROLE_VOCABULARY)}")
        return (f"{where}unknown input role(s) {unknown_roles}. "
                f"Valid: {sorted(INPUT_ROLE_VOCABULARY)}")
    if len(set(named)) != len(named):
        if field_prefix:
            return (f"{field_prefix}input_roles: duplicate role in "
                    f"{roles!r}")
        return f"{where}duplicate input role in {roles!r}"
    arity = declared_arity(declaration)
    if enforce_position_counts and len(roles) > arity:
        if field_prefix:
            return (f"{field_prefix}input_roles: {len(roles)} role(s) "
                    f"for {arity} signature operand(s)")
        return (f"{where}input_roles names {len(roles)} position(s), more "
                f"than its {arity} input(s)")

    usages = tuple(getattr(declaration, "input_usages", ()) or ())
    unknown_usages = sorted(set(usages) - INPUT_USAGE_VOCABULARY)
    if unknown_usages:
        if field_prefix:
            return (f"{field_prefix}input_usages: unknown usage(s) "
                    f"{unknown_usages}; valid: "
                    f"{sorted(INPUT_USAGE_VOCABULARY)}")
        return (f"{where}unknown input usage(s) {unknown_usages}. "
                f"Valid: {sorted(INPUT_USAGE_VOCABULARY)}")
    if enforce_position_counts and len(usages) > arity:
        if field_prefix:
            return (f"{field_prefix}input_usages: {len(usages)} usage(s) "
                    f"for {arity} signature operand(s)")
        return (f"{where}input_usages names {len(usages)} position(s), more "
                f"than its {arity} input(s)")

    kinds = tuple(getattr(declaration, "input_kinds", ()) or ())
    unknown_kinds = sorted(set(kinds) - EDGE_KIND_VOCABULARY)
    if unknown_kinds:
        if field_prefix:
            return (f"{field_prefix}input_kinds: unknown kind(s) "
                    f"{unknown_kinds}; valid: {sorted(EDGE_KIND_VOCABULARY)}")
        return (f"{where}unknown edge kind(s) {unknown_kinds}. "
                f"Valid: {sorted(EDGE_KIND_VOCABULARY)}")
    if enforce_position_counts and len(kinds) > arity:
        if field_prefix:
            return (f"{field_prefix}input_kinds: {len(kinds)} kind(s) "
                    f"for {arity} signature operand(s)")
        return (f"{where}input_kinds names {len(kinds)} position(s), more "
                f"than its {arity} input(s)")
    for position, kind in enumerate(kinds):
        role = roles[position] if position < len(roles) else None
        if kind == "mask" and role is not None and role != "select":
            if field_prefix:
                return (f"{field_prefix}input_kinds: operand {position} is "
                        f"a mask edge but its role is {role!r}, not 'select'")
            return (f"{where}input {position} is a mask edge but its role "
                    f"is {role!r}, not 'select'")

    if (getattr(declaration, "preserves_input_kind", False)
            and getattr(declaration, "output_kind", None) is not None):
        return (f"{field_prefix or where}preserves_input_kind must leave "
                "output_kind unset; the actual kind follows the declared "
                "preserving source")
    output_kind = getattr(declaration, "output_kind", None)
    if output_kind is not None and output_kind not in EDGE_KIND_VOCABULARY:
        if field_prefix:
            return (f"{field_prefix}output_kind: unknown kind "
                    f"{output_kind!r}; valid: {sorted(EDGE_KIND_VOCABULARY)}")
        return (f"{where}unknown edge kind {output_kind!r}. "
                f"Valid: {sorted(EDGE_KIND_VOCABULARY)}")

    preserving_gap = preserving_source_declaration_gap(declaration)
    if preserving_gap is not None:
        return f"{where}{preserving_gap}"

    ports_gap = secondary_output_ports_declaration_gap(
        declaration, prefix=field_prefix or where)
    if ports_gap is not None:
        return ports_gap
    secondary_gap = secondary_output_kinds_declaration_gap(
        declaration, prefix=field_prefix or where)
    return secondary_gap



# Parts an operand can play (OpSpec.input_roles). Attention: the score reads a
# query `q` against keys `k`, optionally gated by a `select`ion; the apply
# weighs values `v` by the normalized scores `probs`. MoE: `permute` sends
# `tokens` to experts by a `routing` decision; `combine` merges `expert_out`
# back by the same routing. Linear attention: a recurrence reads q/k/v plus a
# `decay` of its state and a `write` strength (gated delta rule's g and beta).
@dataclass(frozen=True)
class InputRole:
    """One part an operand can play, and how a reader names that operand."""
    key: str
    label: str
    selects: bool = False


#: The closed vocabulary, in reading order (the order structure views list
#: the paths that compute each operand). A new role is one line here.
INPUT_ROLES: Tuple[InputRole, ...] = (
    InputRole("q", "Q"), InputRole("k", "K"), InputRole("v", "V"),
    InputRole("select", "Selection", selects=True),
    InputRole("probs", "Scores"),
    InputRole("tokens", "Tokens"),
    InputRole("routing", "Routing", selects=True),
    InputRole("expert_out", "Expert output"),
    InputRole("decay", "State decay"), InputRole("write", "Write strength"),
)
INPUT_ROLE_VOCABULARY = frozenset(role.key for role in INPUT_ROLES)
INPUT_SELECTION_ROLES = frozenset(
    role.key for role in INPUT_ROLES if role.selects)


#: The closed categories of `axis_use` — how an op couples along an axis:
#: contract produces a partial sum, normalize wants the whole axis unless an
#: online plan exists, window / recurrent gate context sharding, route marks
#: a dispatch seam, separable is a reviewed "not a dataflow dependence".
#: `backend/arch/layout/axis_use.py` reads this tuple; the layout tables for
#: registered ops use the same vocabulary.
AXIS_USE_CATEGORIES = (
    "separable", "contract", "normalize", "window", "recurrent", "route")

#: The category that tags an axis a recurrence streams its state along, named
#: because `LAYOUT_FAMILIES` spells one of its families the same word: a
#: reader comparing both — `recurrent_declaration_gap` does — would otherwise
#: match one literal against two vocabularies. `layout/axis_use.py` binds its
#: `RECURRENT` to this.
AXIS_USE_RECURRENT = "recurrent"


class AxisUseDecl(BaseModel):
    """How a custom op couples along one axis — the author's answer to the
    question `couples_on` only poses. `param` names the whole-axis
    statistic (contract / normalize) or the window reach (window).

    A `recurrent` axis takes no `param`. It once named "the state axis",
    read by a law that selected one tagged axis by it; the law now holds
    whole every axis the declaration tags, so nothing reads it — and a
    declared field with no reader is written wrongly without anything going
    red (`param: state` on the wrong axis, or on two). What a tag needs
    saying beyond its category goes in `note`.
    """
    model_config = {"extra": "forbid", "frozen": True}

    category: str
    param: str = ""
    plan: str = ""
    note: str = ""

    @model_validator(mode="after")
    def _closed_and_parameterized(self) -> "AxisUseDecl":
        if self.category not in AXIS_USE_CATEGORIES:
            raise ValueError(
                f"axis_use category {self.category!r} is not one of "
                f"{list(AXIS_USE_CATEGORIES)}")
        if self.category in ("contract", "normalize", "window") and not self.param:
            raise ValueError(
                f"axis_use category {self.category!r} names its statistic / "
                "reach in `param`")
        if self.category == AXIS_USE_RECURRENT and self.param:
            raise ValueError(
                f"axis_use category {AXIS_USE_RECURRENT!r} takes no `param` "
                f"(got {self.param!r}): the state is `carries_recurrent_state` "
                "and the axes it runs along are the tagged ones, which is all "
                "the recurrent layout law reads. Put why in `note`")
        return self


#: The layout families an op can declare instead of a hand-written handler,
#: each the law `layout/propagation.py` `family_handler` dispatches to.
LINEAR_FAMILY = "linear"
RECURRENT_FAMILY = "recurrent"
LAYOUT_FAMILIES = (LINEAR_FAMILY, RECURRENT_FAMILY)


def decoded_operands(raw: Any) -> Tuple[Tuple[Any, ...], ...]:
    """One declared form's per-operand axis labels, out of `shape_in`'s
    encoding: a flat tuple of axis names for one operand, a tuple of those
    for two or more.

    ONE decoder of that encoding, because it is one op's way of writing one
    fact and every reader wants the same thing out of it: `operand_shapes`
    asks it of the primary form and `declared_forms` of each further form
    `alt_shape_in` carries. A nested form counts whether it was written as
    tuples or lists — the discriminant used to be `tuple` alone in one
    reader while every other took either, and a law finding a tagged axis
    through that one saw a single operand where the op declared several.
    """
    if not raw:
        return ()
    if isinstance(raw[0], (tuple, list)):
        return tuple(tuple(shape) for shape in raw)
    return (tuple(raw),)


def unnamed_label_gap(operand_shapes: Sequence[Sequence[Any]],
                      labels: Iterable[str], what: str) -> Optional[str]:
    """Labels that name no axis of any operand, as one sentence, or None.

    A coupled axis is named, and the name is the join: `couples_on` and
    `axis_use` name a label, the op's operand shapes put that label at a
    position, and the layout law looks the tag up BY NAME at every position
    its operands name (`layout/recurrent.py::recurrence`). So a label no
    operand carries is not a stricter declaration — it is a tag the law
    never matches, which holds nothing whole and prices no gather.

    Both declaration kinds ask it of their own encoding of the same fact
    (`operand_shapes`): a `CustomOpSpec`'s `signature:` and an `OpSpec`'s
    `shape_in`. It was asked only of the YAML side, so a registered
    proposal could tag `s_ctxx` and pass every gate.
    """
    present = sorted({str(label) for shape in operand_shapes
                      for label in shape if isinstance(label, str)})
    unknown = sorted({str(label) for label in labels} - set(present))
    if not unknown:
        return None
    return (f"{what} names shape label(s) {unknown} not present in "
            f"signature shapes {present} — the layout law matches a tag to "
            "an operand axis by this name, so a name no operand carries "
            "tags no axis at all")


def recurrent_declaration_gap(family: Optional[str], carries_state: bool,
                              axis_use: Mapping[str, Any]) -> Optional[str]:
    """What a recurrence still owes the law that lays it out, or None.

    The recurrent family's law (`layout/recurrent.py::recurrence`) is read
    off the declaration: it holds whole, on every operand carrying it, each
    axis the declaration tags `recurrent`, and it reads where those axes sit
    from the operand shapes. So the declaration owes it two halves of one
    fact — the node streams a state across steps, and the axes that state
    runs along — and either half alone is a declaration the law cannot
    place: a tagged axis with no state is a coupling of some other kind,
    while a state with no tagged axis would be laid out as if it were
    separable along its own recurrence.

    One rule, asked by both declaration kinds that can enter the family: an
    `OpSpec` naming it outright (an op proposal) and a `CustomOpSpec`, whose
    `carries_recurrent_state` puts it there. Restating it on either side is
    how the YAML side came to check nothing at all.

    Asked BY FAMILY, because this is the recurrent law's requirement and no
    other law reads these tags. A `[Out, In]` weight is laid out by the
    linear law, which derives its one tag and refuses a declared `axis_use`
    (`CustomOpSpec._axis_use_matches_coupling`), so holding a linear map to
    this rule asked for the one field another validator forbids and left
    "a weight that carries a state" unwritable in any form. It is still
    refused — no law places both halves — but by the sentence below, which
    says which laws those are and what to write instead.

    Both refusals this states have the same cause and the same expiry. The
    recurrent law places a weight-bearing recurrence as far as holding the
    tagged axes whole; what it cannot do is turn the weight's `in` axis
    into a Partial, because that takes a `contract` tag and this law reads
    only `recurrent` ones. A declaration that mixes the two is refused for
    exactly that reason, and the day the law combines the tags of each axis
    — a reduced axis's Partial alongside a streamed axis held whole — both
    sentences come out.
    """
    tagged = sorted(axis for axis, use in axis_use.items()
                    if use.category == AXIS_USE_RECURRENT)
    if family == LINEAR_FAMILY:
        if not carries_state:
            return None
        return (
            "this declaration asks for two laws at once: a `[Out, In]` "
            "weight is laid out by the linear law (which contracts the "
            "operand's last axis and derives its own axis use) and "
            "`carries_recurrent_state` says a state streams across decode "
            "steps along axes something must hold whole. No law does both, "
            "and the linear one would place this op as separable along the "
            "axis its state runs over. Declare the projection and the "
            "recurrence as the two ops they are — a `linear` feeding a "
            "weightless recurrence, which is how every recurrence in the "
            "corpus is written — or register the kernel in `ops.py`, where "
            "a hand-written law can do both")
    if family != RECURRENT_FAMILY and not carries_state and not tagged:
        return None
    others = sorted(axis for axis, use in axis_use.items()
                    if use.category != AXIS_USE_RECURRENT)
    if family == RECURRENT_FAMILY and others:
        # The same judgement as the linear case above, applied to the other
        # direction: the recurrent law reads `recurrent` tags and nothing
        # else, so a reduced / normalized / windowed axis in this
        # declaration is a tag no law reads. Being silent about it costs a
        # number, not a crash: a cut contract axis would leave no Partial
        # and no all-reduce, and the output would claim to be Block.
        kinds = sorted({str(axis_use[axis].category) for axis in others})
        return (
            f"the recurrent layout law reads `{AXIS_USE_RECURRENT}` tags "
            f"and no others, and this declaration tags {others} as "
            f"{kinds}. It would be placed as if those axes were separable: "
            "a cut contract axis leaves no Partial and no all-reduce, so "
            "the number comes out optimistic with nothing refused. Declare "
            "the reduction as the op it is — a registered reduce / norm / "
            "`topk` feeding a weightless recurrence — or register the "
            "kernel in `ops.py`, where a hand-written law can read both. "
            "The refusal goes away once the law learns these categories: a "
            "recurrence that tags an axis as reduced should emit that "
            "statistic's Partial on it, as the linear law does for its "
            "`in` axis, while still holding the tagged axes whole — the "
            "rule combines the tags of each axis rather than reading one "
            "category per family")
    if carries_state and tagged:
        return None
    owed = []
    if not carries_state:
        owed.append("`carries_recurrent_state`, the state it streams across "
                    "decode steps (named by a `state:` cache entry's "
                    "`carrier:`)")
    if not tagged:
        owed.append("an `axis_use` tag of `recurrent` on every axis that "
                    "state runs along, with `couples_on` naming the same "
                    "axes")
    return ("a recurrence declares both halves of one fact, and this "
            f"declaration still owes {' and '.join(owed)}. The recurrent "
            "layout law holds whole exactly the tagged axes, at the "
            "positions the op's own operand shapes put them, so either "
            "half alone is a declaration no law can place: a tagged axis "
            "with no state is a coupling of some other kind (window / "
            "contract / normalize), and a state with no tagged axis would "
            "be laid out as separable along its own recurrence")
