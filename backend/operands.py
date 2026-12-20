"""What a drawn node reads: one object per operand.

A node's inputs used to be three parallel lists — `inputs` (the ref,
with the port spelled into the string), `input_ports` (which output of
the producer) and `input_roles` (what part the operand plays to this
reader) — kept aligned by convention at every site that rewrites a
graph. There are several such sites (parameter folding, view absorption,
fused-subgraph namespacing, reference settling, the structure view's
rewiring in the frontend), and each had to remember all three. Three of
the four bugs this module was extracted to kill were one site filtering
`inputs` and leaving a neighbour's answer in the other arrays — including
once before, when the port of a multi-output producer went missing and
the frontend could not route the edge (`_compute_graph._absorb_view_ops`,
and the test that still guards it).

So an operand is ONE dict, and the lists are gone:

    {"producer": "<node id>", "port": "k_out", "role": "k", "position": 1}

* `producer` — the id of the node this operand reads. Never carries a
  port suffix: which output is `port`'s to say, so nobody parses an id.
* `port` — the producer's named secondary output, `""` for its main one.
* `role` — the part the operand plays to the reader, as the declaration
  states it (`OpSpec.input_roles`: q / k / v / probs / routing / …).
  Absent where the declaration names no part for it.
* `kind` — the edge's kind when it is not a plain activation
  (`OpSpec.input_kinds`: a tokens / mask / state / cache edge).
* `usage` — how the reader uses this operand (`OpSpec.input_usages`).
  A `shape` operand carries metadata about a value tensor — for example
  the rows an `unpad` keeps — rather than being the tensor the op
  re-indexes. `value` is the default and stays off the wire.
* `position` — the position the operand holds in the reader's declared
  signature. Not its index: folding a parameter away drops an operand
  (`operands.drop_producer`) and the ones after it keep the position
  they were declared at, which is the key the graph diff pairs operands
  with when the op declares no role for them.

The owner of "what a node reads" is the IR (`SpecIRNode.inputs_obj`);
these dicts are its rendering-side projection, and the carrier for the
rewrites a drawn graph goes through. Nothing spells an operand back into
one string — ask `producer` and `port`.

Keeping the fields in one object is the point: a rewrite maps or filters
a list of operands, so there is no second list to forget. Write every
rewrite that way rather than rebuilding fields side by side.
"""
from __future__ import annotations

from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Required,
    TypedDict,
)

#: The node key the operands ride on.
KEY = "operands"


class Operand(TypedDict, total=False):
    """The typed wire contract for one operand.

    `producer` is required; the other fields are present only when the
    graph has an answer that differs from the default (empty port, no
    role, `value` usage).
    """

    producer: Required[str]
    port: str
    role: str
    # A string on purpose: the wire is open at the edge-kind vocabulary so
    # the backend can introduce a kind without a frontend edit.  The closed
    # vocabulary (`op_contract.EdgeKind`) stays a backend-internal contract.
    kind: str
    usage: str
    position: int


def make(producer: str, port: str = "", role: Optional[str] = None,
         position: Optional[int] = None, kind: Optional[str] = None,
         usage: Literal["value", "shape"] = "value") -> Operand:
    """One operand. Default answers stay off the dict, so the payload
    spells only what the graph actually says."""
    operand: Dict[str, Any] = {"producer": producer}
    if port:
        operand["port"] = port
    if role:
        operand["role"] = role
    if kind and kind != "activation":
        operand["kind"] = kind
    if usage and usage != "value":
        operand["usage"] = usage
    if position is not None:
        operand["position"] = position
    return operand


def of(node: Mapping[str, Any]) -> List[Operand]:
    """The node's operands, in the order it reads them."""
    return list(node.get(KEY) or ())


def producers(node: Mapping[str, Any]) -> List[str]:
    """The id of the node producing each operand."""
    return [op["producer"] for op in of(node)]


def reads_tensor(operand: Mapping[str, Any]) -> bool:
    """Whether this operand carries the value the reader computes on.

    A `shape` operand is metadata about a value tensor (the rows an
    `unpad` keeps); an absent usage is `value`.
    """
    return operand.get("usage", "value") == "value"


def port_of(operand: Mapping[str, Any]) -> str:
    """The producer's output this operand reads, `""` for the main one."""
    return operand.get("port") or ""


def role(operand: Mapping[str, Any]) -> Optional[str]:
    """The part the operand plays to its reader, or None where the
    declaration names none."""
    return operand.get("role")


def role_at(node: Mapping[str, Any], index: int) -> Optional[str]:
    """The part the `index`-th operand plays, or None where the
    declaration names none."""
    items = of(node)
    return items[index].get("role") if 0 <= index < len(items) else None


def set_(node: Dict[str, Any], operands: Iterable[Mapping[str, Any]]) -> None:
    """Replace what the node reads."""
    node[KEY] = [dict(op) for op in operands]


def mapped_producers(node: Mapping[str, Any],
                     rename: Callable[[str], str]) -> List[Operand]:
    """The node's operands with each producer renamed — the map form, for
    a caller that rebuilds the node rather than mutating it. Length-
    preserving, so port, role and position ride along untouched."""
    return [{**op, "producer": rename(op["producer"])} for op in of(node)]


def rewrite_producers(node: Dict[str, Any],
                      rename: Callable[[str], str]) -> None:
    """Rename each operand's producer, in place."""
    if not node.get(KEY):
        return
    node[KEY] = mapped_producers(node, rename)


def drop_producer(node: Dict[str, Any], producer: str) -> bool:
    """Drop every operand reading `producer`. Returns whether any went.

    The operands after it keep their `position`, which is what they were
    declared at — the whole reason an operand carries one.
    """
    items = of(node)
    kept = [op for op in items if op["producer"] != producer]
    if len(kept) == len(items):
        return False
    node[KEY] = kept
    return True
