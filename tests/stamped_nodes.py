"""Hand-built node dicts that carry what the renderer stamps.

A view test and a rendering test both need nodes shaped the way
`NodeBuilder` shapes them — one operand per input, carrying what the op's
declaration says about that position. One definition of that, so a test
cannot pin a stamp the renderer does not make.
"""
from backend.arch.ops_base import OP_REGISTRY
from backend import operands
from backend.rendering._node_build import declaration_card


def declared_operands(op: str, inputs, roles=None) -> dict:
    """What the node reads, the way `NodeBuilder` stamps it: one operand
    per input, carrying the part the op's declaration gives that position,
    its edge kind, and whether it is used as a value or only as shape
    metadata. An input may name a port as `(producer, port)`. `roles`
    states the parts for an op with no registry entry — a fused kernel
    lifts the parts of the members it absorbed (`_lift_operand_roles`)."""
    spec = OP_REGISTRY.get(op)
    if roles is None:
        roles = spec.input_roles if spec else ()
    kinds = spec.input_kinds if spec else ()
    usages = spec.input_usages if spec else ()
    read = []
    for position, inp in enumerate(inputs):
        producer, port = inp if isinstance(inp, tuple) else (inp, "")
        operand = operands.make(
            producer, port,
            role=roles[position] if position < len(roles) else None,
            position=position,
            kind=kinds[position] if position < len(kinds) else None,
            usage=usages[position] if position < len(usages) else "value")
        read.append(operand)
    return {operands.KEY: read}


def declared_roles(op: str) -> dict:
    """The declaration card `NodeBuilder` stamps from the op's declaration."""
    spec = OP_REGISTRY.get(op)
    return {"declaration": declaration_card(spec, op)} if spec else {}
