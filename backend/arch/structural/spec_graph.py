"""Convert a spec block graph into the canonical StructOp list.

Duck-types the block graph object: expects `graph: Dict[str, Node]`
where each Node has `.op` (str) and `.inputs` (list[str]), plus
`outputs: list[str]` and `dependency_order()` at the block level — the
order the evaluator walks, so this comparison and the evaluation agree on
which node comes first. Matches `backend.arch.schema.BlockGraph` but the
module doesn't import that — keeps the structural package decoupled from
arch internals.
"""
from __future__ import annotations

from typing import Any, List

from .types import StructOp
from backend.arch.op_names import membership_is, op_names
from backend.arch.ops import OP_REGISTRY


# Ops that are pure tensor manipulation (never written as `self.xxx(...)`
# in forward code — they're inline expressions like `a + b`, `a * b`,
# `x[:, :limit]`, `F.silu(x)`), so the structural comparator emits nothing
# for them.
#
# A QUERY over the registry, not a list: the forward form of an op is a
# property of the OP (`OpSpec.has_forward_submodule`, which folds
# `inline_in_forward`, `is_activation` and `rotary_position_axes`), and the
# list this replaced read as the law while being the only statement of its
# own membership — it held `swa_softmax` and neither of `swa_softmax`'s two
# siblings, `concat` and not `kv_stream_concat`, `parameter_vector` and not
# `parameter_tensor`. Each omission silently made the comparator hunt for a
# submodule call no forward writes.
#
# Still one answer per OP, though, and the question is per (MODEL, op): of
# the nine corpus models whose spec walks `conv1d`, two write it as a free
# function and seven as `self.<name>(...)`, and `rope` is inlined by all but
# Step-5-Preview (measured by `tools/op_declaration_probes.py forward-form`).
# This module is the one place that could answer it properly — `compare()`
# is handed the located `forward`, so "does this forward contain a
# `self.<node name>(...)`" is askable right here, per node, instead of being
# predicted from the op. Open item: until it is asked, `OpSpec`'s majority
# value stands in, and the models in the minority are compared against the
# wrong expectation (see the `inline_in_forward` field doc for which way
# each wrong value fails).
_TENSOR_MATH_OPS = op_names(
    *(name for name, op in OP_REGISTRY.items()
      if not op.has_forward_submodule()),
    covers=membership_is(
        "the ops that never appear as `self.<name>(...)` in a forward, "
        "which is `OpSpec.has_forward_submodule()` read off the ops "
        "themselves",
        lambda name, spec: not spec.has_forward_submodule()),
)


def extract_spec_ops(block: Any) -> List[StructOp]:
    """Walk `block.graph` in dependency order and emit canonical StructOps.

    - `op == "add"` → StructOp(kind="add", inputs=node.inputs, output=name)
    - anything else → StructOp(kind="call", name=name, inputs=node.inputs,
                                 output=name) — the node name IS the
      submodule name per the "mirror named forward submodules" rule.
    A synthetic "return" is appended pointing at `block.outputs` so the
    tail matches the forward-side shape.
    """
    if not block.graph:
        return []

    graph = dict(block.graph)
    # The order the evaluator walks: one answer to "which node comes first".
    order = block.dependency_order()
    ops: List[StructOp] = []

    for name in order:
        node = graph[name]
        inputs = list(node.inputs or [])
        op = node.op or ""
        if op == "add":
            ops.append(StructOp(kind="add", inputs=inputs, output=name))
        elif op in _TENSOR_MATH_OPS:
            # Pure tensor manipulation — never appears as a `self.xxx(...)`
            # call in forward, so emit nothing. The comparator only
            # inspects structural calls + adds.
            continue
        else:
            # Named submodule call (rmsnorm / linear / embedding /
            # component invocation). Spec node name matches the forward
            # submodule name per the "mirror named forward submodules"
            # authoring convention.
            ops.append(StructOp(kind="call", name=name, inputs=inputs, output=name))

    ops.append(StructOp(kind="return",
                        inputs=list(block.outputs or [])))
    return ops
