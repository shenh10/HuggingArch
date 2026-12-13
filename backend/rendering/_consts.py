"""Shared constant tables for rendering.

These were inline dicts scattered across builders.py; collected here so the
quant / dtype / styling vocabularies live in one place. No logic — just data.
"""
from __future__ import annotations

from typing import Dict, Optional


from backend.arch import roles
from backend.arch.op_names import (is_view_name, may_only_cover,
                                   membership_is, op_keyed)
from backend.arch.ops import is_comm_op, op_labels


# -- Op-name → CSS style class (for the block DAG renderer) ----------------
# Used as fallback when a component's role is missing from _ROLE_STYLE.
# `op_keyed` registers the keys for verification — the pre-registration
# table carried `activation` and `expand`, which no op answers to.
STYLE_BY_OP: Dict[str, str] = op_keyed({
    "rmsnorm": "norm", "rmsnorm_one_plus": "norm", "layernorm": "norm",
    "linear": "op", "embedding": "embed", "add": "res",
    "mul": "op", "rope": "op",
    "softmax": "attn", "attention_score": "attn",
    "attention_score_unscaled": "attn", "attention_apply": "attn",
    "concat": "view",
    # MoE boundary ops — index-permute / weighted-reduce. Conceptually
    # view-like (permute does no arithmetic, combine does a weighted
    # reduce but the shape transition is the visible effect) and the
    # `(B,S,H) → (M,H)` / `(M,H) → (B,S,H)` shape transition is the
    # whole point of the node. Treating them as `view` style gets
    # the shape-arrow display the user reads as "this is where M
    # comes from / goes back".
    "permute": "view", "combine": "view",
    # sum_reduce is real (billed) compute, but the shape story — where a
    # window axis collapses — is what the card exists to say (same
    # reasoning as combine).
    "sum_reduce": "view",
    "max_reduce": "view",
    # DSv4's compressed-KV marker is a zero-cost identity on the pooled
    # latent (the pooling is the explicit chain above it), so it reads as a
    # view.
    "token_pool_compressor": "view",
    # Collectives are not listed: `_node_build` styles them "comm" from
    # their declaration (`OpSpec.is_comm_op`).
}, covers=may_only_cover(
    "a style class is the renderer's own word about a shape on a page, so "
    "this table holds the words no declaration generates. Which is the "
    "bound it can state: a row for an op that DOES declare its shape — a "
    "collective, a view — is a patch, and `style_for_op` reads the "
    "declaration instead. Five rows here said `view` for five ops that "
    "declare `is_view_op`, while eleven other view ops got no row and drew "
    "as their role; the six that remain (`concat`, `permute`, `combine`, "
    "the two reductions, `token_pool_compressor`) declare no view and are "
    "this renderer's own reading of what the card is for",
    lambda name, spec: not spec.is_view_op and not spec.is_comm_op))


def style_for_op(op_name: str,
                 table: Optional[Dict[str, str]] = None) -> str:
    """The style class a primitive op's node draws in.

    The DECLARATIONS first — a collective draws as one (`is_comm_op`), a
    view as one (`is_view_op`) — then the renderer's own word for the op,
    then the generic `op`. One function, because the two readers of this
    rule (`_node_build` for the graphs, `api.routes.fusion` for a fusion
    pattern) each used to spell their own half of it: the route honoured
    `is_comm_op` and not `is_view_op`, the builder honoured `is_comm_op`
    after letting the table speak first. Both questions are asked of the
    accessors (`ops.is_comm_op`, `op_names.is_view_name`) rather than of
    the registry, which `tests/meta/test_eval_boundary` holds rendering to.
    """
    if is_comm_op(op_name):
        return "comm"
    if is_view_name(op_name):
        return "view"
    return (STYLE_BY_OP if table is None else table).get(op_name, "op")


# -- Component role → CSS style class --------------------------------------
# The style class is the renderer's own word and is declared nowhere else;
# the KEYS are `roles.yaml`'s, so each is checked against it at import
# (`roles.require_registered`, the same gate the schema puts on a spec
# writing `role:`). It is the failure `op_keyed` exists for: a key nobody
# registered styles nothing, forever, while reading like a live rule —
# `ffn` and `norm` rode an earlier version of this table after no role
# answered to them. A role not named here is styled by the broadest role it
# refines (`_node_build` walks `roles.lineage`), which is why the variant
# slots — `attention_swa`, `ffn_moe_shared` — need no row of their own.
STYLE_BY_ROLE: Dict[str, str] = {
    roles.require_registered(role): style for role, style in (
        ("attention", "attn"), ("ffn_dense", "ffn"),
        ("ffn_moe", "moe"), ("block", "op"),
    )
}


# -- Op-name → human-readable label ----------------------------------------
# The ONE display-label table (the architecture view, the Mermaid
# diagrams, and the model-config panel all read it). `op_keyed`
# registers the keys so a label for an op that does not exist cannot
# hide. Compound attention components bypass it for their canonical
# `attn_display` (see diagrams.py); a miss falls back to the op name.
OP_LABEL: Dict[str, str] = op_keyed(
    op_labels(), covers=membership_is(
        "the ops that declare a `label`, which is where every row here "
        "comes from (`op_labels()` reads the registry)",
        lambda name, spec: bool(spec.label)))



# Byte widths come from `backend.arch.dtypes` — one table, and a miss
# raises there rather than defaulting.
from backend.arch.dtypes import DTYPE_BYTES  # noqa: F401
