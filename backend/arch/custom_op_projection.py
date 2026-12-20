"""Compile schema-facing custom op declarations into primitive op specs.

This is the projection layer between `CustomOpSpec` and `OpSpec`: it turns
authored SymPy strings and signature templates into the runtime fields a
primitive declaration already carries. Declaration rules are owned by
`op_contract`, not restated here.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Optional

from backend.arch.eval import dim as _dim

from .op_contract import (
    LayoutContract,
    ShapeContract,
    StorageContract,
)
from .ops_base import OpSpec, resolve_shape_template, weight_leading_axes


def reject_divisible_parameter_names(name: str, cop,
                                      local: Optional[Mapping[str, Any]] = None) -> None:
    """A custom op may not name a parameter after a symbol some parallelism
    divides.

    The shard policy divides on READ, under the name a value is bound to — so
    the key in `dims: {…}` decides whether an axis shards, and the expression
    only supplies the extent. That is the right rule for a model symbol, where
    the name IS the axis's identity. It is the wrong rule for an op's own
    parameter, which means whatever each call site binds to it: `In` is the
    contraction width of THIS call, and two calls may bind a width one
    parallelism splits and a width none does.

    Both custom ops that borrowed `n_indexer_heads` for that parameter were
    wrong in the same way and neither said so. GPT-OSS's `mxfp4_fused_linear`
    bound it to `d_model`; the policy divides a DSA head count, so at TP=8 the
    expert `gate_up_proj` reported an eighth of its FLOPs and an eighth of its
    weight read, while `down_proj` — bound to `d_ffn_expert`, which happens to
    split by the same factor — came out right and made the pair look
    consistent. Inkling's `packed_expert_linear` repeated it verbatim.

    An unregistered name has no such second identity: it resolves against the
    per-rank frame, so `In: n_heads` still fans out to this rank's heads and
    `In: d_model` stays whole. Renaming is therefore always at least as
    correct, which is why this is a rejection and not a warning.

    Exempt are the engine-supplied symbols — `B`, `s_ctx`, `s_query`, `s_kv`
    and friends. Those are not parameters: no call site binds them, they arrive
    from the enclosing frame, and a signature that writes `[B, s_ctx, In]` is
    naming the real sequence axis, which CP really does divide. Each symbol
    declares that about itself, so this reads the registry rather than keeping
    a list.

    Scoped to the shape declarations — signature, `weight_shape`, `out_key` —
    and not to `flops` / `params`. A shape symbol is an axis of the op's own
    tensors, so a call has to say how wide it is; a cost expression may also
    read a model quantity the frame already holds (`n_experts_active`, a head
    count nobody rebinds), and rejecting those would be a rule about where a
    number comes from rather than about what an axis is called.
    """
    import backend.arch.dims as _dims

    # dims.yaml's symbols and, when the spec's own `dim_symbols` are given
    # (`SpecLoader` checks each custom op once with them), those; never
    # another loaded spec's.
    known = {**_dims.base_symbols(), **_dims.local_symbols(local or {})}
    divisible = {n: s.kind for n, s in known.items()
                 if s.kind not in ("whole", "constant")
                 and not s.engine_supplied}
    names: set = set()
    for shape in (cop.signature or {}).values():
        names.update(str(x) for x in shape if isinstance(x, str))
    names.update(str(x) for x in (cop.weight_shape or ()) if isinstance(x, str))
    if cop.out_key:
        names.add(str(cop.out_key))
    clash = sorted(n for n in names if n in divisible)
    if clash:
        raise ValueError(
            f"custom op '{name}' names parameter(s) {clash} after registered "
            f"dim symbol(s) a parallelism divides "
            f"({', '.join(f'{c}={divisible[c]}' for c in clash)}). An op "
            f"parameter means what the call site binds to it; a name the shard "
            f"policy knows divides the axis by the NAME instead, and the two "
            f"disagree wherever a call site binds a width that parallelism "
            f"does not split. Rename it (`In` / `Out` / `H`) and bind the "
            f"model symbol at the call site."
        )


def build_custom_op_spec(name: str, cop) -> Any:
    """Construct a real `OpSpec` from a `CustomOpSpec`'s declarations, so a
    spec-scoped custom op is a first-class equivalent of a registered
    primitive. SymPy-string fields (flops / params) become callables via
    `eval_dim_expr`; dim-name templates (weight_shape / secondary_outputs)
    stay templates; the signature's operand shapes become the op's
    positional `shape_in`. Every OpSpec field an author cannot reach from YAML
    keeps its OpSpec default here — a custom op that needs another value is an
    op for `register_op`.
    """
    reject_divisible_parameter_names(name, cop)

    def _expr_fn(s, zero=False):
        if s is None or s == "":
            return (lambda d: 0) if zero else None
        return lambda d, _s=str(s): _dim.eval_dim_expr(_s, d)

    sec = {
        port: tuple(str(x) for x in tmpl)
        for port, tmpl in (cop.secondary_outputs or {}).items()
    }

    # The engine reads positional input shapes; the signature is where the
    # author states them, one per named operand, in call order. A single
    # operand's shape is the flat tuple, matching how registered primitives
    # declare `shape_in` — nesting is what marks arity > 1.
    shapes = [tuple(shape) for shape in cop.signature.values()]
    shape_in = tuple(shapes) if len(shapes) > 1 else shapes[0]

    return OpSpec(
        name=name,
        flops_fn=_expr_fn(cop.flops, zero=True),
        params_fn=_expr_fn(cop.params, zero=True),
        edge=dataclasses.replace(cop.edge, secondary_outputs=sec),
        shape=ShapeContract(
            shape_in=shape_in,
            shape_kind=cop.shape_kind,
            out_key=cop.out_key,
            axis_locked=cop.axis_locked,
            input_rank_is_exact=cop.input_rank_is_exact,
        ),
        storage=StorageContract(
            weight_shape=tuple(cop.weight_shape or ()),
            weight_tensor_suffix=cop.weight_tensor_suffix,
        ),
        layout=LayoutContract(
            carries_recurrent_state=cop.carries_recurrent_state,
            couples_on=tuple(cop.couples_on),
        ),
        formula=cop.formula,
        description=cop.description,
    )


def weight_shape_of(op: str, declaration: Any,
                    dims: Optional[Dict[str, Any]]) -> Optional[tuple]:
    """The on-disk weight shape of a node carrying `declaration` with `dims`,
    or None.

    The join of two facts each owned elsewhere: the declaration carries the
    template (`OpSpec.weight_shape`, or a custom op's `weight_shape:`), the
    node supplies the resolved slot dims. Neither is the harness's, which is
    why input construction should read this rather than rebuild a weight out
    of the measurement scalars.

    `declaration` is what the leaf carries (`SpecIRNode.declaration`): a
    registered primitive, the spec's own custom op, or None for a node with
    no declaration (a fused span). Asking by name used to answer "no weight"
    for a spec-scoped op, which kept gpt-oss's four packed expert banks — the
    largest tensors in the model — out of every per-rank weight geometry.

    None for an op with no weight, and for a node whose dims resolve the
    template to a non-positive width. A custom op whose declaration does not
    build, or a template naming a dim the node does not bind, raises: the
    old `except Exception: return None` here read as "no weight" and dropped
    the tensor from every per-rank geometry.
    """
    if declaration is None or not dims:
        return None
    if isinstance(declaration, OpSpec):
        spec = declaration
    else:
        if not declaration.weight_shape:
            return None
        spec = build_custom_op_spec(op, declaration)
    template = spec.weight_shape
    if not template:
        return None
    shape = resolve_shape_template(template, dict(dims))
    if shape is None:
        return None
    return (*weight_leading_axes(spec, dims), *shape)
