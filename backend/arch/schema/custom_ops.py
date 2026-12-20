"""CustomOpSpec — agent-authored novel primitive ops declared in spec YAML."""
from __future__ import annotations

import re
from typing import Annotated, Any, Dict, FrozenSet, Mapping, Optional, Tuple

from pydantic import (AfterValidator, BaseModel, Field,
                      SerializerFunctionWrapHandler, TypeAdapter,
                      model_serializer, model_validator)

# Authoritative op lookup lives with the op registry (`backend.arch.ops`) so
# `eval` consumers resolve ops without importing `schema`. Re-exported here
# (and via `backend.arch.schema`) for schema-side callers.
from backend.arch.ops import OpDeclaration as OpDeclaration
from backend.arch.ops import resolve_op_declaration as resolve_op_declaration
from backend.arch.op_contract import (
    AXIS_USE_CATEGORIES as AXIS_USE_CATEGORIES,
)
from backend.arch.op_contract import (
    AxisUseDecl as AxisUseDecl,
    EdgeContract as EdgeContract,
    declaration_contract_gap,
    frozen_mapping,
    declared_input_kind,
    declared_input_usage,
    completed_output_kind,
    recurrent_declaration_gap,
    resolve_declared_output_kind,
    unnamed_label_gap,
)


def check_custom_op_collisions(custom_ops: Optional[Mapping[str, Any]]) -> None:
    """Reject any `custom_ops` key that shadows a registered primitive.

    `OP_REGISTRY` is the unique authority for registered primitive names.
    Calling this before parsing/validating `BlockGraph` nodes ensures a
    colliding spec sees the authoritative collision error rather than a
    downstream `BlockGraph` error (such as missing required `dim:` bindings
    on the registered primitive).
    """
    if custom_ops is None:
        return
    if not isinstance(custom_ops, Mapping):
        raise ValueError(
            "custom_ops must be a mapping of op name -> CustomOpSpec, "
            f"got {type(custom_ops).__name__}"
        )
    if not custom_ops:
        return
    from backend.arch.ops import OP_REGISTRY
    collisions = sorted(set(custom_ops).intersection(OP_REGISTRY))
    if collisions:
        raise ValueError(
            f"custom_ops shadows registered primitive(s) {collisions}. "
            "Registered op names are global language keywords and cannot "
            "be overridden by one spec; either remove the YAML custom_ops "
            "entry and use the registered primitive (binding its required "
            "dims:) or choose a novel custom-op name that is not in "
            "OP_REGISTRY.")

class CustomOpSpec(BaseModel):
    """Agent-authored novel primitive op, declared in spec YAML.

    Scoped to the enclosing ArchSpec or standalone component: `OP_REGISTRY` is
    the sole authority for registered primitive names, so `custom_ops` may only
    declare novel op names not present in `backend.arch.ops.OP_REGISTRY`
    (colliding names are rejected at parse/validation time). Use this when a
    model introduces a compute primitive not representable by existing
    registered ops — declare it here rather than touching Python. Once
    reviewed, it can be promoted to `ops.py::register_op` for library-wide
    reuse.

    This declares exactly what `custom_op_projection.build_custom_op_spec()`
    needs to CONSTRUCT an `ops.OpSpec` — not a field-level copy of one. An
    op's declaration vocabulary and cross-field rules have a single home
    (`op_contract`); what an author writes here are
    its inputs, and the registration flow supplies the rest. A behavior an
    author cannot express in these fields is a behavior that belongs in
    `ops.py`, where it can carry a DimMap or ring-attention
    `internal_comm` that made it inexpressible in the first place.

    Fields:
      flops     — SymPy expression over bound dims (B, S, and spec dims).
      params    — SymPy expression; "0" for param-less ops.
      signature — Ordered map of operand_name -> shape list. Declares the op's
                  arity (checked against every call site's `in:`) and each
                  operand's shape; the engine's positional input shapes are
                  this map's values, in order.
      shape_kind — How the output shape derives from the inputs, from the
                  `ops.ShapeKind` taxonomy. The engine compiles it to the
                  same DimMap registered primitives use, so a custom op
                  participates in upstream-driven shape inference and gets
                  the same coverage from validate_spec's cross-input
                  consistency check.
      input_usages — Whether each signature operand is a value or shape
                  metadata, from `ops.OpSpec.input_usages`.
      input_kinds — What each signature operand carries, from
                  `ops.OpSpec.input_kinds`.
      preserving_sources — Signature positions that are declared preserving
                  sources.
      output_kind — What a non-preserving op's main output carries. The
                  default is an activation; a preserving view leaves it unset.
      preserves_input_kind — Whether a view keeps the edge concept arriving at
                  its one declared preserving source.
      formula   — One-line math description shown in the node UI.
      description — Why this can't decompose into existing primitives.
    """
    model_config = {"extra": "forbid", "frozen": True}

    flops: str = "0"
    params: str = "0"
    signature: Dict[str, Tuple[Any, ...]]
    formula: str = ""
    description: str = ""
    shape_kind: str
    out_key: Optional[str] = None
    axis_locked: Optional[int] = None
    # Multi-output port specifications. Each entry maps a port name to a SHAPE
    # TEMPLATE — list of dim symbol names, e.g.
    # `[B, s_ctx, n_hidden_copies, n_hidden_copies]`.
    # Downstream nodes reference secondary outputs as `<node>.<port>`,
    # disambiguated against `secondary_outputs` keys at load time. Empty
    # (default) means single-output (referenced as bare `<node>` or
    # `<node>.out`). The main `out` port still comes from `shape_kind`.
    secondary_outputs: Dict[str, Tuple[Any, ...]] = {}
    # What each secondary output port carries. The keys must be exactly the
    # `secondary_outputs` keys; an omitted port is not silently activation.
    secondary_output_kinds: Dict[str, str] = Field(
        default={}, exclude_if=lambda kinds: not kinds)
    # The op is a recurrence streaming a state across decode steps — see
    # `ops.OpSpec.carries_recurrent_state`. Reachable from YAML because a
    # component may implement its recurrence with a custom op, and every node
    # running one must be named as a `state:` entry's `carrier:`.
    # `gla_simple_recurrence` is one.
    carries_recurrent_state: bool = False
    # What each operand IS TO THE OP, aligned with the signature's operand
    # order — see `ops.OpSpec.input_roles`. Reachable from YAML because a
    # custom op can be the attention core itself (GLA's recurrence reads a
    # query, keys and values), and a reader of the graph — the fusion
    # matcher telling Q's rope from K's — finds the operand a node feeds by
    # the role the core declares for it. None at a position that plays no
    # part a reader tells apart; the whole field None for an op that is no
    # anchor. Left out of the dump when undeclared, so declaring it on one op
    # does not change the serialized form of every other.
    input_roles: Optional[Tuple[Optional[str], ...]] = Field(
        default=None, exclude_if=lambda roles: roles is None)
    # How each operand is used, aligned with the signature's operand order —
    # see `ops.OpSpec.input_usages`. `value` is the default; `shape` says an
    # operand is metadata about a value tensor rather than the tensor the op
    # re-indexes. Like `input_roles`, this is a per-position declaration a
    # reader of the graph can rely on; unlike a role it does not make the op
    # an anchor.
    input_usages: Optional[Tuple[str, ...]] = Field(
        default=None, exclude_if=lambda usages: usages is None)
    # What each operand carries on its edge — see `ops.OpSpec.input_kinds`.
    # `activation` is the default; a custom lookup can declare that an
    # operand is `tokens`, or a custom selection that it is a `mask`.
    input_kinds: Optional[Tuple[str, ...]] = Field(
        default=None, exclude_if=lambda kinds: kinds is None)
    # Signature positions carrying the preserving-source concept — see
    # `ops.OpSpec.preserving_sources`. A custom view names exactly one when
    # it declares `preserves_input_kind`; a custom attention kernel may name
    # its K / V slots when they read either live activations or cache rows.
    preserving_sources: Optional[Tuple[int, ...]] = Field(
        default=None, exclude_if=lambda sources: sources is None)
    # The static main-output kind for a non-preserving op. Most custom ops
    # write activations; a preserving view leaves this unset and follows its
    # declared source.
    output_kind: Optional[str] = Field(
        default=None,
        exclude_if=lambda kind: kind is None or kind == "activation")
    # A custom row-padding / row-stripping view can preserve the kind of its
    # concept arriving at its declared preserving source, as `pad_rows` does.
    # The source is stated with `preserving_sources`; usage, roles, and gather
    # laws do not select it implicitly.
    preserves_input_kind: bool = False
    # The shape labels this op is NOT separable along — see
    # `ops.OpSpec.couples_on`, whose three states this inherits exactly.
    # Reachable from YAML because a custom op is a first-class primitive and
    # only its author knows what it reduces, joins or re-partitions. An empty
    # list explicitly declares a fully separable op.
    #
    # The names are the `signature:` keys' SHAPE LABELS, the same vocabulary
    # a registered op's `shape_in` uses — `In` for an op declaring
    # `x: [B, s_ctx, In]`, not `x`.
    couples_on: Tuple[str, ...]
    # On-disk weight-tensor-name suffix. Default `.weight` matches
    # nn.Linear / nn.Embedding storage; empty `""` matches naked
    # nn.Parameter idiom (no `.weight` suffix on the checkpoint
    # tensor). Used by `spec_tree.ir_to_leaf` when the custom op
    # also declares a weight (rare — most custom ops are zero-param
    # algorithmic kernels).
    weight_tensor_suffix: str = ".weight"
    # On-disk weight tensor shape as a dim-name template. Set ONLY for
    # weight-bearing custom ops whose geometry is not the default `(out, in)`
    # linear — e.g. `[d_head]` for a norm scale, `[n_vocab, d_model]` for an embedding.
    # Resolved against the node's dims.
    weight_shape: Optional[Tuple[Any, ...]] = None
    # How the op couples along each axis in `couples_on`, for the layout
    # walk. Declared by the author for the recurrent and geometry families;
    # for the linear family (a `[Out, In]` weight) it is derived — the in
    # axis contracts by sum, like every linear — and must not be repeated.
    axis_use: Dict[str, AxisUseDecl] = {}
    # Whether `signature:` states exact binding operand ranks and shared-axis
    # identities (see `ops.OpSpec.input_rank_is_exact`), rather than an
    # illustrative template. Only the op's author can say which; defaults to
    # False (left out of the dump when False via
    # `_omit_default_input_rank_is_exact` so existing specs' serialized form
    # stays unchanged across Pydantic 2.5+). Incompatible with
    # `shape_kind: broadcast` or an empty operand template.
    input_rank_is_exact: bool = False

    @model_serializer(mode="wrap")
    def _omit_default_input_rank_is_exact(
        self, handler: SerializerFunctionWrapHandler
    ) -> Dict[str, Any]:
        """Omit fields whose `exclude_if` says the value is not a declared
        fact (the normalizer's `activation` default, unset lists, defaults
        a reader can re-derive) from dumps."""
        data = handler(self)
        if not isinstance(data, dict):
            return data
        for name in list(data):
            extra = (type(self).model_fields[name].json_schema_extra or {})
            exclude_if = extra.get("exclude_if")
            if exclude_if is not None and exclude_if(data[name]):
                del data[name]
        if not self.input_rank_is_exact:
            data.pop("input_rank_is_exact", None)
        return data

    # --- OpView totalisation -------------------------------------------------
    # A custom op is a YAML-declared compute kernel: no Python lambdas, no
    # TensorDecl list. These six attributes that OpSpec carries are absent by
    # construction. Expose their honest custom-op values as read-only
    # @property (NOT fields) so a YAML author still cannot set them
    # (`extra="forbid"` rejects the keys) and they never enter `model_dump`
    # (keeping the calibration spec-hash stable). Each mirrors what OpRef's own
    # `if self._custom:` methods already returned.
    @property
    def edge(self) -> EdgeContract:
        """The shared edge-contract view of this custom op's edge fields.

        Exposed as a read-only `@property` (not a Pydantic field) so the YAML
        authoring schema and `model_dump()` stay unchanged while `op_contract`
        reads both primitive `OpSpec` and `CustomOpSpec` through one explicit
        value object instead of `getattr(...)`.
        """
        return EdgeContract(
            input_kinds=(
                () if self.input_kinds is None else tuple(self.input_kinds)),
            input_usages=(
                () if self.input_usages is None else tuple(self.input_usages)),
            input_roles=(
                () if self.input_roles is None else tuple(self.input_roles)),
            preserving_sources=(
                () if self.preserving_sources is None
                else self.preserving_sources),
            output_kind=self.output_kind,
            preserves_input_kind=self.preserves_input_kind,
            secondary_outputs=self.secondary_outputs,
            secondary_output_kinds=self.secondary_output_kinds,
            gather_source=None,
        )

    @property
    def is_view_op(self) -> bool:
        return False  # a custom op is never a view op (op_ref documents this)

    @property
    def is_buffer(self) -> bool:
        return False  # a compute kernel, never a precomputed buffer

    @property
    def implicit_score_scale(self) -> bool:
        return False  # a YAML op states its formula in `formula:`; the
                      # implicit 1/√d_head is `attention_score`'s declaration
                      # alone, and no custom op is that score

    @property
    def processor_step(self) -> Optional[str]:
        return None  # a compute kernel, never a step of a media processor

    @property
    def tensors(self) -> Tuple:
        return ()  # weights are declared via weight_shape, not a TensorDecl list

    @property
    def operand_shapes(self) -> Tuple[Tuple[Any, ...], ...]:
        """Each operand's declared axis labels, in call order — the
        `signature:` values. The same question `OpSpec.operand_shapes`
        answers in its own encoding, so a law reading a declaration to find
        an axis it must place asks one attribute whichever kind it was
        handed."""
        return tuple(tuple(shape) for shape in self.signature.values())

    @property
    def shape_in(self) -> Tuple:
        """The axis labels of the op's FIRST operand, the vocabulary
        `couples_on` names (see its own note above). A registered op states
        these as `OpSpec.shape_in`; a YAML op states them as its first
        `signature:` entry, and a reader of either asks one attribute rather
        than probing for two."""
        operands = self.operand_shapes
        return operands[0] if operands else ()

    @property
    def declared_forms(self) -> Tuple[Tuple[Tuple[Any, ...], ...], ...]:
        """The one form a YAML op accepts — its `signature:`.

        The same question `OpSpec.declared_forms` answers, so the reader that
        chooses which form describes a node (`signature_for`) asks one
        attribute whichever kind it was handed. That reader used to ask
        `shape_in`, which is this op's FIRST OPERAND only, so a YAML op
        declaring three operands was described by a form naming one, and a
        law reading the third operand's axes off it found none.

        This REPLACES an `alt_shape_in -> ()` here. A YAML op has no
        alternate-rank form, and so long as it answered that question a
        reader could still write `(spec.shape_in, *spec.alt_shape_in)`, which
        typechecks, runs, and names one operand of a YAML op that declared
        several. The alternates are an `OpSpec` field, read there by
        `OpSpec.declared_forms`; they are not a question to ask a
        declaration.
        """
        operands = self.operand_shapes
        return (operands,) if operands else ()

    @property
    def permute_to(self) -> Optional[Tuple[int, ...]]:
        return None  # not a permute-axes op

    @property
    def linear_labels(self) -> Optional[Tuple[str, str]]:
        """`(out, in)` when the op is a linear map — `x[..., in] -> [..., out]`
        with a stored `[out, in]` weight — else None. The output label is
        `out_key` under the axis rewrite that puts it there; the weight is
        either declared `weight_shape: [out, in]` or the default `(out, in)`
        geometry a weight-bearing op with no `weight_shape` gets, whose in
        axis is the operand's last label. A 2-D weight alone is not enough:
        an embedding table is `[V, d]` and a lookup, not a contraction."""
        if self.shape_kind != "axis_replace" or self.out_key is None:
            return None
        out = str(self.out_key)
        shape = tuple(str(x) for x in (self.weight_shape or ()))
        if shape:
            return (out, shape[1]) if len(shape) == 2 and shape[0] == out else None
        if str(self.params or "0").strip() == "0" or len(self.signature) != 1:
            return None
        operand = next(iter(self.signature.values()))
        return (out, str(operand[-1])) if operand else None

    @property
    def is_linear_map(self) -> bool:
        return self.linear_labels is not None

    @property
    def layout_family(self) -> str:
        """Which layout law the op follows, from what it declares: a linear
        map (`is_linear_map`); a recurrent state makes it `recurrent`;
        anything else is `geometry`, whose coupling only its author's
        `axis_use` can state.

        The family names the law, and the law reads the rest of this
        declaration — how many operands, their shapes, which of their axes
        the recurrence streams a state along — rather than assuming one
        shape. `_recurrent_declaration_is_complete` refuses here what the
        law could not place, so a declaration gets an answer at load rather
        than an exception in the middle of a walk."""
        if self.is_linear_map:
            return "linear"
        if self.carries_recurrent_state:
            return "recurrent"
        return "geometry"

    def layout_axis_use(self) -> Dict[str, AxisUseDecl]:
        """The op's axis tags: derived for the linear family, declared
        otherwise. One query, whichever family."""
        labels = self.linear_labels
        if labels is not None:
            return {labels[1]: AxisUseDecl(category="contract", param="sum")}
        return dict(self.axis_use)

    # Shape kinds an author can reach from YAML. EXPLICIT and SOURCE need a
    # DimMap in `ops.py`, which a YAML declaration cannot supply.
    _YAML_SHAPE_KINDS = (
        "preserve", "broadcast", "axis_replace", "axis_select",
        "axis_concat", "permute", "contract",
    )

    @model_validator(mode="after")
    def _validate_shape_kind(self) -> "CustomOpSpec":
        if self.shape_kind not in self._YAML_SHAPE_KINDS:
            raise ValueError(
                f"CustomOpSpec: `shape_kind={self.shape_kind!r}` is not one of "
                f"{list(self._YAML_SHAPE_KINDS)}. `explicit` / `source` "
                f"need a DimMap in `ops.py::register_op`, not a YAML "
                f"declaration."
            )
        # Both axis rewrites need the named dim that supplies the new extent
        # (directly for axis_replace, as an upper bound for axis_select).
        if self.shape_kind in ("axis_replace", "axis_select") and self.out_key is None:
            raise ValueError(
                f"CustomOpSpec: shape_kind={self.shape_kind} requires "
                "`out_key` (the dim name whose resolved value becomes "
                "the new axis size or selection bound)."
            )
        return self

    @model_validator(mode="after")
    def _validate_signature(self) -> "CustomOpSpec":
        if not self.signature:
            raise ValueError(
                "CustomOpSpec: `signature` is required — an op's arity and "
                "its operands' shapes are facts only the author knows, and "
                "call-site `in:` lists are checked against them."
            )
        if len(self.couples_on) != len(set(self.couples_on)):
            raise ValueError(
                "CustomOpSpec.couples_on must not contain duplicate labels")
        gap = unnamed_label_gap(self.operand_shapes, self.couples_on,
                                "CustomOpSpec.couples_on references")
        if gap is not None:
            raise ValueError(gap)
        if not self.description.strip():
            raise ValueError(
                "CustomOpSpec.description must explain why the op cannot be "
                "decomposed into registered primitives")
        object.__setattr__(
            self, "output_kind", completed_output_kind(self))
        gap = declaration_contract_gap(
            self, where="CustomOpSpec: ", field_prefix="CustomOpSpec.")
        if gap is not None:
            raise ValueError(gap)
        if self.input_rank_is_exact:
            if self.shape_kind == "broadcast":
                raise ValueError(
                    "CustomOpSpec: `input_rank_is_exact=True` is incompatible "
                    "with `shape_kind='broadcast'` (broadcast allows "
                    "lower-rank and unit-extent operands)")
            if any(not s for s in self.signature.values()):
                raise ValueError(
                    "CustomOpSpec: `input_rank_is_exact=True` requires every "
                    "operand in `signature` to declare a non-empty shape")
        return self

    @model_validator(mode="after")
    def _axis_use_matches_coupling(self) -> "CustomOpSpec":
        labels = self.linear_labels
        if labels is not None:
            if self.axis_use:
                raise ValueError(
                    "CustomOpSpec: a custom op applying a `[out, in]` weight is "
                    "a linear map; its axis_use is derived (in contracts by "
                    "sum) and must not be declared")
            expected = {labels[1]}
        else:
            expected = set(self.axis_use)
        if set(self.couples_on) != expected:
            raise ValueError(
                f"CustomOpSpec: couples_on {sorted(self.couples_on)} must name "
                f"exactly the tagged axes {sorted(expected)} — every coupled "
                "axis says HOW it couples (axis_use), and no untagged axis "
                "couples")
        return self

    @model_validator(mode="after")
    def _recurrent_declaration_is_complete(self) -> "CustomOpSpec":
        """A recurrence declares what its layout law reads off it.

        The same rule an op proposal's `OpSpec` answers at registration —
        asked here because this side's family is DERIVED from
        `carries_recurrent_state`, so until now a YAML recurrence could
        enter the family having said nothing about which axes it streams a
        state along, and meet the law 400 lines into a walk instead.

        It is one rule per family, and this side has three families, so the
        answer depends on `layout_family`: that is why the gap is asked for
        the family rather than for the flag.
        """
        gap = recurrent_declaration_gap(
            self.layout_family, self.carries_recurrent_state, self.axis_use)
        if gap is not None:
            raise ValueError(f"CustomOpSpec: {gap}")
        return self

    @model_validator(mode="after")
    def _freeze_nested_declaration_maps(self) -> "CustomOpSpec":
        """A frozen model that still owns mutable dicts shares its fields
        with whoever reaches into them; the signature and the secondary /
        axis maps are facts every consumer reads, so they go read-only
        after the declaration contract has checked them."""
        for name in ("signature", "secondary_outputs",
                     "secondary_output_kinds", "axis_use"):
            value = getattr(self, name)
            object.__setattr__(self, name, frozen_mapping(value))
        return self

    def model_copy(self, *, update=None, deep=False):
        """Copy through validation so updated declarations stay immutable.

        Pydantic's default ``model_copy(update=...)`` bypasses validators;
        an updated nested map would come back as an ordinary dict.  A copy
        that changes a declaration is a new declaration, so it enters the
        same construction contract as every other declaration.
        """
        if update:
            values = self.model_dump(mode="python")
            values.update(update)
            return type(self).model_validate(values)
        return super().model_copy(update=update, deep=deep)

    def arity(self) -> int:
        """Number of inputs this op expects — the signature's length.

        Used by ArchSpec validation to check call-site `in:` length.
        """
        return len(self.signature)

    def input_kind(self, position: int) -> str:
        """The edge kind operand `position` carries, activation by default."""
        return declared_input_kind(self, position)

    def input_usage(self, position: int) -> str:
        """Whether operand `position` is a value or shape metadata."""
        return declared_input_usage(self, position)

    def produced_kind(self, input_kind: str) -> str:
        """The main output's kind, following the selected value operand."""
        return resolve_declared_output_kind(
            self, lambda _position: input_kind, where="CustomOpSpec")

    def declared_param_names(self) -> FrozenSet[str]:
        """Every dim parameter name this custom op's own declaration reads:
        identifiers occurring in `flops`, `params`, `signature`,
        `weight_shape`, `out_key`, and `secondary_outputs` (function calls
        like `Min(...)` excluded).

        Call-site `dims:` keys on a custom-op node must belong to this set so
        a mistyped or leftover ghost key (e.g. `d_model: n_heads` when the op
        declares `H`) is rejected at load rather than silently masked by
        positional arrival binding in `eval/flops.py`.
        """
        expr_name = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(\()?")
        names: set[str] = set()

        def _collect(text: Any) -> None:
            if text is None:
                return
            for match in expr_name.finditer(str(text)):
                if not match.group(2):
                    names.add(match.group(1))

        _collect(self.flops)
        _collect(self.params)
        for shape in (self.signature or {}).values():
            for axis in shape:
                if isinstance(axis, str):
                    _collect(axis)
        for axis in (self.weight_shape or ()):
            if isinstance(axis, str):
                _collect(axis)
        if self.out_key:
            _collect(self.out_key)
        for shape in (self.secondary_outputs or {}).values():
            for axis in shape:
                if isinstance(axis, str):
                    _collect(axis)
        for decl in (self.axis_use or {}).values():
            if decl.category == "window" and decl.param:
                _collect(decl.param)
        return frozenset(names)


def check_custom_op_callsite_dims(
    op_name: str,
    cop: CustomOpSpec,
    dims: Optional[Mapping[str, Any]],
    *,
    dim: Optional[Any] = None,
    where: str,
) -> None:
    """Reject undeclared ghost keys in a custom-op call site's `dims:` / `dim:`.

    A custom op only reads the parameter names its own declaration mentions
    (`cop.declared_param_names()`). Binding any other key (such as
    `d_model: n_heads` on an op whose signature/flops declare `H`) is dead
    or mistyped configuration that positional FLOPs binding would silently
    mask.
    """
    provided = set((dims or {}).keys())
    if dim is not None:
        provided.add("dim")
    if not provided:
        return
    allowed = cop.declared_param_names()
    ghost = sorted(provided - allowed)
    if ghost:
        raise ValueError(
            f"{where} calls custom_op {op_name!r} with undeclared dim "
            f"key(s) {ghost}; {op_name!r} only declares parameters "
            f"{sorted(allowed)}. Remove the unused key(s) or bind the "
            f"parameter name declared in the custom_op's signature / "
            f"flops / params / weight_shape / out_key."
        )


def _validate_custom_ops_ownership(
    custom_ops: Dict[str, CustomOpSpec],
) -> Dict[str, CustomOpSpec]:
    check_custom_op_collisions(custom_ops)
    return custom_ops


#: Single Pydantic field type for `custom_ops:` declaration tables.
#: Validates `Dict[str, CustomOpSpec]` first, then rejects any key that
#: shadows a registered primitive in `OP_REGISTRY`.
CustomOpsTable = Annotated[
    Dict[str, CustomOpSpec],
    AfterValidator(_validate_custom_ops_ownership),
]
_CUSTOM_OPS_DICT_ADAPTER: TypeAdapter[Dict[str, CustomOpSpec]] = TypeAdapter(
    Dict[str, CustomOpSpec]
)


def parse_custom_ops(raw: Any) -> Dict[str, CustomOpSpec]:
    """Parse and validate a raw `custom_ops:` table through the single
    schema + `OP_REGISTRY` ownership gate.

    `None` (absent or empty YAML key) yields `{}`. Non-mappings raise
    `ValueError`. Each entry is validated as a `CustomOpSpec` before
    `OP_REGISTRY` collision checking runs, so malformed entries report
    schema/type errors instead of being masked as collisions.
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(
            "custom_ops must be a mapping of op name -> CustomOpSpec, "
            f"got {type(raw).__name__}"
        )
    parsed = _CUSTOM_OPS_DICT_ADAPTER.validate_python(raw)
    check_custom_op_collisions(parsed)
    return parsed
