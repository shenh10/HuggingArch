"""The wire contracts for the dicts rendering hands the frontend.

`backend.operands` already owns the operand object.  This module owns the
three envelopes around it: the Inspector's block graph, the architecture
overview, and the model-config panel.  The public builders validate their
return values against these declarations, so an IR change that introduces a
new field is a build error until the projection says whether the frontend
receives it.  Unknown fields are errors, not silently passed-through IR.

The same node/edge contract also covers the inference serving graph
(`serialize_post_tree`): that graph reuses `NodeBuilder`, then adds its own
presentational fields (block-stack counts, fused markers, derived groups).
Frontend-only synthetic fields (for example `routeTo`, `tone`, and hover
HTML) deliberately have no place here.
"""
from __future__ import annotations

from collections.abc import Mapping as AbcMapping
from functools import lru_cache
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Required,
    Tuple,
    TypedDict,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from pydantic import TypeAdapter

from backend import operands
from backend.arch.op_contract import EDGE_KIND_VOCABULARY


Number = Union[int, float]
Scalar = Union[int, float, str, None]
OperandProjection = operands.Operand


class ProjectionContractError(ValueError):
    """A rendered payload does not match its declared frontend projection."""


# -- Block / serving graph ---------------------------------------------------


class DeclarationCardProjection(TypedDict):
    """The wire-safe identity a graph diff can compare across the API."""

    identity: str
    sigma: Tuple[
        str,
        Optional[str],
        Tuple[Union[int, str], ...],
        bool,
        Tuple[Optional[str], ...],
        Tuple[str, ...],
        Tuple[Optional[str], ...],
        bool,
        bool,
        bool,
        Optional[str],
        bool,
        Tuple[Tuple[str, str, str], ...],
    ]
    view: bool


class KVWriteProjection(TypedDict):
    ref: str
    tensor: str
    family: Optional[str]
    display: Optional[str]
    dtype: str
    recurrent: bool
    bytes_per_position: Optional[Number]
    stored: str
    bytes_per_request: Optional[Number]
    cache_len: Optional[int]
    batch: Optional[int]


class KVReadProjection(TypedDict):
    ref: str
    tensor: str
    family: Optional[str]
    display: Optional[str]
    dtype: str
    recurrent: bool
    bytes_per_position: Optional[Number]
    read: str
    bytes_per_request: Optional[Number]
    bytes_per_step: Optional[Number]
    cache_len: Optional[int]
    batch: Optional[int]


class KVReadTermProjection(TypedDict):
    law: str
    bytes_per_token: Optional[Number]


class KVProjection(TypedDict):
    writes: List[KVWriteProjection]
    reads: List[KVReadProjection]
    write_bytes_per_token: Optional[Number]
    state_bytes_per_request: Optional[Number]
    read_bytes_per_token: Optional[Number]
    read_terms: List[KVReadTermProjection]
    read_bytes_per_step: Optional[Number]
    cache_len: Optional[int]
    batch: Optional[int]


class AbsorbedParamProjection(TypedDict, total=False):
    id: Required[str]
    label: Required[str]
    tensor_name: Required[Optional[str]]
    op: Required[str]
    detail: str
    tensor_out: str
    weight_dtype: str
    weight_dtype_bytes: Number
    weight_bytes: Number
    _matched_tensor: str
    params: Number


class L1TotalsProjection(TypedDict):
    flops: Optional[int]
    params: Optional[int]
    weight_bytes: Optional[int]


class L1BoxProjection(TypedDict):
    id: str
    members: List[str]
    flops: Optional[int]
    params: Optional[int]
    weight_bytes: Optional[int]
    ops: Dict[str, int]
    flops_symbolic: Optional[str]
    flops_is_law: bool
    label: str
    rank: int
    kv: Optional[KVProjection]


class L1Projection(TypedDict):
    available: bool
    reason: Optional[str]
    boxes: List[L1BoxProjection]
    node_box: Dict[str, str]
    totals: L1TotalsProjection
    core: Optional[str]
    other_merges: bool


class BlockEdgeProjection(TypedDict, total=False):
    id: Required[str]
    src: Required[str]
    dst: Required[str]
    tensor: Required[str]
    shape: Required[str]
    port_label: str
    # Open at the wire: a new backend kind must not require a frontend edit.
    kind: Required[str]
    src_port: str
    via: str


class BlockNodeProjection(TypedDict, total=False):
    id: Required[str]
    op: Required[str]
    label: Required[str]
    style: Required[str]
    operands: Required[List[OperandProjection]]

    uid: int
    role: Optional[str]
    tensor_name: str
    declaration: Optional[DeclarationCardProjection]
    op_formula: str
    op_description: str
    op_formula_derived: str
    detail: str
    detail_full: str
    subtitle: str
    expandable: bool
    custom_op: bool
    tensor_in: str
    tensor_out: str
    tensor_in_full: str
    tensor_out_full: str
    tensor_in_symbolic: str
    tensor_out_symbolic: str
    tensor_outs: Dict[str, str]
    has_bias: bool
    weight_dtype: str
    weight_dtype_bytes: Number
    weight_bytes: Number
    _matched_tensor: str
    params: Number
    storage_bytes: int
    flops: Number
    flops_symbolic: str
    flops_law: str
    flops_values: str
    params_symbolic: str
    params_values: str
    act_dtype_bytes: Number
    out_bytes: Number
    access_bytes: Number
    arithmetic_intensity: Optional[Number]
    absorbed_params: List[AbsorbedParamProjection]
    kv: KVProjection
    children: List["BlockNodeProjection"]
    child_edges: List[BlockEdgeProjection]
    is_source: bool
    repeat: int
    active: int
    badge: str
    stream_writes: List[str]
    output_port: str
    formal: int
    count: int
    aux_kind: Optional[str]
    is_moe: bool
    fused: str
    derived_group: "DerivedGroupProjection"
    derived_groups: "DerivedGroupsProjection"
    hover: str
    l1: L1Projection


class BlockGraphEntryProjection(TypedDict):
    inputs: List[str]
    outputs: List[str]
    reads: List[str]
    nodes: List[BlockNodeProjection]
    edges: List[BlockEdgeProjection]
    template: str
    params: Dict[str, str]


BlockGraphProjection = Dict[str, BlockGraphEntryProjection]


class DeclarationIdentityProjection(TypedDict):
    layer_path: List[int]
    assignment_index: Optional[int]
    base_template: str


class DerivedDeclarationProjection(DeclarationIdentityProjection):
    stream: str
    axis: str


class DerivedHistogramProjection(TypedDict):
    visible: int
    layers: int
    layer_indices: List[int]


class DerivedGroupProjection(TypedDict):
    base_template: str
    stream: str
    axis: str
    visible: int
    declaration: DeclarationIdentityProjection
    stack_name: str
    layer_indices: List[int]
    count: int


class DerivedGroupsProjection(TypedDict):
    declaration: DerivedDeclarationProjection
    histogram: List[DerivedHistogramProjection]
    layers: int


class StageProjection(TypedDict):
    pp: int
    rank: int
    layers: List[int]
    total_layers: int
    label: str


class ServingGraphProjection(TypedDict, total=False):
    nodes: Required[List[BlockNodeProjection]]
    edges: Required[List[BlockEdgeProjection]]
    stage: StageProjection


# -- Architecture overview ---------------------------------------------------


ArchStreamCellProjection = TypedDict(
    "ArchStreamCellProjection",
    {"layer": Required[int], "writes": Required[bool], "from": Union[int, str]},
    total=False,
)


class ArchStreamRowProjection(TypedDict):
    name: str
    cells: List[ArchStreamCellProjection]


class ArchStreamSourceProjection(TypedDict):
    declared: str
    reads: List[List[Union[int, str]]]


class ArchSlotProjection(TypedDict):
    slot: str
    component: str
    description: str


class ArchLayerProjection(TypedDict, total=False):
    id: str
    name: Required[str]
    type: Required[str]
    detail: str
    expandable: bool
    template: str
    description: str
    layers: List[int]
    variants: List["ArchLayerProjection"]
    slots: List[ArchSlotProjection]
    cycle_blocks: List["ArchLayerProjection"]
    cycle_count: int
    cycle_period: int
    cycle_layer_range: List[int]
    is_moe: bool
    stream_map: List[ArchStreamRowProjection]
    stream_produces: List[str]
    stream_reads: List[str]
    stream_windows: Dict[str, Union[int, str]]
    stream_sources: Dict[str, ArchStreamSourceProjection]


class ArchSectionProjection(TypedDict, total=False):
    id: str
    name: Required[str]
    type: Required[str]
    repeat: Required[int]
    sub_layers: Required[List[ArchLayerProjection]]


ArchitectureEdgeProjection = TypedDict(
    "ArchitectureEdgeProjection",
    {
        "from": Required[str],
        "to": Required[str],
        "kind": Required[Literal["data", "stream"]],
        "streams": List[str],
    },
    total=False,
)


class ArchitectureModelInputProjection(TypedDict):
    id: str
    name: str


class ArchitectureViewProjection(TypedDict):
    model_name: str
    subtitle: str
    badges: List[str]
    model_inputs: List[ArchitectureModelInputProjection]
    layers: List[ArchLayerProjection]
    extra_sections: List[ArchSectionProjection]
    edges: Optional[List[ArchitectureEdgeProjection]]
    summary_table: Dict[str, str]


# -- Model configuration -----------------------------------------------------


class ModelConfigFactProjection(TypedDict):
    symbol: str
    value: Number
    config: Optional[str]


class ModelConfigFamilyProjection(TypedDict):
    name: str
    layers: int
    dims: List[ModelConfigFactProjection]


class ModelConfigSwaProjection(TypedDict):
    num_heads: Number
    num_kv_heads: Optional[Number]
    head_dim: Optional[Number]
    v_head_dim: Optional[Number]
    rope_theta: Optional[Scalar]


class ModelConfigAttentionProjection(TypedDict, total=False):
    type: Required[Optional[str]]
    families: List[ModelConfigFamilyProjection]
    model_dims: List[ModelConfigFactProjection]
    rope_theta: Scalar
    rope_scaling: str
    sliding_window: int
    swa: ModelConfigSwaProjection


class ModelConfigFfnProjection(TypedDict, total=False):
    type: Required[Optional[str]]
    intermediate_size: Required[Optional[Number]]
    activation: Required[Optional[str]]
    num_experts: Optional[Number]
    top_k: Optional[Number]
    shared_experts: Number
    moe_intermediate_size: Optional[Number]
    dense_layers: List[int]
    mtp_layers: int


class ModelConfigNormProjection(TypedDict):
    type: str
    eps: Scalar


class ModelConfigDimProjection(TypedDict):
    field: str
    symbol: str
    value: int


class ModelConfigBlockTypeProjection(TypedDict):
    template: str
    label: str
    count: int
    attention_type: Optional[str]
    ffn_type: Optional[str]


class ModelConfigProjection(TypedDict, total=False):
    model_type: Required[str]
    model_class: Required[Optional[str]]
    total_params: Required[Number]
    total_active_params: Required[Optional[Number]]
    precision: Required[Optional[str]]
    tied_weight: Required[Optional[bool]]
    max_position_embeddings: Required[Optional[int]]
    dims: Required[Dict[str, int]]
    config_dims: Required[List[ModelConfigDimProjection]]
    attention: Required[ModelConfigAttentionProjection]
    ffn: Required[ModelConfigFfnProjection]
    norm: Required[ModelConfigNormProjection]
    block_types: List[ModelConfigBlockTypeProjection]


# -- Validation --------------------------------------------------------------


_BLOCK_GRAPH_ADAPTER: TypeAdapter[BlockGraphProjection] = TypeAdapter(
    BlockGraphProjection
)
_SERVING_GRAPH_ADAPTER: TypeAdapter[ServingGraphProjection] = TypeAdapter(
    ServingGraphProjection
)
_ARCHITECTURE_VIEW_ADAPTER: TypeAdapter[ArchitectureViewProjection] = TypeAdapter(
    ArchitectureViewProjection
)
_MODEL_CONFIG_ADAPTER: TypeAdapter[ModelConfigProjection] = TypeAdapter(
    ModelConfigProjection
)


@lru_cache(maxsize=None)
def _hints(schema: Any) -> Dict[str, Any]:
    return get_type_hints(schema)


def _matches_container(value: Any, expected: Any) -> bool:
    """Whether `value` has the container shape `expected` describes.

    This is deliberately shallow: Pydantic owns full type validation.  The
    key walk only needs to know which union branch to follow so it can find
    nested TypedDicts and reject their undeclared fields.
    """
    if expected is Any or expected is object:
        return False
    if is_typeddict(expected):
        return isinstance(value, AbcMapping)
    origin = get_origin(expected)
    if origin in (list, tuple):
        return isinstance(value, (list, tuple))
    if origin in (dict, Mapping) or origin is AbcMapping:
        return isinstance(value, AbcMapping)
    return False


def _undeclared_keys(
    value: Any,
    expected: Any,
    path: str,
    errors: List[str],
) -> None:
    """Collect missing/extra keys in every TypedDict reachable from `expected`."""
    if expected is Any or expected is object:
        return
    origin = get_origin(expected)
    if origin is Union:
        if value is None and type(None) in get_args(expected):
            return
        for branch in get_args(expected):
            if branch is not type(None) and _matches_container(value, branch):
                _undeclared_keys(value, branch, path, errors)
        return

    if is_typeddict(expected):
        if not isinstance(value, AbcMapping):
            return  # Pydantic reports the type error with its own context.
        declared = _hints(expected)
        required = set(getattr(expected, "__required_keys__", ()))
        errors.extend(
            f"{path}: undeclared field {key!r}"
            for key in sorted(set(value) - set(declared), key=str)
        )
        errors.extend(
            f"{path}: missing required field {key!r}"
            for key in sorted(required - set(value), key=str)
        )
        for key, field_type in declared.items():
            if key in value:
                _undeclared_keys(
                    value[key], field_type, f"{path}.{key}", errors
                )
        return

    if origin in (list, tuple):
        if isinstance(value, (list, tuple)):
            args = get_args(expected)
            if origin is tuple:
                # A homogeneous tuple keeps one element type; a fixed tuple
                # validates each position against its own type.
                for index, item in enumerate(value):
                    field_type = (
                        args[0] if len(args) == 2 and args[1] is Ellipsis
                        else args[index] if index < len(args)
                        else Any
                    )
                    _undeclared_keys(item, field_type, f"{path}[{index}]", errors)
            else:
                field_type = args[0] if args else Any
                for index, item in enumerate(value):
                    _undeclared_keys(item, field_type, f"{path}[{index}]", errors)
        return

    if (origin in (dict, Mapping) or origin is AbcMapping) and isinstance(
            value, AbcMapping):
        args = get_args(expected)
        field_type = args[1] if len(args) == 2 else Any
        for key in value:
            _undeclared_keys(value[key], field_type, f"{path}.{key!r}", errors)


def _validate(payload: Mapping[str, Any], schema: Any, adapter: TypeAdapter[Any],
              name: str) -> Mapping[str, Any]:
    errors: List[str] = []
    _undeclared_keys(payload, schema, name, errors)
    if errors:
        raise ProjectionContractError("; ".join(errors))
    try:
        return adapter.validate_python(payload, strict=True)
    except ValueError as exc:
        raise ProjectionContractError(f"{name}: {exc}") from exc


def _unknown_edge_kind(kind: Any, path: str, errors: List[str]) -> None:
    if kind is None:
        return
    if kind not in EDGE_KIND_VOCABULARY:
        errors.append(
            f"{path}: unknown edge kind {kind!r}; valid: "
            f"{sorted(EDGE_KIND_VOCABULARY)}")


def _check_edges(edges: Any, path: str, errors: List[str]) -> None:
    for index, edge in enumerate(edges):
        _unknown_edge_kind(
            edge.get("kind"), f"{path}[{index}].kind", errors)


def _check_nodes(nodes: Any, path: str, errors: List[str]) -> None:
    """One owner for the wire's value-level edge-kind contract.

    The walk is recursive because `BlockNodeProjection` nests: a node's
    `child_edges` carry the same wire edge contract as a graph's top-level
    `edges`, and a nested child's operands carry the same contract as its
    parent's.  A non-recursive check would only move the hole one level down.
    """
    for index, node in enumerate(nodes):
        node_path = f"{path}[{index}]"
        for operand_index, operand in enumerate(node.get("operands", ())):
            _unknown_edge_kind(
                operand.get("kind"),
                f"{node_path}.operands[{operand_index}].kind", errors)
        _check_edges(
            node.get("child_edges", ()),
            f"{node_path}.child_edges", errors)
        _check_nodes(
            node.get("children", ()), f"{node_path}.children", errors)


def _edge_kind_vocabulary_errors(
    payload: Mapping[str, Any], name: str) -> List[str]:
    """The wire is open in *shape* so a new kind needs no frontend edit, but
    closed in *value*: an unknown string at this boundary is a typo or an
    internal leak, not a new declaration (which joins `EdgeKind` and therefore
    this vocabulary first)."""
    errors: List[str] = []
    for graph_key, graph in payload.items():
        graph_path = f"{name}.{graph_key!r}"
        _check_edges(graph.get("edges", ()), f"{graph_path}.edges", errors)
        _check_nodes(graph.get("nodes", ()), f"{graph_path}.nodes", errors)
    return errors


def _serving_graph_edge_kind_errors(
    payload: Mapping[str, Any], name: str) -> List[str]:
    """The serving graph shares the wire's edge-kind value contract."""
    errors: List[str] = []
    _check_edges(payload.get("edges", ()), f"{name}.edges", errors)
    _check_nodes(payload.get("nodes", ()), f"{name}.nodes", errors)
    return errors


def validate_block_graph(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate one Inspector block-graph projection before it leaves rendering."""
    vocabulary_errors = _edge_kind_vocabulary_errors(payload, "block_graph")
    if vocabulary_errors:
        raise ProjectionContractError("; ".join(vocabulary_errors))
    return _validate(
        payload, BlockGraphProjection, _BLOCK_GRAPH_ADAPTER, "block_graph"
    )


def validate_serving_graph(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate one whole-model serving-graph projection."""
    vocabulary_errors = _serving_graph_edge_kind_errors(
        payload, "serving_graph")
    if vocabulary_errors:
        raise ProjectionContractError("; ".join(vocabulary_errors))
    return _validate(
        payload, ServingGraphProjection, _SERVING_GRAPH_ADAPTER, "serving_graph"
    )


def validate_architecture_view(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate the architecture overview before it leaves rendering."""
    return _validate(
        payload,
        ArchitectureViewProjection,
        _ARCHITECTURE_VIEW_ADAPTER,
        "architecture_view",
    )


def validate_model_config(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate the model-config panel before it leaves rendering."""
    return _validate(
        payload, ModelConfigProjection, _MODEL_CONFIG_ADAPTER, "model_config"
    )


__all__ = [
    "AbsorbedParamProjection",
    "ArchitectureViewProjection",
    "BlockGraphProjection",
    "BlockNodeProjection",
    "DeclarationCardProjection",
    "KVProjection",
    "ModelConfigProjection",
    "OperandProjection",
    "ProjectionContractError",
    "ServingGraphProjection",
    "validate_architecture_view",
    "validate_block_graph",
    "validate_model_config",
    "validate_serving_graph",
]
