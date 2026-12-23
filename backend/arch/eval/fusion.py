"""Fusion — the graph transform, and the only one there is.

What a fusion plan declares
---------------------------
`backend/inference/fusion_plans/*.yaml` names a fused op and the naive subgraph
it replaces, in one of two forms:

    chain     nodes: {add: {op: add, inputs: [external.x, external.residual]},
                      rmsnorm: {op: rmsnorm, inputs: [add.out]}}
    parallel  parallel: {op: linear, shared_inputs: [external.x], min_count: 2}

and an `io_mapping` from the fused op's operands to matched ports. The registry
is `extra="forbid"` and carries no cost arithmetic: cost preservation is the
`Cost.combine` law used when the cost layer crosses the rewrite.

So the transform produces a correspondence, not a result
--------------------------------------------------------
`Rewrite` says which old nodes each new node came from; every layer then crosses
with its OWN combine, which is the part a single synthesised result cannot
express:

    cost   Cost.combine     sums — a fused QKV does all three projections
    shape  Shape.combine    spans — reads the first's input, makes the last's output
    bytes  NOT a sum        flash attention exists precisely to avoid
                            materialising the score matrix, so the traffic of
                            the fused op is less than the traffic of its parts

That last row is why `rebase` takes the combine per layer instead of the
transform declaring one. A scheme that changes cost rather than preserving it
would have to say so; none of the seventeen do, which is the registry's own
stated design.

Ordering
--------
Fusion applies AFTER the walk, not before. The fused op's cost is defined by its
parts, so the parts have to be evaluated for it to exist at all — and there is
no op spec for `fused_add_rmsnorm` to evaluate directly. That is the opposite of
what a graph transform usually implies, and it follows from the registry
carrying no cost of its own.
"""

from __future__ import annotations

from backend.arch.axis_propagation import dim_map as dim_map
from backend.arch.ops import (
    OP_REGISTRY as OP_REGISTRY,
    ShapeKind as ShapeKind,
    attention_kernel as attention_kernel,
    repeats_input as repeats_input,
)
from dataclasses import dataclass as dataclass, field as field
from typing import (
    Any as Any, ClassVar as ClassVar, Dict as Dict, FrozenSet as FrozenSet,
    Iterator as Iterator, List as List, Mapping as Mapping,
    NamedTuple as NamedTuple, Optional as Optional, Sequence as Sequence,
    Tuple as Tuple,
)
import sympy as sp  # noqa: F401

from .fusion_order import refuse_tied_preemption as refuse_tied_preemption
from ..activation_formats import ACTIVATION_FORMATS as ACTIVATION_FORMATS
from .analysis import OwnCopies as OwnCopies
from .cache import (
    Edges as Edges,
    cached_node_uids as cached_node_uids,
    is_view as is_view,
    main_port as main_port,
    state_carrier_uids as state_carrier_uids,
)
from .dim import (
    exact as exact,
    is_whole as is_whole,
    same_law as same_law,
    value_of as value_of,
    varies as varies,
    where as where,
)
from .launch import FusedNode as FusedNode
from .fusion_program import (
    FusedProgram as FusedProgram,
    routed_span as routed_span,
)
from .domain import (
    Answers as Answers,
    Dependency as Dependency,
    WalkDomain as WalkDomain,
    within as within,
)
from .layer import Layer as Layer, Rewrite as Rewrite
from .occurrence import Occurrence as Occurrence
from .program_surface import ProgramSurface as ProgramSurface
from .traffic import (
    TensorReaders as TensorReaders,
    reader_format as reader_format,
)
from .values import (
    Cost as Cost,
    Moved as Moved,
    Shape as Shape,
    product as product,
)
from .fusion_matching import (
    CROSSES as CROSSES,
    BoundaryView as BoundaryView,
    GraphCondition as GraphCondition,
    MatchAnswer as MatchAnswer,
    OperandRoles as OperandRoles,
    SeamEdge as SeamEdge,
    Seams as Seams,
    ViewChains as ViewChains,
    _Binding as _Binding,
    _REFUSED as _REFUSED,
    _Runs as _Runs,
    _Taken as _Taken,
    _boundary_outputs as _boundary_outputs,
    _consumers as _consumers,
    _dag_bindings as _dag_bindings,
    _dag_matches as _dag_matches,
    _descendants as _descendants,
    _external_inputs as _external_inputs,
    _input_ports as _input_ports,
    _named_member as _named_member,
    _parallel_matches as _parallel_matches,
    _producer_ids as _producer_ids,
    _producers as _producers,
    _scopes as _scopes,
    _walked_output as _walked_output,
    _writing_leaves as _writing_leaves,
    pattern_matches_program as pattern_matches_program,
)
from .fusion_rewrite import (
    Framework as Framework,
    Fusion as Fusion,
    _exposed_ports as _exposed_ports,
    _last_kv_length as _last_kv_length,
    _moves_values as _moves_values,
    _passed_through as _passed_through,
    _tree_high_water as _tree_high_water,
    fusion_matches as fusion_matches,
    kept_rows as kept_rows,
    materialize_tree as materialize_tree,
    rebase_analysis as rebase_analysis,
    rebase_shapes as rebase_shapes,
    union_consts as union_consts,
)
