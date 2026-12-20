"""Transforms — the compatibility facade for the transform ownership split.

There are exactly three kinds of EFFECT, told apart by what they change:

    Binding      the dim values
    Graph        the node set
    Annotation   a layer, changing nothing already computed

A transform is a set of effects, not one of them, and conflating the two is a
mistake worth naming because I made it here first. `Phase` and `Parallelism` are
filed below as bindings; both are really Binding + Graph:

    Workload      Binding
    Phase         Binding + Graph   decode reads MLA's KV in latent space —
                                    `mla_attention_absorbed` is a different
                                    subgraph, not the same one at s_query=1
    Parallelism   Binding + Graph   collectives. NO component declares an
                                    all_reduce; every one is derived from the
                                    layout walk
    Framework     Graph             fusion
    Measured      Annotation

`Phase`'s graph half is implemented (`substitute`). `Parallelism`'s
communication is derived by the layout walk on `analyze()`, not materialised
as graph nodes. Saying they ARE bindings would make the gap invisible, which
is the actual damage a wrong taxonomy does.

That partition is the whole design. It says which transforms can be reordered
(bindings — they are frames, and a frame does not care what came before it),
which one has to hand out a correspondence (a graph rewrite, or every existing
layer silently refers to nodes that are gone), and which need neither (an
annotation is keyed by uid and joins by identity).

Quantisation is deliberately NOT in that last row, though it looks like it
belongs there. `Formats` is sideband in the sense that it does not propagate
along edges — but a weight's metadata footprint is part of its cost, and cost is
computed by the walk, so folding it in afterwards never reaches a total (a
component's cost is combined from its children DURING the walk). It is a
resolver the walk consults, like the op registry, not something applied to the
result. `Measured` is the real annotation: it sits beside the theory and
overwrites nothing, which is exactly why it can be applied last.

The engine has no such partition, and pays for it three times. Per-rank geometry
is a hook installed on the instance that has to fire between two other steps.
The phase binding is applied by writing into `engine.dims` from
`inference/phases.py` — a caller reaching into the evaluator's state, which is
possible only because the evaluator has state. And fusion produces a new graph
whose relationship to the old one exists only as diagnostic strings, so nothing
computed before the fusion can be carried across it.

Why the phase math lives here
-----------------------------
`s_query`, `s_kv` and `s_pairs` are properties of a WORKLOAD against a model's
dims: arithmetic over sequence lengths, with no hardware in it. They currently
live in `inference/phases.py`, one layer above, which is exactly why the only
way to apply them is to mutate the evaluator's dims from outside. Put them where
they belong and applying a phase is constructing a binding.

`Deployment` is the composition site
------------------------------------
    Deployment(program, workload=..., config=..., fusions=[...])

One object holding what varies between runs, and one `analyze()` that applies
the bindings, then the graph rewrites, then the annotations, in that order —
because a rewrite has to know the shapes it is fusing, and an annotation has to
key on the graph that survived. `compute_model(batch, seq, ...)` grows a keyword
argument per question anyone asks; this grows a field, and the fields compose.


Ownership split
---------------
`transforms.py` is now the compatibility facade, not the implementation:

* `transforms_workload` owns `Workload`, `Phase`, `Parallelism`, and
  decode-variant rebinding.
* `transforms_deployment` owns transform composition and materialization —
  the graph/annotation protocols and `Deployment`.
* `transforms_callsite` owns `CallSite` and isolated-component analysis.

This module imports the owners and re-exports their public surface (and the
names callers could import from this module before the split), so existing
callers keep the old import path without the owners depending on the facade.
"""
from __future__ import annotations

from fractions import Fraction as Fraction
from dataclasses import (
    dataclass as dataclass,
    field as field,
    fields as fields,
    replace as replace,
)
from typing import (
    Any as Any,
    Dict as Dict,
    FrozenSet as FrozenSet,
    Iterable as Iterable,
    List as List,
    Mapping as Mapping,
    Optional as Optional,
    Protocol as Protocol,
    Sequence as Sequence,
    Tuple as Tuple,
)
import sympy as sp  # noqa: F401

from .. import dims as dims
from ..block_synthesis import (
    binding_of as binding_of,
    specialize_block as specialize_block,
)
from ..schema import (
    BlockGraph as BlockGraph,
    GraphNode as GraphNode,
    ModelLayer as ModelLayer,
    StreamSpec as StreamSpec,
    resolve_block_input_ports as resolve_block_input_ports,
)
from ..sharding import (
    DECODE as _DECODE,  # noqa: F401
    ENCODE as _ENCODE,  # noqa: F401
    PREFILL as _PREFILL,  # noqa: F401
    degree_in_phase as degree_in_phase,
)
from .binding import (
    STEP_LAWS as STEP_LAWS,
    Binding as Binding,
    Definition as Definition,
)
from .cache import cached_node_uids as cached_node_uids
from .formats import (
    FormatPolicy as FormatPolicy,
    Formats as Formats,
)
from .precision import (
    AS_SHIPPED as AS_SHIPPED,
    ResolvedPrecision as ResolvedPrecision,
)
from .analysis import Point as Point
from .fusion import (
    FusedProgram as FusedProgram,
    rebase_analysis as rebase_analysis,
)
from .layer import Rewrite as Rewrite
from .op_ref import StreamLaw as StreamLaw
from .program_surface import ProgramSurface as ProgramSurface
from .program import (
    HandedTensor as HandedTensor,
    Program as Program,
    Stack as Stack,
)
from .refusal import (
    EngineGap as EngineGap,
    SpecRefusal as SpecRefusal,
)
from .storage import module_path as module_path
from .traffic import produced_width as produced_width
from .evaluator import Evaluator as Evaluator
from .dim import (
    Dim as Dim,
    Domain as Domain,
    declared_workload as declared_workload,
    eval_dim_expr as eval_dim_expr,
    expr_of as expr_of,
    maximum as maximum,
    minimum as minimum,
    names_of as names_of,
    nearest as nearest,
    ratio_symbol as ratio_symbol,
    value_of as value_of,
)
from ..loader import (
    ResolvedSpec as ResolvedSpec,
    get_default_loader as get_default_loader,
)
from ..ops import OP_REGISTRY as OP_REGISTRY
from ..layout.attention_plan import (
    IndivisibleHeadRepartition as IndivisibleHeadRepartition,
    legal_cp_degrees as legal_cp_degrees,
    replicated_encoders as replicated_encoders,
)
from ..layout.parallel_config import ParallelConfig as ParallelConfig
from ..layout.propagation import LayoutPropagation as LayoutPropagation

from .transforms_workload import (
    DECODE as DECODE,
    ENCODE as ENCODE,
    PREFILL as PREFILL,
    Parallelism as Parallelism,
    Phase as Phase,
    Workload as Workload,
    _decode_form as _decode_form,
    _spliced_sampled_head as _spliced_sampled_head,
    phase_form as phase_form,
    rebind_decode_variants as rebind_decode_variants,
    splice_sampled_head as splice_sampled_head,
    tp_divides as tp_divides,
)
from .transforms_deployment import (
    Annotation as Annotation,
    Deployment as Deployment,
    GraphTransform as GraphTransform,
    _declared as _declared,
    _handed_by as _handed_by,
)
from .transforms_callsite import (
    CallSite as CallSite,
    _layers_label as _layers_label,
    _read_stream_declarations as _read_stream_declarations,
    analyze_isolated as analyze_isolated,
    isolate_resolved as isolate_resolved,
)
