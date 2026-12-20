"""The authored program structure and its explicit projections.

`Program` is the compatibility facade; this module owns the facts the facade
re-exports: block templates, stacks, stages, dependency ordering between
stacks, and the deferred projections consumed by `ProgramIndex`.  The builder
receives an explicit resolved-spec view and a published IR tree; it never
receives a `Program`, and a domain index never receives the whole spec.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import (
    Callable, ClassVar, Dict, FrozenSet, Generic, Iterator, List, Mapping,
    Optional, Protocol, Sequence, Tuple, TypeVar, Union,
)

from backend.code_trace.memo import memo_property

from ..loop_schedule import ExecutionSchedule
from ..schema.model import ModelInputSpec, ModelLayer
from ..schema.spec import ArchSpec
from ..spec_tree import (
    STACK_ENTRY, BlockMeta, InputRef, PublishedSpecIRTree, SpecIRNode,
    SpecIRTree, SpineEntry, checkpoint_prefix, ir_dim_symbols,
)
from .refusal import SpecRefusal


T = TypeVar("T")
AxisValue = Union[
    int, Fraction, str, Sequence["AxisValue"], Mapping[str, "AxisValue"]]


@dataclass(frozen=True)
class LazyProjection(Generic[T]):
    """A deferred projection value, built once at its first read."""

    build: Callable[[], T]

    @memo_property
    def value(self) -> T:
        return self.build()


class ComponentCallSiteSource(Protocol):
    """The call-site facts the surface projection needs."""

    component: Optional[str]
    stack: str
    encoder: Optional[str]
    formals: Tuple[Tuple[AxisValue, ...], ...]


class ResolvedSpecSource(Protocol):
    """The resolved-spec fields the structure owner is allowed to read."""

    spec: ArchSpec
    dim_values: Mapping[str, int]
    config: Mapping[str, object]
    site: Optional[ComponentCallSiteSource]

    def execution_schedule(self, layer: ModelLayer) -> ExecutionSchedule:
        """The executions of one repeated model layer."""


CHECKPOINT = "*"


@dataclass(frozen=True)
class BlockProjection:
    """The block facts the graph and stream domains need."""

    nodes: Tuple[SpecIRNode, ...]
    iteration_owner: Tuple[int, ...]
    layer_indices: Tuple[int, ...]


@dataclass(frozen=True)
class GraphProjection:
    """The tree and block facts owned by `GraphIndex`."""

    model_name: str
    top_level: Sequence[SpecIRNode]
    blocks: LazyProjection[Tuple[BlockProjection, ...]]


@dataclass(frozen=True)
class StageProjection:
    """The walk facts one stage contributes, without the stage object.

    `identity` is the authored stage's object identity.  It lets the
    compatibility surface answer `Program.walk_position` and recover the
    stage from `Program`'s own sequence without putting that stage—or the
    program that owns it—in an index projection.
    """

    identity: int
    roots: Tuple[SpecIRNode, ...]
    iterations: Tuple[Optional[int], ...]
    stored_iterations: Optional[Tuple[Optional[int], ...]]


@dataclass(frozen=True)
class StackProjection:
    """One stack's name and declared stages."""

    name: str
    stages: Tuple[StageProjection, ...]


@dataclass(frozen=True)
class WalkProjection:
    """The stack and stage facts owned by `WalkIndex`."""

    model_name: str
    top_level: Sequence[SpecIRNode]
    stacks: LazyProjection[Tuple[StackProjection, ...]]
    stages: LazyProjection[Tuple[StageProjection, ...]]


@dataclass(frozen=True)
class StreamProjection:
    """The inner-stream and block facts owned by `StreamIndex`."""

    stream_reads: Mapping[
        Tuple[Tuple[int, ...], int, str], Tuple[Tuple[int, ...], int]]
    stream_read_forms: Mapping[
        Tuple[Tuple[int, ...], int, str], str]
    stream_writes: Mapping[
        Tuple[Tuple[int, ...], int, str], int]
    blocks: LazyProjection[Tuple[BlockProjection, ...]]


@dataclass(frozen=True)
class ComponentInputsProjection:
    """The formals an isolated component receives at its call site."""

    names: Tuple[str, ...]
    stack: Optional[str]
    formals: Tuple[Tuple[AxisValue, ...], ...]


@dataclass(frozen=True)
class EncoderEdgeProjection:
    """One declared edge from an encoder into the language model."""

    reader: ModelLayer
    name: str
    stream: Optional[str]
    stack: str


@dataclass(frozen=True)
class SurfaceProjection:
    """The model-input and handoff facts owned by `ModelSurfaceIndex`."""

    component_inputs: Optional[ComponentInputsProjection]
    dim_values: Mapping[str, int]
    declared_inputs: Mapping[str, ModelInputSpec]
    reader_stacks: Mapping[str, Optional[str]]
    stream_names: FrozenSet[str]
    encoder_edges: Tuple[EncoderEdgeProjection, ...]


@dataclass(frozen=True)
class ScheduleProjection:
    """The schedule facts owned by `WalkedInputsIndex`."""

    walked_stack_names: FrozenSet[str]
    walks_language_model: bool


@dataclass(frozen=True)
class ProgramProjectionBuilder:
    """Deferred factories for each domain projection.

    The factories let `ProgramIndex` stay lazy without handing a domain index
    the whole `Program`, resolved source, or spec as its source.
    """

    model_name: str
    graph: Callable[[], GraphProjection]
    walk: Callable[[], WalkProjection]
    stream: Callable[[], StreamProjection]
    surface: Callable[[], SurfaceProjection]
    schedule: Callable[[], ScheduleProjection]


@dataclass(frozen=True)
class BlockTemplate:
    """A block template invocation: its metadata and the IR body it expanded to.

    `SpecIRTree.blocks` holds these as bare `(BlockMeta, roots)` tuples, which
    is why `is_block` and `entry[1]` appear wherever one is handled. A tuple has
    no methods, so everything true of a template — how many layers use it, what
    its body declares as inputs, which dims the assignment rebinds — had to be
    a free function taking the tuple apart again.
    """

    meta: BlockMeta
    roots: Tuple[SpecIRNode, ...]

    @property
    def name(self) -> str:
        return self.meta.template_name

    @property
    def checkpoint_prefix(self) -> str:
        """The checkpoint address prefix this invocation's tensors live
        under (`spec_tree.checkpoint_prefix` of its stack)."""
        return checkpoint_prefix(self.meta)

    @property
    def count(self) -> int:
        """How many physical layers use this template.

        `or 1` is the wrong guard: it defends against `None` and swallows a
        legitimate ZERO. A template with no layers assigned contributes nothing,
        and counting it once put GLM-5.1 over by exactly the two such blocks it
        has — 19,745,437,440 — and GLM-5.2 by the one it has.

        A property of the TEMPLATE, so the walk's per-node instance count and
        the model total cannot each decide what a missing count means.
        """
        raw = self.meta.count
        return 1 if raw is None else int(raw)

    @property
    def executions(self) -> int:
        """How many times this invocation runs in the walk.

        Normally the stored count. A dynamic step loop's owner stores one copy
        and runs its active step count, which may be a runtime expression;
        a numeric zero stores the body and runs none of it.
        """
        if self.meta.execution_count is not None:
            return self.meta.execution_count
        return self.count

    @property
    def stored_count(self) -> int:
        """How many of the stack's stored LAYERS this invocation holds: its
        count, except in a looped stack, where a later pass runs layers its
        pass-1 owner holds and the gate is no layer of the stack. A page that
        counts a model's layers sums this; `count` counts executions."""
        return self.meta.stored_count

    @property
    def dim_overrides(self) -> Mapping[str, int]:
        """Per-assignment dim rebindings — `n_kv_heads: n_kv_heads_swa` on a
        hybrid model's sliding-window layers. Evaluating a variant without them
        uses the backbone's dims for a block that does not have them."""
        return self.meta.dim_overrides or {}

    def input_names(self) -> List[str]:
        """The body's declared `inputs:`, for binding what flows in."""
        names = list(self.meta.inputs)
        if not names:
            raise ValueError(
                f"block template {self.name!r} has no declared inputs")
        return names

    def reads_formal(self, name: str) -> bool:
        """Whether the body consumes its formal `name` (`_consumes`). A
        formal declared only so the template's interface matches its
        stack's reads nothing: DeepSeek-V4.1's `dsv41_hc_block` takes
        `input_ids` beside the Engram block that reads it, and DeepSeek-V4's
        block hands `input_ids` to whichever FFN its slot binds, which the
        score-routed one ignores."""
        return _consumes(self.roots, name)

    @property
    def layer_indices(self) -> Tuple[int, ...]:
        """The stack iterations this invocation stands for, resolved: an
        assignment's selected layers, or every iteration of a `template:`
        stack."""
        if self.meta.layer_indices is not None:
            return tuple(self.meta.layer_indices)
        return tuple(range(self.count))

    @property
    def outer_repeat(self) -> int:
        """The resolved `repeat:` of the group enclosing this invocation's
        stack (1 outside a repeated group). `count` already includes it."""
        return self.meta.outer_repeat

    @property
    def visible(self) -> Mapping[str, int]:
        """How many elements of its stack's `read: all` stream each layer
        of this invocation sees (`BlockMeta.visible`)."""
        return dict(self.meta.visible)

    def nodes(self) -> Iterator[SpecIRNode]:
        """Every IR node of the body, depth-first."""
        return _depth_first(self.roots)

    def ffn_type(self) -> Optional[str]:
        """The invocation's primary FFN type: `moe` when it routes tokens to
        experts — a node of it is declared in a dispatch zone
        (`Program.has_dispatch_zone`, asked of one block) — else `dense`
        when it has a dense FFN role, else None. Whether a layer runs a
        dense FFN is a different question (`runs_dense_ffn`): a `moe` block
        may run one beside its experts."""
        found = None
        for node in self.nodes():
            if node.in_dispatch_zone:
                return "moe"
            if node.role == "ffn_dense":
                found = "dense"
        return found

    def runs_dense_ffn(self) -> bool:
        """Whether a layer of this invocation runs the dense FFN: a node
        outside the dispatch zone reads `d_ffn`, the dense FFN width
        (`dims.yaml`). A block can run one beside its experts (LongCat's
        two SwiGLUs per layer); a shared expert reads `d_ffn_shared` and a
        routed one `d_ffn_expert`, so neither is one."""
        return any(not node.in_dispatch_zone and "d_ffn" in ir_dim_symbols(node)
                   for node in self.nodes() if not node.children)

    def attention_call(self) -> Optional[SpecIRNode]:
        """The attention call under this invocation, or None: the first call
        that declares a cache identity (`kv_label` / `attn_variant`, copied
        onto the IR node at emit), not the one whose IR `role` says
        attention — a synthesized wrapper's attention call may carry no
        role while still declaring a family. `eval.cache.identity` builds
        its `Cache` from the same two facts."""
        return next((node for node in self.nodes() if node.children
                     and (node.kv_label is not None
                          or node.attn_variant is not None)), None)

    @property
    def site_call(self) -> Optional[SpecIRNode]:
        """The call an isolated component's stage makes at its site
        (provenance `site`), the template's one root; None for any other
        template."""
        if len(self.roots) == 1 and self.roots[0].provenance == "site":
            return self.roots[0]
        return None

    @property
    def shown(self) -> Tuple[SpecIRNode, ...]:
        """What a report or a drawing of this template lays out: its roots —
        except the call an isolated component's stage makes at its site
        (`site_call`). That call is the stage, not a level of it, so its
        body is shown, as it was when the component itself was the
        stage."""
        call = self.site_call
        return tuple(call.children) if call is not None else self.roots

    def output_roots(self) -> Tuple[SpecIRNode, ...]:
        """Resolve this invocation's declared forward outputs among its roots."""
        declared = tuple(self.meta.outputs)
        if not declared:
            raise ValueError(
                f"block template {self.name!r} has no declared outputs")
        by_name = {node.name: node for node in self.roots}
        missing = [str(name) for name in declared if str(name) not in by_name]
        if missing:
            raise ValueError(
                f"block template {self.name!r} declares unknown output "
                f"root(s) {missing!r}")
        return tuple(by_name[str(name)] for name in declared)


def _depth_first(nodes: Sequence[SpecIRNode]) -> Iterator[SpecIRNode]:
    for n in nodes:
        yield n
        yield from _depth_first(n.children)


@dataclass(frozen=True, kw_only=True)
class Stage(ABC):
    """One step of a stack: a model-layer declaration paired with the IR it
    expanded into.

    Abstract over WHAT it expanded into, because that is the one thing about a
    stage the walk branches on, and a `(BlockMeta, roots)` tuple discriminated
    by `isinstance(entry, tuple)` made the branch appear at every handler
    instead of once.

    `upstream` is the authored `inputs:` (or `in:`), bound to the stage's
    formals by position. Edges between model stages are declared; the
    evaluator does not invent a previous stage. A stage that reads what the
    model receives — token ids, an encoder's image patches — names a model
    input (`Program.model_inputs`).

    `carry` is set on a block stage whose stack carries a stream across its
    block boundary: then formal 0 reads that stream's current value rather
    than `upstream[0]`, which is only its initial value.

    `entry` is the model layer the stage runs, as the spine copied it
    (`SpecIRTree.spine`); `layer_path` is that layer's identity. The stages
    one layer expands into share it.
    """

    entry: SpineEntry
    stack: str = ""                 # "" = the main backbone
    aux_kind: Optional[str] = None
    upstream: Tuple[str, ...] = ()
    carry: Optional["Carry"] = None

    @property
    def name(self) -> str:
        return self.entry.name

    @property
    def layer_path(self) -> Tuple[int, ...]:
        return tuple(self.entry.layer_path)

    @property
    @abstractmethod
    def roots(self) -> Sequence[SpecIRNode]:
        """The IR nodes this stage evaluates."""


@dataclass(frozen=True, kw_only=True)
class OpStage(Stage):
    """A top-level op — an embedding, a final norm, an `lm_head`.

    `prelude` holds the nodes a whole-stream read of the op runs before it
    (`Program.lowered`): the crops and the join of a stream it names with
    `axis:`. Empty in a declared program."""

    node: SpecIRNode
    prelude: Tuple[SpecIRNode, ...] = ()
    #: The top-level nodes a pass grafted after the walk to run in this
    #: stage (`SpecIRNode.runs_with_op`), in the tree's order around the op.
    grafted: Tuple[SpecIRNode, ...] = ()

    #: Each root's position among the tree's top-level nodes, which orders
    #: the grafted nodes around the op.
    order: Mapping[int, int] = field(default_factory=dict)

    @property
    def roots(self) -> Sequence[SpecIRNode]:
        return (*self.prelude, *sorted(
            (*self.grafted, self.node),
            key=lambda n: self.order.get(n.uid, 0)))


@dataclass(frozen=True, kw_only=True)
class BlockStage(Stage):
    """A block template, evaluated once and multiplied by its layer count."""

    template: BlockTemplate

    @property
    def roots(self) -> Sequence[SpecIRNode]:
        return self.template.roots


@dataclass(frozen=True)
class Carry:
    """The stream a stack carries across its block boundary
    (`StreamSpec.carries`), as the stages of that stack see it.

    `owner` names the model layer that declares it — qualified by its
    enclosing group, because an MTP head's `layers` and the backbone's
    `layers` are two stacks — so two stacks that both call their stream
    `hidden` hold two values. A carried stream settles its layout at every
    iteration exit.
    """

    owner: str
    stream: str
    #: The formal the carried value enters on. Ordinary stacks carry formal 0;
    #: a dynamic step loop may carry its second formal while its first is a
    #: sliced window.
    formal: int = 0
    #: The output root a dynamic step loop hands to its next execution. The
    #: declaration is authoritative: a template with several outputs may name
    #: any one of them, not only the last root the walk produced.
    next_from: Optional[str] = None
    #: Whether entry and exit must be one shape, rank and layout. A step
    #: loop's token carry is a typed fixed point, not a stream that may grow.
    strict: bool = False
    #: A looped stack's later passes re-enter with the value that entered
    #: the first pass, rather than the previous pass's exit.
    restart_each_pass: bool = False

    @property
    def key(self) -> Tuple[str, str]:
        return (self.owner, self.stream)


@dataclass(frozen=True)
class Contribution:
    """One root of the model total, and how many of it there are.

    `count` is 1 for a top-level entry and the template's active execution
    count for a block root. It is the multiplicity of the ROOT, not of the
    node — every `repeat:` beneath it is already folded into the walk's own
    per-node counts, which is why applying this twice would be wrong and why
    it lives on the root rather than on every node.  A dynamic step loop keeps
    `storage_count` at one while `count` follows its runtime steps.

    `block_index` is the root's position in `Program.blocks`, and is None for a
    top-level entry. It is here because `count` is a layer count, and a
    consumer that has to re-count for a PIPELINE STAGE needs to know WHICH
    layers — a property of the block INVOCATION, not of the root.

    It is an ordinal rather than the template's name because a name does not
    identify an invocation: GLM-5.1 declares the same MoE template twice, once
    with 75 layers and once empty, and a consumer keyed by name gave both
    copies the whole stack's share — inflating the model's cache by 1.96x. The
    ordinal is well defined because `SpecTree` appends one `ir.blocks` entry
    per `iter_blocks(resolved)` record, in that order, so index `i` here and
    index `i` there are the same invocation by construction.
    """

    node: SpecIRNode
    count: int
    stack: str
    block_index: Optional[int] = None
    #: Stored roots for a dynamic step loop; None means the same as `count`.
    storage_count: Optional[int] = None


@dataclass(frozen=True)
class Stack:
    """A sequence of stages sharing a checkpoint namespace and a cost bucket.
    The main backbone is the one no `group: true` entry opens.

    `is_aux` is that declaration: the stack is not the backbone's index
    space. It is a fact of structure, read off the `group:` that opens the
    stack, and independent of what `aux_kind` names the stack as. A pipeline
    partition cuts the backbone's index space and places an aux stack whole
    (`layout.stages.StagePlacement`); which way it is placed follows from its
    edges, never from its kind."""

    name: str
    aux_kind: Optional[str]
    stages: Tuple[Stage, ...]
    # Where this stack attaches, declared on the `group:` entry itself:
    # DeepSeek's MTP head says `inputs: [norm]`, so it reads the backbone's
    # final hidden state. A vision tower declares nothing, because its input is
    # an image and not a hidden state — which is the whole difference between
    # the two, and it is already written down.
    upstream: Tuple[str, ...] = ()
    is_aux: bool = False
    #: Whether the stack is a modality encoder's (`ArchSpec.encoder_groups`):
    #: opened by an auxiliary group that reads a media model input and names
    #: no backbone tensor.
    encoder: bool = False
    #: The stack whose module this one runs again (its group is a call,
    #: `ModelLayer.call`: a model's videos through the tower its images
    #: run); it holds no weights of its own. None for a stack that owns its weights.
    reruns: Optional[str] = None
    #: How a speculative stack runs, when its group declares it.
    speculative_mode: Optional[str] = None

    @staticmethod
    def display_name(name: str) -> str:
        """A stack name as a message shows it. The main backbone's name is
        `""` (`Stage.stack`), which prints as nothing; it is `backbone`."""
        return name or "backbone"

    def walk_order(self) -> Tuple[Stage, ...]:
        """The stages in the order the walk evaluates them: as declared,
        except that the variants of one carrying stack are ordered by the
        first iteration each covers after resolution. That is the order the
        carried stream passes through them: each hands its exit to the next.
        """
        out: List[Stage] = []
        placed: set = set()
        for stage in self.stages:
            if stage.carry is None:
                out.append(stage)
                continue
            if stage.carry.owner in placed:
                continue
            placed.add(stage.carry.owner)
            chain = [st for st in self.stages
                     if st.carry is not None
                     and st.carry.owner == stage.carry.owner]
            out.extend(sorted(chain, key=_first_iteration))
        return tuple(out)

    def spanning(self, stage: "BlockStage") -> Optional["BlockStage"]:
        """Another variant of `stage`'s chain that occurs both before and
        after `stage`'s one iteration, if any: the first-to-last span of its
        resolved iterations strictly contains that iteration."""
        (at,) = stage.template.layer_indices
        for other in self.stages:
            if (other is stage or other.carry is None
                    or other.carry.owner != stage.carry.owner):
                continue
            indices = other.template.layer_indices
            if min(indices) < at < max(indices):
                return other
        return None

    @property
    def is_encoder(self) -> bool:
        """An aux stack that starts from its own modality's input — an image,
        a waveform — rather than from the backbone's hidden state.

        Read off the declaration (`ArchSpec.encoder_groups`: the group reads
        a media model input and names no `inputs:`), never off `aux_kind` or
        a name: a module of the language model's step — DeepSeek-V4's
        compressors and indexers, a draft head — is no encoder.
        Its token axis is the modality's own sequence, not the text context,
        so the text model's sequence-splitting deployments (context
        parallelism, sequence parallelism) do not reach it: serving
        frameworks run a multimodal encoder tensor-parallel within its stage
        and nothing else — vLLM through `mm_encoder_tp_mode` on the TP group,
        its prefill context parallelism partitioning only the text batch
        (the encoder path is separate from it), sglang on its whole TP group.
        `schema.model.ModelLayer` holds the declaration to this: an encoder
        group names no `inputs:`, a head group must.
        """
        return self.encoder

    @property
    def reads_hidden_state(self) -> bool:
        """Whether this stack consumes a hidden state the backbone produced.

        The declaration, not the kind. A head — MTP, speculative decoding —
        predicts from the backbone's hidden state and names the node it reads;
        an encoder — vision, audio — takes an image or a waveform and names
        nothing, because there is nothing upstream of it in this graph.

        This used to answer from `aux_kind`, which is a different question:
        `aux_kind` says what the stack IS, and every consumer here wants to know
        what it READS. The two agreed on kind and disagreed on node, so the
        actual attachment point was still synthesised — by searching the
        backbone for its last output at the residual's width. On LongCat that
        search returned `mtp.norm`, the head's own output norm, and the head
        spent every evaluation reading a tensor it produces itself.
        """
        return bool(self.upstream)


def _consumes(nodes: Sequence[SpecIRNode], name: str) -> bool:
    """Whether some op under `nodes` reads `name`, a formal of their scope,
    bound as the walk binds an unresolved ref (`Scope.read`).

    A component call opens a frame whose aliases are what the call hands in
    (`Scope.calling`): each formal of the callee, and the caller-side name
    the tree grafted its reads onto (`InputRef.grafted`). Inside it a
    grafted read of `name` is the formal when the call handed `name` in; a
    read the tree did not graft is a stream, however it is spelled. A call
    that lists `name` and whose body reads nothing from it hands it on
    without reading it."""
    return _frame_reads(nodes, {name: True}, in_call=False)


def _frame_reads(nodes: Sequence[SpecIRNode], aliases: Mapping[str, bool],
                 in_call: bool) -> bool:
    """Whether an op under `nodes` reads an alias marked True in `aliases`
    (the frame's aliases: True for the formal being followed); `in_call`
    as `Scope.in_call`."""
    def carries(ref: InputRef) -> bool:
        if ref.src is not None or (in_call and not ref.grafted):
            return False
        return aliases.get(ref.external_sid, False)

    for node in nodes:
        refs = node.inputs_obj or ()
        if not node.is_component:
            if any(carries(ref) for ref in refs):
                return True
            continue
        handed = [carries(ref) for ref in refs]
        if not any(handed):
            continue
        inner: Dict[str, bool] = {}
        # As the component frame binds them: per position the callee's
        # formal, then the caller-side name; a later binding wins.
        for formal, ref, value in zip(node.formals, refs, handed,
                                      strict=True):
            inner[formal] = value
            if ref.external_sid:
                inner[ref.external_sid] = value
        if _frame_reads(node.children, inner, in_call=True):
            return True
    return False


@dataclass(frozen=True)
class LayerRead:
    """One read a model layer makes of what another produces, resolved to
    the layers it names by position (`layer_reads`).

    `reader` and `sources` are `layer_path`s; `sources` is empty for a read
    of a model input, and holds more than one layer when one name reaches
    several (a group and the encoder stage it shares its name with).
    `declaration` is where the read is written (`inputs`, `streams`,
    `reads_from`); `stream` names the stream it reads, None for a read of a
    layer's output or a model input. `what` says it in a sentence."""
    reader: Tuple[int, ...]
    sources: Tuple[Tuple[int, ...], ...]
    name: str
    declaration: str
    stream: Optional[str]
    what: str


def layer_reads(ir: SpecIRTree, ir_spec: ArchSpec) -> Tuple[LayerRead, ...]:
    """Every read between model layers, each resolved to the layers it
    names by position: a name in `inputs:` in the scope it is read in
    (`ArchSpec.layers_named` — an MTP head's `layers` is its own stage, not
    the backbone's), else the final value of an inner stream of a stack in
    scope, else an appended stream to the stack that appends to it, else a
    model input; an appended stream a block's stack reads (`read: each` /
    `concat`) to that stack; an inner stream's `seed` and a `reads_from`
    that names another layer to that layer. A layer reading its own earlier
    iterations is no read between layers."""
    label: Dict[Tuple[int, ...], str] = {}

    def walk(entries, prefix: str) -> None:
        for entry in entries:
            here = tuple(entry.layer_path)
            label[here] = f"{prefix}/{entry.name}" if prefix else entry.name
            walk(entry.children, label[here])

    walk(ir.spine, "")
    out: List[LayerRead] = []

    def appended(at: Tuple[int, ...], ref: str, declaration: str,
                 who: str) -> bool:
        stream = ir.streams.get(ref)
        if stream is None:
            return False
        source = tuple(stream.layer_path)
        out.append(LayerRead(
            at, (source,), ref, declaration, ref,
            f"{who} reads stream {ref!r}, which {label[source]!r} "
            f"appends to"))
        return True

    def named(at: Tuple[int, ...], ref: str) -> None:
        who = label[at]
        found = ir_spec.layers_named(at, ref)
        if found:
            out.append(LayerRead(at, tuple(found), ref, "inputs", None,
                                 f"{who!r} reads {ref!r}"))
            return
        stack = ir_spec.inner_stream_named(at, ref)
        if stack is not None:
            out.append(LayerRead(
                at, (stack,), ref, "inputs", ref,
                f"{who!r} reads the final value of stream {ref!r}, which "
                f"{label[stack]!r} writes"))
            return
        if appended(at, ref, "inputs", repr(who)):
            return
        if ref in ir_spec.model_inputs:
            out.append(LayerRead(at, (), ref, "inputs", None,
                                 f"{who!r} reads model input {ref!r}"))

    def visit(entries) -> None:
        for entry in entries:
            at = tuple(entry.layer_path)
            for ref in entry.inputs:
                named(at, ref)
            if entry.kind in ("block", "assignments"):
                spine = ir.stack_reads.get(at)
                if spine is not None:
                    for ref in (*spine.each,
                                *(n for n, _axis in spine.concat)):
                        appended(at, ref, "streams", repr(label[at]))
            visit(entry.children)

    visit(ir.spine)
    top_paths = {node.uid: tuple(node.layer_path) for node in ir.top_level}
    for (reader, layer, name), (source, at) in ir.stream_reads.items():
        if at == STACK_ENTRY:
            seed = top_paths[ir.stream_writes[(source, at, name)]]
            out.append(LayerRead(
                reader, (seed,), name, "streams", name,
                f"layer {layer} of {label[reader]!r} reads stream {name!r} "
                f"at its entry, the `seed` {label[seed]!r}"))
        elif source != reader:
            out.append(LayerRead(
                reader, (source,), name, "reads_from", name,
                f"layer {layer} of {label[reader]!r} reads stream {name!r} "
                f"from layer {at} of {label[source]!r}"))
    return tuple(out)


def _dependency_ordered(stacks: Tuple["Stack", ...],
                        ir: SpecIRTree, ir_spec: ArchSpec) -> Tuple["Stack", ...]:
    """Stacks in an order where every cross-stack read is already produced.

    A stage's `inputs:` may name a stage of ANOTHER stack (Kimi's decoder
    reads the vision tower's output), a stack may read an appended
    stream another produces (Qwen3-VL's decoder reads the DeepStack
    mergers'), and a reader's `reads_from` may name another stack's layer
    (`SpecIRTree.stream_reads`); evaluating stacks in spec order
    evaluates the whole backbone first and the read resolves to nothing.

    Every read resolves to the layers it names (`layer_reads`). Stable
    topo-sort on the stacks that run those layers — ties keep the spec's
    own order. Stacks that read each other have no order; the cycle is
    refused, naming each read in it.
    """
    # The stack each layer runs in; a group's path, and each enclosing
    # one, is its stages' stack.
    stack_at: Dict[Tuple[int, ...], int] = {}
    for i, st in enumerate(stacks):
        for stage in st.stages:
            path = stage.layer_path
            for depth in range(len(path), 0, -1):
                stack_at.setdefault(path[:depth], i)
    # Per reading stack, each stack it reads and every read that says so
    # (declaration, read): two stacks may be joined by several reads.
    deps: List[Dict[int, List[Tuple[str, str]]]] = [{} for _ in stacks]
    for found in layer_reads(ir, ir_spec):
        i = stack_at.get(found.reader)
        if i is None:
            continue        # a layer no stage runs (fused, or absent)
        owners = sorted({stack_at[path] for path in found.sources
                         if path in stack_at})
        if len(owners) > 1:
            raise SpecRefusal(
                f"{found.what}, which names a layer in each of the stacks "
                f"{[Stack.display_name(stacks[j].name) for j in owners]}",
                declaration="inputs",
                fix=(f"rename one of the layers called {found.name!r}: a "
                     f"name in `inputs:` reads one layer"))
        for j in owners:
            if i != j:
                reads = deps[i].setdefault(j, [])
                if (found.declaration, found.what) not in reads:
                    reads.append((found.declaration, found.what))
    out = _topo_order(stacks, [set(found) for found in deps])
    if out is not None:
        return out
    cycle = _a_cycle(deps)
    steps = [step for i, j in zip(cycle, (*cycle[1:], cycle[0]), strict=True)
             for step in deps[i][j]]
    declarations = [declaration for declaration, _what in steps]
    declaration = ("reads_from" if "reads_from" in declarations
                   else declarations[0])
    names = " -> ".join(Stack.display_name(stacks[i].name)
                        for i in (*cycle, cycle[0]))
    raise SpecRefusal(
        f"stacks {names} read each other, so no order evaluates every "
        f"source before its reader: "
        + "; ".join(what for _declaration, what in steps),
        declaration=declaration,
        fix=(f"break the cycle at one of its reads: in `{declaration}`, "
             f"name a layer of a stack that does not read the reading one"))


def _a_cycle(deps: Sequence[Mapping[int, Sequence[Tuple[str, str]]]]
             ) -> Tuple[int, ...]:
    """One cycle of the dependency graph `deps` (stack -> stacks it reads,
    with the reads), in reading order: each stack reads the next, the last
    reads the first. A cycle through a `reads_from` read when there is
    one, so the refusal names that declaration. Called only when the
    topo-sort found a cycle: stripping every stack that reads none of the
    rest leaves stacks that each read another of them."""
    alive = set(range(len(deps)))
    while True:
        free = {i for i in alive if not set(deps[i]) & alive}
        if not free:
            break
        alive -= free

    def path(start: int, goal: int) -> Optional[List[int]]:
        """The stacks from `start` to `goal` along reads, shortest first."""
        trails = {start: [start]}
        frontier = [start]
        while frontier:
            nxt: List[int] = []
            for i in frontier:
                if i == goal:
                    return trails[i]
                for j in sorted(set(deps[i]) & alive):
                    if j not in trails:
                        trails[j] = [*trails[i], j]
                        nxt.append(j)
            frontier = nxt
        return None

    edges = sorted((i, j) for i in alive for j in set(deps[i]) & alive)
    edges.sort(key=lambda edge: not any(
        declaration == "reads_from"
        for declaration, _what in deps[edge[0]][edge[1]]))
    for i, j in edges:
        back = path(j, i)
        if back is not None:
            return (i, *back[:-1])
    raise AssertionError("no cycle in a graph the topo-sort refused")


def _topo_order(stacks: Tuple["Stack", ...], deps: Sequence[set]
                ) -> Optional[Tuple["Stack", ...]]:
    """`stacks` with each after the ones it depends on, ties in the given
    order; None when two depend on each other."""
    deps = [set(found) for found in deps]
    out: List[Stack] = []
    done: set = set()
    ready = sorted(i for i in range(len(stacks)) if not deps[i])
    while ready:
        i = ready.pop(0)
        if i in done:
            continue
        out.append(stacks[i])
        done.add(i)
        for j in range(len(stacks)):
            if i in deps[j]:
                deps[j].discard(i)
                if not deps[j] and j not in done and j not in ready:
                    ready.append(j)
        ready.sort()
    return tuple(out) if len(out) == len(stacks) else None


def _first_iteration(stage: Stage) -> int:
    """Where a chain stage first occurs. Only a block stage carries a stream;
    an op stage in a carrying group (an MTP head's logits) is not a link."""
    if not isinstance(stage, BlockStage):
        raise ValueError(
            f"stage {stage.name!r} is in a carrying chain but is not a block")
    indices = stage.template.layer_indices
    return min(indices) if indices else -1


@dataclass(frozen=True)
class ProgramStructure:
    """The detached authored facts `Program` and its projections share.

    This is deliberately not a `Program`: it owns no evaluator state and no
    compatibility surface.  It lets the indexes and `Program` answer from the
    same lazily-built block, stack, and walk objects without a deferred
    projection capturing the program itself.
    """

    CHECKPOINT: ClassVar[str] = CHECKPOINT

    resolved: ResolvedSpecSource
    ir: PublishedSpecIRTree
    schedule: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.ir, PublishedSpecIRTree):
            raise TypeError(
                "ProgramStructure requires a PublishedSpecIRTree, not a "
                "raw, partial, or scope-local tree"
            )

    @property
    def spec(self) -> ArchSpec:
        return self.resolved.spec

    @memo_property
    def blocks(self) -> Tuple[BlockTemplate, ...]:
        return _block_templates(self.ir)

    @memo_property
    def stacks(self) -> Tuple[Stack, ...]:
        return _stacks_for(self.ir, self.spec, self.blocks)

    @memo_property
    def walk_stacks(self) -> Tuple[Stack, ...]:
        return _walk_stacks_for(
            self.resolved, self.schedule, self.stacks, self.ir, self.spec)

    @memo_property
    def projection_builder(self) -> ProgramProjectionBuilder:
        return _projection_builder(self)


def _projection_builder(structure: ProgramStructure) -> ProgramProjectionBuilder:
    """Build the domain projection factories without exposing the spec."""
    resolved = structure.resolved
    ir = structure.ir
    spec = structure.spec
    phase = structure.schedule

    def block_values() -> Tuple[BlockProjection, ...]:
        return _block_projection_values(structure.blocks)

    blocks = LazyProjection(block_values)

    def graph() -> GraphProjection:
        return GraphProjection(
            model_name=spec.name,
            top_level=tuple(ir.top_level),
            blocks=blocks,
        )

    def stack_values() -> Tuple[StackProjection, ...]:
        return _stack_projection_values(structure.stacks)

    stacks = LazyProjection(stack_values)

    def walk_stage_values() -> Tuple[StageProjection, ...]:
        walked = structure.walk_stacks
        return _walk_stage_projection_values(
            stage for stack in walked for stage in stack.walk_order())

    def walk() -> WalkProjection:
        return WalkProjection(
            model_name=spec.name,
            top_level=tuple(ir.top_level),
            stacks=stacks,
            stages=LazyProjection(walk_stage_values),
        )

    def stream() -> StreamProjection:
        return StreamProjection(
            stream_reads=MappingProxyType(ir.stream_reads),
            stream_read_forms=MappingProxyType(ir.stream_read_forms),
            stream_writes=MappingProxyType(ir.stream_writes),
            blocks=blocks,
        )

    def surface() -> SurfaceProjection:
        return _surface_projection_values(resolved, spec, ir)

    def schedule() -> ScheduleProjection:
        walked = structure.walk_stacks
        return ScheduleProjection(
            walked_stack_names=frozenset(
                stack.name for stack in walked),
            walks_language_model=phase in (None, CHECKPOINT),
        )

    return ProgramProjectionBuilder(
        model_name=spec.name,
        graph=graph,
        walk=walk,
        stream=stream,
        surface=surface,
        schedule=schedule,
    )


def _stacks_for(ir: SpecIRTree, spec: ArchSpec,
                blocks: Tuple[BlockTemplate, ...]) -> Tuple[Stack, ...]:
    """The model as a set of STACKS, each an ordered sequence of stages.

    Order is `ir.spine` — the authored interleave
    `embed_tokens → layers → norm → lm_head` plus aux `group:` stacks,
    copied at `iter_tree`. Ops join `ir.top_level` by
    `SpecIRNode.layer_path`; blocks join by `BlockMeta.layer_path`.

    Recovering the order is not enough on its own: the stacks have to stay
    apart. A `group: true` entry with
    an `aux_kind` is a separate stack: an MTP head, a vision tower, an audio
    encoder. Its tensors live under their own checkpoint namespace, its cost
    belongs in its own bucket, and — the part that was silently wrong — its
    first stage does NOT read the backbone's hidden state. Threading one
    flat sequence handed MiMo's vision tower the 4096-wide language hidden
    state as its input, so every block in the tower computed against a
    width that is not its own.

    Blocks are joined to the layer that declares them by
    `BlockMeta.layer_path` — where in `spec.model` the declaration is —
    never by name and never one-apiece: one ModelLayer expands into as
    many BlockMetas as it has `assignments:` entries (and `read: all`
    visibility groups), and every one of them is that layer's. A name is
    not an address: an MTP head's `layers` shares its name with the
    backbone's (MiMo, LongCat), and a group's non-repeated template
    child shares the group's own name (`mtp` in `mtp`), which let it
    claim the templates of its siblings so `mtp.layers` never became a
    stage.
    """
    by_layer = {tuple(n.layer_path): n for n in ir.top_level
                if n.layer_path}
    # The nodes a pass grafted at the top level after the walk, by the
    # op whose stage it declares runs them (`SpecIRNode.runs_with_op`).
    grafted: Dict[int, Tuple[SpecIRNode, ...]] = {}
    for n in ir.top_level:
        if n.runs_with_op is not None:
            grafted[n.runs_with_op] = (*grafted.get(n.runs_with_op, ()),
                                       n)
    top_order = {n.uid: i for i, n in enumerate(ir.top_level)}
    # What the whole-stream lowering placed ahead of each model-level op
    # (`Program.lowered`): the model root holds them just before it.
    prelude: Dict[Tuple[int, ...], Tuple[SpecIRNode, ...]] = {}
    pending: List[SpecIRNode] = []
    for n in ir.top_level:
        if n.provenance == "lowering":
            pending.append(n)
            continue
        if pending:
            prelude[tuple(n.layer_path)] = tuple(pending)
            pending = []
    by_path: Dict[Tuple[int, ...], List[BlockTemplate]] = {}
    for template in blocks:
        by_path.setdefault(
            tuple(template.meta.layer_path), []).append(template)

    stacks: Dict[str, List[Stage]] = {}
    entry_upstream: Dict[str, Tuple[str, ...]] = {}
    order: List[str] = []
    # The stacks a `group: true` entry opens: each is an index space of
    # its own (`Stack.is_aux`).
    opened: set = set()

    def _add(stage: Stage) -> None:
        if stage.stack not in stacks:
            stacks[stage.stack] = []
            order.append(stage.stack)
        stacks[stage.stack].append(stage)

    def _carry(entry: SpineEntry,
               group: Optional[str]) -> Optional[Carry]:
        stream = ir.stack_reads[tuple(entry.layer_path)].carried
        if stream is None:
            if entry.step_carry is None:
                return None
            name, formal = entry.step_carry
            return Carry(
                owner=f"{group}/{entry.name}" if group else entry.name,
                stream=name, formal=formal,
                next_from=entry.step_carry_next_from, strict=True)
        return Carry(owner=f"{group}/{entry.name}" if group else entry.name,
                     stream=stream,
                     restart_each_pass=ir.stack_reads[
                         tuple(entry.layer_path)].restart_each_pass)

    def _walk(entries, stack: str,
              aux_kind: Optional[str], group: Optional[str] = None,
              carry: Optional[Carry] = None) -> None:
        for entry in entries:
            declared = tuple(entry.inputs)
            if entry.kind == "group":
                if tuple(entry.layer_path) in ir.absent:
                    continue
                # A group is a stack of its own: its own namespace, cost
                # bucket and index space. The schema has every group
                # declare an `aux_kind` (`ModelLayer`), which names what
                # the stack is for and decides none of that.
                inner_stack = entry.name
                opened.add(inner_stack)
                if declared:
                    entry_upstream.setdefault(inner_stack, declared)
                # A repeated group around a block that does not repeat
                # itself (DeepSeek's `mtp`) declares the carried stream
                # on the group; its block stages are the chain.
                _walk(entry.children, inner_stack,
                      entry.aux_kind or aux_kind, group=entry.name,
                      carry=_carry(entry, None))
                continue
            if entry.kind == "op":
                path = tuple(entry.layer_path)
                if path in ir.fused_layers:
                    continue        # its fused kernel stands later
                node = by_layer.get(path)
                if node is None:
                    raise ValueError(
                        f"model layer {entry.name!r} (spec.model "
                        f"{list(path)}) has no node in the IR tree")
                _add(OpStage(entry=entry, stack=stack,
                             aux_kind=aux_kind, upstream=declared,
                             node=node, prelude=prelude.get(path, ()),
                             grafted=grafted.get(node.uid, ()),
                             order=top_order))
                continue
            own = _carry(entry, group)
            for template in by_path.get(tuple(entry.layer_path), ()):
                _add(BlockStage(entry=entry, stack=stack,
                                aux_kind=aux_kind, upstream=declared,
                                carry=own if own is not None else carry,
                                template=template))

    _walk(ir.spine, "", None, group=None)
    # A grafted node names the model-level op whose stage runs it; one
    # that names anything else (a stack's component, another graft) has
    # no stage, and is refused here rather than run nowhere.
    ops = {stage.node.uid for stages in stacks.values()
           for stage in stages if isinstance(stage, OpStage)}
    stray = sorted(uid for uid in grafted if uid not in ops)
    if stray:
        raise ValueError(
            f"{spec.name}: nodes grafted at the top level name uids "
            f"{stray} as the op whose stage runs them, and no model-level "
            f"stage is that op")
    encoders = spec.encoder_groups()
    named = {tuple(entry.layer_path): entry.name
             for entry in ir.spine}
    modes = {entry.stack_name: entry.speculative_mode
             for entry in ir.spine if entry.speculative_mode}
    reruns = {named[path]: named[called]
              for path, called in ir.group_ties.items()}
    return tuple(Stack(
        name=k,
        aux_kind=next((st.aux_kind for st in stacks[k] if st.aux_kind), None),
        speculative_mode=modes.get(k),
        stages=tuple(stacks[k]),
        upstream=entry_upstream.get(k, ()),
        is_aux=k in opened,
        encoder=k in encoders,
        reruns=reruns.get(k)) for k in order)


def _walk_stacks_for(resolved: ResolvedSpecSource,
                     schedule: Optional[str], stacks: Tuple[Stack, ...],
                     ir: SpecIRTree, spec: ArchSpec) -> Tuple[Stack, ...]:
    """The stacks this program's walk evaluates (`encode_stack`), in the
    order it evaluates them: every cross-stack read after its producer
    (`_dependency_ordered`). The language model reads an encoder's output
    as a handoff (`handoffs`), not by walking the encoder."""
    ordered = _dependency_ordered(stacks, ir, spec)
    if resolved.site is not None:
        # An isolated component is one stage, walked as its call site's
        # stack whatever that is, handed what its call hands over
        # (`CallSite.formals`).
        return ordered
    encode_stack = (None if schedule in (None, CHECKPOINT)
                    else schedule)
    if encode_stack is not None:
        # An encoder that runs another's weights (`Stack.reruns`) walks
        # beside that one, which holds them, at no item of its own.
        (own,) = [st for st in ordered if st.name == schedule]
        return tuple(st for st in ordered
                     if st.name in (schedule, own.reruns))
    language = tuple(st for st in ordered if not st.is_encoder)
    if schedule != CHECKPOINT:
        return language
    # The language model reads what the encoders hand over, not their
    # walk, so the encoders follow it.
    return language + tuple(st for st in ordered if st.is_encoder)


def _block_templates(ir: SpecIRTree) -> Tuple[BlockTemplate, ...]:
    return tuple(BlockTemplate(meta=meta, roots=tuple(roots))
                 for meta, roots in ir.blocks)


def _block_projection_values(
    blocks: Tuple[BlockTemplate, ...]) -> Tuple[BlockProjection, ...]:
    return tuple(
        BlockProjection(
            nodes=tuple(template.nodes()),
            iteration_owner=template.meta.iteration_owner,
            layer_indices=template.layer_indices,
        )
        for template in blocks
    )

def _stack_projection_values(
    stacks: Tuple[Stack, ...]) -> Tuple[StackProjection, ...]:
    return tuple(
        StackProjection(
            name=stack.name,
            stages=tuple(
                _stage_projection(stage)
                for stage in stack.stages
            ),
        )
        for stack in stacks
    )

def _walk_stage_projection_values(
    stages: Iterator[Stage]) -> Tuple[StageProjection, ...]:
    return tuple(
        _stage_projection(stage) for stage in stages
    )

def _stage_projection(stage: Stage) -> StageProjection:
    if isinstance(stage, BlockStage):
        iterations = stage.template.layer_indices
        meta = stage.template.meta
        if meta.stored_indices is None:
            stored = None
        else:
            by_iteration = dict(zip(
                meta.layer_indices, meta.stored_indices, strict=True))
            stored = tuple(by_iteration[i] for i in iterations)
    else:
        iterations = (None,)
        stored = None
    return StageProjection(
        identity=id(stage),
        roots=tuple(stage.roots),
        iterations=iterations,
        stored_iterations=stored,
    )

def _surface_projection_values(resolved: ResolvedSpecSource, spec: ArchSpec,
                               ir: SpecIRTree) -> SurfaceProjection:
    site = resolved.site
    component_inputs = None
    if site is not None:
        if site.component is None:
            raise ValueError(
                "an isolated call site names no component, so its surface "
                "projection has no component inputs")
        component_inputs = ComponentInputsProjection(
            names=tuple(spec.get_block(site.component).inputs),
            stack=site.stack if site.encoder is not None else None,
            formals=tuple(site.formals),
        )
    readers = spec.model_input_readers()
    encoders = spec.encoder_groups()
    reader_stacks = {
        name: next(
            (group.name for _layer, group in readers[name]
             if group is not None and group.name in encoders),
            None,
        )
        for name in spec.model_inputs
    }
    return SurfaceProjection(
        component_inputs=component_inputs,
        dim_values=MappingProxyType(resolved.dim_values),
        declared_inputs=MappingProxyType(spec.model_inputs),
        reader_stacks=MappingProxyType(reader_stacks),
        stream_names=frozenset(ir.streams),
        encoder_edges=tuple(
            EncoderEdgeProjection(
                reader=layer, name=ref, stream=stream, stack=group.name)
            for layer, ref, stream, group in spec.encoder_edges()
        ),
    )
