"""`Program` — the compatibility facade for an analysis's immutable inputs.

It still owns the public query surface callers have, but no longer owns the
authored structure or projection construction.  `program_structure` builds the
blocks, stacks, walk, and domain projections; this module delegates to it and
keeps the evaluator-facing names stable.

Two decisions are recorded here.

**The graph is the existing `SpecIRTree`, not a new type.** The designed layer-B
`SpecNode` was "today's SpecIRNode, tightened": fields grouped into `scope` /
`decl` sub-objects, the parallel string channel (`inputs` beside `inputs_obj`,
`dims_raw` beside `dims`) dropped. That is ergonomics, not capability —
`SpecIRNode` already carries a tree-unique `uid`, object-ref inputs, resolved
dims, propagated role, and the dispatch-zone flag, which is everything a walk
needs. Rebuilding it would also mean rebuilding `iter_tree`, and that walker is
where adapter transparency, call-site renames, HF weight naming and multiplicity
accumulation live — a thousand lines of accumulated correctness that is not what
is wrong with the engine. So `Layer` keys on `SpecIRNode.uid` and the builder
stays.

**Walking the IR removes two of the walk's four scope dimensions.** `iter_tree`
resolves `op: <param>` before emitting, so the callee-params frame has nothing
left to do; it precomputes `in_dispatch_zone` per node, so the zone set does too.
The engine needs those stacks because it walks `BlockGraph` — the authored
syntax, with the holes still in it. Walking the resolved graph instead, a frame
carries only the dim binding and the sibling results.

Structural queries stay outside the evaluator because they classify (MHA vs GQA
vs MLA, dense vs MoE, which layer index belongs to which assignment) and
classification does not depend on whether dims are ints or symbols.  The
compatibility methods below remain the public names, while the one owner of the
underlying structure is `ProgramStructure`.

**The program indexes own the reverse side of that surface.** `GraphIndex`
owns uid and block lookup, `WalkIndex` stack and occurrence lookup, and the
stream/surface indexes own their own projections. `ProgramStructure` constructs
those explicit projections; an index consumes its projection, not the program. The
lazy `ProgramIndex` facade keeps `Program` the compatibility API, so extracting
the indexes does not rewrite the evaluator or the fused view.

**What the IR does not name, `program_structure` does.** Keeping `SpecIRNode` settles
the NODE; it leaves two shapes with no type of their own, and both cost the same
way. `SpecIRTree.blocks` holds a block as a bare `(BlockMeta, roots)` tuple, so
every fact about a template — its layer count, its declared inputs, the dims its
assignment rebinds — had to be a free function unpacking the tuple again. And a
stage of the model is either such a tuple or a node, discriminated by
`isinstance(entry, tuple)` at each of the four places one is handled.

`BlockTemplate` is the first; `Stage` / `OpStage` / `BlockStage` is the second,
and it turns that discrimination into one dispatch. Neither is a new
representation — they wrap what `iter_tree` already produced, and the tree stays
the source of truth.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import (
    Any, ClassVar, Dict, FrozenSet, Iterator, List, Mapping,
    Optional, Sequence, Tuple, Union,
)

from ..ops import (DISPATCH_OP, is_dispatch_boundary,
                   is_identity_source, lookup_of)
from ..op_contract import preserved_input_position
# `HISTORY_AXIS` is re-exported for the walk, which binds a `read: all`
# value's history axis to it.
from ..schema import HISTORY_AXIS as HISTORY_AXIS, parse_input_ref
from ..schema.spec import ArchSpec
from ..spec_tree import (
    STACK_ENTRY, InputRef, PublishedSpecIRTree, SpecIRNode, SpecIRTree,
    TreeStream, ir_dim_symbols, ir_to_leaf, iter_leaves, iter_tree, layer_at,
    require_module,
    scope_prefix,
)
from .binding import Binding
from .copies import copy_factors_of
from .dim import as_python, equal, eval_dim_expr, names_of, value_of
from .layer import Layer
from .node import Evaluable
from .occurrence import Occurrence, Reference, Source
from .program_index import Handoff, ModelInput, ProgramIndex
from .launch import FusedNode
from .program_surface import (
    LookupSite, ProgramNode, TiedRead, WholeStreamPairing as WholeStreamPairing,
)
from .program_structure import (
    _depth_first, BlockStage, BlockTemplate, Carry as Carry,
    Contribution, LayerRead, OpStage, ProgramStructure, ResolvedSpecSource,
    Stack, Stage, layer_reads,
)
from .op_ref import OpRef
from .refusal import SpecRefusal
from .storage import StorageKind
from ..loop_schedule import Execution, ExecutionSchedule
from pydantic import BaseModel

from backend.code_trace.memo import memo_property

#: A lookup's ids need not begin at a model input: `token_sample` and
#: `token_block` are the graph's own typed token producers.  The sentinel is
#: internal — the public fact is `OpSpec.output_kind == "tokens"`.
GENERATED_TOKENS = "__generated_tokens__"



def _outermost_readers(roots: Sequence[SpecIRNode],
                       name: str) -> Iterator[SpecIRNode]:
    """The nodes under `roots` that read stream `name`, outermost first: a
    component call that names it binds its body to the same tensor, and
    the body's nodes carry the caller's name for it (`iter_tree` walks a
    formal up to the caller's ref), so only the call is a reading
    position."""
    for node in roots:
        if any(ref.external_sid == name for ref in node.inputs_obj or ()):
            yield node
            continue
        yield from _outermost_readers(node.children, name)


def _resolved(value: Any, frame: Mapping[str, Any]) -> Any:
    """`value` (a stored-axis declaration, as dumped) with every string that
    is a dim expression of `frame` replaced by its value; other strings (a
    world, a fit) stay as written."""
    if isinstance(value, BaseModel):
        value = value.model_dump()
    if isinstance(value, dict):
        return tuple(sorted((k, _resolved(v, frame)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_resolved(v, frame) for v in value)
    if isinstance(value, str):
        try:
            resolved = eval_dim_expr(value, frame)
        except (SyntaxError, TypeError, ValueError):
            return value
        return value if names_of(resolved) else str(resolved)
    return value



@dataclass(frozen=True)
class StreamPairing:
    """One element of an appended stream and the iteration that reads it
    (`Program.stream_pairings`).

    `writer` / `reader` are model layer names and `writer_stack` /
    `reader_stack` the `Stack` each runs in ("" for the backbone).
    `writer_iteration` is the iteration of the appending stack the element
    was appended after (-1: that stack's input). `reader_port` is the formal
    the element binds when the reader names the stream in `inputs:`
    (`inner` false), or the node that reads it when a component does
    (`inner` true); `reader_uid` is the IR node: the reading stage's first
    root, or the reading node. The uid is shared by every iteration of one
    template, which is evaluated once.
    """

    stream: str
    element: int
    writer_stack: str
    writer: str
    writer_iteration: int
    reader_stack: str
    reader: str
    reader_iteration: int
    reader_port: str
    reader_uid: int
    inner: bool


@dataclass(frozen=True)
class Headline:
    """The sizes a model card leads with (`Program.headline`): the dims the
    spec declares at model level, and the backbone's layers.

    `hidden` and `vocab` every language model declares. The rest belong to
    one family each — a KV-head count to grouped attention, `d_ffn` to a
    dense FFN, the LoRA ranks to MLA — and are None where the spec does not
    declare them; none is filled in from another dim. Which attention layers
    read which of them is `Analysis.attention_families`.

    `dense_layers` are the backbone layers whose block runs a dense FFN
    (`BlockTemplate.runs_dense_ffn`), alone or beside its experts, read off
    the layer groups the spec declares — DeepSeek's `first_k_dense_replace`
    prefix and Step's or MiMo's per-layer MoE lists alike. `intermediate` is
    the dense FFN's width: None for a model with no dense FFN layer,
    whatever the config's `intermediate_size` says, because no layer of it
    runs that width."""

    hidden: int
    vocab: int
    #: Stored layers: a looped stack's loop range counts once.
    layers: int
    dense_layers: Tuple[int, ...]
    heads: Optional[int]
    kv_heads: Optional[int]
    intermediate: Optional[int]
    head_dim: Optional[int]
    kv_lora_rank: Optional[int]
    q_lora_rank: Optional[int]
    qk_rope_dim: Optional[int]
    #: A looped backbone's `(first, last, passes)` stored range, None
    #: without a loop (`ExecutionSchedule.loop`).
    loop: Optional[Tuple[int, int, int]] = None


@dataclass(frozen=True)
class HandedTensor:
    """One tensor an encoder hands the language model, per request: `rows`
    rows of `width` values. The language model reads it as `[B, rows,
    width]`; the encode walk at one request is where both numbers come
    from (`transforms.Deployment.handed_over`)."""

    rows: int
    width: Any
    #: Bytes per value: the producing leaf's activation format under the
    #: deployment's precision (`traffic.produced_width`).
    value_bytes: float


@dataclass(frozen=True)
class Program:
    """Spec + walked graph. Immutable, shareable, and cheap to hold:
    `iter_tree` is memoised on the ResolvedSpec."""

    #: The resolved source, typed by the fields the structure owner reads.
    #: Runtime callers may use any structural implementation of the protocol,
    #: which keeps the loader's `ResolvedSpec` ingestion path uncoupled.
    resolved: ResolvedSpecSource
    ir: PublishedSpecIRTree
    #: Which stacks the walk evaluates. None is the language model — every
    #: stack but the encoders, as prefill and decode run it; an encoder
    #: stack's name is that encoder alone, as the encode phase runs it
    #: (`encoding`); `CHECKPOINT` is every stack, the language model in its
    #: phase and each encoder in its own (`checkpoint`) — what a question
    #: about the whole checkpoint, its tensors and its weights, walks. The
    #: graph is the same; only the schedule differs.
    schedule: Optional[str] = None
    CHECKPOINT: ClassVar[str] = ProgramStructure.CHECKPOINT

    def __post_init__(self) -> None:
        if not isinstance(self.ir, PublishedSpecIRTree):
            raise TypeError(
                "Program requires a PublishedSpecIRTree, not a raw, partial, "
                "or scope-local tree"
            )


    @classmethod
    def of(cls, resolved: ResolvedSpecSource,
           ir: Optional[PublishedSpecIRTree] = None) -> "Program":
        return cls(
            resolved=resolved,
            ir=ir if ir is not None else iter_tree(resolved),
        )

    def encoding(self, stack: str) -> "Program":
        """This program as the encode phase walks it: encoder stack `stack`
        alone, from its own media inputs."""
        encoders = sorted(st.name for st in self.stacks if st.is_encoder)
        if stack not in encoders:
            raise ValueError(
                f"{self.spec.name}: {stack!r} is not an encoder stack of this "
                f"model; its encoders are {encoders}")
        return Program(resolved=self.resolved, ir=self.ir, schedule=stack)

    def checkpoint(self) -> "Program":
        """This program walking every stack, each in its own phase."""
        return Program(resolved=self.resolved, ir=self.ir,
                       schedule=self.CHECKPOINT)

    @property
    def encode_stack(self) -> Optional[str]:
        """The encoder an encode-phase program walks alone, else None."""
        return (None if self.schedule in (None, self.CHECKPOINT)
                else self.schedule)

    @property
    def walks_language_model(self) -> bool:
        return self.schedule in (None, self.CHECKPOINT)

    @property
    def spec(self) -> ArchSpec:
        return self.resolved.spec

    @memo_property
    def index(self) -> ProgramIndex:
        """The read-only reverse indexes for this program's public queries.

        `Program` remains the compatibility surface.  `ProgramStructure` owns
        the projection factories; this facade only wires that builder into
        `ProgramIndex` and never captures one of its own methods.
        """
        return ProgramIndex(builder=self._structure.projection_builder)

    @memo_property
    def _structure(self) -> ProgramStructure:
        return ProgramStructure(
            resolved=self.resolved, ir=self.ir, schedule=self.schedule)


    def block_label(self, template: BlockTemplate) -> str:
        """The short name `template` goes by (`MLA + MoE FFN`): the one the
        architecture diagram's block cards show, so a block reads the same
        on every page; its full template name stays its identity
        (`BlockMeta.short_name`)."""
        return template.meta.short_name

    @property
    def architectures(self) -> Tuple[str, ...]:
        """The checkpoint's `config.architectures`: the model class a serving
        framework's model registry dispatches on (sglang's
        `Qwen3MoeForCausalLM`)."""
        config = self.resolved.config
        if not isinstance(config, dict):
            return ()
        return tuple(str(n) for n in config.get("architectures") or ())

    def sinkhorn_iters(self, fields: Tuple[str, ...]) -> Optional[int]:
        """The hyper-connection Sinkhorn round count the checkpoint config
        states, at the first of `fields` it has — the same contract as
        `scan_chunk_size` above, for the other kernel argument that keys a
        cell (`mhc_pre`). None when the config states none of them, and for
        a framework that declares no fields at all."""
        return self._config_int(fields, "the hyper-connection Sinkhorn "
                                        "round count", nested=True)

    def scan_chunk_size(self, fields: Tuple[str, ...]) -> Optional[int]:
        """The Mamba-2 scan chunk the checkpoint config states, at the first
        of `fields` it has — the order a serving framework reads them in,
        which the caller holds and passes as plain names
        (`FrameworkBinding.ssm_chunk_size_from`: vLLM and sglang read
        `mamba_chunk_size`, then `chunk_size`). It is a kernel argument, not
        a graph fact, so no dim binds it. None when the config states none
        of them: no framework fallback stands in. A field that is present
        but not a positive integer is refused, not skipped."""
        return self._config_int(fields, "the Mamba-2 scan chunk")

    def _config_int(self, fields: Tuple[str, ...], what: str, *,
                    nested: bool = False) -> Optional[int]:
        """The positive integer the checkpoint config states at the first of
        `fields` it has. The one reader for every kernel ARGUMENT that keys
        a cell — the scan chunk and the Sinkhorn rounds — because they differ
        only in which fields they read and what to call the value when it is
        malformed.

        `nested` also looks inside `text_config`, which is where a
        multimodal checkpoint keeps the language model's own settings: GLM-5.3
        carries `text_config.hc_sinkhorn_iters` and nothing at the top level,
        so a top-level-only reader found none and every `mhc_pre` cell was
        dropped as an unresolvable axis. Off by default — `scan_chunk_size`
        reads top-level fields today and widening it would add cells to
        plans that are already measured, which is a separate change with its
        own diff on the baselines."""
        config = self.resolved.config
        if not isinstance(config, dict):
            return None
        sources = [config]
        text = config.get("text_config") if nested else None
        if isinstance(text, dict):
            sources.append(text)
        for name in fields:
            value = next((src.get(name) for src in sources
                          if src.get(name) is not None), None)
            if value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(
                    f"the checkpoint config's `{name}` ({what}) is "
                    f"{value!r}, not a positive integer")
            return int(value)
        return None

    def is_for(self, resolved: ResolvedSpecSource) -> bool:
        """Whether this program was walked for `resolved`. The eval walk folds
        one shared CLONE (memoised on the ResolvedSpec), so the program's
        `resolved` is never the caller's OBJECT — but the clone keeps the same
        underlying `config`. Identity on config catches a program built for a
        DIFFERENT model without rejecting every walk-produced one. Kept here so
        callers ask the program rather than reach into `resolved.config`."""
        return self.resolved.config is resolved.config

    @memo_property
    def lookups(self) -> Dict[int, "LookupSite"]:
        """Leaf uid → the row gather it makes (`OpSpec.lookup`), resolved
        to this graph: the port its ids arrive on, and the uid holding the
        table — the leaf itself for a lookup into its own weight, else the
        stored parameter on its declared table port. A tied lookup executes
        against its owner's table, so the site names that owner: storage is
        one fact, the lookup's rows are billed to the reader. Every reader
        of the fact asks here: the model-input check (the ids port reads
        ids), the storage kind (`as_stored`: a gathered tensor is a TABLE),
        and the traffic law (`traffic._table_read_fractions`: the rows
        read)."""
        out: Dict[int, LookupSite] = {}
        for node in self.nodes():
            if node.children:
                continue
            lookup = lookup_of(node.declaration)
            if lookup is None:
                continue
            # Both ports are inside the op's arity (`Lookup.check`), and the
            # loader refuses a node wired with fewer inputs than that.
            table = node.uid
            if not lookup.owns_table:
                src = tuple(node.inputs_obj)[lookup.table].src
                if src is None or not is_identity_source(src.op):
                    raise SpecRefusal(
                        f"{self.spec.name}: {node.display_path} ({node.op}) "
                        f"gathers rows from the table on input "
                        f"{lookup.table}, which reads "
                        f"{self._read_by(node, lookup.table)}, not a stored "
                        "parameter",
                        declaration="in",
                        fix=f"pass the table as input {lookup.table} of "
                            f"{node.display_path}: a `parameter_tensor` "
                            "with `shape: [<rows>, <row width>]`",
                        node=node.display_path)
                table = src.uid
            if node.tied_to_uid is not None:
                table = node.tied_to_uid
            out[node.uid] = LookupSite(ids=lookup.ids, table=table)
        return out

    @memo_property
    def host_offloadable(self) -> FrozenSet[int]:
        """The uids whose stored weight a serving framework can keep in host
        memory (`GraphNode.host_offload`): DeepSeek-V4.1's Engram and
        Qwen's PLE n-gram tables under vLLM's Engram `cpu_offload`. A
        deployment that offloads leaves them out of the GPU's weights. The
        walk refuses the declaration on a node that stores nothing."""
        return frozenset(
            node.uid for node in self.nodes() if node.host_offload is not None)

    @memo_property
    def read_aliases(self) -> Dict[int, Dict[int, "TiedRead"]]:
        """Node uid → the uids whose STORED tensors it reads, when they are
        not its own, each as a `TiedRead`: the share its declared weight is
        of the one stored (1 for a tied LM head; W_UK's share of `kv_b_proj`
        for absorbed MLA's `q_absorbed_nope`), and whether the tie is a
        split at load (`SpecIRNode.split_at_load`). A tied LM head executes
        a full vocab projection every step, but the tensor it streams is the
        embedding's — one stored copy, two readers. Storage stays single
        (the checkpoint's own account); the READ side bills whoever moves
        the bytes.

        The fact is the tie resolved at build (`SpecIRNode.tied_to_uid`).
        Iterated, a value is the uids, in the shape `Rewrite.origins` gives
        a fused node — "my weights are those nodes'" — so traffic consults
        both through one lookup.

        The pieces a stored tensor is split into at load partition it: their
        shares sum to one. A shared `module:` address whose readers do not
        (two GEMMs each running the whole tensor, which is a `tied_weight:`,
        or pieces that leave part of it unread) is refused here, before any
        walk prices it, because a split is the only thing that address
        means. That there are at least two pieces is structural and refused
        earlier, where the tree ties the address
        (`spec_tree.finalization._tie_shared_modules`); the sum needs each
        reader's resolved declared weight, which is read here.

        A piece's share is a count of the stored tensor's rows, not a
        contiguous slice of them: `kv_b_proj` stores each head's W_UK rows
        and W_UV rows interleaved (`[n_heads × (qk_nope + v), kv_lora]`), so
        W_UK is `qk_nope / (qk_nope + v)` of every head's rows. A piece's
        shape is that row count (`traffic.Streamed.piece_rows`), and a cut
        of whole heads keeps the share on every rank.
        """
        aliases: Dict[int, Dict[int, TiedRead]] = {}
        pieces: Dict[int, Fraction] = {}
        self.refuse_loop_ties()
        for node in self.nodes():
            if node.tied_to is None:
                continue
            if node.tied_to_uid is None:
                raise ValueError(
                    f"{self.spec.name}: {node.display_path} declares "
                    f"`tied_weight.to: {node.tied_to}` but the tree was never "
                    f"finalized (`finalize_ir_tree` resolves it)")
            # A resolved extent can still be a `Dim` (custom-op shape laws
            # carry their expression beside the value). `Fraction` asks for a
            # Python Rational, not a sympy one, so ground the exact number
            # first.
            mine, held = (
                as_python(value_of(
                    math.prod(ir_to_leaf(n, "", self.spec.custom_ops or {}).shape)))
                for n in (node, self.by_uid(node.tied_to_uid)))
            share = Fraction(mine, held)
            aliases[node.uid] = {node.tied_to_uid: TiedRead(
                share, node.split_at_load)}
            if node.split_at_load:
                # Keyed by the holder the piece's own graph split: a looped
                # stack's later pass splits its own holder, tied on to the
                # owner pass's, and each graph's pieces partition their own.
                pieces[node.split_of] = (
                    pieces.get(node.split_of, Fraction(0)) + share)
        for holder, total in pieces.items():
            if not equal(total, 1):
                stored = self.by_uid(holder)
                raise ValueError(
                    f"{self.spec.name}: the weights stored at module "
                    f"{stored.module_name!r} ({stored.display_path}) are split "
                    f"at load into pieces covering {total} of it. A shared "
                    f"`module:` address declares that split, so its readers' "
                    f"declared weights must partition the stored tensor; a "
                    f"reader that runs the whole tensor is a `tied_weight:`.")
        return aliases

    @memo_property
    def loop_ties_checked(self) -> bool:
        """`refuse_loop_ties`, asked once: the walk asks it before it
        evaluates anything (`Evaluator.__init__`) and every reader of a tie
        through `read_aliases`, so no path prices a looped stack whose later
        pass reads another tensor than its owner stores."""
        for node in self.nodes():
            if node.tied_to is not None:
                self._refuse_another_tensor(node)
        return True

    def refuse_loop_ties(self) -> None:
        _ = self.loop_ties_checked

    def _refuse_another_tensor(self, node: SpecIRNode) -> None:
        """A looped stack's later pass reads its owner's tensor whole
        (`_tie_loop_passes` paired them by address and declaration). It is
        the same tensor only if it resolves to the same shape and the same
        axis contracts in both frames: one address, one shape and one
        spelling `parts: n_heads` under two bindings of `n_heads` are two
        cuts of the tensor. Every dim expression the stored axes and split
        spell is compared at the value its node's frame binds; a dim the
        node binds and no stored field spells takes no part."""
        index = self.block_of(node.uid)
        if (node.split_at_load or index is None
                or self.blocks[index].meta.loop_owner is None):
            return
        owner = self.by_uid(node.tied_to_uid)
        custom = self.spec.custom_ops or {}

        def identity(n: SpecIRNode) -> Tuple[Any, ...]:
            frame = {**n.frame, **n.dims}
            return (tuple(ir_to_leaf(n, "", custom).shape),
                    _resolved(n.weight_axes, frame),
                    _resolved(n.stored_split, frame))

        if identity(node) != identity(owner):
            raise SpecRefusal(
                f"{node.display_path}: pass {self.blocks[index].meta.pass_} "
                f"of a looped stack reads the stored layer's weight at "
                f"{node.weight_name!r}, which it binds to another shape or "
                f"axis cut than its pass-1 invocation does "
                f"({identity(node)} vs {identity(owner)})",
                declaration="per_layer.assign[].dims",
                fix="a later pass runs the stored layer's weights as stored; "
                    "bind the dims they are cut by as pass 1 does")

    @memo_property
    def embeddings_tied(self) -> bool:
        """Whether an input embedding table and a projection share one
        stored weight (HF's `tie_word_embeddings`): some `read_aliases`
        edge joins a lookup table (`lookups`) to a node that is not one.
        An MTP head reading the LM head's weight is a shared weight too,
        but neither end gathers rows, so it does not tie the embeddings."""
        tables = {site.table for site in self.lookups.values()}
        return any(
            (reader in tables) != (target in tables)
            for reader, targets in self.read_aliases.items()
            for target in targets)

    # -- the base dim binding --------------------------------------------

    @memo_property
    def base_binding(self) -> Binding:
        """The spec's dims, as the root frame. Nothing added.

        What an unstated dim means is a property of the spec LANGUAGE, not of
        whoever is reading it, so it is settled in `dim_resolution.resolve_dimensions`
        and arrives already applied. This class used to carry its own copy of
        that table; so does `SpecEngine.__init__`. Three tables meant the same
        model could present a different dim environment depending on which
        consumer asked — and two of the entries in this one were provably dead
        on the whole corpus, because the loader had already bound them.

        None of them are marked lookup-derived. A default that COPIES another
        symbol materialises its value once and thereafter stands alone, so
        sharding it divides it exactly once, which is what lets expert
        parallelism take `n_expert_copies` while the routing denominator
        `n_experts` — never in any policy — stays whole.

        The root frame is TRACKED: every dim is a `Dim` carrying its symbol
        beside its number, and every child bind inherits the wrapping
        (`Binding._identify`). This is what lets a `params_fn`'s arithmetic
        answer `C·s_conv_kernel` and `49152` at once — the projection already
        splits the two (`expr_of` / `value_of`), and a consumer that needs
        the number coerces, so nothing downstream has to pick.
        """
        return Binding(_tracked=True).child_map(dict(self.resolved.dim_values))

    # -- structure ------------------------------------------------------

    @memo_property
    def model_inputs(self) -> Mapping[str, ModelInput]:
        """The spec's `model_inputs:`, each with the encoder stack that reads
        it. `ArchSpec._check_model_inputs` holds every input to at least one
        reader, the token ids to the language model and a media input to the
        encoders; the readers' own declarations are held to it as the walk
        binds them (`check_model_input_reader`).

        An isolated component (`ResolvedSpec.site`) receives its formals,
        as its call in the model hands them over (`CallSite.formals`); that
        model's program held them to their readers. A call in an encoder
        keeps its encoder stack (`isolate_resolved`)."""
        return self.index.model_inputs

    def _cut_align(self, name: str) -> Optional[Any]:
        """The resize factor (`align`) of the processor's cut reading model
        input `name` (`processor_step: cut`, `patchify`), as the tree bound
        it on that node; None when no cut reads it. Two cuts of one input
        at different factors leave its least item undecided: refused."""
        return self.index.cut_align(name)

    @memo_property
    def walked_inputs(self) -> Mapping[str, ModelInput]:
        """The model inputs this program's walk reads: the token ids for the
        language model, an encoder's own media for that encoder."""
        return self.index.walked_inputs

    @memo_property
    def handoffs(self) -> Tuple["Handoff", ...]:
        """Every edge from an encoder into the language model, as the spec
        declares it (`ArchSpec.encoder_edges`, `prompt_slots`): the name the
        language model reads, the encoder stack producing it, and which
        prompt positions it fills. The one map the prompt length and the
        handed-over tensors are both read from."""
        return self.index.handoffs

    def check_model_input_reader(
            self, node: SpecIRNode,
            bound: Mapping[Tuple[int, int], Any],
            arity: Mapping[int, int]) -> None:
        """What `node` declares it takes from a model input, held to what
        the model input declares, as the walk bound its inputs (`bound`:
        `Walk.input_references`, each a reference naming the model input
        it reads, if any; `arity`: how many inputs the walk bound per node —
        none for a source op, whatever edge a caller wired to it).

        A table lookup reads ids: its id input is a model input with no
        width (token ids, audio codebook ids), followed through the
        component formals that pass it, or the output of an op that declares
        `output_kind: tokens` (a sampled id, a constructed speculative query
        block). Any other reader that declares the rank and row width it
        takes on that port (a patch projection's `in`) takes the model
        input's own: `model_inputs.width` is what the tensor is, and a
        reader that says otherwise is a wrong edge or a wrong width.

        An isolated component's inputs are its call's formals
        (`ResolvedSpec.site`), which the model's own walk held to their
        readers: nothing is checked again."""
        if self.resolved.site is not None:
            return
        inputs = self.model_inputs
        read = arity[node.uid]
        site = self.lookups.get(node.uid)
        if site is not None:
            origin = self._ids_read(node, site.ids, bound, arity)
            if origin == GENERATED_TOKENS:
                return
            if origin is None or inputs[origin].width is not None:
                what = (f"model input {origin!r} of width "
                        f"{inputs[origin].width!r}" if origin is not None
                        else self._read_by(node, site.ids))
                raise SpecRefusal(
                    f"{self.spec.name}: {node.display_path} "
                    f"({node.op}) looks ids up in a table, and its id "
                    f"input reads {what}",
                    declaration="inputs",
                    fix="read a model input of ids with no width — "
                        "`input_ids: {kind: tokens}`, or an audio "
                        "codebook `{kind: audio}` — passed through the "
                        "component formals that reach the lookup",
                    node=node.display_path)
            return
        dims = dict(self.resolved.dim_values)
        for at in range(read):
            origin = bound[(node.uid, at)].model_input
            if origin is None:
                continue
            entry = inputs[origin]
            if entry.kind in ("image", "video"):
                # `patchify` reads the image or video whole; its own
                # contract holds the rank and the sides.
                continue
            takes = self._port_takes(node, at)
            if not takes:
                continue
            rank = 3 if entry.width is not None else 2
            width = (value_of(eval_dim_expr(entry.width, dims))
                     if entry.width is not None else None)
            if any(len(axes) == rank and (
                    width is None or axes[-1] is None
                    or axes[-1] == width)
                   for axes in takes):
                continue
            raise SpecRefusal(
                f"{self.spec.name}: {node.display_path} ({node.op}) "
                f"takes {[['*' if a is None else a for a in axes] for axes in takes]} "
                f"on input {at}, "
                f"which reads model input {origin!r} declared "
                f"{'[B, rows, ' + repr(entry.width) + ' = ' + str(width) + ']' if width is not None else '[B, rows]'}",
                declaration="model_inputs",
                fix=f"write `model_inputs.{origin}.width` as the width "
                    f"{node.display_path} takes in, or read the input "
                    f"that has it",
                node=node.display_path)

    def _ids_read(self, node: SpecIRNode, index: int,
                  bound: Mapping[Tuple[int, int], Any],
                  arity: Mapping[int, int]) -> Optional[str]:
        """The model input of ids input `index` of `node` reads: directly,
        or through a one-input view op that only lays the same ids out
        again (MiMo's `pad_rows`, the processor repeating a clip's last
        frame to a whole group), or the internal marker for a token-producing
        op."""
        if index >= arity.get(node.uid, 0):
            return None
        direct = bound[(node.uid, index)].model_input
        if direct is not None:
            return direct
        reference = bound[(node.uid, index)]
        if not isinstance(reference, Reference):
            # A carried value is resolved into a Reference only at analysis
            # close. A strict step-loop carry is closed at the schema and
            # evaluator as a token edge, so a lookup may read its generated
            # exits; an ordinary carried stream is not an ids edge.
            if reference.model_input is not None:
                return reference.model_input
            if reference.strict:
                return GENERATED_TOKENS
            raise ValueError(
                f"{self.spec.name}: {node.display_path} reads a carried "
                "stream as lookup ids; bind a token-producing edge instead")
        sources = tuple(
            source for _at, at_sources in reference.table
            for source in at_sources)
        model_inputs = self.resolved.spec.model_inputs
        origins: set[Optional[str]] = set()
        for source in sources:
            source_node = self.by_uid(source.occurrence.uid)
            if source_node is node:
                continue
            if not isinstance(source_node, SpecIRNode):
                return None
            if source_node.produced_kind(model_inputs, source.port) != "tokens":
                return None
            leaf, leaf_port = self.output_leaf(source_node, source.port)
            if leaf is node:
                continue
            if not isinstance(leaf, SpecIRNode):
                continue
            if leaf.produced_kind(model_inputs, leaf_port) != "tokens":
                return None
            position = (
                preserved_input_position(leaf.declaration)
                if leaf.declaration is not None else None
            )
            origin = (
                GENERATED_TOKENS if position is None
                else self._ids_read(leaf, position, bound, arity)
            )
            origins.add(origin)
        if not origins or len(origins) != 1:
            return None
        return next(iter(origins))

    def _read_by(self, node: SpecIRNode, index: int) -> str:
        """What input `index` of `node` names, for a refusal."""
        refs = tuple(node.inputs_obj or ())
        if index >= len(refs):
            return "nothing"
        ref = refs[index]
        if ref.src is not None:
            return f"the output of {ref.src.display_path!r}"
        return f"{ref.external_sid!r}, which is no model input"

    def _port_takes(self, node: SpecIRNode, index: int
                    ) -> Tuple[Tuple[Any, ...], ...]:
        """Each signature `node`'s op declares for input `index`, as the
        axis values its own dims give; an axis the node binds no value to is
        a type variable (`identity`'s `in`, `B`, `s_ctx`) and stands as
        None. Empty when the op declares none there.

        The forms are the declaration's to list (`declared_forms`), both
        kinds in one answer: concatenating `shape_in` with `alt_shape_in` and
        decoding the encoding here needed an `isinstance(decl, OpSpec)` probe
        to know which fields the kind even had."""
        bound = {**(node.dims or {}),
                 **({"dim": node.dim} if node.dim is not None else {})}
        out = []
        for ports in OpRef.resolve(node.op, self).spec.declared_forms:
            if index >= len(ports):
                continue
            out.append(tuple(
                value_of(bound[str(axis)]) if str(axis) in bound else None
                for axis in ports[index]))
        return tuple(out)

    def declared_stream_names(self) -> FrozenSet[str]:
        """Model-wide stream names the model declared, nested layer groups
        included. A carried stream is local to its stack and is not one."""
        names = set(self.ir.streams)
        for reads in self.ir.stack_reads.values():
            names.update(reads.inner)
        return frozenset(names)

    def component_stream_roles(self, template: BlockTemplate
                               ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """Streams this template writes and names as `in:`.

        Reads come from unresolved IR refs whose names are declared
        streams — the same `in:` the walk binds. Writes are
        `stream_out` on this template and on components the IR actually
        invokes (ops already resolved; no second `<param>` parser).
        """
        declared = self.declared_stream_names()
        produces: List[str] = []
        seen_p: set = set()
        for sname, _target in template.meta.stream_out:
            produces.append(sname)
            seen_p.add(sname)
        reads: List[str] = []
        seen_r: set = set()

        def walk(nodes: Sequence[SpecIRNode]) -> None:
            for node in nodes or ():
                for sname, _target in node.stream_out:
                    if sname not in seen_p:
                        seen_p.add(sname)
                        produces.append(sname)
                for ref in node.inputs_obj or ():
                    if ref.src is not None:
                        continue
                    sname = ref.external_sid
                    if sname in declared and sname not in seen_r:
                        seen_r.add(sname)
                        reads.append(sname)
                walk(node.children)

        walk(template.roots)
        return tuple(produces), tuple(reads)

    def output_leaf(
        self,
        node: ProgramNode,
        port: str = "out",
    ) -> Tuple[ProgramNode, str]:
        """Resolve a component output to the primitive tensor producing it.

        Component references name the wrapper while execution and liveness
        rows name primitives. Follow the component's declared `out` or named
        output recursively so consumers join those two structural
        views without guessing from traversal order.
        """
        selected = port or "out"
        if isinstance(node, FusedNode):
            return node, selected
        current: SpecIRNode = node
        while current.children:
            child_name, selected = self._component_output_ref(
                current, selected
            )
            matches = [child for child in current.children if child.name == child_name]
            if len(matches) != 1:
                raise ValueError(
                    f"{current.display_path}: declared output {child_name!r} "
                    f"resolves to {len(matches)} children"
                )
            current = matches[0]
        return current, selected

    def _component_output_ref(
        self,
        node: SpecIRNode,
        port: str,
    ) -> Tuple[str, str]:
        """Resolve one wrapper port with the schema's input-ref grammar."""
        selected = port or "out"
        if selected == "out":
            reference = str(node.output_names[0])
        else:
            outputs = dict(node.secondary_outputs)
            reference = outputs.get(selected)
            if reference is None:
                raise ValueError(
                    f"{node.display_path}: component has no declared "
                    f"secondary output {selected!r}"
                )
            reference = str(reference)

        children = {child.name: child for child in node.children}
        child_ports = {
            child.op: type("_Ports", (), {
                "secondary_outputs": dict(child.secondary_outputs),
            })()
            for child in node.children
            if child.is_component or child.secondary_outputs
        }
        return parse_input_ref(
            reference,
            children,
            custom_ops=self.spec.custom_ops or {},
            components=child_ports,
        )


    @memo_property
    def stacks(self) -> Tuple["Stack", ...]:
        """The model as a set of STACKS, each an ordered sequence of stages.

        Built by `_stacks_for`, which also feeds the walk projection without
        capturing a `Program` in a deferred callable.
        """
        return self._structure.stacks

    # -- who reads an appended stream, and which elements ------------------
    #
    # The read rules live here once. The walk binds its values and the
    # occurrences that produced them through them (`Evaluator._element`,
    # `_joined`), and `stream_pairings` /
    # `whole_stream_pairings` are their row views: no table is a second
    # statement of which element a reader takes.

    @memo_property
    def _element_reads(self) -> Mapping[
            Tuple[Tuple[int, ...], str], Tuple[Tuple[int, str, int], ...]]:
        """Per `(layer_path, stream)`, every reading position of an element
        read, `(iteration, port, uid)`: a stack that names the stream in
        `inputs:` (the formal at that position, the stage's first root), or
        a node of its templates that reads it (`read: each`). Every stack
        that declares a `read: each` is here, even with no reading
        iteration: that is a count of zero.

        Checked here, where the positions are found: the readers number
        exactly the stream's k elements, and inner readers are one
        contiguous run. A reader short of an element, or one left over, has
        no element to read."""
        streams = self.ir.streams
        readers: Dict[Tuple[Tuple[int, ...], str],
                      List[Tuple[int, str, int]]] = {}

        def claim(path: Tuple[int, ...], name: str
                  ) -> List[Tuple[int, str, int]]:
            return readers.setdefault((path, name), [])

        for path, reads in self.ir.stack_reads.items():
            for name in reads.each:
                claim(path, name)
        for stack in self.stacks:
            for stage in stack.stages:
                if not isinstance(stage, BlockStage):
                    continue
                template = stage.template
                path = tuple(template.meta.layer_path)
                spine = template.meta.reads
                formals = template.input_names()
                root = template.roots[0].uid
                for position, ref in enumerate(stage.upstream):
                    if ref in streams:
                        claim(path, ref).extend(
                            (i, formals[position], root)
                            for i in template.layer_indices)
                for node in template.nodes():
                    for ref in node.inputs_obj or ():
                        name = ref.external_sid
                        if ref.src is not None or name not in streams:
                            continue
                        if name in (*spine.prefix,
                                    *(n for n, _axis in spine.concat)):
                            # Read whole: `whole_stream_pairings`.
                            continue
                        if name not in spine.each:
                            raise ValueError(
                                f"{self.spec.name}: {node.display_path} "
                                f"reads appended stream {name!r}, but its "
                                f"stack {stage.name!r} does not declare "
                                f"`{name}: {{read: each}}` or `{{read: "
                                f"concat, axis: …}}` (or append to it with "
                                f"`read: all`)")
                        claim(path, name).extend(
                            (i, node.name, node.uid)
                            for i in template.layer_indices)
        out = {}
        for (path, name), reads in readers.items():
            layer_name = self.ir.stack_reads[path].name
            stream = streams[name]
            iterations = sorted({i for i, _, _ in reads})
            if len(iterations) != len(stream.iterations):
                raise ValueError(
                    f"{self.spec.name}: {layer_name!r} reads appended stream "
                    f"{name!r} in {len(iterations)} iteration(s) "
                    f"{iterations}, but it has {len(stream.iterations)} "
                    f"element(s); the j-th reading iteration reads element j")
            if name in self.ir.stack_reads[path].each and iterations and (
                    iterations[-1] - iterations[0] + 1 != len(iterations)):
                raise ValueError(
                    f"{self.spec.name}: {layer_name!r} reads appended stream "
                    f"{name!r} in iterations {iterations}, which are not "
                    f"contiguous; its readers are one run of iterations")
            out[(path, name)] = tuple(sorted(reads))
        return out

    def paired_element(self, name: str, stage: "Stage",
                       iteration: Optional[int]) -> int:
        """The element of appended stream `name` that iteration `iteration`
        of `stage` reads: the j-th reading iteration, ascending after
        resolution, reads element j. A stack evaluates each template once
        whichever element it reads, so this, not the walk, is where element
        j meets iteration j."""
        path = (tuple(stage.template.meta.layer_path)
                if isinstance(stage, BlockStage) else ())
        found = self._element_reads.get((path, name))
        iterations = (sorted({i for i, _, _ in found})
                      if found is not None else [])
        if iteration not in iterations:
            raise ValueError(
                f"{self.spec.name}: {stage.name!r} reads stream {name!r} at "
                f"iteration {iteration}, which pairs with no element")
        return iterations.index(iteration)

    @memo_property
    def stream_pairings(self) -> Tuple["StreamPairing", ...]:
        """Which iteration reads which element of each appended stream, one
        row per reading position and iteration (`paired_element`): the view
        validate's report and a drawing read."""
        streams = self.ir.streams
        stack_of: Dict[Tuple[int, ...], str] = {
            tuple(stage.template.meta.layer_path): stack.name
            for stack in self.stacks
            for stage in stack.stages
            if isinstance(stage, BlockStage)}
        rows: List[StreamPairing] = []
        for (path, name), reads in self._element_reads.items():
            if not reads:
                continue
            stream = streams[name]
            writer_stack = stack_of[stream.layer_path]
            reader_stack = stack_of[path]
            reader = self.ir.stack_reads[path].name
            inner = name in self.ir.stack_reads[path].each
            seen = sorted({i for i, _, _ in reads})
            for i, port, uid in reads:
                j = seen.index(i)
                rows.append(StreamPairing(
                    stream=name, element=j,
                    writer_stack=writer_stack,
                    writer=stream.stack_name,
                    writer_iteration=stream.iterations[j],
                    reader_stack=reader_stack,
                    reader=reader, reader_iteration=i,
                    reader_port=port, reader_uid=uid,
                    inner=inner))
        return tuple(rows)

    @memo_property
    def _concat_reads(self) -> Tuple[Tuple[Stage, int, str, Optional[int]],
                                     ...]:
        """Every reader that joins an appended stream whole, `(stage,
        reading node uid, stream, axis)`: a later stack's `read: concat`,
        read by every node of its templates that names the stream — the
        outermost one, when a component call and the body it binds both
        carry the name — and a model-level `op:` that names the stream with
        `axis:`. A stream with no elements that some node joins is refused:
        the node runs and has nothing to join."""
        streams = self.ir.streams
        out: List[Tuple[Stage, int, str, Optional[int]]] = []
        for stack in self.stacks:
            for stage in stack.stages:
                if isinstance(stage, BlockStage):
                    for name, axis in stage.template.meta.reads.concat:
                        k = len(streams[name].iterations)
                        for node in _outermost_readers(stage.template.roots,
                                                       name):
                            if not k:
                                raise ValueError(
                                    f"{self.spec.name}: {node.display_path} "
                                    f"joins appended stream {name!r} "
                                    f"(`read: concat`), which has no "
                                    f"elements in this config; write the "
                                    f"layers that run it with a variant "
                                    f"that does not read it")
                            out.append((stage, node.uid, name, axis))
                elif stage.node.axis is not None:
                    out.extend((stage, stage.node.uid, name, stage.node.axis)
                               for name in stage.upstream if name in streams)
        return tuple(out)

    def concat_reads(self, stage: Stage
                     ) -> Tuple[Tuple[int, str, Optional[int]], ...]:
        """The joins `stage` reads, `(reading node uid, stream, axis)`."""
        return tuple((uid, name, axis)
                     for reader, uid, name, axis in self._concat_reads
                     if reader is stage)

    def joined_elements(self, stage: Stage) -> Mapping[str, Tuple[str, int]]:
        """The names a stage's joins read their elements by
        (`WholeStreamPairing.element_ref`), each `(stream, element)`, and a
        one-element stream by its own name as well: that read is direct."""
        uids = {node.uid for node in (
            stage.template.nodes() if isinstance(stage, BlockStage)
            else stage.roots)}
        streams = self.ir.streams
        out: Dict[str, Tuple[str, int]] = {}
        for uid, name, _axis in self.concat_reads(stage):
            if uid not in uids:
                continue
            k = len(streams[name].iterations)
            out.update((f"{name}[{j}]", (name, j)) for j in range(k))
            if k == 1:
                out[name] = (name, 0)
        return out

    @memo_property
    def whole_stream_pairings(self) -> Tuple["WholeStreamPairing", ...]:
        """Who reads an appended stream whole, or a prefix of it, and in
        which representation (`WholeStreamPairing`): the row view of the
        read rules. A history is the appending stack's own `read: all`
        readers — every occurrence sees the elements appended strictly
        before its iteration's entry, grouped by what they see into derived
        invocations (`BlockMeta.visible`), one row each — or a model-level
        `op:` naming the stream with no `axis:`, which reads all of it. A
        join is a `_concat_reads` reader. `stream_pairings` is the
        element-by-element view, and neither is the other's.

        The rows are the same before and after `lowered`: a lowered
        reading node keeps the stream's name on the edge that now comes
        from its join, which the row names (`through_uid`).
        """
        streams = self.ir.streams
        stack_of: Dict[Tuple[int, ...], str] = {
            tuple(stage.template.meta.layer_path): stack.name
            for stack in self.stacks
            for stage in stack.stages
            if isinstance(stage, BlockStage)}
        rows: List[WholeStreamPairing] = []

        def row(name: str, stage: Stage, iterations: Tuple[int, ...],
                visible: int, uid: int, axis: Optional[int] = None,
                ) -> WholeStreamPairing:
            stream = streams[name]
            through = None if axis is None else next(
                (ref.src.uid for ref in self.by_uid(uid).inputs_obj or ()
                 if ref.external_sid == name and ref.src is not None), None)
            return WholeStreamPairing(
                stream=name,
                writer_stack=stack_of[stream.layer_path],
                writer=stream.stack_name, reader_stack=stage.stack,
                reader=stage.name, reader_iterations=iterations,
                visible=visible, sources=stream.writers[:visible],
                kind=stream.kind,
                reader_uid=uid,
                representation="history" if axis is None else "concat",
                axis=axis, through_uid=through)

        joins = {id(stage): [] for stage, _, _, _ in self._concat_reads}
        for stage, uid, name, axis in self._concat_reads:
            joins[id(stage)].append((uid, name, axis))
        for stack in self.stacks:
            for stage in stack.stages:
                iterations = (stage.template.layer_indices
                              if isinstance(stage, BlockStage) else ())
                if isinstance(stage, BlockStage):
                    rows.extend(
                        row(name, stage, iterations, m, stage.roots[0].uid)
                        for name, m in stage.template.visible.items())
                elif stage.node.axis is None:
                    rows.extend(
                        row(name, stage, (), len(streams[name].iterations),
                            stage.node.uid)
                        for name in stage.upstream if name in streams)
                rows.extend(
                    row(name, stage, iterations,
                        len(streams[name].iterations), uid, axis)
                    for uid, name, axis in joins.get(id(stage), ()))
        return tuple(rows)

    @memo_property
    def joined_streams(self) -> FrozenSet[str]:
        """The appended streams some reader joins whole (`read: concat`,
        or a model-level `op:` with `axis:`): each element is held from
        the iteration that appends it to the join."""
        return frozenset(row.stream for row in self.whole_stream_pairings
                         if row.representation == "concat")

    def lowered(self) -> "Program":
        """This program with every join a real `concat` in its graph.

        Each concat row of `whole_stream_pairings` becomes nodes on a copy
        of the IR (`_lower_concat_reads`): a `slice` view per element when the
        stream publishes a crop, then one `concat` of the k elements, ahead
        of the reading node, which reads the join. k = 1 reads the element
        (or its crop) directly. The walk then prices, lays out and draws
        the join like any node; a program with nothing to join, or one
        already lowered, is returned as it is.
        """
        if self.is_lowered:
            return self
        rows = [row for row in self.whole_stream_pairings
                if row.representation == "concat"]
        tree = _lower_concat_reads(self.ir, rows, self.ir.streams)
        return Program(resolved=self.resolved, ir=tree,
                       schedule=self.schedule)

    @memo_property
    def is_lowered(self) -> bool:
        """Whether every join the graph needs is a node of it: a reader of
        more than one element, or of a crop, reads the stream from a `src`
        (`_lower_concat_reads`). A read of one uncropped element needs none;
        a program that joins nothing is lowered as it stands."""
        streams = self.ir.streams
        for row in self.whole_stream_pairings:
            if row.representation != "concat" or (
                    row.visible < 2
                    and streams[row.stream].slice is None):
                continue
            if any(ref.external_sid == row.stream and ref.src is None
                   for ref in self.by_uid(row.reader_uid).inputs_obj or ()):
                return False
        return True

    @memo_property
    def role_aliases(self) -> Mapping[str, str]:
        """Slot key → the role the component filling it declares for itself.

        A model writes `components: { attention_swa: swa_gqa_attention }`, and
        every leaf inside inherits `attention_swa` — the SLOT. The component's
        own yaml says `role: attention`. Both are wanted, for different
        questions: cost attribution wants the slot, so a hybrid model's windowed
        layers are their own line, and a quant rule wants the canonical role,
        because `per_role.attention` is written about attention and not about
        one spec's naming of it.

        Without the map the two collapse into whichever the leaf happens to
        carry, and a `per_role.attention: fp8` never reaches the SWA leaves —
        they fall to `default_dtype` and the model comes out under-quantised by
        the whole windowed half of its attention.
        """
        out: Dict[str, str] = {}
        components = self.spec.components or {}
        for comp_name, slot_key in (self.spec.component_roles or {}).items():
            graph = components.get(comp_name)
            declared = graph.role if graph is not None else None
            if declared and declared != slot_key:
                out[slot_key] = declared
        return out

    def custom_op(self, op_name: str) -> Optional[Any]:
        return (self.spec.custom_ops or {}).get(op_name)

    @memo_property
    def has_dispatch_zone(self) -> bool:
        """Whether the model routes tokens to experts: some node is declared
        between a `permute` and its `combine`. The MoE question, asked of the
        graph — `n_experts > 1` is a dim that a dense spec may also bind."""
        return any(node.in_dispatch_zone for node in self.nodes())

    @memo_property
    def attention_mix(self) -> Tuple[str, ...]:
        """The attention / sequence mixers the backbone runs: each call's
        cache identity (`variant or label`), once each, sorted. Auxiliary
        stacks — an MTP head, a vision tower — are not the backbone. More
        than one is a hybrid model (`is_hybrid_attention`); whether their
        caches grow by different laws is a different question
        (`CacheView.mixed_growth_laws`)."""
        backbone = self.included_stack_names()
        found = set()
        for index, template in enumerate(self.blocks):
            if self.stack_of_block(index) not in backbone:
                continue
            for node in template.nodes():
                mixer = node.attn_variant or node.kv_label
                if node.children and mixer:
                    found.add(mixer)
        return tuple(sorted(found))

    @property
    def is_hybrid_attention(self) -> bool:
        return len(self.attention_mix) > 1

    def stack_blocks(self, aux_kind: Optional[str] = None
                     ) -> Tuple[BlockTemplate, ...]:
        """The block invocations of the stacks whose `aux_kind` is
        `aux_kind`, in declaration order; None — the backbone's. A model
        card's layer groups are the backbone's: an MTP head or a vision tower
        is a stack of its own (`Stack.aux_kind`), however its layers are
        written — `assignments:` inside a group make none of them the
        backbone's."""
        kinds = {stack.name: stack.aux_kind for stack in self.stacks}
        return tuple(template for index, template in enumerate(self.blocks)
                     if kinds[self.stack_of_block(index)] == aux_kind)

    @memo_property
    def headline(self) -> Headline:
        """The model card's sizes (`Headline`), read off the model-level
        dims (`base_binding`). A spec that declares no `d_model` or
        `n_vocab` is refused: every language model has both, and no other
        dim stands in for them."""
        dims = self.base_binding

        def declared(name: str) -> Optional[int]:
            raw = dims.get(name)
            value = None if raw is None else value_of(raw)
            return None if value is None else int(value)

        for name, config in (("d_model", "hidden_size"),
                             ("n_vocab", "vocab_size")):
            if declared(name) is None:
                raise SpecRefusal(
                    f"the spec declares no model-level `{name}`",
                    declaration="dims",
                    fix=f"bind `{name}: config.{config}` (or the config "
                        f"field the model names it by) in the spec's "
                        f"`dims:`")
        backbone = self.stack_blocks()
        dense_layers = tuple(sorted({
            index for template in backbone if template.runs_dense_ffn()
            for index in template.meta.layer_numbers}))
        return Headline(
            hidden=declared("d_model"),
            vocab=declared("n_vocab"),
            layers=sum(template.stored_count for template in backbone),
            dense_layers=dense_layers,
            loop=next((schedule.loop for schedule in (
                self.execution_schedule(template.meta.layer_path)
                for template in backbone if template.meta.loop_gate
                or template.meta.pass_ > 1) if schedule.is_looped), None),
            heads=declared("n_heads"),
            kv_heads=declared("n_kv_heads"),
            intermediate=declared("d_ffn") if dense_layers else None,
            head_dim=declared("d_head"),
            kv_lora_rank=declared("d_kv_lora"),
            q_lora_rank=declared("d_q_lora"),
            qk_rope_dim=declared("d_qk_rope"),
        )

    @staticmethod
    def reads(node: SpecIRNode) -> FrozenSet[str]:
        """The dims `node`'s body reads, in the model's vocabulary
        (`ir_dim_symbols` of every leaf under it, renamed out through each
        enclosing call): what a call's geometry is made of, whatever its
        own names for them."""
        found: set = set()
        for leaf in _depth_first((node,)):
            if not leaf.children:
                found |= ir_dim_symbols(leaf)
        return frozenset(found)

    @memo_property
    def routed_uids(self) -> FrozenSet[int]:
        """Nodes whose work runs on dispatched tokens.

        The zone is declared on the nodes between `permute` and `combine`. A
        component invoked there runs its whole body on those tokens, so the
        body inherits the flag; and a parameter read by a routed node is a
        routed weight — gpt-oss's expert biases hang off the bank as
        `parameter_vector` sources that no dataflow edge from `permute`
        reaches, yet they are streamed once per active expert like the bank.
        """
        routed = {node.uid for node in self.nodes() if self.in_zone(node)}
        for node in self.nodes():
            if node.uid not in routed:
                continue
            for ref in (node.inputs_obj or ()):
                src = ref.src
                if src is not None and is_identity_source(src.op):
                    routed.add(src.uid)
        return frozenset(routed)

    @memo_property
    def dispatch_members(self) -> FrozenSet[int]:
        """The nodes of a MoE block: those running on dispatched tokens
        (`routed_uids`) plus the dispatch boundary ops themselves
        (`OpSpec.is_dispatch_boundary`: `permute` / `combine`), which are
        not inside the zone they bracket."""
        return self.routed_uids | frozenset(
            node.uid for node in self.nodes()
            if is_dispatch_boundary(node.declaration))

    def dispatch_of(self, node: Any) -> Optional[int]:
        """The uid of the dispatch (`permute`) whose routed buffer `node`
        reads or writes — asked of the dispatch itself, a node of its zone,
        its `combine`, or a node grafted beside them (a cast, a collective)
        — None where no body enclosing `node` holds a dispatch.

        A zone is a graph's own (`spec_tree.compute_dispatch_zone`: the
        nodes between a `permute` and the `combine` of one component body),
        so the dispatch is the `permute` of the nearest enclosing body that
        has one, and a body with two is a zone this cannot attribute: it is
        refused rather than guessed. A fused node has no parent chain; its
        caller asks of what it absorbed. Which nodes are ON a routed buffer
        is the access layer's (`LeafAccess.routed_inputs`)."""
        if node is None:
            return None
        if node.op == DISPATCH_OP:
            return node.uid
        scope = node
        while scope is not None:
            siblings = self._scope_of(scope)
            found = [sibling.uid for sibling in siblings
                     if sibling.op == DISPATCH_OP]
            if len(found) > 1:
                raise ValueError(
                    f"{node.display_path}: its body holds {len(found)} "
                    "dispatches, and a zone is one dispatch's")
            if found:
                return found[0]
            scope = scope.parent
        return None

    def _scope_of(self, node: Any) -> Sequence[Any]:
        """The nodes `node` sits beside: its parent's children, or the root
        list (the model's top level, a block template's roots) it is in."""
        if node.parent is not None:
            return node.parent.children
        for roots in (self.ir.top_level,
                      *(roots for _meta, roots in self.ir.blocks)):
            if any(candidate is node for candidate in roots):
                return roots
        return ()

    def in_zone(self, node: ProgramNode) -> bool:
        """Whether `node` sits in a dispatch zone: its own flag, else an
        ancestor's. A fused node carries the flag its origins had and has no
        parent chain. Uncached, so a fusion pass may ask it of members before
        the fused nodes it is about to graft exist."""
        current: Optional[ProgramNode] = node
        while current is not None:
            if current.in_dispatch_zone:
                return True
            current = current.parent
        return False

    def is_routed(self, uid: int) -> bool:
        return uid in self.routed_uids

    def node_is_routed(self, node: ProgramNode) -> bool:
        """`is_routed` asked of a node in hand: the cached set first, else
        the node's own flag / ancestors — which is how a fused node grafted
        after `routed_uids` was computed (it is never in that set) answers by
        the flag its origins gave it."""
        return node.uid in self.routed_uids or self.in_zone(node)

    def nodes(self) -> Iterator[SpecIRNode]:
        """Every IR node, top-level entries then block bodies, depth-first."""
        yield from self.index.nodes()

    @memo_property
    def dynamic_step_node_uids(self) -> FrozenSet[int]:
        """Nodes whose stored template is a runtime step loop.

        `instances` counts the body the model holds; the layer selection counts
        the executions it runs. A zero-step point therefore has one stored
        instance but no selected runtime layers. Recount needs this structural
        fact so it can distinguish that legal pair from an absent group that
        kept an instance it should not hold.
        """
        return frozenset(
            node.uid
            for template in self.blocks
            if template.meta.step_loop is not None
            for node in template.nodes())

    def walked_nodes(self) -> Iterator[SpecIRNode]:
        """`nodes`, of the stacks this program's walk evaluates
        (`walk_stacks`): what an Analysis of it has values for."""
        walked = self.walked_stack_names
        for node in self.nodes():
            if self.stack_of(node) in walked:
                yield node

    @memo_property
    def identity_sources_by_sole_reader(self) -> Mapping[int, Tuple[int, ...]]:
        """Per node, the identity sources it is the ONE reader of — in this
        walk's node order.

        A parameter vector or tensor is no kernel: `traffic` already bills
        its bytes to the consumer that reads it, so a presentation that
        wants one row per launch folds a single-reader source into that
        reader's row. Which reader that is comes from the edges, which are
        this walk's — a consumer asking it re-walks `inputs_obj` and makes
        the same join a second time. A source two nodes read stays its own
        row, and so does one whose only reader is itself."""
        readers: Dict[int, set] = {}
        for node in self.nodes():
            for ref in node.inputs_obj or ():
                if ref.src is not None:
                    readers.setdefault(ref.src.uid, set()).add(node.uid)
        out: Dict[int, List[int]] = {}
        for source in self.nodes():
            seen = readers.get(source.uid) or set()
            if not (is_identity_source(source.op) and len(seen) == 1):
                continue
            reader = next(iter(seen))
            if reader != source.uid:
                out.setdefault(reader, []).append(source.uid)
        return {reader: tuple(sources) for reader, sources in out.items()}

    def language_nodes(self) -> Iterator[SpecIRNode]:
        """`walked_nodes` outside the encoders: the language model's, the
        only nodes that keep a cache for a later step. An encoder runs once
        per media item and keeps nothing, whatever its attention declares.
        An isolated component is walked as its call site's stack, and keeps
        what that stack keeps (`Evaluator`'s isolation)."""
        encoders = (self.encoder_uids if self.resolved.site is None
                    else frozenset())
        for node in self.walked_nodes():
            if node.uid not in encoders:
                yield node

    @memo_property
    def _prefix_by_uid(self) -> Mapping[int, str]:
        """Each node's checkpoint namespace, from the scope it belongs to.

        Asked of the stack via `spec_tree.checkpoint_prefix` rather than
        recomputed here, and of a model-level entry via the root its scope
        declares: two implementations would give the same weight two
        on-disk names.
        """
        def _walk(nodes: Sequence[SpecIRNode], prefix: str,
                  out: Dict[int, str]) -> None:
            for n in nodes:
                out[n.uid] = prefix
                _walk(n.children, prefix, out)

        out: Dict[int, str] = {}
        for n in self.ir.top_level:
            _walk((n,), scope_prefix(n.checkpoint_root), out)
        for template in self.blocks:
            _walk(template.roots, template.checkpoint_prefix, out)
        return out

    def checkpoint_prefix(self, node: SpecIRNode) -> str:
        return self._prefix_by_uid.get(node.uid, "")

    def as_stored(self, node: SpecIRNode, tensors: Sequence[Any]
                  ) -> Tuple[Any, ...]:
        """`tensors` (what `node`'s op declares) as the checkpoint stores
        them: under the suffixes the node declares (`tensor_suffix`), keyed
        by the declared tensor: `weight` is the primary one, even where a
        bare `nn.Parameter` stores it under `""`."""
        require_module(node)
        renamed = node.tensor_suffix
        declared = lambda suffix: suffix or ".weight"
        stray = set(renamed) - {declared(t.suffix) for t in tensors}
        if stray:
            raise ValueError(
                f"{node.display_path!r}: `tensor_suffix` renames "
                f"{sorted(stray)}, which its op does not store")
        # The tensor a lookup gathers rows from — its leading one — is a
        # TABLE, whoever stores it (`lookups`).
        tables = {site.table for site in self.lookups.values()}
        return tuple(
            replace(t, suffix=renamed.get(declared(t.suffix), t.suffix),
                    logical_suffix=renamed.get(declared(t.logical_suffix),
                                               t.logical_suffix),
                    kind=(StorageKind.TABLE
                          if at == 0 and node.uid in tables else t.kind))
            for at, t in enumerate(tensors))

    @memo_property
    def _stack_by_uid(self) -> Mapping[int, str]:
        """Which stack each node belongs to, so cost can be bucketed by a
        group-by instead of by three more fields on the result."""
        return self.index.stack_by_uid

    def stack_of(self, node: ProgramNode) -> str:
        return self._stack_by_uid.get(node.uid, "")

    @memo_property
    def _block_by_uid(self) -> Mapping[int, int]:
        return self.index.block_by_uid

    def where(self, uid: int) -> str:
        """Where a node runs, as a message names it: the model layer (stack
        row) and block template of a block node, with the assignment's
        layers when it covers a subset, and the cost stack —
        `'input_layernorm' in layers (template block, stack 'backbone')`.
        A model-level op is named by its path and stack."""
        node = self.by_uid(uid)
        stack = Stack.display_name(self.stack_of(node))
        index = self.block_of(uid)
        if index is None:
            return f"{node.display_path!r} (stack {stack!r})"
        meta = self.blocks[index].meta
        layers = (f" layers {sorted(meta.layer_numbers)}"
                  if meta.layer_indices else "")
        if meta.loop_gate:
            layers = " loop gate"
        elif meta.pass_ > 1:
            layers += f" pass {meta.pass_}"
        return (f"{node.display_path!r} in {meta.stack_name}{layers} "
                f"(template {meta.template_name}, stack {stack!r})")

    def block_index(self, template: BlockTemplate) -> int:
        """The block invocation (`blocks` ordinal) `template` is: the one
        expanded from the same `BlockMeta`."""
        return next(index for index, block in enumerate(self.blocks)
                    if block.meta is template.meta)

    def threads_loop(self, reader: int, source: Source) -> bool:
        """Whether input `source` (`occurrence.Source`) of node `reader` is
        the value a stack's layer loop hands from one layer to the next — a
        seam a launch may span (`fusion.Seams`): the carried stream, read
        from the previous layer of the same stack (`carry`), or the stack's
        last exit read by the model-level op after it (`named`). Not the
        stack's own input (the embedding, read by layer 0: no layer wrote
        it), not a read from another stack (an MTP stack reading the
        backbone), and not a model-level read of a layer before the last
        (an auxiliary hidden-state tap): none is a step of this loop."""
        written = source.occurrence.uid
        if self.block_of(written) is None:
            return False
        stack = self.stack_of(self.by_uid(written))
        if stack != self.stack_of(self.by_uid(reader)):
            return False
        if source.via == "carry":
            return True
        if source.via == "named":
            depth = self.stack_iterations(stack)
            return (self.block_of(reader) is None and depth is not None
                    and source.occurrence.iteration == depth - 1)
        return False

    def block_of(self, uid: int) -> Optional[int]:
        """The block invocation (`blocks` ordinal) a node's body belongs to,
        `None` for a model-level op. One invocation is one kind of layer:
        two of its nodes run in the same layer, two invocations' nodes in
        different ones."""
        return self.index.block_of(uid)

    def repeated_in(self, uid: int) -> Tuple[int, ...]:
        """The repeated component instances a node runs inside, outermost
        first; `()` when nothing repeats it.

        `block_of` says which layer a node runs in, and that is not the same
        as how many times it runs there: a component with `repeat: 27` runs
        its body 27 times inside one block invocation, while a sibling of
        that component runs once. Read off the same declarations
        `copy_factors` multiplies (`repeat:` up the parent chain), as
        instances rather than as a product — two different components that
        each repeat 27 times are still two, and a count cannot say so.
        """
        node: Optional[Any] = self.by_uid(uid)
        chain: List[int] = []
        while node is not None:
            if node.repeat is not None and int(node.repeat) > 1:
                chain.append(node.uid)
            node = node.parent
        return tuple(reversed(chain))

    def is_lm_head(self, node: SpecIRNode) -> bool:
        """Whether `node` is the model's LM head: an output head on the
        backbone stack. An auxiliary stack may own an output head of its own
        — an MTP draft's logits — and that head is its stack's cost, not a
        second LM head of the model."""
        return (node.boundary_role == "output_head"
                and self.stack_of(node) == "")

    @memo_property
    def encoder_uids(self) -> FrozenSet[int]:
        """Every node inside an encoder stack (`Stack.is_encoder`)."""
        encoders = {stack.name for stack in self.stacks if stack.is_encoder}
        return frozenset(uid for uid, stack in self._stack_by_uid.items()
                         if stack in encoders)

    def stack_of_block(self, block_index: int) -> str:
        """The stack (cost bucket and checkpoint namespace) owning one block
        invocation.

        Block ordinals identify invocations; template names do not. Resolve
        ownership from the ``BlockStage`` that Program already joined to the
        model structure so parameter-free blocks retain a stack even though
        they have no weight leaf from which a consumer could infer one.
        """
        if not 0 <= block_index < len(self.blocks):
            raise KeyError(block_index)
        template = self.blocks[block_index]
        owners = {
            stack.name
            for stack in self.stacks
            for stage in stack.stages
            if (
                isinstance(stage, BlockStage)
                and stage.template.meta is template.meta
            )
        }
        if len(owners) != 1:
            raise ValueError(
                f"block {block_index} has {len(owners)} Program stack owners: "
                f"{sorted(owners)!r}"
            )
        return next(iter(owners))

    def included_stack_names(self, *, include_aux: bool = False) -> FrozenSet[str]:
        """Stack identities admitted by the model accounting policy.

        Storage, presentation projections and future consumers must select
        the same structural unit. In particular, filtering only block metadata
        misses singleton parameters that live at the top level of an auxiliary
        stack, while filtering leaf names cannot identify nested aux blocks.

        Only the stacks this program walks are admitted: the language
        model's step admits no encoder, whose weights and activations are
        the encode phase's own accounting, whatever `include_aux` says; an
        encode step's encoder is the whole of what it accounts for.
        """
        walked = self.walked_stack_names
        return frozenset(
            stack.name for stack in self.stacks
            if stack.name in walked
            and (include_aux or not stack.is_aux
                 or stack.name == self.encode_stack)
        )

    @memo_property
    def contributions(self) -> Tuple["Contribution", ...]:
        """The model's accounting ROOTS: every node a total sums, with how many
        times the model holds it and which stack it belongs to.

        A model total is not a sum over nodes. It is a sum over roots — a
        component's value already includes its children, so summing everything
        counts the whole tree twice — and each block root counts once per layer
        using its template, because the walk evaluates a template ONCE and
        multiplies rather than walking twenty-eight identical layers.

        Those two rules were written out three times: in `total`, in `by_stack`,
        and again in the traffic test's own model sum. Three copies of a fold is
        three chances to forget the multiplier, and forgetting it is not visible
        in the result — it just makes the model smaller by a factor of `n_layers`
        in a way that still looks like a model.

        What is deliberately NOT here is how a value scales. `Cost` multiplies
        params by the storage count and flops by the active one; `Traffic`
        multiplies every term alike. So this hands out the COUNT and each layer
        applies its own combine — the same reason `Layer.rebase` refuses to
        default one.
        """
        walked = self.walked_stack_names
        out: List[Contribution] = [
            Contribution(node=node, count=1, stack=self.stack_of(node))
            for node in self.ir.top_level
            if self.stack_of(node) in walked
        ]
        for index, template in enumerate(self.blocks):
            out.extend(
                Contribution(
                    node=node, count=template.executions,
                    storage_count=(template.meta.stored_count
                                   if template.meta.step_loop is not None
                                   else None),
                    stack=self.stack_of(node), block_index=index)
                for node in template.roots
                if self.stack_of(node) in walked)
        return tuple(out)

    def multiplicity(self, counts: Optional[Mapping[int, int]] = None, *,
                     source_counts: Optional[Mapping[int, int]] = None
                     ) -> "Layer[int]":
        """How many of each node a selection of the model runs: each
        accounting root (`contributions`) at `counts[root uid]` — its own
        count when absent — and every node beneath it alike.

        The one reading of a per-root selection: a pipeline stage's view
        (`layout.stages.StageView`) hands its counts here, and consumers
        receive the resulting `Layer` rather than reconstructing ownership.
        """
        selected = dict(counts or {})
        unknown = set(selected) - {c.node.uid for c in self.contributions}
        if unknown:
            raise ValueError(
                f"counts name roots {sorted(unknown)!r} that are no "
                f"accounting root of the model")
        values: Dict[int, int] = {}
        for contribution in self.contributions:
            if source_counts is not None:
                source = int(source_counts[contribution.node.uid])
            else:
                # A structural selection (pipeline placement) counts the
                # stored body, not the runtime executions it will multiply.
                source = int(contribution.storage_count
                             if contribution.storage_count is not None
                             else contribution.count)
            kept = int(selected.get(contribution.node.uid, source))
            if not 0 <= kept <= source:
                raise ValueError(
                    f"{contribution.node.display_path!r} keeps {kept} of "
                    f"{source}")
            pending = [contribution.node]
            while pending:
                node = pending.pop()
                previous = values.setdefault(node.uid, kept)
                if previous != kept:
                    raise ValueError(
                        f"node {node.display_path!r} belongs to contributions "
                        f"with counts {previous} and {kept}")
                pending.extend(node.children or ())
        return Layer(self, values)

    # How many copies of each node the model holds is deliberately NOT here.
    # `SpecIRNode.multiplicity` looks like the answer and is only the answer at
    # one binding — the spec's global dims, the only one `iter_tree` has. A rank
    # under expert parallelism holds a fraction of the bank, so the count is a
    # property of an ANALYSIS and not of the program; `Analysis.instances`
    # carries it, resolved by the walk that knows which binding it asked at.

    # -- occurrences: which stage evaluates a node, at which iterations ----
    #
    # The walk evaluates a template once for all its iterations and binds
    # one value per input, and beside it the occurrences that produced the
    # value at each iteration (`Analysis.input_references`).

    def execution_schedule(self, layer_path: Tuple[int, ...]
                           ) -> "ExecutionSchedule":
        """The executions of the repeated model layer at `layer_path`, with
        the stored layer and pass of each (`loop_schedule`): the one answer
        to "which stored layer does iteration i run". Iterations everywhere
        else in the program are executions; only a reader that has to name
        a STORED tensor (its checkpoint index, its per-layer format) asks
        this."""
        layer = layer_at(self.spec, tuple(layer_path))
        return self.resolved.execution_schedule(layer)

    def execution(self, layer_path: Tuple[int, ...], iteration: int
                  ) -> "Execution":
        """The stored layer, pass and part iteration `iteration` of the
        stack at `layer_path` runs (`execution_schedule`)."""
        return self.execution_schedule(layer_path).executions[iteration]

    @memo_property
    def iteration_space(self) -> Mapping[Tuple[int, ...], Tuple[int, int]]:
        """The iteration space a pipeline partition cuts: the repeated model
        layers of every stack that is not aux (`Stack.is_aux`), concatenated
        in walk order, as `layer_path` → `(offset, depth)`.

        Each such layer's templates cover its iterations exactly once. A
        gap or an overlap names no partition at any `pp`, and the walk asks
        this before it evaluates anything (`Evaluator.__init__`), so it is
        refused at `pp = 1` too."""
        out: Dict[Tuple[int, ...], Tuple[int, int]] = {}
        covered: Dict[Tuple[int, ...], List[int]] = {}
        names: Dict[Tuple[int, ...], str] = {}
        offset = 0
        for stack in self.walk_stacks:
            if stack.is_aux:
                continue
            for stage in stack.walk_order():
                if not isinstance(stage, BlockStage) \
                        or stage.entry.iterations is None:
                    continue
                key = stage.layer_path
                if key not in out:
                    # Executions, not stored layers: a looped stack runs
                    # its loop range once per pass (`SpineEntry.iterations`).
                    depth = stage.entry.iterations
                    out[key] = (offset, depth)
                    names[key] = stage.name
                    offset += depth
                covered.setdefault(key, []).extend(
                    stage.template.layer_indices)
        for key, indices in covered.items():
            depth = out[key][1]
            if sorted(indices) != list(range(depth)):
                missing = sorted(set(range(depth)) - set(indices))
                twice = sorted({i for i in indices if indices.count(i) > 1})
                found = "; ".join(
                    [*([f"a gap at {missing[:8]}"] if missing else []),
                     *([f"an overlap at {twice[:8]}"] if twice else [])])
                raise ValueError(
                    f"{self.spec.name}: the templates of repeated layer "
                    f"{names[key]!r} cover its iterations 0..{depth - 1} "
                    f"with {found}; each iteration runs exactly one template")
        return out

    @memo_property
    def layer_reads(self) -> Tuple[LayerRead, ...]:
        """Every read between model layers, resolved to the layers it names
        (`layer_reads`): the reads the walk orders its stacks by, and the
        edges a model-level diagram draws."""
        return layer_reads(self.ir, self.spec)


    @memo_property
    def walk_stacks(self) -> Tuple["Stack", ...]:
        """The stacks this program's walk evaluates, in walk order.

        Delegated to `ProgramStructure`, the one owner of that cache: the
        walk and schedule projections and this compatibility surface ask the
        same object rather than building and memoising a second tuple.
        """
        return self._structure.walk_stacks

    @memo_property
    def walked_stack_names(self) -> FrozenSet[str]:
        return frozenset(stack.name for stack in self.walk_stacks)

    @memo_property
    def walked_components(self) -> FrozenSet[str]:
        """The components this program's walk invokes, at any depth."""
        out: set = set()
        for stack in self.walk_stacks:
            for stage in stack.stages:
                for node in _depth_first(stage.roots):
                    if node.is_component:
                        out.add(node.op)
        return frozenset(out)

    @memo_property
    def handed_exits(self) -> Mapping[int, str]:
        """A handed-over model-level op, by uid, with its name: a reader
        whose edge the tree resolved to that node by `src` reads the
        handoff. A handed-over block stage is read by its name."""
        return {stage.node.uid: stage.name
                for stack in self.stacks for stage in stack.stages
                if isinstance(stage, OpStage)
                and stage.name in self._handed_over}

    @memo_property
    def _handed_over(self) -> FrozenSet[str]:
        """The names the language model reads from an encoder: what an
        encoder hands over, never an edge into the encoder's own walk, even
        where one walk evaluates both (`CHECKPOINT`)."""
        return frozenset(h.name for h in self.handoffs)

    @memo_property
    def _occurrence_frames(self) -> Mapping[
            int, Tuple[int, Optional[SpecIRNode], SpecIRNode]]:
        """uid → (the position in the walk sequence of the stage that
        evaluates it, the component call whose body holds it — None at the
        stage's root —, the stage root above it)."""
        return self.index.occurrence_frames

    @memo_property
    def _walk_sequence(self) -> Tuple[Stage, ...]:
        """The authored stages in walk order, for compatibility lookups."""
        return tuple(stage for stack in self.walk_stacks
                     for stage in stack.walk_order())

    def evaluating_stage(self, uid: int) -> Tuple[Stage, SpecIRNode]:
        """The stage that evaluates node `uid`, and the stage root it lies
        under."""
        position, _parent, root = self._frame(uid)
        return self._walk_sequence[position], root

    def _frame(self, uid: int) -> Tuple[int, Optional[SpecIRNode], SpecIRNode]:
        try:
            return self.index.occurrence_frame(uid)
        except LookupError as exc:
            raise ValueError(str(exc)) from exc

    @staticmethod
    def stage_iterations(stage: Stage) -> Tuple[Optional[int], ...]:
        """The occurrences of a stage's nodes: one per iteration of a block
        stage, one (None) for a model-level op."""
        if isinstance(stage, BlockStage):
            return stage.template.layer_indices
        return (None,)

    def occurrence_layers(self, uid: int) -> Tuple[Optional[int], ...]:
        """The iterations node `uid` occurs at: the layers of the block stage
        that evaluates it, or `(None,)` for a model-level op that runs once.

        One node, one answer, and `occurrence_domains` is this over every
        node — the walk already knows which layers a template covers
        (`BlockTemplate.layer_indices`), and a sideband layer that needs the
        layer a weight sits at (`eval.formats`) reads it here rather than
        carrying a layer of its own. A node a pass grafted that declares
        fewer runs (`SpecIRNode.runs_at`, a pipeline hop) runs at those."""
        try:
            return self.index.occurrence_layers(uid)
        except LookupError as exc:
            raise ValueError(str(exc)) from exc

    def stored_layers(self, uid: int) -> Tuple[Optional[int], ...]:
        """The STORED layers node `uid`'s weights sit at: one per iteration
        it occurs at (`occurrence_layers`), each projected through its
        stack's execution schedule — the checkpoint index the iteration's
        weights live under, the number a per-layer quant override names. In
        a stack without a loop they are the iterations themselves; a loop's
        gate is indexed by pass. `(None,)` for a model-level op."""
        try:
            return self.index.stored_layers(uid)
        except LookupError as exc:
            raise ValueError(str(exc)) from exc

    def stack_depth(self, stack: Optional[str]) -> Optional[int]:
        """How many layers `stack` has, as its templates cover them — the
        `total` a `LayerSelection` of that stack resolves against, which
        names STORED layers (`BlockMeta.layer_numbers`; a looped stack's
        gate is no layer of it). None for a stack of no block stages
        (nothing to index)."""
        covered = {layer
                   for declared in self.stacks if declared.name == (stack or "")
                   for stage in declared.stages
                   if isinstance(stage, BlockStage)
                   and not stage.template.meta.loop_gate
                   for layer in stage.template.meta.layer_numbers}
        return max(covered) + 1 if covered else None

    def stack_iterations(self, stack: Optional[str]) -> Optional[int]:
        """How many iterations `stack` runs — its executions, which a looped
        stack has more of than layers (`stack_depth`). None for a stack of
        no block stages."""
        covered = {layer
                   for declared in self.stacks if declared.name == (stack or "")
                   for stage in declared.stages
                   if isinstance(stage, BlockStage)
                   for layer in stage.template.layer_indices}
        return max(covered) + 1 if covered else None

    def occurrence_domains(self) -> Iterator[
            Tuple[int, Tuple[Optional[int], ...]]]:
        """Every node the walk evaluates, with the iterations it occurs at."""
        for uid in self._occurrence_frames:
            yield uid, self.occurrence_layers(uid)

    def declared_reads(self, uid: int) -> Tuple[str, ...]:
        """The streams a component call reads inside a kernel no edge shows
        (`BlockGraph.reads` with no `in:` naming them in its body: GLM's
        shared-indexer attention reuses `dsa_topk`). Each is an input of the
        call, after its `in:` refs."""
        node = self.by_uid(uid)
        if not node.children or not node.stream_reads:
            return ()
        named = {ref.external_sid for inner in _depth_first((node,))
                 for ref in inner.inputs_obj or () if ref.src is None}
        return tuple(name for name in node.stream_reads if name not in named)

    @memo_property
    def _stage_positions(self) -> Mapping[int, int]:
        return self.index.stage_positions

    def walk_position(self, stage: Stage) -> int:
        """Where the walk evaluates `stage`, counted over every stage."""
        return self._stage_positions[id(stage)]

    # -- inner streams: the layer each reader names ------------------------

    def inner_stream_reference(self, template: BlockTemplate,
                               name: str) -> Reference:
        """What inner stream `name` is at each iteration of `template`: the
        occurrence the layer its `reads_from` names writes it at
        (`stream_origin`)."""
        owner = template.meta.iteration_owner
        return Reference(table=tuple(
            (layer, (Source(self.stream_origin(owner, layer, name), "out",
                            "stream"),))
            for layer in template.layer_indices
            if (owner, layer, name) in self.ir.stream_reads))

    def stream_origin(self, stack: Tuple[int, ...], layer: int,
                      name: str) -> Occurrence:
        """The occurrence whose output layer `layer` of `stack` reads as
        inner stream `name`: the node the layer its `reads_from` names
        writes (`SpecIRTree.stream_reads` / `stream_writes`)."""
        return self.index.stream_origin(stack, layer, name)

    def final_inner_stream(self, at: Tuple[int, ...],
                           name: str) -> Optional[Occurrence]:
        """What a model-level op at `at` that names inner stream `name` in
        `inputs:` reads: the write of the last layer of the declaring stack
        that writes it. None when `name` is no inner stream in scope."""
        stack = self.spec.inner_stream_named(tuple(at), name)
        if stack is None:
            return None
        writes = [(layer, uid) for (owner, layer, n), uid
                  in self.ir.stream_writes.items()
                  if owner == stack and n == name and layer != STACK_ENTRY]
        if not writes:
            raise SpecRefusal(
                f"{self.spec.name}: {name!r} is read by name after its "
                f"stack, and no layer of the stack writes it",
                declaration="inputs",
                fix=(f"have a component of the stack `stream_out` "
                     f"{name!r}, or read another tensor"))
        layer, uid = max(writes)
        return Occurrence(uid, layer)

    def final_inner_streams(self, stage: "Stage") -> Dict[str, Occurrence]:
        """The inner streams model-level op `stage` names in `inputs:`, each
        by the write it reads (`final_inner_stream`). Empty for a block
        stage, whose `inputs:` thread the stack."""
        if not isinstance(stage, OpStage):
            return {}
        out: Dict[str, Occurrence] = {}
        for name in stage.upstream:
            final = self.final_inner_stream(stage.layer_path, name)
            if final is not None:
                out[name] = final
        return out

    def inner_streams_read_after_their_stack(
            self) -> Dict[str, Dict[str, Occurrence]]:
        """Per model-level op that reads an inner stream from OUTSIDE the
        stack declaring it (by `display_path`), the stream names it reads
        and the write each one reads (`final_inner_stream`).

        DeepSeek-V4.1's model-level `hc_exit` reduces the backbone's final
        `hc_pre_mix`. Which write that is, is this walk's answer and no
        reader's to re-derive: the edges are the IR's, the name is resolved
        in the READER's scope (`ArchSpec.inner_stream_named`) and the write
        is the maximum WRITING layer of that stack — the occurrence the
        evaluator bound for this reader. A consumer maps the uid named here
        to whatever it draws around it, and walks no edges of its own."""
        out: Dict[str, Dict[str, Occurrence]] = {}
        for node in _depth_first(self.ir.top_level):
            for ref in node.inputs_obj or ():
                if ref.src is not None or not ref.external_sid:
                    continue
                final = self.final_inner_stream(tuple(node.layer_path),
                                                ref.external_sid)
                if final is not None:
                    out.setdefault(node.display_path, {})[
                        ref.external_sid] = final
        return out

    def inner_stream_layers(self, owner: Tuple[int, ...]) -> Dict[
            str, Dict[int, Tuple[bool, Optional[Union[int, str]]]]]:
        """Per inner stream of the layers `owner` numbers, per layer that
        writes or reads it: whether the layer writes it, and the layer of
        `owner` whose write it reads — or, when the write is not one of
        `owner`'s layers, what it is: the stream's `seed` read at the
        stack's entry by name, another stack's layer as `<stack> layer <i>`;
        None when it reads none (`SpecIRTree.stream_writes` /
        `stream_reads`)."""
        names: Dict[Tuple[int, ...], str] = {}

        def walk(entries) -> None:
            for entry in entries:
                names[tuple(entry.layer_path)] = entry.name
                walk(entry.children)

        walk(self.ir.spine)
        out: Dict[str, Dict[int, Tuple[bool, Optional[Union[int, str]]]]] = {}
        for (stack, layer, name) in self.ir.stream_writes:
            if stack == owner and layer != STACK_ENTRY:
                out.setdefault(name, {})[layer] = (True, None)
        for (stack, layer, name), (source_stack, at) in self.ir.stream_reads.items():
            if stack != owner:
                continue
            if at == STACK_ENTRY:
                origin = self.stream_origin(stack, layer, name)
                source: Union[int, str] = self.by_uid(origin.uid).name
            elif source_stack != owner:
                source = f"{names[source_stack]} layer {at}"
            else:
                source = at
            writes, _ = out.setdefault(name, {}).get(layer, (False, None))
            out[name][layer] = (writes, source)
        return {name: dict(sorted(rows.items())) for name, rows in out.items()}

    def stream_writers(self, template: BlockTemplate
                       ) -> Dict[str, Tuple[SpecIRNode, ...]]:
        """Per inner stream `template` writes, the nodes of its body whose
        output its layers publish as that stream (`SpecIRTree.stream_writes`
        at each of its layers): where in the block the stream is made."""
        return dict(self.index.stream_writers(template))

    @memo_property
    def stream_seed_nodes(self) -> FrozenSet[int]:
        """The model-level nodes an inner stream's `seed` names: each
        writes its stream at the stack's entry."""
        return self.index.stream_seed_node_uids

    @memo_property
    def read_inner_streams(self) -> FrozenSet[str]:
        """The inner streams some layer reads."""
        return self.index.read_stream_names

    def block_stream_reads(self, block: int) -> Mapping[str, Tuple[int, ...]]:
        """Every inner stream block invocation `block` reads, with the nodes
        whose outputs its layers read as it, in layer order — one per
        distinct producer. The walk holds them to one shape, layout and
        cache law (`Evaluator._stream_value`)."""
        return self.index.block_stream_read(block)

    def declared_stream_reads(self, block: int) -> Mapping[
            str, Tuple[str, Tuple[Tuple[int, Union[int, str]], ...]]]:
        """Per inner stream block invocation `block` reads: its `reads_from`
        value as declared, and each of its layers with the layer whose
        write it reads — or, read at the stack's entry, the name of the
        stream's `seed`."""
        template = self.blocks[block]
        owner = template.meta.iteration_owner
        out: Dict[str, Tuple[str, List[Tuple[int, int]]]] = {}
        for layer in template.layer_indices:
            shown = self.iteration_label(template, layer)
            for name in self.block_stream_reads(block):
                key = (owner, layer, name)
                if key in self.ir.stream_reads:
                    _form, rows = out.setdefault(
                        name, (self.index.stream_read_forms[key], []))
                    origin = self.stream_origin(*key)
                    rows.append((shown, self.iteration_label(
                        self.blocks[self.block_of(origin.uid)],
                        origin.iteration)
                                 if origin.iteration is not None
                                 else self.by_uid(origin.uid).name))
        return {name: (form, tuple(rows))
                for name, (form, rows) in out.items()}

    @staticmethod
    def iteration_label(template: BlockTemplate,
                        iteration: int) -> Union[int, str]:
        """Iteration `iteration` of `template` as a page names it: the layer
        number itself outside a loop; in a looped stack its stored layer,
        with the pass after the first (`"30 · pass 2"`)."""
        meta = template.meta
        if meta.stored_indices is None:
            return iteration
        stored = dict(zip(meta.layer_indices, meta.stored_indices,
                          strict=True))[iteration]
        if meta.loop_gate:
            return f"gate {stored + 1}"
        return stored if meta.pass_ == 1 else f"{stored} · pass {meta.pass_}"

    def stream_distances(self) -> Dict[str, int]:
        """Per inner stream, the most layers between a reader and the layer
        that produced the value it reads, within one stack."""
        out: Dict[str, int] = {}
        for (stack, layer, name), (source, _at) in self.ir.stream_reads.items():
            if source != stack:
                continue
            origin = self.stream_origin(stack, layer, name)
            if origin.iteration is None:
                # The stream's `seed`, read at the stack's entry.
                continue
            out[name] = max(out.get(name, 0), layer - origin.iteration)
        return out

    @memo_property
    def _by_uid(self) -> Mapping[int, SpecIRNode]:
        return self.index.node_by_uid

    def by_uid(self, uid: int) -> Evaluable:
        try:
            return self.index.node(uid)
        except LookupError as exc:
            raise KeyError(str(exc)) from exc


    @memo_property
    def blocks(self) -> Tuple[BlockTemplate, ...]:
        """One `BlockTemplate` per block instance, in spec.model order."""
        return self._structure.blocks

    @memo_property
    def copy_factors(self) -> Layer:
        """`Layer[Tuple[CopyFactor, ...]]`: the named counts each
        weight-bearing leaf is repeated by, outermost first.

        On the PROGRAM and not on an `Analysis`, because nothing here depends
        on a binding: `multiplicity` and the declarations that produced it —
        a block invocation's count, each ancestor `repeat:` — are baked when
        the tree is built. `Analysis.copy_factors` delegates here for the
        consumers that hold a walk.

        The domain is `iter_leaves` — this repository's one definition of a
        leaf that puts a tensor on disk — and NOT the nodes a walk stored. A
        walk is per phase and per stage, so its storage layer leaves out the
        stacks it did not evaluate (MiMo-V2.6 walks 41 of its 73 on-disk
        leaves) while a weight breakdown is about the whole checkpoint.

        Total over those leaves, never partial: an entry of `()` means "not
        repeated", so an ABSENT entry means "not a weight leaf" and nothing
        else. A layer that used both spellings for one thing could not
        refuse a leaf repeated 61 times whose factors went missing.
        """
        return Layer(self, {
            leaf.ir_node.uid: copy_factors_of(
                self, self.by_uid(leaf.ir_node.uid))
            for leaf in iter_leaves(self.resolved)})

    def __repr__(self) -> str:
        return f"Program({self.spec.name}, nodes={len(self._by_uid)})"


# -- whole-stream joins, lowered before the walk --------------------------
#
# Whole-stream joins lowered to graph nodes, before the walk.
#
# A `read: concat` of an appended stream — and a model-level `op:` that names
# one with `axis:` — is `torch.cat` of the stream's k elements in the source,
# after a crop of each when the stream publishes one (Llava's `hs[:, 1:]`
# ahead of `torch.cat(..., dim=-1)`). k is known only at resolve, so the spec
# cannot write that `concat`; this pass writes it, on a copy of the IR
# (`Program` is immutable), as real nodes: a `slice` view per element when
# the stream declares `slice`, then one `concat` of the k inputs, ahead of the
# reading node, which then reads the join. They carry fresh uids
# (`SpecIRTree.make_node`) and provenance `lowering`, and the walk prices, lays
# out and draws them like any node: the join reads k elements and writes
# their sum along the axis, a crop moves nothing. k = 1 is a direct read — the
# element, or its crop — with no `concat` and no copy.
#
# Placement. A model-level reader's nodes are top-level siblings just before
# it, and `Program.stacks` hands them to its stage (`OpStage.prelude`). A
# component reader's are siblings just before it in its parent, so they run
# under the count of the template they sit in, once per layer it stands for.
# Every reading node gets a join of its own.
#
# The element inputs are refs by name (`WholeStreamPairing.element_ref`) that
# the walk binds to the elements the writing stack published — a reference
# out of the reader's scope, as every stream read is.

def _lower_concat_reads(ir: SpecIRTree, rows: Sequence[Any],
                        streams: Mapping[str, TreeStream]) -> SpecIRTree:
    """A copy of `ir` with each concat row of `Program.whole_stream_pairings`
    (`rows`) lowered to its crops and join. `streams` is the tree
    stream table, for what each writer publishes."""
    # The op declarations are the registry's own objects, shared by every
    # tree; copying them would give each node a private copy of its op.
    memo = {id(node.declaration): node.declaration for node in _ir_nodes(ir)
            if node.declaration is not None}
    tree = copy.deepcopy(ir, memo)
    by_uid = {node.uid: node for node in _ir_nodes(tree)}
    for row in rows:
        _Join(tree, by_uid[row.reader_uid], row,
              streams[row.stream].slice).lower()
    return tree


def _ir_nodes(tree: SpecIRTree) -> Iterator[SpecIRNode]:
    yield from _depth_first(tree.top_level)
    for _meta, roots in tree.blocks:
        yield from _depth_first(roots)


class _Join:
    """One reading node's join, written into `tree` ahead of it."""

    def __init__(self, tree: SpecIRTree, reader: SpecIRNode, row: Any,
                 crop: Optional[Tuple[int, int]]) -> None:
        self.tree = tree
        self.reader = reader
        self.row = row
        self.crop = crop

    def lower(self) -> None:
        row, reader = self.row, self.reader
        elements = [row.element_ref(j) for j in range(row.visible)]
        refs = [InputRef(src=None, external_sid=name) for name in elements]
        made: List[SpecIRNode] = []
        if self.crop is not None:
            axis, start = self.crop
            made = [self._node(f"{reader.name}_{row.stream}_crop{j}", "slice",
                               [ref], axis=axis,
                               dims={"start": start})
                    for j, ref in enumerate(refs)]
            refs = [InputRef(src=node) for node in made]
        if len(refs) > 1:
            made.append(self._node(f"{reader.name}_{row.stream}_concat",
                                   "concat", refs, axis=row.axis))
        target: Optional[SpecIRNode] = made[-1] if made else None
        siblings = self._siblings()
        at = next(i for i, node in enumerate(siblings) if node is reader)
        siblings[at:at] = made
        if target is not None:
            self._read_from(reader, target)

    def _siblings(self) -> List[SpecIRNode]:
        """The list the reader sits in: its parent's children, or the root
        list of the scope it heads."""
        parent = self.reader.parent
        if parent is not None:
            return parent.children
        for roots in (self.tree.top_level,
                      *(roots for _meta, roots in self.tree.blocks)):
            if any(node is self.reader for node in roots):
                return roots
        raise ValueError(
            f"{self.reader.display_path}: a reading node in no scope of the "
            f"graph")

    def _node(self, name: str, op: str, refs: Sequence[InputRef], *,
              axis: int, dims: Optional[dict] = None) -> SpecIRNode:
        """A crop or join beside the reader: the reader's scope, role and
        dispatch zone, no weight, no count of its own."""
        reader, parent = self.reader, self.reader.parent
        node = self.tree.make_node(
            name=name, op=op, is_component=False,
            role=reader.role, template=reader.template,
            stack_name=reader.stack_name,
            component_path=reader.component_path,
            component_scope=reader.component_scope,
            multiplicity=parent.multiplicity if parent is not None else 1,
            active_multiplicity=(parent.active_multiplicity
                                 if parent is not None else 1),
            in_dispatch_zone=reader.in_dispatch_zone,
            axis=axis,
            dims=dict(dims or {}),
            dims_raw={key: str(value) for key, value in (dims or {}).items()},
            inputs_obj=tuple(refs),
            is_compute_only=True,
            provenance="lowering")
        node.parent = parent
        return node

    def _read_from(self, node: SpecIRNode, target: SpecIRNode) -> None:
        """Point every ref to the stream in `node`'s subtree at `target`.
        A component body names the caller's tensor by the caller's name,
        so the call and its body move together; the stream's name stays
        on the edge (`InputRef`)."""
        name = self.row.stream
        node.inputs_obj = tuple(
            ref.retarget(src=target, port="", external_sid=name)
            if ref.external_sid == name else ref
            for ref in node.inputs_obj or ())
        for child in node.children:
            self._read_from(child, target)
