"""Framework-binding YAML registry.

Loads `backend/inference/framework_bindings/<framework>.yaml` into a
`framework -> FrameworkBinding` registry. A binding holds the framework's
fusion patterns — the fused-op concepts it runs as one launch, each with
the `source_anchor` that shows it and the `when:` it does it — and the
serving choices a measured kernel's key depends on that the framework, not
the model, makes: the paged-KV page (`kv_block_size`) and where the
framework reads the Mamba-2 scan chunk (`ssm_chunk_size: {from_config: [...]}`,
the checkpoint-config fields it consults, in order). Both are declared in
every binding file, never defaulted.
Which implementation a serving framework dispatches to is a binding fact
(`kernel_dispatches`: provider library plus the provider's COMPLETE resolved
implementation id). Which release measured that implementation, and what
latency it measured, remain the corpus row's identity.

There is one binding per framework. It describes the latest release its facts
were read at, named by `audited_at: {tag, commit}`; re-auditing at a newer
release moves the facts and the tag together, and nothing keeps the old one.

Cross-validation at load time: every `fused_op` referenced by a binding
must exist in `backend/inference/fusion_plans/`. Bindings pointing to
unknown fused_ops are rejected with an explicit error naming the file.

An entry whose kernel the framework runs only under conditions says so in
`when:`, a closed vocabulary checked at load (`DispatchCondition`). The
deployment answers six keys — a server flag, the activation dtype, the
device, the minimum compute capability, the paged-KV page, and the
vocabulary tensor-parallel degree — through
`FrameworkBinding.deployed`; the graph answers the rest
(`eval.fusion.GraphCondition`) during the rewrite. A key outside the
vocabulary is a load error, so a condition cannot sit in the file unread.

Which of the three decides a key — the card, the deployment or the walk —
is declared beside the vocabulary (`DispatchCondition.CARD_KEYS`,
`DEPLOYMENT_KEYS`, `GraphCondition`'s fields) and checked at load
(`_check_dispatch_vocabulary`). The card's share is read off the sheet row
as the card's environment (`CardEnvironment`), which a build asks through
its recording answerer: a walk is right on every card that answers the
decisions it recorded alike (`arch.eval.domain.WalkDomain`).

One level out, the sheet's own columns are classified the same way and for
the same reason (`_check_card_fact_classification`): every `gpu_specs.csv`
column says whether it changes a WALK, changes a PRICE, or is read by
neither, and a column classified nowhere fails the load. A column a walk
reads with nobody having said it is a walk fact leaves `CardEnvironment`
too coarse, and then every walk reused across cards it calls alike is one
card's answer published as another's.

This `when:` is not the spec's `when:`. A spec node's or tied weight's
`when:` (`arch.schema.graph.GraphNode.when`, `arch.schema.model.TiedWeightSpec`)
is an expression the model config decides (a dim symbol, or a config field
such as `config.tie_word_embeddings`); it says whether the model has a step or
a tie. A binding's `when:` is a mapping over the closed
keys above that the deployment and the graph decide; it says whether the
framework runs its kernel for that step.

A binding owns no communication algorithm or price: no pipeline wire, no
payload a cut hands on, no pipeline support, and no collective algorithm.
It may declare a *placement* the walk can express (`placements`), such as
which side of DSA's DCP index-cache split the engine chooses; the walk derives
the communication from that placement. Framework source is a reference for an
implementation, a fusion pattern, a placement and a measured kernel's
identity — nothing else — so a pipeline crossing is priced the same under
every framework, from the graph's dataflow, and a standalone collective as
its envelope over the algorithms the card's fabric runs
(`comm_cost.Envelope`). A communication fusion (an all-reduce folded into a
norm or a GEMM) is a launch, and is bound like any other.
"""
from __future__ import annotations

import json
from backend.arch.yaml_load import load_yaml
import logging
import os
import re
from enum import Enum
from dataclasses import (dataclass, field, fields,
                         fields as dataclass_fields, is_dataclass, replace)
from types import MappingProxyType
from typing import (Any, ClassVar, Dict, FrozenSet, Mapping,
                    Optional, Sequence, Tuple, Union, get_type_hints)

import sympy as sp
import yaml as _yaml

from backend.arch import roles as roles_registry
from backend.arch.activation_formats import ACTIVATION_FORMATS
from backend.arch.dims import PHASES, capabilities_of, world_by_label
from backend.arch.dtypes import UnknownDtype, canonical
from backend.arch.eval.domain import CardVocabulary
from backend.arch.eval.fusion import CROSSES, GraphCondition
from backend.arch.layout.parallel_config import ParallelConfig
from backend.arch.quant_schemes import QUANT_SCHEMES
from backend.inference.fusion_plans import FUSION_SCHEMES
from backend.inference import gpu_specs
from backend.inference.gpu_specs import peak_families
from backend.inference.op_signatures import op_bindings


_logger = logging.getLogger(__name__)

class _PlacementKey(Enum):
    """Placement vocabulary, derived against `ParallelConfig` at load.

    A member's value is also the `ParallelConfig` field it owns. The enum is
    the one authority for what a binding may place; the config field's enum
    annotation is the one authority for its values.
    """

    DSA_INDEXER_CACHE = "dsa_indexer_cache"


def _placement_field(key: _PlacementKey) -> type:
    """The `ParallelConfig` enum field a placement key owns."""
    annotation = get_type_hints(ParallelConfig).get(key.value)
    if not (isinstance(annotation, type) and issubclass(annotation, Enum)):
        raise ValueError(
            f"placement key {key.value!r} has no enum field on "
            "ParallelConfig")
    return annotation


def match_order(op_name: str) -> Tuple[int, int, str]:
    """The order plans are tried in, most specific first — the one sort key
    every caller that applies several plans to one graph uses (the binding
    loader, `playground.module_bench`), so two of them cannot try the same
    plans in different orders.

    The matcher consumes matched nodes; if a generic scheme runs first it
    can preempt a larger pattern that contains it as a substructure (the
    parallel-form `merged_column_parallel_linear` taking the gate+up
    linears inside `gated_act_ffn`). Sorting on the pattern itself makes
    the right thing happen without any author discipline:

      1. Required pattern nodes, descending. An `optional` node is not
         one: a plan that MAY take the activation cast after its sink
         (`silu_and_mul`) is no larger than its plain pattern, and counting
         the cast let `fused_add_rmsnorm` preempt the
         `allreduce_fused_rmsnorm` that contains it.
      2. All pattern nodes, optional members included, descending: of two
         plans with the same required core, the one that can take more in
         goes first. `fused_add_rmsnorm` (add, norm, optional cast) is
         tried before `fused_rmsnorm_quant` (norm, cast), so an add + norm
         + cast chain is the add's launch and the bare-norm plan sees only
         the norms no add precedes.
      3. The plan's name: an order that is the same in every process and
         every caller, not a file's or a set's. It decides nothing: two
         plans equal on 1 and 2 that would both match one node set are
         refused where they are applied (`eval.fusion_order`, from
         `Framework.rewrite`), since which of them took it would be an
         alphabetical accident.

    A parallel-form pattern (N >= 2 anonymous siblings of one op, the most
    generic shape) and an unknown scheme rank as size 0 on both counts.
    """
    scheme = FUSION_SCHEMES.get(op_name)
    pattern = None if scheme is None else scheme.naive_pattern
    if pattern is None:
        return (0, 0, op_name)
    required, total = pattern.specificity()
    return (-required, -total, op_name)


@dataclass(frozen=True)
class ServingDeployment:
    """The deployment facts a binding's `when:` asks: the server flags the
    caller turned on or off, the activation dtype (a serving-dtype name,
    `BF16`), and the request-owned serving facts a primitive kernel
    dispatch can ask. Not the card: a build asks the card only through its
    recording answerer (`arch.eval.domain.Answers`), over the card its
    caller names beside the binding — one card per read, never one riding
    in the binding and another in the read.

    A fact left None is unknown, and a condition on an unknown fact does
    not hold: a kernel is not claimed for a deployment nobody described.
    The activation dtype is the walk's model dtype
    (`ResolvedPrecision.model_dtype`, what the caller passes), never a
    per-role edge width: an `edge_dtypes` entry's own `when:` is answered
    against this deployment, so reading a resolved edge here would make a
    width depend on itself.
    """

    server_flags: Tuple[Tuple[str, ServerOption], ...] = ()
    activation_dtype: Optional[str] = None
    #: The paged-KV page this request deploys with. A framework binding's
    #: own default is resolved by the caller that owns the cache-manager
    #: fact; a primitive dispatch condition must not guess it.
    kv_block_size: Optional[int] = None
    #: The vocabulary-parallel tensor-parallel degree (the attention TP
    #: world), or None when the caller did not state a parallel deployment.
    tensor_parallel: Optional[int] = None

    #: The expert-parallel degree (`ParallelConfig.ep_moe`, the `moe_copies`
    #: world), or None when the caller did not state a parallel deployment.
    #: A framework that picks a different MoE kernel once the experts are
    #: spread across ranks reads this, not `tensor_parallel`: the two are
    #: separate worlds and a MoE dispatch asks about the expert one.
    expert_parallel: Optional[int] = None
    #: Extra model classes the deployment opts into serving as (e.g.
    #: `("DeepseekV41ForCausalLM",)`), **additive** (unioned with
    #: `Program.architectures`) when answering `GraphCondition.admits_program`
    #: for both `architectures:` and `excluded_architectures:`. Lets
    #: counterfactual specs opt into a framework's architecture-gated kernels
    #: without mutating `config["architectures"]`. Model class names are a
    #: model-side vocabulary shared across frameworks, so `deployed()` does
    #: not reject classes a given binding has no rule for.
    serve_as_architectures: Tuple[str, ...] = ()

    @classmethod
    def of(cls, *, server_flags: Optional[Mapping[str, ServerOption]] = None,
           activation_dtype: Optional[str] = None,
           kv_block_size: Optional[int] = None,
           tensor_parallel: Optional[int] = None,
           expert_parallel: Optional[int] = None,
           serve_as_architectures: Optional[Sequence[str]] = None
           ) -> "ServingDeployment":
        flags = []
        for name, value in (server_flags or {}).items():
            if isinstance(value, int) and not isinstance(value, bool):
                flags.append((str(name), int(value)))
            elif isinstance(value, (bool, str)):
                flags.append((str(name), value))
            else:
                raise ValueError(
                    f"server option {name!r} is a boolean, string, or "
                    f"integer, not {value!r}")
        extra_archs: list[str] = []
        if serve_as_architectures is not None:
            if isinstance(serve_as_architectures, (str, bytes)):
                raise ValueError(
                    "serve_as_architectures must be a sequence of class "
                    f"names, not {type(serve_as_architectures).__name__}")
            for arch in serve_as_architectures:
                if not isinstance(arch, str) or not arch.strip():
                    raise ValueError(
                        "serve_as_architectures entries must be non-empty "
                        f"strings, got {arch!r}")
                extra_archs.append(arch.strip())
        return cls(tuple(sorted(flags)), activation_dtype, kv_block_size,
                   tensor_parallel, expert_parallel,
                   tuple(sorted(set(extra_archs))))

    @classmethod
    def at(cls, *, activation_dtype: Optional[str],
           server_flags: Optional[Mapping[str, ServerOption]] = None,
           kv_block_size: Optional[int] = None,
           tensor_parallel: Optional[int] = None,
           expert_parallel: Optional[int] = None,
           serve_as_architectures: Optional[Sequence[str]] = None
           ) -> "ServingDeployment":
        """The deployment an estimate request describes: its activation
        dtype, its parallel worlds, and the server options it set. A dtype
        the tables do not know leaves that fact unknown."""
        try:
            dtype = (None if activation_dtype is None
                     else canonical(activation_dtype))
        except UnknownDtype:
            dtype = None
        return cls.of(server_flags=server_flags, activation_dtype=dtype,
                      kv_block_size=kv_block_size,
                      tensor_parallel=tensor_parallel,
                      expert_parallel=expert_parallel,
                      serve_as_architectures=serve_as_architectures)

    def flag(self, name: str, default: ServerOption) -> ServerOption:
        return dict(self.server_flags).get(name, default)


#: One value of a framework's server selector. Boolean covers a switch;
#: string and integer cover the choices vLLM exposes (for example
#: `linear_backend=auto` or `flash_attn_version=3`).
ServerOption = Union[bool, str, int]


def capability(text: str, where: str = "compute capability"
               ) -> Tuple[int, int]:
    """`"10.0"` -> `(10, 0)`: a CUDA compute capability compared as the
    framework compares it, major then minor."""
    major, dot, minor = str(text).partition(".")
    if not (dot and major.isdigit() and minor.isdigit()):
        raise ValueError(f"{where}: {text!r} is not `major.minor`")
    return int(major), int(minor)


@dataclass(frozen=True)
class ResolvedLaunch:
    """The precision-resolved identity of one per-op launch.

    This is not a second precision resolver: `point_keys` builds it from
    `RowIdentity.leaf_dtype_env`, the same dtype environment that becomes
    the PhysicalKey, after the precision profile and `precision_launches`
    have materialized the walk. Dispatch conditions may read the closed
    semantic facts here (currently whether the whole applicable operand
    environment is plain BF16); they cannot enumerate weight schemes or MMA
    families in a binding file.
    """
    activation_dtype: Optional[str]
    dtype_env: Mapping[str, Any]

    @classmethod
    def from_dtype_env_json(cls, text: str) -> "ResolvedLaunch":
        env = json.loads(text)
        if not isinstance(env, dict):
            raise ValueError("a resolved launch dtype environment is an object")
        activation = env.get("activation")
        if not isinstance(activation, str):
            raise ValueError("a resolved launch states its activation dtype")
        # Canonicalised, because the other side of the comparison is.
        # `DispatchCondition.of` puts a condition's own values through
        # `canonical(...).lower()`, so `activation_dtype: [int8]` is STORED
        # as `i8` — while a key spells the same dtype `int8`, and `_among`
        # compares the two strings. Of the twelve corpus tokens only five
        # survive that round trip unchanged, `bf16` among them, which is
        # why every bf16 condition worked and nothing else ever could.
        #
        # `ServingDeployment.at` already canonicalises its own activation
        # dtype for exactly this reason; this is the launch-side half of
        # the same fact, which had been read raw. An unknown spelling
        # becomes None, as it does there: a fact nothing can name satisfies
        # no condition that names one, which is what an unmatched spelling
        # did anyway.
        try:
            dtype = canonical(activation).lower()
        except UnknownDtype:
            dtype = None
        return cls(dtype, env)

    @property
    def unquantized_bf16(self) -> bool:
        """Whether every launch operand this key states is plain BF16.

        A launch without a weight, KV, or cache-format slot does not invent
        one; a slot it does state must be `bf16`, and no scale granularity
        or named quantized format may be present.
        """
        operand_slots = ("activation", "weight", "kv", "output")
        shape_slots = ("weight_granularity", "activation_granularity",
                       "output_format", "kv_format", "metadata")
        return (all(self.dtype_env.get(slot) == "bf16"
                    for slot in operand_slots if slot in self.dtype_env)
                and not any(slot in self.dtype_env for slot in shape_slots))


def _roles_by_node(raw: Any, where: str
                   ) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    """`when.roles` as `{<pattern node>: [<role>, ...]}`.

    Keyed by the pattern's own node name because that is what carries the
    difference: V4.1's indexer key and its latent KV are the same norm → rope
    → re-join and only the two NORMS have different roles, so "some member is
    an indexer node" cannot tell the chains apart while "the node this match
    bound as the pattern's norm is an indexer node" can — and reads both ways,
    so each framework states which chain its kernel runs. The node name is
    checked against the match (`GraphCondition.admits_match`); the roles are
    checked here, against `roles.yaml`.
    """
    if raw is None:
        return ()
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            f"{where}: `when.roles` is a mapping from a pattern node to the "
            f"roles its match may be declared in "
            f"(`{{norm: [attention_indexer]}}`); got {raw!r}")
    out = []
    for node, allowed in raw.items():
        if isinstance(allowed, str):
            allowed = [allowed]
        if (not isinstance(node, str) or not isinstance(allowed, list)
                or not allowed
                or not all(isinstance(r, str) for r in allowed)):
            raise ValueError(
                f"{where}: `when.roles[{node!r}]` is a non-empty list of "
                f"role names; got {allowed!r}")
        unknown = [r for r in allowed if not roles_registry.is_registered(r)]
        if unknown:
            raise ValueError(
                f"{where}: `when.roles[{node!r}]` {unknown} are not roles of "
                "roles.yaml")
        out.append((node, tuple(allowed)))
    return tuple(out)


def _reject_shared_patterns(fname: str, ops) -> None:
    """Two plans of one binding over one naive pattern — nodes, edges and
    io_mapping — are refused: which one matches would be the yaml order. A
    launch that writes its output quantised is not such a twin of its plain
    form; it names the cast as a member (`fused_q_kv_rmsnorm_quant`), so
    its pattern is the larger one and specificity tries it first."""
    groups: Dict[str, list] = {}
    for op in ops:
        key = FUSION_SCHEMES[op].naive_pattern.model_dump_json()
        groups.setdefault(key, []).append(op)
    for members in groups.values():
        if len(members) > 1:
            raise ValueError(
                f"framework_bindings/{fname}: {members!r} bind one pattern; "
                "which one matches would be the yaml order")


def _among(fact: Optional[str], allowed: Tuple[str, ...]) -> bool:
    """Whether a deployment fact is one a condition lists; a condition that
    lists none asks nothing, and an unknown fact satisfies any list."""
    return not allowed or (fact is not None and fact.lower() in allowed)


def _canonical_dtype(fact: Optional[str]) -> Optional[str]:
    """A dtype token as the conditions spell theirs.

    `DispatchCondition.of` puts a condition's own values through
    `canonical(...).lower()`, and `ResolvedLaunch` does the same to the
    launch side (commit 0016). A slot read straight out of a
    `dtype_env` — the output slot is one — is still in the corpus spelling,
    so it has to take the same route or `int8` would be compared against
    the stored `i8` and never match. That is the same defect 0016 fixed
    for `activation_dtype`, one slot over.
    """
    if fact is None:
        return None
    try:
        return canonical(fact).lower()
    except UnknownDtype:
        return None


@dataclass(frozen=True)
class DispatchCondition:
    """When a framework runs a bound kernel, as its source decides it.

    The vocabulary is closed (`KEYS`); each key is a fact the analysis
    already owns:

    * `server_flag: {name, default, value}` — a server argument the
      dispatch reads (sglang `enable_fused_qk_norm_rope`, default false); the
      entry holds while the flag is `value` (true when omitted). The caller
      sets it through the API (`framework_options`); unset, the default holds.
      A non-boolean choice is stated the same way: vLLM's audited linear
      path is `linear_backend=auto`, while another request may say
      `flashinfer_cutedsl`.
    * `activation_dtype: [...]` — the deployment's activation dtype.
    * `kv_block_size: [<positive page>, ...]` — the paged-KV page the request
      deploys with. The binding's default is resolved once by the caller
      before the condition is asked; the condition never derives a provider
      implementation suffix from it.
    * `tensor_parallel: [<degree>, ...]` — the degree of the vocabulary/
      attention tensor-parallel world. It scopes a declaration audited only
      on an unsharded deployment; PP/EP alone do not change it.
    * `expert_parallel: [<degree>, ...]` — the degree of the MoE
      expert-parallel world (`ParallelConfig.ep_moe`). A framework whose MoE
      dispatch/combine kernel changes once the experts are spread across
      ranks states that here: vLLM-Ascend registers only the all-gather
      path while the expert world is one rank, and selects among several
      others above it (vllm_ascend/ascend_forward_context.py:397-398).
      `tensor_parallel` is a different world and does not answer it.
    * `device: [...]` — the GPU SKU's `device` (`gpu_specs.csv`).
    * `min_compute_capability: "<major>.<minor>"` — the GPU SKU's CUDA
      compute capability (`gpu_specs.csv`) is at least this, the threshold a
      framework's kernel selection tests (vLLM `has_device_capability(100)`
      is `>= (10, 0)`, vllm/platforms/interface.py:531, comparison :549;
      the family test `is_device_capability_family` :577-588; sglang
      `is_sm100_or_newer`, a major of 10 or more).
    * `below_compute_capability: "<major>.<minor>"` — the same fact, below
      this (exclusive): a kernel a framework replaces from some capability on
      (vLLM V4.1's SM100 default attention takes the q rotation out of the
      KV-insert launch, models/deepseek_v41/nvidia/model.py:235-243).
      `unquantized_bf16_launch: true` — a fact of the precision-resolved
      launch, supplied per row after `precision_launches` has materialized
      it. It is one boolean, not a second dtype table: the launch is active
      only when every operand slot it has is plain BF16.
      `excluded_architectures`, `head_dim`,
      `rotation_covers_head`, `dims`, `phase`, `world_local: {world, dim,
      divides: true | local_in: [...]}`, `readers_eat`, `roles`, `routed`,
      `block_reads_stream` — the part the walk answers, asked during the rewrite
      (`eval.fusion.GraphCondition`). `phase` names phases of `dims.PHASES`;
      it is the walk's, not the deployment's, because one deployed binding
      rewrites both of an estimate's walks.
    """
    server_flag: Optional[Tuple[str, ServerOption]] = None
    activation_dtype: Tuple[str, ...] = ()
    kv_block_size: Tuple[int, ...] = ()
    tensor_parallel: Tuple[int, ...] = ()
    expert_parallel: Tuple[int, ...] = ()
    device: Tuple[str, ...] = ()
    min_compute_capability: Optional[Tuple[int, int]] = None
    below_compute_capability: Optional[Tuple[int, int]] = None
    #: MMA peak families (`gpu_specs.PEAK_COLUMNS`) the card must list
    #: (`CardVocabulary.peak(f) == 1`): e.g. `requires_peaks: [fp8]` gates
    #: Ascend 950 (A5, DaVinci3) FP8/MXFP kernels off Ascend 910C (A3).
    requires_peaks: Tuple[str, ...] = ()
    unquantized_bf16_launch: Optional[bool] = None
    #: The dtype a kernel WRITES, when that is what decides which kernel it
    #: is. A quantise cell's activation slot is the WIDE input it reads
    #: (`bf16`); `int8` is what it writes. `activation_dtype` names the
    #: input, so a condition saying `activation_dtype: [int8]` for a
    #: quantise kernel names the wrong slot and can never hold — which is
    #: what kept the two measured `quantise_activation` rows unread.
    output_dtype: Tuple[str, ...] = ()
    graph: GraphCondition = field(default_factory=GraphCondition)
    server_flag_value: ServerOption = True
    #: The platforms this condition's binding was NOT audited on: the sheet's
    #: own device vocabulary (`gpu_specs.sheet_devices`) less the file's
    #: `devices:`, stamped onto every condition at load
    #: (`_on_audited_devices`). A card that STATES one of them does not run
    #: this file's kernels, whatever else the entry asks — which is how an
    #: entry that asks nothing refuses it too. Not a `when:` key: the file
    #: states its platforms once (`FrameworkBinding.devices`) and nothing
    #: here is an author's to write.
    #:
    #: It refuses a card that says it is another platform, NOT a build with
    #: no card: an undescribed GPU states no device, so an entry that asks
    #: for none still fires on it, as it did before this scope existed. An
    #: entry that does ask (`device:`) keeps refusing it, having asked for a
    #: fact nobody answered.
    refused_devices: Tuple[str, ...] = ()

    KEYS = frozenset({"server_flag", "activation_dtype", "output_dtype",
                      "device",
                      "kv_block_size", "tensor_parallel", "expert_parallel",
                      "min_compute_capability", "below_compute_capability",
                      "requires_peaks",
                      "unquantized_bf16_launch",
                      "architectures",
                      "excluded_architectures", "head_dim",
                      "rotation_covers_head", "dims", "phase",
                      "world_local", "readers_eat", "roles", "routed",
                      "block_reads_stream"})

    #: The keys a CARD decides, each naming the `gpu_specs.csv` column it
    #: reads (`CardEnvironment` binds the card variables off it).
    #: `card_predicate` is their one statement and `CardEnvironment` binds
    #: a card through exactly these columns: a `when:` key over a new card
    #: fact enters the environment by being classified here. A key classified in neither this nor
    #: `CARD_PEAK_KEYS` nor `DEPLOYMENT_KEYS` nor `GraphCondition`'s fields is refused at load
    #: (`_check_dispatch_vocabulary`).
    CARD_KEYS: ClassVar[Mapping[str, str]] = MappingProxyType({
        "device": "device",
        "min_compute_capability": "compute_capability",
        "below_compute_capability": "compute_capability"})
    #: Card keys decided by the sheet's MMA peak columns (`gpu_specs.PEAK_COLUMNS`,
    #: already bound into `CardEnvironment.peaks` and `_card_walk_columns()`).
    CARD_PEAK_KEYS: ClassVar[FrozenSet[str]] = frozenset({"requires_peaks"})
    #: The keys the DEPLOYMENT decides: the caller's server flags and the
    #: walk's activation dtype. Facts of a request, not of a card — two
    #: cards of one environment answer them alike by construction.
    DEPLOYMENT_KEYS: ClassVar[FrozenSet[str]] = frozenset(
        {"server_flag", "activation_dtype", "kv_block_size",
         "tensor_parallel", "expert_parallel"})
    #: The keys the precision-resolved LAUNCH decides, supplied per row by
    #: `point_keys` after `precision_launches` has materialized the walk.
    #: They are neither card nor request facts and are never guessed from a
    #: checkpoint id.
    LAUNCH_KEYS: ClassVar[FrozenSet[str]] = frozenset(
        {"unquantized_bf16_launch", "output_dtype"})

    def holds_for(self, deployment: ServingDeployment,
                  launch: Optional["ResolvedLaunch"] = None) -> bool:
        """Whether the deployment's facts satisfy every deployment key; an
        unknown fact satisfies none. The card keys are not the
        deployment's: a build asks them (`card_predicate`). A supplied `launch` owns the
        precision-resolved activation: `activation_dtype` then reads that
        launch, not the request's model dtype."""
        activation = (deployment.activation_dtype if launch is None
                      else launch.activation_dtype)
        # The output slot is a property of one launch, not of the request:
        # a condition naming it is unsatisfiable without a launch, exactly
        # like `unquantized_bf16_launch`.
        output = (None if launch is None
                  else launch.dtype_env.get("output"))
        return ((self.server_flag is None
                or deployment.flag(*self.server_flag)
                    == self.server_flag_value)
                and _among(activation, self.activation_dtype)
                and _among(_canonical_dtype(output), self.output_dtype)
                and (self.unquantized_bf16_launch is None
                     or (launch is not None
                         and launch.unquantized_bf16
                         == self.unquantized_bf16_launch))
                and (not self.kv_block_size
                     or (deployment.kv_block_size is not None
                         and deployment.kv_block_size in self.kv_block_size))
                and (not self.tensor_parallel
                     or (deployment.tensor_parallel is not None
                         and deployment.tensor_parallel
                         in self.tensor_parallel))
                and (not self.expert_parallel
                     or (deployment.expert_parallel is not None
                         and deployment.expert_parallel
                         in self.expert_parallel)))

    def card_predicate(self) -> Any:
        """This condition's card keys (`CARD_KEYS`) as one predicate over
        the card's variables (`CardEnvironment`): the part of a dispatch a
        card decides — the device its kernel needs and the capability
        window it runs in. True for a condition that asks no card. A build
        asks it through its recording answerer, never against a card it
        holds (`arch.eval.domain.Answers`)."""
        cc = CardVocabulary.capability()
        parts = []
        if self.device:
            parts.append(sp.Or(*(sp.Eq(CardVocabulary.device(device), 1)
                                 for device in self.device)))
        # The file's platform scope: not a card of another platform. Stated
        # as the refusal rather than as "one of mine" so an undescribed GPU
        # is not read as the wrong one.
        parts.extend(sp.Eq(CardVocabulary.device(device), 0)
                     for device in self.refused_devices)
        if self.min_compute_capability is not None:
            parts.append(cc >= CardEnvironment.capability_of(
                self.min_compute_capability))
        if self.below_compute_capability is not None:
            # A card that states no capability (`cc` 0) is below nothing.
            parts.append(sp.And(cc > 0, cc < CardEnvironment.capability_of(
                self.below_compute_capability)))
        parts.extend(
            sp.Eq(CardVocabulary.peak(family), 1)
            for family in self.requires_peaks)
        return sp.And(*parts)

    def as_dict(self) -> Dict[str, Any]:
        """The condition as the binding file states it (set keys only)."""
        out: Dict[str, Any] = {}
        if self.server_flag is not None:
            out["server_flag"] = {"name": self.server_flag[0],
                                  "default": self.server_flag[1]}
            if self.server_flag_value != self.server_flag[1]:
                out["server_flag"]["value"] = self.server_flag_value
        for key, value in (("architectures", self.graph.architectures),
                           ("excluded_architectures",
                            self.graph.excluded_architectures),
                           ("head_dim", self.graph.head_dim),
                           ("phase", self.graph.phase),
                           ("activation_dtype", self.activation_dtype),
                           ("output_dtype", self.output_dtype),
                           ("kv_block_size", self.kv_block_size),
                           ("tensor_parallel", self.tensor_parallel),
                           ("expert_parallel", self.expert_parallel),
                           ("device", self.device),
                           ("requires_peaks", self.requires_peaks)):
            if value:
                out[key] = list(value)
        if self.min_compute_capability is not None:
            out["min_compute_capability"] = "%d.%d" % self.min_compute_capability
        if self.below_compute_capability is not None:
            out["below_compute_capability"] = (
                "%d.%d" % self.below_compute_capability)
        if self.unquantized_bf16_launch is not None:
            out["unquantized_bf16_launch"] = self.unquantized_bf16_launch
        if self.graph.rotation_covers_head is not None:
            out["rotation_covers_head"] = self.graph.rotation_covers_head
        if self.graph.world_local is not None:
            world, dim, local_in = self.graph.world_local
            out["world_local"] = ({"world": world, "dim": dim,
                                   "local_in": list(local_in)} if local_in
                                  else {"world": world, "dim": dim,
                                        "divides": True})
        if self.graph.readers_eat is not None:
            out["readers_eat"] = self.graph.readers_eat
        if self.graph.routed is not None:
            out["routed"] = self.graph.routed
        if self.graph.roles:
            out["roles"] = {node: list(allowed)
                            for node, allowed in self.graph.roles}
        if self.graph.dims:
            out["dims"] = {name: list(values)
                           for name, values in self.graph.dims}
        return out

    @classmethod
    def parse(cls, raw: Any, where: str,
              allowed: frozenset = KEYS) -> "DispatchCondition":
        if not isinstance(raw, dict):
            raise ValueError(f"{where}: `when` must be a mapping")
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(
                f"{where}: `when` keys {unknown} are not in the vocabulary "
                f"{sorted(allowed)}")
        flag = raw.get("server_flag")
        value = True
        if flag is not None:
            def option(item: Any) -> bool:
                return (isinstance(item, (bool, int))
                        or (isinstance(item, str) and bool(item.strip())))
            if (not isinstance(flag, dict)
                    or not {"name", "default"} <= set(flag)
                    or not set(flag) <= {"name", "default", "value"}
                    or not isinstance(flag["name"], str)
                    or (isinstance(flag["name"], str) and not flag["name"])
                    or not option(flag["default"])
                    or not option(flag.get("value", flag["default"]))):
                raise ValueError(
                    f"{where}: `when.server_flag` is "
                    f"{{ name: <server argument>, default: <bool, string, "
                    f"or integer>, value: <that type, default when "
                    f"omitted> }}")
            # Boolean switches preserve Batch 1's spelling: an omitted value
            # means TRUE even when the framework's default is false. A
            # choice-valued selector instead keeps its declared default when
            # the request does not state one.
            value = flag.get(
                "value", True if isinstance(flag["default"], bool)
                else flag["default"])
            flag = (flag["name"], flag["default"])

        def names(key: str) -> Tuple[str, ...]:
            value = raw.get(key) or []
            if not isinstance(value, list) or not all(
                    isinstance(v, str) for v in value):
                raise ValueError(f"{where}: `when.{key}` is a list of names")
            return tuple(value)

        def integers(key: str) -> Tuple[int, ...]:
            value = raw.get(key) or []
            if not isinstance(value, list) or not all(
                    isinstance(v, int) and not isinstance(v, bool)
                    for v in value):
                raise ValueError(f"{where}: `when.{key}` is a list of integers")
            return tuple(value)

        for key in ("kv_block_size", "tensor_parallel", "expert_parallel"):
            if any(value <= 0 for value in integers(key)):
                raise ValueError(
                    f"{where}: `when.{key}` is a list of positive integers")

        def dims() -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
            value = raw.get("dims") or {}
            if not isinstance(value, dict) or not all(
                    isinstance(name, str) and isinstance(vals, list) and vals
                    and all(isinstance(v, int) and not isinstance(v, bool)
                            for v in vals)
                    for name, vals in value.items()):
                raise ValueError(f"{where}: `when.dims` maps a dim name to a "
                                 "non-empty list of integers")
            return tuple(sorted((name, tuple(vals))
                                for name, vals in value.items()))

        phases = names("phase")
        unknown_phases = sorted(set(phases) - set(PHASES))
        if unknown_phases:
            raise ValueError(
                f"{where}: `when.phase` names {unknown_phases}, which are not "
                f"phases {list(PHASES)}")
        local = raw.get("world_local")
        if local is not None:
            forms = ({"world", "dim", "divides"}, {"world", "dim", "local_in"})
            if (not isinstance(local, dict) or set(local) not in forms
                    or not isinstance(local["world"], str)
                    or not isinstance(local["dim"], str)
                    or ("divides" in local and local["divides"] is not True)
                    or ("local_in" in local and not (
                        isinstance(local["local_in"], list) and local["local_in"]
                        and all(isinstance(v, int) and not isinstance(v, bool)
                                and v > 0 for v in local["local_in"])))):
                raise ValueError(
                    f"{where}: `when.world_local` is {{ world: <world label>, "
                    f"dim: <dim symbol>, divides: true }} or {{ world, dim, "
                    f"local_in: [<positive per-rank counts>] }}")
            if local["world"] not in world_by_label():
                raise ValueError(
                    f"{where}: `when.world_local.world` {local['world']!r} is "
                    f"not a world label {sorted(world_by_label())}")
            if local["world"] not in {
                    w.label for w in capabilities_of(local["dim"])}:
                raise ValueError(
                    f"{where}: `when.world_local.dim` {local['dim']!r} is not "
                    f"a symbol world {local['world']!r} may split (dims.yaml "
                    f"`shardable_by`)")
            local = (local["world"], local["dim"],
                     tuple(local.get("local_in") or ()))
        covers = raw.get("rotation_covers_head")
        if covers is not None and not isinstance(covers, bool):
            raise ValueError(f"{where}: `when.rotation_covers_head` is a bool")
        unquantized = raw.get("unquantized_bf16_launch")
        if unquantized is not None and not isinstance(unquantized, bool):
            raise ValueError(
                f"{where}: `when.unquantized_bf16_launch` is a bool")
        declared_roles = _roles_by_node(raw.get("roles"), where)
        routed = raw.get("routed")
        if routed is not None and not isinstance(routed, bool):
            raise ValueError(f"{where}: `when.routed` is a bool")
        reads_stream = raw.get("block_reads_stream")
        if reads_stream is not None and not isinstance(reads_stream, bool):
            raise ValueError(
                f"{where}: `when.block_reads_stream` is a bool — whether the "
                "block this match sits in declares a cross-layer stream read")
        eats = raw.get("readers_eat")
        if eats is not None and eats not in ACTIVATION_FORMATS:
            raise ValueError(
                f"{where}: `when.readers_eat` {eats!r} names no activation "
                f"format (arch/activation_formats/); known: "
                f"{sorted(ACTIVATION_FORMATS)}")
        def bound(key: str) -> Optional[Tuple[int, int]]:
            value = raw.get(key)
            if value is None:
                return None
            if not isinstance(value, str):
                raise ValueError(f"{where}: `when.{key}` is a `major.minor` "
                                 "string")
            return capability(value, where)

        minimum = bound("min_compute_capability")
        below = bound("below_compute_capability")
        peaks = tuple(n.lower() for n in names("requires_peaks"))
        unknown_peaks = sorted(set(peaks) - set(gpu_specs.PEAK_COLUMNS))
        if unknown_peaks:
            raise ValueError(
                f"{where}: `when.requires_peaks` {unknown_peaks} name no MMA "
                f"family in gpu_specs.PEAK_COLUMNS; known: "
                f"{sorted(gpu_specs.PEAK_COLUMNS)}")
        return cls(
            server_flag=flag,
            activation_dtype=tuple(canonical(n).lower()
                                   for n in names("activation_dtype")),
            output_dtype=tuple(canonical(n).lower()
                               for n in names("output_dtype")),
            kv_block_size=integers("kv_block_size"),
            tensor_parallel=integers("tensor_parallel"),
            expert_parallel=integers("expert_parallel"),
            device=tuple(n.lower() for n in names("device")),
            min_compute_capability=minimum,
            below_compute_capability=below,
            requires_peaks=peaks,
            unquantized_bf16_launch=unquantized,
            graph=GraphCondition(architectures=names("architectures"),
                                 excluded_architectures=names(
                                     "excluded_architectures"),
                                 head_dim=integers("head_dim"),
                                 rotation_covers_head=covers,
                                 dims=dims(),
                                 phase=phases,
                                 world_local=local,
                                 readers_eat=eats,
                                 roles=declared_roles,
                                 routed=routed,
                                 block_reads_stream=reads_stream),
            server_flag_value=value)


def _check_dispatch_vocabulary() -> None:
    """Every `when:` key is classified at load: a fact of the CARD
    (`DispatchCondition.CARD_KEYS`, each naming the `ServingDeployment`
    field it reads), of the DEPLOYMENT (`DEPLOYMENT_KEYS`), of the
    precision-resolved launch (`LAUNCH_KEYS`), or of the walk (a field of
    `GraphCondition`). A key in none of them is refused here
    rather than read by `holds_for` alone, because a card fact outside
    `CARD_KEYS` would leave `CardEnvironment` — which binds a card through
    those fields — calling two cards one environment while a framework
    dispatches them differently. Run at import: adding a key to `KEYS` without saying
    whose fact it is fails the load.

    `GraphCondition.PROGRAM_FIELDS` is checked here too, against that
    dataclass's own fields. It is a literal name list, and CLAUDE.md §1.4
    allows one only where something hard-rejects on it at load; this is
    that rejection.
    """
    graph_keys = {f.name for f in fields(GraphCondition)}
    unknown_program = sorted(set(GraphCondition.PROGRAM_FIELDS) - graph_keys)
    if unknown_program:
        raise ValueError(
            f"framework_bindings: GraphCondition.PROGRAM_FIELDS names "
            f"{unknown_program}, which are not fields of GraphCondition. "
            f"That list is what `kernel_dispatches` may ask of a walk with "
            f"no match (`_KERNEL_DISPATCH_WHEN`); a name that is not a "
            f"field answers nothing")
    card_keys = set(DispatchCondition.CARD_KEYS) | set(
        DispatchCondition.CARD_PEAK_KEYS)
    classified = (card_keys | DispatchCondition.DEPLOYMENT_KEYS
                  | DispatchCondition.LAUNCH_KEYS | graph_keys)
    unclassified = sorted(DispatchCondition.KEYS - classified)
    if unclassified:
        raise ValueError(
            f"framework_bindings: `when:` key(s) {unclassified} are in "
            f"DispatchCondition.KEYS and classified nowhere. Say whose fact "
            f"each is: CARD_KEYS (naming the gpu_specs.csv column it "
            f"reads, so CardEnvironment binds it), DEPLOYMENT_KEYS, "
            f"LAUNCH_KEYS, or a field of GraphCondition")
    stray = sorted(classified - DispatchCondition.KEYS)
    if stray:
        raise ValueError(
            f"framework_bindings: {stray} are classified as `when:` keys and "
            f"are not in DispatchCondition.KEYS")
    overlap = sorted((card_keys | DispatchCondition.DEPLOYMENT_KEYS
                      | DispatchCondition.LAUNCH_KEYS) & graph_keys)
    if overlap:
        raise ValueError(
            f"framework_bindings: {overlap} are classified as both a "
            f"deployment fact and a fact of the walk")
    own = {f.name for f in fields(DispatchCondition)}
    not_declared = sorted(
        (card_keys | DispatchCondition.DEPLOYMENT_KEYS
         | DispatchCondition.LAUNCH_KEYS) - own)
    if not_declared:
        raise ValueError(
            f"framework_bindings: {not_declared} are classified as keys "
            f"DispatchCondition answers and are not fields of it")


_check_dispatch_vocabulary()


def _card_walk_columns() -> FrozenSet[str]:
    """The `gpu_specs.csv` columns that change a WALK — what
    `CardEnvironment` binds, each derived from the declaration it already has rather than
    listed a second time:

    * the columns a framework's dispatch reads of a card:
      `DispatchCondition.CARD_KEYS`' values, the sheet columns
      `CardEnvironment` binds `cc` and `device_<d>` off;
    * the peak columns the sheet lists (`gpu_specs.PEAK_COLUMNS`), because
      a leaf whose dtype has no column is walked weight-only and a
      deployment-chosen dtype without one is refused (`NoPeakForDtype`).

    A card key naming no sheet column is refused here: it would be a card
    fact the sheet has no column to answer with.
    """
    columns = {f.name for f in fields(gpu_specs.GPUSpec)}
    read = set(DispatchCondition.CARD_KEYS.values())
    unknown = sorted(read - columns)
    if unknown:
        raise ValueError(
            f"framework_bindings: CARD_KEYS read {unknown}, which "
            f"gpu_specs.csv has no column of. A card fact a dispatch reads "
            f"comes off the sheet row (`CardEnvironment.of`): add the "
            f"column, or read the one the sheet already has")
    return frozenset(read | set(gpu_specs.PEAK_COLUMNS.values()))


def _check_card_fact_classification() -> None:
    """Every column of `gpu_specs.csv` is classified at load: a fact that
    changes a WALK (`_card_walk_columns`), a fact that changes a PRICE
    (`gpu_specs.PRICE_COLUMNS`), or one nothing walks or prices off
    (`gpu_specs.DESCRIPTIVE_COLUMNS`, each saying why). A column in none of
    the three is refused here.

    The same shape as `_check_dispatch_vocabulary` and for the same reason,
    one level out. That gate makes a `when:` key say whose fact it is so
    that `CardEnvironment` cannot call two cards one environment while a
    framework dispatches them differently. This one makes a sheet COLUMN
    say the same thing, because the split a walk is reused across is
    exactly walk-fact against price-fact: a column added to the sheet and
    read by a walk, with nobody having said it is a walk fact, leaves
    `CardEnvironment` too coarse and every reuse of a walk across the
    cards it calls alike silently wrong — which is how an RTX-4090 walk came to be published as
    six other cards' answer (the crossing `capacity.walks_on` now refuses by the walk's recorded decisions).

    A column may be both (a peak column is, by value and by presence).
    The third bucket may not overlap either — "descriptive" is a statement
    that nothing reads it, so it cannot also be read. A new
    CSV column with no `GPUSpec` field never gets this far: `_parse_row`
    refuses it where the sheet is read.
    """
    columns = {f.name for f in fields(gpu_specs.GPUSpec)}
    walk = _card_walk_columns()
    price = set(gpu_specs.PRICE_COLUMNS)
    descriptive = set(gpu_specs.DESCRIPTIVE_COLUMNS)
    stray = sorted((walk | price | descriptive) - columns)
    if stray:
        raise ValueError(
            f"framework_bindings: {stray} are classified as gpu_specs.csv "
            f"columns and are not fields of gpu_specs.GPUSpec")
    unclassified = sorted(columns - walk - price - descriptive)
    if unclassified:
        raise ValueError(
            f"gpu_specs.csv column(s) {unclassified} are classified "
            f"nowhere. Say what each changes: a WALK (give it a "
            f"`DispatchCondition.CARD_KEYS` entry, or a peak column the "
            f"sheet's naming law covers), a PRICE (`gpu_specs."
            f"PRICE_COLUMNS`, naming the accessor that reads it), or "
            f"nothing (`gpu_specs.DESCRIPTIVE_COLUMNS`, saying why). A "
            f"column a walk reads with nobody having said so leaves a card's "
            f"environment too coarse, and every walk reused across the cards "
            f"it calls alike is then one card's answer published as "
            f"another's")
    read_anyway = sorted(descriptive & (walk | price))
    if read_anyway:
        raise ValueError(
            f"gpu_specs.csv column(s) {read_anyway} are declared "
            f"descriptive-only in gpu_specs.DESCRIPTIVE_COLUMNS and are "
            f"also classified as a walk or a price fact; a column nothing "
            f"reads cannot also be read")


_check_card_fact_classification()


@dataclass(frozen=True)
class CardEnvironment(Mapping):
    """A card as the environment a serving build asks
    (`arch.eval.domain.Answers`): every fact a framework's dispatch or a
    launch's peak choice reads of it, as a variable of one closed
    vocabulary (`arch.eval.domain.CardVocabulary`), bound here off the
    sheet row —

    * `cc` — the CUDA compute capability as `10 * major + minor` (9.0 is
      90, 10.3 is 103), 0 where the card states none;
    * `device_<d>` — 1 for the card's `device` (`gpu_specs.csv`), 0 for
      every other device name;
    * `peak_<f>` — 1 where the sheet lists a peak column for MMA family `f`
      (`gpu_specs.peak_families`), else 0.

    Every sheet column a walk reads of a card is one of these
    (`_check_card_fact_classification`); the rest of the card is its price.
    A name outside the vocabulary is not a card variable (`KeyError`, so a
    domain's `restrict` leaves it to the point)."""

    cc: int
    device: Optional[str]
    peaks: FrozenSet[str]

    @classmethod
    def of(cls, gpu: Any) -> "CardEnvironment":
        """The environment of the card a sheet row describes; the unknown
        card (`UNKNOWN`) for none."""
        if gpu is None:
            return UNKNOWN_CARD
        capability_text = gpu.compute_capability or None
        major, minor = (capability(capability_text) if capability_text
                        else (0, 0))
        return cls(10 * major + minor,
                   gpu.device.lower() if gpu.device else None,
                   frozenset(peak_families(gpu)))

    @staticmethod
    def capability_of(bound: Tuple[int, int]) -> int:
        """A `(major, minor)` capability as the `cc` variable reads it."""
        return 10 * bound[0] + bound[1]

    @property
    def known(self) -> bool:
        """Whether a card was described at all."""
        return self != UNKNOWN_CARD

    def key(self) -> str:
        """The environment as one key part — stable, printable,
        collision-free: what a store of walks is partitioned by
        (`sol_data.ServingWalkKey.of_card`). Two cards of one key ask every
        build alike, so they read one bundle; cards of different keys may
        still share a walk's content where its recorded decisions answer
        alike (`sol_data.contentDigest`)."""
        return (f"cc={self.cc}-device={self.device or 'none'}-peaks="
                f"{'+'.join(sorted(self.peaks)) or 'none'}")

    def __getitem__(self, name: str) -> int:
        if name == CardVocabulary.CC:
            return self.cc
        if name.startswith(CardVocabulary.DEVICE):
            return int(name[len(CardVocabulary.DEVICE):] == self.device)
        if name.startswith(CardVocabulary.PEAK):
            return int(name[len(CardVocabulary.PEAK):] in self.peaks)
        raise KeyError(name)

    def __iter__(self):
        yield CardVocabulary.CC
        if self.device is not None:
            yield CardVocabulary.DEVICE + self.device
        yield from (CardVocabulary.PEAK + family
                    for family in sorted(self.peaks))

    def __len__(self) -> int:
        return sum(1 for _name in self)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and CardVocabulary.covers(name)


#: The card nobody described: no capability, no device, no peak column —
#: every card-gated condition fails on it.
UNKNOWN_CARD = CardEnvironment(0, None, frozenset())


@dataclass(frozen=True)
class SourceLocation:
    """One place in the framework's repository an anchor cites: a path from
    the repository root and, when it names lines, the first and last."""
    path: str
    first: Optional[int] = None
    last: Optional[int] = None

    def __str__(self) -> str:
        if self.first is None:
            return self.path
        return self.path + (f":{self.first}" if self.last == self.first
                            else f":{self.first}-{self.last}")


@dataclass(frozen=True)
class SourceAnchor:
    """Where a framework's source shows it runs a fused op as one launch: a
    sentence for a reader, in which every place it cites is written as
    `<path from the repository root>[:<line>[-<line>]]`. The places are
    parsed out once at load (`parse`), so a link to the audited commit is
    built from them (`AuditedAt.cite`) and never by guessing from the text."""
    text: str
    #: The sentence split at the places it cites, in order: plain text and
    #: `SourceLocation`s alternating.
    parts: Tuple[Any, ...] = ()

    #: A cited place: a repository path (at least one directory) with a
    #: source-file extension, optionally followed by `:<line>` or
    #: `:<first>-<last>`.
    _LOCATION = re.compile(
        r"(?P<path>[\w.-]+(?:/[\w.-]+)+\.(?:py|cu|cuh|cpp|cc|c|h|hpp))(?!\w)"
        r"(?::(?P<first>\d+)(?:-(?P<last>\d+))?)?")
    #: What reads as a citation but names no file: a bare `:<line>`, or a
    #: file name with no directory. The location is ambiguous without the
    #: path, so the loader refuses it rather than resolve it.
    _UNANCHORED = re.compile(
        r"(?<![\w./-]):\d+|(?<![\w./-])[\w-]+\.(?:py|cu|cuh|cpp|cc|c|h|hpp)(?!\w)")

    @classmethod
    def parse(cls, text: str, where: str) -> "SourceAnchor":
        parts: list = []
        at = 0
        for m in cls._LOCATION.finditer(text):
            parts.append(text[at:m.start()])
            first = None if m["first"] is None else int(m["first"])
            last = None if m["last"] is None else int(m["last"])
            if first is not None and last is not None and last < first:
                raise ValueError(f"{where}: `source_anchor` cites "
                                 f"{m.group(0)!r}, whose last line is before "
                                 f"its first.")
            parts.append(SourceLocation(
                m["path"], first, first if last is None else last))
            at = m.end()
        parts.append(text[at:])
        loose = [m.group(0) for p in parts if isinstance(p, str)
                 for m in cls._UNANCHORED.finditer(p)]
        if loose:
            raise ValueError(
                f"{where}: `source_anchor` cites {loose} without a path from "
                f"the repository root; write every place as "
                f"`<path>[:<line>[-<line>]]` so it links to the audited "
                f"commit.")
        if not any(isinstance(p, SourceLocation) for p in parts):
            raise ValueError(
                f"{where}: `source_anchor` {text!r} cites no place in the "
                f"framework's source; name at least one "
                f"`<path>[:<line>[-<line>]]`.")
        return cls(text=text, parts=tuple(p for p in parts if p != ""))

    @property
    def locations(self) -> Tuple[SourceLocation, ...]:
        return tuple(p for p in self.parts if isinstance(p, SourceLocation))

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class FusionImplementation:
    """One implementation entry for a fused op — where the framework's source
    shows it runs that span as one launch, and `when` it does (empty:
    whenever the pattern matches).

    `when:` is one condition, or a list of them: the entry holds where ANY
    of them holds. One condition's keys are conjunctive, and a framework
    can take one launch on two paths that no single conjunction states —
    vLLM's Kimi-K3 convolves the packed q|k|v row in one launch at decode
    only, its GLM-5.3 in both phases.

    The fused_op name is the key inside `FrameworkBinding.op_implementations`,
    not duplicated on the impl. A binding may hold several entries for one
    name; their conditions must be provably disjoint at load. They are still
    fusion-span declarations, not provider identities: the graph rewrite sees
    only the fused-op name, while `kernel_dispatches` separately declares the
    provider implementation a measured row carries.
    """
    source_anchor: Optional[SourceAnchor] = None
    #: The alternatives of `when:`, in file order; empty for an entry that
    #: states none.
    whens: Tuple[DispatchCondition, ...] = ()
    #: The widest boundary this framework's launch spans, when it spans more
    #: than one component instance of one block: `component` — any component
    #: under one block occurrence (`eval.fusion.BoundaryView`). Unset: the
    #: launch lives in one component instance, which is every plan that was
    #: written before a kernel crossed one. It is a fact about the framework's
    #: launch, like `source_anchor` and `when`, so it is stated here and not
    #: on the plan: DeepSeek-V4's post+pre is one launch across two
    #: components in vLLM, and sglang's GLM fuses only the in-layer one.
    crosses: Optional[str] = None

    KEYS = frozenset({"source_anchor", "when", "crosses"})

    @property
    def when(self) -> Optional[DispatchCondition]:
        """The entry's one condition (None: unconditioned). An entry with
        alternatives has no single condition, and asking for one is refused
        rather than answered with the first."""
        if len(self.whens) > 1:
            raise ValueError(
                "this entry's `when:` is a list of alternatives; read "
                "`whens`")
        return self.whens[0] if self.whens else None


@dataclass(frozen=True)
class FrameworkPlacement:
    """One framework-owned choice between placements the walk can express.

    This is deliberately not a collective algorithm or a comm-cost fact. It
    answers which side of a typed layout transition the framework owns; the
    layout walk still derives the resulting communication from `EdgeState`.
    DSA's index-K cache under DCP is the first case: the engine's chosen
    default is the sharded candidate-merge path.
    """

    key: str
    value: str
    source_anchor: SourceAnchor

    KEYS = frozenset({"key", "value", "source_anchor"})


@dataclass(frozen=True)
class KernelDispatch:
    """One serving framework's audited choice of a provider implementation.

    `impl_id` is not a base name: it is the complete identity a provider
    records for the audited cell, including a parameter suffix such as
    ``@compute=fp32`` or ``@_b16``. `library` is the provider provenance a
    corpus row carries in its ``framework`` column, not the serving framework.

    Batch 1 deliberately answers only facts available without a fusion match:
    deployment/card facts (including the served page and TP degree), model
    architecture, and phase. Match-bound graph conditions are rejected at load
    and belong to a later rewrite-side dispatch, not to a primitive row
    selector. A condition may scope an audited parameterised cell to its page;
    it must not derive the provider's suffix, whose one owner is
    ``Provider.impl_id``.
    """
    op: str
    library: str
    impl_id: str
    source_anchor: SourceAnchor
    whens: Tuple[DispatchCondition, ...] = ()

    KEYS = frozenset({"op", "library", "impl_id", "when", "source_anchor"})


@dataclass(frozen=True)
class DispatchDecision:
    """The closed result of asking a binding which implementation serves an op.

    ``undeclared`` and ``no_active`` are distinct audit facts, but both leave
    latest without a measurement and therefore map to ambiguous coverage.
    Neither is a request to measure a new corpus row.
    """
    state: str
    library: Optional[str] = None
    impl_id: Optional[str] = None
    reason: str = ""
    source_anchor: Optional[SourceAnchor] = None

    DECLARED = "declared"
    UNDECLARED = "undeclared"
    NO_ACTIVE = "no_active"
    AMBIGUOUS = "ambiguous"

    def as_dict(self) -> Dict[str, Any]:
        """Plain data for a serialized point-measurement input."""
        return {"state": self.state, "library": self.library,
                "impl_id": self.impl_id, "reason": self.reason}


@dataclass(frozen=True)
class AuditedAt:
    """The release a binding's facts were read at: the repository (GitHub
    `owner/name`), its tag and commit."""
    tag: str
    commit: str
    repo: str = ""

    @property
    def release(self) -> str:
        """The tag as a package version (`v0.30.0` → `0.30.0`)."""
        return self.tag[1:] if self.tag[:1] in ("v", "V") else self.tag

    def label(self, framework: str) -> str:
        return f"{framework} (audited at {self.tag})"

    def url(self, location: SourceLocation) -> str:
        """The permalink to `location` at the audited commit."""
        url = (f"https://github.com/{self.repo}/blob/{self.commit}/"
               f"{location.path}")
        if location.first is None:
            return url
        return url + (f"#L{location.first}" if location.last == location.first
                      else f"#L{location.first}-L{location.last}")

    def cite(self, anchor: SourceAnchor) -> Dict[str, Any]:
        """`anchor` as a reader sees it: its text, and the same text split
        into plain runs and places, each place with its permalink."""
        return {"text": anchor.text, "segments": [
            {"text": p} if isinstance(p, str)
            else {"text": str(p), "url": self.url(p)}
            for p in anchor.parts]}


@dataclass(frozen=True)
class PrecisionLaunch:
    """One framework-selected treatment of a quantised matmul.

    A scheme says what a checkpoint *allows* its activation operand to be;
    this declaration says what the deployed framework's launch actually does
    with both operands. Entries sharing a scheme/request are ordered. By
    default the launch needs every ``mma_dtypes`` family simultaneously;
    ``promotion_ladder`` is the audited exception on which a declared family
    may be software-promoted to another declared family. In particular
    ``mma_dtypes`` is a hardware-launch fact: software dequantisation can run
    an MXFP4 weight beside a block-FP8 activation on Hopper's FP8/WGMMA path,
    while DeepGEMM's Blackwell path feeds the FP4 MMA. Operand width alone
    cannot choose between them, and neither can a launch name.
    """
    schemes: Tuple[str, ...]
    #: Requested activation formats this entry answers; empty means any.
    requested_activation_formats: Tuple[str, ...]
    #: `None` (input as arrived), `"requested"`, or a named format override.
    activation_format: Optional[str]
    compute_dtype: Optional[str]
    mma_dtypes: Tuple[str, ...]
    #: Whether the audited source says the launch accepts a supported subset
    #: of ``mma_dtypes`` (typically by dequantising one operand in software).
    #: False means every listed family enters the instruction together.
    promotion_ladder: bool = False
    whens: Tuple[DispatchCondition, ...] = ()
    source_anchor: Optional[SourceAnchor] = None
    #: The YAML key, for a selector gap that must name the skipped candidate.
    name: str = ""
    #: The card keys of the alternatives a deployment satisfied, as one
    #: predicate (`DispatchCondition.card_predicate`): set by
    #: `FrameworkBinding.precision_launches_for`, asked by the resolver
    #: through the build's answerer (`ResolvedPrecision._launch_for`).
    card: Any = sp.true

    KEYS = frozenset({"schemes", "requested_activation_formats", "launch",
                      "when", "source_anchor"})


@dataclass(frozen=True)
class EdgeDtype:
    """The width the kernel this framework dispatches to REQUIRES a declared
    role's output at.

    The walk prices an edge at the width the checkpoint implies: a BF16 gate
    weight times a BF16 activation writes a BF16 edge. Where the kernel that
    reads that output exists only at a wider one, the framework builds the
    producer to write it, and the wider width is part of what the kernel IS —
    vLLM builds DeepSeek-V4's router `GateLinear(out_dtype=torch.float32)`
    because `can_use_dsv4_topk` requires fp32 logits and `fused_topk_bias`
    falls through to another kernel without them. Without this declaration
    the walk bills a BF16 edge, the cell says `bf16`, and the measurement
    stored under that name is of the fallback kernel, not the one named.

    A REQUIREMENT, not a habit. A framework that merely happens to write a
    role's output wider while the kernel downstream accepts either width
    declares nothing here: we model the better form rather than mirror a
    framework's inefficiency, and the role keeps the width the cell builds.
    That is why the anchor cites two places — where the framework writes the
    width, and where the kernel requires it. One of them alone is not this
    fact.

    This is NOT `traffic.weight_promotion`'s subject. That one covers a
    resident weight held WIDER than its edge, which promotes the dtype the
    matmul COMPUTES in; here the weight and the operand agree and only the
    OUTPUT is wider, so the peak column stays the operand's. It is also not
    a fusion plan's `output_dtype`: a plan's width applies where that plan
    fired, which would put one tensor at two widths depending on whether a
    launch matched. A role's output has one width under a deployment,
    whatever fuses around it.

    Selection is by DECLARED ROLE (`roles.yaml`) plus the facts a binding's
    `when:` already asks — the framework's own dispatch key (the model
    class), its card, its flags. Never a tensor-name pattern and never a
    model id. A role no entry names carries no such requirement and keeps
    the width the checkpoint implies.
    """
    #: The registered roles whose output this entry states the width of.
    roles: Tuple[str, ...]
    #: The canonical dtype the dispatched kernel requires that output at.
    dtype: str
    whens: Tuple[DispatchCondition, ...] = ()
    source_anchor: Optional[SourceAnchor] = None

    KEYS = frozenset({"roles", "dtype", "when", "source_anchor"})


class FrameworkNotOnDevice(ValueError):
    """A request named a framework on a card whose device the framework
    does not run on (`FrameworkBinding.devices`) — vLLM on an Ascend NPU,
    vLLM-Ascend on an NVIDIA GPU. Refused rather than answered: the rows
    would price the other platform's kernels. A ValueError, so the API
    answers it 400 with this message."""

    def __init__(self, framework: str, devices: Tuple[str, ...],
                 device: str):
        self.framework, self.devices, self.device = framework, devices, device
        super().__init__(
            f"{framework} runs on {', '.join(devices)}, not on a {device} "
            f"card: pick a framework whose binding lists `{device}` in its "
            f"`devices`, or a card it runs on.")


@dataclass(frozen=True)
class FrameworkBinding:
    """One framework's binding — a frozen, ordered list of fused_op entries
    saying where and when the framework runs each span.

    Stored as a tuple of pairs (not a dict) so the dataclass remains hashable
    / frozen-friendly. An op name can repeat for mutually exclusive
    implementations. Use `implementations_for` to read them all; legacy
    `.get` is only for the one-entry case.

    `deployment` is what the conditional entries are answered against. The
    registry holds every binding undeployed — no flag set, dtype and device
    unknown — and a caller that knows its deployment asks `deployed(...)`.
    """
    framework: str
    audited_at: AuditedAt
    op_implementations: Tuple[Tuple[str, FusionImplementation], ...] = field(
        default_factory=tuple,
    )
    deployment: ServingDeployment = field(default_factory=ServingDeployment)
    #: The paged-KV block size this framework runs by default — the page a
    #: cache manager allocates in, which is a DEPLOYMENT choice and not a
    #: property of the model. A paged attention kernel's time depends on it
    #: (how many pages a query gathers, and how coalesced each gather is),
    #: so it is part of what a measurement measured and part of its key.
    #:
    #: The framework declares it because the framework owns the manager,
    #: and `None` is a DECLARATION too: sglang resolves the page per
    #: attention backend rather than fixing one
    #: (`arg_groups/fields/schedule.py` `page_size … = None`, "resolvable"),
    #: so it has no default to state and a request must say. There is no
    #: code-level number behind either answer. The page is an axis of
    #: every paged kernel's cell (`op_signatures.PAGE_AXIS`), so under a
    #: page nobody declared those kernels have no cell at all, rather than
    #: one keyed on a guessed 16 or the unpaged one.
    #:
    #: Which values a backend can actually serve is the backend's own
    #: constraint (`kernel_bench.providers.attention`, mirrored from each
    #: vLLM backend's `get_supported_kernel_block_sizes()`) and is declined
    #: at the provider.
    kv_block_size: Optional[int] = None

    def __hash__(self) -> int:
        """Computed once per object, not per key: hashing the
        implementation list is measured at ~130 µs, and a cache that keys
        on the binding (the measure template's deployment key) asks for it
        once per row-point — 63,836 times on one probe job. Equality stays
        the dataclass's structural one; only the repeat work is cached.
        Bypassing frozenness for a derived value nothing reads."""
        cached = self.__dict__.get("_hash_once")
        if cached is None:
            cached = self.__dict__["_hash_once"] = hash(tuple(
                getattr(self, field.name)
                for field in fields(self)))
        return cached
    #: Where this framework reads the chunk length it hands
    #: `mamba_chunk_scan_combined(chunk_size=...)` for a Mamba-2 mixer: the
    #: checkpoint-config fields it consults, in order, the first one present
    #: winning (vLLM `ModelConfig.get_mamba_chunk_size`, sglang's config
    #: classes: `mamba_chunk_size`, then `chunk_size`). The kernel takes the
    #: chunk as an argument, so it is a serving choice rather than a graph
    #: fact: it is not a `dims.yaml` symbol, the spec loader refuses a model
    #: that binds it, and no component's cost reads it. eval reads the value
    #: off the config at these fields (`Program.scan_chunk_size`), and it
    #: keys the `mamba2_scan` cell (`OpSignature.structural_axes`) through
    #: `RowIdentity`. Empty only on a binding built in code without one; a
    #: file must declare it.
    ssm_chunk_size_from: Tuple[str, ...] = ()
    #: The checkpoint-config fields this framework reads the Sinkhorn round
    #: count it hands its hyper-connection pre-mix kernel from, first present
    #: wins. Like the scan chunk above it is a kernel ARGUMENT rather than a
    #: graph fact — no `dims.yaml` symbol binds it — and it keys the
    #: `mhc_pre` cell (`OpSignature.structural_axes`), because the launch
    #: alternates a row and a column normalisation that many times.
    #: OPTIONAL, unlike the scan chunk: a framework that runs no such kernel
    #: states nothing, and then no cell of its is keyed on the count.
    hc_sinkhorn_iters_from: Tuple[str, ...] = ()
    #: Launches this framework selects for a quantised matmul, in file order.
    precision_launches: Tuple[PrecisionLaunch, ...] = ()
    #: Roles whose output the kernel this framework dispatches to requires
    #: at a width the checkpoint does not imply (`EdgeDtype`), in file order.
    #: A walk asks for its own (`edge_dtypes_for`); a role named by none
    #: carries no requirement and keeps its stored width.
    edge_dtypes: Tuple[EdgeDtype, ...] = ()
    #: Audited provider implementations this framework dispatches to, in file
    #: order. Conditions here select AFTER precision/key derivation; they never
    #: restate weight dtype, quant scheme, activation format, or MMA dtype.
    kernel_dispatches: Tuple[KernelDispatch, ...] = ()
    #: Framework-owned layout placements, in file order. Unlike a kernel
    #: dispatch, these are answered BEFORE the walk: they choose a placement
    # the graph can express, and the walk derives any communication from it.
    placements: Tuple[FrameworkPlacement, ...] = ()
    #: The devices this framework runs on at all (`gpu_specs.csv`
    #: `device`): `cuda` for vLLM, sglang and DeepInfer, `npu` for
    #: vLLM-Ascend. It is the framework's fact, so the framework's file
    #: declares it, once, and a deployment on any other device is refused
    #: where a binding meets a card (`deployed`). Without it a request for
    #: a framework on a device it does not run on was answered: every entry
    #: whose `when:` leaves the device unstated fired there, and the rows
    #: priced a CUDA kernel set on a card that cannot launch one. A per-entry
    #: `when: device` still narrows one kernel inside these devices; it may
    #: not name a device outside them (checked at load). Empty only on a
    #: binding built in code without one; a file must declare it.
    devices: Tuple[str, ...] = ()

    #: The class this framework SERVES a checkpoint's declared architecture
    #: with, where the two differ: `{<declared class>: <serving class>}`.
    #: sglang's V4.1 config normalizer rewrites `architectures` to
    #: `DeepseekV4ForCausalLM`, so every dispatch of sglang's that reads the
    #: model class reads THAT name for a V4.1 checkpoint. Declared once here
    #: and read once, where a condition's `architectures` /
    #: `excluded_architectures` are parsed (`DispatchCondition.parse`), so an
    #: entry names the class the framework dispatches on and the checkpoint
    #: classes resolving to it belong to that entry by construction —
    #: rather than each entry remembering to list both names.
    architecture_served_as: Tuple[Tuple[str, str], ...] = ()

    #: The fields of a binding file.
    KEYS = frozenset({"framework", "audited_at", "devices",
                      "op_implementations",
                      "kv_block_size", "ssm_chunk_size",
                      "hc_sinkhorn_iters",
                      "precision_launches", "edge_dtypes",
                      "kernel_dispatches", "placements",
                      "architecture_served_as"})

    def placement(self, key: str) -> Optional[FrameworkPlacement]:
        """The framework's one declaration for `key`, if it has one."""
        found = [entry for entry in self.placements if entry.key == key]
        if len(found) > 1:
            raise ValueError(
                f"{self.framework} declares {len(found)} {key!r} placements; "
                "one framework owns one placement")
        return found[0] if found else None

    def parallel_with_placements(self, parallel: ParallelConfig
                                 ) -> ParallelConfig:
        """`parallel` with this framework's declared placements applied.

        The caller applies this before walking; the binding never reaches into
        the walk or prices a collective itself.
        """
        out = parallel
        for entry in self.placements:
            key = _PlacementKey(entry.key)
            enum_type = _placement_field(key)
            try:
                value = enum_type(entry.value)
            except ValueError as e:
                raise ValueError(
                    f"{self.framework} declares unsupported "
                    f"{entry.key} placement {entry.value!r}") from e
            out = replace(out, **{key.value: value})
        return out

    def edge_dtypes_for(self, program: Any, analysis: Any, answers: Any
                        ) -> Tuple[Tuple[Tuple[str, ...], str], ...]:
        """`(roles, dtype)` pairs the kernels this deployed framework
        dispatches to on the walk `analysis` of `program` require — the
        output widths they demand, as PLAIN DATA.

        Each `when:` is answered by the matchers every other binding fact
        uses: the deployment's (`DispatchCondition.holds_for`), the walk's
        (`GraphCondition.admits_program`, the framework's own dispatch key),
        and — for the alternatives both hold for — the card's, as one
        decision through the build's answerer (`answers`, `arch.eval.
        domain.Answers`; an unknown card claims nothing). Those are also the
        whole of what a `when:` here may ask (`_EDGE_DTYPE_WHEN`), so a
        declared condition is an answered condition. What crosses into
        `arch/eval` is role names and a dtype name, because the walk holds
        no framework binding (`eval` may not import `inference`).
        """
        out = []
        extra_archs = frozenset(self.deployment.serve_as_architectures)
        for entry in self.edge_dtypes:
            if not entry.whens:
                out.append((entry.roles, entry.dtype))
                continue
            held = [when for when in entry.whens
                    if when.holds_for(self.deployment)
                    and when.graph.admits_program(
                        program, analysis, extra_architectures=extra_archs)]
            if held and answers.decide(
                    sp.Or(*(when.card_predicate() for when in held))):
                out.append((entry.roles, entry.dtype))
        return tuple(out)

    def implementations_for(self, fused_op: str
                            ) -> Tuple[FusionImplementation, ...]:
        """Every implementation entry for `fused_op`, in binding order."""
        return tuple(impl for op_name, impl in self.op_implementations
                     if op_name == fused_op)

    def get(self, fused_op: str) -> Optional[FusionImplementation]:
        """The sole implementation entry for `fused_op`, if there is one.

        This is the legacy one-implementation accessor. Asking an op with
        multiple entries for “the” entry is ambiguous, so it refuses rather
        than returning file order as a hidden priority.
        """
        impls = self.implementations_for(fused_op)
        if len(impls) > 1:
            raise ValueError(
                f"{fused_op!r} has {len(impls)} implementation entries; read "
                "`implementations_for(fused_op)`")
        return impls[0] if impls else None

    def precision_launches_for(self) -> Tuple[PrecisionLaunch, ...]:
        """The precision launches this deployed framework may take, each
        with the card keys of its alternatives the deployment satisfies
        (`PrecisionLaunch.card`), which the resolver asks the card through
        the build's answerer in candidate order.

        An entry with alternative `when:` conditions is a candidate when any
        one's deployment keys hold, exactly as a fused-op implementation is.
        An unknown deployment fact makes a condition false.
        """
        out = []
        for launch in self.precision_launches:
            if not launch.whens:
                out.append(launch)
                continue
            held = [when for when in launch.whens
                    if when.holds_for(self.deployment)]
            if held:
                out.append(replace(launch, card=sp.Or(
                    *(when.card_predicate() for when in held))))
        return tuple(out)

    def unavailable_precision_launches_for(self) -> Tuple[PrecisionLaunch, ...]:
        """Launch candidates this deployment did not satisfy, in file order.

        They remain audit facts, not selectable entries: `ResolvedPrecision`
        records one as a selector gap when its scheme/request matches but a
        required deployment fact (for example an explicit MoE backend) is
        absent.
        """
        return tuple(launch for launch in self.precision_launches
                     if launch.whens and not any(
                         when.holds_for(self.deployment)
                         for when in launch.whens))


    def dispatch_for(self, op: str, program: Any = None,
                     analysis: Any = None,
                     resolved_launch: Optional[ResolvedLaunch] = None, *,
                     answers: Any) -> DispatchDecision:
        """Which provider implementation this deployed binding dispatches `op`
        to on the walk described by `program` / `analysis`.

        Exactly one active declaration is a declaration; no entry, no active
        entry, and multiple active entries are explicit non-selections. There
        is no order, recency, speed, corpus row, or base-name fallback.
        `resolved_launch` is the row's precision-resolved identity from
        `point_keys`; a condition that asks a launch fact without one is
        no-active, not a guess from the checkpoint or request dtype.

        The card half of each entry is asked through `answers`
        (`arch.eval.domain.Answers`, over the card the rows are keyed on):
        one decision per entry, the card keys of the alternatives whose
        deployment and graph halves hold, recorded — what a stored table of
        providers says it read of the card. There is no other road from a
        dispatch to a card.
        """
        entries = tuple(entry for entry in self.kernel_dispatches
                        if entry.op == op)
        if not entries:
            return DispatchDecision(
                DispatchDecision.UNDECLARED, reason="undeclared_kernel_dispatch")
        extra_archs = frozenset(self.deployment.serve_as_architectures)
        def held(when: DispatchCondition) -> bool:
            return (when.holds_for(self.deployment, resolved_launch)
                    and ((program is None and not when.graph.asks_program())
                         or (program is not None
                             and when.graph.admits_program(
                                 program, analysis,
                                 extra_architectures=extra_archs))))

        def on_card(whens: Sequence[DispatchCondition]) -> bool:
            return answers.decide(
                sp.Or(*(when.card_predicate() for when in whens)))

        active = tuple(
            entry for entry in entries
            if not entry.whens or (
                (whens := [when for when in entry.whens if held(when)])
                and on_card(whens)))
        if not active:
            return DispatchDecision(
                DispatchDecision.NO_ACTIVE, reason="no_active_kernel_dispatch")
        if len(active) > 1:
            return DispatchDecision(
                DispatchDecision.AMBIGUOUS, reason="ambiguous_kernel_dispatch")
        entry = active[0]
        return DispatchDecision(
            DispatchDecision.DECLARED, library=entry.library,
            impl_id=entry.impl_id, source_anchor=entry.source_anchor)

    def fused_ops(self) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(
            op_name for op_name, _impl in self.op_implementations))

    def server_flag_names(self) -> FrozenSet[str]:
        """The server flags this binding's conditions read
        (`DispatchCondition.server_flag`)."""
        return frozenset(when.server_flag[0]
                         for _op, impl in self.op_implementations
                         for when in impl.whens
                         if when.server_flag is not None) | frozenset(
                             when.server_flag[0]
                             for dispatch in self.kernel_dispatches
                             for when in dispatch.whens
                             if when.server_flag is not None) | frozenset(
                                 when.server_flag[0]
                                 for launch in self.precision_launches
                                 for when in launch.whens
                                 if when.server_flag is not None)

    def check_card(self, card: Any) -> None:
        """Refuse a card whose device this framework does not run on.

        `card` is the caller's card environment (`CardEnvironment`, or a
        sheet row with the same `device` field). An unknown card states no
        device and is not refused here; its conditions still say what they
        ask of a card."""
        device = getattr(card, "device", None)
        if self.devices and device is not None and device not in self.devices:
            raise FrameworkNotOnDevice(self.framework, self.devices, device)

    def deployed(self, deployment: ServingDeployment, *,
                 card: Any = None) -> "FrameworkBinding":
        """This binding, answering its conditions against `deployment`.

        `card` is optional because deployment facts and card facts are
        separate callers in this architecture; a caller that knows the card
        passes it and gets the loud off-platform refusal
        (`FrameworkNotOnDevice`) here. A server flag no condition of it
        reads is refused: the
        framework has no such switch here, and a flag nothing reads would be
        a deployment that differs from another in name only."""
        if card is not None:
            self.check_card(card)
        known = self.server_flag_names()
        unknown = sorted({name for name, _value in deployment.server_flags}
                         - known)
        if unknown:
            raise ValueError(
                f"{self.framework} reads no server flag {unknown}; the flags "
                f"its kernels depend on are {sorted(known)}")
        return replace(self, deployment=deployment)

    def dispatched(self) -> Tuple[
            Tuple[str, Optional[GraphCondition], Optional[str], Any], ...]:
        """The fused ops this deployment can run, in the binding's order,
        each with the part of its condition the graph answers, the boundary
        its launch spans (`FusionImplementation.crosses`) and the part a
        card answers (`DispatchCondition.card_predicate`), which the rewrite
        decides per match through the build's answerer. An entry with
        alternatives is dispatched once per alternative the deployment
        satisfies; the rewrite applies them in turn, and a node one of them
        absorbed is not matched again."""
        out = []
        for op_name, impl in self.op_implementations:
            if not impl.whens:
                out.append((op_name, None, impl.crosses, sp.true))
            # The platform scope loader stamps a card-only condition on an
            # entry whose author wrote no `when:`. That condition still has
            # no graph half, so the reader's old distinction survives: an
            # entry that asks the graph nothing reports `None`, not an
            # all-empty `GraphCondition`.
            for when in impl.whens:
                if not when.holds_for(self.deployment):
                    continue
                graph = (when.graph if when.graph != GraphCondition()
                         else None)
                out.append((op_name, graph, impl.crosses,
                            when.card_predicate()))
        return tuple(out)


def _parse_whens(raw: Any, where: str) -> Tuple[DispatchCondition, ...]:
    """`when:` as its alternatives: absent, one mapping, or a list of two or
    more mappings (a one-item list is one condition, written as such)."""
    if raw is None:
        return ()
    if isinstance(raw, list):
        if len(raw) < 2:
            raise ValueError(
                f"{where}: a `when:` list states alternatives — two or more; "
                f"one condition is written as a mapping")
        return tuple(DispatchCondition.parse(item, f"{where}: when[{i}]")
                     for i, item in enumerate(raw))
    return (DispatchCondition.parse(raw, where),)


def _domains_overlap(left: Tuple[Any, ...], right: Tuple[Any, ...]) -> bool:
    """Whether two closed `when` domains can name the same fact.

    An empty domain asks nothing and therefore overlaps every value. Matching
    is case-insensitive only for name domains; integer domains compare as
    integers.
    """
    if not left or not right:
        return True
    return bool({str(value).lower() for value in left}
                & {str(value).lower() for value in right})


def _capabilities_overlap(left: DispatchCondition,
                          right: DispatchCondition) -> bool:
    """Whether the two inclusive-lower/open-upper capability windows intersect."""
    lower = [capability for capability in (
        left.min_compute_capability, right.min_compute_capability)
        if capability is not None]
    upper = [capability for capability in (
        left.below_compute_capability,
        right.below_compute_capability) if capability is not None]
    return (not lower or not upper or max(lower) < min(upper))


def _architectures_overlap(left: DispatchCondition,
                           right: DispatchCondition) -> bool:
    """Whether one model can satisfy both architecture clauses.

    `excluded_architectures` is a negative domain: two exclusions always have
    an outside model in common, while a positive domain is disjoint only when
    every one of its names is excluded.
    """
    left_positive = set(left.graph.architectures)
    right_positive = set(right.graph.architectures)
    left_excluded = set(left.graph.excluded_architectures)
    right_excluded = set(right.graph.excluded_architectures)
    if left_positive and right_positive:
        return bool((left_positive - left_excluded)
                    & (right_positive - right_excluded))
    if left_positive:
        return bool(left_positive - left_excluded - right_excluded)
    if right_positive:
        return bool(right_positive - right_excluded - left_excluded)
    return True


def _conditions_can_overlap(left: DispatchCondition,
                            right: DispatchCondition) -> bool:
    """A conservative proof over every condition key.

    This is not a graph matcher. It answers only whether a single deployment
    and a single match could satisfy both conjunctions. Facts on different
    keys constrain different questions and therefore overlap; two values on
    one key are disjoint only when the closed vocabulary lets us prove no
    value satisfies both.
    """
    if left.server_flag is not None and right.server_flag is not None:
        if left.server_flag[0] != right.server_flag[0]:
            return True
        if left.server_flag_value != right.server_flag_value:
            return False
    for left_value, right_value in (
            (left.activation_dtype, right.activation_dtype),
            (left.kv_block_size, right.kv_block_size),
            (left.tensor_parallel, right.tensor_parallel),
            (left.expert_parallel, right.expert_parallel),
            (left.device, right.device),
            (left.graph.phase, right.graph.phase),
            (left.graph.head_dim, right.graph.head_dim)):
        if not _domains_overlap(left_value, right_value):
            return False
    if not _capabilities_overlap(left, right):
        return False
    if not _architectures_overlap(left, right):
        return False
    if (left.graph.rotation_covers_head is not None
            and right.graph.rotation_covers_head is not None
            and left.graph.rotation_covers_head
            != right.graph.rotation_covers_head):
        return False
    if (left.graph.readers_eat is not None
            and right.graph.readers_eat is not None
            and left.graph.readers_eat != right.graph.readers_eat):
        return False
    if (left.graph.routed is not None and right.graph.routed is not None
            and left.graph.routed != right.graph.routed):
        return False
    if (left.unquantized_bf16_launch is not None
            and right.unquantized_bf16_launch is not None
            and left.unquantized_bf16_launch
            != right.unquantized_bf16_launch):
        return False
    left_roles = dict(left.graph.roles)
    for node, allowed in right.graph.roles:
        if node in left_roles and not _domains_overlap(
                left_roles[node], allowed):
            return False
    left_dims = dict(left.graph.dims)
    for name, values in right.graph.dims:
        if name in left_dims and not _domains_overlap(left_dims[name], values):
            return False
    if left.graph.world_local is not None and right.graph.world_local is not None:
        left_world, left_dim, left_local = left.graph.world_local
        right_world, right_dim, right_local = right.graph.world_local
        if (left_world == right_world and left_dim == right_dim
                and left_local and right_local
                and not _domains_overlap(left_local, right_local)):
            return False
    return True


def _reject_overlapping_implementations(fname: str,
                                        impls: Tuple[Tuple[
                                            str, FusionImplementation], ...]
                                        ) -> None:
    """Refuse two entries for one fused op whose conditions can both hold.

    Alternatives inside one entry are ORs and may overlap. Entries are
    alternatives at a higher level: without a proof of disjointness, rewrite
    order would silently decide which span wins. Unknown graph facts are
    treated as possibly shared (conservative), never as disjoint.
    """
    by_op: Dict[str, list] = {}
    for index, (op, impl) in enumerate(impls):
        by_op.setdefault(op, []).append((index, impl))
    for op, entries in by_op.items():
        for at, (left_index, left) in enumerate(entries):
            for right_index, right in entries[at + 1:]:
                if any(_conditions_can_overlap(left_when, right_when)
                       for left_when in (left.whens or (DispatchCondition(),))
                       for right_when in (right.whens or (DispatchCondition(),))):
                    raise ValueError(
                        f"framework_bindings/{fname}: op_implementations"
                        f"[{op!r}] entries {left_index} and {right_index} can "
                        "be active together; state provably disjoint `when` "
                        "conditions (or one entry with `when:` alternatives).")


#: What a `kernel_dispatches.when:` may ask: the card's, the deployment's and
#: the precision-resolved launch's keys, and the facts the whole walk answers
#: (`GraphCondition.PROGRAM_FIELDS`) — derived from those declarations, not
#: listed again. Everything else is a fusion-match fact, not something a
#: primitive row selector can answer.
_KERNEL_DISPATCH_WHEN = (frozenset(DispatchCondition.CARD_KEYS)
                         | DispatchCondition.CARD_PEAK_KEYS
                         | DispatchCondition.DEPLOYMENT_KEYS
                         | DispatchCondition.LAUNCH_KEYS
                         | frozenset(GraphCondition.PROGRAM_FIELDS))


def _placements(raw: Any, fname: str) -> Tuple[FrameworkPlacement, ...]:
    """Load a binding's framework-owned layout placements.

    A placement is a list, not a mapping, so one key can later carry more than
    one audited alternative if the engine needs it. Today each key has exactly
    one declaration.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            f"framework_bindings/{fname}: `placements` is a non-empty list "
            f"of `{{key, value, source_anchor}}`; got "
            f"{raw!r}")
    out: list = []
    seen: set = set()
    for index, entry in enumerate(raw):
        where = f"framework_bindings/{fname}: placements[{index}]"
        if (not isinstance(entry, dict)
                or not {"key", "value", "source_anchor"} <= set(entry)
                or set(entry) - FrameworkPlacement.KEYS):
            raise ValueError(
                f"{where}: a placement is `key`, `value`, and "
                "`source_anchor`; got {entry!r}")
        key = entry.get("key")
        if not isinstance(key, str):
            raise ValueError(
                f"{where}: `key` is a non-empty string; got {key!r}")
        try:
            placement_key = _PlacementKey(key)
        except ValueError as e:
            raise ValueError(
                f"{where}: unknown placement key; the walk answers "
                f"{[member.value for member in _PlacementKey]}") from e
        value = entry.get("value")
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"{where}: `value` is a non-empty string; got {value!r}")
        enum_type = _placement_field(placement_key)
        try:
            enum_type(value)
        except ValueError as e:
            raise ValueError(
                f"{where}: unknown {key!r} placement {value!r}; known "
                f"values are "
                f"{[item.value for item in enum_type]}") from e
        if key in seen:
            raise ValueError(
                f"{where}: duplicate placement key {key!r}; one framework "
                "owns one placement")
        seen.add(key)
        out.append(FrameworkPlacement(
            key=key,
            value=value,
            source_anchor=SourceAnchor.parse(
                entry["source_anchor"], where),
        ))
    return tuple(out)


def _kernel_dispatches(raw: Any, fname: str,
                        known_fused_ops: set) -> Tuple[KernelDispatch, ...]:
    """Load a binding's audited provider dispatches, checked at load time."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(
            f"framework_bindings/{fname}: `kernel_dispatches` is an ordered "
            f"list, got {type(raw).__name__}.")
    known_ops = set(op_bindings()) | known_fused_ops
    out: list = []
    seen: set = set()
    for i, item in enumerate(raw):
        where = f"framework_bindings/{fname}: kernel_dispatches[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where} is a mapping.")
        unknown = sorted(set(item) - KernelDispatch.KEYS)
        if unknown:
            raise ValueError(
                f"{where} has unknown fields {unknown}; an entry is "
                f"{sorted(KernelDispatch.KEYS)}.")
        op = item.get("op")
        library = item.get("library")
        impl_id = item.get("impl_id")
        if not isinstance(op, str) or not op:
            raise ValueError(f"{where} names the engine op in `op`.")
        if op not in known_ops:
            raise ValueError(
                f"{where}: op {op!r} has neither an OpSignature "
                f"(`op_bindings()`) nor a fused-op span.")
        if not isinstance(library, str) or not library:
            raise ValueError(
                f"{where}: `library` names the PROVIDER library whose row is "
                "selected; the serving framework is already this file.")
        if not isinstance(impl_id, str) or not impl_id:
            raise ValueError(
                f"{where}: `impl_id` is the provider's complete resolved "
                "implementation id (including any `@...` suffix).")
        if "when" not in item:
            raise ValueError(
                f"{where}: state the audited `when`; dispatch has no implicit "
                "condition.")
        raw_whens = (item["when"] if isinstance(item["when"], list)
                     else [item["when"]])
        for raw_when in raw_whens:
            if not isinstance(raw_when, dict):
                break
            match_only = sorted(set(raw_when) - _KERNEL_DISPATCH_WHEN)
            if match_only:
                raise ValueError(
                    f"{where}: kernel dispatches answer only deployment, "
                    f"architecture, and phase facts; {match_only} need a "
                    "fusion match (or belong to precision_launches).")
        whens = _parse_whens(item.get("when"), where)
        for when in whens:
            if set(when.as_dict()) - _KERNEL_DISPATCH_WHEN:
                # `as_dict` omits empty fields, so anything left here is a
                # match-bound graph key rather than a row/deployment fact.
                forbidden = sorted(set(when.as_dict()) - _KERNEL_DISPATCH_WHEN)
                raise ValueError(
                    f"{where}: kernel dispatches answer only deployment, "
                    f"architecture, and phase facts; {forbidden} need a fusion "
                    "match (or belong to precision_launches).")
        anchor_raw = item.get("source_anchor")
        if not isinstance(anchor_raw, str) or not anchor_raw:
            raise ValueError(
                f"{where}: needs the audited `source_anchor` that shows THIS "
                "implementation being dispatched.")
        entry = KernelDispatch(
            op=op, library=library, impl_id=impl_id,
            source_anchor=SourceAnchor.parse(anchor_raw, where), whens=whens)
        identity = (entry.op, entry.library, entry.impl_id, entry.whens)
        if identity in seen:
            raise ValueError(f"{where} repeats an earlier dispatch exactly.")
        seen.add(identity)
        out.append(entry)
    return tuple(out)


def _serving_classes(listed: Tuple[str, ...],
                     served_as: Mapping[str, str]) -> Tuple[str, ...]:
    """`listed` — the classes the FRAMEWORK dispatches on — as the
    CHECKPOINT classes that reach them: each listed name, plus every
    declared class the framework resolves to it (`architecture_served_as`).

    A condition is written in the framework's vocabulary and asked against
    the checkpoint's (`Program.architectures`), and this is the one place
    the two meet."""
    resolved = tuple(declared for declared, serving in served_as.items()
                     if serving in listed and declared not in listed)
    return listed + resolved


def _rewritten(value: Any, rewrite: Any) -> Any:
    """`value` with `rewrite` applied to every node inside it, children
    first — one recursion for the passes a parsed binding takes over its
    own conditions (`_resolved_architectures`, `_on_audited_devices`).

    One pass over the whole parsed binding, rather than a map each parser
    is handed: a binding holds conditions in four places today
    (`op_implementations`, `precision_launches`, `edge_dtypes`,
    `kernel_dispatches`) and a fifth would be a fifth place to remember. The first spelling of this did hand each parser the
    map, and `edge_dtypes` was the one that did not pass it on — the
    DeepSeek-V4 router's fp32-logit requirement silently stopped reaching a
    V4.1 checkpoint. So the recursion walks this module's own structures
    (dataclasses and named tuples defined here) and the plain containers
    between them, and nothing outside them: a new field holding conditions
    is covered the day it is added.
    """
    if isinstance(value, (list, tuple)):
        parts = [_rewritten(item, rewrite) for item in value]
        fields_of = getattr(type(value), "_fields", None)
        if fields_of is not None:                      # a named tuple
            return rewrite(type(value)(*parts))
        return rewrite(type(value)(parts))
    if (is_dataclass(value) and not isinstance(value, type)
            and type(value).__module__ == __name__):
        value = replace(value, **{
            f.name: _rewritten(getattr(value, f.name), rewrite)
            for f in dataclass_fields(value) if f.init})
    return rewrite(value)


def _resolved_architectures(value: Any, served_as: Mapping[str, str]) -> Any:
    """`value` with EVERY `GraphCondition` in it read through `served_as`
    (`_rewritten`)."""
    def rewrite(node: Any) -> Any:
        if isinstance(node, GraphCondition):
            return replace(
                node,
                architectures=_serving_classes(node.architectures, served_as),
                excluded_architectures=_serving_classes(
                    node.excluded_architectures, served_as))
        return node
    return _rewritten(value, rewrite)


def _holds_whens(node: Any) -> bool:
    """Whether `node` is one of this module's entries whose `when:`
    alternatives are its own field (`FusionImplementation`, `EdgeDtype`,
    `PrecisionLaunch`, `KernelDispatch`) — asked of the parsed structure
    rather than listed, so a fifth such entry is covered the day it is
    added."""
    return (is_dataclass(node) and not isinstance(node, type)
            and type(node).__module__ == __name__
            and any(f.name == "whens" for f in dataclass_fields(node)))


def _on_audited_devices(value: Any, devices: Tuple[str, ...],
                        fname: str) -> Any:
    """`value` with every `when:` in it scoped to the PLATFORMS this binding
    was audited on (`FrameworkBinding.devices`, the file's `devices:`).

    A binding file describes one framework's kernels at one release, and
    those kernels exist on the platform that release dispatches on. The
    file says so once and the scope reaches every entry here, including the
    entries that state no `when:` at all.

    The scope is carried as the platforms the file was NOT audited on
    (`DispatchCondition.refused_devices`), so it refuses a card that SAYS it
    is one of them and leaves the undescribed GPU where it was. An entry
    may still narrow WITHIN the file's platforms; naming a platform the file
    was not audited on is a load error, because nobody read that source.
    """
    refused = tuple(sorted(gpu_specs.sheet_devices() - set(devices)))

    def rewrite(node: Any) -> Any:
        if isinstance(node, DispatchCondition):
            stray = sorted(set(node.device) - set(devices))
            if stray:
                raise ValueError(
                    f"framework_bindings/{fname}: a `when.device` names "
                    f"{stray}, which the file's `devices:` "
                    f"{list(devices)} does not cover. An entry narrows "
                    "within the platforms the binding was audited on; a "
                    "platform outside them has no audited source behind it.")
            return replace(node, refused_devices=refused)
        if _holds_whens(node) and not node.whens:
            return replace(
                node,
                whens=(DispatchCondition(refused_devices=refused),))
        return node
    return _rewritten(value, rewrite)


def _architecture_served_as(raw: Any, fname: str) -> Mapping[str, str]:
    """Parse `architecture_served_as:` — the class this framework serves a
    checkpoint's declared architecture with, where it is not that
    architecture (`FrameworkBinding.architecture_served_as`).

    A framework fact, audited like every other in the file: sglang's
    `normalize_deepseek_v41_config` rewrites a V4.1 checkpoint's
    `architectures` to `DeepseekV4ForCausalLM` before any dispatch reads it.
    A declared class resolves to exactly one serving class, and a serving
    class is not itself declared away (no chains): the map is read once,
    while a condition's architecture lists are parsed."""
    if raw is None:
        return MappingProxyType({})
    if (not isinstance(raw, dict) or not raw
            or not all(isinstance(k, str) and k and isinstance(v, str) and v
                       for k, v in raw.items())):
        raise ValueError(
            f"framework_bindings/{fname}: `architecture_served_as` is "
            f"`{{<class the checkpoint declares>: <class this framework "
            f"serves it with>}}`")
    cycles = sorted(set(raw) & set(raw.values()))
    if cycles:
        raise ValueError(
            f"framework_bindings/{fname}: `architecture_served_as` resolves "
            f"{cycles} both ways; a declared class names the serving class "
            f"directly, and a serving class is not itself resolved")
    return MappingProxyType(dict(raw))


def _audited_at(raw: Any, fname: str) -> AuditedAt:
    if (not isinstance(raw, dict) or set(raw) != {"repo", "tag", "commit"}
            or not all(isinstance(raw[k], str) and raw[k] for k in raw)
            or raw["repo"].count("/") != 1):
        raise ValueError(
            f"framework_bindings/{fname}: `audited_at` is {{ repo: "
            f"<owner/name on GitHub>, tag: <release tag>, commit: <sha> }}, "
            f"the release the facts were read at.")
    return AuditedAt(tag=raw["tag"], commit=raw["commit"], repo=raw["repo"])


def _precision_launches(raw: Any, fname: str
                        ) -> Tuple[PrecisionLaunch, ...]:
    """Parse `precision_launches:`, the framework's quantised-matmul dispatch."""
    if not isinstance(raw, dict):
        raise ValueError(f"framework_bindings/{fname}: precision_launches "
                         "must be a mapping")
    out = []
    for name, entry in raw.items():
        where = f"framework_bindings/{fname}: precision_launches[{name!r}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be a mapping")
        unknown = sorted(set(entry) - PrecisionLaunch.KEYS)
        if unknown:
            raise ValueError(f"{where} has unknown fields {unknown}")
        schemes = entry.get("schemes")
        if (not isinstance(schemes, list) or not schemes
                or not all(isinstance(s, str) for s in schemes)
                or any(s not in QUANT_SCHEMES for s in schemes)):
            raise ValueError(f"{where}: `schemes` names quant schemes "
                             f"{sorted(QUANT_SCHEMES)}")
        requested = entry.get("requested_activation_formats") or []
        if (not isinstance(requested, list)
                or any(f not in ACTIVATION_FORMATS for f in requested)):
            raise ValueError(
                f"{where}: `requested_activation_formats` names activation "
                f"formats {sorted(ACTIVATION_FORMATS)} (or is omitted for any)")
        launch = entry.get("launch")
        if (not isinstance(launch, dict)
                or not {"activation", "compute_dtype",
                        "mma_dtypes"} <= set(launch)
                or not set(launch) <= {"activation", "compute_dtype",
                                       "mma_dtypes", "promotion_ladder"}):
            raise ValueError(f"{where}: `launch` is {{activation, "
                             "compute_dtype, mma_dtypes[, promotion_ladder]}")
        activation = launch["activation"]
        if activation == "none":
            activation = None
        elif activation != "requested" and activation not in ACTIVATION_FORMATS:
            raise ValueError(f"{where}: launch activation {activation!r} is "
                             "`none`, `requested`, or one of "
                             f"{sorted(ACTIVATION_FORMATS)}")
        try:
            compute = (None if launch["compute_dtype"] is None
                       else canonical(launch["compute_dtype"]))
            families = tuple(canonical(dt) for dt in launch["mma_dtypes"])
        except UnknownDtype as exc:
            raise ValueError(f"{where}: {exc}") from exc
        if not families or (activation is None and compute is None):
            raise ValueError(
                f"{where}: a launch names its MMA families, and a "
                "weight-only launch names the dtype it computes in")
        promotion_ladder = launch.get("promotion_ladder", False)
        if not isinstance(promotion_ladder, bool):
            raise ValueError(
                f"{where}: promotion_ladder is the audited boolean "
                "`true` or `false`")
        anchor = entry.get("source_anchor")
        if not isinstance(anchor, str) or not anchor:
            raise ValueError(f"{where}: needs the `source_anchor` that shows "
                             "the framework selects this launch")
        out.append(PrecisionLaunch(
            name=str(name),
            schemes=tuple(schemes),
            requested_activation_formats=tuple(requested),
            activation_format=activation,
            compute_dtype=compute,
            mma_dtypes=families,
            promotion_ladder=promotion_ladder,
            whens=_parse_whens(entry.get("when"), where),
            source_anchor=SourceAnchor.parse(anchor, where),
        ))
    return tuple(out)


#: What an `edge_dtypes.when:` may ask: exactly the questions
#: `FrameworkBinding.edge_dtypes_for` puts — the deployment's
#: (`DispatchCondition.holds_for`) and the walk's
#: (`GraphCondition.admits_program`). That is the kernel-dispatch vocabulary
#: (same granularity, same two matchers) minus the two keys resolved AFTER a
#: width: the launch's own, and the activation dtype read off a resolved
#: launch. DERIVED from that set rather than listed again, so a key added
#: there is answerable here too or is excluded here on purpose — and so the
#: overlap proof below runs on the same keys the evaluator reads, which is
#: what makes "one role, one width" a proof rather than a wish.
_EDGE_DTYPE_WHEN = _KERNEL_DISPATCH_WHEN - {"activation_dtype",
                                            "unquantized_bf16_launch"}


def _edge_dtypes(raw: Any, fname: str) -> Tuple[EdgeDtype, ...]:
    """Parse `edge_dtypes:`, the widths the kernels this framework
    dispatches to require a declared role's output at (`EdgeDtype`)."""
    if not isinstance(raw, dict):
        raise ValueError(f"framework_bindings/{fname}: edge_dtypes must be "
                         "a mapping")
    out = []
    for name, entry in raw.items():
        where = f"framework_bindings/{fname}: edge_dtypes[{name!r}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be a mapping")
        unknown = sorted(set(entry) - EdgeDtype.KEYS)
        if unknown:
            raise ValueError(f"{where} has unknown fields {unknown}")
        roles = entry.get("roles")
        if (not isinstance(roles, list) or not roles
                or not all(isinstance(r, str) for r in roles)):
            raise ValueError(f"{where}: `roles` is a non-empty list of the "
                             "roles whose output this width states")
        # The REGISTERED roles, which is narrower than the role coordinate a
        # precision profile writes (`precision_profile` adds `outside_roles`
        # to the same vocabulary). Narrower on purpose: a width is
        # materialized after the walk, while the edges of no particular role
        # are billed during it (`default_edge_bytes`), so a declaration on
        # `outside_roles` could not be honoured where it is read. Widening
        # this vocabulary means carrying the fact into the walk first.
        unregistered = [r for r in roles
                        if not roles_registry.is_registered(r)]
        if unregistered:
            raise ValueError(f"{where}: `roles` {unregistered} are not roles "
                             "of roles.yaml")
        try:
            dtype = canonical(entry.get("dtype"))
        except (UnknownDtype, TypeError) as exc:
            raise ValueError(f"{where}: `dtype` names the width the kernel "
                             f"downstream requires this output at ({exc})"
                             ) from exc
        raw_when = entry.get("when")
        whens = _parse_whens(raw_when, where)
        # Every key this entry asks, read twice over: as the file spells it,
        # and as the parsed condition states it (`as_dict` omits what is
        # empty, so what remains is a key the full dispatch vocabulary
        # accepts but `edge_dtypes_for` puts to neither matcher).
        asked: set = set()
        for raw_alt in (raw_when if isinstance(raw_when, list) else [raw_when]):
            if isinstance(raw_alt, dict):
                asked |= set(raw_alt)
        for when in whens:
            asked |= set(when.as_dict())
        unanswered = sorted(asked - _EDGE_DTYPE_WHEN)
        if unanswered:
            raise ValueError(
                f"{where}: `when` may ask only what resolving a width "
                f"answers — the deployment's facts and the walk's model "
                f"class and phase; {unanswered} would be read by nobody "
                "(a match-bound graph fact, or a launch fact resolved after "
                "this width) and would hold for every deployment.")
        anchor = entry.get("source_anchor")
        if not isinstance(anchor, str) or not anchor:
            raise ValueError(f"{where}: needs the `source_anchor` that shows "
                             "the framework writing this width AND the kernel "
                             "that requires it")
        parsed = SourceAnchor.parse(anchor, where)
        if sum(isinstance(p, SourceLocation) for p in parsed.parts) < 2:
            raise ValueError(
                f"{where}: `source_anchor` cites one place. A width is "
                "declared because a KERNEL requires it, so cite both: where "
                "the framework writes it, and where the kernel takes only "
                "that width. A framework writing wider than its kernel needs "
                "is an inefficiency we do not follow.")
        out.append(EdgeDtype(
            roles=tuple(roles),
            dtype=dtype,
            whens=whens,
            source_anchor=parsed,
        ))
    # Two entries that can both answer one role would make the width depend
    # on file order. A role is stated once per reachable deployment. The
    # proof is sound because `_EDGE_DTYPE_WHEN` has already confined the
    # conditions to the keys `edge_dtypes_for` actually evaluates.
    for i, left in enumerate(out):
        for right in out[i + 1:]:
            shared = sorted(set(left.roles) & set(right.roles))
            if shared and _when_sets_can_overlap(left.whens, right.whens):
                raise ValueError(
                    f"framework_bindings/{fname}: edge_dtypes state roles "
                    f"{shared} twice under conditions that can both hold; "
                    "one role has one required width per deployment")
    return tuple(out)


def _when_sets_can_overlap(left: Tuple[DispatchCondition, ...],
                           right: Tuple[DispatchCondition, ...]) -> bool:
    """Whether two `when:` alternative SETS can both hold at once, over the
    same conservative proof one pair takes (`_conditions_can_overlap`). An
    empty set asks nothing and so overlaps everything."""
    if not left or not right:
        return True
    return any(_conditions_can_overlap(a, b) for a in left for b in right)


def _load_framework_bindings_dir(
    dir_path: str,
    known_fused_ops: Optional[set] = None,
) -> Dict[str, FrameworkBinding]:
    """Load every `<framework>.yaml` under `dir_path` into a framework ->
    binding map."""
    if known_fused_ops is None:
        known_fused_ops = set(FUSION_SCHEMES.keys())
    out: Dict[str, FrameworkBinding] = {}
    if not os.path.isdir(dir_path):
        return out
    for fname in sorted(os.listdir(dir_path)):
        if not fname.endswith(".yaml"):
            continue
        path = os.path.join(dir_path, fname)
        try:
            with open(path) as f:
                data = load_yaml(f) or {}
        except _yaml.YAMLError as e:
            raise ValueError(
                f"framework_bindings/{fname}: YAML parse error: {e}"
            ) from e
        if not isinstance(data, dict):
            raise ValueError(
                f"framework_bindings/{fname}: top-level must be a mapping, "
                f"got {type(data).__name__}."
            )
        unknown_top = sorted(set(data) - FrameworkBinding.KEYS)
        if unknown_top:
            raise ValueError(
                f"framework_bindings/{fname}: unknown fields {unknown_top}; a "
                f"binding is {sorted(FrameworkBinding.KEYS)} (one per framework, no "
                f"version: `audited_at` names the release it was read at).")
        framework = data.get("framework")
        if not framework or not isinstance(framework, str):
            raise ValueError(
                f"framework_bindings/{fname}: missing or non-string "
                f"`framework` field."
            )
        if fname != f"{framework}.yaml":
            raise ValueError(
                f"framework_bindings/{fname}: the file of framework "
                f"{framework!r} is `{framework}.yaml` — one binding per "
                f"framework.")
        audited_at = _audited_at(data.get("audited_at"), fname)
        devices = _devices(data.get("devices"), fname)
        if "kv_block_size" not in data:
            raise ValueError(
                f"framework_bindings/{fname}: no `kv_block_size`. It is the "
                f"paged-KV page this framework allocates the cache in, and it "
                f"is part of the key of every kernel that reads that cache, so "
                f"it is declared, not defaulted: a positive integer, or an "
                f"explicit `null` for a framework that resolves the page per "
                f"attention backend (sglang) and leaves it to the request.")
        kv_block = data["kv_block_size"]
        if kv_block is not None and (
                not isinstance(kv_block, int) or isinstance(kv_block, bool)
                or kv_block <= 0):
            raise ValueError(
                f"framework_bindings/{fname}: `kv_block_size` is a positive "
                f"integer or `null`, got {kv_block!r}.")
        ssm_chunk = data.get("ssm_chunk_size")
        ssm_from = (ssm_chunk.get("from_config")
                    if isinstance(ssm_chunk, dict)
                    and set(ssm_chunk) == {"from_config"} else None)
        if (not isinstance(ssm_from, list) or not ssm_from
                or not all(isinstance(f, str) and f for f in ssm_from)
                or len(set(ssm_from)) != len(ssm_from)):
            raise ValueError(
                f"framework_bindings/{fname}: `ssm_chunk_size` is "
                f"`{{from_config: [<field>, ...]}}`, the checkpoint-config "
                f"fields this framework reads the chunk length it hands "
                f"`mamba_chunk_scan_combined(chunk_size=...)` from, first "
                f"present wins. It is an axis of the `mamba2_scan` "
                f"measurement cell, so it is declared, not defaulted; got "
                f"{ssm_chunk!r}.")
        served_as = _architecture_served_as(
            data.get("architecture_served_as"), fname)
        hc_iters = data.get("hc_sinkhorn_iters")
        hc_iters_from = _config_fields(hc_iters, "hc_sinkhorn_iters", fname)
        op_impls_raw = data.get("op_implementations") or {}
        if not isinstance(op_impls_raw, dict):
            raise ValueError(
                f"framework_bindings/{fname}: `op_implementations` must "
                f"be a mapping, got {type(op_impls_raw).__name__}."
            )
        # Track original yaml declaration position so it survives as
        # the tiebreak among schemes of equal specificity (so authors
        # can still influence order within one bucket).
        impls: list = []
        yaml_position: Dict[int, int] = {}
        impl_index = 0
        for op_name, raw_impls in op_impls_raw.items():
            if op_name not in known_fused_ops:
                raise ValueError(
                    f"framework_bindings/{fname}: op_implementations"
                    f"[{op_name!r}] references a fused_op not defined "
                    f"in backend/inference/fusion_plans/. "
                    f"Known fused_ops: {sorted(known_fused_ops)!r}."
                )
            # One mapping is the original spelling. A non-empty list is the
            # multi-implementation spelling; YAML mapping keys cannot repeat.
            if isinstance(raw_impls, list):
                if not raw_impls:
                    raise ValueError(
                        f"framework_bindings/{fname}: op_implementations"
                        f"[{op_name!r}] has an empty implementation list.")
                impl_datas = raw_impls
            else:
                impl_datas = [raw_impls]
            for impl_number, impl_data in enumerate(impl_datas):
                where = (f"framework_bindings/{fname}: "
                         f"op_implementations[{op_name!r}][{impl_number}]")
                _append_op_implementation(impls, op_name, impl_data, where)
                yaml_position[id(impls[-1])] = impl_index
                impl_index += 1
        _reject_overlapping_implementations(fname, tuple(impls))
        # Most specific first (`match_order`); yaml order only orders the
        # implementations of ONE fused op among themselves.
        _reject_shared_patterns(fname, list(dict.fromkeys(
            op for op, _impl in impls)))
        impls.sort(key=lambda entry: (
            match_order(entry[0]),
            yaml_position[id(entry)],
        ))
        precision_launches = _precision_launches(
            data.get("precision_launches") or {}, fname)
        edge_dtypes = _edge_dtypes(data.get("edge_dtypes") or {}, fname)
        kernel_dispatches = _kernel_dispatches(
            data.get("kernel_dispatches"), fname, known_fused_ops)
        placements = _placements(data.get("placements"), fname)
        binding = FrameworkBinding(
            framework=framework,
            architecture_served_as=tuple(sorted(served_as.items())),
            audited_at=audited_at,
            op_implementations=tuple(impls),
            kv_block_size=(None if kv_block is None else int(kv_block)),
            ssm_chunk_size_from=tuple(ssm_from),
            hc_sinkhorn_iters_from=hc_iters_from,
            precision_launches=precision_launches,
            edge_dtypes=edge_dtypes,
            kernel_dispatches=kernel_dispatches,
            placements=placements,
            devices=devices,
        )
        # The one place a condition's architecture lists are read through
        # the framework's own resolution (`_resolved_architectures`), and
        # the one place the file's platforms reach its conditions
        # (`_on_audited_devices`).
        binding = _on_audited_devices(binding, devices, fname)
        out[framework] = (_resolved_architectures(binding, served_as)
                          if served_as else binding)
        _check_entry_devices(out[framework], fname)
    return out


def _config_fields(raw: Any, key: str, fname: str) -> Tuple[str, ...]:
    """A `{from_config: [<field>, ...]}` declaration: the checkpoint-config
    fields a framework reads one kernel argument from, first present wins.
    Absent is the empty tuple — the framework runs no such kernel — but a
    malformed one is refused rather than silently ignored."""
    if raw is None:
        return ()
    fields = (raw.get("from_config")
              if isinstance(raw, dict) and set(raw) == {"from_config"}
              else None)
    if (not isinstance(fields, list) or not fields
            or not all(isinstance(f, str) and f for f in fields)
            or len(set(fields)) != len(fields)):
        raise ValueError(
            f"framework_bindings/{fname}: `{key}` is "
            f"`{{from_config: [<field>, ...]}}`, the checkpoint-config "
            f"fields this framework reads that kernel argument from, first "
            f"present wins; got {raw!r}.")
    return tuple(fields)


def _devices(raw: Any, fname: str) -> Tuple[str, ...]:
    """A file's `devices:`: the non-empty list of `gpu_specs.csv` devices the
    framework runs on. Declared, not defaulted — a framework that left it out
    would run everywhere — and each must be a device some card has, or the
    binding could never deploy."""
    if (not isinstance(raw, list) or not raw
            or not all(isinstance(d, str) and d for d in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError(
            f"framework_bindings/{fname}: `devices` is the non-empty list of "
            f"devices (`gpu_specs.csv` `device`) this framework runs on, "
            f"declared once per file; got {raw!r}.")
    known = gpu_specs.sheet_devices()
    unknown = sorted(set(d.lower() for d in raw) - known)
    if unknown:
        raise ValueError(
            f"framework_bindings/{fname}: `devices` names {unknown}, which no "
            f"row of gpu_specs.csv has (devices there: {sorted(known)}).")
    return tuple(dict.fromkeys(d.strip().lower() for d in raw))


def _check_entry_devices(binding: FrameworkBinding, fname: str) -> None:
    """An entry's `when: device` narrows a kernel inside the framework's
    `devices`; naming a device outside them states a kernel the framework
    can never be deployed to run, so it is refused at load."""
    whens = [w for _op, impl in binding.op_implementations for w in impl.whens]
    whens += [w for launch in binding.precision_launches for w in launch.whens]
    whens += [w for d in binding.kernel_dispatches for w in d.whens]
    whens += [w for e in binding.edge_dtypes for w in e.whens]
    outside = sorted({d for w in whens for d in w.device}
                     - set(binding.devices))
    if outside:
        raise ValueError(
            f"framework_bindings/{fname}: an entry's `when: device` names "
            f"{outside}, outside the framework's `devices` "
            f"{list(binding.devices)}.")


def _append_op_implementation(impls: list, op_name: str, impl_data: Any,
                              where: str) -> None:
    """Parse and append one `op_implementations` mapping."""
    if not isinstance(impl_data, dict):
        raise ValueError(
            f"{where} must be a mapping with `source_anchor` and optional "
            "`when`.")
    unknown_fields = sorted(set(impl_data) - FusionImplementation.KEYS)
    if unknown_fields:
        raise ValueError(
            f"{where} has unknown fields {unknown_fields}; an entry is "
            "`source_anchor` and `when` (which kernel runs is a measured "
            "row's identity, not the binding's).")
    if (not isinstance(impl_data.get("source_anchor"), str)
            or not impl_data["source_anchor"]):
        raise ValueError(
            f"{where} needs the `source_anchor` that shows the framework "
            "runs it.")
    crosses = impl_data.get("crosses")
    if crosses is not None and crosses not in CROSSES:
        raise ValueError(
            f"{where}: `crosses: {crosses!r}` is not a boundary; declared: "
            f"{list(CROSSES)}")
    impls.append((op_name, FusionImplementation(
        source_anchor=SourceAnchor.parse(impl_data["source_anchor"], where),
        whens=_parse_whens(impl_data.get("when"), where),
        crosses=crosses,
    )))


_FRAMEWORK_BINDINGS_DIR = os.path.dirname(__file__)
FRAMEWORK_BINDINGS: Dict[str, FrameworkBinding] = (
    _load_framework_bindings_dir(_FRAMEWORK_BINDINGS_DIR)
)


#: A graph-only mode, not a fourth serving framework: the union of every
#: fused op a shipped binding declares. It exists for SOL-style questions
#: ("what would the best shipped fusion boundary do here?") and deliberately
#: keeps only the graph half of each condition — architecture, phase, dims,
#: roles and the other walk facts — while dropping the deployment and card
#: halves. A request still names a card for the roofline; this mode does not
#: claim the card's framework can launch every pattern, so it is an upper
#: bound, never a serving-path audit.
BEST_FUSION = "best_fusion"


#: The default graph mode for public sweeps and Gallery frontiers: the
#: post-fusion, framework-union boundary, with Kernel Bench's measured
#: envelope selecting rows. Direct single-model estimates keep the concrete
#: `DEFAULT_FRAMEWORK` unless the request names another mode.
DEFAULT_SWEEP_FRAMEWORK = BEST_FUSION


def best_fusion_binding() -> FrameworkBinding:
    """The shipped-fusion union as a synthetic `FrameworkBinding`.

    This is the graph-level analogue of Kernel Bench's per-op envelope: every
    fused span some audited framework can launch, applied under the shared
    specificity order. Two frameworks that reach the same graph condition
    contribute one entry; their source provenance is not copied because this
    binding is not a release and must not masquerade as one. It carries no
    precision launches, edge dtypes, kernel dispatches or server flags.
    """
    entries: list[tuple[str, FusionImplementation]] = []
    seen: set[tuple[str, GraphCondition, Optional[str]]] = set()
    for binding in FRAMEWORK_BINDINGS.values():
        for op_name, impl in binding.op_implementations:
            alternatives = tuple(when.graph for when in impl.whens)
            for graph in alternatives or (GraphCondition(),):
                key = (op_name, graph, impl.crosses)
                if key in seen:
                    continue
                seen.add(key)
                entries.append((op_name, FusionImplementation(
                    whens=(DispatchCondition(graph=graph),),
                    crosses=impl.crosses,
                )))
    entries.sort(key=lambda entry: match_order(entry[0]))
    return FrameworkBinding(
        framework=BEST_FUSION,
        audited_at=AuditedAt(tag="union", commit=""),
        op_implementations=tuple(entries),
    )


#: The framework an estimate names when no framework binding is to decide
#: it: the engine's own analysis, with no fusion rewrite. Validate's analysis replay runs under it.
THEORY = "theory"

#: The framework a request that names none is answered under. Every default
#: in the API, the bench CLI and the harness reads it.
DEFAULT_FRAMEWORK = "vllm"


def get_binding(framework: str) -> Optional[FrameworkBinding]:
    """The framework's binding, or None when none ships for it."""
    return FRAMEWORK_BINDINGS.get(framework)


def reload_framework_bindings(
    dir_path: Optional[str] = None,
) -> Dict[str, FrameworkBinding]:
    """Reload the registry from `dir_path` (default: this module's directory).

    Test helper — production code reads the module-level
    `FRAMEWORK_BINDINGS` populated at import time.
    """
    global FRAMEWORK_BINDINGS
    FRAMEWORK_BINDINGS = _load_framework_bindings_dir(
        dir_path or _FRAMEWORK_BINDINGS_DIR
    )
    return FRAMEWORK_BINDINGS
