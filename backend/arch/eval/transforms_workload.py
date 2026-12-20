"""Workload, phase, and parallelism ownership.

This module owns the run's binding input face: the workload counts and their
declarations, phase resolution/substitution, parallel-degree policies, and the
decode-variant rebinding those phases consume.  It does not compose a full
deployment and does not import the compatibility facade.
"""
from __future__ import annotations

from fractions import Fraction
from dataclasses import dataclass, field, fields, replace
from typing import (Any, Dict, FrozenSet, Iterable, List,
                    Mapping, Optional, Tuple)

import sympy as sp

from .. import dims
from ..block_synthesis import specialize_block
from ..schema import (BlockGraph, GraphNode, ModelLayer, resolve_block_input_ports)
from ..sharding import (
    DECODE as _DECODE, ENCODE as _ENCODE, PREFILL as _PREFILL,
    degree_in_phase,
)
from .binding import STEP_LAWS, Binding, Definition
from .program import Program
from .dim import (Dim, Domain, declared_workload, maximum, minimum, nearest, ratio_symbol)
from ..loader import ResolvedSpec, get_default_loader
from ..ops import OP_REGISTRY
from ..layout.parallel_config import ParallelConfig


# -- binding transforms ---------------------------------------------------

@dataclass(frozen=True)
class Workload:
    """Batch and sequence, as a binding.

    `s_prefix_cached` and `s_verify` are part of the workload rather than of the
    phase: a prefix cache is a property of the request mix, and speculative
    verification width is a property of how the request is served. The phase
    then decides what those mean for `s_query` and `s_kv`.
    """

    # Each count a sweep varies names the symbol one walk answers every
    # point with (`symbols`): the batch and the verify width at least one,
    # the prompt, the output and the cached prefix possibly zero.
    batch: int = field(default=1, metadata={
        "symbol": sp.Symbol("B", integer=True, positive=True)})
    input_tokens: int = field(default=1, metadata={
        "symbol": sp.Symbol("s_input", integer=True, nonnegative=True)})
    output_tokens: int = field(default=0, metadata={
        "symbol": sp.Symbol("s_output", integer=True, nonnegative=True)})
    s_prefix_cached: int = field(default=0, metadata={
        "symbol": sp.Symbol("s_prefix", integer=True, nonnegative=True)})
    s_verify: int = field(default=1, metadata={
        "symbol": sp.Symbol("s_verify", integer=True, positive=True)})
    #: The routing skew of a batch: the hottest expert's rows over the mean
    #: expert's (max/mean, what a routing trace measures). A ratio of at
    #: least one; the layout reads it as the busiest expert-parallel rank's
    #: rows (`ExpectedRoutedLoad.busiest_rank_load_factor`).
    ep_load_factor: Any = field(default=1, metadata={
        "symbol": ratio_symbol("rho", 1)})
    logit_positions: Optional[int] = None
    #: The media each request carries this step, by model input name:
    #: `{"pixel_values": {"n_img": 2, "img_h": 672, "img_w": 672}}` — each
    #: of the input's axes the config does not fix
    #: (`ModelInputSpec.axes`). An input not named carries nothing. Only
    #: the encode phase reads it: an encoder runs over its inputs here, and
    #: the language model's step is `input_tokens` whatever the media.
    media: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    #: The counts (by field name) this walk takes as their numbers rather
    #: than symbols, beyond a verify width of 1 (`walked_as_number`): a
    #: point a walk's dispatch depends on (`domain.WalkDomain`) — the batch
    #: of a kernel a framework runs on one token — is walked with the
    #: decision's counts pinned (`takes_as_number`).
    pinned: FrozenSet[str] = frozenset()

    def __post_init__(self) -> None:
        """Every input a sweep varies, held to its own declaration — at
        construction, because that is the one place both bindings pass.

        The declaration is the symbol the field names above, and the door
        asks IT (`dim.declared_workload`, `dim.Domain.refusal`) rather than
        a second table of bounds: a width declared `positive` takes no
        zero, a count declared `nonnegative` takes no negative, a count
        declared `integer` takes no half request, and a ratio takes nothing
        below its floor. Symbolised, the same declaration is what a law is
        written for — `Max(1, s_verify)` folds to `s_verify` because the
        symbol says the width is positive — so holding the number to it is
        what makes the two bindings one walk. It was not held: a verify
        width of 0 was accepted here and rewritten to 1 four screens later
        by a `maximum` the symbolic domain had already folded away, so the
        two halves answered a workload nobody asked for differently.

        The inputs are named here beside the fields they are, rather than
        walked by name: a list of field names would be a second spelling of
        the dataclass, and the two would drift. `media` is an encoder's
        axes rather than a count a law is written in (`ModelInputSpec`),
        and `logit_positions` names no symbol — no declaration, nothing to
        hold it to."""
        symbols = self.symbols()
        for what, value in (("batch", self.batch),
                            ("input_tokens", self.input_tokens),
                            ("output_tokens", self.output_tokens),
                            ("s_prefix_cached", self.s_prefix_cached),
                            ("s_verify", self.s_verify),
                            ("ep_load_factor", self.ep_load_factor),
                            ("logit_positions", self.logit_positions)):
            declared_workload(value, f"workload {what}", symbols.get(what))
        unknown = sorted(set(self.pinned) - set(symbols))
        if unknown:
            raise ValueError(f"pinned counts {unknown} are no workload count")

    @classmethod
    def symbols(cls) -> Dict[str, sp.Symbol]:
        """The workload's counts as the symbols one walk answers every point
        with, by the field each stands for. Every law a walk writes reads
        these, and a point binds them by name."""
        return {spec.name: spec.metadata["symbol"] for spec in fields(cls)
                if "symbol" in spec.metadata}

    @staticmethod
    def walked_as_number(what: str, value: Any) -> bool:
        """Whether count `what` at `value` is walked as that number rather
        than a symbol: only a verify width of exactly the number 1, the step
        that does not speculate (`symbolic`). The one statement of "does this
        step speculate"; with the counts a walk pins (`pinned`) it makes
        `pins`, which keys a cell (`step_eval.StepCells`) and states where
        the walk is right (`domain.pinned_domain`). A SymPy number or a bool
        is not that number (`symbolic` refuses a SymPy number for a whole
        count)."""
        return (what == "s_verify"
                and not isinstance(value, (bool, sp.Basic))
                and value == 1)

    @classmethod
    def counts_read(cls, dependencies: Iterable[Any]) -> FrozenSet[str]:
        """The counts (by field) a walk's dependencies read
        (`domain.Dependency.variables`): what a point they refuse is walked
        with pinned (`pinned`). A dependency on anything else — a card's
        fact — is no count a walk can pin: it is refused here, so the
        router that meets one splits the refusal rather than pinning half
        of it."""
        by_name = {symbol.name: what for what, symbol in cls.symbols().items()}
        names = {name for dependency in dependencies
                 for name in dependency.variables()}
        others = sorted(names - set(by_name))
        if others:
            raise ValueError(
                f"a refusal reads {others}, which are not the workload's "
                f"counts: pinning counts does not walk it")
        return frozenset(by_name[name] for name in names)

    def counts(self) -> Dict[str, Any]:
        """The counts a sweep varies, by field (`symbols`, their one
        declaration), at this workload's values."""
        values = vars(self)
        return {what: values[what] for what in self.symbols()}

    def takes_as_number(self, what: str) -> bool:
        """Whether this walk takes count `what` as its number: a verify
        width of 1 (`walked_as_number`), or a count it pins (`pinned`)."""
        return what in self.pinned or self.walked_as_number(
            what, self.counts()[what])

    def pins(self) -> Dict[str, Any]:
        """The counts this walk takes as numbers, by their symbols' names,
        at their numbers."""
        symbols = self.symbols()
        return {symbols[what].name: value
                for what, value in self.counts().items()
                if self.takes_as_number(what)}

    def stated_point(self) -> Dict[str, Any]:
        """Every count of this workload by its symbol's name: the point
        `symbolic` reads its walk at, plus the counts the walk takes as
        numbers (`takes_as_number`). A reader that evaluates a law at the
        step's numbers by name (a per-op row's roofline) reads this."""
        _workload, point = self.symbolic()
        return {**point, **self.pins()}

    def symbolic(self) -> Tuple["Workload", Dict[str, int]]:
        """This workload as one walk answers it at every point, and the
        point that reads that walk back as this workload.

        Each input a sweep varies becomes its own symbol — `Phase.resolve`
        reads them through different laws, and two inputs behind one symbol
        would hide a law that reads the wrong one — declared the whole count
        it is: the batch and the verify width are at least one (a step serves
        a request and verifies a token), the prompt, the output and the
        cached prefix may be zero. `logit_positions` is where the sampler
        reads, a fact of the phase and the verify width that whoever sets it
        derives (`step_eval.sampled_logit_positions`); `media` are an
        encoder's, numbers by construction (`ModelInputSpec.media_values`).
        Both are kept as given.

        A verify width of exactly 1 — a step that does not speculate — is
        kept the number 1 too, not the symbol: whether a step speculates is
        a fact a framework's dispatch can read (vLLM runs Kimi-K3's
        whole-mixer decode kernel only without speculation), so a
        non-speculative step is walked as one (`step_eval.StepCells` keys
        its cells on it). A walk at a speculative width answers width 1 too
        wherever its domain admits width 1 (`domain.WalkDomain`). Every
        other count, and a verify width
        above 1, is a symbol."""
        symbols = self.symbols()
        domain = Domain(symbols.values())
        counts = tuple((what, value, symbols[what]) for what, value in (
            ("batch", self.batch), ("input_tokens", self.input_tokens),
            ("output_tokens", self.output_tokens),
            ("s_prefix_cached", self.s_prefix_cached),
            ("s_verify", self.s_verify),
            ("ep_load_factor", self.ep_load_factor)))
        point = {}
        stated = {}
        for what, value, symbol in counts:
            if self.takes_as_number(what):
                # No speculation, or a count the walk's dispatch depends on
                # (`pinned`): a fact of the walk, which it walks as the
                # number; no point binds it (`stated_point` still names it).
                stated[what] = value
                continue
            if isinstance(value, sp.Basic) and value.free_symbols:
                # A count the caller states as a law of its own stays that
                # law: the walk is over it, and no point binds it.
                stated[what] = value
                continue
            if not symbol.is_integer and isinstance(
                    value, (int, float, Fraction, sp.Rational)) \
                    and not isinstance(value, bool):
                # A ratio is read back at the exact number it was stated as.
                exact_value = Fraction(str(value))
                value = (int(exact_value) if exact_value.denominator == 1
                         else sp.Rational(exact_value.numerator,
                                          exact_value.denominator))
            # A whole count is a Python int: a SymPy number is a number
            # stated as an expression, and the walk is over expressions.
            exact = int if symbol.is_integer else (int, sp.Rational)
            if not isinstance(value, exact) or isinstance(value, bool):
                raise ValueError(
                    f"workload {what} is {value!r}; a symbolic walk reads a "
                    f"workload of numbers back at its point")
            # The symbol's declaration is the count's domain (`dim.Domain`):
            # every law of the walk holds on it, and only on it.
            refusal = domain.refusal(symbol, value)
            if refusal is not None:
                raise ValueError(f"workload {what} is {value}; {refusal}")
            point[symbol.name] = value
        return (replace(self, **{what: stated.get(what, symbol)
                                 for what, _, symbol in counts}),
                point)

    def bind(self, binding: Binding) -> Binding:
        """Only what the phase cannot decide. The activation length is the
        phase's business — see `Phase.resolve`.

        Nothing is held here: a workload exists only if it passed the door
        (`__post_init__`), and a second check on the way to the binding
        would be a second place for the answer to drift."""
        out = binding.child(B=self.batch)
        if self.logit_positions is not None:
            out = out.child(s_sampled=self.logit_positions)
        return out


#: Re-exported, not redefined: `sharding.degree_in_phase` branches on the phase
#: (the sequence world cuts the residual stream in prefill and nothing in
#: decode), so the word is owned one layer down and every importer here keeps
#: working.
PREFILL = _PREFILL
DECODE = _DECODE
ENCODE = _ENCODE


@dataclass(frozen=True)
class Phase:
    """`(s_query, s_kv, s_past, s_pairs)` for one phase of one workload.

    Four workload shapes, and `s_pairs` counts the EXACT live pairs of the
    attention matrix in each — not half of it. The lower triangle of an
    `s_query x s_query` block holds `s_query(s_query+1)/2` pairs, the
    diagonal included, and every query also sees the `s_past` keys before
    the step.

      prefill, no prefix     s_query = input_tokens,                 s_kv = input_tokens
      prefill, prefix-cached s_query = input_tokens - prefix_tokens,
                             s_kv = input_tokens; every uncached query attends
                             all `prefix_tokens`
                             unconditionally, plus the triangle of the
                             `s_query x s_query`
                             tail — both sum into the pairs
      decode, AR             s_query = 1,        s_kv = s_cache, s_pairs = s_kv
      decode, speculative    s_query = n_verify,
                             s_kv = s_cache + n_verify - 1; the first query
                             sees the `s_cache` keys an AR step sees and each
                             later one a key more, so the intra-window block
                             has a causal saving and cross-cache attention
                             does not

    In every shape the step scores `s_pairs = s_query · s_past +
    s_query(s_query+1)/2` pairs (`binding.STEP_LAWS`), and an attention's
    cost is written in them. A node that scores a matrix of its own rebinds
    `s_kv` and `s_pairs` in its frame.

    `s_past = s_kv − s_query` is bound beside them: the keys before the step's
    first query, so the query at step offset `i` has a causal context of
    `s_past + i + 1` keys. It is its own name because `s_kv` is not stable
    inside the walk — a window, a top-k or a stream union narrows it per node —
    and an op that sums a per-query law over the step's queries (top-k
    attention: `min(context, k)` each) needs where those queries sit.

    The activation length is `s_query`. Op templates still write `s_ctx` on
    the residual sequence — an op has no prefill/decode — and Binding
    reads that name as `s_query`. Decode's identity on that axis is
    `n_verify`. A decode step left at the prompt length costs 4096x too
    much everywhere except attention.
    """

    kind: str = PREFILL
    # Serving-level number, so it is supplied rather than derived: the average
    # cache a decode step reads is a function of the request mix.
    cache_len: Optional[int] = None
    #: The encoder stack an `encode` phase runs; nothing else names one.
    stack: Optional[str] = None

    def __post_init__(self) -> None:
        if (self.kind == ENCODE) != (self.stack is not None):
            raise ValueError(
                "an encode phase runs one encoder stack (`stack=`), and only "
                "an encode phase names one")

    @staticmethod
    def step_symbols() -> Tuple[str, ...]:
        """The symbols a language-model phase binds (`resolve`)."""
        return tuple(Phase().resolve(Workload()))

    def substitute(self, program: Program) -> Program:
        """The graph half: rebind each component to the form this phase runs.

        At decode an MLA attention reads its KV in latent space — a different
        subgraph, shipped as `mla_attention_absorbed`, not the same graph at
        `s_query=1`. `BlockGraph.decode_variant` says which component is whose decode
        form; `phase_form` says which phases run it (a sparse attention's
        prefill too); `rebind_decode_variants` below does the reading.

        Applies BEFORE the walk, unlike fusion, and the difference is not
        arbitrary: an absorbed attention has a cost of its own that only
        evaluating it produces, whereas a fused op's cost is its parts'. That is
        the rule for which side of the walk a graph transform belongs on.

        What is stored does not change with the form: a form that runs a
        stored tensor differently stores at its address (`module:`), so the
        checkpoint a phase's walk lists is the file's in every phase.
        """
        if self.kind == ENCODE:
            return program.encoding(self.stack)
        rebound = rebind_decode_variants(program.resolved, self.kind)
        site = program.resolved.site
        if site is not None and self.kind == DECODE:
            # An isolated component is handed what the model's decode walk
            # hands it at its call (`CallSite.formals`).
            held = rebound if rebound is not None else program.resolved
            rebound = ResolvedSpec(held.spec, dict(held.dim_values),
                                   held.config, dict(held.view_values),
                                   site=replace(site, phase=DECODE),
                                   declared_by=held.declared_by,
                                   checkpoint=held.checkpoint)
        return program if rebound is None else Program.of(rebound)

    def resolve(self, workload: Workload) -> Dict[str, Any]:
        """The step's sequence symbols. A prompt is `input_tokens`; a
        decode step's default cache holds that prompt and half the
        output."""
        # Dual-domain throughout (`dim.maximum` / `minimum` / `nearest`): the
        # batch and the lengths may be integer symbols, and then every extent
        # below is the expression a numeric binding would evaluate.
        #
        # Each `maximum` below is a law about a quantity that can genuinely
        # be zero — a prompt may be empty, a prompt may be wholly cached, a
        # decode step's average cache may round to nothing — and none of
        # them compensates for a declaration. The two that did were
        # removed: the cached prefix cannot be negative and the verify
        # width cannot be zero, both because the workload's door says so
        # (`Workload.__post_init__`), and a `max` for a case the door
        # refuses is dead in the numeric domain and already folded away in
        # the symbolic one.
        prompt = workload.input_tokens
        if self.kind == PREFILL:
            s_in = maximum(1, prompt)
            s_prefix = minimum(workload.s_prefix_cached, s_in)
            sq = maximum(1, s_in - s_prefix)
            lq = s_in
            k = 1
        elif self.kind == DECODE:
            k = workload.s_verify
            cache = self.cache_len
            if cache is None:
                # `/ 2`, not `/ 2.0`: half of an int is the same float it
                # always was, and half of a symbol is an exact `s/2` rather
                # than a `0.5*s` whose floor no longer has a denominator to
                # read the law one residue at a time (`dim.signs`).
                cache = (prompt + workload.output_tokens / 2)
            sq = k
            lq = maximum(1, nearest(cache)) + k - 1
        else:
            raise ValueError(
                f"phase {self.kind!r} binds no language-model step")
        # Prefill: n_verify is unused (the prompt is the query axis). Decode:
        # s_query's identity is n_verify, so the walk's activation axis
        # carries that name into every formula.
        n_verify = k
        query = (Dim.symbol("n_verify", sq) if self.kind == DECODE
                 else Dim.symbol("s_query", sq))
        # The step's derived extents are the laws the phase declares
        # (`binding.STEP_LAWS`): the keys before its first query, and its
        # live (query, key) pairs — the query at offset i sees
        # `s_past + i + 1` keys.
        step = {"s_query": sq, "s_kv": lq}
        for name, law in STEP_LAWS.items():
            step[name] = Definition.of(law, step).value
        return {"s_query": query, "s_kv": lq, "s_past": step["s_past"],
                "s_pairs": step["s_pairs"], "n_verify": n_verify}

    def bind(self, binding: Binding, workload: Workload) -> Binding:
        """`s_kv` is declared authoritative here, and here is where it belongs.

        The KV cache is not in the dataflow: in decode the K/V leaves emit only
        the new token while attention reads `s_kv` positions, so copying the
        producer's extent under-counts that op's traffic by roughly `s_kv`. What
        makes the axis authoritative is a property of the WORKLOAD — there is a
        cache — which is what a phase is. The evaluator carried it as a
        hardcoded symbol name instead.
        """
        declared_workload(self.cache_len, "phase cache_len")
        return binding.child_map(
            self.resolve(workload)).with_authoritative("s_kv")



def tp_divides() -> FrozenSet[str]:
    """The symbols tensor parallelism divides — the axes whose world is on
    the `tp` mesh AND has a deployment field to set its degree. A world
    without one (DSA's indexer: both frameworks build it whole on every rank)
    runs at 1 for every deployment that exists, so its axes are whole by
    arithmetic and this set says so without the registry having to pretend
    they are unsplittable.

    A projection of `arch/dims.yaml` and of the `dim_symbols:` of the specs
    loaded now, read when asked: a copy taken at import would not see a
    symbol a spec declared after it, and that symbol's tensors would never
    shard."""
    return dims.divided_by("tp")


@dataclass(frozen=True)
class Parallelism:
    """Parallel degrees over the atomic dims they divide.

    Which symbol each degree divides is the whole content, and it is a property
    of the parallelism rather than of any op: tensor parallelism splits attention
    heads and FFN intermediates, expert parallelism splits the expert AXIS
    (`n_expert_copies`) and never the dispatch denominator
    (`n_route_targets`, also the gate's width), context
    parallelism splits the sequence.

    Data parallelism appears in no policy on purpose. It adds replicas, so it
    changes throughput and leaves every per-rank shape alone. A degree that
    does not divide its dim is not rewritten into DP here: the layout
    either declares `pad_to` or refuses at construction.

    The communication is DERIVED, and it is not filed here. The layout
    walk emits a `Redistribute` wherever what arrives is not what an op
    can consume. No component declares an all_reduce and none needs to.

    What is NOT done is materialising those collectives as graph NODES, and two
    things were learned trying:

      * A pure insertion is declared as one: `Rewrite.inserted` says the node
        took no walked value, and `Layer.with_inserted` states what its fact
        is. A later fusion can absorb it as a member without pretending it
        was an origin the walk priced.
      * A collective may not want to be a node. It has no parameters, no FLOPs
        and no output of its own — it moves a tensor that already exists — so
        what an ANALYSIS needs from it is a size and a world, which is what it
        now has. Layout materializes collectives as presentation nodes
        when a renderer needs a row in an op table; the analysis itself
        only needs a size and a world.
    """

    tp: int = 1
    ep: int = 1
    cp: int = 1
    #: Decode context parallelism — a SUBGROUP of the `tp` ranks, so it splits
    #: what `dims.in_world("kv_shard")` names while adding no ranks of its own
    #: to `ParallelConfig.cluster_size` (which is where rank counting lives:
    #: this layer holds shapes, not a mesh). See `dims.World.subgroup_of`.
    dcp: int = 1
    dp: int = 1
    #: DP-attention — the request cut, and the one data parallelism that is a
    #: SHARD rather than a replica. `dp` above adds whole model copies and so
    #: owns no axis (see the class docstring); this one owns `B`, which is why
    #: it has a world (`attn_data`, which a placement calls by its degree field
    #: — see `dims.World.label`) and a layout of its own, and `dp` has neither.
    #: Owns without dividing: `B` reaches the walk already at one rank's
    #: extent, so the shard is a label here and a number nowhere — see
    #: `dims.World.bound_per_rank` and `policy`. Kept apart from `dp` for the
    #: same reason `cp` and `dcp` are: they are two deployments, and
    #: `ParallelConfig` carries them as two fields.
    dp_attention: int = 1
    #: `{world label: degree}` — the deployment's answer for every world in
    #: the registry, as `ParallelConfig` resolved it.
    #:
    #: The four scalars above are the HAND-WRITTEN surface: a test says
    #: `Parallelism(tp=8)` and means "every TP world at 8". A real deployment
    #: runs its three TP worlds at three widths and cannot say so in one
    #: integer, so it fills this instead and `degree_of_world` reads it first.
    #: Until it existed, `Placement.communication` priced every TP collective
    #: of every production config at group size 1 — `tp` is the only place it
    #: could look, and a converted config leaves `tp` at its default.
    #:
    #: A per-SYMBOL table used to sit beside this one, filled from the same
    #: config by the same resolver. It said nothing this cannot: a world's
    #: degree is one number, and `ParallelConfig` has no way to express two
    #: axes of one world at different widths — `dims.yaml` gives a world one
    #: degree field. What it did have was a place in the resolution order, and
    #: both bugs at this level were arguments about where: whether the uniform
    #: `tp` outranked it (it must not) and whether an unset `cp` did (it must
    #: not either). Deriving the axis from the world instead deletes the
    #: question.
    world_degrees: Mapping[str, int] = field(default_factory=dict)

    @classmethod
    def role_of(cls, symbol: str) -> str:
        """Which MESH owns a dim symbol, whatever this deployment's degrees
        happen to be.

        `worlds` answers the same question for one deployment and drops every
        symbol whose degree is 1; this is the standing fact, and placement needs
        it to read an op's mode catalog. A catalog names its axes abstractly —
        `shard_s_ctx` says `s_ctx`, `shard_n_heads` says `n_heads`, `shard_dim` says
        `dim` — so deciding whether a concrete `d_ffn` shard can enter a mode
        means comparing what KIND of axis each is, and the parallelism that
        divides an axis is exactly that classification. Nothing else declares
        it: the dims glossary is prose for tooltips.

        Read off the symbol's world, which is where the fact lives. An axis
        the registry does not know — a catalog's abstract `dim`, a symbol a
        caller invented — answers `tp`, because that is the mesh a shape
        divides under and the modes being matched are shape modes.
        """
        world = dims.world_of(symbol)
        return world.mesh if world is not None else "tp"

    @classmethod
    def world_of(cls, symbol: str) -> Optional[str]:
        """Which WORLD divides a dim symbol, under the name a placement gives
        it — `dims.World.label`. `None` for a symbol no world splits.

        The companion of `role_of`, and the two answer different questions on
        purpose. A mode CATALOG is matched by mesh, because it names its axes
        abstractly and only the kind of split has to agree; a PLACEMENT is
        labelled by world, because the label is what a reader turns back into
        a degree and two worlds share the `cp` mesh at different degrees.
        Answering the second question with the first is what priced a `dcp`
        combine at `cp`'s degree — 1, in the common tp x dcp deployment.

        Unlike `role_of` there is no fallback: a symbol the registry does not
        know is not in a world, and inventing one puts a placement on a group
        no deployment can size. `worlds` skips those.
        """
        world = dims.world_of(symbol)
        return world.label if world is not None else None

    def degree_of_world(self, world: str, *, phase: str) -> int:
        """What degree the named world runs at here, in this phase.

        The one place a world's degree is read on the eval side — the mirror of
        `ParallelConfig.degree_of_world`, which is the one place it is read on
        the deployment side. Everything downstream (which symbols `worlds`
        lists, what `policy` divides an axis by, what
        `Placement.communication` prices a collective at) folds through this,
        so the three cannot come to disagree about how wide a group is.

        Three ways to have said it, read most-specific first, because each one
        below is a coarser statement standing in for the one above.

        `world_degrees` is the RESOLVED table and names this world exactly.
        `ep`/`cp`/`dcp`/`dp_attention` each name one world too — they ARE its
        label — so they come next. `tp` is last because it is the coarsest:
        one integer standing in for all three TP worlds, and it must not
        shadow either statement above it.

        Only the resolved table speaks at 1. A SHORTHAND left at its default is
        not a deployment saying "this world runs at 1" — it is a deployment
        that did not use that knob, and reading it as a statement is what let
        an unset `cp` shadow a deployment that had already split `s_ctx` by 2:
        `policy` divided the axis and `degree_of_world` answered 1, so any
        collective on that world priced at zero bytes. `world_degrees` is
        unguarded because a table that names a world names it deliberately.

        `tp` also reaches only worlds that have a degree FIELD. A field-less
        world is one no knob names — the DSA indexer, which vLLM and sglang
        both build whole on every rank — and letting the uniform shorthand
        carry it would shard a tensor no implementation shards.
        `world_degrees` is how such a world is given a degree.

        A world nothing names runs at 1, which is what makes "replicated"
        arithmetic rather than a declaration.
        """
        entry = dims.world_by_label().get(world)
        shorthand = self._shorthand_degree(world)
        if world in self.world_degrees:
            degree = self.world_degrees[world]
        elif shorthand > 1:
            degree = shorthand
        elif entry is not None and entry.mesh == "tp" and entry.degree:
            degree = self.tp
        else:
            degree = 1
        # Through `degree_in_phase` rather than reading `phases:` here, because
        # `LayoutPropagation.of` cuts the residual stream through that same
        # call: a world live for the shapes but not for the residual stream would
        # divide an axis nothing divided and price collectives for a group
        # doing identical work.
        return degree_in_phase(world, degree, phase)

    def _shorthand_degree(self, world: str) -> int:
        """The hand-written scalar that names one world, else 1.

        The four worlds a `Parallelism(...)` shorthand can name one at a
        time; `tp` is absent because it speaks for all three TP worlds at
        once and so is not a label. Which field names which world is a fact
        about this class, written here once rather than looked up by a
        string at runtime.
        """
        if world == "ep_moe":
            return self.ep
        if world == "cp":
            return self.cp
        if world == "dcp":
            return self.dcp
        if world == "dp_attention":
            return self.dp_attention
        return 1

    def degree_of_symbol(self, symbol: str, *, phase: str) -> int:
        """What THIS axis is divided by, per rank, in this phase.

        Its world's degree, and nothing else. An axis is divided by the group
        that owns it, so per-axis is not a finer STATEMENT than per-world — it
        is the same statement projected through the registry, and a projection
        kept as a second field is a place for the two to disagree.

        Written once because `worlds` and `policy` both need it and must not
        disagree — `worlds` says a symbol is divided, `policy` says by how
        much, and a symbol listed by one at a degree the other reads as 1 is a
        shard the placement algebra propagates and the shapes never made.
        """
        return self.degree_of_world(self.world_of(symbol) or "", phase=phase)

    def worlds(self, program: Optional[Program] = None) -> Dict[str, str]:
        """Symbol → the world that divides it, labelled the way a placement
        labels one.

        The same table `policy` walks, keeping the world instead of throwing it
        away for the degree. Per-rank SHAPE only needs the degree, so `policy`
        drops the world; placement needs it, because a collective runs inside one
        subgroup and a tensor sharded on `tp_attention` and on `cp` at once needs
        one per world. Both read this so the two cannot disagree about which
        parallelism owns a symbol.

        One loop over the registry's own symbol→world map, and no branch — and
        no mesh list — that names a world. The four this replaced each
        hard-coded a mesh name, so `dcp`'s axes came out labelled `cp` and
        `ep_moe`'s came out `ep`, and `Placement.closure` — which checks a
        placement's world against the values here — rejected every `dcp` shard
        as belonging to a group the deployment does not have. 46 of them on
        Qwen3-30B-A3B at dcp=4.

        Listed in EITHER phase, unlike `policy`, which answers for the one it
        was asked about. Ownership does not move between prefill and decode —
        only the degree does — and a caller reading this table is asking which
        parallelism owns a symbol, not whether this step divides it. Dropping
        `cp`'s axes in decode would leave the decode walk unable to name the
        world a prefill-sharded tensor arrives on.
        """
        ctx = (dims.spec_scope(program.spec.dim_symbols, program.spec.name)
               if program is not None else dims.spec_scope(None))
        with ctx:
            return {
                symbol: world
                for symbol, world in dims.world_labels().items()
                if any(self.degree_of_symbol(symbol, phase=p) > 1
                       for p in ("prefill", "decode"))
            }

    def as_parallel_config(self):
        """This shorthand, as the `ParallelConfig` the layout rule uses.

        Hand-written `Parallelism(tp=8)` means every TP world at 8.
        A config that already filled `world_degrees` keeps those widths.
        Sequence-parallel and the CP scheme are not on this surface; they
        stay at `ParallelConfig` defaults unless the caller passed a
        config through `Deployment`.
        """
        resolved = dict(self.world_degrees or {})
        tp = max(1, int(self.tp or 1))

        def _degree(label: str, fallback: int) -> int:
            if label in resolved:
                return max(1, int(resolved[label] or 1))
            return fallback

        return ParallelConfig(
            tp_attention=_degree("tp_attention", tp),
            tp_dense_ffn=_degree("tp_dense_ffn", tp),
            tp_moe_expert=_degree("tp_moe_expert", tp),
            ep_moe=_degree("ep_moe", max(1, int(self.ep or 1))),
            cp=_degree("cp", max(1, int(self.cp or 1))),
            dcp=_degree("dcp", max(1, int(self.dcp or 1))),
            dp_attention=_degree(
                "dp_attention", max(1, int(self.dp_attention or 1))),
            dp_replicas=max(1, int(self.dp or 1)),
            world_degrees=resolved,
        )

    def policy(self, program: Optional[Program] = None,
               *, phase: str) -> Mapping[str, int]:
        """What degree each symbol is cut by, per rank, in this phase.

        A table for the layout rule, not a divisor applied to the binding.
        Extents stay global; a non-divisible cut is refused when the
        `Block` is constructed, unless it declared `pad_to`.

        Every degree asked the same way, of the same `degree_of_world` the
        placement side asks — so the shapes and the collectives cannot come to
        disagree about how wide a group is or which worlds are live in this
        phase. Today `cp` is the only world the phase changes, and it changes
        to 1: PCP splits a prefill chunk and replicates the decode tokens over
        the same group. That restriction is declared on the world in
        `dims.yaml`, not written here.

        The `kv_shard` axes needed a branch of their own while worlds were
        labelled by mesh, because `kv_shard` and `sequence` are both `cp` and
        run at different degrees — asking the mesh got one of them the other's
        number. Labelled by world they answer for themselves: `s_kv` is in
        `dcp`, and its degree REPLACES rather than multiplies `cp`'s because
        the cache is replicated across the PCP group (`attention/pcp.py`
        all_gathers the prefill K/V before the cache write) and cut by `dcp`
        alone — which is now a statement of what one world's degree is, not a
        special case in the walk.

        A world whose axes arrive already at one rank's extent is listed by
        `worlds` and absent here: it owns the axis — placement still labels
        the shard, and the MoE seam still reads a token cut off it — but there
        is nothing left to divide. `dims.World.bound_per_rank` carries which,
        and today it is `attn_data` alone.
        """
        ctx = (dims.spec_scope(program.spec.dim_symbols, program.spec.name)
               if program is not None else dims.spec_scope(None))
        with ctx:
            by_rank = {label for label, world in dims.world_by_label().items()
                       if world.bound_per_rank}
            return {
                symbol: self.degree_of_symbol(symbol, phase=phase)
                for symbol, world in self.worlds(program).items()
                if world not in by_rank
            }


def _decode_form(resolved, name: str) -> Any:
    """A component the resolved spec pruned away: its decode form.

    `components` carries only the transitive closure of what the model graph
    references, and nothing references the absorbed twin until a decode phase
    asks for it. Asked of the loader that resolved the spec, which knows the
    drafts the spec opted into (a draft's decode form is a draft); the
    singleton when the spec was assembled by hand. Never a fresh
    `SpecLoader()`: it re-parses every YAML in the library (~2.5s) to read one
    cached component, and the swap happens per sequence in a sweep.
    """
    loader = (resolved.declared_by if resolved.declared_by is not None
              else get_default_loader())
    return loader.decode_form(resolved.spec.name, name)


def splice_sampled_head(resolved):
    """Insert a zero-FLOP `sample` view immediately before every output head.

    Sampling last-N is a view the head's `in:` should see. The linear then
    propagates; Binding `s_ctx` stays the activation length. Returns `None`
    when the model has no output head. One clone per resolution, held by
    it: every walk that splices it and every tree built off the splice
    (`Cell.pre_tree`) read the same spec, and with it one spec tree.
    """
    if resolved._sampled_head_cache is None:
        resolved._sampled_head_cache = (_spliced_sampled_head(resolved),)
    return resolved._sampled_head_cache[0]


def _spliced_sampled_head(resolved):

    def splice(layers):
        out = []
        changed = False
        for layer in layers:
            if layer.layers:
                inner, inner_changed = splice(layer.layers)
                out.append(layer.model_copy(update={"layers": inner})
                           if inner_changed else layer)
                changed = changed or inner_changed
                continue
            if layer.boundary_role == "output_head":
                # Splice the view onto the edge the head actually reads. The
                # sample takes over the head's `inputs` (its explicit `in:`, or
                # the sequential predecessor when it has none), and the head now
                # reads the sample. Just inserting a preceding sibling was a
                # no-op for a head with an explicit `in:` — kimi_k3's lm_head
                # reads `language_model.model.norm` directly, so it kept running
                # the whole prefill instead of the single sampled position.
                sampled_name = f"{layer.name}__sampled"
                out.append(ModelLayer(
                    name=sampled_name,
                    op="sample",
                    inputs=layer.inputs,
                ))
                out.append(layer.model_copy(update={"inputs": [sampled_name]}))
                changed = True
            else:
                out.append(layer)
        return out, changed

    def splice_graph(graph):
        """The same view inside a component: an auxiliary stack's own head
        (an MTP layer's `shared_head.head`) is as much a logits projection
        as the model's, and serving runs it at the sampled positions too."""
        heads = [name for name, node in graph.graph.items()
                 if node.boundary_role == "output_head"]
        if not heads:
            return None
        nodes: Dict[str, GraphNode] = {}
        for name, node in graph.graph.items():
            if name in heads:
                sampled_name = f"{name}__sampled"
                nodes[sampled_name] = GraphNode(op="sample",
                                                inputs=list(node.inputs))
                nodes[name] = node.model_copy(
                    update={"inputs": [sampled_name]})
            else:
                nodes[name] = node
        return resolve_block_input_ports(
            graph.model_copy(update={"graph": nodes}),
            resolved.spec.custom_ops,
            resolved.spec.components)

    def splice_graphs(graphs):
        replaced = {name: spliced for name, graph in (graphs or {}).items()
                    if (spliced := splice_graph(graph)) is not None}
        return {**graphs, **replaced} if replaced else None

    spec = resolved.spec
    new_model, changed = splice(list(spec.model))
    update: Dict[str, Any] = {"model": new_model}
    blocks = splice_graphs(spec.blocks)
    if blocks is not None:
        update["blocks"] = blocks
    components = splice_graphs(spec.components)
    if components is not None:
        update["components"] = components
    if not changed and len(update) == 1:
        return None
    return resolved.with_spec(spec.model_copy(update=update))


def phase_form(graph: BlockGraph, phase: str) -> Optional[str]:
    """The component `phase` runs in place of `graph`: its declared decode
    form (`decode_variant`) in the phases the component says run it
    (`variant_phases`: decode, and prefill too for a sparse MLA attention),
    or None for `graph` itself.

    The declaration follows what serving runs. A dense MLA prefills
    expanded — K/V through `kv_b_proj`, attended MHA — as vLLM and SGLang
    prefill it. A DSA attention prefills absorbed, MQA over the latent,
    through the sparse MLA kernel decode uses: vLLM's sparse MLA layer hands
    every prefill token to `forward_mqa`
    (`model_executor/layers/attention/mla_attention.py:964-968, :1108`;
    `v1/attention/backends/mla/flashmla_sparse.py`), SGLang does beyond
    `SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD` = 2048 keys
    (`srt/layers/attention/dsa_backend.py:3592-3633`, `srt/environ.py:1672`).
    Not modelled: the short-prompt dense-MHA paths both keep — SGLang's at
    or below 2048 keys, vLLM's `_use_dense_mha_prefill` at or below top-k
    keys (`sparse_mla_attention.py:130-138`) and its masked-MHA thresholds.
    """
    form = graph.decode_variant
    if not form or phase not in graph.variant_phases:
        return None
    return form


def rebind_decode_variants(resolved, phase: str = DECODE):
    """Clone `resolved` with every component rebound to the form `phase`
    runs (`phase_form`); `None` when no component has another one.

    Which components have a decode twin is a spec fact, not a fact this
    module knows: the component YAML says `decode_variant:
    mla_attention_absorbed`, and reading it is the whole reason the field
    exists. Both the phase transform and serving pipeline need the same rebind,
    so it is written once here
    rather than as one loop each — two loops over the same declaration are
    exactly how the hardcoded map this replaced came to exist.

    The rebind lands on the cloned resolved spec, which is the immutable input
    shared by Program construction and structural serialization.

    The spec is CLONED, never mutated. `SpecLoader` caches one
    `ResolvedSpec` per model at module level, so every request shares it.
    This was once a mutate-and-restore helper: the API serves through
    `asyncio.to_thread`, so a concurrent prefill (`/inference/estimate`)
    constructed inside a decode caller's mid-swap window snapshotted the
    absorbed components into its own Program, surfacing absorbed-MLA
    ops in prefill's `flops_by_module`.
    """
    spec = resolved.spec
    # Same order as `ArchSpec.get_block`: inline blocks win a name clash.
    names: List[str] = []
    if spec.blocks:
        names.extend(spec.blocks)
    if spec.components:
        names.extend(n for n in spec.components if n not in names)
    rebound: Dict[str, Any] = {}
    for name in names:
        graph = spec.get_block(name)
        twin_name = phase_form(graph, phase)
        if not twin_name:
            continue
        twin = (spec.get_block(twin_name)
                if twin_name in spec.all_block_names()
                else _decode_form(resolved, twin_name))
        if twin is None:
            raise ValueError(
                f"{name}: declares `decode_variant: {twin_name}`, but no "
                f"component of that name exists in the spec or the library. "
                f"Skipping it ran decode on the prefill graph.")
        if graph.synth_params and twin.params:
            forwarded = {
                k: v for k, v in graph.synth_params.items()
                if k in twin.params
            }
            # Key ONLY under the specialized block's own name: writing the
            # global `twin_name` would clobber sibling parameterizations
            # (e.g. one `rope_emb` layer and one `mrope` layer in one spec).
            rebound[name] = specialize_block(
                twin, twin_name, forwarded, block_name=name,
            )
        else:
            rebound[name] = twin
            if not graph.synth_params:
                rebound.setdefault(twin_name, twin)
    if not rebound:
        return None
    new_c = dict(spec.components or {})
    new_b = dict(spec.blocks or {})
    for key, twin in rebound.items():
        if spec.blocks and key in spec.blocks:
            new_b[key] = twin
        else:
            new_c[key] = twin
    # A twin's graph may invoke library components the prefill closure never
    # pulled in — nothing references the twin until a decode phase binds it
    # (`_decode_form`). Add the twins' transitive component deps, or the
    # decode walk meets a leaf with no declaration.
    loader = resolved.declared_by or get_default_loader()
    seen = set(new_c) | set(new_b) | set(OP_REGISTRY) | set(spec.custom_ops or {})
    pending = list(rebound.values())
    while pending:
        graph = pending.pop()
        default_refs = [
            pspec.default for pspec in (graph.params or {}).values()
            if isinstance(pspec.default, str)
        ]
        for node in graph.graph.values():
            refs = [node.op, *(p for p in (node.params or {}).values()
                               if isinstance(p, str)), *default_refs]
            for ref in refs:
                if not isinstance(ref, str) or ref in seen:
                    continue
                dep = loader.decode_form(spec.name, ref)
                if dep is None:
                    continue
                seen.add(ref)
                new_c[ref] = dep
                pending.append(dep)
    return resolved.with_spec(
        spec.model_copy(update={"components": new_c, "blocks": new_b}))
