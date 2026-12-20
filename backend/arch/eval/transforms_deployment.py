"""Transform composition and deployment ownership.

This module owns the graph-transform and annotation protocols and the
`Deployment` composition site: binding, graph rewriting, annotation, and the
evaluator/materialization pipeline that applies them.  It consumes the workload
owner's binding inputs, but does not import the compatibility facade.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import (Any, Dict, FrozenSet, Mapping, Optional, Protocol, Sequence, Tuple)

import sympy as sp

from .. import dims as dim_registry
from .binding import Binding
from .cache import cached_node_uids
from .precision import AS_SHIPPED, PrecisionProfile, ResolvedPrecision
from .analysis import Analysis, Point
from .fusion import FusedProgram, rebase_analysis
from .analysis_surface import AnalysisProgramSurface
from .layer import Rewrite
from .program_surface import ProgramSurface
from .program import HandedTensor, Program
from .refusal import EngineGap, SpecRefusal
from .traffic import produced_width
from .evaluator import Evaluator
from .dim import (declared_workload, value_of)
# This module and `transforms_workload` are eval's transform composition seam:
# `Deployment.analyze()` is where a walk meets its layout rule, and the
# parallelism input face hands the mesh to that rule. Nothing else under
# `eval/` may import layout (the rule's projection hooks carry the per-rank
# answers back instead).
from ..layout.attention_plan import (
    IndivisibleHeadRepartition,
    legal_cp_degrees,
    replicated_encoders,
)
from ..layout.parallel_config import ParallelConfig
from ..layout.propagation import LayoutPropagation
from .transforms_workload import (
    ENCODE, Parallelism, Phase, Workload,
    splice_sampled_head,
)

# -- the three kinds ------------------------------------------------------

class GraphTransform(Protocol):
    """Changes the NODE SET, and must say how the new nodes relate to the old.

    Returning the graph alone is not enough: every layer computed so far is
    keyed by uid, and after a rewrite those keys refer to nodes the graph no
    longer contains. `Rewrite` is what lets a layer cross: a replacement
    names its members, and a pure insertion is declared as one and gets its
    values through `Layer.with_inserted`. `analysis` is the walk `program`
    was evaluated in, for a rewrite whose condition reads it.
    """

    def rewrite(self, program: AnalysisProgramSurface,
                analysis: Analysis) -> Tuple[
                    AnalysisProgramSurface, Rewrite]: ...


class Annotation(Protocol):
    """Adds a layer keyed by uid, deriving nothing from the graph's edges.

    A weight's dtype follows from its role and the model's quant context; a
    measured latency follows from an external corpus. Neither propagates, so
    neither needs an ordering or a rewrite — they need identity, which is what
    the uid is for.
    """

    def annotate(self, program: ProgramSurface,
                 analysis: Analysis) -> Analysis: ...


# -- the composition site -------------------------------------------------

@dataclass(frozen=True)
class Deployment:
    """A model, a workload, a phase, a mesh, and any graph rewrites.

    Everything that varies between runs, in one object, with `analyze()` as the
    only entry point. The order is fixed and the reason is structural: bindings
    first because a rewrite needs resolved shapes to fuse against, rewrites
    second because an annotation must key on the graph that survived, and
    annotations last.
    """

    program: Program
    workload: Workload = field(default_factory=Workload)
    phase: Phase = field(default_factory=Phase)
    #: The serving mesh. `None` is one rank. `.on(tp=8)` writes this
    #: from the `Parallelism` shorthand.
    config: Optional[ParallelConfig] = None
    fusions: Sequence[GraphTransform] = ()
    annotations: Sequence[Annotation] = ()
    #: Additional run-scoped dimension bindings. These are immutable frames,
    #: not mutations of the evaluator, and intentionally apply after phase
    #: resolution so callers can provide authoritative phase-specific dims.
    bindings: Mapping[str, Any] = field(default_factory=dict)
    #: The precision profile (`precision.PrecisionProfile`): every weight,
    #: edge and cache slot no rule of it selects runs as the model ships.
    #: `None` is `AS_SHIPPED` — any other profile is a claim about a
    #: deployment choice somebody made.
    precision: Optional[PrecisionProfile] = None

    def binding(self) -> Binding:
        """Workload and phase only — the layout rule keeps extents global.

        The language model's phases bind its step (`Phase.bind`) from the
        workload's tokens alone; no media reaches it. The encode
        phase binds the batch and the media axes of the encoder's own inputs
        and nothing of the language model's step: an encoder node that reads
        `s_ctx` has nothing to read.

        Layout scalars that are not cuts come from the mesh
        (`ParallelConfig.layout_binds`). An explicit `with_dims`
        still wins.
        """
        spec = self.program.spec
        with dim_registry.spec_scope(spec.dim_symbols, spec.name):
            out = self.program.base_binding
            out = self.workload.bind(out)
            bindings = dict(self.bindings)
            if self.phase.kind == ENCODE:
                program = self.program.encoding(self.phase.stack)
                for entry in program.walked_inputs.values():
                    # An encoder that runs another's weights walks beside it
                    # (`Stack.reruns`) at no item of that one's: this step is
                    # its own media's.
                    own = entry.stack == self.phase.stack or (
                        entry.per_item_of is not None
                        and program.model_inputs[entry.per_item_of].stack
                        == self.phase.stack)
                    out = out.child_map(
                        entry.media_values(self.media if own else {}))
                # A run-scoped binding of the language model's step is no
                # encoder's: the encode phase binds none of it.
                for name in Phase.step_symbols():
                    bindings.pop(name, None)
            else:
                out = self.phase.bind(out, self.workload)
            if bindings:
                out = out.child_map(bindings)
            if self.config is not None:
                extras = {
                    name: value
                    for name, value in self.config.layout_binds().items()
                    if name not in (self.bindings or {})
                }
                if extras:
                    out = out.child_map(extras)
            return _declared(out)

    def analyze(self) -> Analysis:
        """Bindings, then the walk, then the graph rewrites, then annotations.

        The walk uses `LayoutPropagation`: extents stay global and layout
        rides beside them. Rank-local numbers are derived from layout,
        not by dividing the binding.

        The rewrites come AFTER the walk, which is the opposite of what a graph
        transform usually implies and follows from what a fusion plan declares:
        nothing. The registry carries no cost arithmetic on purpose — a fused
        op's cost is its parts' — so the parts must be evaluated for the fused
        node to have a value at all, and there is no op spec for
        `fused_add_rmsnorm` to evaluate directly. Each layer then crosses with
        its own combine.

        The walk is over the workload's counts as symbols
        (`Workload.symbolic`): a workload of numbers is that walk read at its
        point (`Analysis.at`), so the numbers of every point come from the
        one walk that is every point's, and the walk decides nothing about
        them.
        """
        over, point, free = self._over_counts()
        analysis = over._walk(over.binding())
        return (analysis.at(Point(point, free=free),
                                structure=(FusedProgram,))
                if point else analysis)

    def _over_counts(self) -> Tuple["Deployment", Dict[str, int],
                                    FrozenSet[str]]:
        """This deployment with its workload's counts as symbols
        (`Workload.symbolic`), the point that reads its walk back as this
        one, and the names of the counts the caller states as symbols of
        its own — in the workload, a dim binding or a phase's cache — which
        the point leaves free."""
        stated = (self.workload.batch, self.workload.input_tokens,
                  self.workload.output_tokens, self.workload.s_prefix_cached,
                  self.workload.s_verify, self.phase.cache_len,
                  *self.bindings.values())
        free = frozenset(
            symbol.name for value in stated
            if isinstance(value_of(value), sp.Basic)
            for symbol in value_of(value).free_symbols)
        workload, point = self.workload.symbolic()
        return replace(self, workload=workload), point, free

    # -- the media a step carries -------------------------------------------

    @property
    def media(self) -> Mapping[str, Mapping[str, int]]:
        """`Workload.media`, held to the spec: every name a media input of
        this model, and an input whose items sit inside another's
        (`per_item_of`) given exactly when that one is — a request's crops
        are stated with its images, none included. An input the spec does
        not walk (`unmodeled`) is refused any item, with its reason."""
        media = dict(self.workload.media)
        inputs = self.program.model_inputs
        mixed = sorted(name for name, given in media.items()
                       if isinstance(given, (list, tuple)))
        if mixed:
            # Items of different sizes run packed in one tower call; a walk
            # binds one size per input, and the one call is not expressible
            # in one walk yet.
            raise EngineGap(
                f"{self.program.spec.name}: media {mixed} give items of "
                f"different sizes; one request states one size per input "
                f"here (items of different sizes in one call are not "
                f"modelled yet) — state each size as its own request",
                capability="media.mixed_sizes")
        unknown = sorted(name for name in media
                         if name not in inputs or inputs[name].kind == "tokens")
        if unknown:
            raise ValueError(
                f"{self.program.spec.name}: media {unknown} name no media "
                f"input of this model; its media inputs are "
                f"{sorted(n for n, e in inputs.items() if e.kind != 'tokens')}")
        for name in media:
            parent = inputs[name].per_item_of
            if parent is not None and parent not in media:
                raise ValueError(
                    f"{self.program.spec.name}: media gives {name!r}, whose "
                    f"items belong to each item of {parent!r}, and no "
                    f"{parent!r}; give both")
        for name, entry in inputs.items():
            if entry.per_item_of in media and name not in media:
                raise ValueError(
                    f"{self.program.spec.name}: media gives "
                    f"{entry.per_item_of!r} and not {name!r}, whose items "
                    f"belong to each of its items; state them too "
                    f"({ {a: '<n>' for a in entry.axes if a not in entry.fixed} }"
                    f", 0 when there are none)")
            if entry.unmodeled is not None and name in media:
                values = entry.media_values(media)
                if values[entry.axes[0]]:
                    raise EngineGap(
                        f"{self.program.spec.name}: media gives "
                        f"{values[entry.axes[0]]} item(s) of {name!r}, "
                        f"which the spec declares and the engine does not "
                        f"walk yet: {entry.unmodeled}",
                        capability=f"model_inputs.{name}")
        return media

    def encoders(self) -> Tuple["Deployment", ...]:
        """One encode deployment per encoder stack of the model, with this
        deployment's workload, mesh and weights."""
        return tuple(
            replace(self, phase=Phase(kind=ENCODE, stack=stack.name),
                    fusions=(), annotations=())
            for stack in self.program.stacks if stack.is_encoder)

    def handed_over(self, media: Optional[Mapping[str, Any]] = None
                    ) -> Dict[str, Tuple[HandedTensor, ...]]:
        """What each encoder output the language model reads holds for one
        request carrying `media` (this deployment's when None): one
        `HandedTensor` per tensor, read off that encoder's encode walk at one
        request (`_handed_by`). An encoder none of whose inputs `media` names
        hands over zero rows. Every edge onto a domain's prompt positions
        carries the rows its defining edge does."""
        media = self.media if media is None else media
        out: Dict[str, Tuple[HandedTensor, ...]] = {}
        for stack in {h.stack for h in self.program.handoffs}:
            out.update(_handed_by(self.program, stack, media,
                                  self.precision))
        rows = {h.name: sum(t.rows for t in out[h.name])
                for h in self.program.handoffs}
        for handoff in self.program.handoffs:
            if handoff.defines:
                continue
            (defining,) = [h for h in self.program.handoffs
                           if h.defines and h.domain == handoff.domain]
            for tensor in out[handoff.name]:
                if tensor.rows != rows[defining.name]:
                    raise SpecRefusal(
                        f"{self.program.spec.name}: {handoff.name!r} adds "
                        f"{tensor.rows} rows onto the prompt positions of "
                        f"{handoff.domain!r}, and {defining.name!r} defines "
                        f"{rows[defining.name]} of them",
                        declaration="prompt_slots",
                        fix="an edge with `defines: false` lands on the "
                            "positions its domain's defining edge fills; read "
                            "the encoder output that carries as many rows")
        return out

    def media_tokens(self) -> Dict[str, int]:
        """The prompt positions one request's media fill, per media input
        this deployment's media names: the rows its defining edge hands over
        (`prompt_slots`). An encoder's fact, reported beside its own
        accounting; the language model's step is `input_tokens` and reads
        none of it."""
        if not (self.program.handoffs and self.workload.media):
            return {}
        handed = self.handed_over()
        return {handoff.domain: sum(t.rows for t in handed[handoff.name])
                for handoff in self.program.handoffs
                if handoff.defines and handoff.domain in self.media}

    def checkpoint(self) -> Any:
        """The language model's walk with every encoder walked beside it,
        each in its own encode binding (`Program.CHECKPOINT`): one Analysis
        over every tensor the checkpoint holds, for a question about the
        checkpoint — its tensor names, its stored and resident weights. The
        language model's numbers in it are `analyze()`'s; the encoders run
        on this deployment's media (none by default), so their cost is the
        encode phase's at that media and is no part of the step's."""
        over, point, free = self._over_counts()
        analysis = over._walk(over.binding(), checkpoint=True)
        return (analysis.at(Point(point, free=free),
                            structure=(FusedProgram,))
                if point else analysis)

    def _walk(self, binding: Binding, *, checkpoint: bool = False) -> Analysis:
        spec = self.program.spec
        with dim_registry.spec_scope(spec.dim_symbols, spec.name):
            return self._walk_in_scope(binding, checkpoint=checkpoint)

    def _walk_in_scope(self, binding: Binding, *,
                       checkpoint: bool = False) -> Analysis:
        # A walk is over the workload's counts as symbols: a count given as
        # a number is read at its point after the walk (`analyze`), never
        # walked as one.
        numbers = sorted(
            what for what, count in self.workload.counts().items()
            if not (isinstance(count, sp.Basic) and count.free_symbols)
            and not self.workload.takes_as_number(what))
        if numbers:
            raise TypeError(
                f"a walk of the workload's counts {numbers} as numbers: "
                f"walk them as symbols and read the walk at the point "
                f"(`Deployment.analyze`)")
        program = self.phase.substitute(self.program)
        # The encoders' outputs, as the language model's step reads them:
        # the edges are the graph's, and they carry no rows. Media are the
        # encode phase's own accounting; no step of the language model
        # holds them, whatever the workload's media.
        handed = self.handed_over({}) if self.phase.kind != ENCODE else {}
        if self.workload.logit_positions is not None:
            spliced = splice_sampled_head(program.resolved)
            if spliced is not None:
                program = Program.of(spliced)
        if checkpoint:
            program = program.checkpoint()
        # Joins of whole streams are nodes of the graph the walk prices,
        # like the decode forms above: written before the walk.
        program = program.lowered()
        producers = set()
        for uid in cached_node_uids(program):
            node = program.by_uid(uid)
            producers.add(
                program.output_leaf(node)[0].uid
                if node is not None and node.children else uid)
        parallel = self._layout_parallel(program)
        rule = LayoutPropagation.of(
            parallel, self.phase.kind,
            cached_producers=frozenset(producers),
            encoder_nodes={uid: program.stack_of(program.by_uid(uid))
                           for uid in program.encoder_uids},
            replicated_encoders=replicated_encoders(
                program, parallel, self.phase.kind),
            expert_load=self.workload.ep_load_factor,
            program=program)
        encoder_bindings = (
            {enc.phase.stack: enc.binding() for enc in self.encoders()}
            if checkpoint else {})
        try:
            analysis = Evaluator(
                program,
                precision=ResolvedPrecision(self.profile, program),
                rule=rule,
                workload=self.workload,
                handed=handed,
            ).run(binding, encoder_bindings=encoder_bindings)
        except IndivisibleHeadRepartition as refusal:
            # The degrees this model does take, solved over its walk with
            # no sequence world: the set a picker lists, on the refusal.
            raise refusal.solved(legal_cp_degrees(
                Deployment(self.program).analyze(), rule.parallel)) from None
        for transform in self.fusions:
            program, step = transform.rewrite(program, analysis)
            analysis = rebase_analysis(analysis, program, step)

        for annotation in self.annotations:
            analysis = annotation.annotate(program, analysis)
        return analysis

    # -- variations ------------------------------------------------------

    def _layout_parallel(self, program: Program):
        """The mesh the layout rule uses, valid on its own and for
        `program`."""
        parallel = self.config if self.config is not None else ParallelConfig()
        errors = parallel.validate()
        if errors:
            raise ValueError(
                "layout rule requires a valid deployment: "
                + "; ".join(errors))
        return parallel

    def at(self, **workload: Any) -> "Deployment":
        return replace(self, workload=replace(self.workload, **workload))

    def with_dims(self, **bindings: Any) -> "Deployment":
        """Return a deployment with additional run-scoped dim bindings."""
        return replace(self, bindings={**self.bindings, **bindings})

    def during(self, kind: str, cache_len: Optional[int] = None,
               stack: Optional[str] = None) -> "Deployment":
        return replace(self, phase=Phase(kind=kind, cache_len=cache_len,
                                         stack=stack))

    def on(self, **degrees: Any) -> "Deployment":
        """Shorthand mesh. `on(tp=8)` is every TP world at 8."""
        return replace(self, config=Parallelism(**degrees).as_parallel_config())

    @property
    def profile(self) -> PrecisionProfile:
        """`precision`, as shipped when unset."""
        if self.precision is None:
            return AS_SHIPPED
        return self.precision

    def with_precision(self, profile: PrecisionProfile) -> "Deployment":
        """The same deployment under another precision profile."""
        return replace(self, precision=profile)

    def fused(self, *transforms: GraphTransform) -> "Deployment":
        return replace(self, fusions=tuple(self.fusions) + transforms)


def _declared(binding: Binding) -> Binding:
    """`binding`, with every dim in it held to what a walk can reason about.

    The door, and it is on the ASSEMBLED frame rather than on each route in,
    because the routes are several and a door per route is a door someone
    adds a seventh route beside: `at` writes the workload, `during` the
    phase's cache length, `with_dims` a run-scoped overlay that is applied
    AFTER the phase (so `with_dims(s_ctx=…)` reaches the walk without
    passing any workload check), the encode branch binds an encoder's media
    axes and skips the workload entirely, and the mesh adds its layout
    scalars. Every one of them ends here, so this is the only place that can
    hold all of them.

    What it holds them to is `dim.declared_workload`: a dim bound to an
    expression must be made of symbols that say they are whole counts. A
    bare `Symbol(name)` says nothing, and what it costs is not an error at
    the door but a comparison four screens into the layout algebra that
    cannot be taken — `physical_axis_partition_audit`'s `extent <= 0` on
    `Symbol('S')`, which is how this hole was found.
    """
    for name, value in binding.flat().items():
        declared_workload(value, f"dim {name}")
    return binding


def _handed_by(program: Program, stack: str,
               media: Mapping[str, Mapping[str, Any]],
               precision: Any) -> Dict[str, Tuple[HandedTensor, ...]]:
    """What encoder `stack` hands the language model for one request's
    `media`: the encode walk at one request, its outputs read where the
    language model reads them — a stage's exit, or each element of an
    appended stream — as `rows × width`."""
    own = {name: dict(media[name]) for name, entry
           in program.model_inputs.items()
           if entry.stack == stack and name in media}
    # The items of those the spec does not walk, stated with them.
    own.update({name: dict(media[name]) for name, entry
                in program.model_inputs.items()
                if entry.unmodeled is not None and entry.per_item_of in own
                and name in media})
    analysis = Deployment(
        program, workload=Workload(batch=1, media=own),
        phase=Phase(kind=ENCODE, stack=stack), precision=precision).analyze()
    walked = analysis.program
    out: Dict[str, Tuple[HandedTensor, ...]] = {}
    for handoff in walked.handoffs:
        if handoff.stack != stack:
            continue
        if handoff.stream:
            # A stream no iteration appends to hands nothing over.
            producers = [producer for producer, _state
                         in analysis.appended.get(handoff.name, ())]
        else:
            producers = [analysis.stage_outputs[handoff.name]]
        tensors = []
        for uid, port in producers:
            shape = analysis.shapes.values[uid]
            axes = shape.out if port == "out" else shape.ports[port]
            rows = 1
            for extent in axes[:-1]:
                rows *= int(value_of(extent))
            tensors.append(HandedTensor(
                rows=rows, width=int(value_of(axes[-1])),
                value_bytes=produced_width(
                    walked.by_uid(uid), port, analysis.resolved_precision,
                    walked)))
        out[handoff.name] = tuple(tensors)
    return out
