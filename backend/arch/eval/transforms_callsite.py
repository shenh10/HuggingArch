"""Call-site and isolated-component analysis ownership.

This module owns projection of a component invocation into a `CallSite`, the
one-stage spec produced by isolating that call, and the isolated analysis
pipeline built on the deployment owner.  It does not import the compatibility
facade.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import (Any, Dict, List,
                    Mapping, Optional, Tuple)

import sympy as sp

from ..block_synthesis import binding_of
from ..schema import (BlockGraph, GraphNode, ModelLayer, StreamSpec)
from .formats import FormatPolicy, Formats
from .op_ref import StreamLaw
from .program import Program, Stack
from .storage import module_path
from .dim import (eval_dim_expr, expr_of,
                  names_of, value_of)
from ..loader import ResolvedSpec
from .transforms_deployment import Deployment
from .transforms_workload import DECODE, ENCODE, PREFILL


# -- isolating one component ---------------------------------------------
#
# `CallSite` / `isolate_resolved` / `analyze_isolated` assemble a one-stage
# `Deployment` for a component outside its model. Projecting the result into
# a report is the presentation package's (`projection.result.project_model`
# and friends), which composes on top of this module.

@dataclass(frozen=True)
class CallSite:
    """One call of a component in a model, as the model makes it.

    Isolating a component lifts its graph out of the block that calls it,
    and the call supplies what the graph alone does not have. Where its
    tensors live in the checkpoint (`layers.X.attn.`), the role it holds
    there (`attention`) and the checkpoint's saved formats (`quant_context`
    and native dtype): a quant rule reads all three — a role picks the
    scheme, and an override is keyed on the on-disk name (DeepSeek-V4 keeps
    `attn.compressor.wkv` BF16 inside an FP8 attention). What it is handed
    (`formals`), the frame it is called from (`frame`) and the `dims:` the
    call itself binds (`binds`): the model's walk at that call, which is the
    only place a formal has a shape.

    The call itself is the last fact, and the one the cache needs: a
    component's `cache:` declaration belongs to the node that invokes it,
    which is where the walk records the recurrent state and where
    `eval.cache` finds what the component keeps. An isolated spec therefore
    runs the component the way a model block does — one node calling it,
    with the call's own `dims:` — in the block `block` names.

    A call is a component call node of the model's graph or a stage running
    a block template. Every call of a model is listed by `calls`; a site is
    one of them, chosen by `of`.
    """

    address: str
    role: Optional[str]
    stack: str
    #: The checkpoint's saved formats; None for the host spec's own.
    formats: Optional[FormatPolicy]
    #: The model whose checkpoint this is.
    model_id: Optional[str] = None
    #: Whether the component is the one the model calls here (True), or
    #: takes the place of the component called here (False).
    invoked: bool = True
    #: The component called here. `isolate_resolved` sets it to the one it
    #: isolates.
    component: Optional[str] = None
    #: The kind of encoder stack the call sits in (`vision`, `audio`), whose
    #: cache lives one forward pass (`Stack.is_encoder`); None on the
    #: backbone or a head, whose cache persists.
    encoder: Optional[str] = None
    #: The call's address in the model: the block invocation
    #: (`Program.blocks` ordinal) and the call node's path in it —
    #: `3/self_attn`; a stage running the template is the ordinal alone,
    #: a call outside every block `/path`.
    call: str = ""
    #: The block invocation (`Program.blocks` ordinal) the call runs in;
    #: None for a call outside every block.
    invocation: Optional[int] = None
    #: The call node's path in its block (`SpecIRNode.display_path`); ""
    #: for a stage, which runs the template itself.
    path: str = ""
    #: The call in words: the stack, its layers, the node's path.
    label: str = ""
    #: What the call hands the component in each phase the model's walk
    #: makes it (`prefill`, `decode`; an encoder's call `encode`), one
    #: tensor per formal, in order: each
    #: axis an expression in the model's dims and the workload's symbols
    #: (`B`, `s_ctx`), read off that walk at the call (`Analysis.shapes` of
    #: the call node, `Analysis.stage_inputs` of a stage). The isolated walk
    #: values them in its own frame.
    handed: Tuple[Tuple[str, Tuple[Tuple[Any, ...], ...]], ...] = ()
    #: Per phase, the element of each appended stream a stage call read
    #: (`read: each`; `Analysis.stage_elements`) — a tensor another stack
    #: appended, which no isolation of the call produces — by stream name,
    #: every axis an expression the isolated walk values in its own frame.
    handed_elements: Tuple[Tuple[str, Tuple[Tuple[str, Tuple[Any, ...]],
                                            ...]], ...] = ()
    #: The phase the isolated walk runs, whose tensors `formals` are;
    #: `Phase.substitute` sets decode.
    phase: str = PREFILL
    #: The frame the call is made from, as far as it differs from the
    #: model's: the dims its layer variant (`assignments[].dims`) and its
    #: enclosing calls rebind, at the values the model's walk bound there.
    frame: Tuple[Tuple[str, Any], ...] = ()
    #: The call's own `dims:` as the spec writes them, in the calling
    #: frame's symbols (`n_heads: n_kv_heads`).
    binds: Tuple[Tuple[str, str], ...] = ()
    #: The call's own `params:` as the spec writes them — the slot bindings
    #: of a component call written inline (`attn: {op: csa2_attention,
    #: params: {compressor: …}}`). Empty for a call through a `<param>`
    #: placeholder, whose bindings live in the synthesized component its
    #: `component` names instead. The isolated walk rebuilds the call and
    #: must re-apply them: without them the component's `<param>` ops stay
    #: unbound.
    params: Tuple[Tuple[str, str], ...] = ()
    #: The model's declarations of the inner streams the called component
    #: reads at this call (`_read_stream_declarations`), by stream name. A
    #: read stream is handed over by the call like a formal is, so it is
    #: the calling model's fact: a component benched inside another host
    #: (a drop-in) reads its streams as its own model declares them. Not
    #: hashed: a declaration is a schema object.
    streams: Tuple[Tuple[str, Any], ...] = field(default=(), hash=False)
    #: Per phase, the inner streams the call's layers read
    #: (`Program.block_stream_reads`), each with the cache law it carries
    #: there (`StreamLaw`; None where it carries none), by stream name: the
    #: law the layer that publishes it states (`Analysis.stream_laws`), as
    #: the model hands it to the call with the tensor.
    handed_streams: Tuple[Tuple[str, Tuple[Tuple[str, Optional[StreamLaw]],
                                           ...]], ...] = ()
    #: An encoder's call is sized by its encoder's media: the axes a caller
    #: gives (`ModelInputSpec.axes` the config does not fix) and those the
    #: config fixes, at their values. Empty for a call no encoder makes.
    media_axes: Tuple[str, ...] = ()
    media_fixed: Tuple[Tuple[str, int], ...] = ()

    def dims_in(self, resolved: Any) -> Dict[str, Any]:
        """The dims this call is made under in model `resolved`: the
        model's, with the call's frame (`frame`) over them — what its
        isolation is resolved at (`isolate_resolved`), before the call's
        own `dims:` (`binds`), which its walk binds at the call node."""
        return {**resolved.dim_values, **dict(self.frame)}

    @staticmethod
    def stage_call(invocation: int) -> str:
        """The address of the call a stage makes: the block invocation
        (`Program.blocks` ordinal) it runs, alone."""
        return str(invocation)

    @property
    def is_stage(self) -> bool:
        """Whether the call is a stage running a block template (a layer),
        not a component call node inside one."""
        return self.invocation is not None and not self.path

    @property
    def block(self) -> str:
        """The block an isolated spec runs this call in: one node, invoking
        `component`, the stage's only template. A site that does not yet
        name its component has no such block (`isolate_resolved` names it)."""
        if self.component is None:
            raise ValueError(
                "this call site names no component, so it runs in no block; "
                "isolate_resolved sets the component it isolates")
        return f"{self.component}_site"

    @property
    def formals(self) -> Tuple[Tuple[Any, ...], ...]:
        """What the call hands the component in `phase`."""
        handed = dict(self.handed)
        if self.phase not in handed and ENCODE in handed:
            raise ValueError(
                f"{self.call or 'this call site'} is a call of encoder stack "
                f"{self.stack!r}, made in its encode phase, where it is "
                f"handed {self._described(handed[ENCODE])} — sized by the "
                f"media's own axes {list(self.media_axes)}; a language-model "
                f"step makes no call of an encoder. Evaluate it in its encode "
                f"phase with those axes given")
        if self.phase not in handed:
            raise ValueError(
                f"{self.call or 'this call site'} hands {self.component!r} "
                f"nothing at {self.phase}: the model's {self.phase} walk does "
                f"not make this call")
        return handed[self.phase]

    @property
    def stream_laws(self) -> Dict[str, Optional[StreamLaw]]:
        """The inner streams the call reads in `phase`, each with the cache
        law it carries there (`handed_streams`)."""
        return dict(dict(self.handed_streams).get(self.phase, ()))

    @property
    def elements(self) -> Dict[str, Tuple[Any, ...]]:
        """The appended streams' elements the call read in `phase`
        (`handed_elements`)."""
        return dict(dict(self.handed_elements).get(self.phase, ()))

    def encoding(self, media: Optional[Mapping[str, Any]]
                 ) -> Tuple["CallSite", Dict[str, int]]:
        """This encoder call as its encode phase makes it, at the media
        sizes `media` gives (`media_axes`, each a whole number): the site
        whose formals are the encode walk's, and the dims an isolated walk
        of it binds — the given axes and the ones the config fixes. A call
        no encoder makes, or media that miss an axis or name another, is
        refused with the axes it takes."""
        if ENCODE not in dict(self.handed):
            raise ValueError(
                f"{self.call or 'this call site'} is no encoder's call; it "
                f"is evaluated at a language-model step, not with media")
        given = dict(media or {})
        missing = [axis for axis in self.media_axes if axis not in given]
        unknown = sorted(set(given) - set(self.media_axes))
        bad = sorted(axis for axis, value in given.items()
                     if isinstance(value, bool) or not isinstance(value, int)
                     or value < 0)
        if missing or unknown or bad:
            raise ValueError(
                f"{self.call or 'this call site'} is a call of encoder stack "
                f"{self.stack!r}, evaluated in its encode phase at the "
                f"media's own sizes: give {list(self.media_axes)} as whole "
                f"numbers"
                + (f" (missing {missing})" if missing else "")
                + (f" (unknown {unknown})" if unknown else "")
                + (f" (not whole numbers: {bad})" if bad else ""))
        return (replace(self, phase=ENCODE),
                {**given, **dict(self.media_fixed)})

    def stream_reads(self, resolved: Any) -> Dict[str, Any]:
        """The declarations of the model-wide streams the component reads at
        this call: all the stack the call runs in tells its isolation,
        besides an encoder's (`encoder`). The component the model calls
        here reads them as the calling model declares them (`streams`),
        whichever host it is evaluated in. A foreign component taking the
        call's place reads the host's: the call's own `params:` decide
        which components its `<param>` slots resolve to — a shared-KV
        consumer reads `compress_kv` only under the binding that reads
        it — and the foreign one has no claim on them."""
        if self.invoked:
            return dict(self.streams)
        return _read_stream_declarations(
            resolved, self.component, self.stack,
            # A foreign component taking the call's place has no claim on
            # the called component's slot bindings.
            params=dict(self.params) if self.invoked else None)

    @classmethod
    def of(cls, resolved: Any, component: str, call: Optional[str] = None,
           model_id: Optional[str] = None) -> "CallSite":
        """The call of `component` in model `resolved` that `call` names.

        `call` is one of `calls(resolved)`. When it calls another component,
        `component` takes that one's place there: what the call hands over
        is still the model's. Without `call`, the component's only call;
        a component the model calls more than once, or not at all, has no
        call to read its formals from until the caller names one."""
        calls = cls.calls(resolved)
        if call is not None:
            found = next((site for site in calls if site.call == call), None)
            if found is None:
                raise ValueError(
                    f"{resolved.spec.name}: no call {call!r}. Its calls: "
                    + "; ".join(f"{site.call} ({site.component}, "
                                f"{site.label})" for site in calls))
            if not binding_of(resolved.spec, found.component, component):
                # The component takes the place of the one called here: the
                # call's slot bindings belong to the component that holds
                # them, and the foreign one has no claim on them.
                found = replace(found, component=component, invoked=False,
                                params=())
            return replace(found, model_id=model_id)
        own = [site for site in calls
               if binding_of(resolved.spec, site.component, component)]
        if len(own) == 1:
            return replace(own[0], model_id=model_id)
        if not own:
            raise ValueError(
                f"{resolved.spec.name} does not call {component!r}, so "
                f"nothing hands it a tensor. Name the call it takes the "
                f"place of (`call`)")
        raise ValueError(
            f"{resolved.spec.name} calls {component!r} {len(own)} times; "
            f"name the call to evaluate it at (`call`): "
            + "; ".join(site.described() for site in own))

    @property
    def handed_where_made(self) -> Tuple[Tuple[Any, ...], ...]:
        """What the call hands over in the phase that makes it: a prefill
        step's for the language model's calls, the encode phase's for an
        encoder's."""
        handed = dict(self.handed)
        return handed.get(PREFILL, handed.get(ENCODE, ()))

    @property
    def where_made(self) -> "CallSite":
        """This call in the phase that makes it: an encoder's in its encode
        phase, the language model's as it is."""
        return replace(self, phase=ENCODE) if self.encoder is not None else self

    @staticmethod
    def _described(formals: Tuple[Tuple[Any, ...], ...]) -> str:
        return ", ".join("[" + ", ".join(str(axis) for axis in formal) + "]"
                         for formal in formals)

    def described(self) -> str:
        """The call, where it is and what it hands over, as a message
        lists it: `3/self_attn (backbone · layers 3–60 · self_attn)
        [B, s_ctx, d_model]`."""
        return (f"{self.call} ({self.label}) "
                f"{self._described(self.handed_where_made)}")

    @classmethod
    def calls(cls, resolved: Any) -> Tuple["CallSite", ...]:
        """Every call model `resolved` makes: each stage, and each component
        call node of a block that has layers, with what the model's prefill
        and decode walks hand it there. Memoized on the resolution, like
        its IR."""
        if resolved._call_sites_cache is not None:
            return resolved._call_sites_cache
        base = Deployment(Program.of(resolved)).at(batch=1, input_tokens=1)
        steps = {phase: base.during(phase) for phase in (PREFILL, DECODE)}
        walks = {phase: step.analyze() for phase, step in steps.items()}
        # An encoder's calls are made in its own phase: each encoder's
        # encode walk (with no media item, so what it hands a call is an
        # expression in its media axes).
        encodes = tuple(encode.analyze() for encode in base.encoders())
        analysis = walks[PREFILL]
        program = analysis.program
        formats = Formats.of(program).saved
        encoders = {stack.name: stack.aux_kind for stack in program.stacks
                    if stack.is_encoder}
        # Each encoder's media axes, which its calls are sized by: the ones
        # a request gives, and the ones the config fixes.
        media_axes: Dict[str, List[str]] = {}
        media_fixed: Dict[str, List[Tuple[str, int]]] = {}
        for entry in program.model_inputs.values():
            if entry.stack is None or entry.unmodeled is not None:
                continue
            media_axes.setdefault(entry.stack, []).extend(
                axis for axis in entry.axes if axis not in entry.fixed)
            media_fixed.setdefault(entry.stack, []).extend(
                (axis, int(value_of(value))) for axis, value
                in entry.fixed.items())
        # Each walk's tensors at each call, by where the call is: a phase
        # rebinds components to their decode forms, so its nodes are not
        # the prefill program's.
        tensors: Dict[str, Dict[Tuple[Optional[int], str], Any]] = {}
        for phase, walk in (*walks.items(),
                            *((ENCODE, encode) for encode in encodes)):
            at = tensors.setdefault(phase, {})
            at.update(((index, ""), formals)
                      for index, formals in walk.stage_inputs.items())
            for node in walk.program.nodes():
                shape = walk.shapes.values.get(node.uid)
                if node.is_component and shape is not None:
                    at[(walk.program.block_of(node.uid),
                        node.display_path)] = shape.ins
        # The dims each walk bound at a node, the encoders' in their walks.
        node_dims: Dict[int, Any] = dict(analysis.node_dims.values)
        for encode in encodes:
            node_dims.update(encode.node_dims.values)
        model_dims = set(resolved.dim_values)

        def producer_dims(walk: Any, formal: Tuple[Any, ...],
                          reference: Any) -> Dict[Any, Any]:
            """What the nodes that bound the names `formal` reads, and the
            walk's own binding does not, bound them to — the spec's text, or,
            for a value the engine bound with no text behind it, the value
            half the walk holds for it there (`node_dims`) — as a
            substitution in the names the call's frame binds. Each name is looked for upstream from the producers
            `reference` names, through their own inputs, to the node that
            binds it (a `pad_rows` keeps the `temporal` its `patchify`
            bound). A name its producers bind differently is left out —
            nothing says which one the call reads."""
            free = {name for axis in formal for name in names_of(axis)}
            # What the walk binds everywhere — the model's dims, the
            # workload, the phase — the isolated walk binds too.
            names_in_scope = model_dims | set(walk.binding.flat())
            free -= names_in_scope
            found: Dict[str, set] = {}
            pending = [source.occurrence.uid
                       for _iteration, sources in reference.table
                       for source in sources]
            seen: set = set()
            while pending and free - set(found):
                uid = pending.pop()
                if uid in seen:
                    continue
                seen.add(uid)
                bound = walk.node_dims.values.get(uid) or {}
                node = walk.program.by_uid(uid)
                raw = {name: str(text)
                       for name, text in node.dims_raw.items()}
                if node.dim_raw is not None or node.dim is not None:
                    raw["dim"] = str(node.dim_raw or node.dim)
                for name in free & set(bound):
                    found.setdefault(name, set()).add(
                        raw[name] if name in raw
                        else str(value_of(bound[name])))
                if walk.input_references.covers(uid):
                    pending.extend(
                        source.occurrence.uid
                        for i in range(walk.input_references.arity[uid])
                        for _iteration, sources
                        in walk.input_references.at(uid, i).table
                        for source in sources)
            symbols = {name: sp.Symbol(name) for name in names_in_scope}
            return {sp.Symbol(name): eval_dim_expr(texts.pop(), symbols)
                    for name, texts in found.items() if len(texts) == 1}

        # Each walk's producer dims at each call, by where the call is.
        given: Dict[str, Dict[Tuple[Optional[int], str], Any]] = {}
        for phase, walk in (*walks.items(),
                            *((ENCODE, encode) for encode in encodes)):
            at = given.setdefault(phase, {})
            for index, references in walk.stage_references.items():
                at[(index, "")] = tuple(
                    producer_dims(walk, formal, reference)
                    for formal, reference in zip(
                        walk.stage_inputs[index], references, strict=True))
            for node in walk.program.nodes():
                shape = walk.shapes.values.get(node.uid)
                if (node.is_component and shape is not None
                        and walk.input_references.covers(node.uid)):
                    at[(walk.program.block_of(node.uid),
                        node.display_path)] = tuple(
                        producer_dims(walk, formal,
                                      walk.input_references.at(node.uid, i))
                        for i, formal in enumerate(shape.ins))

        def handed(index: Optional[int], path: str):
            # A name a formal's producer bound on its own node means nothing
            # in the callee's frame (where `dim` is the callee's own): the
            # call hands the formal with it written out as the producer
            # bound it.
            return tuple(
                (phase, tuple(
                    tuple(expr_of(axis).xreplace(local)
                          if isinstance(expr_of(axis), sp.Basic)
                          else expr_of(axis) for axis in formal)
                    for formal, local in zip(
                        at[(index, path)],
                        given[phase].get((index, path))
                        or tuple({} for _ in at[(index, path)]),
                        strict=True)))
                for phase, at in tensors.items() if (index, path) in at)

        def handed_elements(index: int):
            return tuple(
                (phase, tuple(sorted(
                    (name, tuple(expr_of(axis) for axis in axes))
                    for name, axes in walk.stage_elements[index].items())))
                for phase, walk in (*walks.items(),
                                    *((ENCODE, encode) for encode in encodes))
                if index in walk.stage_elements)

        def stream_law(walk: Any, name: str, producer: int
                       ) -> Optional[StreamLaw]:
            """The law stream `name` carries out of `producer`, as the node
            that stated it binds its dims: those it declares, and those its
            frame — the layer variant and every enclosing call — rebinds, at
            the values the walk bound there; a declared one as the
            expression it is, with the frame's names written out."""
            if producer not in walk.stream_laws:
                return None
            uid, cached = walk.stream_laws[producer]
            if uid is None:
                return StreamLaw(stream=name, op=None, cached=cached, dims=(),
                                 node=walk.program.by_uid(producer).display_path)
            node = walk.program.by_uid(uid)
            bound = walk.node_dims.values[uid]
            index = walk.program.block_of(uid)
            rebound = (set(walk.program.blocks[index].dim_overrides)
                       if index is not None else set())
            caller = node.parent
            while caller is not None:
                rebound |= set(caller.dims)
                if caller.dim is not None or caller.dim_raw is not None:
                    rebound.add("dim")
                caller = caller.parent
            frame = {dim: value_of(bound[dim]) for dim in sorted(rebound)
                     if dim in bound}
            written = {sp.Symbol(dim): value for dim, value in frame.items()}
            declared = set(node.dims_raw) | (
                {"dim"} if node.dim is not None or node.dim_raw is not None
                else set())
            stated = {dim: expr_of(bound[dim]).xreplace(written)
                      if isinstance(expr_of(bound[dim]), sp.Basic)
                      else expr_of(bound[dim])
                      for dim in sorted(declared) if dim in bound}
            return StreamLaw(stream=name, op=node.op, cached=cached,
                             node=node.display_path,
                             dims=tuple({**frame, **stated}.items()))

        def handed_streams(index: int):
            # An encoder's block reads its streams in its own encode walk.
            at: Dict[str, Dict[str, Optional[StreamLaw]]] = {}
            for phase, walk in (*walks.items(),
                                *((ENCODE, encode) for encode in encodes)):
                for name, producers in walk.program.block_stream_reads(
                        index).items():
                    at.setdefault(phase, {})[name] = stream_law(
                        walk, name, producers[0])
            return tuple((phase, tuple(sorted(laws.items())))
                         for phase, laws in at.items())

        out: List[CallSite] = []
        for index, template in enumerate(program.blocks):
            if template.count == 0:
                continue
            stack = program.stack_of_block(index)
            meta = template.meta
            out.append(cls(
                address=template.checkpoint_prefix,
                role=resolved.spec.get_block(meta.template_name).role,
                stack=stack, formats=formats, component=meta.template_name,
                encoder=encoders.get(stack), call=cls.stage_call(index),
                media_axes=tuple(media_axes.get(stack, ())),
                media_fixed=tuple(media_fixed.get(stack, ())),
                invocation=index, label=_layers_label(stack, meta),
                handed=handed(index, ""),
                handed_elements=handed_elements(index),
                handed_streams=handed_streams(index),
                streams=tuple(sorted(_read_stream_declarations(
                    resolved, meta.template_name, stack).items())),
                frame=tuple(sorted(
                    (name, value_of(value))
                    for name, value in template.dim_overrides.items()))))
        for node in program.nodes():
            if not node.is_component:
                continue
            index = program.block_of(node.uid)
            meta = program.blocks[index].meta if index is not None else None
            if index is not None and program.blocks[index].count == 0:
                continue
            stack = program.stack_of(node)
            path = module_path(node, program.checkpoint_prefix(node))
            # The calling frame: the layer variant's rebinding, and each
            # enclosing call's `dims:`, at the values the walk bound where
            # the call is made — its caller's frame, or the block's.
            block = program.blocks[index] if index is not None else None
            rebound = set(block.dim_overrides) if block is not None else set()
            caller = node.parent
            while caller is not None:
                rebound |= set(caller.dims)
                if caller.dim is not None or caller.dim_raw is not None:
                    rebound.add("dim")
                caller = caller.parent
            if node.parent is not None:
                bound = node_dims[node.parent.uid]
            else:
                bound = block.dim_overrides if block is not None else {}
            own = {name: str(node.dims_raw.get(name, value))
                   for name, value in node.dims.items()}
            if node.dim_raw is not None or node.dim is not None:
                own["dim"] = str(node.dim_raw or node.dim)
            out.append(cls(
                address=f"{path}." if path else "", role=node.role,
                stack=stack, formats=formats, component=node.op,
                encoder=encoders.get(stack),
                media_axes=tuple(media_axes.get(stack, ())),
                media_fixed=tuple(media_fixed.get(stack, ())),
                call=(f"{index}/{node.display_path}" if index is not None
                      else f"/{node.display_path}"),
                invocation=index, path=node.display_path,
                label=(_layers_label(stack, meta) if meta is not None
                       else Stack.display_name(stack))
                + f" · {node.display_path}",
                handed=handed(index, node.display_path),
                handed_streams=(handed_streams(index) if index is not None
                                else ()),
                frame=tuple(sorted((name, value_of(bound[name]))
                                   for name in rebound)),
                binds=tuple(sorted(own.items())),
                params=node.call_params,
                streams=tuple(sorted(_read_stream_declarations(
                    resolved, node.op, stack,
                    params=dict(node.call_params)).items()))))
        resolved._call_sites_cache = tuple(out)
        return resolved._call_sites_cache


def _layers_label(stack: str, meta: Any) -> str:
    """The layers a block invocation runs at, in its stack: `backbone ·
    layers 3–60`; a few at most when they do not run contiguously."""
    if meta.loop_gate:
        return f"{Stack.display_name(stack)} · loop gate"
    layers = sorted(meta.layer_numbers)
    passed = f" · pass {meta.pass_}" if meta.pass_ > 1 else ""
    if len(layers) == 1:
        span = f"layer {layers[0]}"
    elif layers == list(range(layers[0], layers[-1] + 1)):
        span = f"layers {layers[0]}–{layers[-1]}"
    elif len(layers) <= 4:
        span = "layers " + ", ".join(str(n) for n in layers)
    else:
        span = (f"{len(layers)} layers {layers[0]}, {layers[1]}, …, "
                f"{layers[-1]}")
    return f"{Stack.display_name(stack)} · {span}{passed}"


def isolate_resolved(resolved: Any, template: str,
                     dim_overrides: Optional[Dict[str, Any]] = None,
                     site: Optional[CallSite] = None):
    """Run one block/component as a one-stage model, same library and dims.

    `project_block` and cache isolation share this so a component is not
    wrapped two different ways. The stage is a block holding one node that
    calls the component (`CallSite.block`), as a model block calls it, so
    what the component declares on its invocation — its cache, its recurrent
    state — enters the program the way it does in the model. `site` is the
    model's call it runs at (`CallSite.of`; the component's only call when
    None): its tensors take that address, role and checkpoint formats, so
    they price as they do inside that model; the isolation is made from the
    call's frame (`CallSite.frame`) with the call's own `dims:`
    (`CallSite.binds`), and the stage receives what the call hands the
    component (`CallSite.formals`), as a model receives its inputs.
    """

    site = site if site is not None else CallSite.of(resolved, template)
    if (site.invoked and site.component != template
            and binding_of(resolved.spec, site.component, template)):
        # The model's binding of `template` at this call is a synthesized
        # specialization: its slot bindings live in the name
        # (`csa2_attention__compressor-…`). Isolating the bare component
        # here would leave its `<param>` ops unbound.
        template = site.component
    site = replace(site, component=template)
    dims = site.dims_in(resolved)
    for name, value in (dim_overrides or {}).items():
        dims[name] = (eval_dim_expr(str(value), dims)
                      if isinstance(value, str) else value)
    spec = resolved.spec
    body = spec.get_block(template)
    if not site.invoked and body.open_slots:
        raise ValueError(
            f"{site.call} calls another component, and {template!r} leaves "
            f"its slots {body.open_slots} to its caller: a call of another "
            f"component fills none of them. Evaluate {template!r} at one of "
            f"the model's own calls of it")
    taken = set(spec.all_block_names())
    if site.block in taken:
        raise ValueError(
            f"isolating {template!r}: the spec already has a block or "
            f"component named {site.block!r}")
    inputs = list(body.inputs)
    if len(inputs) != len(site.formals):
        raise ValueError(
            f"isolating {template!r} at {site.described()}: the call hands "
            f"over {len(site.formals)} tensors and {template!r} takes "
            f"{len(inputs)} ({inputs})")
    binds = dict(site.binds)
    call = BlockGraph(
        inputs=inputs,
        input_kinds=(list(body.input_kinds)
                     if body.input_kinds is not None else None),
        graph={template: GraphNode(op=template, inputs=inputs,
                                   role=site.role, module=None,
                                   dim=binds.pop("dim", None), dims=binds,
                                   # The model's own call of the component
                                   # keeps its slot bindings; a foreign
                                   # component taking the call's place has
                                   # no claim on them.
                                   params=(dict(site.params)
                                           if site.invoked else {}))},
        outputs=[template])
    # The model-wide streams the component reads come from producers outside
    # the isolation. The stage declares them as the model does, so the walk
    # binds the reads, and the evaluator seeds them at their declared shape
    # (`Evaluator._isolated_stream`).
    # A stack that declares streams is a repeated one; the isolation is one
    # iteration of it.
    # A stream's `seed` names a layer of the model's stack that writes it at
    # the stack's entry; the isolation's one layer is never that one, and
    # the evaluator seeds the read itself, so the declaration drops it.
    reads = {stream: decl.model_copy(update={"seed": None})
             for stream, decl in site.stream_reads(resolved).items()}
    # An appended stream's element the call read (`read: each`) was appended
    # by another stack: the stage takes it at the shape the model handed the
    # call, as it takes its formals.
    for stream, axes in site.elements.items():
        reads.setdefault(stream, StreamSpec(
            shape=[str(axis) for axis in axes]))
    name = site.stack or template
    if name in inputs:
        raise ValueError(
            f"isolating {template!r}: its formal {name!r} names the stage")
    stage = ModelLayer(name=name, template=site.block, inputs=inputs,
                       **({"repeat": "1", "streams": reads} if reads else {}))
    if site.encoder is not None:
        # An encoder's call keeps its encoder stack: that is what says its
        # cache lives one forward pass and nothing reads it later.
        stage = ModelLayer(name=site.stack, group=True,
                           aux_kind=site.encoder, layers=[stage])
    isolated_spec = spec.model_copy(update={
        "model": [stage],
        # What the stage receives is the call's (`Program.model_inputs`
        # reads `site.formals`), not the host's model inputs.
        "model_inputs": {},
        "blocks": {**(spec.blocks or {}), site.block: call},
    })
    return ResolvedSpec(isolated_spec, dims, resolved.config,
                        dict(resolved.view_values), site=site,
                        declared_by=resolved.declared_by,
                        checkpoint=resolved.checkpoint)


def _read_stream_declarations(resolved: Any, template: str,
                               stack: Optional[str] = None,
                               params: Optional[Dict[str, str]] = None
                               ) -> Dict[str, Any]:
    """The host spec's declarations of the inner streams `template` reads,
    itself or through a component it calls: the declaring stack's, and of
    two stacks declaring one name, the one the call site runs in.

    `params` is the call's own slot bindings: a `<param>` op resolves
    through them (over the graph's declared defaults), the same frame the
    walk's `_build_frame` pushes — a bare parameterized component read
    through no binding would report the union of nothing its slots read."""
    spec = resolved.spec
    declared: Dict[str, Dict[Tuple[str, ...], Any]] = {}
    for (path, name), decl in spec.stream_names().inner.items():
        declared.setdefault(name, {})[path] = decl
    graphs = {**(spec.components or {}), **(spec.blocks or {})}
    out: Dict[str, Any] = {}
    seen: set = set()
    pending = [(template, dict(params or {}))]
    while pending:
        name, bindings = pending.pop()
        graph = graphs.get(name)
        if graph is None:
            continue
        frame = {pname: str(pspec.default)
                 for pname, pspec in (graph.params or {}).items()
                 if pspec.default is not None}
        frame.update(bindings)
        key = (name, tuple(sorted(frame.items())))
        if key in seen:
            continue
        seen.add(key)
        for stream in graph.reads or ():
            found = declared.get(stream, {})
            if len(found) > 1:
                found = {path: decl for path, decl in found.items()
                         if path[-1] == stack}
            if len(found) == 1:
                (out[stream],) = found.values()
        for node in graph.graph.values():
            op = node.op
            if (isinstance(op, str) and op.startswith("<")
                    and op.endswith(">")):
                op = frame.get(op[1:-1])
            if op:
                forwarded = {}
                for k, v in (node.params or {}).items():
                    sv = str(v)
                    if sv.startswith("<") and sv.endswith(">"):
                        sv = frame.get(sv[1:-1], sv)
                    forwarded[k] = sv
                pending.append((op, forwarded))
    return out


def analyze_isolated(resolved: Any, template: str,
                     dim_overrides: Optional[Dict[str, Any]] = None,
                     site: Optional[CallSite] = None, *, batch: int = 1,
                     input_tokens: int = 1, phase: str = "prefill",
                     precision: Any = None):
    """Evaluate one component as a one-stage model.

    Cache isolation and axiom checks share this so they do not each
    construct a `Deployment`; `project_block` uses the same isolated
    pipeline rather than wrapping the stage in the whole-model report path.
    `get_block` runs first: a name the spec does not have must raise before
    the walk.
    """
    resolved.spec.get_block(template)
    deployment = Deployment(Program.of(
        isolate_resolved(resolved, template, dim_overrides, site)
    ), precision=precision).at(batch=batch, input_tokens=input_tokens)
    if phase != "prefill":
        deployment = deployment.during(phase)
    return deployment.analyze()
