"""The inner-stream schedule: one owner for readers and writers.

`SpecTreeWalker` answers "what nodes exist"; this module answers "which
execution of which layer's writer does each reader consume". The public
tree fields (`SpecIRTree.stream_reads` / `stream_read_forms` /
`stream_writes`) remain the only stable API.

Contract owned here:

* writer/reader schedule, including looped stacks where authored layer
  numbers name stored layers and the table resolves the execution read;
* undefined or non-writing sources, and sources that are not before the
  reader;
* map/nearest multiplicity — one source for every selected reader, one
  write per selected layer, and every set member a writer;
* `StreamReadRefusal`, so every schedule refusal names `reads_from`.

Edge kinds are closed by `ArchSpec._check_stream_edge_kinds` before the IR
is built; this table consumes that checked contract instead of re-deriving
it. Cross-stack cycles are likewise consumed by `Program.walk_stacks`,
which must combine stream reads with named and appended reads before it
can reject the walk.
"""
from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Tuple

from backend.arch.eval.dim import eval_dim_expr, names_of
from backend.arch.eval.refusal import SpecRefusal
from backend.arch.dim_resolution import config_path_value
from backend.arch.schema.model import (LayerMap, NearestLayer, PassRead,
                                       StreamLayerRef, relative_distance)

from .model_paths import layer_at
from .nodes import (
    BlockMeta, SpecIRTree, STACK_ENTRY, StreamAt,
)


StreamKey = Tuple[Tuple[int, ...], int, str]
WriteKey = Tuple[Tuple[int, ...], int, str]


class StreamSchedule(NamedTuple):
    """The three public stream fields as one construction-time result.

    A `NamedTuple` keeps the existing tuple unpacking contract while giving
    the owner's boundary a named shape.
    """

    reads: Dict[StreamKey, StreamAt]
    forms: Dict[StreamKey, str]
    writes: Dict[WriteKey, int]


def _spans(indices) -> str:
    """`[0, 1, 2, 6, 10]` as `0-2, 6, 10`."""
    out: List[str] = []
    run: List[int] = []
    for i in sorted(set(indices)):
        if run and i != run[-1] + 1:
            out.append(str(run[0]) if len(run) == 1
                       else f"{run[0]}-{run[-1]}")
            run = []
        run.append(i)
    if run:
        out.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
    return ", ".join(out) or "none"


class StreamReadRefusal(SpecRefusal):
    """A reader's `reads_from` the spec writer fixes. `meta` is the block
    invocation whose declaration it names (None when the declaration
    selects no layer)."""

    def __init__(self, message: str, *, fix: str,
                 meta: Optional[BlockMeta] = None) -> None:
        super().__init__(message, declaration="reads_from", fix=fix)
        self.meta = meta


class _StreamTable:
    """`SpecIRTree.stream_reads` / `stream_writes`: which layer's write of an
    inner stream each reading layer reads, as its declaration's `reads_from`
    says, and the node each layer writes it from. Built once with the tree;
    every refusal names the declaration to fix and the layers that write
    the stream. Nothing here looks for a writer by the stream's name: a
    reader's source is the layer, or the set, its declaration names."""

    def __init__(self, resolved, tree: SpecIRTree):
        # The stream table is part of publication, so it consumes the
        # structural tree but must not demand the very stage it is building.
        if tree._construction_stage not in ("structural", "finalized"):
            raise RuntimeError(
                "SpecIRTree is not structural: wire and finalize the tree "
                "before building its stream schedule"
            )
        self.resolved = resolved
        self.spec = resolved.spec
        self.tree = tree
        self.isolated = resolved.site is not None
        # Every layer by position, with its name path (`a/b`) for messages.
        self.names: Dict[Tuple[int, ...], str] = {}
        self.declared: Dict[Tuple[int, ...], set] = {}

        def walk(layers, path, prefix) -> None:
            for index, layer in enumerate(layers or ()):
                here, name = (*path, index), (*prefix, layer.name)
                self.names[here] = "/".join(name)
                self.declared[here] = set(layer.inner_streams)
                walk(layer.layers, here, name)

        walk(self.spec.model, (), ())
        self.inner = set().union(*self.declared.values())
        self.reads: Dict[Tuple[Tuple[int, ...], int, str], StreamAt] = {}
        self.forms: Dict[Tuple[Tuple[int, ...], int, str], str] = {}
        self.writes: Dict[Tuple[Tuple[int, ...], int, str], int] = {}
        # The block invocation each read is declared by.
        self.readers: Dict[Tuple[Tuple[int, ...], int, str], BlockMeta] = {}
        self.depth: Dict[Tuple[int, ...], int] = {}
        # Every layer one declaration selects, over its block invocations.
        self.decl_layers: Dict[Tuple[Tuple[int, ...], Optional[int]],
                               List[int]] = {}

    def build(self):
        self.check_declarations()
        if not self.inner:
            return StreamSchedule({}, {}, {})
        invocations = []
        for meta, roots in self.tree.blocks:
            owner = meta.iteration_owner
            layers = (tuple(meta.layer_indices)
                      if meta.layer_indices is not None
                      else tuple(range(int(meta.count))))
            if layers:
                self.depth[owner] = max(self.depth.get(owner, 0),
                                        max(layers) + 1)
            invocations.append((meta, roots, owner, layers))
        for meta, _roots, _owner, layers in invocations:
            self.decl_layers.setdefault(
                (tuple(meta.layer_path), meta.assignment_index), []).extend(
                    layers)
        for found in self.decl_layers.values():
            found.sort()
        for meta, roots, owner, layers in invocations:
            self.record_writes(meta, roots, owner, layers)
        self.record_seeds()
        for meta, roots, owner, layers in invocations:
            self.record_reads(meta, roots, owner, layers)
        for (stack, layer, name), (source, at) in self.reads.items():
            if (source, at, name) not in self.writes:
                raise StreamReadRefusal(
                    f"layer {layer} of stack {self.names[stack]!r} reads "
                    f"stream {name!r} from layer {at} of stack "
                    f"{self.names[source]!r}, which does not write it",
                    fix=self.writers_fix(source, name),
                    meta=self.readers[(stack, layer, name)])
        return StreamSchedule(self.reads, self.forms, self.writes)

    # -- declarations ------------------------------------------------------

    def declarations(self):
        """`(layer path, assignment index or None, declaration)` for every
        declaration that selects layers."""
        for path in self.names:
            layer = layer_at(self.spec, path)
            if layer.template is not None:
                yield path, None, layer
            for index, assign in enumerate(layer.assignments or ()):
                yield path, index, assign

    def where(self, path, index) -> str:
        return (f"per_layer.assign[{index}] of {self.names[path]!r}"
                if index is not None else f"stack {self.names[path]!r}")

    def check_declarations(self) -> None:
        """A `reads_from` names an inner stream."""
        appended = set(self.spec.stream_names().produced)
        for path, index, decl in self.declarations():
            if not decl.reads_from:
                continue
            where = self.where(path, index)
            for stream in decl.reads_from:
                if stream in appended or stream not in self.inner:
                    raise StreamReadRefusal(
                        f"{where} declares reads_from[{stream!r}], but "
                        f"{stream!r} is not an inner stream",
                        fix=("`reads_from` names the layer an inner stream "
                             "(one a stack declares with neither `carries`, "
                             "`from` nor `read`) is read from; an appended "
                             "stream is read with `read: each` / `read: all` "
                             "/ `read: concat` or named in `inputs:`, and a "
                             "carried stream arrives on the block's first "
                             "input"))

    def declaration(self, meta: BlockMeta):
        layer = layer_at(self.spec, meta.layer_path)
        if meta.assignment_index is not None and layer.assignments:
            return layer.assignments[meta.assignment_index]
        return layer

    # -- writes ------------------------------------------------------------

    def record_writes(self, meta, roots, owner, layers) -> None:
        found: Dict[str, List[int]] = {}

        def publish(stream_out, nodes) -> None:
            by_name = {node.name: node for node in nodes or ()}
            for name, target in stream_out:
                if str(target) in by_name:
                    found.setdefault(name, []).append(by_name[str(target)].uid)

        def visit(nodes) -> None:
            for node in nodes:
                if node.is_component or node.children:
                    visit(node.children)
                    publish(node.stream_out, node.children)

        visit(roots)
        publish(meta.stream_out, roots)
        for name, writes in found.items():
            if name not in self.declared.get(owner, ()):
                continue
            if len(writes) > 1:
                raise StreamReadRefusal(
                    f"template {meta.template_name!r} writes stream {name!r} "
                    f"{len(writes)} times in one layer of stack "
                    f"{self.names[owner]!r}",
                    fix=(f"a layer writes {name!r} once: one component "
                         f"`stream_out`s it from a node"),
                    meta=meta)
            for layer in layers:
                self.writes[(owner, layer, name)] = writes[0]

    def record_seeds(self) -> None:
        """Each inner stream's `seed`: the top-level node of the layer it
        names writes the stream at the stack's entry (`STACK_ENTRY`)."""
        by_path = {tuple(node.layer_path): node
                   for node in self.tree.top_level}
        for owner in self.declared:
            layer = layer_at(self.spec, owner)
            for name, decl in layer.inner_streams.items():
                if decl.seed is None:
                    continue
                (path,) = self.spec.layers_named(owner, decl.seed)
                if path in by_path:
                    self.writes[(owner, STACK_ENTRY, name)] = \
                        by_path[path].uid

    def writers(self, stack, name: str) -> List[int]:
        return sorted(layer for (s, layer, n) in self.writes
                      if s == stack and n == name and layer != STACK_ENTRY)

    def writers_fix(self, stack, name: str) -> str:
        """Which layers of `stack` write `name`, and the config field that
        lists exactly those layers, when the config has one."""
        writers = self.writers(stack, name)
        listed = self.config_lists(writers, self.depth.get(stack, 0))
        return (f"Name a layer that writes {name!r}. In stack "
                f"{self.names[stack]!r} layers {_spans(writers)} write it; "
                f'"i - 1" reads the layer before, and `{{nearest: <set>}}` '
                f"the nearest earlier layer of a set the config lists"
                + (f" — {' or '.join(listed)} lists exactly these layers"
                   if listed else ""))

    def config_lists(self, layers: List[int], depth: int) -> List[str]:
        """The `{nearest: ...}` sets the config spells `layers` with: a list
        of layer numbers equal to them, or a per-layer list whose entries
        equal one value exactly at them. A suggestion for a refusal's fix;
        nothing resolves through it."""
        want = set(layers)
        out: List[str] = []

        def walk(value, path) -> None:
            if isinstance(value, dict):
                for key, child in value.items():
                    walk(child, (*path, str(key)))
                return
            ref = "config." + ".".join(path)
            numbers = ([value] if isinstance(value, int)
                       and not isinstance(value, bool) else value)
            if isinstance(numbers, list) and numbers and all(
                    isinstance(v, int) and not isinstance(v, bool)
                    for v in numbers) and set(numbers) == want:
                out.append(f"`{{nearest: {{from: {ref}}}}}`")
                return
            if isinstance(value, list) and len(value) >= depth > 0:
                head = [str(v) for v in value[:depth]]
                out.extend(
                    f"`{{nearest: {{from: {ref}, is: {v}}}}}`"
                    for v in dict.fromkeys(head)
                    if {i for i, x in enumerate(head) if x == v} == want)

        if want:
            walk(self.resolved.config or {}, ())
        return out

    # -- reads -------------------------------------------------------------

    def record_reads(self, meta, roots, owner, layers) -> None:
        read = set(meta.stream_reads)
        pending = list(roots)
        while pending:
            node = pending.pop()
            read.update(node.stream_reads)
            pending.extend(node.children or ())
        read &= self.inner
        declared = self.declaration(meta).reads_from or {}
        if not layers:
            return
        # A source declared for a stream no component of these layers reads
        # would be wrong without anything noticing.
        for name in sorted(set(declared) - read):
            raise StreamReadRefusal(
                f"{self.where(meta.layer_path, meta.assignment_index)} "
                f"declares reads_from[{name!r}], but template "
                f"{meta.template_name!r} reads no stream {name!r}",
                fix=(f"delete reads_from[{name}], or bind a component that "
                     f"`reads: [{name}]`"),
                meta=meta)
        for name in sorted(read):
            value = declared.get(name)
            if value is None:
                if self.isolated:
                    continue
                stack = owner if name in self.declared[owner] else None
                raise StreamReadRefusal(
                    f"layer {layers[0]} of stack {self.names[owner]!r} runs "
                    f"{meta.template_name!r}, which reads stream {name!r}, "
                    f"and its declaration names no layer it reads it from",
                    fix=(f"write `reads_from: {{{name}: <layer>}}` on the "
                         f"declaration that selects these layers — the layer "
                         f"whose write they read. "
                         + (self.writers_fix(stack, name) if stack is not None
                            else f"{name!r} is declared on another stack: "
                                 f"name it, `{{stack: <stack>, layer: "
                                 f"<layer>}}`")),
                    meta=meta)
            sources = self.sources(meta, owner, name, value)
            for layer in layers:
                key = (owner, layer, name)
                self.reads[key] = self.check_source(
                    meta, owner, layer, name, sources[layer])
                self.forms[key] = self.form(value)
                self.readers[key] = meta

    @staticmethod
    def form(value) -> str:
        """A `reads_from` value as a person reads it."""
        if isinstance(value, NearestLayer):
            return f"nearest {value.nearest}"
        if isinstance(value, StreamLayerRef):
            return f"{value.stack} layer {value.layer}"
        return str(value)

    def schedule(self, path):
        """The executions of the repeated model layer at `path`
        (`ResolvedSpec.execution_schedule`); None for a layer that does not
        repeat. Without a loop every stored layer runs once, at its own
        number."""
        layer = layer_at(self.spec, path)
        if layer.repeat is None or layer.loop is None:
            return None
        return self.resolved.execution_schedule(layer)

    def sources(self, meta, owner, name, value) -> Dict[int, StreamAt]:
        """Each layer of the declaration and the layer its `reads_from`
        names. Every form is a map from reading layer to source: `{map: …}`
        writes it out, and a layer number, `"i - k"`, `{stack, layer}` and
        `{nearest: <set>}` are shorthand for one.

        In a looped stack (`loop:`) the layers a declaration selects are
        executions, and every number a `reads_from` writes is a STORED
        layer: each form names a stored layer relative to the reader's,
        exactly as without a loop, and the reader then reads that layer's
        latest execution before it — or, under `{pass: n}`, its pass-n
        execution (`executions`)."""
        schedule = self.schedule(owner)
        if schedule is None and not isinstance(value, PassRead):
            return self.stored_sources(meta, owner, name, value)
        if schedule is None:
            raise StreamReadRefusal(
                f"{self.where(meta.layer_path, meta.assignment_index)}: "
                f"reads_from[{name!r}] = {{{value}}} names a pass, and stack "
                f"{self.names[owner]!r} declares no `loop:`",
                fix=("`{pass: n}` reads a pass of a looped stack; write the "
                     "layer the reader reads without it"),
                meta=meta)
        return self.executions(meta, owner, name, value, schedule)

    def executions(self, meta, owner, name, value, schedule
                   ) -> Dict[int, StreamAt]:
        """`sources` in a looped stack: per reading execution, the stored
        layer its form names (from the reader's stored layer), then the
        execution of it that is read."""
        pass_ = value.pass_ if isinstance(value, PassRead) else None
        if isinstance(value, PassRead):
            value = (NearestLayer(nearest=value.nearest)
                     if value.nearest is not None else value.layer)
        out: Dict[int, StreamAt] = {}
        readers = self.decl_layers[(tuple(meta.layer_path),
                                    meta.assignment_index)]
        mapped_sources = None
        if isinstance(value, LayerMap):
            # A looped declaration selects executions, while a map's keys are
            # STORED layers. Resolve the map once against every stored layer
            # the declaration covers, then each execution reads the source its
            # own stored layer names. Calling `mapped` per execution made an
            # assignment that covered two stored layers look as though it had
            # selected only the current execution's one.
            stored_layers = sorted({
                schedule.executions[reader].stored for reader in readers})
            mapped_sources = self.mapped(meta, owner, name, value,
                                         stored_layers)
        for reader in readers:
            stored = schedule.executions[reader].stored
            if value is None:
                source = (owner, stored)
            elif isinstance(value, NearestLayer):
                # `nearest` picks each member's execution itself, and
                # answers the nearest one's ordinal.
                out[reader] = (owner, self.nearest(
                    meta, owner, stored, name, value.nearest,
                    pick=lambda m, r=reader: self.pick(
                        meta, owner, name, schedule, m, r, pass_)))
                continue
            elif isinstance(value, StreamLayerRef):
                source = self.point(meta, owner, name, value)
            elif isinstance(value, LayerMap):
                source = mapped_sources[stored]
            else:
                distance = relative_distance(value)
                if distance is None:
                    source = (owner, self.number(meta, name, value))
                else:
                    step = self.number(meta, name, distance)
                    if step < 1:
                        raise StreamReadRefusal(
                            f"reads_from[{name!r}] = {value!r} is not a "
                            f"layer before the reading one",
                            fix='"i - k" reads the layer k before, k >= 1',
                            meta=meta)
                    source = (owner, stored - step)
            stack, at = source
            if stack != owner:
                # Another stack's layer, already its execution (`point`).
                out[reader] = (stack, at)
                continue
            out[reader] = (owner, self.pick(meta, owner, name, schedule, at,
                                            reader, pass_))
        return out

    def pick(self, meta, owner, name, schedule, stored: int, reader: int,
             pass_: Optional[int]) -> int:
        """The execution of stored layer `stored` a reader at ordinal
        `reader` reads: its pass-`pass_` one, else its latest before the
        reader. Refused when there is none; never walked back to another
        pass."""
        if not 0 <= stored < schedule.stored_layers:
            raise StreamReadRefusal(
                f"iteration {reader} of stack {self.names[owner]!r} reads "
                f"stream {name!r} from stored layer {stored}, and the stack "
                f"has stored layers 0..{schedule.stored_layers - 1}",
                fix=self.writers_fix(owner, name), meta=meta)
        at = (schedule.ordinal(stored, pass_) if pass_ is not None
              else schedule.latest_before(stored, reader))
        if at is None or at >= reader:
            what = (f"pass {pass_} of stored layer {stored}"
                    if pass_ is not None
                    else f"an execution of stored layer {stored}")
            raise StreamReadRefusal(
                f"iteration {reader} of stack {self.names[owner]!r} (stored "
                f"layer {schedule.executions[reader].stored}, pass "
                f"{schedule.executions[reader].pass_}) reads stream {name!r} "
                f"from {what}, and there is none before it",
                fix=("a reader reads a write that runs before it: name an "
                     "earlier stored layer, or the pass of it that runs "
                     "first (`{pass: n}`). " + self.writers_fix(owner, name)),
                meta=meta)
        return at

    def stored_sources(self, meta, owner, name, value) -> Dict[int, StreamAt]:
        """`sources` in a stack whose iterations are its stored layers."""
        layers = self.decl_layers[(tuple(meta.layer_path),
                                   meta.assignment_index)]
        if isinstance(value, LayerMap):
            return self.mapped(meta, owner, name, value, layers)
        if isinstance(value, NearestLayer):
            return {layer: (owner, self.nearest(meta, owner, layer, name,
                                                value.nearest))
                    for layer in layers}
        if isinstance(value, StreamLayerRef):
            at = self.point(meta, owner, name, value)
            return {layer: at for layer in layers}
        distance = relative_distance(value)
        if distance is None:
            at = (owner, self.number(meta, name, value))
            return {layer: at for layer in layers}
        step = self.number(meta, name, distance)
        if step < 1:
            raise StreamReadRefusal(
                f"reads_from[{name!r}] = {value!r} is not a layer before the "
                f"reading one",
                fix='"i - k" reads the layer k before, k >= 1', meta=meta)
        return {layer: (owner, layer - step) for layer in layers}

    def mapped(self, meta, owner, name, value: LayerMap,
               layers: List[int]) -> Dict[int, StreamAt]:
        """`{map: …}`: a source for exactly the layers the declaration
        selects — written per layer, or a config list aligned with them.
        With `stack:`, each config entry is a source layer of that other
        stack, not of the reading stack."""
        where = self.where(meta.layer_path, meta.assignment_index)
        if isinstance(value.map, str):
            listed = config_path_value(value.map[len("config."):],
                                       self.resolved.config or {})
            if not isinstance(listed, list) or len(listed) != len(layers) \
                    or not all(isinstance(v, int) and not isinstance(v, bool)
                               for v in listed):
                raise StreamReadRefusal(
                    f"{where}: reads_from[{name!r}] = {{map: {value.map}}} "
                    f"is {listed!r}, not a list of {len(layers)} layer "
                    f"numbers, one per selected layer ({_spans(layers)})",
                    fix=self.writers_fix(owner, name), meta=meta)
            if value.stack is None:
                return {layer: (owner, at) for layer, at in zip(
                    layers, listed, strict=True)}
            return {
                layer: self.point(
                    meta, owner, name,
                    StreamLayerRef(stack=value.stack, layer=str(at)))
                for layer, at in zip(layers, listed, strict=True)
            }
        out = {self.number(meta, name, reader): self.point(
                   meta, owner, name, source)
               for reader, source in value.map.items()}
        missing = sorted(set(layers) - set(out))
        extra = sorted(set(out) - set(layers))
        if missing or extra:
            raise StreamReadRefusal(
                f"{where}: reads_from[{name!r}] maps layers {_spans(out)}, "
                f"and the declaration selects layers {_spans(layers)}"
                + (f"; no source for {_spans(missing)}" if missing else "")
                + (f"; {_spans(extra)} are not selected" if extra else ""),
                fix=("map each selected layer to the layer whose write it "
                     "reads, and no other. " + self.writers_fix(owner, name)),
                meta=meta)
        return out

    def point(self, meta, owner, name, value) -> StreamAt:
        """One source layer: a number of the reader's stack, or
        `{stack, layer}` — another stack's layer, which in a looped stack
        names a STORED layer and reads its last execution (that stack walks
        before the reader's)."""
        if not isinstance(value, StreamLayerRef):
            return (owner, self.number(meta, name, value))
        source, layer = self.other_layer(meta, owner, name, value)
        schedule = self.schedule(source)
        if schedule is None or source == owner:
            return (source, layer)
        if not 0 <= layer < schedule.stored_layers:
            raise StreamReadRefusal(
                f"reads_from[{name!r}] names stored layer {layer} of stack "
                f"{self.names[source]!r}, which has stored layers "
                f"0..{schedule.stored_layers - 1}",
                fix=self.writers_fix(source, name), meta=meta)
        return (source, schedule.ordinals_of(layer)[-1])

    def other_layer(self, meta, owner, name, value) -> StreamAt:
        """`{stack, layer}` as written: the stack and the layer number."""
        source = self.spec.layer_position(value.stack.split("/"))
        if source is None:
            stacks = sorted(self.names[path] for path, names
                            in self.declared.items() if name in names)
            raise StreamReadRefusal(
                f"reads_from[{name!r}] names stack {value.stack!r}, which "
                f"is no model layer",
                fix=(f"name the stack by its path from the top of "
                     f"`model:`; the stacks that declare {name!r}: "
                     f"{stacks}"),
                meta=meta)
        return (source, self.number(meta, name, value.layer))

    def check_source(self, meta, owner, layer, name, found) -> StreamAt:
        """A source declares the stream, lies in its stack, and — in the
        reader's own stack — comes before the reader."""
        source, at = found
        if name not in self.declared.get(source, ()):
            raise StreamReadRefusal(
                f"layer {layer} of stack {self.names[owner]!r} reads stream "
                f"{name!r} from stack {self.names[source]!r}, which does not "
                f"declare it",
                fix=(f"declare `{name}` under the `streams:` of the stack "
                     f"whose layers write it, or name that stack: "
                     f"`{{stack: <stack>, layer: <layer>}}`"),
                meta=meta)
        depth = self.depth.get(source, 0)
        if at == STACK_ENTRY and (source, at, name) in self.writes:
            return (source, at)
        if source == owner and not 0 <= at < layer:
            raise StreamReadRefusal(
                f"layer {layer} of stack {self.names[owner]!r} reads stream "
                f"{name!r} from layer {at}, which is not a layer before it",
                fix=(f"a layer reads a write of an earlier layer of its "
                     f"stack; what a first layer reads before any write is "
                     f"the stream's `seed`, or it is written with a variant "
                     f"that does not read {name!r}. "
                     + self.writers_fix(owner, name)),
                meta=meta)
        if not 0 <= at < depth:
            raise StreamReadRefusal(
                f"layer {layer} of stack {self.names[owner]!r} reads stream "
                f"{name!r} from layer {at} of stack {self.names[source]!r}, "
                f"which has layers 0..{depth - 1}",
                fix=self.writers_fix(source, name), meta=meta)
        return (source, at)

    def nearest(self, meta, owner, layer, name, members, pick=None) -> int:
        """The nearest layer of the declared set before `layer`. Every
        member writes the stream — a set that names a layer that does not
        is a wrong set, whichever member a reader lands on — and nothing
        outside the set is a candidate.

        In a looped stack `layer` and the members are stored layers, and a
        member "writes" in the execution the declaration selects (`pick`:
        its pass-n one, or its latest before the reader); the ordinal of the
        nearest member's is returned. A `full` layer whose later pass runs
        no indexer is no silent member for a reader of its first pass."""
        if name not in self.declared.get(owner, ()):
            raise StreamReadRefusal(
                f"layer {layer} of stack {self.names[owner]!r} reads stream "
                f"{name!r} from the nearest layer of a set, but the stack "
                f"does not declare {name!r}",
                fix=(f"declare `{name}` under the `streams:` of the stack "
                     f"whose layers write it"),
                meta=meta)
        schedule = self.schedule(owner)
        depth = (schedule.stored_layers if schedule is not None
                 else self.depth.get(owner, 0))
        found = sorted(self.resolved._config_list_indices(
            members, depth, base=members.base or 0))
        if pick is not None:
            # A stored layer is in the set when it writes the stream in some
            # pass: a `full` layer whose later pass runs no indexer is still
            # a full layer. Which execution a reader lands on is `pick`'s,
            # and that one must write (`build`'s final check).
            silent = [m for m in found if not any(
                (owner, at, name) in self.writes
                for at in schedule.ordinals_of(m))]
        else:
            silent = [m for m in found if (owner, m, name) not in self.writes]
        if silent:
            raise StreamReadRefusal(
                f"reads_from[{name!r}] = nearest {members}: layers "
                f"{_spans(silent)} of stack {self.names[owner]!r} are in the "
                f"set and do not write {name!r}",
                fix=self.writers_fix(owner, name), meta=meta)
        before = [m for m in found if m < layer]
        if not before:
            raise StreamReadRefusal(
                f"layer {layer} of stack {self.names[owner]!r} reads stream "
                f"{name!r} from the nearest layer of {members} before it, "
                f"and the set has none before it ({_spans(found)})",
                fix=(f"a layer reads a write of an earlier layer of its "
                     f"stack; what a first layer reads before any write is "
                     f"the stream's `seed`, or it is written with a variant "
                     f"that does not read {name!r}. "
                     + self.writers_fix(owner, name)),
                meta=meta)
        return before[-1] if pick is None else pick(before[-1])

    def number(self, meta, name: str, expr: str) -> int:
        value = eval_dim_expr(str(expr), self.resolved.dim_values)
        if names_of(value) or value != int(value):
            raise StreamReadRefusal(
                f"reads_from[{name!r}]: {expr!r} resolves to {value}, not one "
                f"layer number",
                fix=("a `reads_from` value is a layer number — an integer or "
                     'a dim expression of the model\'s dims — "i - k", or '
                     "`{nearest: <set>}`"),
                meta=meta)
        return int(value)
