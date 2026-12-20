"""Post-build IR finalization: wiring, references, ties, and names.

`SpecTreeWalker` owns what nodes exist. This module owns the next stage:
turn that raw node forest into the public tree contract by wiring parents
and uids, resolving in-scope input references, composing checkpoint weight
names, and resolving every declared tie into a uid. The entry points used
by `build.iter_tree` are deliberately re-exported there so the public API
stays unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from backend.arch.ops import OP_REGISTRY, is_identity_source
from backend.arch.op_names import may_only_cover, op_names
from backend.arch.spec_id_compose import compose_weight_name
from backend.arch.schema.guards import (
    _tied_weight_shape, _validate_tied_weight_geometry)

from .nodes import (
    InputRef, PublishedSpecIRTree, SpecIRNode, SpecIRTree,
)
from .stream_table import _StreamTable


@dataclass(frozen=True)
class RawSpecIRTree:
    """Walker output before the public `SpecIRTree` contract exists.

    The wrapped tree is deliberately private. `SpecTreeWalker.build_ir_tree`
    returns this result so a raw walk cannot be handed directly to consumers
    that expect `top_level`, wired parents, resolved references, weight names,
    or the inner-stream schedule.
    """

    _tree: SpecIRTree
    _resolved: Any
    _publication_attempted: bool = field(
        default=False, compare=False, repr=False)

    def finalize(self) -> PublishedSpecIRTree:
        """Run every construction stage and return the public tree.

        Publication is atomic from the caller's perspective: the tree becomes
        `finalized` only after the stream schedule has been built and attached.
        Finalization is one-shot, including a failed attempt: a refusal does
        not publish a reusable half-state. Rebuild the raw walk if the spec
        has been corrected. A stream-table refusal leaves the tree in the
        structural stage, where `Program` and every other public consumer
        reject it, and writes no schedule fields.
        """
        if self._publication_attempted:
            raise RuntimeError(
                "RawSpecIRTree.finalize() is one-shot; this raw tree has "
                "already attempted publication. Build a new RawSpecIRTree "
                "with SpecTreeWalker.build_ir_tree()"
            )
        if self._tree._construction_stage == "finalized":
            raise RuntimeError(
                "RawSpecIRTree.finalize() cannot finalize a SpecIRTree that "
                "is already finalized"
            )
        object.__setattr__(self, "_publication_attempted", True)
        wire_parents_and_uids(self._tree)
        finalize_ir_tree(self._tree)
        try:
            schedule = _StreamTable(self._resolved, self._tree).build()
        except Exception:
            # The schedule is published only when its owner accepts all of
            # it. No caller should observe rows from a refused walk, and the
            # structural stage is the rebuild boundary.
            self._tree.stream_reads.clear()
            self._tree.stream_read_forms.clear()
            self._tree.stream_writes.clear()
            self._tree._construction_stage = "structural"
            raise
        self._tree.stream_reads = schedule.reads
        self._tree.stream_read_forms = schedule.forms
        self._tree.stream_writes = schedule.writes
        self._tree._construction_stage = "finalized"
        return PublishedSpecIRTree._from_finalized(self._tree)


def wire_parents_and_uids(tree: SpecIRTree) -> None:
    """Pre-normalization pass: every node gets `parent` and `uid`.

    These are pure structural facts (don't depend on `resolved_inputs`
    being canonical) so they run before `finalize_ir_tree`
    in `iter_tree`. That lets every `iter_leaves` / `iter_tree`
    consumer derive `display_path` / `local_path` correctly — without
    this, a leaf's parent is None and `display_path` collapses to the
    bare local name.

    Idempotent: deterministic walk order + monotonic uid counter +
    write-through assignment. Safe to call twice (second call rewrites
    identical values).
    """
    uid_counter = [0]

    def _walk(nodes: List["SpecIRNode"], parent: Optional["SpecIRNode"]) -> None:
        for n in nodes:
            n.parent = parent
            n.uid = uid_counter[0]
            uid_counter[0] += 1
            if n.children:
                _walk(n.children, n)

    _walk(tree.top_level, None)
    for _meta, roots in tree.blocks:
        _walk(roots, None)
    # Seed the tree's mutation-time uid allocator so any future
    # `tree.make_node(...)` produces uids that don't collide with the
    # build-time ones above.
    tree._next_uid = uid_counter[0]


def finalize_ir_tree(tree: SpecIRTree) -> None:
    """One-pass per-scope finalization over `inputs_obj`: the walker
    emits each input ref with `src=None` and the producer's nested
    spec_id (pure parent_prefix + local_name) in `external_sid`. This
    pass looks the key up in the per-scope canonical index and sets
    `src=node` + clears `external_sid` for in-scope hits. External /
    cross-block refs that the local index can't resolve keep
    `src=None` with `external_sid` holding the string for downstream
    wrapper-alias / namespace handling. `SpecIRNode.resolved_inputs`
    is a @property derived from inputs_obj, so this single pass
    populates both views.

    `display_path` and the walker-emitted ref keys are now both
    structural / pure-nested — they live in the same id space, no
    denest step needed.

    Per-scope, not flat: spec_ids are template-local and the
    component-scope suffix makes two blocks' `post_attn_add` nodes
    have different canonical spec_ids while sharing the same local
    name. A flat map would last-wins-collide and cross-link the blocks.

    Also populates `weight_name` on weight-bearing leaves by walking
    each leaf's parent chain through `compose_weight_name`. The walk
    requires `parent` to be wired (done by `wire_parents_and_uids`
    before this pass) so display paths survive fusion (set
    at walker emit time, see `build_ir_node`).

    Re-runnable only while the tree is unpublished. Once the tree is
    finalized, this pass refuses to repair it in place: publication is a
    point-in-time contract, not a live re-normalization hook.
    """
    if tree._construction_stage == "finalized":
        raise RuntimeError(
            "finalize_ir_tree() cannot modify an already finalized "
            "SpecIRTree; rebuild and publish a new RawSpecIRTree"
        )

    def _build_scope_index(
        roots: List[SpecIRNode],
    ) -> Dict[str, SpecIRNode]:
        """Per-scope index keyed by both the full display_path and the
        scope-suffix-stripped form. Compute-only primitives carry a
        `__<scope>` suffix on their display_path so cross-component
        local-name collisions disambiguate, but `_resolve_input_ref`
        emits the bare sibling name (`qk_score`, not
        `qk_score__gqa_attention`) — the suffix-stripped key absorbs
        that asymmetry. Siblings within one scope have unique base
        names by construction, so both keys are unambiguous per scope.
        """
        idx: Dict[str, SpecIRNode] = {}

        def _walk(nodes: List[SpecIRNode]) -> None:
            for n in nodes:
                if n.display_path:
                    idx[n.display_path] = n
                    if n.component_scope:
                        suffix = f"__{n.component_scope}"
                        if n.display_path.endswith(suffix):
                            bare = n.display_path[: -len(suffix)]
                            idx.setdefault(bare, n)
                if n.children:
                    _walk(n.children)

        _walk(roots)
        return idx

    def _finalize_scope(
        roots: List[SpecIRNode],
        scope_idx: Dict[str, SpecIRNode],
    ) -> None:
        for n in roots:
            if n.inputs_obj:
                rebuilt: List[InputRef] = []
                for ref in n.inputs_obj:
                    key = (
                        ref.src.display_path if ref.src is not None
                        else ref.external_sid
                    )
                    resolved = scope_idx.get(key)
                    if resolved is not None:
                        rebuilt.append(ref.retarget(
                            src=resolved, external_sid="",
                        ))
                    else:
                        rebuilt.append(ref.retarget(
                            src=None, external_sid=key,
                        ))
                n.inputs_obj = tuple(rebuilt)
            if n.children:
                _finalize_scope(n.children, scope_idx)

    top_idx = _build_scope_index(tree.top_level)
    _finalize_scope(tree.top_level, top_idx)
    for _meta, roots in tree.blocks:
        block_idx = _build_scope_index(roots)
        _finalize_scope(roots, block_idx)

    # Re-wire parent / uid: idempotent for pristine `iter_tree` output,
    # essential for trees mutated by callers that bypass the tree
    # mutation API and synthesize bare SpecIRNodes.
    wire_parents_and_uids(tree)
    # Populate HF weight names on weight-bearing leaves. Done AFTER
    # parent wiring so the walk has a stable chain to follow.
    populate_weight_names(tree)
    # `tied_weight.to` names a model layer. Resolved to a uid once, here,
    # after uids exist, so every consumer asks the uid and none re-reads
    # the config or hunts for a role.
    resolve_tied_weights(tree)
    # `finalize_ir_tree` owns structure, not publication.  `RawSpecIRTree
    # .finalize` fills the stream schedule and is the one place that marks a
    # tree `finalized`.  Re-running on an already-published tree must not
    # demote it while idempotently repairing structure.
    if tree._construction_stage != "finalized":
        tree._construction_stage = "structural"


_TIED_TABLE_READERS = op_names(
    "embedding", "linear",
    covers=may_only_cover(
        "a tied table reader is a weight-bearing op whose stored table the "
        "tie resolver validates by raw axes",
        lambda _name, spec: spec.weight_shape is not None
        and not spec.is_buffer))


def resolve_tied_weights(tree: SpecIRTree) -> None:
    """Set `tied_to_uid` on every node whose `tied_to` names a layer in
    the model list, by the scope the schema gives the name
    (`ModelSpec` validation): an earlier top-level layer, else an earlier
    sibling in the tied layer's group. A graph node has no model-list path
    of its own; the block invocation that contains it does, so its tie names
    the one earlier top-level layer whose stored weight it reuses. A name is
    not an address — a group's layer may share its name with a model-root
    layer — so the target is found by `layer_path`. A name no scope declares
    is a spec error."""
    by_path = {tuple(n.layer_path): n for n in tree.top_level
               if n.layer_path}

    def _walk(nodes: List[SpecIRNode]):
        for n in nodes:
            yield n
            yield from _walk(n.children or [])

    block_paths: Dict[int, Tuple[int, ...]] = {}
    for meta, block_roots in tree.blocks:
        invocation = tuple(meta.layer_path)
        for root in block_roots:
            for node in _walk([root]):
                block_paths.setdefault(node.uid, invocation)

    def target_of(node: SpecIRNode) -> Optional[SpecIRNode]:
        path = tuple(node.layer_path)
        if not path:
            invocation = block_paths.get(node.uid)
            matches = [candidate for candidate in tree.top_level
                       if invocation is not None
                       and tuple(candidate.layer_path) < invocation
                       and candidate.name == node.tied_to]
            if len(matches) == 1:
                return matches[0]
            return None
        scopes = [((), path[:1])]
        if len(path) > 1:
            scopes.append((path[:-1], path[-1:]))
        for scope, before in scopes:
            for at, candidate in by_path.items():
                if (at[:-1] == scope and at[-1:] < before
                        and candidate.name == node.tied_to):
                    return candidate
        return None

    def validate_geometry(node: SpecIRNode, target: SpecIRNode) -> None:
        own_shape = _tied_weight_shape(
            node.op, node.declaration, node.dims_raw, node.dim_raw,
            node.shape_raw)
        target_shape = _tied_weight_shape(
            target.op, target.declaration, target.dims_raw, target.dim_raw,
            target.shape_raw)
        _validate_tied_weight_geometry(
            node.display_path, target.display_path, own_shape, target_shape)

    roots = list(tree.top_level)
    for _meta, block_roots in tree.blocks:
        roots.extend(block_roots)
    tied: List[SpecIRNode] = (_tie_template_calls(tree, _walk)
                              + _tie_group_ops(tree, _walk)
                              + _tie_shared_modules(_walk(roots)))
    # After the shared modules: a later pass's split pieces are tied in
    # their own graph first, and only its holders pair with the owner's.
    tied += _tie_loop_passes(tree, _walk)
    for node in _walk(roots):
        if node.tied_to is None or node.tied_to_uid is not None:
            continue
        target = target_of(node)
        if target is None:
            raise ValueError(
                f"{node.display_path}: `tied_weight.to: {node.tied_to}` names "
                f"no earlier top-level layer and no earlier sibling in its "
                f"group; the model list declares "
                f"{sorted(n.name for n in by_path.values())}")
        if node.op == "embedding" and target.op != "embedding":
            raise ValueError(
                f"{node.display_path}: an embedding may tie only to an "
                f"earlier `op: embedding`, not {target.display_path}'s "
                f"`op: {target.op}`")
        if node.op == "linear" and target.op not in _TIED_TABLE_READERS:
            raise ValueError(
                f"{node.display_path}: a tied output head may reuse an "
                f"embedding or linear table, not {target.display_path}'s "
                f"`op: {target.op}`")
        validate_geometry(node, target)
        node.tied_to_uid = target.uid
        tied.append(node)
    # A target that is itself tied at this binding (its conditional tie is
    # on) does not own the weight; the reader reads its owner's.
    owner_of = {node.uid: node.tied_to_uid for node in tied}
    for node in tied:
        seen = {node.uid}
        while node.tied_to_uid in owner_of:
            if node.tied_to_uid in seen:
                raise ValueError(
                    f"{node.display_path}: `tied_weight` chain loops")
            seen.add(node.tied_to_uid)
            node.tied_to_uid = owner_of[node.tied_to_uid]


def _tie_shared_modules(nodes) -> List[SpecIRNode]:
    """`module:` says where a node's weight lives in the checkpoint, so
    weight-holding siblings at one address are ONE stored tensor: the
    parameter stored there (an identity source), which the others run and
    read as a tied head reads its table (absorbed MLA's per-head GEMMs at
    `kv_b_proj`). An address with no such parameter, or two, is refused.

    A shared `module:` address IS the declaration of a split at load, and
    nothing else declares one: each reader runs a piece of the stored tensor
    in a layout of its own (its declared weight), a weight the framework
    builds when it loads the checkpoint (vLLM `split_kv_b_proj`, sglang
    `w_kc` / `w_vc`), not the stored tensor itself. The tie records it
    (`SpecIRNode.split_at_load`), and a reader streams the piece at the
    format the deployment holds pieces at
    (`ResolvedPrecision.load_split_format`).

    That is what distinguishes it from `tied_weight:` (a tied LM head, an
    MTP head reading the LM head): there the reader names another LAYER
    whose tensor it streams whole and as stored — one tensor, two readers,
    no copy. Here siblings name one checkpoint ADDRESS and split it. The
    two are not interchangeable, and the address form is held to its one
    meaning. Two or more readers, refused here, where the address is read:
    one reader splits nothing, and a GEMM that runs the whole tensor cannot
    hide behind a shared `module:` — it is a `tied_weight:`. Their declared
    weights must also partition the stored tensor; that needs the resolved
    dims and the ops' weight templates (`projections.ir_to_leaf`, which
    imports this module), so `Program.read_aliases` — the first reader of a
    tie, before any walk prices it — refuses pieces that do not sum to it."""
    tied: List[SpecIRNode] = []
    for parent in nodes:
        at: Dict[str, List[SpecIRNode]] = {}
        for child in parent.children or ():
            if child.module_name is not None and _holds_weight(child):
                at.setdefault(child.module_name, []).append(child)
        for module, sharing in at.items():
            if len(sharing) == 1:
                continue
            held = [n for n in sharing if is_identity_source(n.op)]
            if len(held) != 1:
                raise ValueError(
                    f"{parent.display_path}: {[n.name for n in sharing]} store "
                    f"at module {module!r}, one tensor, which {len(held)} "
                    f"stored parameters there declare (one must)")
            (owner,) = held
            pieces = [node for node in sharing
                      if node is not owner and node.tied_to_uid is None]
            if len(pieces) < 2:
                raise ValueError(
                    f"{parent.display_path}: {[n.name for n in pieces]} "
                    f"share module {module!r} with the parameter "
                    f"{owner.name!r} stored there. A shared `module:` "
                    f"address declares a split of that tensor at load into "
                    f"pieces, and one reader splits nothing: a node that "
                    f"runs the stored tensor (or reads part of it in place) "
                    f"declares `tied_weight:`.")
            for node in pieces:
                node.tied_to, node.tied_to_uid = owner.name, owner.uid
                node.split_at_load = True
                node.split_of = owner.uid
                tied.append(node)
    return tied


def _tie_loop_passes(tree: SpecIRTree, walk) -> List[SpecIRNode]:
    """A looped stack's later pass runs the stored layer's weights
    (`BlockMeta.loop_owner`): each of its holders — a leaf that would store
    a tensor and is not already tied in its own graph — reads the owner
    pass's holder at the same checkpoint address (`checkpoint_module` when
    the leaf stores beside the stack, else `weight_name` relative to the
    layer) with the same storage contract and resolved geometry, whole. The
    two passes may reach that tensor through different ops — a norm in one
    form, a parameter-vector reader in another — as long as they store and
    cut it identically. A split piece is
    not a holder: it is tied to its graph's holder, which is tied here, and
    the chain collapse takes it on to the owner's (`split_of` keeps the
    graph's own).

    A pass's graph may differ from the pass-1 form: a later pass can be the
    first one that reads a controller the source's first pass skips. That
    first reading pass owns the stored tensor, and every later pass ties to
    it exactly as it would have tied to a pass-1 holder. No pass adds a
    second copy; the pass-1 invocation still owns the stored LAYER for
    layer-count pages."""
    by_declaration = {meta.declaration: roots
                      for meta, roots in tree.blocks if meta.pass_ == 1}
    tied: List[SpecIRNode] = []
    extra_holders: Dict[Tuple[Tuple[int, ...], Optional[int], str],
                        Dict[str, Tuple[SpecIRNode, int]]] = {}
    for meta, roots in tree.blocks:
        if meta.loop_owner is None:
            continue
        held: Dict[str, SpecIRNode] = {}

        def address(node: SpecIRNode) -> str:
            """A leaf's checkpoint address inside this stack.

            The address is the checkpoint tensor's module path relative to
            the stack: the node's module plus its stored weight suffix. A
            sibling bank has no module segment of its own — its exact indexed
            module is `checkpoint_module`. An indexed bank's two passes can
            select different index sets, so their shared address is the bank
            prefix before the final index segment; a flat bank is one module
            and that module is the address.
            """
            if node.checkpoint_module is not None:
                if node.checkpoint_flat:
                    return node.checkpoint_module
                return node.checkpoint_module.rsplit(".", 1)[0]
            suffix = (node.tensor_suffix or {}).get(".weight", "")
            if not suffix and node.declaration is not None:
                suffix = (getattr(node.declaration, "weight_tensor_suffix",
                                  "") or "")
            return f"{node.weight_name}{suffix}"

        for node in walk(by_declaration[meta.loop_owner]):
            if _holds_weight(node) and node.tied_to_uid is None:
                key = address(node)
                if key in held:
                    raise ValueError(
                        f"{node.display_path}: two weights of one layer store "
                        f"at {key!r}")
                held[key] = node
        extras = extra_holders.setdefault(meta.loop_owner, {})
        for node in walk(roots):
            if not _holds_weight(node) or node.tied_to_uid is not None:
                continue
            key = address(node)
            owner = held.get(key)
            if owner is not None and (owner.stored_contract()
                                      != node.stored_contract()):
                raise ValueError(
                    f"{node.display_path}: pass {meta.pass_} of a looped "
                    f"stack reads the stored layer's weight at "
                    f"{key!r}, and its pass-1 invocation "
                    f"({meta.loop_owner_label or meta.loop_owner[2]}) holds "
                    "a weight stored otherwise. A later pass runs the "
                    "stored layer's weights and adds none.")
            if owner is None:
                held_extra = extras.get(key)
                if held_extra is not None:
                    extra_owner, owner_pass = held_extra
                    if extra_owner.stored_contract() != node.stored_contract():
                        raise ValueError(
                            f"{node.display_path}: passes "
                            f"{owner_pass} and {meta.pass_} of a "
                            f"looped stack read the stored layer's weight "
                            f"at {key!r} with different storage contracts")
                    node.tied_to, node.tied_to_uid = (
                        extra_owner.name, extra_owner.uid)
                    tied.append(node)
                    continue
                # The first pass that reads this address owns it. The
                # checkpoint has one tensor there; validation against the
                # file decides whether that tensor exists.
                extras[key] = (node, meta.pass_)
                continue
            node.tied_to, node.tied_to_uid = owner.name, owner.uid
            tied.append(node)
    return tied


def _holds_weight(node: SpecIRNode) -> bool:
    """Whether a leaf's op may store a weight: a registered op that
    declares one (`OpSpec.has_weight`), or a spec-scoped custom op that
    declares one (`weight_shape`, or parameters beyond the zero default).
    A component holds none of its own."""
    spec = OP_REGISTRY.get(node.op or "")
    if spec is not None:
        return not node.children and spec.has_weight()
    declaration = node.declaration
    if declaration is not None and hasattr(declaration, "weight_shape"):
        params = str(getattr(declaration, "params", "0") or "0").strip()
        weight_shape = getattr(declaration, "weight_shape", None)
        return (not node.children
                and (bool(weight_shape)
                     or params not in ("", "0", "0.0")))
    return not node.children


def _tie_group_ops(tree: SpecIRTree, walk) -> List[SpecIRNode]:
    """A call of a group (`ModelLayer.call`): each weight-holding leaf of
    its op layers reads the leaf at the same place in the called group —
    the loader wrote the call out as that group, so the places agree (its
    template calls are tied as calls, `_tie_template_calls`)."""
    def ops(at: Tuple[int, ...]) -> Dict[Tuple[int, ...], List[SpecIRNode]]:
        out: Dict[Tuple[int, ...], List[SpecIRNode]] = {}
        for node in tree.top_level:
            where = tuple(node.layer_path or ())
            if where[:len(at)] == at and len(where) > len(at):
                out.setdefault(where[len(at):], []).append(node)
        return out
    tied: List[SpecIRNode] = []
    for path, target in tree.group_ties.items():
        theirs = ops(target)
        for place, nodes in ops(path).items():
            for node, owner in zip(walk(nodes), walk(theirs[place]),
                                   strict=True):
                if _holds_weight(owner):
                    node.tied_to, node.tied_to_uid = owner.name, owner.uid
                    tied.append(node)
    return tied


def _tie_template_calls(tree: SpecIRTree, walk) -> List[SpecIRNode]:
    """A call of a template call (`BlockMeta.tied_to`, from
    `ModelLayer.call`): each weight-holding leaf reads the leaf at the same
    place in the called one — the same template, so the same nodes in the
    same order."""
    by_path = {(meta.layer_path, meta.assignment_index): roots
               for meta, roots in tree.blocks}
    tied: List[SpecIRNode] = []
    for meta, roots in tree.blocks:
        if meta.tied_to is None:
            continue
        theirs = by_path[(meta.tied_to_path, meta.assignment_index)]
        for node, target in zip(walk(roots), walk(theirs), strict=True):
            if _holds_weight(target):
                node.tied_to, node.tied_to_uid = meta.tied_to, target.uid
                tied.append(node)
    return tied


def populate_weight_names(tree: SpecIRTree) -> None:
    """For every leaf, walk the parent chain top-down and accumulate
    `weight_name` via `compose_weight_name`. The leaf's value is
    stored on `ir.weight_name`; intermediate-node values are not
    persisted (only `compose_tensor_name` consumes the leaf form).

    Component invocations and intermediate non-leaf nodes are skipped
    (no on-disk weight). `compose_tensor_name` decides whether the
    leaf actually has a `.weight` / `.bias` suffix; this pass just
    establishes the base name so its op-suffix logic stays trivial.
    """
    def _walk(nodes: List[SpecIRNode]) -> None:
        for n in nodes:
            chain: List[SpecIRNode] = []
            cur: Optional[SpecIRNode] = n
            while cur is not None:
                chain.append(cur)
                cur = cur.parent
            chain.reverse()
            wn = ""
            for link in chain:
                # The checkpoint's path is built from the segments the
                # checkpoint has modules for, under the names IT uses. A node
                # contributing nothing is skipped; the leaves below it hang
                # off whatever is above.
                if link.module_name is None:
                    continue
                wn = compose_weight_name(wn, link.module_name)
            n.weight_name = wn
            if n.children:
                _walk(n.children)

    _walk(tree.top_level)
    for _meta, roots in tree.blocks:
        _walk(roots)
