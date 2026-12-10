"""Conv1d, Mamba-2, gated-delta, and declared-recurrence layout handlers."""
from __future__ import annotations

from typing import (TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple)

if TYPE_CHECKING:
    from .propagation import LayoutPropagation

from backend.arch.eval.dim import require_equal, value_of

from .axis_use import AXIS_USE, RECURRENT, custom_axis_use
from .edge import EdgeState
from .geometry import geometry_from_dim_map
from .layout import aligned, axis_fully_replicated, paired_heads


def recurrence(
        rule: LayoutPropagation, node: Any, states: List[Optional[Any]],
        in_shapes: Sequence[Any],
        ) -> Tuple[List[Any], Any]:
    """The recurrent family's law, read off the op's own declaration.

    A recurrence cannot be cut along the axes it streams its state over, so
    this holds whole every axis the declaration tags `recurrent`, on every
    operand that carries it. How many operands there are, what rank each
    has and where those axes sit is the declaration's to say — its operand
    shapes name each axis, `axis_use` tags them, and the two are checked
    against each other at load, on both declaration kinds
    (`ops_base.unnamed_label_gap`) — not this law's to assume. The law
    that assumed three rank-4 operands with the state axis last placed
    GLA's q/k/v recurrence and refused, mid-walk, every declaration shaped
    otherwise.

    Every operand the declaration names must arrive, with its shape: this
    law's answer is "each tagged axis whole on every operand carrying it",
    and an operand that is not there is one it can neither hold nor price a
    gather on — not a cheaper answer, no answer. Operands naming the same
    axis are required to agree on it: on a tagged axis each is gathered
    first and the walk prices each gather, so what they agree on is the
    gathered form; on any other axis they must arrive agreeing
    (`rule.align` refuses otherwise). Extents must agree as declared.

    The PRODUCT is not this law's to assume either. Where each output axis
    comes from is the op's DimMap — the same correspondence the walk used
    for its extents — so the product is that map applied to the placements
    (`geometry.geometry_from_dim_map`): an axis the output keeps follows
    the operand it comes from, and an axis the op MAKES (`axis_replace`'s
    `out_key`) is whole, because nothing cut an axis that did not exist
    upstream. Copying operand 0's layout instead was right only for
    `preserve` declarations and silently placed every other kind — a
    replaced axis inheriting the cut of the axis it replaced, a contracted
    last axis claiming the operand's own width instead of the one the
    contraction leaves. What the law does own about the product is the FORM
    of an axis it required several operands to agree on: agreement admits
    any uncut form, so an uncut product axis is stated uncut rather than in
    whichever operand's form the map happened to name.
    """
    spec = rule.declaration(node)
    uses = custom_axis_use(spec)
    operands = spec.operand_shapes
    if len(states) != len(operands):
        raise ValueError(
            f"{node.display_path}: {node.op!r} receives {len(states)} "
            f"inputs and declares {len(operands)} operand(s)")
    missing = [index for index, state in enumerate(states) if state is None]
    if missing:
        raise ValueError(
            f"{node.display_path}: {node.op!r} is a recurrence over all "
            f"{len(operands)} of its operands and operand(s) {missing} "
            "arrived with no layout; this law holds every tagged axis whole "
            "on every operand carrying it, and an operand that is not here "
            "is one it can neither hold nor price a gather on")
    if len(in_shapes) != len(operands) \
            or any(shape is None for shape in in_shapes):
        raise ValueError(
            f"{node.display_path}: {node.op!r} declares {len(operands)} "
            f"operand(s) and got {len(in_shapes)} input shape(s); operands "
            "naming one axis must agree on its extent, which is a question "
            "about shapes that arrived")

    required = []
    for index, (need, labels) in enumerate(zip(states, operands, strict=True)):
        if len(need.layout) != len(labels):
            raise ValueError(
                f"{node.display_path}: operand {index} of {node.op!r} "
                f"arrives at rank {len(need.layout)}; its declaration names "
                f"{len(labels)} axes {[str(one) for one in labels]}")
        for axis, label in enumerate(labels):
            use = uses.get(str(label))
            if use is not None and use.category == RECURRENT:
                need = rule.whole_axis(
                    node, need, axis, use, f"{label} (recurrent)")
        required.append(need)

    anchor: Dict[str, Tuple[int, int]] = {}
    for index, labels in enumerate(operands):
        for axis, label in enumerate(labels):
            key = str(label)
            first = anchor.setdefault(key, (index, axis))
            if first == (index, axis):
                continue
            rule.align(node, required[first[0]].layout[first[1]],
                       required[index].layout[axis], key)
            left, right = in_shapes[first[0]], in_shapes[index]
            require_equal(
                right[axis], left[first[1]],
                lambda at, key=key, left=left, right=right, axis=axis,
                first=first: ValueError(
                    f"{node.display_path}: {key} extents do not agree: "
                    f"{at(value_of(left[first[1]]))} and "
                    f"{at(value_of(right[axis]))}"))

    if any(need.workload != required[0].workload for need in required[1:]):
        raise ValueError(
            f"{node.display_path}: {node.op!r} mixed routed and "
            "token-domain workload evidence")
    required, product = geometry_from_dim_map(rule, node, required, in_shapes)
    # An axis several operands carry is one this law required them to AGREE
    # on, and agreement here is blind to the form (`layout.aligned` passes
    # structural equality OR both sides uncut), so the product must be
    # stated in the one form that means uncut — otherwise which operand the
    # DimMap happened to name leaks into the answer. GLA's q carries its
    # `d_head` as the `Segmented` sum its rope/nope concat left, its v as a
    # plain `Replicated`: both uncut, and the product's channel axis is the
    # v width, so recording q's segments on it would be provenance no
    # operand gave it (and `Replicated -> Segmented` is no lowering, so the
    # direction is not free). A segment injection is the OPERAND's fact;
    # `required` keeps it untouched.
    layout = tuple(rule.replicated() if axis_fully_replicated(axis) else axis
                   for axis in product.layout)
    return required, EdgeState(layout, None, required[0].workload)


def gated_delta_rule(
        rule: LayoutPropagation, node: Any, states: List[Optional[Any]],
        in_shapes: Sequence[Any],
        ) -> Tuple[List[Any], Any]:
    """Grouped Q/K heads update an independently owned V-head state."""
    if len(states) != 5 or any(state is None for state in states):
        raise ValueError(
            f"{node.display_path}: gated_delta_rule expects Q, K, V, "
            "decay, and beta inputs")
    query, key, value, decay, beta = states
    if any(len(state.layout) != 4 for state in (query, key, value)) \
            or len(decay.layout) not in (1, 3, 4) \
            or len(beta.layout) != 3:
        raise ValueError(
            f"{node.display_path}: gated_delta_rule expects three "
            "rank-4 tensors, a rank-1/rank-3/rank-4 decay, and "
            "rank-3 beta")
    if len(in_shapes) != 5 \
            or any(shape is None for shape in in_shapes) \
            or any(len(shape) != 4 for shape in in_shapes[:3]) \
            or len(in_shapes[3]) not in (1, 3, 4) \
            or len(in_shapes[4]) != 3:
        raise ValueError(
            f"{node.display_path}: gated_delta_rule input shapes do "
            "not match its five-port contract")

    # What the kernel consumes: the recurrence runs along the whole sequence
    # and holds the whole key width in its state, so those axes are gathered
    # (the walk prices it). The laws below hold between the tensors as
    # consumed, not as they arrive — under CP the short conv has already
    # gathered Q/K/V's sequence while the decay and beta arrive in blocks.
    uses = AXIS_USE["gated_delta_rule"]
    required = list(states)
    for index in (0, 1, 2):
        required[index] = rule.whole_axis(
            node, required[index], 2, uses["s_ctx"],
            "s_ctx (recurrent order)")
    for index in (0, 1):
        required[index] = rule.whole_axis(
            node, required[index], 3, uses["d_lin_k_head"],
            "d_lin_k_head (recurrent state)")
    if len(required[3].layout) == 4:
        required[3] = rule.whole_axis(
            node, required[3], 2, uses["s_ctx"],
            "s_ctx (recurrent decay order)")
        required[3] = rule.whole_axis(
            node, required[3], 3, uses["d_lin_k_head"],
            "d_lin_k_head (recurrent decay state)")
    elif len(required[3].layout) == 3:
        required[3] = rule.whole_axis(
            node, required[3], 1, uses["s_ctx"],
            "s_ctx (recurrent decay order)")
    required[4] = rule.whole_axis(
        node, required[4], 1, uses["s_ctx"],
        "s_ctx (recurrent beta order)")
    query, key, value, decay, beta = required

    for axis, label in ((0, "B"), (1, "key heads"),
                        (2, "s_ctx"), (3, "d_lin_k_head")):
        aligned(
            query.layout[axis], key.layout[axis],
            where=node.display_path, what=label)
        require_equal(
            in_shapes[0][axis], in_shapes[1][axis],
            lambda at, label=label: ValueError(
                f"{node.display_path}: Q/K {label} extents disagree"))
    aligned(query.layout[0], value.layout[0],
            where=node.display_path, what="B")
    aligned(query.layout[2], value.layout[2],
            where=node.display_path, what="s_ctx")
    value_heads = int(value_of(in_shapes[2][1]))
    key_heads = int(value_of(in_shapes[0][1]))
    paired_heads(
        value.layout[1], query.layout[1], value_heads, key_heads,
        where=node.display_path)

    if len(decay.layout) == 4:
        aligned(value.layout[0], decay.layout[0],
                where=node.display_path, what="decay batch")
        aligned(value.layout[1], decay.layout[1],
                where=node.display_path, what="decay value heads")
        aligned(value.layout[2], decay.layout[2],
                where=node.display_path, what="decay sequence")
        aligned(query.layout[3], decay.layout[3],
                where=node.display_path, what="decay key width")
        if int(value_of(in_shapes[3][1])) != value_heads:
            raise ValueError(
                f"{node.display_path}: decay head extent does not "
                "match V heads")
        if int(value_of(in_shapes[3][3])) != int(
                value_of(in_shapes[0][3])):
            raise ValueError(
                f"{node.display_path}: decay width does not match "
                "Q/K key width")
    else:
        aligned(value.layout[1], decay.layout[-1],
                where=node.display_path, what="decay value heads")
        if int(value_of(in_shapes[3][-1])) != value_heads:
            raise ValueError(
                f"{node.display_path}: decay head extent does not "
                "match V heads")
        if len(decay.layout) == 3:
            aligned(value.layout[0], decay.layout[0],
                    where=node.display_path, what="decay batch")
            aligned(value.layout[2], decay.layout[1],
                    where=node.display_path, what="decay sequence")
    aligned(value.layout[1], beta.layout[2],
            where=node.display_path, what="beta value heads")
    aligned(value.layout[0], beta.layout[0],
            where=node.display_path, what="beta batch")
    aligned(value.layout[2], beta.layout[1],
            where=node.display_path, what="beta sequence")
    if int(value_of(in_shapes[4][2])) != value_heads:
        raise ValueError(
            f"{node.display_path}: beta head extent does not match "
            "V heads")
    if any(state.value is not None for state in states):
        raise ValueError(
            f"{node.display_path}: gated_delta_rule inputs must be "
            "complete before recurrent execution")
    if any(state.workload != value.workload for state in states):
        raise ValueError(
            f"{node.display_path}: gated_delta_rule mixed routed and "
            "token-domain workload evidence")

    return required, EdgeState(
        value.layout, None, value.workload, value.provenance)


def headwise_gate(
        rule: LayoutPropagation, node: Any, states: List[Optional[Any]],
        in_shapes: Sequence[Any],
        ) -> Tuple[List[Any], Any]:
    """Broadcast a `[B, S, H]` scalar gate over `[B, H, S, D]`."""
    del rule
    if len(states) != 2 or any(state is None for state in states):
        raise ValueError(
            f"{node.display_path}: headwise gate expects attention and "
            "gate inputs")
    attention, gate = states
    if len(attention.layout) != 4 or len(gate.layout) != 3:
        raise ValueError(
            f"{node.display_path}: headwise gate expects rank-4 "
            "attention and rank-3 gate")
    if len(in_shapes) != 2 or any(shape is None for shape in in_shapes) \
            or len(in_shapes[0]) != 4 or len(in_shapes[1]) != 3:
        raise ValueError(
            f"{node.display_path}: headwise gate input shapes do not "
            "match its two-port contract")
    for attention_axis, gate_axis, label in (
            (0, 0, "B"), (1, 2, "heads"), (2, 1, "s_ctx")):
        require_equal(
            in_shapes[0][attention_axis], in_shapes[1][gate_axis],
            lambda at, label=label: ValueError(
                f"{node.display_path}: {label} extents disagree"))
        aligned(
            attention.layout[attention_axis],
            gate.layout[gate_axis],
            where=node.display_path, what=label)
    if attention.value != gate.value:
        raise ValueError(
            f"{node.display_path}: headwise gate mixed value states")
    if attention.workload != gate.workload:
        raise ValueError(
            f"{node.display_path}: headwise gate mixed routed and "
            "token-domain workload evidence")
    return list(states), EdgeState(
        attention.layout, attention.value, attention.workload,
        attention.provenance)


def conv1d(rule: LayoutPropagation, node: Any, states: List[Optional[Any]],
           in_shapes: Sequence[Any]
           ) -> Tuple[List[Any], Any]:
    """Feature-last convolution for full and depthwise channel groups."""
    del in_shapes
    index, state = rule.sole(node, states)
    if len(state.layout) != 3:
        raise ValueError(
            f"{node.display_path}: conv1d expects feature-last rank-3 "
            f"input, got rank {len(state.layout)}")
    binding = rule.env.get(node.uid) or {}
    try:
        c_in = int(value_of(binding["C_in"]))
        c_out = int(value_of(binding["C_out"]))
        groups = int(value_of(binding["groups"]))
    except KeyError as exc:
        raise ValueError(
            f"{node.display_path}: conv1d has no resolved {exc.args[0]} "
            "dimension") from exc
    if groups <= 0 or c_in % groups:
        raise ValueError(
            f"{node.display_path}: C_in={c_in} is not divisible by "
            f"groups={groups}")

    out_channel = rule.weight(node, "C_out")
    in_per_group = rule.weight(node, "C_in // groups")
    kernel = rule.weight(node, "kernel_size")
    if not axis_fully_replicated(kernel):
        raise ValueError(
            f"{node.display_path}: convolution kernel positions must "
            "be whole on every rank")
    required = list(states)
    need = rule.whole_axis(
        node, state, 1, AXIS_USE["conv1d"]["s_ctx"],
        "s_ctx (convolution halo)")

    if groups == c_in == c_out:
        if not axis_fully_replicated(in_per_group):
            raise ValueError(
                f"{node.display_path}: depthwise C_in/groups axis has "
                "extent one and must be replicated")
        input_channel = need.layout[-1]
        if (not axis_fully_replicated(input_channel)
                and not axis_fully_replicated(out_channel)):
            aligned(
                input_channel, out_channel,
                where=node.display_path, what="depthwise channels")
        channel = (input_channel
                   if not axis_fully_replicated(input_channel)
                   else out_channel)
        need = EdgeState(
            (*need.layout[:-1], channel), need.value, need.workload,
            need.provenance)
        required[index] = need
        return required, EdgeState(
            (*need.layout[:-1], channel), need.value, need.workload)

    if groups != 1:
        raise NotImplementedError(
            f"TODO: {node.display_path}: grouped conv1d with "
            f"1 < groups={groups} < C_in={c_in} needs an explicit "
            "group-axis layout")
    wanted = in_per_group
    need = EdgeState(
        (*need.layout[:-1], wanted), need.value, need.workload,
        need.provenance)
    required[index] = need
    pending = rule.contract(
        node, in_per_group, AXIS_USE["conv1d"]["C_in"],
        "C_in contraction")
    return required, EdgeState(
        (*need.layout[:-1], out_channel), pending, need.workload)


def conv2d(rule: LayoutPropagation, node: Any, states: List[Optional[Any]],
           in_shapes: Sequence[Any]
           ) -> Tuple[List[Any], Any]:
    """Feature-last strided 2D convolution over a flattened patch grid.

    A full (non-depthwise) conv: the channel contracts `C_in` into `C_out`,
    the kernel positions are whole, and `s_ctx` carries the window halo. The
    stride-driven sequence SHRINK is a size change the DimMap owns; the layout
    keeps the sequence axis whole here, so this is `conv1d`'s full branch with
    a 4-axis (square kernel) weight.
    """
    del in_shapes
    index, state = rule.sole(node, states)
    if len(state.layout) != 3:
        raise ValueError(
            f"{node.display_path}: conv2d expects feature-last rank-3 "
            f"input, got rank {len(state.layout)}")
    placement = rule.weights.get(node.uid)
    if placement is None:
        raise ValueError(
            f"{node.display_path}: conv2d weight-bearing op with no "
            "weight_axes declaration (DECLARATION_MISSING)")
    # The two trailing weight axes are the square kernel; a repeated slot
    # cannot be addressed by name (`require` rejects it), so check them by
    # position. They must be whole on every rank.
    for kax in placement.axes[-2:]:
        if not axis_fully_replicated(kax):
            raise ValueError(
                f"{node.display_path}: convolution kernel positions must "
                "be whole on every rank")
    out_channel = rule.weight(node, "C_out")
    in_channel = rule.weight(node, "C_in")
    required = list(states)
    need = rule.whole_axis(
        node, state, 1, AXIS_USE["conv2d"]["s_ctx"],
        "s_ctx (convolution halo)")
    need = EdgeState(
        (*need.layout[:-1], in_channel), need.value, need.workload,
        need.provenance)
    required[index] = need
    pending = rule.contract(
        node, in_channel, AXIS_USE["conv2d"]["C_in"],
        "C_in contraction")
    return required, EdgeState(
        (*need.layout[:-1], out_channel), pending, need.workload)


def mamba2_scan(rule: LayoutPropagation, node: Any,
                states: List[Optional[Any]],
                in_shapes: Sequence[Any]
                ) -> Tuple[List[Any], Any]:
    """Seven-input Mamba-2 recurrence, partitioned by complete heads."""
    ranks = (4, 3, 1, 4, 4, 1, 1)
    if len(states) != len(ranks) or any(
            state is None for state in states):
        raise ValueError(
            f"{node.display_path}: mamba2_scan expects seven resolved "
            "inputs")
    if len(in_shapes) != len(ranks) or any(
            shape is None or len(shape) != rank
            for shape, rank in zip(in_shapes, ranks, strict=True)):
        raise ValueError(
            f"{node.display_path}: mamba2_scan input ranks must be "
            f"{ranks!r}")
    # The laws below hold between the tensors as the scan consumes them: the
    # recurrence runs along the whole sequence and keeps the whole state
    # width, so those axes are gathered first (the walk prices it). Under CP
    # the short conv has gathered x/B/C's sequence while dt arrives in blocks.
    uses = AXIS_USE["mamba2_scan"]
    required = list(states)
    for input_index in (0, 1, 3, 4):
        required[input_index] = rule.whole_axis(
            node, required[input_index], 1, uses["s_ctx"],
            "s_ctx (recurrent order)")
    for input_index in (3, 4):
        required[input_index] = rule.whole_axis(
            node, required[input_index], 3, uses["d_ssm_state"],
            "d_ssm_state (recurrent state)")
    hidden, dt, a_log, b_in, c_in, d_skip, dt_bias = required

    for other in (dt, b_in, c_in):
        aligned(hidden.layout[0], other.layout[0],
                where=node.display_path, what="B")
        aligned(hidden.layout[1], other.layout[1],
                where=node.display_path, what="s_ctx")
    for other in (dt, a_log, d_skip, dt_bias):
        head_axis = other.layout[2] if len(other.layout) == 3 \
            else other.layout[0]
        aligned(hidden.layout[2], head_axis,
                where=node.display_path, what="n_ssm_heads")
    aligned(b_in.layout[2], c_in.layout[2],
            where=node.display_path, what="n_ssm_groups")
    aligned(b_in.layout[3], c_in.layout[3],
            where=node.display_path, what="d_ssm_state")

    n_heads = int(value_of(in_shapes[0][2]))
    n_groups = int(value_of(in_shapes[3][2]))
    paired_heads(
        hidden.layout[2], b_in.layout[2], n_heads, n_groups,
        where=node.display_path)

    for parameter in (a_log, d_skip, dt_bias):
        if parameter.value is not None or parameter.workload is not None:
            raise ValueError(
                f"{node.display_path}: per-head scan parameters must "
                "be complete and carry no routed workload")
    token_states = (hidden, dt, b_in, c_in)
    if any(state.workload != hidden.workload
           for state in token_states[1:]):
        raise ValueError(
            f"{node.display_path}: mamba2_scan mixed routed and "
            "token-domain workload evidence")

    return required, EdgeState(
        hidden.layout, None, hidden.workload, hidden.provenance)
