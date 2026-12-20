"""Falsifiable axis / shape / broadcast gates for Kimi-K3 KDA `A_log`.

Ground truth (vLLM `vllm/models/kimi_k3/nvidia/kda.py:92-114, 818-821` and
sglang `kimi_k3.py:1560-1586`):
  - The checkpoint stores `A_log` as a padded `[128]` F32 vector
    (`d_lin_k_head = 128`). That storage declaration MUST stay 128-wide.
  - The forward holds ONE decay rate per KDA head (`num_heads = 96`,
    `local_num_heads = num_heads / tp_size`), narrowing the loaded tensor to
    its leading per-head prefix and broadcasting each head's rate across its
    `d_lin_k_head` key channels.
  - Multiplying `[128]` into `[B, 96, s, 128]` along the channel axis is the
    TRANSPOSE of the real gate (varying by channel, constant across heads).

These gates pin the component declaration, evaluated shapes/FLOPs/TP sharding
under both `when:` branches (`gate_lower_bound` set and unset), TP=8 fused
KDA plans, self-contained Kimi-K3.1-like reuse, real Kimi-K3 publication
validation (`@pytest.mark.regression`), and counterfactual mutations that
revert `A_log` back to the channel axis, drop the head-last transpose, or
violate the `n_lin_v_heads <= d_lin_k_head` prefix-slice boundary.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
import yaml

from backend.arch.eval.dim import value_of
from backend.arch.eval.fusion import Framework, Fusion, rebase_analysis, rebase_shapes
from backend.arch.eval.program import Program
from backend.arch.eval.transforms import DECODE, Deployment
from backend.arch.layout.parallel_config import ParallelConfig
from backend.arch.loader import SpecLoader, overlay_kwargs
from backend.inference.framework_bindings import (
    CardEnvironment,
    ServingDeployment,
    get_binding,
)
from backend.inference.fusion_plans import FUSION_SCHEMES
from backend.inference.gpu_specs import get_gpu
from backend.inference.validate import validate as publication_validate
from tests.snapshots import (
    own_walk,
    resolve_snapshot,
    shared_loader,
    shared_program,
    shared_walk,
    snapshot_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
KDA_COMPONENT_PATH = (
    PROJECT_ROOT / "backend" / "arch" / "components" / "library"
    / "kimi_k3_kda_attention.yaml"
)
KIMI_K3_MODEL = "moonshotai/Kimi-K3"
KIMI_K3_STEM = "moonshotai__Kimi-K3"


@pytest.fixture(scope="module", autouse=True)
def _offline_hf_hub():
    """Keep HF Hub offline for every test without mutating worker-global env."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HF_HUB_OFFLINE", "1")
        yield


@pytest.fixture(scope="module")
def _unbounded_kimi_k3_program() -> Program:
    """Cached Kimi-K3 program with `gate_lower_bound` removed (softplus branch)."""
    resolve_snapshot(KIMI_K3_MODEL)
    cfg = _unbounded_kimi_k3_config(snapshot_config(KIMI_K3_MODEL))
    return Program.of(shared_loader().match(cfg, model_id=KIMI_K3_MODEL))


def _kda_only_framework(fw: Framework) -> Framework:
    """Restrict `fw` to its KDA fusion plans in original priority order."""
    kda_plans = frozenset({"fused_kda_decode", "fused_recurrent_kda", "fused_kda_gate"})
    kept = tuple(f for f in fw.fusions if f.scheme_name in kda_plans)
    return Framework(fw.name, kept, card=fw.card)


def _int_shape(dims: Tuple[Any, ...]) -> Tuple[int, ...]:
    return tuple(int(value_of(d)) for d in dims)


def _unbounded_kimi_k3_config(cfg: dict) -> dict:
    """Return a copy of Kimi-K3 config with `gate_lower_bound` removed."""
    unbounded = copy.deepcopy(cfg)
    unbounded["text_config"]["linear_attn_config"].pop("gate_lower_bound", None)
    return unbounded


def _assert_no_decay_collectives(analysis: Any, op_name: str = "kimi_k3_kda_attention") -> None:
    comp, _ = _kda_children(analysis.program, op_name=op_name)
    comm_on_decay = [
        n for n in comp.children
        if n.op in ("all_gather", "all_reduce", "reduce_scatter", "all_to_all")
        and any(tag in n.name for tag in ("A_log", "exp_A", "g_rate", "g_decay"))
    ]
    assert comm_on_decay == []


def _kda_children(program: Program, op_name: str = "kimi_k3_kda_attention"
                  ) -> Tuple[Any, Dict[str, Any]]:
    """Return `(component_node, {child_name: child_node})` for the first KDA call."""
    for node in program.nodes():
        if node.op == op_name and node.children:
            return node, {child.name: child for child in node.children}
    raise AssertionError(f"no expanded {op_name!r} component found in program")


def assert_kda_a_log_per_head_contract(
    analysis: Any,
    *,
    n_heads: int,
    d_head: int,
    batch: int,
    seq_len: int,
    tp_attention: int = 1,
    bounded: bool = True,
    op_name: str = "kimi_k3_kda_attention",
) -> None:
    """Component-level gate for KDA `A_log` storage, prefix slice, and head-axis broadcast.

    Designed so that ANY channel-axis binding (multiplying `A_log` along
    `d_lin_k_head` instead of slicing to `n_lin_v_heads` and broadcasting on
    the head axis) fails loudly.
    """
    assert n_heads != d_head, (
        "contract test requires n_heads != d_head so head and channel axes "
        "are distinguishable"
    )
    assert n_heads % tp_attention == 0
    local_heads = n_heads // tp_attention

    _comp, by_name = _kda_children(analysis.program, op_name=op_name)
    shapes = analysis.shapes.values
    local_shapes = analysis.physical_shapes().values
    costs = analysis.cost.values

    # 1. Checkpoint storage fact preserved: A_log stays d_lin_k_head-wide (128).
    a_log = by_name["A_log"]
    assert a_log.op == "parameter_vector"
    assert a_log.dim_raw == "d_lin_k_head", (
        f"stored A_log dim_raw drifted: {a_log.dim_raw!r}"
    )
    assert a_log.dim == d_head
    assert _int_shape(shapes[a_log.uid].out) == (d_head,)

    # 2. Leading per-head prefix slice before exp(A_log).
    assert "A_log_heads" in by_name, "missing leading per-head slice `A_log_heads`"
    a_log_heads = by_name["A_log_heads"]
    assert a_log_heads.op == "slice"
    assert a_log_heads.inputs_obj[0].src.uid == a_log.uid
    assert a_log_heads.dims_raw.get("start") == "0"
    assert a_log_heads.dims_raw.get("out") == "n_lin_v_heads"
    assert _int_shape(shapes[a_log_heads.uid].ins[0]) == (d_head,)
    assert _int_shape(shapes[a_log_heads.uid].out) == (n_heads,)

    # 3. Rate ops operate on the n_heads prefix (not the d_head storage width).
    exp_a = by_name["exp_A"]
    assert exp_a.op == "exp"
    assert exp_a.dim_raw == "n_lin_v_heads"
    assert exp_a.dim == n_heads
    assert exp_a.inputs_obj[0].src.uid == a_log_heads.uid
    assert _int_shape(shapes[exp_a.uid].out) == (n_heads,)
    assert int(value_of(costs[exp_a.uid].flops)) == n_heads

    if bounded:
        assert "neg_exp_A" not in by_name
        rate_src = exp_a
    else:
        neg_exp_a = by_name["neg_exp_A"]
        assert neg_exp_a.op == "scale_const"
        assert neg_exp_a.dims_raw.get("in") == "n_lin_v_heads"
        assert neg_exp_a.inputs_obj[0].src.uid == exp_a.uid
        assert _int_shape(shapes[neg_exp_a.uid].out) == (n_heads,)
        rate_src = neg_exp_a

    # 4. Head-last transpose moves the head axis to the trailing broadcast position.
    f_heads = by_name["f_heads"]
    assert _int_shape(shapes[f_heads.uid].out) == (batch, n_heads, seq_len, d_head)
    assert _int_shape(local_shapes[f_heads.uid].out) == (batch, local_heads, seq_len, d_head)
    assert "f_heads_t" in by_name, "missing head-last transpose `f_heads_t`"
    f_heads_t = by_name["f_heads_t"]
    assert f_heads_t.op == "transpose"
    assert list(f_heads_t.axes) == [0, 2, 3, 1]
    assert f_heads_t.inputs_obj[0].src.uid == f_heads.uid
    assert _int_shape(shapes[f_heads_t.uid].out) == (batch, seq_len, d_head, n_heads)
    assert _int_shape(local_shapes[f_heads_t.uid].out) == (batch, seq_len, d_head, local_heads)

    # 5. Multiply binds decay rate on the trailing HEAD axis (broadcasting over d_head).
    g_rate = by_name["g_rate"]
    assert g_rate.op == "mul"
    assert g_rate.dim_raw == "n_lin_v_heads", (
        f"g_rate must bind n_lin_v_heads, not {g_rate.dim_raw!r}"
    )
    assert g_rate.dim == n_heads
    assert [ref.src.uid for ref in g_rate.inputs_obj] == [f_heads_t.uid, rate_src.uid]
    g_rate_in_shapes = [_int_shape(s) for s in shapes[g_rate.uid].ins]
    assert g_rate_in_shapes[0] == (batch, seq_len, d_head, n_heads)
    assert g_rate_in_shapes[1] == (n_heads,)
    assert _int_shape(shapes[g_rate.uid].out) == (batch, seq_len, d_head, n_heads)
    # Under TP=1 the 1-D rate is (n_heads,); under TP>1 layout locally slices
    # the replicated rate to (local_heads,) along the sharded head axis.
    g_rate_local_ins = [_int_shape(s) for s in local_shapes[g_rate.uid].ins]
    assert g_rate_local_ins[0] == (batch, seq_len, d_head, local_heads)
    assert g_rate_local_ins[1] == (local_heads,)
    assert _int_shape(local_shapes[g_rate.uid].out) == (batch, seq_len, d_head, local_heads)

    # 6. Return to head-first [B, local_heads, s, d_head] before delta_rule.
    g_decay = by_name["g_decay"]
    assert g_decay.op == "transpose"
    assert list(g_decay.axes) == [0, 3, 1, 2]
    if bounded:
        g_sigmoid = by_name["g_sigmoid"]
        g_decay_t = by_name["g_decay_t"]
        assert g_sigmoid.op == "sigmoid"
        assert g_sigmoid.dim_raw == "n_lin_v_heads"
        assert g_sigmoid.dim == n_heads
        assert g_sigmoid.inputs_obj[0].src.uid == g_rate.uid
        assert g_decay_t.op == "scale_const" and g_decay_t.dims_raw.get("in") == "n_lin_v_heads"
        assert g_decay_t.inputs_obj[0].src.uid == g_sigmoid.uid
        assert g_decay.inputs_obj[0].src.uid == g_decay_t.uid
    else:
        assert "g_sigmoid" not in by_name and "g_decay_t" not in by_name
        assert g_decay.inputs_obj[0].src.uid == g_rate.uid
    assert _int_shape(shapes[g_decay.uid].out) == (batch, n_heads, seq_len, d_head)
    assert _int_shape(local_shapes[g_decay.uid].out) == (batch, local_heads, seq_len, d_head)

    delta_rule = by_name["delta_rule"]
    assert delta_rule.inputs_obj[3].src.uid == g_decay.uid
    assert _int_shape(shapes[delta_rule.uid].ins[3]) == (
        batch, n_heads, seq_len, d_head
    )
    assert _int_shape(local_shapes[delta_rule.uid].ins[3]) == (
        batch, local_heads, seq_len, d_head
    )


def _write_counterfactual_overlay(
    tmp_path: Path,
    mutated_component: dict,
    *,
    num_heads: int = 96,
    head_dim: int = 128,
) -> Tuple[Path, dict]:
    """Write a minimal single-layer KDA model using `mutated_component` as a draft."""
    draft_name = "kimi_k3_kda_counterfactual"
    (tmp_path / "components" / "drafts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    (tmp_path / "components" / "drafts" / f"{draft_name}.yaml").write_text(
        yaml.safe_dump(mutated_component, sort_keys=False), encoding="utf-8"
    )
    model_doc = {
        "match": {"model_id": ["test/kda-counterfactual"]},
        "drafts": [draft_name],
        "model_inputs": {"input_ids": {"kind": "tokens"}},
        "quant_context": {"default_dtype": "BF16"},
        "dims": {
            "d_model": "config.hidden_size",
            "n_vocab": "config.vocab_size",
            "n_layers": "config.num_hidden_layers",
            "n_lin_k_heads": "config.linear_attn_config.num_heads",
            "n_lin_v_heads": "config.linear_attn_config.num_heads",
            "d_lin_k_head": "config.linear_attn_config.head_dim",
            "d_lin_v_head": "config.linear_attn_config.head_dim",
            "s_conv_kernel": "config.linear_attn_config.short_conv_kernel_size",
            "d_gate_lowrank": "config.linear_attn_config.head_dim",
            "n_gate_lower_bound": "present(config.linear_attn_config.gate_lower_bound)",
        },
        "blocks": {
            "kda_layer": {
                "inputs": ["x"],
                "input_kinds": ["activation"],
                "graph": {
                    "self_attn": {"op": draft_name, "in": "x"},
                },
                "outputs": ["self_attn"],
            }
        },
        "model": [
            {"name": "embed_tokens", "op": "embedding", "in": "input_ids",
             "boundary_role": "input_embedding",
             "dims": {"n_vocab": "n_vocab", "d_model": "d_model"},
             "weight_axes": [{"replicated": True}, {"replicated": True}]},
            {"name": "layers", "op": "kda_layer", "in": "embed_tokens", "repeat": "n_layers"},
            {"name": "lm_head", "op": "linear", "boundary_role": "output_head", "in": "layers",
             "dims": {"in": "d_model", "out": "n_vocab"},
             "weight_axes": [{"replicated": True}, {"replicated": True}]},
        ],
    }
    (tmp_path / "models" / "kda_counterfactual_test.yaml").write_text(
        yaml.safe_dump(model_doc, sort_keys=False), encoding="utf-8"
    )
    config = {
        "model_type": "kda_counterfactual_test",
        "torch_dtype": "bfloat16",
        "hidden_size": 7168,
        "vocab_size": 163840,
        "num_hidden_layers": 1,
        "linear_attn_config": {
            "num_heads": num_heads,
            "head_dim": head_dim,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
        },
    }
    return tmp_path, config


def test_component_yaml_contract_and_comment_hygiene():
    """The library YAML declares 128-wide storage, leading head slice, and
    head-last multiply, with no stale 'either way' equivalence claim."""
    raw = KDA_COMPONENT_PATH.read_text(encoding="utf-8")
    assert "either way" not in raw.lower(), (
        "stale equivalence assumption ('either way') remains in kimi_k3_kda_attention.yaml"
    )
    doc = yaml.safe_load(raw)
    graph = doc["graph"]
    assert graph["A_log"]["op"] == "parameter_vector"
    assert graph["A_log"]["dim"] == "d_lin_k_head"
    assert graph["A_log"]["weight_axes"] == [{"replicated": True}]
    assert graph["A_log_heads"] == {
        "op": "slice",
        "in": "A_log",
        "dims": {"in": "d_lin_k_head", "out": "n_lin_v_heads", "start": "0"},
    }
    assert graph["exp_A"]["in"] == "A_log_heads"
    assert graph["exp_A"]["dim"] == "n_lin_v_heads"
    assert graph["neg_exp_A"]["dims"]["in"] == "n_lin_v_heads"
    assert graph["f_heads_t"] == {
        "op": "transpose", "in": "f_heads", "axes": [0, 2, 3, 1],
    }
    assert graph["g_rate"] == {
        "op": "mul", "in": ["f_heads_t", "neg_exp_A"], "dim": "n_lin_v_heads",
    }
    assert graph["g_sigmoid"]["dim"] == "n_lin_v_heads"
    assert graph["g_decay_t"]["dims"]["in"] == "n_lin_v_heads"
    assert graph["g_decay"] == {
        "op": "transpose", "in": "g_decay_t", "axes": [0, 3, 1, 2],
    }


def test_kimi_k3_kda_a_log_axis_bounded_and_unbounded(
    _unbounded_kimi_k3_program: Program,
):
    """Both `when:` branches (bounded sigmoid and unbounded softplus) slice
    the leading `n_lin_v_heads=96` prefix and broadcast on the head axis."""
    bounded_prog = shared_program(KIMI_K3_STEM)
    bounded_walk = shared_walk(Deployment(bounded_prog).at(batch=2, input_tokens=64))
    assert_kda_a_log_per_head_contract(
        bounded_walk, n_heads=96, d_head=128, batch=2, seq_len=64, bounded=True
    )

    unbounded_walk = own_walk(
        Deployment(_unbounded_kimi_k3_program).at(batch=2, input_tokens=64),
        why="the unbounded gate is a different program than the shared snapshot",
    )
    assert_kda_a_log_per_head_contract(
        unbounded_walk, n_heads=96, d_head=128, batch=2, seq_len=64, bounded=False
    )


def test_kimi_k3_kda_a_log_axis_under_tp8(_unbounded_kimi_k3_program: Program):
    """Under attention TP=8 (96 -> 12 local heads, d_head=128 unsharded),
    both bounded and unbounded `when:` branches broadcast the rank's 12 head
    rates over all 128 key channels with zero collectives on the decay branch."""
    tp8 = ParallelConfig(tp_attention=8)

    bounded_walk = shared_walk(Deployment(shared_program(KIMI_K3_STEM), config=tp8).at(
        batch=2, input_tokens=64
    ))
    assert_kda_a_log_per_head_contract(
        bounded_walk, n_heads=96, d_head=128, batch=2, seq_len=64, tp_attention=8,
        bounded=True,
    )
    _assert_no_decay_collectives(bounded_walk)

    unbounded_walk = own_walk(
        Deployment(_unbounded_kimi_k3_program, config=tp8).at(
            batch=2, input_tokens=64
        ),
        why="the unbounded gate is a different program than the shared snapshot",
    )
    assert_kda_a_log_per_head_contract(
        unbounded_walk, n_heads=96, d_head=128, batch=2, seq_len=64, tp_attention=8,
        bounded=False,
    )
    _assert_no_decay_collectives(unbounded_walk)


def test_kimi_k3_kda_tp8_fused_plans_absorb_a_log_slice():
    """Under attention TP=8 (12 local heads), all three KDA fusion plans
    (`fused_kda_gate`, `fused_recurrent_kda`, `fused_kda_decode`) and both
    vLLM / sglang framework dispatches absorb `A_log_heads` cleanly and keep
    the sharded 12-head local layout after rebasing."""
    prog = shared_program(KIMI_K3_STEM)
    tp8 = ParallelConfig(tp_attention=8)
    prefill = shared_walk(Deployment(prog, config=tp8).at(batch=2, input_tokens=64))
    decode_plain = shared_walk(Deployment(prog, config=tp8).at(
        batch=2, input_tokens=64, s_verify=1
    ).during(DECODE, cache_len=256))
    decode_spec = shared_walk(Deployment(prog, config=tp8).at(
        batch=2, input_tokens=64, s_verify=3
    ).during(DECODE, cache_len=256))

    # 1. Direct plan rewrites at TP=8: every KDA plan fires, absorbs
    #    `A_log_heads` + `exp_A` + `g_rate`, leaves no orphan `A_log_heads`
    #    slice outside the launch, and rebases cleanly to 12 local heads.
    for plan_name, walk, want_local_out, want_a_log_in in (
        ("fused_kda_gate", prefill, (2, 12, 64, 128), (128,)),
        ("fused_recurrent_kda", decode_plain, (2, 12, 1, 128), (128,)),
        ("fused_kda_decode", decode_plain, (2, 12, 1, 128), (128,)),
    ):
        fused, rw = Fusion.named(plan_name, FUSION_SCHEMES).rewrite(walk.program, walk)
        matches = [n for n in fused.nodes() if n.op == plan_name]
        assert matches, f"{plan_name} did not fire at TP=8"
        for fused_node in matches:
            origin_names = {walk.program.by_uid(u).name for u in fused_node.origins}
            assert {"A_log_heads", "exp_A", "g_rate"}.issubset(origin_names), (
                f"{plan_name} at TP=8 missed decay-prefix members: {origin_names}"
            )
        assert not any(
            n.op == "slice" and n.name == "A_log_heads" for n in fused.nodes()
        ), f"orphan A_log_heads slice survived {plan_name} at TP=8"
        rebased = rebase_analysis(walk, fused, rw)
        assert rebased.program is fused
        local_shapes = rebase_shapes(walk.program, walk.physical_shapes(), fused, rw).values
        fused_local = local_shapes[matches[0].uid]
        assert _int_shape(fused_local.out) == want_local_out
        assert want_a_log_in in [_int_shape(s) for s in fused_local.ins]

    # 2. Framework dispatch at TP=8 (BF16): vLLM and sglang bind the right
    #    KDA launches across prefill / plain decode / speculative verify and
    #    absorb `A_log_heads` on every fused cell.
    deployment = ServingDeployment.at(activation_dtype="BF16")
    for framework, sku, walk, expected_op, full_fw in (
        ("vllm", "H100-SXM", decode_plain, "fused_kda_decode", True),
        ("vllm", "H100-SXM", prefill, "fused_recurrent_kda", False),
        ("vllm", "H100-SXM", decode_spec, "fused_recurrent_kda", False),
        ("sglang", "H100-SXM", prefill, "fused_kda_gate", False),
        ("sglang", "B200", prefill, "fused_recurrent_kda", False),
        ("sglang", "H100-SXM", decode_plain, "fused_kda_decode", False),
    ):
        binding = get_binding(framework)
        assert binding is not None
        card = CardEnvironment.of(get_gpu(sku))
        fw = Framework.of(binding.deployed(deployment), FUSION_SCHEMES, card)
        if not full_fw:
            fw = _kda_only_framework(fw)
        fused, rw = fw.rewrite(walk.program, walk)
        matches = [n for n in fused.nodes() if n.op == expected_op]
        assert matches, (
            f"{framework}/{sku} at TP=8 did not fire {expected_op}; "
            f"got {sorted({n.op for n in fused.nodes() if 'kda' in n.op})}"
        )
        assert not any(
            n.op == "slice" and n.name == "A_log_heads" for n in fused.nodes()
        ), f"{framework}/{sku} left unabsorbed A_log_heads at TP=8"
        rebase_analysis(walk, fused, rw)


def test_counterfactual_channel_axis_binding_turns_red(tmp_path):
    """Counterfactual 1: mutating the component back to channel-axis binding
    (`A_log [128]` -> `exp_A [128]` -> `mul(f_heads, exp_A)` on `d_lin_k_head`)
    MUST fail both the per-head axis contract AND every KDA fusion plan."""
    base_doc = yaml.safe_load(KDA_COMPONENT_PATH.read_text(encoding="utf-8"))

    # Positive control on the exact same single-layer overlay: unmutated
    # `kimi_k3_kda_attention.yaml` passes the contract and matches all 3 KDA plans.
    ctrl_overlay, ctrl_cfg = _write_counterfactual_overlay(tmp_path / "control", base_doc)
    ctrl_loader = SpecLoader(**overlay_kwargs(str(ctrl_overlay)))
    ctrl_prog = Program.of(ctrl_loader.match(ctrl_cfg, model_id="test/kda-counterfactual"))
    ctrl_pre = own_walk(
        Deployment(ctrl_prog).at(batch=1, input_tokens=16),
        why="the counterfactual overlay is a private spec, not a shared snapshot",
    )
    ctrl_dec = own_walk(
        Deployment(ctrl_prog).at(batch=1, input_tokens=16).during(
            DECODE, cache_len=64
        ),
        why="the counterfactual overlay is a private spec, not a shared snapshot",
    )
    assert_kda_a_log_per_head_contract(
        ctrl_pre, n_heads=96, d_head=128, batch=1, seq_len=16,
        op_name="kimi_k3_kda_counterfactual",
    )
    for plan_name, walk in (
        ("fused_kda_gate", ctrl_pre),
        ("fused_recurrent_kda", ctrl_dec),
        ("fused_kda_decode", ctrl_dec),
    ):
        fused, _ = Fusion.named(plan_name, FUSION_SCHEMES).rewrite(walk.program, walk)
        assert any(n.op == plan_name for n in fused.nodes()), (
            f"unmutated control graph must match {plan_name}"
        )

    # Now apply the counterfactual mutation: bind A_log on the channel axis.
    doc = yaml.safe_load(KDA_COMPONENT_PATH.read_text(encoding="utf-8"))
    graph = dict(doc["graph"])
    del graph["A_log_heads"]
    del graph["f_heads_t"]
    del graph["g_decay_t"]
    graph["exp_A"] = {"op": "exp", "in": "A_log", "dim": "d_lin_k_head"}
    graph["neg_exp_A"] = {
        "op": "scale_const", "in": "exp_A", "dims": {"in": "d_lin_k_head"},
        "when": "1 - n_gate_lower_bound", "formula": "y = −exp(A_log)",
    }
    graph["g_rate"] = {
        "op": "mul", "in": ["f_heads", "neg_exp_A"], "dim": "d_lin_k_head",
    }
    graph["g_sigmoid"] = {
        "op": "sigmoid", "in": "g_rate", "dim": "d_lin_k_head",
        "when": "n_gate_lower_bound",
    }
    graph["g_decay"] = {
        "op": "scale_const", "in": "g_sigmoid", "dims": {"in": "d_lin_k_head"},
        "when": "n_gate_lower_bound",
        "formula": "counterfactual channel-axis decay",
    }
    doc["graph"] = graph

    overlay, cfg = _write_counterfactual_overlay(tmp_path / "mutated", doc)
    loader = SpecLoader(**overlay_kwargs(str(overlay)))
    prog = Program.of(loader.match(cfg, model_id="test/kda-counterfactual"))
    walk_pre = own_walk(
        Deployment(prog).at(batch=1, input_tokens=16),
        why="the counterfactual overlay is a private spec, not a shared snapshot",
    )
    walk_dec = own_walk(
        Deployment(prog).at(batch=1, input_tokens=16).during(
            DECODE, cache_len=64
        ),
        why="the counterfactual overlay is a private spec, not a shared snapshot",
    )

    # Sanity check that the counterfactual genuinely produced channel-axis
    # broadcast shapes [(1, 96, 16, 128), (128,)] before the gate rejects it.
    _, mut_children = _kda_children(walk_pre.program, op_name="kimi_k3_kda_counterfactual")
    mut_g_rate = mut_children["g_rate"]
    assert mut_g_rate.dim_raw == "d_lin_k_head"
    assert [_int_shape(s) for s in walk_pre.shapes.values[mut_g_rate.uid].ins] == [
        (1, 96, 16, 128), (128,)
    ]

    with pytest.raises(AssertionError, match="A_log_heads"):
        assert_kda_a_log_per_head_contract(
            walk_pre, n_heads=96, d_head=128, batch=1, seq_len=16,
            op_name="kimi_k3_kda_counterfactual",
        )

    # Every KDA fusion plan requires the head-last per-head frame and MUST
    # reject the channel-axis counterfactual.
    for plan_name, walk in (
        ("fused_kda_gate", walk_pre),
        ("fused_recurrent_kda", walk_dec),
        ("fused_kda_decode", walk_dec),
    ):
        fused, _ = Fusion.named(plan_name, FUSION_SCHEMES).rewrite(
            walk.program, walk
        )
        assert not any(n.op == plan_name for n in fused.nodes()), (
            f"counterfactual channel-axis graph must not match {plan_name}"
        )


def test_counterfactual_sliced_rate_without_head_last_transpose_fails_broadcast(tmp_path):
    """Counterfactual 2: slicing `A_log` to `n_lin_v_heads=96` but leaving
    `g_rate` on head-first `f_heads [B, 96, s, 128]` (channel axis last) MUST
    fail the engine's trailing-axis broadcast check (`128 != 96`)."""
    doc = yaml.safe_load(KDA_COMPONENT_PATH.read_text(encoding="utf-8"))
    graph = dict(doc["graph"])
    del graph["f_heads_t"]
    del graph["g_decay_t"]
    graph["g_rate"] = {
        "op": "mul", "in": ["f_heads", "neg_exp_A"], "dim": "n_lin_v_heads",
    }
    graph["g_decay"] = {
        "op": "scale_const", "in": "g_sigmoid", "dims": {"in": "n_lin_v_heads"},
        "when": "n_gate_lower_bound",
    }
    doc["graph"] = graph

    overlay, cfg = _write_counterfactual_overlay(tmp_path, doc)
    loader = SpecLoader(**overlay_kwargs(str(overlay)))
    prog = Program.of(loader.match(cfg, model_id="test/kda-counterfactual"))
    with pytest.raises(ValueError, match=r"broadcast|128|96"):
        own_walk(
            Deployment(prog).at(batch=1, input_tokens=16),
            why="the counterfactual overlay is a private spec, not a shared snapshot",
        )


def test_counterfactual_n_heads_exceeds_d_head_fails_slice_bounds(tmp_path):
    """Counterfactual 3 (extension boundary): `A_log_heads` slices the leading
    `n_lin_v_heads` entries from `[d_lin_k_head]`. A model with
    `n_lin_v_heads > d_lin_k_head` MUST fail loudly at the `slice` bounds door
    (`transfer_table._require_args`), while the exact upper boundary
    `n_lin_v_heads == d_lin_k_head` succeeds cleanly (including at TP=8)."""
    base_doc = yaml.safe_load(KDA_COMPONENT_PATH.read_text(encoding="utf-8"))

    bad_overlay, bad_cfg = _write_counterfactual_overlay(
        tmp_path / "overflow", base_doc, num_heads=160, head_dim=128
    )
    bad_loader = SpecLoader(**overlay_kwargs(str(bad_overlay)))
    bad_prog = Program.of(bad_loader.match(bad_cfg, model_id="test/kda-counterfactual"))
    # LayoutPropagation runs `transfer_table._require_args` on parallel
    # deployments (tp > 1), refusing `stop > extent` loudly at the SLICE door.
    for tp in (2, 8):
        with pytest.raises(ValueError, match=r"bad interval \[0, 160\) of 128"):
            own_walk(
                Deployment(
                    bad_prog, config=ParallelConfig(tp_attention=tp)
                ).at(batch=1, input_tokens=16),
                why="the counterfactual overlay is a private spec, not a shared snapshot",
            )

    # Exact boundary: n_lin_v_heads == d_lin_k_head (zero padding) succeeds.
    eq_overlay, eq_cfg = _write_counterfactual_overlay(
        tmp_path / "exact_eq", base_doc, num_heads=128, head_dim=128
    )
    eq_loader = SpecLoader(**overlay_kwargs(str(eq_overlay)))
    eq_prog = Program.of(eq_loader.match(eq_cfg, model_id="test/kda-counterfactual"))
    for tp in (1, 8):
        walk = own_walk(
            Deployment(
                eq_prog, config=ParallelConfig(tp_attention=tp)
            ).at(batch=1, input_tokens=16),
            why="the counterfactual overlay is a private spec, not a shared snapshot",
        )
        _, by_name = _kda_children(walk.program, op_name="kimi_k3_kda_counterfactual")
        assert _int_shape(walk.shapes.values[by_name["A_log_heads"].uid].out) == (128,)
        local_ins = [
            _int_shape(s) for s in walk.physical_shapes().values[by_name["g_rate"].uid].ins
        ]
        assert local_ins == [(1, 16, 128, 128 // tp), (128 // tp,)]


def test_kimi_k3_1_like_in_repo_fixture_reuses_kda_contract(tmp_path):
    """Self-contained in-repo Kimi-K3.1-like derivative (reusing `base: kimi_k3`
    without any host-local `~/.huggingarch/user_specs` dependency) satisfies the
    per-head `A_log` contract under TP=1 and TP=8."""
    fixture_id = "moonshotai/Kimi-K3.1-pro-fixture"
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models" / "moonshotai__Kimi-K3.1-pro-fixture.yaml").write_text(
        yaml.safe_dump(
            {"base": "kimi_k3", "match": {"model_id": [fixture_id]}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    resolve_snapshot(KIMI_K3_MODEL)
    cfg = copy.deepcopy(snapshot_config(KIMI_K3_MODEL))
    cfg["architectures"] = ["KimiK31ForConditionalGeneration"]

    loader = SpecLoader(**overlay_kwargs(str(tmp_path)))
    prog = Program.of(loader.match(cfg, model_id=fixture_id))
    for tp in (1, 8):
        walk = own_walk(
            Deployment(
                prog, config=ParallelConfig(tp_attention=tp)
            ).at(batch=1, input_tokens=32),
            why="the in-repo Kimi-K3.1-like fixture is a private spec, not a shared snapshot",
        )
        assert_kda_a_log_per_head_contract(
            walk, n_heads=96, d_head=128, batch=1, seq_len=32,
            tp_attention=tp, bounded=True,
        )
        _assert_no_decay_collectives(walk)


@pytest.mark.regression
def test_real_kimi_k3_validate_passes():
    """Full publication validation (`backend.inference.validate`) on the in-repo
    `moonshotai/Kimi-K3` checkpoint passes storage, structure, and all replay
    deployments with zero errors and zero refusals."""
    resolve_snapshot(KIMI_K3_MODEL)
    report = publication_validate(KIMI_K3_MODEL)
    assert report["valid"] is True, report.get("errors")
    assert report["errors"] == []
    assert report["analysis"] == "passed"
    assert report["analysis_refusals"] == []
    deployments = report["analysis_replay"]["deployments"]
    assert deployments
    assert all(d["refusals"] == [] for d in deployments), deployments
