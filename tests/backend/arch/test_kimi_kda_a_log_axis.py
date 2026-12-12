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
under both `when:` branches (`gate_lower_bound` set and unset), real Kimi-K3
and Kimi-K3.1-pro publication validation, and counterfactual mutations that
revert `A_log` back to the channel axis or drop the head-last transpose.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pytest
import yaml

from backend.arch.eval.dim import value_of
from backend.arch.eval.fusion import Fusion
from backend.arch.eval.program import Program
from backend.arch.eval.transforms import DECODE, Deployment
from backend.arch.layout.parallel_config import ParallelConfig
from backend.arch.loader import SpecLoader, overlay_kwargs
from backend.inference.fusion_plans import FUSION_SCHEMES
from backend.inference.validate import validate as publication_validate
from tests.snapshots import resolve_snapshot, shared_loader, snapshot_config

PROJECT_ROOT = Path(__file__).resolve().parents[3]
KDA_COMPONENT_PATH = (
    PROJECT_ROOT / "backend" / "arch" / "components" / "library"
    / "kimi_k3_kda_attention.yaml"
)
KIMI_K3_MODEL = "moonshotai/Kimi-K3"
KIMI_K3_1_PRO_MODEL = "moonshotai/Kimi-K3.1-pro"


def _int_shape(dims: Tuple[Any, ...]) -> Tuple[int, ...]:
    return tuple(int(value_of(d)) for d in dims)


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
    assert int(value_of(costs[exp_a.uid].flops)) == 2 * n_heads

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


def _write_counterfactual_overlay(tmp_path: Path, mutated_component: dict) -> Tuple[Path, dict]:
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
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
        },
    }
    return tmp_path, config


def _find_local_kimi_k3_1_pro_overlay() -> Optional[Path]:
    """Locate a local `~/.huggingarch/user_specs/*/moonshotai__Kimi-K3.1-pro` overlay."""
    root = Path.home() / ".huggingarch" / "user_specs"
    if not root.is_dir():
        return None
    for candidate in sorted(root.glob("*/moonshotai__Kimi-K3.1-pro")):
        if (candidate / "models" / "moonshotai__Kimi-K3.1-pro.yaml").is_file():
            return candidate
    return None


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


def test_kimi_k3_kda_a_log_axis_bounded_and_unbounded():
    """Both `when:` branches (bounded sigmoid and unbounded softplus) slice
    the leading `n_lin_v_heads=96` prefix and broadcast on the head axis."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    resolve_snapshot(KIMI_K3_MODEL)
    cfg = snapshot_config(KIMI_K3_MODEL)
    loader = shared_loader()

    bounded_prog = Program.of(loader.match(cfg, model_id=KIMI_K3_MODEL))
    bounded_walk = Deployment(bounded_prog).at(batch=2, input_tokens=64).analyze()
    assert_kda_a_log_per_head_contract(
        bounded_walk, n_heads=96, d_head=128, batch=2, seq_len=64, bounded=True
    )

    unbounded_cfg = dict(cfg)
    unbounded_text = dict(cfg["text_config"])
    unbounded_text["linear_attn_config"] = {
        k: v for k, v in cfg["text_config"]["linear_attn_config"].items()
        if k != "gate_lower_bound"
    }
    unbounded_cfg["text_config"] = unbounded_text
    unbounded_prog = Program.of(loader.match(unbounded_cfg, model_id=KIMI_K3_MODEL))
    unbounded_walk = Deployment(unbounded_prog).at(batch=2, input_tokens=64).analyze()
    assert_kda_a_log_per_head_contract(
        unbounded_walk, n_heads=96, d_head=128, batch=2, seq_len=64, bounded=False
    )


def test_kimi_k3_kda_a_log_axis_under_tp8():
    """Under attention TP=8 (96 -> 12 local heads, d_head=128 unsharded),
    `g_rate` broadcasts the rank's 12 head rates over all 128 key channels
    with zero collectives on the decay branch."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    resolve_snapshot(KIMI_K3_MODEL)
    cfg = snapshot_config(KIMI_K3_MODEL)
    prog = Program.of(shared_loader().match(cfg, model_id=KIMI_K3_MODEL))
    walk = Deployment(prog, config=ParallelConfig(tp_attention=8)).at(
        batch=2, input_tokens=64
    ).analyze()
    assert_kda_a_log_per_head_contract(
        walk, n_heads=96, d_head=128, batch=2, seq_len=64, tp_attention=8,
        bounded=True,
    )
    comp, _ = _kda_children(walk.program)
    # Zero collectives inside the decay-gate branch (A_log is replicated and
    # locally sliced to the rank's 12 heads at mul).
    comm_on_decay = [
        n for n in comp.children
        if n.op in ("all_gather", "all_reduce", "reduce_scatter", "all_to_all")
        and any(tag in n.name for tag in ("A_log", "exp_A", "g_rate", "g_decay"))
    ]
    assert comm_on_decay == []


def test_counterfactual_channel_axis_binding_turns_red(tmp_path):
    """Counterfactual 1: mutating the component back to channel-axis binding
    (`A_log [128]` -> `exp_A [128]` -> `mul(f_heads, exp_A)` on `d_lin_k_head`)
    MUST fail both the per-head axis contract AND every KDA fusion plan."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    base_doc = yaml.safe_load(KDA_COMPONENT_PATH.read_text(encoding="utf-8"))

    # Positive control on the exact same single-layer overlay: unmutated
    # `kimi_k3_kda_attention.yaml` passes the contract and matches all 3 KDA plans.
    ctrl_overlay, ctrl_cfg = _write_counterfactual_overlay(tmp_path / "control", base_doc)
    ctrl_loader = SpecLoader(**overlay_kwargs(str(ctrl_overlay)))
    ctrl_prog = Program.of(ctrl_loader.match(ctrl_cfg, model_id="test/kda-counterfactual"))
    ctrl_pre = Deployment(ctrl_prog).at(batch=1, input_tokens=16).analyze()
    ctrl_dec = Deployment(ctrl_prog).at(batch=1, input_tokens=16).during(
        DECODE, cache_len=64
    ).analyze()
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
    walk_pre = Deployment(prog).at(batch=1, input_tokens=16).analyze()
    walk_dec = Deployment(prog).at(batch=1, input_tokens=16).during(
        DECODE, cache_len=64
    ).analyze()

    # Sanity check that the counterfactual genuinely produced channel-axis
    # broadcast shapes [(1, 96, 16, 128), (128,)] before the gate rejects it.
    _, mut_children = _kda_children(walk_pre.program, op_name="kimi_k3_kda_counterfactual")
    mut_g_rate = mut_children["g_rate"]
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
    os.environ["HF_HUB_OFFLINE"] = "1"
    loader = SpecLoader(**overlay_kwargs(str(overlay)))
    prog = Program.of(loader.match(cfg, model_id="test/kda-counterfactual"))
    with pytest.raises(ValueError, match=r"broadcast|128|96"):
        Deployment(prog).at(batch=1, input_tokens=16).analyze()


def test_real_kimi_k3_validate_passes():
    """Full publication validation (`backend.inference.validate`) on the in-repo
    `moonshotai/Kimi-K3` checkpoint passes storage, structure, and all replay
    deployments with zero errors and zero refusals."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    resolve_snapshot(KIMI_K3_MODEL)
    report = publication_validate(KIMI_K3_MODEL)
    assert report["valid"] is True, report.get("errors")
    assert report["errors"] == []
    assert report["analysis"] == "passed"
    assert report["analysis_refusals"] == []
    deployments = report["analysis_replay"]["deployments"]
    assert deployments
    assert all(d["refusals"] == [] for d in deployments), deployments


def test_real_kimi_k3_1_pro_validate_and_a_log_axis():
    """Full publication validation + per-head `A_log` axis gate on the real
    `moonshotai/Kimi-K3.1-pro` record when installed locally."""
    overlay = _find_local_kimi_k3_1_pro_overlay()
    if overlay is None:
        pytest.skip("local Kimi-K3.1-pro user_specs overlay not installed on this machine")

    os.environ["HF_HUB_OFFLINE"] = "1"
    report = publication_validate(KIMI_K3_1_PRO_MODEL, overlay_dir=str(overlay))
    assert report["valid"] is True, report.get("errors")
    assert report["errors"] == []
    assert report["analysis"] == "passed"
    assert report["analysis_refusals"] == []
    deployments = report["analysis_replay"]["deployments"]
    assert len(deployments) >= 6
    assert all(d["refusals"] == [] for d in deployments), deployments

    cfg_path = overlay / "snapshots" / "moonshotai__Kimi-K3.1-pro.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))["config"]
    loader = SpecLoader(**overlay_kwargs(str(overlay)))
    prog = Program.of(loader.match(cfg, model_id=KIMI_K3_1_PRO_MODEL))
    for tp in (1, 8):
        walk = Deployment(prog, config=ParallelConfig(tp_attention=tp)).at(
            batch=1, input_tokens=32
        ).analyze()
        assert_kda_a_log_per_head_contract(
            walk, n_heads=96, d_head=128, batch=1, seq_len=32,
            tp_attention=tp, bounded=True,
        )
