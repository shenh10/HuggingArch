"""Falsifiable contracts for first-class `rmsnorm_one_plus` (ungrouped, per-head,
grouped via optional `group_size`), FLOPs=4N, 1-pass HBM bytes, divisibility
rejection, checkpoint path identity, and Qwen fusion port identity."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval import traffic
from backend.arch.eval.dim import assuming, value_of
from backend.arch.eval.fusion import Framework
from backend.arch.eval.launch import FusedNode
from backend.arch.eval.program import Program
from backend.arch.eval.refusal import SpecRefusal
from backend.arch.eval.transforms import Deployment
from backend.arch.layout import axis_use, linear as layout_linear, propagation
from backend.arch.loader import SpecLoader
from backend.arch.ops import OP_REGISTRY, ShapeKind
from backend.arch.schema.graph import BlockGraph, GraphNode
from backend.arch.schema.spec import ArchSpec, ModelLayer
from backend.inference.framework_bindings import (
    CardEnvironment, ServingDeployment, get_binding)
from backend.inference.fusion_plans import FUSION_SCHEMES
from backend.inference.gpu_specs import get_gpu
from backend.inference.op_signatures import op_bindings
from backend.rendering._consts import STYLE_BY_OP
from tests.snapshots import resolve_snapshot


def _build_single_block_analysis(
    block: BlockGraph,
    dims: dict[str, str],
    cfg: dict,
    *,
    batch: int = 2,
    input_tokens: int = 16,
    hidden_dtype: str = "BF16",
):
    spec = ArchSpec(
        name="rmsnorm_one_plus_probe",
        match={"architectures": ["ProbeModel"]},
        dims={"s_max": "4096", "n_vocab": "config.vocab_size",
              "n_layers": "1", **dims},
        model_inputs={"input_ids": {"kind": "tokens"}},
        blocks={"probe_block": block},
        model=[
            ModelLayer(
                name="embed", op="embedding",
                dims={"n_vocab": "n_vocab", "d_model": "d_model"},
                inputs=["input_ids"],
                weight_axes=[{"replicated": True}, {"replicated": True}],
            ),
            ModelLayer(
                name="layers", template="probe_block", repeat="n_layers",
                inputs=["embed"],
                streams={"hidden": {"edge_kind": "activation", "carries": True}},
            ),
            ModelLayer(
                name="lm_head", op="linear", boundary_role="output_head",
                inputs=["layers"],
                dims={"in": "d_model", "out": "n_vocab"},
                weight_axes=[{"replicated": True}, {"replicated": True}],
            ),
        ],
        quant_context={"default_dtype": hidden_dtype},
    )
    resolved = SpecLoader().resolve(spec, {"architectures": ["ProbeModel"],
                                           "vocab_size": 1024, **cfg})
    return Deployment(Program.of(resolved)).at(
        batch=batch, input_tokens=input_tokens).analyze()


def _leaf_by_name(analysis, name: str):
    matches = [n for n in analysis.program.nodes()
               if not n.children and n.name == name]
    assert len(matches) == 1, f"expected 1 leaf named {name!r}, got {matches}"
    return matches[0]


def test_rmsnorm_one_plus_is_registered_across_engine_tables() -> None:
    spec = OP_REGISTRY["rmsnorm_one_plus"]
    assert spec.tp_axis_placement is True
    assert spec.couples_on == ("dim",)
    assert spec.weight_shape == ("dim",)
    assert spec.required_dims == ("dim",)
    assert spec.shape_kind is ShapeKind.PRESERVE
    assert spec.alt_shape_in == (("B", "n_heads", "s_ctx", "dim"),)
    assert spec.bias_decl() is None
    assert propagation._HANDLERS["rmsnorm_one_plus"] is layout_linear.rmsnorm
    assert axis_use.AXIS_USE["rmsnorm_one_plus"] == axis_use.AXIS_USE["rmsnorm"]
    assert STYLE_BY_OP["rmsnorm_one_plus"] == "norm"
    assert op_bindings()["rmsnorm_one_plus"] == "rmsnorm"


def test_ungrouped_shape_params_flops_4n_and_1pass_hbm_bytes() -> None:
    B, S, D, bpe = 2, 16, 256, 2
    block = BlockGraph(
        role="block",
        graph={
            "norm": GraphNode(
                op="rmsnorm_one_plus", inputs=["x"], dim="d_model",
                weight_axes=[{"replicated": True}],
            ),
        },
        outputs=["norm"],
    )
    analysis = _build_single_block_analysis(
        block, {"d_model": "config.hidden_size"}, {"hidden_size": D},
        batch=B, input_tokens=S,
    )
    leaf = _leaf_by_name(analysis, "norm")
    sh = analysis.shapes.values[leaf.uid]
    cost = analysis.cost.values[leaf.uid]
    tr = traffic.derive(analysis).leaves().values[leaf.uid]

    assert [int(value_of(x)) for x in sh.ins[0]] == [B, S, D]
    assert [int(value_of(x)) for x in sh.out] == [B, S, D]
    assert int(value_of(cost.params)) == D
    assert int(value_of(cost.flops)) == 4 * B * S * D
    # 1-pass HBM: read x + write y + read gamma (no 2-pass intermediate roundtrip).
    assert int(value_of(tr.act_reads)) == B * S * D * bpe
    assert int(value_of(tr.act_writes)) == B * S * D * bpe
    assert int(value_of(tr.weight_reads)) == D * bpe
    assert int(value_of(tr.total)) == 2 * B * S * D * bpe + D * bpe

    # Contrast against a decomposed 2-pass rmsnorm_unscaled + mul graph:
    decomposed = BlockGraph(
        role="block",
        graph={
            "norm.rms": GraphNode(op="rmsnorm_unscaled", inputs=["x"], dim="d_model"),
            "norm.weight": GraphNode(
                op="parameter_vector", dim="d_model",
                weight_axes=[{"replicated": True}],
            ),
            "norm": GraphNode(
                op="mul", inputs=["norm.rms", "norm.weight"], dim="d_model"),
        },
        outputs=["norm"],
    )
    dec_analysis = _build_single_block_analysis(
        decomposed, {"d_model": "config.hidden_size"}, {"hidden_size": D},
        batch=B, input_tokens=S,
    )
    dec_tr = traffic.derive(dec_analysis).leaves().values
    dec_rms = _leaf_by_name(dec_analysis, "norm.rms")
    dec_mul = _leaf_by_name(dec_analysis, "norm")
    dec_act_bytes = (
        int(value_of(dec_tr[dec_rms.uid].act_reads))
        + int(value_of(dec_tr[dec_rms.uid].act_writes))
        + int(value_of(dec_tr[dec_mul.uid].act_reads))
        + int(value_of(dec_tr[dec_mul.uid].act_writes))
    )
    one_pass_act_bytes = int(value_of(tr.act_reads)) + int(value_of(tr.act_writes))
    assert dec_act_bytes == 2 * one_pass_act_bytes


def test_per_head_rank4_shape_params_flops_4n_and_1pass_hbm_bytes() -> None:
    B, S, H, dh, bpe = 2, 16, 8, 64, 2
    D = H * dh
    block = BlockGraph(
        role="block",
        graph={
            "split": GraphNode(
                op="view_split", inputs=["x"], axis=-1,
                dims={"n_heads": "n_heads", "d_head": "d_head"},
            ),
            "to_bhsd": GraphNode(
                op="transpose", inputs=["split"], axes=[0, 2, 1, 3],
            ),
            "q_norm": GraphNode(
                op="rmsnorm_one_plus", inputs=["to_bhsd"], dim="d_head",
                weight_axes=[{"replicated": True}],
            ),
            "to_bshd": GraphNode(
                op="transpose", inputs=["q_norm"], axes=[0, 2, 1, 3],
            ),
            "merge": GraphNode(
                op="view_merge", inputs=["to_bshd"],
            ),
        },
        outputs=["merge"],
    )
    analysis = _build_single_block_analysis(
        block,
        {"d_model": "config.hidden_size", "n_heads": "config.num_heads",
         "d_head": "config.head_dim"},
        {"hidden_size": D, "num_heads": H, "head_dim": dh},
        batch=B, input_tokens=S,
    )
    leaf = _leaf_by_name(analysis, "q_norm")
    sh = analysis.shapes.values[leaf.uid]
    cost = analysis.cost.values[leaf.uid]
    tr = traffic.derive(analysis).leaves().values[leaf.uid]

    assert [int(value_of(x)) for x in sh.ins[0]] == [B, H, S, dh]
    assert [int(value_of(x)) for x in sh.out] == [B, H, S, dh]
    assert int(value_of(cost.params)) == dh
    assert int(value_of(cost.flops)) == 4 * B * H * S * dh
    assert int(value_of(tr.act_reads)) == B * H * S * dh * bpe
    assert int(value_of(tr.act_writes)) == B * H * S * dh * bpe
    assert int(value_of(tr.weight_reads)) == dh * bpe


def test_grouped_shape_params_flops_4n_and_1pass_hbm_bytes() -> None:
    B, S, hc, D, bpe = 2, 16, 4, 128, 2
    flat_dim = hc * D
    block = BlockGraph(
        role="block",
        graph={
            "up_proj": GraphNode(
                op="linear", inputs=["x"],
                dims={"in": "d_model", "out": "n_hidden_copies * d_model"},
                weight_axes=[{"replicated": True}, {"replicated": True}],
            ),
            "hc_norm": GraphNode(
                op="rmsnorm_one_plus", inputs=["up_proj"],
                dims={"dim": "n_hidden_copies * d_model", "group_size": "d_model"},
                weight_axes=[{"replicated": True}],
            ),
            "proj": GraphNode(
                op="linear", inputs=["hc_norm"],
                dims={"in": "n_hidden_copies * d_model", "out": "d_model"},
                weight_axes=[{"replicated": True}, {"replicated": True}],
            ),
        },
        outputs=["proj"],
    )
    analysis = _build_single_block_analysis(
        block,
        {"d_model": "config.hidden_size", "n_hidden_copies": "config.hc_count"},
        {"hidden_size": D, "hc_count": hc},
        batch=B, input_tokens=S,
    )
    leaf = _leaf_by_name(analysis, "hc_norm")
    sh = analysis.shapes.values[leaf.uid]
    cost = analysis.cost.values[leaf.uid]
    tr = traffic.derive(analysis).leaves().values[leaf.uid]

    assert [int(value_of(x)) for x in sh.ins[0]] == [B, S, flat_dim]
    assert [int(value_of(x)) for x in sh.out] == [B, S, flat_dim]
    assert int(value_of(cost.params)) == flat_dim
    assert int(value_of(cost.flops)) == 4 * B * S * flat_dim
    assert int(value_of(tr.act_reads)) == B * S * flat_dim * bpe
    assert int(value_of(tr.act_writes)) == B * S * flat_dim * bpe
    assert int(value_of(tr.weight_reads)) == flat_dim * bpe


def test_group_size_invalid_literals_refused_at_load() -> None:
    for bad_dims in (
        {"dim": "512", "group_size": "0"},
        {"dim": "512", "group_size": "-4"},
        {"dim": "512", "group_size": "1.5"},
        {"dim": "512", "group_size": "300"},
        {"dim": "512", "group_size": "1024"},
        {"dim": "d_model", "group_size": ""},
    ):
        with pytest.raises(ValueError, match=r"group_size|divisible"):
            BlockGraph(
                role="block",
                graph={
                    "norm": GraphNode(
                        op="rmsnorm_one_plus", inputs=["x"], dims=bad_dims,
                        weight_axes=[{"replicated": True}],
                    ),
                },
                outputs=["norm"],
            )


def test_group_size_non_divisor_refused_at_eval() -> None:
    block = BlockGraph(
        role="block",
        graph={
            "norm": GraphNode(
                op="rmsnorm_one_plus", inputs=["x"],
                dims={"dim": "d_model", "group_size": "d_head"},
                weight_axes=[{"replicated": True}],
            ),
        },
        outputs=["norm"],
    )
    for bad_group in (300, 0, -8, 1024):
        with pytest.raises(SpecRefusal, match=r"group_size|divisible"):
            _build_single_block_analysis(
                block,
                {"d_model": "config.hidden_size", "d_head": "config.head_dim"},
                {"hidden_size": 512, "head_dim": bad_group},
            )


def test_group_size_symbolic_contract_records_and_checks_points() -> None:
    contract = OP_REGISTRY["rmsnorm_one_plus"].input_contract
    assert contract is not None
    G = sp.Symbol("G")
    with assuming() as ledger:
        msg = contract([(2, 16, 512)], {"dim": 512, "group_size": G})
    assert msg is None
    assert ledger.held
    assert all(a.holds({"G": 128}) for a in ledger.held)
    assert not all(a.holds({"G": 300}) for a in ledger.held)
    assert not all(a.holds({"G": 0}) for a in ledger.held)
    assert not all(a.holds({"G": -4}) for a in ledger.held)
    assert not all(a.holds({"G": 1024}) for a in ledger.held)
    with pytest.raises(SpecRefusal, match="divisible"):
        for a in ledger.held:
            a.at({"G": 300})
    assert contract([(2, 16, 512)], {"dim": 512, "group_size": 1.5}) is not None


def test_qwen38_flash_next_checkpoint_paths_and_norm_ops() -> None:
    resolved = resolve_snapshot("Qwen/Qwen3.8-Flash-Next")
    analysis = Deployment(Program.of(resolved)).at(batch=1, input_tokens=16).analyze()

    leaves = [n for n in analysis.program.nodes() if not n.children]
    # Every former split-gain norm on Qwen3.8-Flash-Next is now `rmsnorm_one_plus`,
    # leaving zero `rmsnorm_unscaled` nodes in the model.
    assert [n.display_path for n in leaves if n.op == "rmsnorm_unscaled"] == []

    # Gated DeltaNet `norm` (RMSNormGated) is standard `x * weight` and MUST
    # stay `rmsnorm`, never migrated to `rmsnorm_one_plus`.
    gdn_norms = [n for n in leaves if n.display_path == "linear_attn.norm"
                 or n.display_path.endswith(".linear_attn.norm")]
    assert gdn_norms and all(n.op == "rmsnorm" for n in gdn_norms)

    one_plus_paths = {n.display_path for n in leaves if n.op == "rmsnorm_one_plus"}
    for suffix in (
        "attn_hyper_connection.hc_norm",
        "mlp_hyper_connection.hc_norm",
        "ple.norm_key",
        "ple.norm_query",
        "ple.norm_conv",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "self_attn.indexer.q_layernorm",
        "self_attn.index_k_pool.indexer.k_layernorm",
        "model.language_model.hyper_connection_mixer.hc_norm",
        "mtp.pre_fc_norm_embedding",
        "mtp.pre_fc_norm_hidden",
        "mtp.hyper_connection_mixer.hc_norm",
    ):
        assert any(p.endswith(suffix) for p in one_plus_paths), (
            f"missing rmsnorm_one_plus leaf ending with {suffix!r}"
        )

    # Checkpoint weight paths and shapes stay bit-identical to safetensors.
    by_module = {row.tensor.module: tuple(int(value_of(x)) for x in row.tensor.shape)
                 for row in analysis.tensors()}
    assert by_module["model.language_model.hyper_connection_mixer.hc_norm"] == (10240,)
    assert by_module["model.language_model.layers.X.attn_hyper_connection.hc_norm"] == (10240,)
    assert by_module["model.language_model.layers.X.mlp_hyper_connection.hc_norm"] == (10240,)
    assert by_module["model.language_model.layers.X.ple.norm_key"] == (10240,)
    assert by_module["model.language_model.layers.X.ple.norm_query"] == (10240,)
    assert by_module["model.language_model.layers.X.ple.norm_conv"] == (10240,)
    assert by_module["model.language_model.layers.X.self_attn.q_norm"] == (256,)
    assert by_module["model.language_model.layers.X.self_attn.k_norm"] == (256,)
    assert by_module["model.language_model.layers.X.self_attn.indexer.q_layernorm"] == (128,)
    assert by_module["model.language_model.layers.X.self_attn.indexer.k_layernorm"] == (128,)
    assert by_module["mtp.pre_fc_norm_embedding"] == (2560,)
    assert by_module["mtp.pre_fc_norm_hidden"] == (10240,)
    assert by_module["mtp.hyper_connection_mixer.hc_norm"] == (10240,)


def test_qwen_fusion_plans_port_identity_and_unfused_1pass_traffic() -> None:
    assert "fused_qk_rmsnorm_rope_gate_split_gain" not in FUSION_SCHEMES
    assert "fused_qk_rmsnorm_rope_gate_split_gain" not in op_bindings()

    resolved = resolve_snapshot("Qwen/Qwen3.8-Flash-Next")
    B, S = 2, 256
    analysis = Deployment(Program.of(resolved)).at(batch=B, input_tokens=S).analyze()
    card = CardEnvironment.of(get_gpu("H100-SXM"))
    dep = ServingDeployment.at(activation_dtype="BF16")

    # vLLM fuses all 5 Qwen plans with weight-free activation ports.
    vllm_fused, _ = Framework.of(
        get_binding("vllm").deployed(dep), FUSION_SCHEMES, card,
    ).rewrite(analysis.program, analysis)
    by_op = {}
    for node in vllm_fused.nodes():
        if isinstance(node, FusedNode):
            by_op.setdefault(node.op, set()).add(node.operand_ports)

    assert by_op["hc_combine_norm"] == {(("injection",), ("block",), ("residual",))}
    assert by_op["ple_gate"] == {(("key",), ("query",), ("value",))}
    assert by_op["fused_qk_rmsnorm_rope_gate"] == {(("q_gate",), ("k",))}
    assert by_op["qsa_index_q_norm_rope"] == {(("q",),)}
    assert by_op["qsa_index_k_compress_store"] == {(("raw_key",),)}

    # sglang prefill leaves PLE norms unfused; each must be a single 1-pass
    # rmsnorm_one_plus leaf with exact BF16 HBM bytes (2*N*2 + D*2).
    sgl_fused, _ = Framework.of(
        get_binding("sglang").deployed(dep), FUSION_SCHEMES, card,
    ).rewrite(analysis.program, analysis)
    sgl_ple_norms = [
        n for n in sgl_fused.nodes()
        if not n.children and n.op == "rmsnorm_one_plus"
        and n.display_path.startswith("ple.norm_")
    ]
    assert {n.name for n in sgl_ple_norms} == {"norm_key", "norm_query", "norm_conv"}
    tr_map = traffic.derive(analysis).leaves().values
    flat_dim = 4 * 2560
    for node in sgl_ple_norms:
        tr = tr_map[node.uid]
        assert int(value_of(tr.act_reads)) == B * S * flat_dim * 2
        assert int(value_of(tr.act_writes)) == B * S * flat_dim * 2
        assert int(value_of(tr.weight_reads)) == flat_dim * 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
