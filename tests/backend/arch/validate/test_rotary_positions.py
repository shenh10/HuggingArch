"""Multimodal RoPE: the rotation that reads three position streams.

Qwen3-VL, Qwen3.5 and Qwen3.8 rotate their text tokens by temporal, height
and width positions (`mrope_section` in the rope parameters). The arithmetic
per rotated element is a rotation's either way, so FLOPs and bytes cannot see
the difference; the kernel can. vLLM builds `MRotaryEmbedding` from
`mrope_section` (layers/rotary_embedding/__init__.py:102-111) and runs q and k
through `triton_mrope` in one launch (mrope.py:374-381); sglang's Qwen3-MoE
attention, which Qwen3-VL-MoE uses (qwen3_vl_moe.py:32), keeps it out of the
fused qk-norm+rope kernel (qwen3_moe.py:515-530).
"""
from __future__ import annotations

import json
import dataclasses
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.fusion import Framework
from backend.arch.eval.program import Program
from backend.arch.eval.transforms import Deployment, rebind_decode_variants
from backend.arch.loader import SpecLoader
from backend.arch.ops import OP_REGISTRY
from backend.arch.validate._rotary_positions import (
    config_position_axes, config_rotation, run_rotary_position_check)
from backend.inference.framework_bindings import (UNKNOWN_CARD, CardEnvironment,
                                                  ServingDeployment,
                                                  get_binding)
from backend.inference.fusion_plans import FUSION_SCHEMES
from backend.inference.gpu_specs import get_gpu
from tests.snapshots import shared_loader

SNAPSHOTS = PROJECT_ROOT / "backend" / "arch" / "snapshots"
MROPE_MODELS = ("Qwen__Qwen3-VL-235B-A22B-Instruct", "Qwen__Qwen3.5-35B-A3B",
                "Qwen__Qwen3.8-27B")


def _config(stem: str):
    return json.loads((SNAPSHOTS / f"{stem}.json").read_text())["config"]


def _resolved(stem: str):
    return shared_loader().match(_config(stem), model_id=stem.replace("__", "/", 1))


def _fused_rotations(program: Program, framework: str):
    """The rotation kernels on a BF16 H100 with every server flag the
    binding reads turned on: the widest the framework fuses, in every stack
    of the checkpoint (the language model's and each encoder's)."""
    binding = get_binding(framework)
    binding = binding.deployed(ServingDeployment.at(
        activation_dtype="BF16",
        server_flags={name: True for name in binding.server_flag_names()}))
    analysis = Deployment(program).at(input_tokens=128).checkpoint()
    fused, _ = Framework.of(binding, FUSION_SCHEMES,
                            CardEnvironment.of(get_gpu("H100-SXM"))).rewrite(
        analysis.program, analysis)
    return {n.op for n in fused.walked_nodes()
            if not n.children and "rope" in n.op}


def test_mrope_does_the_work_of_a_rotation():
    """Section layout chooses which cos row a channel reads, nothing more:
    `mrope` and `rope_emb` agree on FLOPs, parameters and shape, 3-D or 4-D."""
    mrope, rope_emb = OP_REGISTRY["mrope"], OP_REGISTRY["rope_emb"]
    dims = {"B": 2, "s_ctx": 16, "dim": 64, "n_heads": 4}
    assert mrope.flops_fn(dims) == rope_emb.flops_fn(dims)
    assert mrope.params_fn(dims) == rope_emb.params_fn(dims) == 0
    assert (mrope.shape_in, mrope.alt_shape_in, mrope.shape_out) == (
        rope_emb.shape_in, rope_emb.alt_shape_in, rope_emb.shape_out)
    assert mrope.rotary_position_axes == 3
    assert OP_REGISTRY["rope"].rotary_position_axes == 1
    assert rope_emb.rotary_position_axes == 1


@pytest.mark.parametrize("stem", MROPE_MODELS)
def test_a_multimodal_rope_model_rotates_its_text_with_mrope(stem):
    """Every text-path rotation of a model whose rope parameters carry
    `mrope_section` is `mrope`; its vision tower's 2-D rotation is not text
    and is `rope_2d`. The spec passes the config check."""
    resolved = _resolved(stem)
    program = Program.of(resolved)
    text = {n.op for n in program.nodes()
            if not n.children and n.uid not in program.encoder_uids
            and OP_REGISTRY.get(n.op) is not None
            and OP_REGISTRY[n.op].rotary_position_axes}
    assert text == {"mrope"}
    assert config_position_axes(resolved.language_config()[1]) == 3
    assert run_rotary_position_check(resolved, _config(stem)) == []


def test_sglang_does_not_fuse_qk_norm_with_multimodal_rope():
    """Qwen3-VL-MoE in sglang: qk-norm runs on its own and the two mrope
    rotations are one `MRotaryEmbedding` launch — `fused_qk_mrope`, not
    `fused_qk_norm_rope`, even with the server flag on. Qwen3-30B-A3B, the
    one-position `Qwen3MoeForCausalLM`, gets the fused kernel; dense
    Qwen3-8B has no fused path in sglang (`Qwen3Attention`) and keeps the
    rope kernel."""
    vl = Program.of(_resolved("Qwen__Qwen3-VL-235B-A22B-Instruct"))
    # the text tower's pair, and the vision tower's two-axis rotations,
    # which no q/k plan fuses (vLLM runs them through `ApplyRotaryEmb`)
    assert _fused_rotations(vl, "sglang") == {"fused_qk_mrope", "rope_2d"}
    assert _fused_rotations(vl, "vllm") == {"fused_qk_mrope", "rope_2d"}
    moe = Program.of(_resolved("Qwen__Qwen3-30B-A3B"))
    assert _fused_rotations(moe, "sglang") == {"fused_qk_norm_rope"}
    assert _fused_rotations(moe, "vllm") == {"fused_qk_rope"}
    dense = Program.of(_resolved("Qwen__Qwen3-8B"))
    assert _fused_rotations(dense, "sglang") == {"fused_qk_rope"}
    assert _fused_rotations(dense, "vllm") == {"fused_qk_rope"}


def test_output_gated_qwen_attention_runs_one_prologue_kernel():
    """Qwen3.5 / Qwen3.8 / Qwen4-Exp: the q|gate split, both per-head norms,
    the partial rotation (one position or mrope) and the gate copy are one
    launch in both frameworks on CUDA (vLLM `fused_qk_rmsnorm_rope_gate`,
    sglang `fused_qk_gemma_rmsnorm_rope_gate`), so no `fused_qk_mrope` and
    no `fused_qk_rope` remains on their attention. The QSA layers of
    Qwen3.8-Flash-Next use `rmsnorm_one_plus` and match the same one plan
    via `op_choices`. Their indexer rotates its query every step and its
    pooled key once per block, when the block is cached — two rotations at
    different times, not a q/k pair — and neither is a rotary launch of its
    own on CUDA: the query's norm + rope is `qsa_index_q_norm_rope` and, in
    prefill, the key's pool + norm + rope + store is
    `qsa_index_k_compress_store` (vLLM `qsa_prepare`, sglang
    `qsa_index_q_norm_rope_store` / `qsa_index_k_compress_store`).
    Qwen3-Next is vLLM's only: sglang keeps its separate norm and rotary."""
    one_launch = {"fused_qk_rmsnorm_rope_gate"}
    for stem, rest in (("Qwen__Qwen3.5-35B-A3B", {"rope_2d"}),
                       ("Qwen__Qwen3.8-27B", {"rope_2d"}),
                       ("Qwen__Qwen3.8-2.4T-A95B", set())):
        program = Program.of(_resolved(stem))
        for framework in ("vllm", "sglang"):
            assert _fused_rotations(program, framework) == (
                one_launch | rest), (stem, framework)
    flash = Program.of(_resolved("Qwen__Qwen3.8-Flash-Next"))
    for framework in ("vllm", "sglang"):
        assert _fused_rotations(flash, framework) == {
            "fused_qk_rmsnorm_rope_gate", "qsa_index_q_norm_rope",
            "rope_2d"}
    coder_next = Program.of(_resolved("Qwen__Qwen3-Coder-Next"))
    assert _fused_rotations(coder_next, "vllm") == one_launch
    # sglang rotates the partial rope lanes in place, so the slices and the
    # re-join around the rotation are that launch's too (287fa757e).
    assert _fused_rotations(coder_next, "sglang") == {"fused_qk_rope_partial"}


def test_the_gated_prologue_kernel_is_cuda_only():
    """Off CUDA neither framework takes the prologue kernel; the mrope pair
    is the multimodal rotary kernel again."""
    program = Program.of(_resolved("Qwen__Qwen3.8-27B"))
    binding = get_binding("vllm").deployed(
        ServingDeployment.of(activation_dtype="BF16"))
    analysis = Deployment(program).at(input_tokens=128).analyze()
    fused, _ = Framework.of(binding, FUSION_SCHEMES,
                            CardEnvironment(0, "rocm", frozenset())).rewrite(
        analysis.program, analysis)
    ops = {n.op for n in fused.nodes() if not n.children}
    assert "fused_qk_mrope" in ops
    assert "fused_qk_rmsnorm_rope_gate" not in ops


def test_minimax_m3_norms_and_rotates_q_and_k_in_one_launch():
    """MiniMax-M3: per-head QK norm + partial rotation (64 of 128 dims) is one
    launch in both frameworks — vLLM `fused_minimax_m3_qknorm_rope_kv_insert`,
    sglang `minimax_qknorm_rope`, whose gate asks rotary_dim 64. GLM-4.5 has
    the same attention graph and keeps a separate norm and rotary kernel. No
    snapshot: the spec is resolved from the cached config."""
    from backend.analyzer import fetch_config
    from backend.arch.loader import SpecLoader
    loader = SpecLoader()
    m3 = Program.of(loader.resolve(
        loader.get("minimax_m3"), fetch_config("MiniMaxAI/MiniMax-M3"),
        model_id="MiniMaxAI/MiniMax-M3"))
    glm = Program.of(_resolved("zai-org__GLM-4.5"))
    for framework in ("vllm", "sglang"):
        # the vision tower's rotation stays the plain rope kernel
        assert _fused_rotations(m3, framework) == {
            "fused_qk_norm_partial_rope", "fused_qk_rope"}
        assert "fused_qk_norm_partial_rope" not in _fused_rotations(
            glm, framework)


def test_the_rotation_is_the_same_cost():
    """Moving Qwen3-VL to `mrope` changes no FLOP and no parameter."""
    program = Program.of(_resolved("Qwen__Qwen3-VL-235B-A22B-Instruct"))
    analysis = Deployment(program).at(batch=1, input_tokens=64).analyze()
    flops = {n.uid: analysis.cost.values[n.uid].flops for n in program.nodes()
             if n.op == "mrope" and not n.children}
    dims = analysis.binding
    per_rotation = 3 * 64 * int(dims["d_head"])
    q_heads, kv_heads = int(dims["n_heads"]), int(dims["n_kv_heads"])
    assert sorted(set(int(v) for v in flops.values())) == sorted(
        {per_rotation * q_heads, per_rotation * kv_heads})


def test_config_rotation_follows_the_framework_dispatch():
    """`mrope_section` is three streams under `MRotaryEmbedding`; rope type
    xdrope (HunyuanOCR, four sections) is `XDRotaryEmbedding`, keyed by
    `xdrope_section` whether the config spells its sections that way or HF
    has normalised them to `mrope_section`; a plain rope is one stream."""
    assert config_rotation(
        {"rope_scaling": {"mrope_section": [24, 20, 20]}}
    ) == ("mrope_section", 3)
    assert config_rotation(
        {"rope_parameters": {"rope_type": "xdrope",
                             "xdrope_section": [16, 16, 16, 16]}}
    ) == ("xdrope_section", 4)
    assert config_rotation(
        {"rope_parameters": {"type": "xdrope",
                             "mrope_section": [16, 16, 16, 16]}}
    ) == ("xdrope_section", 4)
    assert config_rotation({"rope_theta": 10000}) == ("", 1)
    hunyuan = _resolved("tencent__HunyuanOCR")
    assert config_position_axes(hunyuan.language_config()[1]) == 4


def test_the_rotation_is_read_from_the_language_models_config():
    """A multimodal config's rope parameters are its language model's: the
    check reads them where the spec binds `d_model`, so a rope mapping at
    the root of a config whose backbone is `text_config` is not the text
    rotation. Both HF spellings stating different rotations is refused."""
    stem = "Qwen__Qwen3-VL-235B-A22B-Instruct"
    config = json.loads(json.dumps(_config(stem)))
    config["rope_scaling"] = {"rope_type": "xdrope",
                              "xdrope_section": [16, 16, 16, 16]}
    assert run_rotary_position_check(_resolved(stem), config) == []
    with pytest.raises(ValueError, match="different rotations"):
        config_rotation({"rope_scaling": {"mrope_section": [24, 20, 20]},
                         "rope_parameters": {"rope_type": "default"}})


def test_hunyuan_ocr_rotates_its_text_with_xdrope():
    """HunyuanOCR's text rotation is `xdrope` and passes the config check;
    under vLLM it is not folded into the text path's q/k rotary kernel
    (`fused_qk_rope`): `XDRotaryEmbedding` runs `ApplyRotaryEmb` per
    tensor, so each node stays its own kernel."""
    stem = "tencent__HunyuanOCR"
    resolved = _resolved(stem)
    program = Program.of(resolved)
    text = {n.op for n in program.nodes()
            if not n.children and n.uid not in program.encoder_uids
            and OP_REGISTRY.get(n.op) is not None
            and OP_REGISTRY[n.op].rotary_position_axes}
    assert text == {"xdrope"}
    assert run_rotary_position_check(resolved, _config(stem)) == []
    assert _fused_rotations(program, "vllm") == {"xdrope"}


def test_xdrope_does_the_work_of_a_rotation():
    """Which position stream a channel section reads changes nothing per
    element: `xdrope` and `rope` agree on FLOPs, parameters and shape."""
    xdrope, rope = OP_REGISTRY["xdrope"], OP_REGISTRY["rope"]
    dims = {"B": 2, "s_ctx": 16, "dim": 128, "n_heads": 4}
    assert xdrope.flops_fn(dims) == rope.flops_fn(dims)
    assert xdrope.params_fn(dims) == rope.params_fn(dims) == 0
    assert (xdrope.shape_in, xdrope.shape_out, xdrope.couples_on) == (
        rope.shape_in, rope.shape_out, rope.couples_on)


def test_a_one_position_rotation_under_xdrope_is_refused_with_its_fix():
    """An xdrope config with a spec that rotates by one position: every text
    rotation is named, and the message says to write `op: xdrope`."""
    resolved = _resolved("Qwen__Qwen3-8B")
    config = {**_config("Qwen__Qwen3-8B"),
              "rope_scaling": {"rope_type": "xdrope", "alpha": 1000.0,
                               "xdrope_section": [16, 16, 16, 16]}}
    findings = run_rotary_position_check(resolved, config)
    assert {f.op for f in findings} == {"rope"}
    assert len(findings) == 2
    assert all("`xdrope_section`" in f.detail and "op: xdrope" in f.detail
               for f in findings)


def test_mrope_under_an_xdrope_config_is_refused():
    """Three streams by `mrope_section` is not the four-stream XD kernel."""
    stem = "Qwen__Qwen3-VL-235B-A22B-Instruct"
    config = json.loads(json.dumps(_config(stem)))
    config["text_config"]["rope_scaling"] = {
        "rope_type": "xdrope", "xdrope_section": [16, 16, 16, 16]}
    findings = run_rotary_position_check(_resolved(stem), config)
    assert findings and {f.op for f in findings} == {"mrope"}
    assert all("op: xdrope" in f.detail for f in findings)


def test_a_one_position_rotation_under_mrope_section_is_refused_with_its_fix():
    """Qwen3-VL's config with a spec that rotates by one position: every text
    rotation is named, and the message says what to write."""
    resolved = _resolved("Qwen__Qwen3-8B")
    config = {**_config("Qwen__Qwen3-8B"),
              "rope_scaling": {"mrope_section": [24, 20, 20]}}
    findings = run_rotary_position_check(resolved, config)
    assert {f.op for f in findings} == {"rope"}
    assert len(findings) == 2
    assert all("op: mrope" in f.detail and "params: { rope: mrope }" in f.detail
               for f in findings)


def test_a_text_model_without_mrope_section_rotates_as_its_hf_class_does():
    """Qwen3.8-2.4T's text-only config carries no `mrope_section`, yet
    `Qwen3_5MoeTextRotaryEmbedding` sections by its default [11, 11, 10] and
    rotates by three streams (modeling_qwen3_5_moe.py:162, :193). A config
    without a section list does not decide the rotation, so the spec's
    `mrope` passes the check. The MTP layer, which transformers drops and the
    spec takes from vLLM, rotates by one position (`rope_emb`)."""
    stem = "Qwen__Qwen3.8-2.4T-A95B"
    resolved = _resolved(stem)
    program = Program.of(resolved)
    text = {n.op for n in program.nodes()
            if not n.children and n.uid not in program.encoder_uids
            and OP_REGISTRY.get(n.op) is not None
            and OP_REGISTRY[n.op].rotary_position_axes}
    assert config_rotation(_config(stem)) == ("", 1)
    assert text == {"mrope", "rope_emb"}
    assert run_rotary_position_check(resolved, _config(stem)) == []


def test_a_vision_tower_rotates_by_its_grid():
    """A vision tower rotates each patch by its (h, w) grid position: vLLM
    builds the cos/sin rows from both axes and applies them with
    `ApplyRotaryEmb` (qwen2_5_vl.py, kimi_k25_vit.py's 2-D table,
    mimo_v2_omni.py). Every encoder rotation of these models is `rope_2d`,
    except MiMo's audio transformer, which rotates by one position per token,
    and none is fused into a q/k kernel under vLLM."""
    expected = {
        "Qwen__Qwen3-VL-235B-A22B-Instruct": {"rope_2d"},
        "Qwen__Qwen3.8-27B": {"rope_2d"},
        "moonshotai__Kimi-K2.5": {"rope_2d"},
        "moonshotai__Kimi-K3": {"rope_2d"},
        "XiaomiMiMo__MiMo-V2.6-Pro-RL": {"rope_2d", "rope"},
    }
    for stem, ops in expected.items():
        program = Program.of(_resolved(stem))
        encoder = {n.op for n in program.nodes()
                   if not n.children and n.uid in program.encoder_uids
                   and OP_REGISTRY.get(n.op) is not None
                   and OP_REGISTRY[n.op].rotary_position_axes}
        assert encoder == ops, stem
        analysis = Deployment(program).at(input_tokens=128).checkpoint()
        fused, _ = Framework.of(get_binding("vllm"),
                                FUSION_SCHEMES, UNKNOWN_CARD).rewrite(analysis.program, analysis)
        assert "rope_2d" in {n.op for n in fused.nodes()
                             if not n.children and n.uid in fused.encoder_uids}, stem


def test_rope_2d_does_the_work_of_a_rotation():
    """Which position stream a channel half reads changes nothing per
    element: `rope_2d` and `rope` agree on FLOPs, parameters and shape."""
    rope_2d, rope = OP_REGISTRY["rope_2d"], OP_REGISTRY["rope"]
    dims = {"B": 2, "s_ctx": 16, "dim": 64, "n_heads": 4}
    assert rope_2d.flops_fn(dims) == rope.flops_fn(dims)
    assert rope_2d.params_fn(dims) == rope.params_fn(dims) == 0
    assert (rope_2d.shape_in, rope_2d.shape_out, rope_2d.couples_on) == (
        rope.shape_in, rope.shape_out, rope.couples_on)
    assert rope_2d.rotary_position_axes == 2


def test_an_encoder_rotation_reading_three_streams_is_refused(monkeypatch):
    """Multimodal RoPE is the text decoder's rotation; an encoder rotation
    reading three streams is named with what to write."""
    monkeypatch.setitem(OP_REGISTRY, "rope_2d", dataclasses.replace(
        OP_REGISTRY["rope_2d"], rotary_position_axes=3))
    stem = "Qwen__Qwen3-VL-235B-A22B-Instruct"
    findings = run_rotary_position_check(_resolved(stem), _config(stem))
    assert findings and {f.op for f in findings} == {"rope_2d"}
    assert all("encoder rotation" in f.detail and "op: rope_2d" in f.detail
               for f in findings)


def _load_inline_mla_spec(yaml_text: str, config: dict, *, tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "demo.yaml").write_text(yaml_text)
    loader = SpecLoader(overlay_model_dirs=[str(models_dir)])
    spec = loader.load_model_spec(str(models_dir / "demo.yaml"))
    return loader.resolve(spec, config, model_id="demo/mla")


_MLA_BASE_CFG = {
    "model_type": "_test_mla_mrope_forwarding",
    "torch_dtype": "bfloat16",
    "hidden_size": 64,
    "num_attention_heads": 4,
    "qk_nope_head_dim": 16,
    "qk_rope_head_dim": 8,
    "v_head_dim": 16,
    "kv_lora_rank": 32,
    "q_lora_rank": 32,
    "index_n_heads": 4,
    "index_head_dim": 16,
    "index_topk": 16,
    "intermediate_size": 128,
    "vocab_size": 256,
    "num_hidden_layers": 2,
    "max_position_embeddings": 128,
    "rope_parameters": {
        "rope_type": "default",
        "mrope_section": [4, 2, 2],
    },
}


def _mla_dsa_yaml(layer0_attn: str, layer1_attn: str, *, include_layer2: bool = False) -> str:
    layer1_reads = (
        ', reads_from: { dsa_topk: "0" }'
        if "_shared" in layer1_attn
        else ""
    )
    assign = [
        '        - { type: full, range: ["0", "0"] }',
        f'        - {{ type: second, range: ["1", "1"]{layer1_reads} }}',
    ]
    lmap = [
        f"        full:   {{ template: pre_norm, params: {{ attn: {layer0_attn}, ffn: swiglu_ffn, norm: rmsnorm }} }}",
        f"        second: {{ template: pre_norm, params: {{ attn: {layer1_attn}, ffn: swiglu_ffn, norm: rmsnorm }} }}",
    ]
    if include_layer2:
        assign.append('        - { type: third, range: ["2", "2"] }')
        lmap.append(
            "        third:  { template: pre_norm, params: { attn: mla_dsa_gated_sink_attention, ffn: swiglu_ffn, norm: rmsnorm } }"
        )
    return f"""
match:
  model_type: [_test_mla_mrope_forwarding]
dims:
  d_model: config.hidden_size
  n_heads: config.num_attention_heads
  d_qk_nope: config.qk_nope_head_dim
  d_qk_rope: config.qk_rope_head_dim
  d_v_head: config.v_head_dim
  d_kv_lora: config.kv_lora_rank
  d_q_lora: config.q_lora_rank
  n_indexer_heads: config.index_n_heads
  d_indexer_head: config.index_head_dim
  n_topk_keys: config.index_topk
  d_ffn: config.intermediate_size
  n_vocab: config.vocab_size
  n_layers: config.num_hidden_layers
  s_max: config.max_position_embeddings
model_inputs:
  input_ids: {{ kind: tokens }}
model:
  - {{ name: embed_tokens, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
       dims: {{ n_vocab: n_vocab, d_model: d_model }},
       weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
  - name: layers
    repeat: n_layers
    inputs: [embed_tokens]
    streams:
      hidden: {{ edge_kind: activation, carries: true }}
      dsa_topk: {{ edge_kind: activation, shape: [B, s_query, n_topk_keys] }}
    per_layer:
      assign:
{chr(10).join(assign)}
      map:
{chr(10).join(lmap)}
  - {{ name: norm, op: rmsnorm, dim: d_model, inputs: [layers], weight_axes: [{{ replicated: true }}] }}
  - {{ name: lm_head, op: linear, boundary_role: output_head, inputs: [norm],
       dims: {{ in: d_model, out: n_vocab }},
       weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
"""


def _absorbed_rotary_ops_by_block(resolved, phase: str) -> dict[str, dict[str, str]]:
    rebound = rebind_decode_variants(resolved, phase)
    assert rebound is not None, f"expected decode_variant rebind in {phase}"
    prog = Program.of(rebound)
    assert any(n.op == "per_head_linear" for n in prog.nodes() if not n.children), (
        f"expected absorbed MLA form in {phase}"
    )
    by_block: dict[str, dict[str, str]] = {}
    for n in prog.nodes():
        if n.children:
            continue
        spec = OP_REGISTRY.get(n.op)
        if spec is None or not spec.rotary_position_axes:
            continue
        parent_key = n.parent.op if n.parent is not None else "<root>"
        by_block.setdefault(parent_key, {})[n.name] = n.op
    return by_block


def test_rebind_decode_variants_forwards_mrope_param_on_mla_dsa(tmp_path):
    """`params: { rope: mrope }` on library `mla_dsa_gated_sink_attention` and
    `_shared` must survive `rebind_decode_variants` in BOTH prefill and decode
    absorbed forms — never silently falling back to default `rope_emb`."""
    yaml_text = _mla_dsa_yaml(
        "{ template: mla_dsa_gated_sink_attention, params: { rope: mrope } }",
        "{ template: mla_dsa_gated_sink_attention_shared, params: { rope: mrope } }",
    )
    resolved = _load_inline_mla_spec(yaml_text, _MLA_BASE_CFG, tmp_path=tmp_path)
    for phase in ("prefill", "decode"):
        by_block = _absorbed_rotary_ops_by_block(resolved, phase)
        full_rotations = by_block["mla_dsa_gated_sink_attention__rope-mrope"]
        shared_rotations = by_block["mla_dsa_gated_sink_attention_shared__rope-mrope"]
        assert set(full_rotations) == {
            "q_pe_rope", "k_pe_rope", "indexer.q_pe_rope", "indexer.k_pe_rope",
        }, (phase, full_rotations)
        assert set(full_rotations.values()) == {"mrope"}, (phase, full_rotations)
        assert set(shared_rotations) == {"q_pe_rope", "k_pe_rope"}, (phase, shared_rotations)
        assert set(shared_rotations.values()) == {"mrope"}, (phase, shared_rotations)
    assert run_rotary_position_check(resolved, _MLA_BASE_CFG) == []


def test_rebind_decode_variants_isolates_sibling_rope_bindings(tmp_path):
    """One model combining explicit `rope_emb`, explicit `mrope`, and default
    `rope_emb` specializations of the same `decode_variant` component must keep
    each layer's absorbed rotation isolated (no global `twin_name` clobber)."""
    cfg = {**_MLA_BASE_CFG, "num_hidden_layers": 3, "rope_parameters": {"rope_type": "default"}}
    yaml_text = _mla_dsa_yaml(
        "{ template: mla_dsa_gated_sink_attention, params: { rope: rope_emb } }",
        "{ template: mla_dsa_gated_sink_attention, params: { rope: mrope } }",
        include_layer2=True,
    )
    resolved = _load_inline_mla_spec(yaml_text, cfg, tmp_path=tmp_path)
    for phase in ("prefill", "decode"):
        by_block = _absorbed_rotary_ops_by_block(resolved, phase)
        assert set(by_block["mla_dsa_gated_sink_attention__rope-rope_emb"].values()) == {
            "rope_emb",
        }, (phase, by_block)
        assert set(by_block["mla_dsa_gated_sink_attention__rope-mrope"].values()) == {
            "mrope",
        }, (phase, by_block)
        assert set(by_block["mla_dsa_gated_sink_attention"].values()) == {
            "rope_emb",
        }, (phase, by_block)


def test_rotary_position_check_flags_missing_mrope_in_prefill_and_decode(tmp_path):
    """Counterfactual: dropping `params: { rope: mrope }` under an
    `mrope_section` config turns `_rotary_positions` red in base, prefill
    absorbed, AND decode absorbed forms."""
    yaml_text = _mla_dsa_yaml(
        "mla_dsa_gated_sink_attention",
        "mla_dsa_gated_sink_attention_shared",
    )
    resolved = _load_inline_mla_spec(yaml_text, _MLA_BASE_CFG, tmp_path=tmp_path)
    for candidate in (
        resolved,
        rebind_decode_variants(resolved, "prefill"),
        rebind_decode_variants(resolved, "decode"),
    ):
        assert candidate is not None
        findings = run_rotary_position_check(candidate, _MLA_BASE_CFG)
        assert findings
        assert {f.op for f in findings} == {"rope_emb"}
        assert all("op: mrope" in f.detail for f in findings)


def test_rotary_position_check_catches_decode_only_rotation_downgrade(tmp_path):
    """Counterfactual: if base prefill runs `mrope` cleanly while `decode_variant`
    silently downgrades back to `rope_emb`, `run_rotary_position_check` must
    still flag the decode form directly."""
    yaml_text = """
match:
  model_type: [_test_decode_only_rotary_downgrade]
dims:
  d_model: config.hidden_size
  n_heads: config.num_attention_heads
  d_head: "d_model // n_heads"
  n_vocab: config.vocab_size
  n_layers: config.num_hidden_layers
blocks:
  attn_prefill:
    input_kinds: [activation]
    role: attention
    decode_variant: attn_decode_bad
    input_kinds: [activation]
    cache:
      family: MHA
      entries:
        - { edge_kind: cache, node: k_rope, kind: kv }
        - { edge_kind: cache, node: v_h, kind: kv }
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      k: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      v: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      q_h: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      k_h: { op: head_split, in: k, dims: { n_heads: n_heads, d_head: d_head } }
      v_h: { op: head_split, in: v, dims: { n_heads: n_heads, d_head: d_head } }
      q_rope: { op: mrope, in: q_h, dim: d_head }
      k_rope: { op: mrope, in: k_h, dim: d_head }
      score: { op: attention_score, in: [q_rope, k_rope], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, v_h], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  attn_decode_bad:
    input_kinds: [activation]
    role: attention
    input_kinds: [activation]
    cache:
      family: MHA
      entries:
        - { edge_kind: cache, node: k_rope, kind: kv }
        - { edge_kind: cache, node: v_h, kind: kv }
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      k: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      v: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      q_h: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      k_h: { op: head_split, in: k, dims: { n_heads: n_heads, d_head: d_head } }
      v_h: { op: head_split, in: v, dims: { n_heads: n_heads, d_head: d_head } }
      q_rope: { op: rope_emb, in: q_h, dim: d_head }
      k_rope: { op: rope_emb, in: k_h, dim: d_head }
      score: { op: attention_score, in: [q_rope, k_rope], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, v_h], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
model_inputs:
  input_ids: { kind: tokens }
model:
  - { name: embed_tokens, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    repeat: n_layers
    template: attn_prefill
    inputs: [embed_tokens]
    streams: {hidden: { edge_kind: activation, carries: true } }
  - { name: lm_head, op: linear, boundary_role: output_head, inputs: [layers],
      dims: { in: d_model, out: n_vocab }, weight_axes: [{ replicated: true }, { replicated: true }] }
"""
    cfg = {
        "model_type": "_test_decode_only_rotary_downgrade",
        "torch_dtype": "bfloat16",
        "hidden_size": 32,
        "num_attention_heads": 4,
        "vocab_size": 64,
        "num_hidden_layers": 1,
        "rope_parameters": {"rope_type": "default", "mrope_section": [4, 2, 2]},
    }
    resolved = _load_inline_mla_spec(yaml_text, cfg, tmp_path=tmp_path)
    findings = run_rotary_position_check(resolved, cfg)
    assert len(findings) == 2
    assert {f.op for f in findings} == {"rope_emb"}
    assert all("decode `decode_variant`" in f.detail for f in findings)


def test_rebind_decode_variants_refuses_unbound_required_twin_param(tmp_path):
    """If a synthesized block's `decode_variant` declares a required param slot
    with no default that the caller did not bind, `rebind_decode_variants` must
    fail loudly rather than leave an unresolved `<param>` node."""
    yaml_text = """
match:
  model_type: [_test_unbound_twin_param]
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
blocks:
  blk:
    input_kinds: [activation]
    params:
      act: { kind: component, default: silu }
    decode_variant: blk_dec
    graph:
      a: { op: <act>, in: x, dim: d_model }
    outputs: [a]
  blk_dec:
    input_kinds: [activation]
    params:
      act: { kind: component, default: silu }
      extra: { kind: component }
    graph:
      a: { op: <act>, in: x, dim: d_model }
      b: { op: <extra>, in: a, dim: d_model }
    outputs: [b]
model_inputs:
  input_ids: { kind: tokens }
model:
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - { name: mid, template: blk, params: { act: relu }, inputs: [embed] }
  - { name: head, op: linear, boundary_role: output_head, inputs: [mid],
      dims: { in: d_model, out: n_vocab }, weight_axes: [{ replicated: true }, { replicated: true }] }
"""
    cfg = {
        "model_type": "_test_unbound_twin_param",
        "torch_dtype": "bfloat16",
        "hidden_size": 16,
        "vocab_size": 32,
    }
    resolved = _load_inline_mla_spec(yaml_text, cfg, tmp_path=tmp_path)
    with pytest.raises(ValueError, match="parameter <extra>"):
        rebind_decode_variants(resolved, "decode")
