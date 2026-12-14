"""Generic borrowed-KV feature unions and causal live-row law."""
from __future__ import annotations

import os
import sys
import tempfile
from functools import reduce
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.cache import (
    borrowed_by_call, context_span_gaps, derive as derive_cache,
)
from backend.arch.eval.dim import value_of
from backend.arch.eval.program import Program
from backend.arch.eval.traffic import Traffic, derive as derive_traffic
from backend.arch.eval.transforms import Deployment
from backend.arch.loader import SpecLoader
from backend.arch.ops import OP_REGISTRY
from backend.arch.eval.fusion import Framework
from backend.inference.framework_bindings import (
    CardEnvironment, ServingDeployment, get_binding,
)
from backend.inference.fusion_plans import FUSION_SCHEMES
from backend.inference.gpu_specs import get_gpu
from backend.arch.validate._type_contracts import check_field_contracts


SPEC = """
match: { model_type: [_test_borrowed_kv_feature_union] }
dim_symbols:
  n_dfly_layers:
    kind: whole
    group: mtp_speculative
    meaning: rows of the synthetic borrowed-KV draft stack
  n_dfly_local_window:
    kind: whole
    group: mtp_speculative
    meaning: always-attended history rows before the live draft block
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "2"
  n_dfly_layers: "2"
  n_heads: "2"
  d_qk_nope: "8"
  d_qk_rope: "4"
  d_v_head: "8"
  d_kv_lora: "8"
  d_q_lora: "8"
  n_topk_keys: "8"
  n_indexer_heads: "2"
  d_indexer_head: "16"
  n_verify: "7"
  n_dfly_local_window: "0"
blocks:
  target_blk:
    graph:
      attn: { op: mla_dsa_gated_sink_attention, in: x, params: { rope: rope_emb } }
    outputs: [attn]
  shared_target_blk:
    graph:
      attn: { op: mla_dsa_gated_sink_attention_shared, in: x, params: { rope: rope_emb } }
    outputs: [attn]
  draft_blk:
    graph:
      attn: { op: mla_dsa_gated_sink_borrowed_kv_attention, in: x, params: { rope: rope_emb } }
    outputs: [attn]
model_inputs: { input_ids: { kind: tokens } }
model:
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams:
      hidden: { carries: true }
      dsa_topk: {}
      mla_latent: {}
      mla_rope_key: {}
    template: target_blk
  - name: dfly
    group: true
    aux_kind: speculative
    checkpoint: { prefix: dfly, index: local }
    inputs: [layers]
    layers:
      - name: draft_layers
        repeat: n_dfly_layers
        template: draft_blk
        inputs: [layers]
        streams:
          hidden: { carries: true }
        reads_from:
          dsa_topk: { stack: layers, map: config.dfly_target_index_layer }
          mla_latent: { stack: layers, map: config.dfly_target_kv_layers }
          mla_rope_key: { stack: layers, map: config.dfly_target_kv_layers }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers],
      weight_axes: [{ replicated: true }, { replicated: true }] }
"""

CONFIG = {
    "model_type": "_test_borrowed_kv_feature_union",
    "hidden_size": 32,
    "vocab_size": 64,
    "torch_dtype": "bfloat16",
    "dfly_target_index_layer": [0, 1],
    "dfly_target_kv_layers": [0, 1],
}

SHARED_SPEC = SPEC.replace(
    "    template: target_blk",
    """    per_layer:
      assign:
        - { type: target_blk, layers: ["0"] }
        - { type: shared_target_blk, rest: true, reads_from: { dsa_topk: "0" } }
      map:
        target_blk: { template: target_blk }
        shared_target_blk: { template: shared_target_blk }""",
)
SHARED_CONFIG = {
    **CONFIG,
    "dfly_target_index_layer": [0, 0],
    "dfly_target_kv_layers": [1, 1],
}

BAD_SPEC = """
match: { model_type: [_test_borrowed_kv_bad_v] }
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "1"
  n_heads: "2"
  d_head: "8"
blocks:
  bad_attn:
    role: attention
    cache:
      family: GQA
      entries: []
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: "n_heads * d_head" }, weight_axes: [{ replicated: true }, { replicated: true }] }
      k_proj: { op: linear, in: x, dims: { in: d_model, out: d_head }, weight_axes: [{ replicated: true }, { replicated: true }] }
      v_proj: { op: linear, in: x, dims: { in: d_model, out: d_head }, weight_axes: [{ replicated: true }, { replicated: true }] }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      k_cached: { op: kv_cache_view, in: k_proj, dims: { compress_ratio: "1" } }
      v_cached: { op: kv_cache_view, in: v_proj, dims: { compress_ratio: "1" } }
      k_live: { op: step_kv, in: k_proj, dims: { s_live: s_ctx, causal: "1" } }
      v_live: { op: step_kv, in: v_proj, dims: { s_live: s_ctx } }
      k_union: { op: kv_stream_concat, in: [k_cached, k_live] }
      v_union: { op: kv_stream_concat, in: [v_cached, v_live] }
      kh: { op: head_broadcast, in: k_union, dims: { n_heads: n_heads } }
      vh: { op: head_broadcast, in: v_union, dims: { n_heads: n_heads } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, vh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: "n_heads * d_head", out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  blk: { graph: { a: { op: bad_attn, in: x } }, outputs: [a] }
model_inputs: { input_ids: { kind: tokens } }
model:
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: { hidden: { carries: true } }
    template: blk
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers], weight_axes: [{ replicated: true }, { replicated: true }] }
"""

REAL_HY4_SHAPE_SPEC = reduce(
    lambda text, replacement: text.replace(*replacement), (
        ('n_topk_keys: "8"', 'n_topk_keys: "2048"'),
        ('d_qk_nope: "8"', 'd_qk_nope: "128"'),
        ('d_qk_rope: "4"', 'd_qk_rope: "64"'),
        ('d_v_head: "8"', 'd_v_head: "128"'),
        ('d_kv_lora: "8"', 'd_kv_lora: "512"'),
        ('d_q_lora: "8"', 'd_q_lora: "128"'),
        ('d_indexer_head: "16"', 'd_indexer_head: "128"'),
    ), SPEC,
)
MROPE_SPEC = SPEC.replace("rope: rope_emb", "rope: mrope")


def _resolve_spec(text: str = SPEC, config: dict = CONFIG):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(text)
        path = f.name
    loader = SpecLoader()
    try:
        spec = loader.load_model_spec(path)
    finally:
        os.unlink(path)
    resolved = loader.resolve(spec, config)
    assert resolved is not None
    return resolved


def _resolved():
    return _resolve_spec()


def _decode_analysis(*, batch: int = 1):
    return (
        Deployment(Program.of(_resolved()))
        .at(batch=batch, input_tokens=7, s_verify=7)
        .during("decode", cache_len=8)
        .analyze()
    )


def _read_traffic(analysis):
    layer = derive_traffic(analysis)
    total = Traffic.sum(
        layer.values[part.node.uid].scaled(part.count)
        for part in analysis.program.contributions
        if part.node.uid in layer.values
    )
    return int(total.act_reads) + int(total.kv_reads)


def test_causal_step_kv_counts_the_live_triangle_not_the_rectangle():
    spec = OP_REGISTRY["step_kv"]
    dims = {"s_query": 7, "s_live": 7, "s_past": 8, "s_kv": 15,
            "s_pairs": 105, "causal": 1}
    assert int(value_of(spec.kv_pairs_per_step_fn(dims))) == 28
    dims.pop("causal")
    assert int(value_of(spec.kv_pairs_per_step_fn(dims))) == 49
    assert spec.call_site_dims_contract({"causal": "2"}) is not None
    assert spec.call_site_dims_contract({"causal": "1"}) is None
    assert spec.call_site_dims_contract({"s_live": 7}) is None


def test_borrowed_kv_read_traffic_scales_exactly_with_batch():
    one = _read_traffic(_decode_analysis(batch=1))
    four = _read_traffic(_decode_analysis(batch=4))
    assert four == 4 * one


def test_real_hy4_decode_keeps_stream_rows_selection_slots_and_widths_apart():
    analysis = (
        Deployment(Program.of(_resolve_spec(REAL_HY4_SHAPE_SPEC)))
        .at(batch=1, input_tokens=7, s_verify=7)
        .during("decode", cache_len=2048)
        .analyze()
    )
    nodes = {node.name: node for node in analysis.program.language_nodes()}
    k_union = nodes["k_union"]
    v_union = nodes["v_union"]
    selection = nodes["borrowed_topk"]

    assert int(value_of(analysis.kv_lengths[k_union.uid].read)) == 2055
    assert int(value_of(analysis.kv_lengths[v_union.uid].read)) == 2055
    assert int(value_of(analysis.kv_lengths[k_union.uid].pairs)) == 14364
    assert int(value_of(analysis.shapes[selection.uid].out[-1])) == 2176
    assert int(value_of(analysis.shapes[nodes["target_k"].uid].out[-1])) == 576
    assert int(value_of(
        analysis.shapes[nodes["target_latent_view"].uid].out[-1])) == 512


def test_one_cached_row_and_one_live_row_do_not_erase_the_live_branch():
    analysis = (
        Deployment(Program.of(_resolved()))
        .at(batch=1, input_tokens=1, s_verify=1)
        .during("decode", cache_len=1)
        .analyze()
    )
    nodes = {node.name: node for node in analysis.program.language_nodes()}
    live = nodes["live_latent"]
    k_union = nodes["k_union"]
    v_union = nodes["v_union"]
    assert int(value_of(analysis.kv_lengths[live.uid].read)) == 1
    assert int(value_of(analysis.kv_lengths[k_union.uid].read)) == 2
    assert int(value_of(analysis.kv_lengths[v_union.uid].read)) == 2
    assert context_span_gaps(analysis) == ()


def test_both_serving_frameworks_fuse_mrope_and_sparse_sink_in_both_phases():
    serving = ServingDeployment.at(activation_dtype="BF16")
    card = CardEnvironment.of(get_gpu("H100-SXM"))
    for phase in ("prefill", "decode"):
        deployment = Deployment(
            Program.of(_resolve_spec(MROPE_SPEC))
        ).at(batch=1, input_tokens=7, s_verify=7)
        if phase == "decode":
            deployment = deployment.during("decode", cache_len=8)
        analysis = deployment.analyze()
        for framework in ("vllm", "sglang"):
            binding = get_binding(framework)
            assert binding is not None
            fused, _ = Framework.of(
                binding.deployed(serving), FUSION_SCHEMES, card,
            ).rewrite(analysis.program, analysis)
            ops = {node.op for node in fused.nodes()}
            assert "fused_qk_mrope" in ops, (framework, phase, ops)
            assert "flash_dsa_sink" in ops, (framework, phase, ops)
            assert not ({"dsa_attention_score", "dsa_softmax",
                         "dsa_attention_apply"} & ops), (
                framework, phase, ops,
            )


def test_borrowed_feature_union_owns_no_slots_and_keeps_k_v_laws_agreed():
    analysis = _decode_analysis()
    nodes = {node.name: node for node in analysis.program.language_nodes()}
    target = nodes["target_latent_view"]
    live = nodes["live_latent"]
    k_union = nodes["k_union"]
    v_union = nodes["v_union"]
    selection = nodes["borrowed_topk"]

    assert int(value_of(analysis.kv_lengths[target.uid].read)) == 8
    assert int(value_of(analysis.kv_lengths[live.uid].read)) == 7
    assert int(value_of(analysis.kv_lengths[k_union.uid].read)) == 15
    assert int(value_of(analysis.kv_lengths[v_union.uid].read)) == 15
    assert int(value_of(analysis.kv_lengths[k_union.uid].pairs)) == 84
    assert analysis.kv_lengths[k_union.uid].read == analysis.kv_lengths[v_union.uid].read

    # 128-aligned selection slots are physical padding; they are not 15 K/V
    # rows and must not become the stream's pair law.
    assert int(value_of(analysis.shapes[selection.uid].out[-1])) == 128

    assert context_span_gaps(analysis) == ()
    derived = derive_cache(analysis)
    borrowed = borrowed_by_call(analysis)
    draft_calls = [
        node for node in analysis.program.language_nodes()
        if node.op == "mla_dsa_gated_sink_borrowed_kv_attention"
    ]
    assert draft_calls
    for call in draft_calls:
        assert call.uid not in derived.values
        reads = borrowed[call]
        assert {ref.tensor for ref in reads} == {
            "kv_a_layernorm", "k_pe_rope",
        }


def test_shared_indexer_targets_publish_borrowed_kv_streams():
    resolved = _resolve_spec(SHARED_SPEC, SHARED_CONFIG)
    program = Program.of(resolved)
    shared_targets = [
        node for node in program.language_nodes()
        if node.op == "mla_dsa_gated_sink_attention_shared"
    ]
    assert shared_targets
    for stream in ("mla_latent", "mla_rope_key"):
        # Layer 1 is the shared-indexer target selected by SHARED_SPEC.
        assert ((1,), 1, stream) in program.ir.stream_writes

    analysis = (
        Deployment(program)
        .at(batch=1, input_tokens=7, s_verify=7)
        .during("decode", cache_len=8)
        .analyze()
    )
    assert context_span_gaps(analysis) == ()
    assert borrowed_by_call(analysis)


def test_kv_context_agreement_gate_refuses_a_divergent_v_stream():
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(BAD_SPEC)
        path = f.name
    loader = SpecLoader()
    try:
        spec = loader.load_model_spec(path)
    finally:
        os.unlink(path)
    resolved = loader.resolve(spec, {
        "model_type": "_test_borrowed_kv_bad_v", "hidden_size": 16,
        "vocab_size": 32, "torch_dtype": "bfloat16",
    })
    assert resolved is not None
    analysis = Deployment(Program.of(resolved)).at(
        batch=1, input_tokens=32,
        s_verify=7,
    ).during("decode", cache_len=32).analyze()
    findings = check_field_contracts(resolved, analysis=analysis)
    assert any(finding.kind == "kv_context_law_disagreement"
               for finding in findings)
