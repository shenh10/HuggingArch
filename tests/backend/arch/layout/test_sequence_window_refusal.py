"""Refusal ownership and capability naming for `geometry.step_kv` and
`geometry.sequence_window` over real `Program` / `Deployment` walks.

- Cached `sliding_window_kv` and `kv_cache_view` pass under prefill CP
  (`_finalize_cached_producer` gathers their producer whole).
- Uncached `step_kv` on a cut sequence axis raises `EngineGap` naming
  `"step_kv on a cut sequence axis"`, never `"windowed KV under CP in prefill"`.
- Cached `kv_cache_view` / `sliding_window_kv` under `sequence_parallel=True`
  (in prefill and decode) raise `EngineGap` naming the op under sequence
  parallelism.
- A cached marker wired to an uncached producer raises `SpecRefusal`, not
  `EngineGap`.
- A cached producer still arriving cut on `resident_sequence_family` stays a
  loud `ValueError` (engine bug), never swallowed by `EngineGap`.
"""
from __future__ import annotations

from dataclasses import replace
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.program import Program
from backend.arch.eval.refusal import (
    EngineGap,
    LayoutRefusal,
    SpecRefusal,
    refusal_node,
)
from backend.arch.eval.transforms import Deployment
from backend.arch.layout.edge import EdgeState
from backend.arch.layout.geometry import sequence_window
from backend.arch.layout.layout import Replicated, sharded
from backend.arch.layout.parallel_config import ParallelConfig
from backend.arch.layout.propagation import LayoutPropagation
from backend.arch.loader import SpecLoader
from backend.arch.validate._analysable import ENGINE_KIND, SPEC_KIND, Refusal
from backend.hf.header import SafetensorsHeader
from tests.snapshots import shared_program


def _inline_program(name: str, yaml_text: str) -> Program:
    base = Path(tempfile.mkdtemp())
    for sub in ("components/library", "components/adapters",
                "components/drafts", "models"):
        (base / sub).mkdir(parents=True)
    (base / "models" / f"{name}.yaml").write_text(yaml_text, encoding="utf-8")
    resolved = SpecLoader(base_dir=str(base)).match(
        {"model_type": name, "torch_dtype": "bfloat16", "hidden_size": 8,
         "vocab_size": 32},
        model_id=name, header=SafetensorsHeader.from_tensors({}),
    )
    assert resolved is not None
    return Program.of(resolved)


def _window_spec(name: str, *, cached: bool, op: str = "sliding_window_kv") -> str:
    cache_line = (
        "    cache: { family: MLA, entries: [{ node: prod, kind: latent }] }\n"
        if cached else ""
    )
    win_dims = (
        "s_live: s_window" if op == "step_kv" else "s_window: s_window"
    )
    return f"""\
match: {{ model_type: [{name}], model_id: [{name}] }}
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "1"
  s_window: "4"
blocks:
  blk:
{cache_line}    graph:
      prod: {{ op: rmsnorm, in: x, dim: d_model,
               weight_axes: [{{ replicated: true }}] }}
      win: {{ op: {op}, in: prod, dims: {{ {win_dims} }} }}
    outputs: [win]
model_inputs:
  input_ids: {{ kind: tokens }}
model:
  - {{ name: embed, op: embedding, inputs: [input_ids],
       boundary_role: input_embedding,
       dims: {{ n_vocab: n_vocab, d_model: d_model }},
       weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
  - {{ name: layers, template: blk, repeat: n_layers, inputs: [embed],
       streams: {{ hidden: {{ carries: true }} }} }}
  - {{ name: head, op: linear, boundary_role: output_head,
       dims: {{ in: d_model, out: n_vocab }}, inputs: [layers],
       weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
"""


def test_cached_kv_markers_pass_under_prefill_cp():
    """Cached `sliding_window_kv` (DeepSeek-V4-Pro) and `kv_cache_view`
    (DeepSeek-V3) walk clean under prefill CP."""
    cp8 = ParallelConfig(cp=8, cp_scheme="ulysses")
    for model_id in ("deepseek-ai__DeepSeek-V4-Pro",
                     "deepseek-ai__DeepSeek-V3"):
        dep = replace(
            Deployment(shared_program(model_id)).at(batch=1, input_tokens=1024),
            config=cp8,
        )
        dep.analyze()


def test_step_kv_under_prefill_cp_raises_owned_engine_gap():
    """DeepSeek-V4.1-Flash DSpark's uncached `step_kv` (`attn.kv_live`) raises
    an owned `EngineGap` with accurate capability naming."""
    dep = replace(
        Deployment(shared_program("deepseek-ai__DeepSeek-V4.1-Flash")).at(
            batch=1, input_tokens=1024),
        config=ParallelConfig(cp=8, cp_scheme="ulysses"),
    )
    with pytest.raises(EngineGap) as caught:
        dep.analyze()
    exc = caught.value
    assert type(exc) is EngineGap
    assert refusal_node(exc) == "attn.kv_live__dsv41_dspark_attention"
    assert exc.capability == "step_kv on a cut sequence axis"
    refusal = Refusal.of(exc, deployment="cp8", stage="prefill")
    assert refusal.kind == ENGINE_KIND
    assert refusal.node == "attn.kv_live__dsv41_dspark_attention"
    assert refusal.capability == "step_kv on a cut sequence axis"


def test_kv_cache_view_under_sequence_parallel_raises_accurate_engine_gap():
    """Non-CP `sequence_parallel=True` on MLA `kv_cache_view` names sequence
    parallelism, not CP or windowed KV."""
    sp = ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True)
    dep = replace(
        Deployment(shared_program("deepseek-ai__DeepSeek-V3")).at(
            batch=1, input_tokens=1024),
        config=sp,
    )
    with pytest.raises(EngineGap) as caught:
        dep.analyze()
    exc = caught.value
    assert type(exc) is EngineGap
    assert refusal_node(exc) == "self_attn.kv_latent_read__mla_attention"
    assert exc.capability == "kv_cache_view under sequence parallelism"
    refusal = Refusal.of(exc, deployment="tp2+sp", stage="prefill")
    assert refusal.kind == ENGINE_KIND
    assert refusal.capability == "kv_cache_view under sequence parallelism"


def test_sliding_window_kv_under_sequence_parallel_prefill_and_decode():
    """`sliding_window_kv` under `sequence_parallel=True` raises an accurate
    `EngineGap` in both prefill and decode (never hardcoded to CP/prefill)."""
    sp = ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True)
    program = shared_program("deepseek-ai__DeepSeek-V4-Pro")
    for phase, s_verify in (("prefill", 1), ("decode", 2)):
        dep = Deployment(program).at(
            batch=1, input_tokens=1024, output_tokens=1024,
            s_prefix_cached=0, s_verify=s_verify,
        )
        if phase == "decode":
            dep = dep.during("decode")
        dep = replace(dep, config=sp)
        with pytest.raises(EngineGap) as caught:
            dep.analyze()
        exc = caught.value
        assert type(exc) is EngineGap
        assert refusal_node(exc) == "attn.kv_window__dsv4_hca_attention"
        assert exc.capability == "sliding_window_kv under sequence parallelism"
        refusal = Refusal.of(exc, deployment="tp2+sp", stage=phase)
        assert refusal.kind == ENGINE_KIND
        assert refusal.capability == "sliding_window_kv under sequence parallelism"


def test_uncached_sliding_window_kv_under_cut_sequence_is_spec_refusal():
    """Wiring `sliding_window_kv` to a producer omitted from `cache.entries`
    raises `SpecRefusal`, not `EngineGap`."""
    program = _inline_program(
        "uncached_win", _window_spec("uncached_win", cached=False))
    dep = replace(
        Deployment(program).at(batch=1, input_tokens=16),
        config=ParallelConfig(cp=2, cp_scheme="ulysses"),
    )
    with pytest.raises(SpecRefusal) as caught:
        dep.analyze()
    exc = caught.value
    assert type(exc) is SpecRefusal
    assert exc.declaration == "cache.entries"
    assert refusal_node(exc) == "win__blk"
    refusal = Refusal.of(exc, deployment="cp2", stage="prefill")
    assert refusal.kind == SPEC_KIND
    assert refusal.declaration == "cache.entries"


def test_step_kv_under_sequence_parallel_prefill_and_decode():
    """`step_kv` under non-CP `sequence_parallel=True` raises the same accurate
    `EngineGap` in both prefill and decode."""
    program = _inline_program(
        "live_sp", _window_spec("live_sp", cached=False, op="step_kv"))
    sp = ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True)
    for phase, s_verify in (("prefill", 1), ("decode", 2)):
        dep = Deployment(program).at(
            batch=1, input_tokens=16, output_tokens=16,
            s_prefix_cached=0, s_verify=s_verify,
        )
        if phase == "decode":
            dep = dep.during("decode")
        dep = replace(dep, config=sp)
        with pytest.raises(EngineGap) as caught:
            dep.analyze()
        exc = caught.value
        assert type(exc) is EngineGap
        assert refusal_node(exc) == "win__blk"
        assert exc.capability == "step_kv on a cut sequence axis"
        refusal = Refusal.of(exc, deployment="tp2+sp", stage=phase)
        assert refusal.kind == ENGINE_KIND
        assert refusal.capability == "step_kv on a cut sequence axis"


def test_cached_producer_still_cut_on_resident_cp_stays_loud_value_error():
    """If `_finalize_cached_producer` fails to gather a declared cached
    producer on `resident_sequence_family`, `sequence_window` raises plain
    `ValueError` (loud engine bug) rather than swallowing it as `EngineGap`."""
    program = _inline_program(
        "cached_win", _window_spec("cached_win", cached=True)).lowered()
    prod = next(n for n in program.nodes() if n.op == "rmsnorm")
    win = next(n for n in program.nodes() if n.op == "sliding_window_kv")
    rule = LayoutPropagation.of(
        ParallelConfig(cp=2, cp_scheme="ulysses"),
        "prefill",
        cached_producers=frozenset({prod.uid}),
        program=program,
    )
    cp = rule.resident_sequence_family
    assert cp is not None
    rep = Replicated(rule.universe)
    cut_state = EdgeState((rep, sharded(cp), rep))
    with pytest.raises(ValueError, match="did not publish whole rows") as caught:
        sequence_window(rule, win, [cut_state], [[1, 16, 8]])
    assert type(caught.value) is ValueError
    assert not isinstance(caught.value, LayoutRefusal)
