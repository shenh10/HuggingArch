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
from typing import Mapping, Optional

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval import cache as eval_cache
from backend.arch.eval.cache import cached_node_uids
from backend.arch.eval.program import Program
from backend.arch.eval.refusal import (
    EngineGap,
    LayoutRefusal,
    SpecRefusal,
    refusal_node,
)
from backend.arch.eval.transforms import Deployment
from backend.arch.layout.attention_plan import head_repartition_kv_cache_region
from backend.arch.layout.edge import EdgeState
from backend.arch.layout.geometry import sequence_window
from backend.arch.layout.layout import Replicated, sharded
from backend.arch.layout.parallel_config import ParallelConfig
from backend.arch.layout.propagation import LayoutPropagation
from backend.arch.loader import SpecLoader
from backend.arch.validate._analysable import ENGINE_KIND, SPEC_KIND, Refusal
from backend.hf.header import SafetensorsHeader
from tests.snapshots import shared_program

LIBRARY_DIR = PROJECT_ROOT / "backend" / "arch" / "components" / "library"


def _inline_program(
    name: str,
    yaml_text: str,
    *,
    components: Optional[Mapping[str, str]] = None,
    copy_library: tuple[str, ...] = (),
    hidden_size: int = 8,
) -> Program:
    base = Path(tempfile.mkdtemp())
    for sub in ("components/library", "components/adapters",
                "components/drafts", "models"):
        (base / sub).mkdir(parents=True)
    for cname in copy_library:
        (base / "components" / "library" / f"{cname}.yaml").write_text(
            (LIBRARY_DIR / f"{cname}.yaml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    for cname, cyaml in (components or {}).items():
        (base / "components" / "library" / f"{cname}.yaml").write_text(
            cyaml, encoding="utf-8"
        )
    (base / "models" / f"{name}.yaml").write_text(yaml_text, encoding="utf-8")
    resolved = SpecLoader(base_dir=str(base)).match(
        {"model_type": name, "torch_dtype": "bfloat16",
         "hidden_size": hidden_size, "vocab_size": 32},
        model_id=name, header=SafetensorsHeader.from_tensors({}),
    )
    assert resolved is not None
    return Program.of(resolved)


def _window_program(
    name: str, *, cached: bool, op: str = "sliding_window_kv"
) -> Program:
    """Build a minimal `Program` whose KV marker lives inside a component so
    `cache.entries` truly registers `prod` in `cached_node_uids`."""
    cache_line = (
        "cache: { family: MLA, entries: [{ node: prod, kind: latent }] }\n"
        if cached else ""
    )
    win_dims = (
        "s_live: s_window" if op == "step_kv" else "s_window: s_window"
    )
    comp_yaml = f"""\
{cache_line}graph:
  prod: {{ op: rmsnorm, in: x, dim: d_model,
           weight_axes: [{{ replicated: true }}] }}
  win: {{ op: {op}, in: prod, dims: {{ {win_dims} }} }}
outputs: [win]
"""
    model_yaml = f"""\
match: {{ model_type: [{name}], model_id: [{name}] }}
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "1"
  s_window: "4"
blocks:
  blk:
    graph:
      sub: {{ op: win_comp, in: x }}
    outputs: [sub]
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
    return _inline_program(name, model_yaml, components={"win_comp": comp_yaml})


def _main_attention_kv_view_program(name: str, *, cached: bool) -> Program:
    """Build a minimal main-attention component whose `kv_cache_view` feeds
    `attention_score`/`attention_apply` so Ulysses includes it in
    `head_repartition_kv_cache_region`."""
    cache_block = (
        "cache:\n"
        "  family: MLA\n"
        "  entries:\n"
        "    - { node: kv_norm, kind: latent }\n"
        if cached else ""
    )
    comp_yaml = f"""\
{cache_block}graph:
  q_proj: {{ op: linear, in: x, dims: {{ in: d_model, out: "n_heads * d_head" }},
             weight_axes: [{{ world: attention, parts: n_heads, fit: replica_cells }},
                           {{ replicated: true }}] }}
  q_heads: {{ op: head_split, in: q_proj, dims: {{ n_heads: n_heads, d_head: d_head }} }}
  kv_norm: {{ op: rmsnorm, in: x, dim: d_model, weight_axes: [{{ replicated: true }}] }}
  kv_read: {{ op: kv_cache_view, in: kv_norm, dims: {{ compress_ratio: "1" }} }}
  k_proj: {{ op: linear, in: kv_read, dims: {{ in: d_model, out: "n_heads * d_head" }},
             weight_axes: [{{ world: attention, parts: n_heads, fit: replica_cells }},
                           {{ replicated: true }}] }}
  v_proj: {{ op: linear, in: kv_read, dims: {{ in: d_model, out: "n_heads * d_head" }},
             weight_axes: [{{ world: attention, parts: n_heads, fit: replica_cells }},
                           {{ replicated: true }}] }}
  k_heads: {{ op: head_split, in: k_proj, dims: {{ n_heads: n_heads, d_head: d_head }} }}
  v_heads: {{ op: head_split, in: v_proj, dims: {{ n_heads: n_heads, d_head: d_head }} }}
  scores: {{ op: attention_score, in: [q_heads, k_heads],
             dims: {{ n_heads: n_heads, n_kv_heads: n_heads, d_head: d_head }} }}
  probs: {{ op: softmax, in: scores, dims: {{ n_heads: n_heads }} }}
  attn_out: {{ op: attention_apply, in: [probs, v_heads],
               dims: {{ n_heads: n_heads, n_kv_heads: n_heads, d_head: d_head }} }}
  out: {{ op: head_merge, in: attn_out, dims: {{ n_heads: n_heads, d_head: d_head }} }}
  o_proj: {{ op: linear, in: out, dims: {{ in: "n_heads * d_head", out: d_model }},
             weight_axes: [{{ replicated: true }},
                           {{ world: attention, parts: n_heads, fit: replica_cells }}] }}
outputs: [o_proj]
"""
    model_yaml = f"""\
match: {{ model_type: [{name}], model_id: [{name}] }}
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "1"
  n_heads: "4"
  n_kv_heads: "4"
  d_head: "4"
blocks:
  blk:
    graph:
      attn: {{ op: mini_attn, in: x }}
    outputs: [attn]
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
    return _inline_program(
        name,
        model_yaml,
        components={"mini_attn": comp_yaml},
        copy_library=("head_split", "head_merge"),
        hidden_size=16,
    )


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
    program = _window_program("uncached_win", cached=False)
    assert cached_node_uids(program.lowered()) == frozenset()
    dep = replace(
        Deployment(program).at(batch=1, input_tokens=16),
        config=ParallelConfig(cp=2, cp_scheme="ulysses"),
    )
    with pytest.raises(SpecRefusal) as caught:
        dep.analyze()
    exc = caught.value
    assert type(exc) is SpecRefusal
    assert exc.declaration == "cache.entries"
    assert refusal_node(exc) == "sub.win__win_comp"
    refusal = Refusal.of(exc, deployment="cp2", stage="prefill")
    assert refusal.kind == SPEC_KIND
    assert refusal.declaration == "cache.entries"


def test_step_kv_under_sequence_parallel_prefill_and_decode():
    """`step_kv` under non-CP `sequence_parallel=True` raises the same accurate
    `EngineGap` in both prefill and decode."""
    program = _window_program("live_sp", cached=False, op="step_kv")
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
        assert refusal_node(exc) == "sub.win__win_comp"
        assert exc.capability == "step_kv on a cut sequence axis"
        refusal = Refusal.of(exc, deployment="tp2+sp", stage=phase)
        assert refusal.kind == ENGINE_KIND
        assert refusal.capability == "step_kv on a cut sequence axis"


def test_cached_producer_still_cut_on_resident_cp_stays_loud_value_error():
    """If `_finalize_cached_producer` fails to gather a declared cached
    producer on `resident_sequence_family`, `sequence_window` raises plain
    `ValueError` (loud engine bug) rather than swallowing it as `EngineGap`."""
    program = _window_program("cached_win", cached=True)
    lowered = program.lowered()
    prod = next(n for n in lowered.nodes() if n.op == "rmsnorm")
    win = next(n for n in lowered.nodes() if n.op == "sliding_window_kv")
    cuids = cached_node_uids(lowered)
    assert prod.uid in cuids
    # Confirm the fixture is genuinely cached: prefill CP walks clean.
    replace(
        Deployment(program).at(batch=1, input_tokens=16),
        config=ParallelConfig(cp=2, cp_scheme="ulysses"),
    ).analyze()
    rule = LayoutPropagation.of(
        ParallelConfig(cp=2, cp_scheme="ulysses"),
        "prefill",
        cached_producers=cuids,
        program=lowered,
    )
    cp = rule.resident_sequence_family
    assert cp is not None
    rep = Replicated(rule.universe)
    cut_state = EdgeState((rep, sharded(cp), rep))
    with pytest.raises(ValueError, match="did not publish whole rows") as caught:
        sequence_window(rule, win, [cut_state], [[1, 16, 8]])
    assert type(caught.value) is ValueError
    assert not isinstance(caught.value, LayoutRefusal)


def test_cached_producer_through_head_split_passes_cp_and_raises_engine_gap_under_sp():
    """A legal cached producer wired through `head_split` into
    `sliding_window_kv` must pass prefill CP and raise `EngineGap` (never
    `SpecRefusal`) under `sequence_parallel=True`."""
    comp_yaml = """\
cache:
  family: GQA
  entries:
    - { node: prod, kind: kv }
graph:
  prod: { op: rmsnorm, in: x, dim: d_model,
          weight_axes: [{ replicated: true }] }
  split: { op: head_split, in: prod,
           dims: { n_heads: n_heads, d_head: d_head } }
  win: { op: sliding_window_kv, in: split, dims: { s_window: s_window } }
  merged: { op: head_merge, in: win,
            dims: { n_heads: n_heads, d_head: d_head } }
outputs: [merged]
"""
    model_yaml = """\
match: { model_type: [split_win], model_id: [split_win] }
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "1"
  n_heads: "2"
  d_head: "4"
  s_window: "4"
blocks:
  blk:
    graph:
      sub: { op: split_win_comp, in: x }
    outputs: [sub]
model_inputs:
  input_ids: { kind: tokens }
model:
  - { name: embed, op: embedding, inputs: [input_ids],
      boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model },
      weight_axes: [{ replicated: true }, { replicated: true }] }
  - { name: layers, template: blk, repeat: n_layers, inputs: [embed],
      streams: { hidden: { carries: true } } }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers],
      weight_axes: [{ replicated: true }, { replicated: true }] }
"""
    program = _inline_program(
        "split_win",
        model_yaml,
        components={"split_win_comp": comp_yaml},
        copy_library=("head_split", "head_merge"),
    )
    lowered = program.lowered()
    prod = next(n for n in lowered.nodes() if n.op == "rmsnorm")
    assert cached_node_uids(lowered) == frozenset({prod.uid})
    single = Deployment(program).at(batch=1, input_tokens=16).analyze()
    derived = eval_cache.derive(single)
    tensors = [t for c in derived.values.values() for t in c.tensors]
    prod_tensors = [t for t in tensors if t.node == prod.uid]
    assert len(prod_tensors) == 1
    assert str(prod_tensors[0].stored) == "Min(4, s_kv)"

    for scheme in ("ulysses", "pcp"):
        replace(
            Deployment(program).at(batch=1, input_tokens=16),
            config=ParallelConfig(cp=2, cp_scheme=scheme),
        ).analyze()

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
        assert refusal_node(exc) == "sub.win__split_win_comp"
        assert exc.capability == "sliding_window_kv under sequence parallelism"
        refusal = Refusal.of(exc, deployment="tp2+sp", stage=phase)
        assert refusal.kind == ENGINE_KIND
        assert refusal.capability == "sliding_window_kv under sequence parallelism"


def test_uncached_kv_cache_view_in_main_attention_is_spec_refusal_under_ulysses_and_pcp():
    """An uncached `kv_cache_view` feeding main attention must raise
    `SpecRefusal(declaration='cache.entries')` consistently under both Ulysses
    and PCP CP (never a contradictory `ValueError` under Ulysses), while a
    genuinely cached view still stays loud `ValueError` if its producer leaks
    a cut axis."""
    uncached = _main_attention_kv_view_program("uncached_main_kv", cached=False)
    low_uncached = uncached.lowered()
    kv_view = next(n for n in low_uncached.nodes() if n.op == "kv_cache_view")
    ulysses = ParallelConfig(cp=2, cp_scheme="ulysses")
    region = head_repartition_kv_cache_region(low_uncached, ulysses)
    assert kv_view.uid in region.views

    for scheme in ("ulysses", "pcp"):
        dep = replace(
            Deployment(uncached).at(batch=1, input_tokens=16),
            config=ParallelConfig(cp=2, cp_scheme=scheme),
        )
        with pytest.raises(SpecRefusal) as caught:
            dep.analyze()
        exc = caught.value
        assert type(exc) is SpecRefusal
        assert exc.declaration == "cache.entries"
        assert refusal_node(exc) == "attn.kv_read__mini_attn"
        refusal = Refusal.of(exc, deployment=f"cp2-{scheme}", stage="prefill")
        assert refusal.kind == SPEC_KIND
        assert refusal.declaration == "cache.entries"

    cached = _main_attention_kv_view_program("cached_main_kv", cached=True)
    low_cached = cached.lowered()
    kv_view_cached = next(n for n in low_cached.nodes() if n.op == "kv_cache_view")
    cuids = cached_node_uids(low_cached)
    assert cuids
    replace(
        Deployment(cached).at(batch=1, input_tokens=16),
        config=ulysses,
    ).analyze()
    rule = LayoutPropagation.of(
        ulysses, "prefill", cached_producers=cuids, program=low_cached,
    )
    assert kv_view_cached.uid in rule.head_repartition_kv_views
    cp = rule.resident_sequence_family
    assert cp is not None
    rep = Replicated(rule.universe)
    cut_state = EdgeState((rep, sharded(cp), rep))
    with pytest.raises(ValueError, match="did not publish whole rows") as caught:
        sequence_window(rule, kv_view_cached, [cut_state], [[1, 16, 16]])
    assert type(caught.value) is ValueError
    assert not isinstance(caught.value, LayoutRefusal)


def test_component_sliding_window_kv_on_direct_input_x_is_spec_refusal():
    """`sliding_window_kv(in: x)` inside a component reads the uncached
    component formal (`grafted=True`), not a borrowed cached stream, so CP
    raises `SpecRefusal(declaration='cache.entries')`, never `ValueError`."""
    comp_yaml = """\
graph:
  win: { op: sliding_window_kv, in: x, dims: { s_window: s_window } }
outputs: [win]
"""
    model_yaml = """\
match: { model_type: [direct_x_win], model_id: [direct_x_win] }
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "1"
  s_window: "4"
blocks:
  blk:
    graph:
      sub: { op: direct_x_comp, in: x }
    outputs: [sub]
model_inputs:
  input_ids: { kind: tokens }
model:
  - { name: embed, op: embedding, inputs: [input_ids],
      boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model },
      weight_axes: [{ replicated: true }, { replicated: true }] }
  - { name: layers, template: blk, repeat: n_layers, inputs: [embed],
      streams: { hidden: { carries: true } } }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers],
      weight_axes: [{ replicated: true }, { replicated: true }] }
"""
    program = _inline_program(
        "direct_x_win",
        model_yaml,
        components={"direct_x_comp": comp_yaml},
    )
    low = program.lowered()
    win = next(n for n in low.nodes() if n.op == "sliding_window_kv")
    assert win.inputs_obj[0].src is None
    assert win.inputs_obj[0].grafted is True

    for scheme in ("ulysses", "pcp"):
        dep = replace(
            Deployment(program).at(batch=1, input_tokens=16),
            config=ParallelConfig(cp=2, cp_scheme=scheme),
        )
        with pytest.raises(SpecRefusal) as caught:
            dep.analyze()
        exc = caught.value
        assert type(exc) is SpecRefusal
        assert exc.declaration == "cache.entries"
        assert refusal_node(exc) == "sub.win__direct_x_comp"
        refusal = Refusal.of(exc, deployment=f"cp2-{scheme}", stage="prefill")
        assert refusal.kind == SPEC_KIND
        assert refusal.declaration == "cache.entries"


def test_borrowed_cross_layer_cached_stream_is_not_mistaken_for_uncached():
    """A cross-layer borrowed cached stream (`csa2_indexer_shared_keys`'s
    `index_k`, `src=None, grafted=False`) resolves via
    `Program.block_stream_reads` to its cached producer, so SP raises
    `EngineGap` rather than `SpecRefusal` and leaked CP stays `ValueError`."""
    low = shared_program("deepseek-ai__DeepSeek-V4.1-Flash").lowered()
    k_cand = next(
        n for n in low.nodes()
        if n.display_path == "attn.indexer.k_cand__csa2_indexer_shared_keys"
    )
    assert k_cand.inputs_obj[0].src is None
    assert k_cand.inputs_obj[0].grafted is False
    assert k_cand.inputs_obj[0].external_sid == "index_k"
    producers = frozenset(
        low.output_leaf(low.by_uid(uid))[0].uid
        if low.by_uid(uid) is not None and low.by_uid(uid).children else uid
        for uid in cached_node_uids(low)
    )

    sp_rule = LayoutPropagation.of(
        ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True),
        "prefill",
        cached_producers=producers,
        program=low,
    )
    sp_family = sp_rule.residual_sequence_family
    assert sp_family is not None
    rep = Replicated(sp_rule.universe)
    with pytest.raises(EngineGap) as sp_caught:
        sequence_window(
            sp_rule, k_cand, [EdgeState((rep, sharded(sp_family), rep))],
            [[1, 16, 64]],
        )
    assert type(sp_caught.value) is EngineGap
    assert sp_caught.value.capability == "kv_cache_view under sequence parallelism"

    cp_rule = LayoutPropagation.of(
        ParallelConfig(cp=2, cp_scheme="pcp"),
        "prefill",
        cached_producers=producers,
        program=low,
    )
    cp_family = cp_rule.resident_sequence_family
    assert cp_family is not None
    rep_cp = Replicated(cp_rule.universe)
    with pytest.raises(ValueError, match="did not publish whole rows") as cp_caught:
        sequence_window(
            cp_rule, k_cand, [EdgeState((rep_cp, sharded(cp_family), rep_cp))],
            [[1, 16, 64]],
        )
    assert type(cp_caught.value) is ValueError
    assert not isinstance(cp_caught.value, LayoutRefusal)
