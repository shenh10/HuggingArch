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
        "cache: { family: MLA, entries: [{ edge_kind: cache, node: prod, kind: latent }] }\n"
        if cached else ""
    )
    win_dims = (
        "s_live: s_window" if op == "step_kv" else "s_window: s_window"
    )
    comp_yaml = f"""\
{cache_line}input_kinds: [activation]
graph:
  prod: {{ op: rmsnorm, in: x, dim: d_model,
           weight_axes: [{{ replicated: true }}] }}
  win: {{ op: {op}, in: prod, dims: {{ {win_dims} }} }}
outputs: [prod]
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
    input_kinds: [activation]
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
       streams: {{hidden: {{ edge_kind: activation, carries: true }} }} }}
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
        "    - { edge_kind: cache, node: kv_norm, kind: latent }\n"
        if cached else ""
    )
    comp_yaml = f"""\
{cache_block}input_kinds: [activation]
graph:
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
    input_kinds: [activation]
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
       streams: {{hidden: {{ edge_kind: activation, carries: true }} }} }}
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
    cut_state = EdgeState((rep, sharded(cp), rep), cached=True)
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
    - { edge_kind: cache, node: prod, kind: kv }
input_kinds: [activation]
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
    input_kinds: [activation]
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
      streams: {hidden: { edge_kind: activation, carries: true } } }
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
    cut_state = EdgeState((rep, sharded(cp), rep), cached=True)
    with pytest.raises(ValueError, match="did not publish whole rows") as caught:
        sequence_window(rule, kv_view_cached, [cut_state], [[1, 16, 16]])
    assert type(caught.value) is ValueError
    assert not isinstance(caught.value, LayoutRefusal)


def test_component_sliding_window_kv_on_direct_input_x_is_spec_refusal():
    """`sliding_window_kv(in: x)` inside a component reads the uncached
    component formal (`grafted=True`), not a borrowed cached stream, so CP
    raises `SpecRefusal(declaration='cache.entries')`, never `ValueError`."""
    comp_yaml = """\
input_kinds: [activation]
graph:
  win: { op: sliding_window_kv, in: x, dims: { s_window: s_window } }
  act: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
outputs: [act]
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
    input_kinds: [activation]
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
      streams: {hidden: { edge_kind: activation, carries: true } } }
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
    """End-to-end two-layer walk: a cross-layer borrowed cached stream
    (`reads: [index_k]`, `src=None, grafted=False`) carries `EdgeState.cached`
    along the forward walk so prefill CP passes and `sequence_parallel=True`
    raises `EngineGap` (never `SpecRefusal`). Also verifies DeepSeek-V4.1-Flash's
    `index_k` node shape (full-model SP on DeepSeek-V4.1-Flash currently stops
    earlier at `UniformFiberError`)."""
    prod_comp = """\
cache:
  family: MLA
  entries:
    - { edge_kind: cache, node: prod, kind: latent }
input_kinds: [activation]
graph:
  prod: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
outputs: [prod]
"""
    read_comp = """\
reads: [index_k]
read_kinds: { index_k: cache }
input_kinds: [activation]
graph:
  kv_view: { op: kv_cache_view, in: index_k, dims: { compress_ratio: "1" } }
outputs: [kv_view]
"""
    model_yaml = """\
match: { model_type: [borrowed_stream], model_id: [borrowed_stream] }
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "2"
blocks:
  blk0:
    stream_out: { index_k: p }
    stream_out_kinds: { index_k: cache }
    input_kinds: [activation]
    graph:
      p: { op: prod_comp, in: x }
      y: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [y]
  blk1:
    input_kinds: [activation]
    graph:
      u: { op: read_comp, in: x }
      y: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [y]
model_inputs:
  input_ids: { kind: tokens }
model:
  - { name: embed, op: embedding, inputs: [input_ids],
      boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model },
      weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    repeat: n_layers
    inputs: [embed]
    streams: {hidden: { edge_kind: activation, carries: true }, index_k: { edge_kind: cache } }
    per_layer:
      assign:
        - { type: blk0, layers: ["0"] }
        - { type: blk1, rest: true, reads_from: { index_k: "0" } }
      map:
        blk0: { template: blk0 }
        blk1: { template: blk1 }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers],
      weight_axes: [{ replicated: true }, { replicated: true }] }
"""
    program = _inline_program(
        "borrowed_stream",
        model_yaml,
        components={"prod_comp": prod_comp, "read_comp": read_comp},
    )
    low_inline = program.lowered()
    kv_node = next(n for n in low_inline.nodes() if n.op == "kv_cache_view")
    assert kv_node.inputs_obj[0].src is None
    assert kv_node.inputs_obj[0].grafted is False
    assert kv_node.inputs_obj[0].external_sid == "index_k"

    # Prefill CP passes cleanly and marks the borrowed edge cached.
    cp_analysis = replace(
        Deployment(program).at(batch=1, input_tokens=16),
        config=ParallelConfig(cp=2, cp_scheme="pcp"),
    ).analyze()
    assert cp_analysis.states.values[kv_node.uid].cached is True

    # Sequence parallelism raises EngineGap at the borrowed kv_cache_view.
    sp_dep = replace(
        Deployment(program).at(batch=1, input_tokens=16),
        config=ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True),
    )
    with pytest.raises(EngineGap) as sp_caught:
        sp_dep.analyze()
    assert type(sp_caught.value) is EngineGap
    assert sp_caught.value.capability == "kv_cache_view under sequence parallelism"
    assert refusal_node(sp_caught.value) == "u.kv_view__read_comp"
    assert Refusal.of(
        sp_caught.value, deployment="tp2-sp", stage="prefill"
    ).kind == ENGINE_KIND

    # DeepSeek-V4.1-Flash's `index_k` borrowed stream node shape check
    # (full-model SP currently stops at an earlier UniformFiberError).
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
            cp_rule, k_cand,
            [EdgeState((rep_cp, sharded(cp_family), rep_cp), cached=True)],
            [[1, 16, 64]],
        )
    assert type(cp_caught.value) is ValueError
    assert not isinstance(cp_caught.value, LayoutRefusal)


def test_component_formal_shadowing_cached_stream_is_spec_refusal():
    """End-to-end regression (G1): a block formal `s` (bound to uncached
    residual `y__blk0`) shadows a cached cross-layer stream `s` that another
    node in the same block reads. Passing formal `s` into a callee's
    `kv_cache_view` (`grafted=True`) must raise `SpecRefusal(declaration='cache.entries')`
    under both CP (PCP & Ulysses) and SP — never `ValueError` or `EngineGap`."""
    prod_comp = """\
cache:
  family: MLA
  entries:
    - { edge_kind: cache, node: prod, kind: latent }
input_kinds: [activation]
graph:
  prod: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
outputs: [prod]
"""
    stream_reader = """\
reads: [s]
read_kinds: { s: activation }
input_kinds: [activation]
graph:
  r: { op: rmsnorm, in: s, dim: d_model, weight_axes: [{ replicated: true }] }
outputs: [r]
"""
    view_comp = """\
inputs: [inp]
input_kinds: [activation]
graph:
  v: { op: kv_cache_view, in: inp, dims: { compress_ratio: "1" } }
outputs: [v]
"""
    model_yaml = """\
match: { model_type: [formal_shadows_stream], model_id: [formal_shadows_stream] }
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "2"
blocks:
  blk0:
    stream_out: { s: p }
    stream_out_kinds: { s: activation }
    input_kinds: [activation]
    graph:
      p: { op: prod_comp, in: x }
      y: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [y]
  blk1:
    inputs: [s]
    input_kinds: [activation]
    graph:
      other: { op: stream_reader, in: s }
      u: { op: view_comp, in: s }
      y: { op: rmsnorm, in: s, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [y]
model_inputs:
  input_ids: { kind: tokens }
model:
  - { name: embed, op: embedding, inputs: [input_ids],
      boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model },
      weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    repeat: n_layers
    inputs: [embed]
    streams: { hidden: { edge_kind: activation, carries: true }, s: { edge_kind: activation } }
    per_layer:
      assign:
        - { type: blk0, layers: ["0"] }
        - { type: blk1, rest: true, reads_from: { s: "0" } }
      map:
        blk0: { template: blk0 }
        blk1: { template: blk1 }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers],
      weight_axes: [{ replicated: true }, { replicated: true }] }
"""
    program = _inline_program(
        "formal_shadows_stream",
        model_yaml,
        components={
            "prod_comp": prod_comp,
            "stream_reader": stream_reader,
            "view_comp": view_comp,
        },
    )
    low = program.lowered()
    v_node = next(n for n in low.nodes() if n.op == "kv_cache_view")
    assert v_node.inputs_obj[0].src is None
    assert v_node.inputs_obj[0].grafted is True
    assert v_node.inputs_obj[0].external_sid == "s"

    configs = (
        ("cp2-pcp", ParallelConfig(cp=2, cp_scheme="pcp")),
        ("cp2-ulysses", ParallelConfig(cp=2, cp_scheme="ulysses")),
        ("tp2-sp", ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True)),
    )
    for label, cfg in configs:
        dep = replace(Deployment(program).at(batch=1, input_tokens=16), config=cfg)
        with pytest.raises(SpecRefusal) as caught:
            dep.analyze()
        exc = caught.value
        assert type(exc) is SpecRefusal
        assert exc.declaration == "cache.entries"
        assert refusal_node(exc) == "u.v__view_comp"
        refusal = Refusal.of(exc, deployment=label, stage="prefill")
        assert refusal.kind == SPEC_KIND
        assert refusal.declaration == "cache.entries"


def test_component_formal_rewritten_to_cached_stream_name_is_spec_refusal():
    """End-to-end regression: `comp_pair2(inputs: [a, k_shared])` called with
    `in: [k_shared, x]` rewrites `win(in: a)` to `external_sid='k_shared',
    grafted=True`, but `Evaluator` actually binds `a` to the uncached residual
    `h_out`. CP and SP must both raise `SpecRefusal(declaration='cache.entries')`,
    never `ValueError`."""
    prod_comp = """\
cache:
  family: MLA
  entries:
    - { edge_kind: cache, node: prod, kind: latent }
input_kinds: [activation]
graph:
  prod: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
outputs: [prod]
"""
    comp_pair2 = """\
inputs: [a, k_shared]
input_kinds: [cache, activation]
graph:
  win: { op: sliding_window_kv, in: a, dims: { s_window: s_window } }
outputs: [win]
"""
    model_yaml = """\
match: { model_type: [formal_alias_stream], model_id: [formal_alias_stream] }
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "2"
  s_window: "4"
blocks:
  blk0:
    stream_out: { k_shared: p }
    stream_out_kinds: { k_shared: cache }
    input_kinds: [activation]
    graph:
      p: { op: prod_comp, in: x }
      h_out: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [h_out]
  blk1:
    reads: [k_shared]
    read_kinds: { k_shared: cache }
    input_kinds: [activation]
    graph:
      u: { op: comp_pair2, in: [k_shared, x] }
      y: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [y]
model_inputs:
  input_ids: { kind: tokens }
model:
  - { name: embed, op: embedding, inputs: [input_ids],
      boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model },
      weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    repeat: n_layers
    inputs: [embed]
    streams: {hidden: { edge_kind: activation, carries: true }, k_shared: { edge_kind: cache } }
    per_layer:
      assign:
        - { type: blk0, layers: ["0"] }
        - { type: blk1, rest: true, reads_from: { k_shared: "0" } }
      map:
        blk0: { template: blk0 }
        blk1: { template: blk1 }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers],
      weight_axes: [{ replicated: true }, { replicated: true }] }
"""
    program = _inline_program(
        "formal_alias_stream",
        model_yaml,
        components={"prod_comp": prod_comp, "comp_pair2": comp_pair2},
    )
    low = program.lowered()
    win = next(n for n in low.nodes() if n.op == "sliding_window_kv")
    assert win.inputs_obj[0].src is None
    assert win.inputs_obj[0].grafted is True
    assert win.inputs_obj[0].external_sid == "k_shared"
    for cfg in (
        ParallelConfig(cp=2, cp_scheme="pcp"),
        ParallelConfig(cp=2, cp_scheme="ulysses"),
        ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True),
    ):
        dep = replace(Deployment(program).at(batch=1, input_tokens=16), config=cfg)
        with pytest.raises(SpecRefusal) as caught:
            dep.analyze()
        assert type(caught.value) is SpecRefusal
        assert caught.value.declaration == "cache.entries"
        assert refusal_node(caught.value) == "u.win__comp_pair2"


def test_component_multi_input_positional_override_preserves_cached_lineage():
    """End-to-end regression: `comp_swap(inputs: [k_shared, x])` called with
    `in: [x, k_shared]` binds formal `x` (position 1) to cached `k_shared`,
    overriding position 0's `external_sid='x'`. `win(in: k_shared)` (rewritten
    to `external_sid='x', grafted=True`) receives cached `k_shared`: CP passes
    and SP raises `EngineGap`, never `SpecRefusal`."""
    prod_comp = """\
cache:
  family: MLA
  entries:
    - { edge_kind: cache, node: prod, kind: latent }
input_kinds: [activation]
graph:
  prod: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
outputs: [prod]
"""
    comp_swap = """\
inputs: [k_shared, x]
input_kinds: [activation, cache]
graph:
  win: { op: sliding_window_kv, in: k_shared, dims: { s_window: s_window } }
outputs: [win]
"""
    model_yaml = """\
match: { model_type: [swap_inputs], model_id: [swap_inputs] }
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "2"
  s_window: "4"
blocks:
  blk0:
    stream_out: { k_shared: p }
    stream_out_kinds: { k_shared: cache }
    input_kinds: [activation]
    graph:
      p: { op: prod_comp, in: x }
      h_out: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [h_out]
  blk1:
    reads: [k_shared]
    read_kinds: { k_shared: cache }
    input_kinds: [activation]
    graph:
      u: { op: comp_swap, in: [x, k_shared] }
      y: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [y]
model_inputs:
  input_ids: { kind: tokens }
model:
  - { name: embed, op: embedding, inputs: [input_ids],
      boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model },
      weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    repeat: n_layers
    inputs: [embed]
    streams: {hidden: { edge_kind: activation, carries: true }, k_shared: { edge_kind: cache } }
    per_layer:
      assign:
        - { type: blk0, layers: ["0"] }
        - { type: blk1, rest: true, reads_from: { k_shared: "0" } }
      map:
        blk0: { template: blk0 }
        blk1: { template: blk1 }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers],
      weight_axes: [{ replicated: true }, { replicated: true }] }
"""
    program = _inline_program(
        "swap_inputs",
        model_yaml,
        components={"prod_comp": prod_comp, "comp_swap": comp_swap},
    )
    low = program.lowered()
    win = next(n for n in low.nodes() if n.op == "sliding_window_kv")
    assert win.inputs_obj[0].src is None
    assert win.inputs_obj[0].grafted is True
    assert win.inputs_obj[0].external_sid == "x"

    # Prefill CP passes because `Evaluator` binds `win` to cached `k_shared`.
    cp_analysis = replace(
        Deployment(program).at(batch=1, input_tokens=16),
        config=ParallelConfig(cp=2, cp_scheme="pcp"),
    ).analyze()
    assert cp_analysis.states.values[win.uid].cached is True

    # SP raises EngineGap, never SpecRefusal.
    sp_dep = replace(
        Deployment(program).at(batch=1, input_tokens=16),
        config=ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True),
    )
    with pytest.raises(EngineGap) as caught:
        sp_dep.analyze()
    assert type(caught.value) is EngineGap
    assert caught.value.capability == "sliding_window_kv under sequence parallelism"
    assert refusal_node(caught.value) == "u.win__comp_swap"
    assert Refusal.of(
        caught.value, deployment="tp2-sp", stage="prefill"
    ).kind == ENGINE_KIND


def test_cached_concat_and_kv_stream_concat_preserve_cached_lineage():
    """End-to-end regressions (G2 & G4):
    - G2: two cached producers joined via `concat` into `sliding_window_kv`
      pass prefill CP and raise `EngineGap` under SP (never `SpecRefusal`).
    - G4: two cached `sliding_window_kv` joined via `kv_stream_concat` into
      `kv_cache_view` pass prefill CP and raise `EngineGap` under SP (never
      `SpecRefusal`)."""
    # G2: concat([k1, k2]) -> sliding_window_kv
    concat_comp = """\
cache:
  family: MLA
  entries:
    - { edge_kind: cache, node: k1, kind: latent }
    - { edge_kind: cache, node: k2, kind: rope_key }
input_kinds: [activation]
graph:
  k1: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
  k2: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
  joined: { op: concat, in: [k1, k2], axis: -1,
            dims: { in_a: d_model, in_b: d_model, out: "d_model * 2" } }
  win: { op: sliding_window_kv, in: joined, dims: { s_window: s_window } }
  out: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
outputs: [out]
"""
    g2_yaml = """\
match: { model_type: [g2_concat], model_id: [g2_concat] }
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "1"
  s_window: "4"
blocks:
  blk:
    input_kinds: [activation]
    graph:
      sub: { op: concat_comp, in: x }
    outputs: [sub]
model_inputs:
  input_ids: { kind: tokens }
model:
  - { name: embed, op: embedding, inputs: [input_ids],
      boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model },
      weight_axes: [{ replicated: true }, { replicated: true }] }
  - { name: layers, template: blk, repeat: n_layers, inputs: [embed],
      streams: {hidden: { edge_kind: activation, carries: true } } }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers],
      weight_axes: [{ replicated: true }, { replicated: true }] }
"""
    g2_prog = _inline_program(
        "g2_concat", g2_yaml, components={"concat_comp": concat_comp}
    )
    replace(
        Deployment(g2_prog).at(batch=1, input_tokens=16),
        config=ParallelConfig(cp=2, cp_scheme="pcp"),
    ).analyze()
    g2_sp = replace(
        Deployment(g2_prog).at(batch=1, input_tokens=16),
        config=ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True),
    )
    with pytest.raises(EngineGap) as caught:
        g2_sp.analyze()
    assert type(caught.value) is EngineGap
    assert caught.value.capability == "sliding_window_kv under sequence parallelism"
    assert refusal_node(caught.value) == "sub.win__concat_comp"
    assert Refusal.of(
        caught.value, deployment="tp2-sp", stage="prefill"
    ).kind == ENGINE_KIND

    # G4: kv_stream_concat([w1, w2]) -> kv_cache_view
    union_comp = """\
cache:
  family: MLA
  entries:
    - { edge_kind: cache, node: k1, kind: latent }
    - { edge_kind: cache, node: k2, kind: rope_key }
input_kinds: [activation]
graph:
  k1: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
  k2: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
  w1: { op: sliding_window_kv, in: k1, dims: { s_window: s_window } }
  w2: { op: sliding_window_kv, in: k2, dims: { s_window: s_window } }
  u: { op: kv_stream_concat, in: [w1, w2] }
  v: { op: kv_cache_view, in: u, dims: { compress_ratio: "1" } }
  out: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
outputs: [out]
"""
    g4_yaml = g2_yaml.replace("g2_concat", "g4_union").replace(
        "concat_comp", "union_comp"
    )
    g4_prog = _inline_program(
        "g4_union", g4_yaml, components={"union_comp": union_comp}
    )
    g4_cp = replace(
        Deployment(g4_prog).at(batch=1, input_tokens=16),
        config=ParallelConfig(cp=2, cp_scheme="pcp"),
    ).analyze()
    v_node = next(n for n in g4_prog.lowered().nodes() if n.op == "kv_cache_view")
    assert g4_cp.states.values[v_node.uid].cached is True

    # Also verify direct kv_stream_concat([k1, k2]) -> kv_cache_view under SP
    # so the kv_stream_concat output itself reaches kv_cache_view with cached=True.
    direct_union_comp = """\
cache:
  family: MLA
  entries:
    - { edge_kind: cache, node: k1, kind: latent }
    - { edge_kind: cache, node: k2, kind: rope_key }
input_kinds: [activation]
graph:
  k1: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
  k2: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
  c1: { op: token_pool_compressor, in: k1, dims: { compress_ratio: "1" } }
  c2: { op: token_pool_compressor, in: k2, dims: { compress_ratio: "1" } }
  u: { op: kv_stream_concat, in: [c1, c2] }
  v: { op: kv_cache_view, in: u, dims: { compress_ratio: "1" } }
  out: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
outputs: [out]
"""
    g4_direct_yaml = g2_yaml.replace("g2_concat", "g4_direct").replace(
        "concat_comp", "direct_union_comp"
    )
    g4_direct_prog = _inline_program(
        "g4_direct", g4_direct_yaml, components={"direct_union_comp": direct_union_comp}
    )
    replace(
        Deployment(g4_direct_prog).at(batch=1, input_tokens=16),
        config=ParallelConfig(cp=2, cp_scheme="pcp"),
    ).analyze()
    g4_sp = replace(
        Deployment(g4_direct_prog).at(batch=1, input_tokens=16),
        config=ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True),
    )
    with pytest.raises(EngineGap) as caught:
        g4_sp.analyze()
    assert type(caught.value) is EngineGap
    assert caught.value.capability == "kv_cache_view under sequence parallelism"
    assert refusal_node(caught.value) == "sub.v__direct_union_comp"
    assert Refusal.of(
        caught.value, deployment="tp2-sp", stage="prefill"
    ).kind == ENGINE_KIND


def test_carried_cross_layer_cached_edge_preserves_cached_lineage():
    """End-to-end regression (G5): `blk0` outputs a cached producer into the
    carried stream and `blk1` passes `x` into `sliding_window_kv`. Prefill CP
    passes and `sequence_parallel=True` raises `EngineGap`, never `SpecRefusal`."""
    prod_comp = """\
cache:
  family: MLA
  entries:
    - { edge_kind: cache, node: prod, kind: latent }
input_kinds: [activation]
graph:
  prod: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
outputs: [prod]
"""
    model_yaml = """\
match: { model_type: [g5_carried], model_id: [g5_carried] }
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: "2"
  s_window: "4"
blocks:
  blk0:
    input_kinds: [activation]
    graph:
      p: { op: prod_comp, in: x }
    outputs: [p]
  blk1:
    input_kinds: [activation]
    graph:
      win: { op: sliding_window_kv, in: x, dims: { s_window: s_window } }
      y: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [y]
model_inputs:
  input_ids: { kind: tokens }
model:
  - { name: embed, op: embedding, inputs: [input_ids],
      boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model },
      weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    repeat: n_layers
    inputs: [embed]
    streams: {hidden: { edge_kind: activation, carries: true } }
    per_layer:
      assign:
        - { type: blk0, layers: ["0"] }
        - { type: blk1, rest: true }
      map:
        blk0: { template: blk0 }
        blk1: { template: blk1 }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers],
      weight_axes: [{ replicated: true }, { replicated: true }] }
"""
    program = _inline_program(
        "g5_carried", model_yaml, components={"prod_comp": prod_comp}
    )
    cp_analysis = replace(
        Deployment(program).at(batch=1, input_tokens=16),
        config=ParallelConfig(cp=2, cp_scheme="pcp"),
    ).analyze()
    win = next(n for n in program.lowered().nodes() if n.op == "sliding_window_kv")
    assert cp_analysis.states.values[win.uid].cached is True

    sp_dep = replace(
        Deployment(program).at(batch=1, input_tokens=16),
        config=ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True),
    )
    with pytest.raises(EngineGap) as caught:
        sp_dep.analyze()
    assert type(caught.value) is EngineGap
    assert caught.value.capability == "sliding_window_kv under sequence parallelism"
    assert refusal_node(caught.value) == "win__blk1"
    assert Refusal.of(
        caught.value, deployment="tp2-sp", stage="prefill"
    ).kind == ENGINE_KIND
