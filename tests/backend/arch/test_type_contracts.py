"""Unit tests for type-contract checks (validate/_type_contracts.py).

Field-consistency contracts (kv_label / kv_cached / kv_growth storage axiom)
on small in-memory specs. Source ⟺ structure equivalence is the agent's
judgment, not a tool check — there is no source-keyword layer here.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.loader import ResolvedSpec, SpecLoader
from backend.arch.schema import (
    ArchSpec,
    BlockGraph,
    CacheEntry,
    CacheSpec,
    GraphNode,
    ModelLayer,
)

pytestmark = pytest.mark.regression  # walks every snapshot


from backend.arch.validate._type_contracts import (
    check_field_contracts,
)


def _attn(role="attention", family=None, entries=None, **kw):
    cache = (CacheSpec(family=family, entries=entries or [])
             if (family is not None or entries is not None) else None)
    return BlockGraph(
        inputs=["x"],
        graph={"wq": GraphNode(op="linear", inputs=["x"], dims={"in": "d_model", "out": "d_model"})},
        outputs=["wq"],
        role=role,
        cache=cache,
        **kw,
    )


def _make_resolved(components):
    graph = {}
    prev = "x"
    for i, name in enumerate(components):
        nid = f"c{i}"
        graph[nid] = GraphNode(op=name, inputs=[prev])
        prev = nid
    block = BlockGraph(inputs=["x"], graph=graph, outputs=[prev])
    spec = ArchSpec(
        model_inputs={"input_ids": {"kind": "tokens"}},
        name="demo",
        dims={"d_model": "config.hidden_size", "n_layers": "1"},
        model=[
            ModelLayer(name="embed", op="embedding", inputs=["input_ids"],
                       boundary_role="input_embedding",
                       dims={"n_vocab": "d_model", "d_model": "d_model"}),
            ModelLayer(name="layers", template="block", repeat="n_layers",
                       inputs=["embed"]),
        ],
        blocks={"block": block},
        components=dict(components),
    )
    return ResolvedSpec(spec, {"d_model": 16, "n_layers": 1}, {}, {})


def _make_resolved_with_encoder(decoder_components, encoder_components):
    """`_make_resolved` plus a vision encoder group (`aux_kind: vision`, no
    `inputs:`) whose block invokes `encoder_components`, its output merged
    into the prompt's image positions."""
    def _chain(names, prefix):
        graph, prev = {}, "x"
        for i, name in enumerate(names):
            nid = f"{prefix}{i}"
            graph[nid] = GraphNode(op=name, inputs=[prev])
            prev = nid
        return BlockGraph(inputs=["x"], graph=graph, outputs=[prev])

    spec = ArchSpec(
        model_inputs={"input_ids": {"kind": "tokens"},
                      "pixel_values": {"kind": "image",
                                       "axes": ["n_img", "img_h", "img_w"]}},
        name="demo",
        dims={"d_model": "config.hidden_size", "n_layers": "1"},
        model=[
            ModelLayer(name="vision", group=True, aux_kind="vision", layers=[
                ModelLayer(name="vision.patchify", op="patchify",
                           inputs=["pixel_values"],
                           dims={"patch": "1", "temporal": "1",
                                 "channels": "d_model", "align": "1"},
                           segment="item",
                           source_anchor="a test processor"),
                ModelLayer(name="tower", template="vblock",
                           inputs=["vision.patchify"]),
            ]),
            ModelLayer(name="embed", op="embedding", inputs=["input_ids"],
                       boundary_role="input_embedding",
                       dims={"n_vocab": "d_model", "d_model": "d_model"}),
            ModelLayer(name="merge", op="scatter_rows_replace",
                       inputs=["embed", "tower"],
                       prompt_slots={"domain": "pixel_values",
                                     "defines": True,
                                     "source_anchor": "a test merge"}),
            ModelLayer(name="layers", template="block", repeat="n_layers",
                       inputs=["merge"]),
        ],
        blocks={"block": _chain(list(decoder_components), "c"),
                "vblock": _chain(list(encoder_components), "v")},
        components={**decoder_components, **encoder_components},
    )
    return ResolvedSpec(spec, {"d_model": 16, "n_layers": 1}, {}, {})


def _kinds(warnings):
    return {w.kind for w in warnings}


class TestFieldContracts(unittest.TestCase):
    def test_full_gqa_is_clean(self):
        comps = {"gqa": _attn(family="GQA", entries=[{"node": "wq", "kind": "kv"}])}
        self.assertEqual(check_field_contracts(_make_resolved(comps)), [])

    def test_missing_kv_label(self):
        comps = {"a": _attn(entries=[{"node": "wq", "kind": "kv"}])}  # no cache family
        self.assertIn("attention_missing_kv_label",
                      _kinds(check_field_contracts(_make_resolved(comps))))

    def test_missing_kv_cached(self):
        comps = {"a": _attn(family="GQA")}  # no cache entries
        self.assertIn("attention_missing_kv_cached",
                      _kinds(check_field_contracts(_make_resolved(comps))))

    def test_encoder_attention_without_cache_is_clean(self):
        # A ViT attention the vision encoder alone reaches caches nothing:
        # the library `vit_attention` form (`family: ViT, entries: []`).
        comps = {"gqa": _attn(family="GQA", entries=[{"node": "wq", "kind": "kv"}])}
        vit = {"vit_attn": _attn(family="ViT", entries=[])}
        self.assertEqual(
            check_field_contracts(_make_resolved_with_encoder(comps, vit)), [])

    def test_decoder_attention_without_cache_still_fails(self):
        # The same empty cache on a decode-path attention is still refused,
        # whatever family it declares — beside an encoder or not.
        comps = {"a": _attn(family="GQA", entries=[])}
        vit = {"vit_attn": _attn(family="ViT", entries=[])}
        findings = check_field_contracts(_make_resolved_with_encoder(comps, vit))
        self.assertEqual(
            [(f.kind, f.template) for f in findings
             if f.kind == "attention_missing_kv_cached"],
            [("attention_missing_kv_cached", "a")])
        vit_on_decode = {"vit_attn": _attn(family="ViT", entries=[])}
        self.assertIn("attention_missing_kv_cached", _kinds(
            check_field_contracts(_make_resolved(vit_on_decode))))

    def test_non_attention_ignored(self):
        comps = {"moe": _attn(role="ffn_moe")}
        # ffn_moe isn't an attention component — no kv_* contracts apply.
        self.assertEqual(check_field_contracts(_make_resolved(comps)), [])

    def test_cache_spec_forbids_second_declaration_and_validates_state_entries(self):
        # CacheSpec has no `borrowed` second-declaration toggle (extra="forbid").
        with self.assertRaises(ValidationError):
            CacheSpec(family="MLA", borrowed=True)
        with self.assertRaises(ValidationError):
            CacheSpec(
                family="MLA",
                borrowed=True,
                entries=[CacheEntry(edge_kind="state", state="s", shape=["d_model"],
                                    carrier="scan", kind="recurrent_state")],
            )
        # Zero owned entries is valid (pure borrowed / encoder / live-only).
        zero_slot = CacheSpec(family="MLA")
        self.assertEqual(zero_slot.entries, [])

        # Recurrent `state:` entries: valid, and malformed combinations rejected.
        state_entry = CacheEntry(
            edge_kind="state", state="s", shape=["d_model"], carrier="scan", kind="recurrent_state",
        )
        self.assertEqual(
            CacheSpec(family="GatedDeltaNet", entries=[state_entry]).entries,
            [state_entry],
        )
        # Mixed node + state entries coexist in one CacheSpec.
        mixed = CacheSpec(
            family="Hybrid",
            entries=[CacheEntry(edge_kind="cache", node="kv", kind="kv"), state_entry],
        )
        self.assertEqual(len(mixed.entries), 2)
        # State entry without shape or carrier or with per-token kind fails.
        with self.assertRaises(ValidationError):
            CacheEntry(edge_kind="state", state="s", carrier="scan", kind="recurrent_state")
        with self.assertRaises(ValidationError):
            CacheEntry(edge_kind="state", state="s", shape=["d_model"], kind="recurrent_state")
        with self.assertRaises(ValidationError):
            CacheEntry(edge_kind="state", state="s", shape=["d_model"], carrier="scan", kind="kv")

        # A decode-path attention component with a recurrent `state:` entry passes.
        recurrent = BlockGraph(
            inputs=["x"],
            graph={"scan": GraphNode(
                op="gated_delta_rule", inputs=["x", "x", "x", "x", "x"],
                dims={"n_lin_k_heads": "1", "n_lin_v_heads": "1",
                      "d_lin_k_head": "d_model", "d_lin_v_head": "d_model"},
            )},
            outputs=["scan"],
            role="attention",
            cache=CacheSpec(family="GatedDeltaNet", entries=[state_entry]),
        )
        self.assertEqual(
            check_field_contracts(_make_resolved({"a": recurrent})), [])


def _load_yaml_spec(spec_yaml: str, config: dict):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(spec_yaml)
        path = f.name
    loader = SpecLoader()
    try:
        spec = loader.load_model_spec(path)
    finally:
        os.unlink(path)
    resolved = loader.resolve(spec, config)
    assert resolved is not None
    return resolved


def _cross_layer_kv_spec(
    *,
    family: str = "MLA",
    windowed: bool = False,
    borrowed_family: str | None = None,
    borrowed_block_mode: str = "direct",
    with_decode_variant: bool = False,
    break_decode_variant: bool = False,
) -> str:
    """Build an end-to-end analyzable cross-layer owned -> borrowed model.

    `borrowed_block_mode`:
      - "direct": borrowed attention declares `reads: [shared_kv]` directly.
      - "kv_cache_view": borrowed attention wraps `shared_kv` in `kv_cache_view`.
      - "block_formal": outer block declares `reads: [shared_kv]` and passes it
        as a formal argument to `borrowed_attn(x, shared_kv)`.
      - "subcomponent": outer `borrowed_attn` delegates `reads: [shared_kv]` to
        a child sub-component (`identity`) and attends its output.
      - "mixed": layer 1 owns a local SWA `k_local` slot AND borrows `shared_kv`.
    """
    b_family = borrowed_family or family
    kv_op = (
        "kv: { op: sliding_window_kv, in: k_proj, dims: { s_window: s_window } }"
        if windowed else
        "kv: { op: identity, in: k_proj }"
    )
    kv_kind = "kv" if family in ("GQA", "SWA") else "latent"
    dv_line = "    decode_variant: borrowed_attn_decode\n" if with_decode_variant else ""

    if borrowed_block_mode == "direct":
        borrowed_comp = f"""
  borrowed_attn:
    role: attention
    attn_variant: DSA
    cache: {{ family: {b_family} }}
{dv_line}    reads: [shared_kv]
    graph:
      qh: {{ op: head_split, in: x, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      kh: {{ op: head_split, in: shared_kv, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      score: {{ op: attention_score, in: [qh, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      probs: {{ op: softmax, in: score, dims: {{ n_heads: n_heads }} }}
      ctx: {{ op: attention_apply, in: [probs, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      merged: {{ op: head_merge, in: ctx, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
"""
        cross_block = """
  cross_decoder:
    graph:
      attn: { op: borrowed_attn, in: x }
    outputs: [attn]
"""
    elif borrowed_block_mode == "kv_cache_view":
        borrowed_comp = f"""
  borrowed_attn:
    role: attention
    cache: {{ family: {b_family} }}
    reads: [shared_kv]
    read_kinds: {{ shared_kv: cache }}
    graph:
      qh: {{ op: head_split, in: x, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      kv_view: {{ op: kv_cache_view, in: shared_kv, dims: {{ compress_ratio: "1" }} }}
      kh: {{ op: head_split, in: kv_view, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      score: {{ op: attention_score, in: [qh, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      probs: {{ op: softmax, in: score, dims: {{ n_heads: n_heads }} }}
      ctx: {{ op: attention_apply, in: [probs, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      merged: {{ op: head_merge, in: ctx, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
"""
        cross_block = """
  cross_decoder:
    graph:
      attn: { op: borrowed_attn, in: x }
    outputs: [attn]
"""
    elif borrowed_block_mode == "block_formal":
        borrowed_comp = f"""
  borrowed_attn:
    role: attention
    inputs: [x, ext_kv]
    cache: {{ family: {b_family} }}
    graph:
      qh: {{ op: head_split, in: x, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      kh: {{ op: head_split, in: ext_kv, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      score: {{ op: attention_score, in: [qh, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      probs: {{ op: softmax, in: score, dims: {{ n_heads: n_heads }} }}
      ctx: {{ op: attention_apply, in: [probs, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      merged: {{ op: head_merge, in: ctx, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
"""
        cross_block = """
  cross_decoder:
    reads: [shared_kv]
    read_kinds: {{ shared_kv: cache }}
    graph:
      attn: { op: borrowed_attn, in: [x, shared_kv] }
    outputs: [attn]
"""
    elif borrowed_block_mode == "subcomponent":
        borrowed_comp = f"""
  kv_reader:
    reads: [shared_kv]
    read_kinds: {{ shared_kv: cache }}
    graph:
      ext: {{ op: identity, in: shared_kv }}
    outputs: [ext]
  borrowed_attn:
    role: attention
    cache: {{ family: {b_family} }}
    graph:
      qh: {{ op: head_split, in: x, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      src: {{ op: kv_reader, in: x }}
      kh: {{ op: head_split, in: src, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      score: {{ op: attention_score, in: [qh, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      probs: {{ op: softmax, in: score, dims: {{ n_heads: n_heads }} }}
      ctx: {{ op: attention_apply, in: [probs, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      merged: {{ op: head_merge, in: ctx, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
"""
        cross_block = """
  cross_decoder:
    graph:
      attn: { op: borrowed_attn, in: x }
    outputs: [attn]
"""
    elif borrowed_block_mode == "mixed":
        borrowed_comp = f"""
  borrowed_attn:
    role: attention
    cache:
      family: {b_family}
      entries: [{{ edge_kind: cache, node: k_local, kind: kv }}]
    reads: [shared_kv]
    read_kinds: {{ shared_kv: cache }}
    graph:
      qh: {{ op: head_split, in: x, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      k_proj: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
      k_local: {{ op: sliding_window_kv, in: k_proj, dims: {{ s_window: s_window }} }}
      kh_loc: {{ op: head_split, in: k_local, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      kh_ext: {{ op: head_split, in: shared_kv, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      s_loc: {{ op: attention_score, in: [qh, kh_loc], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      p_loc: {{ op: softmax, in: s_loc, dims: {{ n_heads: n_heads }} }}
      c_loc: {{ op: attention_apply, in: [p_loc, kh_loc], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      s_ext: {{ op: attention_score, in: [qh, kh_ext], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      p_ext: {{ op: softmax, in: s_ext, dims: {{ n_heads: n_heads }} }}
      c_ext: {{ op: attention_apply, in: [p_ext, kh_ext], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      comb: {{ op: add, in: [c_loc, c_ext], dims: {{ dim: d_head }} }}
      merged: {{ op: head_merge, in: comb, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
"""
        cross_block = """
  cross_decoder:
    graph:
      attn: { op: borrowed_attn, in: x }
    outputs: [attn]
"""
    else:
        raise ValueError(borrowed_block_mode)

    extra_decode = ""
    if with_decode_variant:
        if break_decode_variant:
            extra_decode = f"""
  borrowed_attn_decode:
    role: attention
    cache: {{ family: {b_family} }}
    graph:
      out: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
"""
        else:
            extra_decode = f"""
  borrowed_attn_decode:
    role: attention
    cache: {{ family: {b_family} }}
    reads: [shared_kv]
    read_kinds: {{ shared_kv: cache }}
    graph:
      qh: {{ op: head_split, in: x, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      kh: {{ op: head_split, in: shared_kv, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      score: {{ op: attention_score, in: [qh, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      probs: {{ op: softmax, in: score, dims: {{ n_heads: n_heads }} }}
      ctx: {{ op: attention_apply, in: [probs, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      merged: {{ op: head_merge, in: ctx, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
"""

    return f"""
match: {{ model_type: [_test_cross_layer_kv] }}
dims:
  d_model: config.hidden_size
  n_layers: config.num_hidden_layers
  n_vocab: config.vocab_size
  s_window: "4"
  n_heads: "2"
  d_head: "8"
  n_kv_heads: "2"
blocks:
  owned_attn:
    role: attention
    cache:
      family: {family}
      entries: [{{ edge_kind: cache, node: kv, kind: {kv_kind} }}]
    stream_out: {{ shared_kv: kv }}
    stream_out_kinds: {{ shared_kv: cache }}
    graph:
      qh: {{ op: head_split, in: x, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      k_proj: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
      {kv_op}
      kh: {{ op: head_split, in: kv, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      score: {{ op: attention_score, in: [qh, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      probs: {{ op: softmax, in: score, dims: {{ n_heads: n_heads }} }}
      ctx: {{ op: attention_apply, in: [probs, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      merged: {{ op: head_merge, in: ctx, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
{borrowed_comp}
{extra_decode}
  self_decoder:
    graph:
      attn: {{ op: owned_attn, in: x }}
    outputs: [attn]
{cross_block}
model_inputs:
  input_ids: {{ kind: tokens }}
model:
  - {{ name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: {{ n_vocab: n_vocab, d_model: d_model }},
      weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {{hidden: {{ edge_kind: activation, carries: true }}, shared_kv: {{ edge_kind: cache,}} }}
    per_layer:
      assign:
        - {{ type: s, range: ["0", "0"] }}
        - {{ type: c, rest: true, reads_from: {{ shared_kv: "0" }} }}
      map:
        s: {{ template: self_decoder }}
        c: {{ template: cross_decoder }}
  - {{ name: head, op: linear, boundary_role: output_head,
      dims: {{ in: d_model, out: n_vocab }}, inputs: [layers],
      weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
"""


_BASE_CFG = {
    "torch_dtype": "bfloat16",
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "vocab_size": 32,
    "model_type": "_test_cross_layer_kv",
}


class TestCrossLayerBorrowedContracts(unittest.TestCase):
    """Cross-layer KV borrowing is proven from `eval.cache`'s single-walk
    lineage (`borrowed_by_call` + `context_span_gaps`), never from syntax
    heuristics (`kv_cache_view`, arbitrary `reads:`, or ancestor streams)."""

    # --- Positive cases: true cross-layer owned -> borrowed ---

    def test_cross_layer_mla_borrowed_passes_contracts_and_axioms(self):
        from backend.arch.validate._axioms import run_axiom_checks

        resolved = _load_yaml_spec(_cross_layer_kv_spec(family="MLA"), _BASE_CFG)
        self.assertEqual(check_field_contracts(resolved), [])
        self.assertEqual(run_axiom_checks("demo", resolved), [])

    def test_cross_layer_gqa_with_kv_cache_view_on_external_stream_passes(self):
        resolved = _load_yaml_spec(
            _cross_layer_kv_spec(family="GQA", borrowed_block_mode="kv_cache_view"),
            _BASE_CFG,
        )
        self.assertEqual(check_field_contracts(resolved), [])

    def test_block_level_reads_passed_via_formal_passes(self):
        # BlockMeta.stream_reads forwarded as a formal argument to borrowed_attn.
        resolved = _load_yaml_spec(
            _cross_layer_kv_spec(family="MLA", borrowed_block_mode="block_formal"),
            _BASE_CFG,
        )
        self.assertEqual(check_field_contracts(resolved), [])

    def test_subcomponent_reads_identity_passes(self):
        # CSA2-style composite: sub-component reads shared_kv via identity.
        resolved = _load_yaml_spec(
            _cross_layer_kv_spec(family="MLA", borrowed_block_mode="subcomponent"),
            _BASE_CFG,
        )
        self.assertEqual(check_field_contracts(resolved), [])

    def test_borrowed_decode_variant_passes(self):
        resolved = _load_yaml_spec(
            _cross_layer_kv_spec(family="MLA", with_decode_variant=True),
            _BASE_CFG,
        )
        self.assertEqual(check_field_contracts(resolved), [])

    def test_mixed_ownership_owned_and_borrowed_coexist(self):
        from backend.arch.eval import cache as cache_mod
        from backend.arch.eval.program import Program
        from backend.arch.eval.transforms import Deployment

        resolved = _load_yaml_spec(
            _cross_layer_kv_spec(
                family="MLA", borrowed_family="SWA",
                borrowed_block_mode="mixed",
            ),
            _BASE_CFG,
        )
        self.assertEqual(check_field_contracts(resolved), [])
        analysis = Deployment(Program.of(resolved)).at(
            batch=1, input_tokens=16).analyze()
        derived = cache_mod.derive(analysis)
        borrowed = cache_mod.borrowed_by_call(analysis)
        mixed_call = next(
            n for n in analysis.program.language_nodes()
            if n.op == "borrowed_attn"
        )
        # Owns local k_local, and simultaneously borrows external owned_attn.kv.
        self.assertEqual([t.name for t in derived.get(mixed_call).tensors], ["k_local"])
        ext_refs = borrowed.get(mixed_call)
        self.assertEqual(len(ext_refs), 1)
        only_ref = next(iter(ext_refs))
        self.assertEqual(only_ref.tensor, "kv")
        self.assertNotEqual(only_ref.component, mixed_call.uid)

    def test_cross_layer_swa_borrowed_passes_axioms_and_sets_persists_false(self):
        from backend.arch.eval.program import Program
        from backend.arch.eval.transforms import Deployment
        from backend.arch.validate._axioms import _Call, run_axiom_checks

        cfg = {**_BASE_CFG, "sliding_window": 4}
        resolved = _load_yaml_spec(
            _cross_layer_kv_spec(family="SWA", windowed=True), cfg,
        )
        self.assertEqual(check_field_contracts(resolved), [])
        self.assertEqual(run_axiom_checks("demo", resolved), [])

        # Borrowed call has no own cache -> persists must be False (not default True).
        analysis = Deployment(Program.of(resolved)).at(
            batch=1, input_tokens=16).analyze()
        calls = _Call.all_in(resolved, analysis)
        by_tmpl = {c.template: c for c in calls}
        self.assertTrue(by_tmpl["owned_attn"].persists)
        self.assertFalse(by_tmpl["borrowed_attn"].persists)
        self.assertEqual(len(by_tmpl["borrowed_attn"].borrowed_tensors), 1)

    def test_swa_borrowing_unbounded_full_kv_still_fails_swa_cache_unbounded(self):
        from backend.arch.validate._axioms import run_axiom_checks

        # Source layer is unbounded full KV (windowed=False), borrower claims SWA.
        resolved = _load_yaml_spec(
            _cross_layer_kv_spec(
                family="GQA", windowed=False, borrowed_family="SWA",
            ),
            _BASE_CFG,
        )
        self.assertEqual(check_field_contracts(resolved), [])
        axiom_findings = run_axiom_checks("demo", resolved)
        self.assertIn("swa_cache_unbounded", _kinds(axiom_findings))

    # --- Negative cases: syntax loopholes must all be rejected ---

    def test_local_kv_cache_view_without_external_source_rejected(self):
        spec = """
match: { model_type: [_test_local_kv_view] }
dims: { d_model: config.hidden_size, n_layers: config.num_hidden_layers,
        n_vocab: config.vocab_size, n_heads: "2", d_head: "8" }
blocks:
  local_only_attn:
    role: attention
    cache: { family: MLA }
    graph:
      wq: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      kv_view: { op: kv_cache_view, in: wq, dims: { compress_ratio: "1" } }
      qh: { op: head_split, in: wq, dims: { n_heads: n_heads, d_head: d_head } }
      kh: { op: head_split, in: kv_view, dims: { n_heads: n_heads, d_head: d_head } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  blk:
    graph: { attn: { op: local_only_attn, in: x } }
    outputs: [attn]
model_inputs: { input_ids: { kind: tokens } }
model:
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {hidden: { edge_kind: activation, carries: true } }
    template: blk
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers], weight_axes: [{ replicated: true }, { replicated: true }] }
"""
        resolved = _load_yaml_spec(
            spec, {**_BASE_CFG, "num_hidden_layers": 1, "model_type": "_test_local_kv_view"},
        )
        # Verify the model itself actually analyzes cleanly so the rejection
        # proves borrowed-lineage enforcement rather than an eval error.
        from backend.arch.eval.program import Program
        from backend.arch.eval.transforms import Deployment
        Deployment(Program.of(resolved)).at(batch=1, input_tokens=16).analyze()
        self.assertIn("attention_missing_kv_cached", _kinds(check_field_contracts(resolved)))

    def test_dangling_reads_stream_rejected(self):
        dangling = BlockGraph(
            inputs=["x"],
            reads=["target_kv"],
            graph={
                "wq": GraphNode(op="linear", inputs=["x"],
                                dims={"in": "d_model", "out": "d_model"}),
                "out": GraphNode(op="add", inputs=["wq", "target_kv"],
                                 dims={"dim": "d_model"}),
            },
            outputs=["out"],
            role="attention",
            cache=CacheSpec(family="MLA"),
        )
        self.assertIn(
            "attention_missing_kv_cached",
            _kinds(check_field_contracts(_make_resolved({"a": dangling}))),
        )

    def test_non_kv_stream_reads_rejected(self):
        # Stream produced by a non-cached tensor (like dsa_topk / hc_pre_mix).
        spec = """
match: { model_type: [_test_non_kv_stream] }
dims: { d_model: config.hidden_size, n_layers: config.num_hidden_layers,
        n_vocab: config.vocab_size }
blocks:
  producer_attn:
    role: attention
    cache: { family: MLA, entries: [{ edge_kind: cache, node: kv, kind: latent }] }
    stream_out: { hc_pre_mix: aux }
    stream_out_kinds: { hc_pre_mix: activation }
    graph:
      kv: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      aux: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      out: { op: add, in: [kv, aux], dims: { dim: d_model } }
    outputs: [out]
  fake_borrowed_attn:
    role: attention
    cache: { family: MLA }
    reads: [hc_pre_mix]
    read_kinds: { hc_pre_mix: activation }
    graph:
      wq: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      out: { op: add, in: [wq, hc_pre_mix], dims: { dim: d_model } }
    outputs: [out]
  b0:
    graph: { a: { op: producer_attn, in: x } }
    outputs: [a]
  b1:
    graph: { a: { op: fake_borrowed_attn, in: x } }
    outputs: [a]
model_inputs: { input_ids: { kind: tokens } }
model:
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {hidden: { edge_kind: activation, carries: true }, hc_pre_mix: { edge_kind: activation } }
    per_layer:
      assign:
        - { type: p, range: ["0", "0"] }
        - { type: c, rest: true, reads_from: { hc_pre_mix: "0" } }
      map:
        p: { template: b0 }
        c: { template: b1 }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers], weight_axes: [{ replicated: true }, { replicated: true }] }
"""
        resolved = _load_yaml_spec(
            spec, {**_BASE_CFG, "model_type": "_test_non_kv_stream"},
        )
        findings = check_field_contracts(resolved)
        self.assertEqual(
            [(f.kind, f.template) for f in findings],
            [("attention_missing_kv_cached", "fake_borrowed_attn")],
        )

    def test_unrelated_ancestor_stream_reads_rejected(self):
        # Outer block reads a stream (even a real cached stream!), but never
        # passes it into the inner attention component.
        spec = """
match: { model_type: [_test_ancestor_stream] }
dims: { d_model: config.hidden_size, n_layers: config.num_hidden_layers,
        n_vocab: config.vocab_size }
blocks:
  owned_attn:
    role: attention
    cache: { family: MLA, entries: [{ edge_kind: cache, node: kv, kind: latent }] }
    stream_out: { shared_kv: kv }
    stream_out_kinds: { shared_kv: cache }
    graph:
      kv: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      out: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  orphan_attn:
    role: attention
    cache: { family: MLA }
    graph:
      wq: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [wq]
  b0:
    graph: { a: { op: owned_attn, in: x } }
    outputs: [a]
  b1:
    reads: [shared_kv]
    read_kinds: { shared_kv: cache }
    graph:
      a: { op: orphan_attn, in: x }
      out: { op: add, in: [a, shared_kv], dims: { dim: d_model } }
    outputs: [out]
model_inputs: { input_ids: { kind: tokens } }
model:
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {hidden: { edge_kind: activation, carries: true }, shared_kv: { edge_kind: cache } }
    per_layer:
      assign:
        - { type: p, range: ["0", "0"] }
        - { type: c, rest: true, reads_from: { shared_kv: "0" } }
      map:
        p: { template: b0 }
        c: { template: b1 }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers], weight_axes: [{ replicated: true }, { replicated: true }] }
"""
        resolved = _load_yaml_spec(
            spec, {**_BASE_CFG, "model_type": "_test_ancestor_stream"},
        )
        findings = check_field_contracts(resolved)
        self.assertEqual(
            [(f.kind, f.template) for f in findings],
            [("attention_missing_kv_cached", "orphan_attn")],
        )

    def test_universal_quantifier_rejects_when_any_call_site_lacks_source(self):
        # Same component called in two blocks: layer 1 passes shared_kv (backed),
        # layer 2 passes uncached x (unbacked) -> must fail (all, not any).
        spec = """
match: { model_type: [_test_all_calls] }
dims: { d_model: config.hidden_size, n_layers: config.num_hidden_layers,
        n_vocab: config.vocab_size, n_heads: "2", d_head: "8" }
blocks:
  owned_attn:
    role: attention
    cache: { family: MLA, entries: [{ edge_kind: cache, node: kv, kind: latent }] }
    stream_out: { shared_kv: kv }
    stream_out_kinds: { shared_kv: cache }
    graph:
      kv: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      out: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  shared_attn:
    role: attention
    inputs: [x, ext_kv]
    cache: { family: MLA }
    graph:
      qh: { op: head_split, in: x, dims: { n_heads: n_heads, d_head: d_head } }
      kh: { op: head_split, in: ext_kv, dims: { n_heads: n_heads, d_head: d_head } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  b0:
    graph: { a: { op: owned_attn, in: x } }
    outputs: [a]
  b1_backed:
    reads: [shared_kv]
    read_kinds: { shared_kv: cache }
    graph: { a: { op: shared_attn, in: [x, shared_kv] } }
    outputs: [a]
  b2_unbacked:
    graph: { a: { op: shared_attn, in: [x, x] } }
    outputs: [a]
model_inputs: { input_ids: { kind: tokens } }
model:
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {hidden: { edge_kind: activation, carries: true }, shared_kv: { edge_kind: cache } }
    per_layer:
      assign:
        - { type: p, range: ["0", "0"] }
        - { type: ok, range: ["1", "1"], reads_from: { shared_kv: "0" } }
        - { type: bad, rest: true }
      map:
        p: { template: b0 }
        ok: { template: b1_backed }
        bad: { template: b2_unbacked }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers], weight_axes: [{ replicated: true }, { replicated: true }] }
"""
        resolved = _load_yaml_spec(
            spec, {**_BASE_CFG, "num_hidden_layers": 3, "model_type": "_test_all_calls"},
        )
        findings = check_field_contracts(resolved)
        self.assertEqual(
            [(f.kind, f.template) for f in findings],
            [("attention_missing_kv_cached", "shared_attn")],
        )

    def test_broken_decode_variant_without_borrow_rejected(self):
        resolved = _load_yaml_spec(
            _cross_layer_kv_spec(
                family="MLA", with_decode_variant=True, break_decode_variant=True,
            ),
            _BASE_CFG,
        )
        findings = check_field_contracts(resolved)
        self.assertIn("attention_missing_kv_cached", _kinds(findings))
        self.assertIn("borrowed_attn_decode", [f.template for f in findings])

    def test_partial_borrow_with_uncovered_local_v_rejected_via_span_gaps(self):
        # Layer 1 borrows K from layer 0, but leaves V as an uncached local
        # projection wrapped in kv_cache_view -> decode `context_span_gaps`
        # exposes uncovered V rows and rejects the component.
        spec = """
match: { model_type: [_test_partial_borrow] }
dims: { d_model: config.hidden_size, n_layers: config.num_hidden_layers,
        n_vocab: config.vocab_size, n_heads: "2", d_head: "8" }
blocks:
  owned_attn:
    role: attention
    cache: { family: GQA, entries: [{ edge_kind: cache, node: kv, kind: kv }] }
    stream_out: { shared_k: kv }
    stream_out_kinds: { shared_k: cache }
    graph:
      qh: { op: head_split, in: x, dims: { n_heads: n_heads, d_head: d_head } }
      kv: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      kh: { op: head_split, in: kv, dims: { n_heads: n_heads, d_head: d_head } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  partial_borrowed_attn:
    role: attention
    cache: { family: GQA }
    reads: [shared_k]
    read_kinds: { shared_k: cache }
    graph:
      qh: { op: head_split, in: x, dims: { n_heads: n_heads, d_head: d_head } }
      kh: { op: head_split, in: shared_k, dims: { n_heads: n_heads, d_head: d_head } }
      v_local: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      v_view: { op: kv_cache_view, in: v_local, dims: { compress_ratio: "1" } }
      vh: { op: head_split, in: v_view, dims: { n_heads: n_heads, d_head: d_head } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, vh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  b0:
    graph: { a: { op: owned_attn, in: x } }
    outputs: [a]
  b1:
    graph: { a: { op: partial_borrowed_attn, in: x } }
    outputs: [a]
model_inputs: { input_ids: { kind: tokens } }
model:
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {hidden: { edge_kind: activation, carries: true }, shared_k: { edge_kind: cache } }
    per_layer:
      assign:
        - { type: p, range: ["0", "0"] }
        - { type: c, rest: true, reads_from: { shared_k: "0" } }
      map:
        p: { template: b0 }
        c: { template: b1 }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers], weight_axes: [{ replicated: true }, { replicated: true }] }
"""
        resolved = _load_yaml_spec(
            spec, {**_BASE_CFG, "model_type": "_test_partial_borrow"},
        )
        findings = check_field_contracts(resolved)
        self.assertEqual(
            [(f.kind, f.template) for f in findings],
            [("attention_missing_kv_cached", "partial_borrowed_attn")],
        )

    def test_hy4_shared_dsa_topk_cannot_masquerade_as_borrowed_kv(self):
        # Real Hy4 snapshot: mla_dsa_gated_sink_attention_shared only shares
        # dsa_topk (not KV cache). Clearing its entries must be caught whether
        # cleared on base alone or on both base and absorbed decode_variant.
        from tests.snapshots import resolve_snapshot, shared_loader

        loader = shared_loader()
        hy4 = resolve_snapshot("tencent/Hy4-preview", loader)
        self.assertEqual(check_field_contracts(hy4), [])

        bg_shared = hy4.spec.get_block("mla_dsa_gated_sink_attention_shared")
        comps = dict(hy4.spec.components)
        comps["mla_dsa_gated_sink_attention_shared"] = bg_shared.model_copy(
            update={"cache": CacheSpec(family="MLA", entries=[])},
        )
        broken_base = hy4.with_spec(
            hy4.spec.model_copy(update={"components": comps}),
        )
        f_base = check_field_contracts(broken_base)
        self.assertIn(
            ("attention_missing_kv_cached", "mla_dsa_gated_sink_attention_shared"),
            [(f.kind, f.template) for f in f_base],
        )

        abs_bg = loader.decode_form(
            hy4.spec.name, "mla_dsa_gated_sink_attention_shared_absorbed",
        )
        comps["mla_dsa_gated_sink_attention_shared_absorbed"] = abs_bg.model_copy(
            update={"cache": CacheSpec(family="MLA", entries=[])},
        )
        broken_both = hy4.with_spec(
            hy4.spec.model_copy(update={"components": comps}),
        )
        f_both = check_field_contracts(broken_both)
        pairs = [(f.kind, f.template) for f in f_both]
        self.assertIn(
            ("attention_missing_kv_cached", "mla_dsa_gated_sink_attention_shared"),
            pairs,
        )
        self.assertIn(
            ("attention_missing_kv_cached", "mla_dsa_gated_sink_attention_shared_absorbed"),
            pairs,
        )

    def test_dsv2_lite_local_kv_cache_view_cannot_bypass_missing_entries(self):
        from tests.snapshots import resolve_snapshot, shared_loader

        loader = shared_loader()
        dsv2 = resolve_snapshot("deepseek-ai/DeepSeek-V2-Lite", loader)
        self.assertEqual(check_field_contracts(dsv2), [])
        bg = dsv2.spec.get_block("mla_no_qcomp_attention")
        comps = dict(dsv2.spec.components)
        comps["mla_no_qcomp_attention"] = bg.model_copy(
            update={"cache": CacheSpec(family="MLA", entries=[])},
        )
        broken = dsv2.with_spec(dsv2.spec.model_copy(update={"components": comps}))
        self.assertIn(
            ("attention_missing_kv_cached", "mla_no_qcomp_attention"),
            [(f.kind, f.template) for f in check_field_contracts(broken)],
        )

    def test_real_analysis_main_path_and_checks_no_crash(self):
        """End-to-end validate() main path: pass real `project_model(...,
        checkpoint=True).analysis` to `run_type_contract_checks` and `_Checks`
        for GQA, SWA, and Hy4-style MLA+DSA (`variant_phases: [prefill,
        decode]`) borrowed models — asserting zero crashes and zero warnings."""
        from backend.arch.eval.projection.result import project_model
        from backend.arch.validate._axioms import run_axiom_checks
        from backend.arch.validate._orchestrator import _Checks
        from backend.arch.validate._type_contracts import (
            run_type_contract_checks,
        )

        for family, windowed, cfg_extra in (
            ("GQA", False, {}),
            ("SWA", True, {"sliding_window": 4}),
        ):
            with self.subTest(family=family):
                cfg = {**_BASE_CFG, **cfg_extra}
                resolved = _load_yaml_spec(
                    _cross_layer_kv_spec(family=family, windowed=windowed), cfg,
                )
                mr = project_model(resolved, checkpoint=True)
                self.assertEqual(
                    run_type_contract_checks("demo", resolved, analysis=mr.analysis),
                    [],
                )
                checks = _Checks("demo", resolved, cfg, mr, None)
                self.assertEqual(checks.crashed, [])
                self.assertEqual(checks.type_contract_warnings, [])
                self.assertEqual(run_axiom_checks("demo", resolved), [])

        hy4_borrowed_spec = """
match: { model_type: [_test_hy4_borrowed_main_path] }
dims:
  d_model: config.hidden_size
  n_layers: config.num_hidden_layers
  n_vocab: config.vocab_size
  n_heads: "2"
  d_head: "8"
  d_kv_lora: "8"
  d_qk_rope: "4"
  n_topk_keys: "4"
blocks:
  mla_owner_abs:
    role: attention
    attn_variant: DSA
    cache:
      family: MLA
      entries:
        - { edge_kind: cache, node: kv_latent, kind: latent }
        - { edge_kind: cache, node: k_pe_rope, kind: rope_key }
    stream_out: { shared_latent: kv_latent, shared_kpe: k_pe_rope }
    stream_out_kinds: { shared_latent: cache, shared_kpe: cache }
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      kv_latent: { op: linear, in: x, dims: { in: d_model, out: d_kv_lora }, weight_axes: [{ replicated: true }, { replicated: true }] }
      k_pe_rope: { op: linear, in: x, dims: { in: d_model, out: d_qk_rope }, weight_axes: [{ replicated: true }, { replicated: true }] }
      kv_view: { op: kv_cache_view, in: kv_latent, dims: { compress_ratio: "1", read_topk: n_topk_keys } }
      kpe_view: { op: kv_cache_view, in: k_pe_rope, dims: { compress_ratio: "1", read_topk: n_topk_keys } }
      kv_b: { op: head_broadcast, in: kv_view, dims: { n_heads: n_heads, d_head: d_kv_lora } }
      kpe_b: { op: head_broadcast, in: kpe_view, dims: { n_heads: n_heads, d_head: d_qk_rope } }
      score: { op: attention_score, in: [qh, kv_b], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kv_b], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  mla_owner:
    role: attention
    attn_variant: DSA
    decode_variant: mla_owner_abs
    variant_phases: [prefill, decode]
    cache:
      family: MLA
      entries:
        - { edge_kind: cache, node: kv_latent, kind: latent }
        - { edge_kind: cache, node: k_pe_rope, kind: rope_key }
    stream_out: { shared_latent: kv_latent, shared_kpe: k_pe_rope }
    stream_out_kinds: { shared_latent: cache, shared_kpe: cache }
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      kv_latent: { op: linear, in: x, dims: { in: d_model, out: d_kv_lora }, weight_axes: [{ replicated: true }, { replicated: true }] }
      k_pe_rope: { op: linear, in: x, dims: { in: d_model, out: d_qk_rope }, weight_axes: [{ replicated: true }, { replicated: true }] }
      kv_view: { op: kv_cache_view, in: kv_latent, dims: { compress_ratio: "1", read_topk: n_topk_keys } }
      kpe_view: { op: kv_cache_view, in: k_pe_rope, dims: { compress_ratio: "1", read_topk: n_topk_keys } }
      kv_b: { op: head_broadcast, in: kv_view, dims: { n_heads: n_heads, d_head: d_kv_lora } }
      kpe_b: { op: head_broadcast, in: kpe_view, dims: { n_heads: n_heads, d_head: d_qk_rope } }
      score: { op: attention_score, in: [qh, kv_b], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kv_b], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  mla_borrow_abs:
    role: attention
    attn_variant: DSA
    cache: { family: MLA }
    reads: [shared_latent, shared_kpe]
    read_kinds: { shared_latent: cache, shared_kpe: cache }
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      kv_view: { op: kv_cache_view, in: shared_latent, dims: { compress_ratio: "1", read_topk: n_topk_keys } }
      kpe_view: { op: kv_cache_view, in: shared_kpe, dims: { compress_ratio: "1", read_topk: n_topk_keys } }
      kv_b: { op: head_broadcast, in: kv_view, dims: { n_heads: n_heads, d_head: d_kv_lora } }
      kpe_b: { op: head_broadcast, in: kpe_view, dims: { n_heads: n_heads, d_head: d_qk_rope } }
      score: { op: attention_score, in: [qh, kv_b], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kv_b], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  mla_borrow:
    role: attention
    attn_variant: DSA
    decode_variant: mla_borrow_abs
    variant_phases: [prefill, decode]
    cache: { family: MLA }
    reads: [shared_latent, shared_kpe]
    read_kinds: { shared_latent: cache, shared_kpe: cache }
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      kv_view: { op: kv_cache_view, in: shared_latent, dims: { compress_ratio: "1", read_topk: n_topk_keys } }
      kpe_view: { op: kv_cache_view, in: shared_kpe, dims: { compress_ratio: "1", read_topk: n_topk_keys } }
      kv_b: { op: head_broadcast, in: kv_view, dims: { n_heads: n_heads, d_head: d_kv_lora } }
      kpe_b: { op: head_broadcast, in: kpe_view, dims: { n_heads: n_heads, d_head: d_qk_rope } }
      score: { op: attention_score, in: [qh, kv_b], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kv_b], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  b0: { graph: { a: { op: mla_owner, in: x } }, outputs: [a] }
  b1: { graph: { a: { op: mla_borrow, in: x } }, outputs: [a] }
model_inputs: { input_ids: { kind: tokens } }
model:
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {hidden: { edge_kind: activation, carries: true }, shared_latent: { edge_kind: cache }, shared_kpe: { edge_kind: cache } }
    per_layer:
      assign:
        - { type: p, range: ["0", "0"] }
        - { type: c, rest: true, reads_from: { shared_latent: "0", shared_kpe: "0" } }
      map: { p: { template: b0 }, c: { template: b1 } }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers], weight_axes: [{ replicated: true }, { replicated: true }] }
"""
        cfg_hy4 = {**_BASE_CFG, "model_type": "_test_hy4_borrowed_main_path"}
        r_hy4 = _load_yaml_spec(hy4_borrowed_spec, cfg_hy4)
        mr_hy4 = project_model(r_hy4, checkpoint=True)
        self.assertEqual(
            run_type_contract_checks("hy4", r_hy4, analysis=mr_hy4.analysis), [],
        )
        checks_hy4 = _Checks("hy4", r_hy4, cfg_hy4, mr_hy4, None)
        self.assertEqual(checks_hy4.crashed, [])
        self.assertEqual(checks_hy4.type_contract_warnings, [])
        self.assertEqual(run_axiom_checks("hy4", r_hy4), [])

    def test_can_reuse_analysis_handles_symbolic_and_unphased_without_crash(self):
        import sympy as sp
        from types import SimpleNamespace
        from backend.arch.eval.program import Program
        from backend.arch.eval.projection.result import project_model
        from backend.arch.eval.transforms import Deployment
        from backend.arch.validate._type_contracts import (
            _can_reuse_analysis,
            run_type_contract_checks,
        )

        resolved = _load_yaml_spec(_cross_layer_kv_spec(family="GQA"), _BASE_CFG)
        mr = project_model(resolved, checkpoint=True)
        self.assertTrue(_can_reuse_analysis(mr.analysis, "prefill"))
        self.assertFalse(_can_reuse_analysis(mr.analysis, "decode"))

        # Missing / unphased rule or missing binding must safely return False.
        self.assertFalse(_can_reuse_analysis(None, "prefill"))
        self.assertFalse(
            _can_reuse_analysis(SimpleNamespace(rule=None, binding=None), "prefill")
        )
        self.assertFalse(
            _can_reuse_analysis(
                SimpleNamespace(rule=SimpleNamespace(phase=None), binding=None),
                "prefill",
            )
        )

        # Symbolic Analysis (s_kv is a SymPy symbol) must not call bare int().
        B = sp.Symbol("B", integer=True, positive=True)
        S = sp.Symbol("S", integer=True, positive=True)
        sym_p = (
            Deployment(Program.of(resolved))
            .at(batch=B, input_tokens=S)
            .during("prefill")
            .analyze()
        )
        sym_d = (
            Deployment(Program.of(resolved))
            .at(batch=B, input_tokens=S)
            .during("decode", cache_len=S)
            .analyze()
        )
        self.assertFalse(_can_reuse_analysis(sym_p, "prefill"))
        self.assertFalse(_can_reuse_analysis(sym_d, "decode"))
        self.assertEqual(
            run_type_contract_checks("demo", resolved, analysis=sym_p), [],
        )
        self.assertEqual(
            run_type_contract_checks("demo", resolved, analysis=sym_d), [],
        )

        # Concrete decode with s_kv == 1 is rejected; s_kv > 1 is reusable.
        dec1 = (
            Deployment(Program.of(resolved))
            .at(batch=1, input_tokens=1)
            .during("decode", cache_len=1)
            .analyze()
        )
        dec32 = (
            Deployment(Program.of(resolved))
            .at(batch=1, input_tokens=32)
            .during("decode", cache_len=32)
            .analyze()
        )
        self.assertFalse(_can_reuse_analysis(dec1, "decode"))
        self.assertTrue(_can_reuse_analysis(dec32, "decode"))

        # Non-real or non-finite numbers must be rejected without raising.
        for bad_s_kv in (
            sp.oo,
            -sp.oo,
            sp.I,
            sp.nan,
            sp.zoo,
            float("inf"),
            float("nan"),
        ):
            fake = SimpleNamespace(
                rule=SimpleNamespace(phase="decode"),
                binding={"s_kv": bad_s_kv},
            )
            self.assertFalse(_can_reuse_analysis(fake, "decode"))
        finite_sym = SimpleNamespace(
            rule=SimpleNamespace(phase="decode"),
            binding={"s_kv": sp.Integer(32)},
        )
        self.assertTrue(_can_reuse_analysis(finite_sym, "decode"))

    def test_parameterized_component_reuse_gqa_and_swa(self):
        """One `param_attn` template with 0 direct `entries:` and
        `params: { kv_source: { kind: component } }` bound to `kv_store` on
        layer 0 and `kv_borrowed` on layer 1 passes contracts, axioms, and
        context_span_gaps for both GQA and SWA with 0 persistent bytes on
        layer 1."""
        from backend.arch.eval import cache as cache_mod
        from backend.arch.eval.cache_view import cache_view_from_analysis
        from backend.arch.eval.program import Program
        from backend.arch.eval.projection.result import project_model
        from backend.arch.eval.transforms import Deployment
        from backend.arch.validate._axioms import run_axiom_checks
        from backend.arch.validate._orchestrator import _Checks

        def _param_spec(family: str, windowed: bool) -> str:
            sw_dim = '  s_window: config.sliding_window\n' if windowed else ''
            kv_nodes = (
                '      kv_raw: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }\n'
                '      kv: { op: sliding_window_kv, in: kv_raw, dims: { s_window: s_window } }\n'
                if windowed else
                '      kv: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }\n'
            )
            return f"""
match: {{ model_type: [_test_param_reuse_{family}_{windowed}] }}
dims:
  d_model: config.hidden_size
  n_layers: config.num_hidden_layers
  n_vocab: config.vocab_size
  n_heads: "2"
  d_head: "8"
{sw_dim}blocks:
  kv_store:
    cache: {{ entries: [{{ edge_kind: cache, node: kv, kind: kv }}] }}
    stream_out: {{ shared_kv: kv }}
    stream_out_kinds: {{ shared_kv: cache }}
    graph:
{kv_nodes}    outputs: [kv]
  kv_borrowed:
    reads: [shared_kv]
    read_kinds: {{ shared_kv: cache }}
    graph:
      kv: {{ op: identity, in: shared_kv }}
    outputs: [kv]
  param_attn:
    role: attention
    cache: {{ family: {family} }}
    params: {{ kv_source: {{ kind: component }} }}
    graph:
      q: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
      kv: {{ op: <kv_source>, in: x }}
      qh: {{ op: head_split, in: q, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      kh: {{ op: head_split, in: kv, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      score: {{ op: attention_score, in: [qh, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      probs: {{ op: softmax, in: score, dims: {{ n_heads: n_heads }} }}
      ctx: {{ op: attention_apply, in: [probs, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      merged: {{ op: head_merge, in: ctx, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
  layer_blk:
    params: {{ attn: {{ kind: component }} }}
    graph: {{ a: {{ op: <attn>, in: x }} }}
    outputs: [a]
model_inputs: {{ input_ids: {{ kind: tokens }} }}
model:
  - {{ name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: {{ n_vocab: n_vocab, d_model: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {{hidden: {{ edge_kind: activation, carries: true }}, shared_kv: {{ edge_kind: cache,}} }}
    per_layer:
      assign:
        - {{ type: p, range: ["0", "0"] }}
        - {{ type: c, rest: true, reads_from: {{ shared_kv: "0" }} }}
      map:
        p:
          template: layer_blk
          params:
            attn: {{ template: param_attn, params: {{ kv_source: kv_store }} }}
        c:
          template: layer_blk
          params:
            attn: {{ template: param_attn, params: {{ kv_source: kv_borrowed }} }}
  - {{ name: head, op: linear, boundary_role: output_head,
      dims: {{ in: d_model, out: n_vocab }}, inputs: [layers], weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
"""

        for family, windowed, cfg_extra, expected_pos in (
            ("GQA", False, {}, 16),
            ("SWA", True, {"sliding_window": 4}, 4),
        ):
            with self.subTest(family=family):
                cfg = {
                    **_BASE_CFG,
                    "model_type": f"_test_param_reuse_{family}_{windowed}",
                    **cfg_extra,
                }
                resolved = _load_yaml_spec(_param_spec(family, windowed), cfg)
                mr = project_model(resolved, checkpoint=True)
                self.assertEqual(
                    check_field_contracts(resolved, analysis=mr.analysis), [],
                )
                checks = _Checks("param", resolved, cfg, mr, None)
                self.assertEqual(checks.crashed, [])
                self.assertEqual(checks.type_contract_warnings, [])
                self.assertEqual(run_axiom_checks("param", resolved), [])

                dec = (
                    Deployment(Program.of(resolved))
                    .at(batch=1, input_tokens=32)
                    .during("decode", cache_len=32)
                    .analyze()
                )
                self.assertEqual(cache_mod.context_span_gaps(dec), ())
                calls = [
                    n for n in dec.program.language_nodes()
                    if n.op.startswith("param_attn")
                ]
                self.assertEqual(len(calls), 2)
                src_call, brw_call = calls
                self.assertTrue(cache_mod.owned_in_subtree(dec, src_call))
                self.assertEqual(cache_mod.borrowed_reads(dec, src_call), {})
                self.assertEqual(cache_mod.owned_in_subtree(dec, brw_call), {})
                self.assertTrue(cache_mod.borrowed_reads(dec, brw_call))
                # Layer 1 adds 0 persistent bytes: total storage equals layer 0's cache.
                view = cache_view_from_analysis(dec)
                self.assertEqual(view.storage_bytes_at(16), expected_pos * 16 * 2)

    def test_live_only_step_kv_single_and_hybrid_pass_and_negatives_rejected(self):
        """Decode-path attention with 0 `entries:` explicitly covered by
        `step_kv(s_live: s_ctx)` passes in both a single-layer pure live-only
        model (0 persistent seeds) and a hybrid model; bare projections,
        half-live coverage, and expanding `step_kv` are all rejected."""
        from backend.arch.eval import cache as cache_mod
        from backend.arch.eval.program import Program
        from backend.arch.eval.projection.result import project_model
        from backend.arch.eval.transforms import Deployment
        from backend.arch.validate._orchestrator import _Checks

        def _live_spec(single_layer: bool, mode: str) -> str:
            k_src = "k_live" if mode in ("both", "k_only", "expand") else "k_raw"
            v_src = "v_live" if mode in ("both", "expand") else "v_raw"
            s_live_expr = '"200"' if mode == "expand" else "s_ctx"
            live_nodes = ""
            if mode in ("both", "k_only", "expand"):
                live_nodes += f'      k_live: {{ op: step_kv, in: k_raw, dims: {{ s_live: {s_live_expr} }} }}\n'
            if mode in ("both", "expand"):
                live_nodes += f'      v_live: {{ op: step_kv, in: v_raw, dims: {{ s_live: {s_live_expr} }} }}\n'
            if single_layer:
                layers_yaml = """  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {hidden: { edge_kind: activation, carries: true } }
    template: b_live"""
                extra_blocks = ""
            else:
                layers_yaml = """  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {hidden: { edge_kind: activation, carries: true } }
    per_layer:
      assign:
        - { type: p, range: ["0", "0"] }
        - { type: c, rest: true }
      map: { p: { template: b_own }, c: { template: b_live } }"""
                extra_blocks = """  own_attn:
    role: attention
    cache: { family: GQA, entries: [{ edge_kind: cache, node: k, kind: kv }, { edge_kind: cache, node: v, kind: kv }] }
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      k: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      v: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      kh: { op: head_split, in: k, dims: { n_heads: n_heads, d_head: d_head } }
      vh: { op: head_split, in: v, dims: { n_heads: n_heads, d_head: d_head } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, vh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  b_own: { graph: { a: { op: own_attn, in: x } }, outputs: [a] }
"""
            return f"""
match: {{ model_type: [_test_live_{single_layer}_{mode}] }}
dims: {{ d_model: config.hidden_size, n_layers: config.num_hidden_layers, n_vocab: config.vocab_size, n_heads: "2", d_head: "8" }}
blocks:
{extra_blocks}  live_attn:
    role: attention
    cache: {{ family: GQA }}
    graph:
      q: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
      k_raw: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
      v_raw: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
{live_nodes}      qh: {{ op: head_split, in: q, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      kh: {{ op: head_split, in: {k_src}, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      vh: {{ op: head_split, in: {v_src}, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      score: {{ op: attention_score, in: [qh, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      probs: {{ op: softmax, in: score, dims: {{ n_heads: n_heads }} }}
      ctx: {{ op: attention_apply, in: [probs, vh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      merged: {{ op: head_merge, in: ctx, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
  b_live: {{ graph: {{ a: {{ op: live_attn, in: x }} }}, outputs: [a] }}
model_inputs: {{ input_ids: {{ kind: tokens }} }}
model:
  - {{ name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: {{ n_vocab: n_vocab, d_model: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
{layers_yaml}
  - {{ name: head, op: linear, boundary_role: output_head,
      dims: {{ in: d_model, out: n_vocab }}, inputs: [layers], weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
"""

        for single_layer, n_layers in ((True, 1), (False, 2)):
            with self.subTest(single_layer=single_layer):
                cfg = {
                    **_BASE_CFG,
                    "num_hidden_layers": n_layers,
                    "model_type": f"_test_live_{single_layer}_both",
                }
                resolved = _load_yaml_spec(_live_spec(single_layer, "both"), cfg)
                dec = (
                    Deployment(Program.of(resolved))
                    .at(batch=1, input_tokens=32)
                    .during("decode", cache_len=32)
                    .analyze()
                )
                cov = cache_mod.context_sources(cache_mod.Edges(dec))
                self.assertTrue(cov)
                self.assertTrue(
                    any(not b.seeds for c in cov.values() for b in c.branches)
                )
                self.assertEqual(cache_mod.context_span_gaps(dec), ())
                mr = project_model(resolved, checkpoint=True)
                self.assertEqual(
                    check_field_contracts(resolved, analysis=mr.analysis), [],
                )
                checks = _Checks("live", resolved, cfg, mr, None)
                self.assertEqual(checks.crashed, [])
                self.assertEqual(checks.type_contract_warnings, [])

        for bad_mode in ("none", "k_only", "expand"):
            with self.subTest(bad_mode=bad_mode):
                cfg = {
                    **_BASE_CFG,
                    "num_hidden_layers": 1,
                    "model_type": f"_test_live_True_{bad_mode}",
                }
                resolved = _load_yaml_spec(_live_spec(True, bad_mode), cfg)
                findings = check_field_contracts(resolved)
                self.assertEqual(
                    [(f.kind, f.template) for f in findings],
                    [("attention_missing_kv_cached", "live_attn")],
                )

    def test_decode_variant_reverse_ownership_drift_rejected(self):
        """Prefill declares own `cache.entries`, while `decode_variant` clears
        `entries` and switches to borrowing an external stream — must be
        intercepted so prefill cannot bill storage while decode bills zero."""
        from backend.arch.eval.projection.result import project_model
        from backend.arch.validate._orchestrator import _Checks

        spec = """
match: { model_type: [_test_reverse_ownership_drift] }
dims: { d_model: config.hidden_size, n_layers: config.num_hidden_layers,
        n_vocab: config.vocab_size, n_heads: "2", d_head: "8" }
blocks:
  owned_attn:
    role: attention
    cache: { family: GQA, entries: [{ edge_kind: cache, node: kv, kind: kv }] }
    stream_out: { shared_kv: kv }
    stream_out_kinds: { shared_kv: cache }
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      kv: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      kh: { op: head_split, in: kv, dims: { n_heads: n_heads, d_head: d_head } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  drift_attn_decode:
    role: attention
    cache: { family: GQA }
    inputs: [x, ext_kv]
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      kh: { op: head_split, in: ext_kv, dims: { n_heads: n_heads, d_head: d_head } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  drift_attn:
    role: attention
    decode_variant: drift_attn_decode
    cache: { family: GQA, entries: [{ edge_kind: cache, node: kv, kind: kv }] }
    inputs: [x, ext_kv]
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      kv: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      kh: { op: head_split, in: kv, dims: { n_heads: n_heads, d_head: d_head } }
      vh: { op: head_split, in: ext_kv, dims: { n_heads: n_heads, d_head: d_head } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, vh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  b0: { graph: { a: { op: owned_attn, in: x } }, outputs: [a] }
  b1:
    reads: [shared_kv]
    read_kinds: { shared_kv: cache }
    graph: { a: { op: drift_attn, in: [x, shared_kv] } }
    outputs: [a]
model_inputs: { input_ids: { kind: tokens } }
model:
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {hidden: { edge_kind: activation, carries: true }, shared_kv: { edge_kind: cache } }
    per_layer:
      assign:
        - { type: p, range: ["0", "0"] }
        - { type: c, rest: true, reads_from: { shared_kv: "0" } }
      map: { p: { template: b0 }, c: { template: b1 } }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers], weight_axes: [{ replicated: true }, { replicated: true }] }
"""
        cfg = {**_BASE_CFG, "model_type": "_test_reverse_ownership_drift"}
        resolved = _load_yaml_spec(spec, cfg)
        mr = project_model(resolved, checkpoint=True)
        findings = check_field_contracts(resolved, analysis=mr.analysis)
        self.assertEqual(
            [(f.kind, f.template) for f in findings],
            [("attention_missing_kv_cached", "drift_attn_decode")],
        )
        checks = _Checks("rev_drift", resolved, cfg, mr, None)
        self.assertEqual(checks.crashed, [])
        self.assertEqual(
            [(f.kind, f.template) for f in checks.type_contract_warnings],
            [("attention_missing_kv_cached", "drift_attn_decode")],
        )

    def test_cross_block_slot_decode_variant_reverse_drift_rejected(self):
        """A parameterized component with default slot `kv_source: kv_store`
        and a `decode_variant` that drops the slot to borrow an external stream
        must be caught even when two blocks reuse the same local node name `a`
        (bare call in `b1|a` owning in prefill -> borrowing in decode alongside
        a `kv_brw`-bound call in `b2` borrowing in both phases)."""
        from backend.arch.eval.program import Program
        from backend.arch.eval.projection.result import project_model
        from backend.arch.eval.transforms import Deployment
        from backend.arch.validate._orchestrator import _Checks
        from backend.arch.validate._type_contracts import _LineageView

        def _slot_drift_spec(mode: str) -> str:
            if mode == "synthesized":
                b1_block = """  b1:
    reads: [shared_kv]
    read_kinds: { shared_kv: cache }
    graph: { a: { op: param_attn, in: [x, shared_kv] } }
    outputs: [a]"""
                b2_block = """  b2:
    reads: [shared_kv]
    read_kinds: { shared_kv: cache }
    params: { attn: { kind: component } }
    graph: { a: { op: <attn>, in: [x, shared_kv] } }
    outputs: [a]"""
                map_yaml = """      map:
        s: { template: b0 }
        o: { template: b1 }
        b:
          template: b2
          params:
            attn: { template: param_attn, params: { kv_source: kv_brw } }"""
            elif mode == "inline":
                b1_block = """  b1:
    reads: [shared_kv]
    read_kinds: { shared_kv: cache }
    graph: { a: { op: param_attn, in: [x, shared_kv] } }
    outputs: [a]"""
                b2_block = """  b2:
    reads: [shared_kv]
    read_kinds: { shared_kv: cache }
    graph: { a: { op: param_attn, in: [x, shared_kv], params: { kv_source: kv_brw } } }
    outputs: [a]"""
                map_yaml = """      map:
        s: { template: b0 }
        o: { template: b1 }
        b: { template: b2 }"""
            else:
                assert mode == "consistent_borrow"
                b1_block = """  b1:
    reads: [shared_kv]
    read_kinds: { shared_kv: cache }
    params: { attn: { kind: component } }
    graph: { a: { op: <attn>, in: [x, shared_kv] } }
    outputs: [a]"""
                b2_block = """  b2:
    reads: [shared_kv]
    read_kinds: { shared_kv: cache }
    params: { attn: { kind: component } }
    graph: { a: { op: <attn>, in: [x, shared_kv] } }
    outputs: [a]"""
                map_yaml = """      map:
        s: { template: b0 }
        o:
          template: b1
          params:
            attn: { template: param_attn, params: { kv_source: kv_brw } }
        b:
          template: b2
          params:
            attn: { template: param_attn, params: { kv_source: kv_brw } }"""
            return f"""
match: {{ model_type: [_test_cross_block_slot_drift_{mode}] }}
dims: {{ d_model: config.hidden_size, n_layers: config.num_hidden_layers, n_vocab: config.vocab_size, n_heads: "2", d_head: "8" }}
blocks:
  kv_store:
    cache: {{ entries: [{{ edge_kind: cache, node: kv, kind: kv }}] }}
    inputs: [x, ext_kv]
    graph:
      kv: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [kv]
  kv_brw:
    inputs: [x, ext_kv]
    graph:
      pass_kv: {{ op: identity, in: ext_kv }}
    outputs: [pass_kv]
  seed_attn:
    role: attention
    cache: {{ family: GQA, entries: [{{ edge_kind: cache, node: kv, kind: kv }}] }}
    stream_out: {{ shared_kv: kv }}
    stream_out_kinds: {{ shared_kv: cache }}
    graph:
      q: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
      kv: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
      qh: {{ op: head_split, in: q, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      kh: {{ op: head_split, in: kv, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      score: {{ op: attention_score, in: [qh, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      probs: {{ op: softmax, in: score, dims: {{ n_heads: n_heads }} }}
      ctx: {{ op: attention_apply, in: [probs, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      merged: {{ op: head_merge, in: ctx, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
  param_attn_dec:
    role: attention
    cache: {{ family: GQA }}
    inputs: [x, ext_kv]
    graph:
      q: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
      qh: {{ op: head_split, in: q, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      kh: {{ op: head_split, in: ext_kv, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      score: {{ op: attention_score, in: [qh, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      probs: {{ op: softmax, in: score, dims: {{ n_heads: n_heads }} }}
      ctx: {{ op: attention_apply, in: [probs, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      merged: {{ op: head_merge, in: ctx, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
  param_attn:
    role: attention
    decode_variant: param_attn_dec
    cache: {{ family: GQA }}
    params: {{ kv_source: {{ kind: component, default: kv_store }} }}
    inputs: [x, ext_kv]
    graph:
      q: {{ op: linear, in: x, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
      kv: {{ op: <kv_source>, in: [x, ext_kv] }}
      qh: {{ op: head_split, in: q, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      kh: {{ op: head_split, in: kv, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      score: {{ op: attention_score, in: [qh, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      probs: {{ op: softmax, in: score, dims: {{ n_heads: n_heads }} }}
      ctx: {{ op: attention_apply, in: [probs, kh], dims: {{ n_heads: n_heads, d_head: d_head }} }}
      merged: {{ op: head_merge, in: ctx, dims: {{ n_heads: n_heads, d_head: d_head }} }}
      out: {{ op: linear, in: merged, dims: {{ in: d_model, out: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    outputs: [out]
  b0: {{ graph: {{ a: {{ op: seed_attn, in: x }} }}, outputs: [a] }}
{b1_block}
{b2_block}
model_inputs: {{ input_ids: {{ kind: tokens }} }}
model:
  - {{ name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: {{ n_vocab: n_vocab, d_model: d_model }}, weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {{hidden: {{ edge_kind: activation, carries: true }}, shared_kv: {{ edge_kind: cache,}} }}
    per_layer:
      assign:
        - {{ type: s, range: ["0", "0"] }}
        - {{ type: o, range: ["1", "1"], reads_from: {{ shared_kv: "0" }} }}
        - {{ type: b, rest: true, reads_from: {{ shared_kv: "0" }} }}
{map_yaml}
  - {{ name: head, op: linear, boundary_role: output_head,
      dims: {{ in: d_model, out: n_vocab }}, inputs: [layers], weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
"""

        for mode, expect_pv, expect_dv in (
            ("synthesized", {"b1|a": True}, {"b1|a": False}),
            (
                "inline",
                {"b1|a": True, "b2|a": False},
                {"b1|a": False, "b2|a": False},
            ),
        ):
            with self.subTest(mode=mode):
                cfg = {
                    **_BASE_CFG,
                    "num_hidden_layers": 3,
                    "model_type": f"_test_cross_block_slot_drift_{mode}",
                }
                resolved = _load_yaml_spec(_slot_drift_spec(mode), cfg)
                pv = _LineageView(
                    Deployment(Program.of(resolved))
                    .at(batch=1, input_tokens=32)
                    .during("prefill")
                    .analyze()
                )
                dv = _LineageView(
                    Deployment(Program.of(resolved))
                    .at(batch=1, input_tokens=32)
                    .during("decode", cache_len=32)
                    .analyze()
                )
                self.assertEqual(pv.owned_by_path("param_attn"), expect_pv)
                self.assertEqual(dv.owned_by_path("param_attn"), expect_dv)
                mr = project_model(resolved, checkpoint=True)
                findings = check_field_contracts(resolved, analysis=mr.analysis)
                self.assertEqual(
                    [(f.kind, f.template) for f in findings],
                    [("attention_missing_kv_cached", "param_attn_dec")],
                )
                checks = _Checks(f"slot_drift_{mode}", resolved, cfg, mr, None)
                self.assertEqual(checks.crashed, [])
                self.assertEqual(
                    [(f.kind, f.template) for f in checks.type_contract_warnings],
                    [("attention_missing_kv_cached", "param_attn_dec")],
                )

        # Positive control: both blocks bind kv_brw in prefill and decode -> no drift.
        cfg_ok = {
            **_BASE_CFG,
            "num_hidden_layers": 3,
            "model_type": "_test_cross_block_slot_drift_consistent_borrow",
        }
        resolved_ok = _load_yaml_spec(_slot_drift_spec("consistent_borrow"), cfg_ok)
        mr_ok = project_model(resolved_ok, checkpoint=True)
        self.assertEqual(
            check_field_contracts(resolved_ok, analysis=mr_ok.analysis), [],
        )
        checks_ok = _Checks("slot_drift_ok", resolved_ok, cfg_ok, mr_ok, None)
        self.assertEqual(checks_ok.crashed, [])
        self.assertEqual(checks_ok.type_contract_warnings, [])


class TestSwaWindowGates(unittest.TestCase):
    """End-to-end: KV/attention type contracts gate `valid`.

    Linear/SSM components avoid a false positive by declaring their fixed
    recurrent state; transparent attention adapters inherit the nested
    component's cache contract.
    """

    def _find_swa_snapshot(self):
        import glob
        import json
        from tests.snapshots import shared_loader
        loader = shared_loader()
        for sp in sorted(glob.glob(str(PROJECT_ROOT / "backend/arch/snapshots/*.json"))):
            with open(sp) as snapshot_file:
                cfg = json.load(snapshot_file)
            r = loader.match(cfg["config"], model_id=cfg["model_id"])
            if r and any(getattr(bg, "kv_label", None) == "SWA"
                         for bg in (r.spec.components or {}).values()):
                return cfg["model_id"]
        return None

    def test_windowless_swa_flips_valid_false(self):
        mid = self._find_swa_snapshot()
        from backend.arch.validate import _axioms
        from backend.arch.validate._orchestrator import validate

        # Baseline: the real spec (window intact) is not failed by our contract.
        base = validate(mid)
        self.assertFalse(any("sliding-window" in e for e in (base.get("errors") or [])))

        # Every cached stream grows without a cap — an author who labels SWA
        # but never windows the cache in the graph (the 128TB blowup).
        with mock.patch.object(_axioms, "_storage_is_bounded", return_value=False):
            broken = validate(mid)
        self.assertFalse(broken["valid"])
        self.assertTrue(any("sliding-window" in e for e in broken["errors"]),
                        f"windowless SWA did not gate valid for {mid}")


if __name__ == "__main__":
    unittest.main()
