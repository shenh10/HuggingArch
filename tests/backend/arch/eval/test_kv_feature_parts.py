"""Logical KV feature rows keep per-part format, lineage, and traffic."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.cache_formats import CacheFormat
from backend.arch.eval import cache as cache_mod
from backend.arch.eval import access as access_mod
from backend.arch.eval import traffic as traffic_mod
from backend.arch.eval import traffic_reads as traffic_reads_mod
from backend.inference.phase_formulas import access_display_facts
from backend.arch.eval.dim import value_of
from backend.arch.eval.program import Program
from backend.arch.eval.evaluator import Evaluator
from backend.inference import batch_sweep
from backend.arch.eval.transforms import Deployment
from backend.arch.loader import SpecLoader
from backend.arch.ops import OP_REGISTRY


SPEC = """
match: { model_type: [_test_kv_feature_parts] }
dims:
  d_model: config.hidden_size
  n_vocab: config.vocab_size
  n_layers: config.num_hidden_layers
  n_heads: "2"
  d_head: "12"
  d_kv_lora: "8"
  d_qk_rope: "4"
blocks:
  feature_attn:
    role: attention
    cache:
      family: MLA
      entries:
        - { edge_kind: cache, node: k_latent, kind: latent, format: { dtype: BF16 } }
        - { edge_kind: cache, node: k_rope, kind: rope_key, format: fp8_group128 }
    input_kinds: [activation]
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: "n_heads * d_head" }, weight_axes: [{ replicated: true }, { replicated: true }] }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }

      latent_proj: { op: linear, in: x, dims: { in: d_model, out: d_kv_lora }, weight_axes: [{ replicated: true }, { replicated: true }] }
      k_latent: { op: rmsnorm, in: latent_proj, dim: d_kv_lora, weight_axes: [{ replicated: true }] }
      rope_proj: { op: linear, in: x, dims: { in: d_model, out: d_qk_rope }, weight_axes: [{ replicated: true }, { replicated: true }] }
      k_rope: { op: rmsnorm, in: rope_proj, dim: d_qk_rope, weight_axes: [{ replicated: true }] }

      latent_view: { op: kv_cache_view, in: k_latent, dims: { compress_ratio: "1" } }
      rope_view: { op: kv_cache_view, in: k_rope, dims: { compress_ratio: "1" } }
      cached_row: { op: kv_feature_concat, in: [latent_view, rope_view] }

      live_latent_proj: { op: linear, in: x, dims: { in: d_model, out: d_kv_lora }, weight_axes: [{ replicated: true }, { replicated: true }] }
      live_rope_proj: { op: linear, in: x, dims: { in: d_model, out: d_qk_rope }, weight_axes: [{ replicated: true }, { replicated: true }] }
      live_latent: { op: step_kv, in: live_latent_proj, dims: { s_live: s_ctx } }
      live_rope: { op: step_kv, in: live_rope_proj, dims: { s_live: s_ctx } }
      live_row: { op: kv_feature_concat, in: [live_latent, live_rope] }

      union: { op: kv_stream_concat, in: [cached_row, live_row] }
      kh: { op: head_broadcast, in: union, dims: { n_heads: n_heads } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: "n_heads * d_head", out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  blk: { input_kinds: [activation], graph: { a: { op: feature_attn, in: x } }, outputs: [a] }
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

_SPEC_WITHOUT_UNION = SPEC.replace(
    "      union: { op: kv_stream_concat, in: [cached_row, live_row] }\n",
    "")
SPEC_CACHED_DIRECT = _SPEC_WITHOUT_UNION.replace(
    "in: union", "in: cached_row")
SPEC_LIVE_DIRECT = _SPEC_WITHOUT_UNION.replace(
    "in: union", "in: live_row")


CONFIG = {
    "model_type": "_test_kv_feature_parts",
    "hidden_size": 16,
    "num_hidden_layers": 1,
    "vocab_size": 64,
    "torch_dtype": "bfloat16",
}


def _load(spec: str = SPEC):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(spec)
        path = f.name
    loader = SpecLoader()
    try:
        spec = loader.load_model_spec(path)
    finally:
        os.unlink(path)
    resolved = loader.resolve(spec, CONFIG)
    assert resolved is not None
    return resolved


def _decode():
    return _decode_spec(SPEC)


def _decode_spec(spec: str):
    return (Deployment(Program.of(_load(spec)))
            .at(batch=1, input_tokens=32)
            .during("decode", cache_len=32)
            .analyze())


class KVFeatureParts(unittest.TestCase):
    def test_the_primitive_is_a_logical_zero_copy_feature_join(self):
        spec = OP_REGISTRY["kv_feature_concat"]
        self.assertTrue(spec.is_view_op)
        self.assertEqual(spec.shape_kind, "axis_concat")
        self.assertFalse(spec.kv_stream_union)

    def test_the_graph_refuses_unequal_feature_row_position_laws(self):
        spec = SPEC.replace(
            "live_rope: { op: step_kv, in: live_rope_proj, "
            "dims: { s_live: s_ctx } }",
            "live_rope: { op: step_kv, in: live_rope_proj, "
            "dims: { s_live: \"2\" } }")
        with self.assertRaises(ValueError) as caught:
            _decode_spec(spec)
        self.assertIn("different length", str(caught.exception))

    def test_all_silent_feature_operands_are_refused(self):
        evaluator = object.__new__(Evaluator)
        node = SimpleNamespace(
            name="silent_row",
            inputs_obj=(SimpleNamespace(src=None),
                        SimpleNamespace(src=None)))
        carried = (SimpleNamespace(kv_length=None),
                   SimpleNamespace(kv_length=None))
        with self.assertRaises(ValueError) as caught:
            evaluator._feature_concat_kv_length(
                node, SimpleNamespace(), carried)
        self.assertIn("carry no KVLength", str(caught.exception))

    def test_cached_and_live_rows_keep_two_heterogeneous_parts(self):
        analysis = _decode()
        coverage = cache_mod.context_sources(cache_mod.Edges(analysis))
        rows = [node for node in analysis.program.nodes()
                if node.op == "kv_feature_concat"]
        self.assertEqual(len(rows), 2)
        for node in rows:
            found = coverage[node.uid]
            self.assertEqual(len(found.branches), 1)
            branch = found.branches[0]
            self.assertEqual(len(branch.parts), 2)
            self.assertEqual([p.part_index for p in branch.parts], [0, 1])
            self.assertEqual(branch.law_node, node.uid)
        cached = next(node for node in rows if node.name == "cached_row")
        live = next(node for node in rows if node.name == "live_row")
        latent = next(node for node in analysis.program.nodes()
                      if node.name == "k_latent")
        rope = next(node for node in analysis.program.nodes()
                    if node.name == "k_rope")
        self.assertEqual(coverage[cached.uid].seeds,
                         frozenset((latent.uid, rope.uid)))
        self.assertEqual(coverage[live.uid].seeds, frozenset())

    def test_the_sequence_union_preserves_each_part_lineage(self):
        analysis = _decode()
        coverage = cache_mod.context_sources(cache_mod.Edges(analysis))
        union = next(node for node in analysis.program.nodes()
                     if node.op == "kv_stream_concat")
        found = coverage[union.uid]
        self.assertTrue(found.disjoint)
        self.assertEqual(len(found.branches), 2)
        for branch in found.branches:
            self.assertEqual(len(branch.parts), 2)
        self.assertTrue(found.branches[0].seeds)
        self.assertFalse(found.branches[1].seeds)

    def test_a_feature_branch_can_mix_cached_and_live_parts(self):
        fmt = CacheFormat.plain("BF16")
        spec = cache_mod.KVPartSpec(
            elements=4, inner=4, rows=1, format=fmt)
        branch = cache_mod.ContextBranch(
            rows=4,
            parts=(
                cache_mod.KVPartLineage(
                    part_index=0, spec=spec, producer=1, seed=1,
                    law_node=7),
                cache_mod.KVPartLineage(
                    part_index=1, spec=spec, producer=2, seed=None,
                    law_node=7),
            ))
        coverage = cache_mod.ContextCoverage(
            branches=(branch,), disjoint=False)
        self.assertTrue(coverage.mixed)
        self.assertEqual(coverage.seeds, frozenset((1,)))

    def test_feature_wise_mixing_survives_a_sequence_union(self):
        fmt = CacheFormat.plain("BF16")
        spec = cache_mod.KVPartSpec(
            elements=4, inner=4, rows=1, format=fmt)

        def branch(seed: int) -> cache_mod.ContextBranch:
            return cache_mod.ContextBranch(
                rows=4,
                parts=(
                    cache_mod.KVPartLineage(
                        part_index=0, spec=spec, producer=seed, seed=seed,
                        law_node=7),
                    cache_mod.KVPartLineage(
                        part_index=1, spec=spec, producer=2, seed=None,
                        law_node=7),
                ))

        coverage = cache_mod.ContextCoverage(
            (branch(1), branch(3)), disjoint=True)
        self.assertTrue(coverage.mixed)

    def test_an_all_cached_row_bills_every_part_cache_law(self):
        analysis = _decode_spec(SPEC_CACHED_DIRECT)
        traffic = traffic_mod.derive(analysis)
        score = next(node for node in analysis.program.nodes()
                     if node.op == "attention_score")
        row = traffic[score.uid]
        edge = row.in_edges[1]
        self.assertEqual(len(edge.parts), 2)
        self.assertEqual([part.dtype for part in edge.parts],
                         ["BF16", "F8_E4M3"])
        self.assertEqual(int(row.kv_reads), 768)

    def test_an_all_live_row_stays_part_granular(self):
        analysis = _decode_spec(SPEC_LIVE_DIRECT)
        traffic = traffic_mod.derive(analysis)
        score = next(node for node in analysis.program.nodes()
                     if node.op == "attention_score")
        edge = traffic[score.uid].in_edges[1]
        self.assertEqual(len(edge.parts), 2)
        self.assertEqual([part.dtype for part in edge.parts],
                         ["BF16", "BF16"])
        self.assertTrue(edge.branches)
        self.assertEqual(len(edge.branches[0].parts), 2)

    def test_public_access_renders_each_composite_part(self):
        analysis = _decode()
        traffic = traffic_mod.derive(analysis)
        score = next(node for node in analysis.program.nodes()
                     if node.op == "attention_score")
        rows = access_mod._leaf_traffic_rows(
            analysis, traffic_layer=traffic, program=analysis.program)
        access = access_mod._access_row(
            rows[score.uid], None, scale_dtype_bytes=4.0)
        self.assertEqual(
            access.input_dtypes(2),
            ("BF16", ("BF16", "F8_E4M3", "BF16", "BF16")))
        parts = [term for term in access.in_terms_per_rank
                 if term.part_index is not None]
        self.assertEqual([term.part_index for term in parts], [0, 1, 0, 1])
        self.assertEqual([term.dtype for term in parts],
                         ["BF16", "F8_E4M3", "BF16", "BF16"])
        facts = access_display_facts(access)
        rendered_parts = [term for term in facts["in_terms"]
                          if term[4] is not None]
        self.assertEqual([term[5] for term in rendered_parts],
                         ["BF16", "F8_E4M3", "BF16", "BF16"])
        self.assertIn("FP8", rendered_parts[1][6])

    def test_batch_sweep_preserves_composite_read_terms(self):
        access = {
            "in_terms": [[1, 1.0, 2.0, 12.0, 0, "BF16", "BF16"]],
        }
        terms = [{
            "fanout": 1,
            "spanned": False,
            "elements": 12,
        }]
        point = SimpleNamespace(kv_read=0, convert=0)
        refreshed = batch_sweep._access_at(
            access, terms, {}, point, cnt=1)
        self.assertEqual(refreshed["in_terms"], [
            [1, 1.0, 2.0, 12.0, 0, "BF16", "BF16"]])

    def test_heterogeneous_formats_are_not_cast(self):
        analysis = _decode()
        coverage = cache_mod.context_sources(cache_mod.Edges(analysis))
        cached = next(node for node in analysis.program.nodes()
                      if node.op == "kv_feature_concat"
                      and node.name == "cached_row")
        parts = coverage[cached.uid].branches[0].parts
        self.assertEqual(parts[0].spec.format, CacheFormat.plain("BF16"))
        self.assertEqual(parts[1].spec.format,
                         CacheFormat.parse("fp8_group128", "test"))
        self.assertNotEqual(parts[0].spec.format, parts[1].spec.format)

    def test_traffic_sums_the_parts_instead_of_using_one_dtype(self):
        analysis = _decode()
        traffic = traffic_mod.derive(analysis)
        score = next(node for node in analysis.program.nodes()
                     if node.op == "attention_score")
        edge = traffic[score.uid].in_edges[1]
        self.assertEqual(len(edge.parts), 4)
        self.assertEqual([part.dtype for part in edge.parts],
                         ["BF16", "F8_E4M3", "BF16", "BF16"])
        self.assertNotEqual(edge.parts[0].lineage.spec.format,
                            edge.parts[1].lineage.spec.format)

    def test_gathered_live_reads_settle_per_part(self):
        fmt = CacheFormat.plain("BF16")
        lineages = tuple(
            cache_mod.KVPartLineage(
                part_index=index,
                spec=cache_mod.KVPartSpec(
                    elements=elements, inner=elements, rows=1, format=fmt),
                producer=producer,
                seed=None,
                law_node=7)
            for index, (producer, elements) in enumerate(
                ((1, 4), (2, 2))))
        parts = tuple(
            traffic_mod._EdgePartRead(
                lineage=lineage, elements=lineage.spec.elements,
                width=width, dtype="BF16", format=fmt)
            for lineage, width in zip(lineages, (2, 4), strict=True))
        branch = traffic_mod._EdgeBranchRead(
            producer=None, seeds=frozenset(), rows=4, elements=6,
            spanned=True, gathered=True, law_node=7, parts=parts)
        edge = traffic_mod._EdgeRead(
            producer=3, port="", elements=6, width=3, dtype="BF16",
            inner=6, index=0, branches=(branch,), parts=parts)
        out = {9: traffic_mod.Traffic(
            act_reads=16, in_edges=(edge,))}
        analysis = SimpleNamespace(kv_lengths={
            7: SimpleNamespace(pairs=8)})
        program = SimpleNamespace(
            by_uid=lambda uid: SimpleNamespace(
                uid=uid, display_path="score", op="attention_score"))

        with patch.object(traffic_reads_mod, "_query_share", return_value=2):
            traffic_mod._settle_gathered_live_reads(
                out, analysis=analysis, program=program, shapes=None)

        settled = out[9].in_edges[0].branches[0].parts
        self.assertEqual([value_of(part.elements) for part in settled],
                         [16, 8])
        self.assertEqual(value_of(out[9].act_reads), 64)


if __name__ == "__main__":
    unittest.main()
