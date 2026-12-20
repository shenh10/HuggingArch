"""Tests for declarative A-class axioms (schema.AxiomSet + validate/_axioms.py).

The axiom is a JUDGE: it asserts the spec's computed shape/compute/KV matches
the source-derived value declared in the component. Two halves:
  • a real component's axioms hold (DSv4 indexer, source-locked);
  • a wrong declaration FIRES (a judge that can't go red proves nothing).
"""
from __future__ import annotations

import json
import sys
import unittest

from tests.snapshots import shared_loader, snapshot_config
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.validate._axioms import run_axiom_checks

SNAP = (PROJECT_ROOT / "backend" / "arch" / "snapshots"
        / "deepseek-ai__DeepSeek-V4-Pro.json")
MID = "deepseek-ai/DeepSeek-V4-Pro"


def test_a_claimed_count_is_a_number_or_it_raises():
    """A per-position count is compared as a number. An element count the
    call's dims leave unbound is not silently taken as some integer."""
    import pytest
    import sympy as sp
    from types import SimpleNamespace
    from backend.arch.eval.cache import CachedTensor
    from backend.arch.eval.dim import Dim
    from backend.arch.validate._axioms import _Call

    ax = SimpleNamespace(kind="kv_growth", storage="per_token", node=None,
                         src="test", bound=None, expect="d")

    def judged(elements):
        tensor = CachedTensor(node=0, name="k", elements=elements,
                              stored=sp.Symbol("s_kv"), read=sp.Symbol("s_kv"))
        return _Call(template="m", path="m", role="attention", label=None,
                     axioms=None, tensors=(tensor,),
                     dims={"d": Dim(sp.Symbol("d"), 8)})._kv_growth(ax)

    assert judged(Dim(sp.Symbol("d"), 8)) == []
    assert [f.kind for f in judged(16)] == ["axiom_kv_violation"]
    with pytest.raises((TypeError, ValueError)):
        judged(sp.Symbol("s_draft_block"))


def test_a_window_over_a_compressed_cache_is_bounded():
    """DSA's top-k over a 4x compressed cache stores `Min(512, ⌈s_kv/4⌉)`
    positions: as the sequence grows it stops at 512, and a bound claim of
    512 holds while one of 4 (a number that merely appears in it) does not."""
    import sympy as sp
    from types import SimpleNamespace
    from backend.arch.eval.cache import CachedTensor
    from backend.arch.validate._axioms import _Call, _storage_is_bounded

    s_kv = sp.Symbol("s_kv")
    stored = sp.Min(512, sp.ceiling(s_kv / 4))
    assert _storage_is_bounded(stored) is True
    assert _storage_is_bounded(s_kv) is False

    def judged(bound):
        ax = SimpleNamespace(kind="kv_growth", storage="windowed", node=None,
                             src="test", bound=bound, expect=None)
        tensor = CachedTensor(node=0, name="k", elements=1,
                              stored=stored, read=stored)
        return [f.kind for f in _Call(
            template="m", path="m", role="attention", label=None, axioms=None,
            tensors=(tensor,), dims={})._kv_growth(ax)]

    assert judged("512") == []
    assert judged("4") == ["axiom_kv_growth_violation"]


def test_an_undecidable_window_is_unjudged_in_the_config_check():
    """`Min(W, s_kv)` with `W` left free may or may not cap: the config's
    sliding window is not judged against it, and the call says so rather
    than the validator crashing or calling the window unmodelled."""
    import sympy as sp
    from types import SimpleNamespace
    from backend.arch.eval.cache import CachedTensor
    from backend.arch.validate._axioms import _Call, _check_config_windowing

    stored = sp.Min(sp.Symbol("W"), sp.Symbol("s_kv"))
    call = _Call(template="swa", path="layers.0.self_attn", role="attention",
                 label=None, axioms=None, dims={},
                 tensors=(CachedTensor(node=0, name="k", elements=1,
                                       stored=stored, read=stored),))
    resolved = SimpleNamespace(
        config={"sliding_window": 4096},
        spec=SimpleNamespace(validation_exemptions=None))
    (finding,) = _check_config_windowing(resolved, [call])
    assert finding.kind == "axiom_unjudged"
    assert finding.node == "layers.0.self_attn"


def _kinds(ws):
    return {w.kind for w in ws}


class TestAxioms(unittest.TestCase):
    def setUp(self):
        snapshot_config(SNAP.name)
        cfg = json.loads(SNAP.read_text())["config"]
        self.resolved = shared_loader().match(cfg, model_id=SNAP.stem.replace("__", "/", 1))
        self.ix = self.resolved.spec.components["dsv4_indexer"]

    def test_axioms_loaded(self):
        # loader must carry `axioms:` through (BlockGraph is built field-by-field).
        self.assertIsNotNone(self.ix.axioms)
        self.assertTrue(self.ix.axioms.checks)

    def test_indexer_axioms_hold(self):
        # The declared source facts match the engine's computed values.
        ws = run_axiom_checks(MID, self.resolved)
        self.assertEqual(ws, [], f"unexpected axiom violations: {ws}")

    def test_wrong_kv_axiom_fires(self):
        # Break the indexer KV per-position size (Ih → In, the MQA trap) → red.
        kv_ax = next(a for a in self.ix.axioms.checks if a.kind == "kv_growth")
        original = kv_ax.expect
        kv_ax.expect = "n_indexer_heads"  # wrong: cache carries index_head_dim, not index_n_heads
        try:
            ws = run_axiom_checks(MID, self.resolved)
            self.assertIn("axiom_kv_violation", _kinds(ws))
        finally:
            kv_ax.expect = original


class TestMlaFamilyAxioms(unittest.TestCase):
    """Axioms on the shared MLA components hold for every model that uses them,
    and fire on the exact cross-model mistakes they guard against."""

    def _load(self, snap_name, mid):
        p = PROJECT_ROOT / "backend" / "arch" / "snapshots" / snap_name
        snapshot_config(snap_name)
        cfg = json.loads(p.read_text())["config"]
        return mid, shared_loader().match(cfg, model_id=mid)

    def test_mla_axioms_hold_v3_and_kimi(self):
        for snap, mid in (("deepseek-ai__DeepSeek-V3.json", "deepseek-ai/DeepSeek-V3"),
                          ("moonshotai__Kimi-K2-Instruct.json", "moonshotai/Kimi-K2-Instruct")):
            mid, r = self._load(snap, mid)
            self.assertEqual(run_axiom_checks(mid, r), [], f"{mid}: unexpected violations")

    def test_v32_indexer_full_holds(self):
        mid, r = self._load("deepseek-ai__DeepSeek-V3.2.json", "deepseek-ai/DeepSeek-V3.2")
        self.assertEqual(run_axiom_checks(mid, r), [])

    def test_mla_latent_kv_per_head_trap_fires(self):
        # Latent KV is MQA (R+P), not per-head (N*(R+P)) — the classic MLA trap.
        mid, r = self._load("deepseek-ai__DeepSeek-V3.json", "deepseek-ai/DeepSeek-V3")
        kv = next(a for a in r.spec.components["mla_attention"].axioms.checks
                  if a.kind == "kv_growth")
        original = kv.expect
        kv.expect = "n_heads * (d_kv_lora + d_qk_rope)"
        try:
            self.assertIn("axiom_kv_violation", _kinds(run_axiom_checks(mid, r)))
        finally:
            kv.expect = original


class TestComposedAttention(unittest.TestCase):
    """A modern attention layer is a COMPOSITION of KV streams with different
    growth laws (V4 CSA: windowed SWA + growing compressor). The law is
    per-stream; a single component label can't describe it."""

    def _v4(self):
        p = (PROJECT_ROOT / "backend" / "arch" / "snapshots"
             / "deepseek-ai__DeepSeek-V4-Pro.json")
        snapshot_config(p.name)
        return "deepseek-ai/DeepSeek-V4-Pro", shared_loader().match(
            json.loads(p.read_text())["config"], model_id="deepseek-ai/DeepSeek-V4-Pro")

    def test_csa_per_stream_holds(self):
        # kv_concat=windowed + compressor=per_token, declared per-stream → green.
        mid, r = self._v4()
        self.assertEqual(run_axiom_checks(mid, r), [])

    def test_uniform_claim_fires_on_mixed_component(self):
        # Declaring the whole CSA component per_token (node-absent) must fire:
        # kv_concat CAPS, so a uniform claim is wrong — the check tells you to
        # split it per-stream.
        from backend.arch.schema import Axiom
        mid, r = self._v4()
        csa = r.spec.components["dsv4_csa_attention"]
        csa.axioms.checks.append(Axiom(kind="kv_growth", storage="per_token",
                                       src="uniform claim on a mixed component"))
        try:
            self.assertIn("axiom_kv_growth_violation", _kinds(run_axiom_checks(mid, r)))
        finally:
            csa.axioms.checks.pop()


class TestKvGrowthLaw(unittest.TestCase):
    """The kv_growth facet describes the cache GROWTH LAW (per_token / windowed
    / constant_state), not a universal "per token" frame — so SWA and linear
    are correct, and the overcounts that birth the 128TB-class bugs fire."""

    def _load(self, snap_name, mid):
        p = PROJECT_ROOT / "backend" / "arch" / "snapshots" / snap_name
        snapshot_config(snap_name)
        return mid, shared_loader().match(json.loads(p.read_text())["config"], model_id=p.stem.replace("__", "/", 1))

    def test_linear_constant_state_holds(self):
        # Qwen3-Next gated DeltaNet: O(1) recurrent state, no growing cache.
        mid, r = self._load("Qwen__Qwen3-Coder-Next.json", "Qwen/Qwen3-Coder-Next")
        self.assertEqual(run_axiom_checks(mid, r), [])

    def test_linear_declared_per_token_fires(self):
        # The SSM overcount: claiming a linear layer grows KV per token.
        mid, r = self._load("Qwen__Qwen3-Coder-Next.json", "Qwen/Qwen3-Coder-Next")
        ax = r.spec.components["gated_delta_net_fused_attention"].axioms.checks[0]
        ax.storage = "per_token"
        try:
            self.assertIn("axiom_kv_growth_violation", _kinds(run_axiom_checks(mid, r)))
        finally:
            ax.storage = "constant_state"

    def test_swa_windowed_holds_and_per_token_fires(self):
        mid, r = self._load("deepseek-ai__DeepSeek-V4-Pro.json", "deepseek-ai/DeepSeek-V4-Pro")
        self.assertEqual(run_axiom_checks(mid, r), [])
        # The SWA overcount: claiming the windowed cache grows to all S.
        swa = r.spec.components["dsv4_swa_only_attention"].axioms.checks[0]
        swa.storage, swa.bound = "per_token", None
        try:
            self.assertIn("axiom_kv_growth_violation", _kinds(run_axiom_checks(mid, r)))
        finally:
            swa.storage, swa.bound = "windowed", "s_window"

    def test_constant_state_allows_constant_cache_but_not_lq_dependent(self):
        """New semantics: `constant_state` permits a cached recurrent-state
        stream as long as its storage is Lq-INDEPENDENT (the linear/SSM matrix
        state). A stream whose storage depends on Lq is still the overcount."""
        import sympy as sp
        from types import SimpleNamespace
        from backend.arch.eval.cache import CachedTensor
        from backend.arch.validate._axioms import _Call
        ax = SimpleNamespace(kind="kv_growth", storage="constant_state",
                             node=None, src="test", bound=None, expect=None)

        def judged(*tensors):
            return _Call(template="m", path="m", role="attention", label=None,
                         axioms=None, tensors=tensors, dims={})._kv_growth(ax)

        const_node = CachedTensor(
            node=0, name="recurrent_state", elements=sp.Integer(10),
            stored=sp.Integer(1), read=sp.Integer(1))
        self.assertEqual(judged(const_node), [])

        grow_node = CachedTensor(
            node=1, name="grows", elements=sp.Integer(10),
            stored=sp.Symbol("s_kv"), read=sp.Symbol("s_kv"))
        self.assertTrue(judged(grow_node),
                        "constant_state must fire on an Lq-dependent stream")


class TestMixedAndParameterizedSwaAxioms(unittest.TestCase):
    """Mixed-ownership and parameterized SWA window contracts:
    - Owning a windowed key while borrowing an unbounded full value must fail
      `swa_cache_unbounded` (no short-circuit when `tensors` is non-empty);
    - Owning a constant recurrent state while borrowing windowed SWA KV must
      pass (no false positive when owned tensors are non-growing);
    - Parameterized `param_attn` bound to `kv_store` sets `persists=True` and
      surfaces `kv_store`'s tensors to `_window_contract` and
      `_check_config_windowing`, while `kv_borrowed` keeps `persists=False`."""

    def test_window_contract_unit_merges_owned_and_borrowed_tensors(self):
        import sympy as sp
        from backend.arch.eval.cache import CachedTensor
        from backend.arch.validate._axioms import _Call

        s_kv = sp.Symbol("s_kv")
        win_t = CachedTensor(
            node=1, name="k_win", elements=sp.Integer(16),
            stored=sp.Min(sp.Integer(4), s_kv), read=sp.Min(sp.Integer(4), s_kv),
        )
        full_t = CachedTensor(
            node=2, name="v_full", elements=sp.Integer(16),
            stored=s_kv, read=s_kv,
        )
        state_t = CachedTensor(
            node=3, name="conv_state", elements=sp.Integer(64),
            stored=sp.Integer(1), read=sp.Integer(1), recurrent=True,
        )

        # Owned window + borrowed unbounded full -> must fail swa_cache_unbounded.
        mixed_bad = _Call(
            template="mixed_swa", path="layers.1.attn", role="attention",
            label="SWA", axioms=None, tensors=(win_t,),
            borrowed_tensors=(full_t,), dims={},
        )
        self.assertEqual(
            [f.kind for f in mixed_bad._window_contract()],
            ["swa_cache_unbounded"],
        )

        # Owned constant state + borrowed window -> must pass.
        state_plus_win = _Call(
            template="state_swa", path="layers.1.attn", role="attention",
            label="SWA", axioms=None, tensors=(state_t,),
            borrowed_tensors=(win_t,), dims={},
        )
        self.assertEqual(state_plus_win._window_contract(), [])

        # Owned constant state + borrowed unbounded full -> must fail.
        state_plus_full = _Call(
            template="state_swa", path="layers.1.attn", role="attention",
            label="SWA", axioms=None, tensors=(state_t,),
            borrowed_tensors=(full_t,), dims={},
        )
        self.assertEqual(
            [f.kind for f in state_plus_full._window_contract()],
            ["swa_cache_unbounded"],
        )

        # Owned constant state alone (no growing stream at all) -> must fail.
        state_only = _Call(
            template="state_swa", path="layers.1.attn", role="attention",
            label="SWA", axioms=None, tensors=(state_t,),
            borrowed_tensors=(), dims={},
        )
        self.assertEqual(
            [f.kind for f in state_only._window_contract()],
            ["swa_cache_unbounded"],
        )

    def test_mixed_ownership_swa_end_to_end_negative_and_positive(self):
        from tests.backend.arch.test_type_contracts import (
            _BASE_CFG,
            _load_yaml_spec,
        )

        # Negative: family=SWA owns windowed K and borrows unbounded full V.
        mixed_bad_spec = """
match: { model_type: [_test_axioms_mixed_swa_bad] }
dims:
  d_model: config.hidden_size
  n_layers: config.num_hidden_layers
  n_vocab: config.vocab_size
  n_heads: "2"
  d_head: "8"
  s_window: config.sliding_window
blocks:
  full_owner:
    role: attention
    cache: { family: GQA, entries: [{ edge_kind: cache, node: k, kind: kv }, { edge_kind: cache, node: v, kind: kv }] }
    stream_out: { shared_v: v }
    stream_out_kinds: { shared_v: cache }
    input_kinds: [activation]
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
  mixed_swa:
    role: attention
    cache: { family: SWA, entries: [{ edge_kind: cache, node: k_win, kind: kv }] }
    reads: [shared_v]
    read_kinds: { shared_v: cache }
    input_kinds: [activation]
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      k_raw: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      k_win: { op: sliding_window_kv, in: k_raw, dims: { s_window: s_window } }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      kh: { op: head_split, in: k_win, dims: { n_heads: n_heads, d_head: d_head } }
      vh: { op: head_split, in: shared_v, dims: { n_heads: n_heads, d_head: d_head } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, vh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  b0: { input_kinds: [activation], graph: { a: { op: full_owner, in: x } }, outputs: [a] }
  b1: { input_kinds: [activation], graph: { a: { op: mixed_swa, in: x } }, outputs: [a] }
model_inputs: { input_ids: { kind: tokens } }
model:
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    inputs: [embed]
    repeat: n_layers
    streams: {hidden: { edge_kind: activation, carries: true }, shared_v: { edge_kind: cache } }
    per_layer:
      assign:
        - { type: p, range: ["0", "0"] }
        - { type: c, rest: true, reads_from: { shared_v: "0" } }
      map: { p: { template: b0 }, c: { template: b1 } }
  - { name: head, op: linear, boundary_role: output_head,
      dims: { in: d_model, out: n_vocab }, inputs: [layers], weight_axes: [{ replicated: true }, { replicated: true }] }
"""
        r_bad = _load_yaml_spec(
            mixed_bad_spec,
            {**_BASE_CFG, "model_type": "_test_axioms_mixed_swa_bad", "sliding_window": 4},
        )
        findings_bad = run_axiom_checks("mixed_bad", r_bad)
        self.assertIn(
            ("swa_cache_unbounded", "mixed_swa"),
            [(f.kind, f.template) for f in findings_bad],
        )

        # Positive: family=SWA owns constant recurrent state and borrows windowed SWA KV.
        mixed_good_spec = """
match: { model_type: [_test_axioms_mixed_swa_good] }
dims:
  d_model: config.hidden_size
  n_layers: config.num_hidden_layers
  n_vocab: config.vocab_size
  n_heads: "2"
  d_head: "8"
  s_window: config.sliding_window
  s_conv_kernel: "4"
blocks:
  swa_owner:
    role: attention
    cache: { family: SWA, entries: [{ edge_kind: cache, node: kv_win, kind: kv }] }
    stream_out: { shared_kv: kv_win }
    stream_out_kinds: { shared_kv: cache }
    input_kinds: [activation]
    graph:
      q: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      kv_raw: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      kv_win: { op: sliding_window_kv, in: kv_raw, dims: { s_window: s_window } }
      qh: { op: head_split, in: q, dims: { n_heads: n_heads, d_head: d_head } }
      kh: { op: head_split, in: kv_win, dims: { n_heads: n_heads, d_head: d_head } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  state_plus_borrowed_swa:
    role: attention
    cache:
      family: SWA
      entries:
        - { edge_kind: state, state: conv_state, shape: [d_model, s_conv_kernel], carrier: q_proj, kind: conv_state }
    reads: [shared_kv]
    read_kinds: { shared_kv: cache }
    input_kinds: [activation]
    graph:
      q_proj: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
      qh: { op: head_split, in: q_proj, dims: { n_heads: n_heads, d_head: d_head } }
      kh: { op: head_split, in: shared_kv, dims: { n_heads: n_heads, d_head: d_head } }
      score: { op: attention_score, in: [qh, kh], dims: { n_heads: n_heads, d_head: d_head } }
      probs: { op: softmax, in: score, dims: { n_heads: n_heads } }
      ctx: { op: attention_apply, in: [probs, kh], dims: { n_heads: n_heads, d_head: d_head } }
      merged: { op: head_merge, in: ctx, dims: { n_heads: n_heads, d_head: d_head } }
      out: { op: linear, in: merged, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [out]
  b0: { input_kinds: [activation], graph: { a: { op: swa_owner, in: x } }, outputs: [a] }
  b1: { input_kinds: [activation], graph: { a: { op: state_plus_borrowed_swa, in: x } }, outputs: [a] }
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
        r_good = _load_yaml_spec(
            mixed_good_spec,
            {**_BASE_CFG, "model_type": "_test_axioms_mixed_swa_good", "sliding_window": 4},
        )
        self.assertEqual(run_axiom_checks("mixed_good", r_good), [])

    def test_parameterized_swa_source_layer_persists_and_checks_config_windowing(self):
        from backend.arch.eval.program import Program
        from backend.arch.eval.transforms import Deployment
        from backend.arch.validate._axioms import _Call
        from tests.backend.arch.test_type_contracts import (
            _BASE_CFG,
            _load_yaml_spec,
        )

        def _spec(windowed: bool) -> str:
            sw_dim = '  s_window: config.sliding_window\n' if windowed else ''
            kv_nodes = (
                '      kv_raw: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }\n'
                '      kv: { op: sliding_window_kv, in: kv_raw, dims: { s_window: s_window } }\n'
                if windowed else
                '      kv: { op: linear, in: x, dims: { in: d_model, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }\n'
            )
            return f"""
match: {{ model_type: [_test_axioms_param_swa_{windowed}] }}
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
    input_kinds: [activation]
    graph:
{kv_nodes}    outputs: [kv]
  kv_borrowed:
    reads: [shared_kv]
    read_kinds: {{ shared_kv: cache }}
    input_kinds: [activation]
    graph:
      kv: {{ op: identity, in: shared_kv }}
    outputs: [kv]
  param_attn:
    role: attention
    cache: {{ family: SWA }}
    params: {{ kv_source: {{ kind: component }} }}
    input_kinds: [activation]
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
    input_kinds: [activation]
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

        # Windowed kv_store -> passes, layer 0 persists=True & keeps_a_window=True, layer 1 persists=False.
        cfg_ok = {**_BASE_CFG, "model_type": "_test_axioms_param_swa_True", "sliding_window": 4}
        r_ok = _load_yaml_spec(_spec(True), cfg_ok)
        self.assertEqual(run_axiom_checks("param_ok", r_ok), [])
        analysis = Deployment(Program.of(r_ok)).at(batch=1, input_tokens=16).analyze()
        attn_calls = [c for c in _Call.all_in(r_ok, analysis) if c.template == "param_attn"]
        self.assertEqual([c.persists for c in attn_calls], [True, False])
        self.assertTrue(attn_calls[0].keeps_a_window)
        self.assertEqual(len(attn_calls[1].borrowed_tensors), 1)

        # Unbounded kv_store with config sliding_window=4 -> catches BOTH
        # swa_cache_unbounded AND windowing_declared_but_unmodelled.
        cfg_bad = {**_BASE_CFG, "model_type": "_test_axioms_param_swa_False", "sliding_window": 4}
        r_bad = _load_yaml_spec(_spec(False), cfg_bad)
        kinds = _kinds(run_axiom_checks("param_bad", r_bad))
        self.assertIn("swa_cache_unbounded", kinds)
        self.assertIn("windowing_declared_but_unmodelled", kinds)

    def test_unbound_op_const_gate_catches_missing_clamp_limit(self):
        """Every leaf whose op declares `OpSpec.consts` (`clamp`, `clamp_max`,
        `situ`, ...) must receive a finite numeric binding in its frame.
        Dropping `clamp_limit` on Hy4-preview or `vision_config.swiglu_limit` on
        GLM-5.3-Flash must be refused by `run_axiom_checks`."""
        # Positive: Hy4-preview binds `clamp_limit: config.swiglu_limit` (10.0).
        hy4_cfg = snapshot_config("tencent/Hy4-preview")
        r_hy4 = shared_loader().match(hy4_cfg, model_id="tencent/Hy4-preview")
        self.assertEqual(run_axiom_checks("tencent/Hy4-preview", r_hy4), [])

        # Counterfactual 1: drop `clamp_limit` from Hy4-preview's bound dims ->
        # BOTH `clamp_max` and `clamp` fail `unbound_op_const`.
        from backend.arch.loader import ResolvedSpec

        hy4_cfg_no_limit = {k: v for k, v in hy4_cfg.items() if k != "swiglu_limit"}
        r_hy4_unbound = shared_loader().match(hy4_cfg_no_limit, model_id="tencent/Hy4-preview")
        findings = run_axiom_checks("tencent/Hy4-preview", r_hy4_unbound)
        unbound = [f for f in findings if f.kind == "unbound_op_const"]
        self.assertEqual({f.op for f in unbound}, {"clamp_max", "clamp"})
        self.assertTrue(all("clamp_limit" in f.detail for f in unbound))

        # Counterfactual 2: non-finite constant (`inf`) is refused too.
        r_hy4_inf = ResolvedSpec(
            r_hy4.spec,
            {**r_hy4.dim_values, "clamp_limit": float("inf")},
            r_hy4.config,
            r_hy4.view_values,
            declared_by=r_hy4.declared_by,
            checkpoint=r_hy4.checkpoint,
        )
        inf_findings = [
            f for f in run_axiom_checks("tencent/Hy4-preview", r_hy4_inf)
            if f.kind == "unbound_op_const"
        ]
        self.assertEqual({f.op for f in inf_findings}, {"clamp_max", "clamp"})

        # Counterfactual 3: encoder-scoped clamp (GLM-5.3-Flash vision tower)
        # with unpublished `vision_config.swiglu_limit` is refused too.
        glm_cfg = snapshot_config("zai-org/GLM-5.3-Flash")
        r_glm_ok = shared_loader().match(glm_cfg, model_id="zai-org/GLM-5.3-Flash")
        self.assertEqual(run_axiom_checks("zai-org/GLM-5.3-Flash", r_glm_ok), [])
        del glm_cfg["vision_config"]["swiglu_limit"]
        r_glm_unbound = shared_loader().match(glm_cfg, model_id="zai-org/GLM-5.3-Flash")
        glm_unbound = [
            f for f in run_axiom_checks("zai-org/GLM-5.3-Flash", r_glm_unbound)
            if f.kind == "unbound_op_const"
        ]
        self.assertEqual({f.op for f in glm_unbound}, {"clamp_max", "clamp"})


if __name__ == "__main__":
    unittest.main()
