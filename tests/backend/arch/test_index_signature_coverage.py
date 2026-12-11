"""How many nodes the op templates actually describe.

`shape_in` has been an einsum signature all along — `signature_for` says so —
and `IndexSignature` labels every axis of every input and the output, which is
what lets a consumer ask whether two input axes are the SAME index rather than
merely the same size. When the templates do not fit a node, that machinery
refuses and the caller falls back to positional dispatch.

It refused for 746 of 3,028 nodes across the corpus. A quarter of the graph
was running on the fallback, and the reason was uniform: one template per op,
applied at more than one rank. The op that lost most was `transpose`, which
declares no template at all while `axes` at its call site already determines
its mapping completely.

Pinned rather than asserted at zero. What is left is the explicit forms the
families in the pin file name, among them `position_table_add` and `neg_exp`.
A selection (`topk`, `dsa_topk_mask`, `sliding_window_kv`) keeps the label of
the axis it selects along, its extent bounded (`IndexSignature.selects`).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import backend.arch.axis_propagation as ax
from tools.corpus_pins.corpus import CorpusModel
from tools.corpus_pins.pins.index_refusals import INDEX_REFUSALS, refusals

pytestmark = pytest.mark.regression  # walks every snapshot

SNAPSHOTS = PROJECT_ROOT / "backend" / "arch" / "snapshots"

#: The refusals each model brings, by family `op@rank`: pin P7,
#: `tests/golden/pins/index_refusals.json`: the families listed there per
#: model, such as the root `embedding` at rank 3, a rank-4 `linear` and
#: `sample`, and the rank-1 `exp` / `neg_exp` of a linear-attention decay
#: gate. A checkpoint added on an existing architecture brings that
#: architecture's refusals, no template changed.
PINNED = INDEX_REFUSALS.load()


class TestIndexSignatureCoverage(unittest.TestCase):
    # One test walks every snapshot's validator; the regression lane's own
    # 900 s ceiling is for a test, not for this whole-corpus measurement
    # (SOL takes the same allowance).
    @pytest.mark.timeout(3600)
    def test_the_templates_still_describe_what_they_did(self):
        """746 → 74. Every step was checked against the shape-derived flops
        of all 39 snapshots, which is the number a wrong signature moves and
        a tensor-name gate cannot see. One step moved it — declaring
        `permute`'s second input, which its graph really does pass — and was
        reverted for that reason: the arity is wrong, and correcting it makes
        a routing index a shape source. Both have to be true before it
        changes."""
        measured = {path.stem: refusals(CorpusModel(path.stem))
                    for path in sorted(SNAPSHOTS.glob("*.json"))}
        over = {stem: (sum(families.values()), PINNED[stem]["count"])
                for stem, families in measured.items()
                if sum(families.values()) > PINNED[stem]["count"]}
        self.assertEqual(
            over, {},
            "more nodes lost their index signature than pinned (measured, "
            "pinned) — an op is being applied at a rank none of its templates "
            "describes")
        total = sum(sum(families.values()) for families in measured.values())
        pinned, floor = INDEX_REFUSALS.totals(PINNED)
        self.assertLessEqual(total, pinned)
        self.assertGreaterEqual(
            total, floor,
            f"{pinned - total} fewer refusals than pinned, which is good — "
            f"lower the pins so they cannot drift back")


if __name__ == "__main__":
    unittest.main()


class TestSignatureLabelsAreTheAxes(unittest.TestCase):
    """A fitting template is not enough: its labels are the axes' identities,
    so a template of the right rank with the wrong labels passes the count
    above and still says something false. Checked where each rank-4
    pointwise template is actually applied."""

    def _signature(self, model: str, node_name: str):
        import json

        from backend.arch.eval.projection import project_model
        from tests.snapshots import shared_loader
        from backend.arch.validate._shapes import _rank_node

        config = json.loads((SNAPSHOTS / f"{model.replace('/', '__')}.json")
                            .read_text())["config"]
        resolved = shared_loader().match(config, model_id=model)
        report = project_model(resolved, batch=1, input_tokens=16)

        def find(nodes):
            for nr in nodes:
                if nr.name == node_name and nr.op:
                    return nr
                hit = find(nr.children or [])
                if hit is not None:
                    return hit
            return None

        nr = next(hit for _t, _c, br in report.block_results
                  if (hit := find(br.nodes)) is not None)
        ins = nr.shape_in
        ins = [ins] if ins and not isinstance(ins[0], (list, tuple)) else ins
        node = _rank_node(len(nr.shape_out), None, None, [len(s) for s in ins])
        return ax.signature_for(ax._lookup(nr.op), node, len(nr.shape_out),
                                tuple(len(s) for s in ins))

    def test_the_v4_indexer_relu_reads_the_score_matrix(self):
        sig = self._signature("deepseek-ai/DeepSeek-V4-Pro", "score_relu")
        self.assertEqual(sig.ins, (("B", "n_heads", "s_query", "s_kv"),))
        self.assertEqual(sig.out, ("B", "n_heads", "s_query", "s_kv"))

    def test_the_gemma_v_norm_reads_per_head_features(self):
        sig = self._signature("google/gemma-4-12B-it", "v_norm")
        self.assertEqual(sig.ins, (("B", "n_heads", "s_ctx", "dim"),))
        self.assertEqual(sig.out, ("B", "n_heads", "s_ctx", "dim"))

    def test_the_kda_decay_gate_is_scaled_per_head(self):
        for name in ("g_sigmoid", "g_decay"):
            sig = self._signature("moonshotai/Kimi-K3", name)
            self.assertEqual(sig.ins[0][:3], ("B", "n_heads", "s_ctx"), name)
            self.assertEqual(sig.out[:3], ("B", "n_heads", "s_ctx"), name)


class TestIndexRefusalsMeasurement(unittest.TestCase):
    """Direct-projection P7 refusal measurement (`tools.corpus_pins.pins.index_refusals`)
    uses `axis_propagation.template_refused` as its single authoritative
    predicate and lets resolution/projection/signature errors propagate rather
    than masking them through `validate()`'s `_guarded` wrapper."""

    def test_template_refused_matches_dim_map_eligibility_and_fit(self):
        from backend.arch.ops import OP_REGISTRY
        from backend.arch.schema import CustomOpSpec
        from backend.arch.shape_node import ShapeProbe, _Ref

        def _wired(rout, in_ranks):
            return ShapeProbe(
                out_shape=tuple(range(rout)),
                inputs_obj=tuple(
                    _Ref(src=ShapeProbe(out_shape=tuple(range(r))))
                    for r in in_ranks
                ),
            )

        # Registered ops fitting their declared template -> False.
        self.assertFalse(
            ax.template_refused(OP_REGISTRY["linear"], _wired(3, (3,)), 3, (3,)))
        self.assertFalse(
            ax.template_refused(OP_REGISTRY["concat"], _wired(3, (3, 3)), 3, (3, 3)))
        # Registered ops outside their declared templates -> True.
        self.assertTrue(
            ax.template_refused(OP_REGISTRY["linear"], _wired(4, (4,)), 4, (4,)))
        self.assertTrue(
            ax.template_refused(OP_REGISTRY["concat"], _wired(1, (1, 1)), 1, (1, 1)))
        self.assertTrue(
            ax.template_refused(OP_REGISTRY["exp"], _wired(1, (1,)), 1, (1,)))
        self.assertTrue(
            ax.template_refused(OP_REGISTRY["neg_exp"], _wired(1, (1,)), 1, (1,)))
        # Explicit DimMap and Broadcast ops are handled outside templates -> False.
        self.assertFalse(
            ax.template_refused(
                OP_REGISTRY["dsa_attention_score"], _wired(4, (4, 4, 3)), 4, (4, 4, 3)))
        self.assertFalse(
            ax.template_refused(OP_REGISTRY["add"], _wired(1, (1, 1)), 1, (1, 1)))
        # Missing arriving ranks on a template-backed op counts as refused.
        self.assertTrue(
            ax.template_refused(OP_REGISTRY["linear"], ShapeProbe(out_shape=(0, 1, 2)), 3, None))
        # Spec-scoped CustomOpSpec is not a registry template refusal.
        custom = CustomOpSpec(
            signature={"x": ["B", "s_ctx", "In"], "bias": []},
            shape_kind="axis_replace",
            out_key="Out",
            couples_on=["In"],
            params="In * Out",
            weight_shape=["Out", "In"],
            description="test custom linear",
        )
        self.assertFalse(ax.template_refused(custom, _wired(3, (3, 2)), 3, (3, 2)))

    def test_real_models_match_pinned_refusal_families(self):
        """Real checkpoint projection on representative snapshots (including
        non-zero refusal families and a custom-op model) matches pinned counts."""
        for stem in (
            "Qwen__Qwen3-Coder-Next",
            "deepseek-ai__DeepSeek-V4-Pro",
            "openai__gpt-oss-20b",
            "meta-llama__Llama-3.2-3B",
        ):
            self.assertEqual(
                refusals(CorpusModel(stem)),
                PINNED[stem]["families"],
                stem,
            )

    def test_refusals_propagates_errors_instead_of_returning_zero(self):
        """Because P7 measures directly over `project_model` without
        `validate()`'s `_guarded` wrapper, resolution or evaluation failures
        propagate instead of silently returning `{}`."""
        from types import SimpleNamespace
        from backend.arch.eval.projection.result import NodeReport
        from backend.arch.ops import OP_REGISTRY
        from tools.corpus_pins.pins.index_refusals import refusals_in_block_results

        # Unknown/missing snapshot fails loud instead of returning zero.
        with self.assertRaises(FileNotFoundError):
            refusals(CorpusModel("nonexistent-org__Nonexistent-Model"))

        # Direct counting on real `NodeReport` leaves distinguishes fitting
        # (rank-3 linear -> 0) from refused (rank-4 linear -> 1).
        fit_nr = NodeReport(
            name="proj3", op="linear", flops=0, params=0,
            declaration=OP_REGISTRY["linear"],
            shape_in=[[1, 4, 16]], shape_out=[1, 4, 32],
        )
        refused_nr = NodeReport(
            name="proj4", op="linear", flops=0, params=0,
            declaration=OP_REGISTRY["linear"],
            shape_in=[[1, 2, 4, 16]], shape_out=[1, 2, 4, 32],
        )
        self.assertEqual(
            refusals_in_block_results([
                ("blk", 1, SimpleNamespace(nodes=[fit_nr, refused_nr])),
            ]),
            {"linear@4": 1},
        )

        # A broken leaf inside block_results propagates directly (never
        # swallowed by `_guarded` into an empty refusal map).
        bad_nr = NodeReport(
            name="boom", op="linear", flops=0, params=0,
            declaration=OP_REGISTRY["linear"],
            shape_in=object(), shape_out=[1, 4, 16],
        )
        with self.assertRaises(TypeError):
            refusals_in_block_results([("blk", 1, SimpleNamespace(nodes=[bad_nr]))])
