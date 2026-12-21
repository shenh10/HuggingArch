"""The real Hy4 B-H3 surfaces: borrowed KV and one stored correction body."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.cache_view import cache_view_from_analysis
from backend.arch.eval.dim import value_of
from backend.arch.eval.program import Program
from backend.arch.eval.traffic import derive
from backend.arch.eval.transforms import Deployment
from backend.arch.layout.physical_cost import PhysicalProjection
from tools.corpus_pins.corpus import CorpusModel


TARGET_LAYERS = [61, 65, 69, 73, 77]


class TestHy4DynamicStepLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = CorpusModel("tencent__Hy4")
        cls.program = Program.of(cls.model.resolved())

    def analysis(self, width: int):
        # Width 1 is the non-speculative walk, and the width law makes that
        # a pin the caller states rather than a hidden engine special case.
        return Deployment(self.program).during("decode").at(
            batch=1, input_tokens=4096, s_verify=width,
            pinned=frozenset({"s_verify"}) if width == 1 else frozenset(),
        ).analyze()

    def step_template(self):
        templates = [template for template in self.program.blocks
                     if template.meta.step_loop is not None]
        (template,) = templates
        return template

    def step_uids(self):
        return {node.uid for node in self.step_template().nodes()}

    def step_metrics(self, analysis):
        multiplicity = analysis.layer_multiplicity()
        traffic = derive(analysis)
        flops = weight_reads = 0
        for uid in self.step_uids():
            count = int(multiplicity.values.get(uid, 1))
            cost = analysis.cost.values.get(uid)
            row = traffic.values.get(uid)
            if cost is not None:
                flops += int(value_of(cost.flops)) * count
            if row is not None:
                weight_reads += int(value_of(row.weight_reads)) * count
        return flops, weight_reads

    def test_dfly_borrows_the_named_target_layers_and_owns_no_cache(self):
        dfly = next(stack for stack in self.program.stacks
                    if stack.name == "dfly")
        layers = next(stage for stage in dfly.stages
                      if stage.name == "layers")
        reader = layers.layer_path
        for stream in ("dsa_topk", "mla_latent", "mla_rope_key"):
            targets = sorted(
                at for (stack, _layer, name), (_source, at)
                in self.program.ir.stream_reads.items()
                if stack == reader and name == stream)
            self.assertEqual(targets, TARGET_LAYERS, stream)

        for width in (1, 7):
            with self.subTest(width=width):
                analysis = self.analysis(width)
                view = cache_view_from_analysis(
                    analysis, cache_scope=frozenset({"dfly"}))
                self.assertEqual(view.entries, ())
                self.assertEqual(view.storage_bytes_at(4096 + width), 0.0)

    def test_one_stored_correction_body_has_runtime_step_costs(self):
        template = self.step_template()
        self.assertEqual(template.meta.stored_count, 1)
        self.assertEqual(len([node for node in template.nodes()
                               if node.op == "token_sample"]), 1)

        storage = {}
        metrics = {}
        for width in (1, 4, 7):
            analysis = self.analysis(width)
            projection = PhysicalProjection(analysis)
            storage[width] = sum(
                int(row.resident_bytes_per_rank)
                for row in projection.artifacts
                if row.node_uid in self.step_uids())
            metrics[width] = self.step_metrics(analysis)
            self.assertEqual(
                int(value_of(analysis.binding["n_verify"])) - 1,
                width - 1)

        self.assertEqual(len(set(storage.values())), 1, storage)
        self.assertEqual(metrics[1], (0, 0))
        for index in range(2):
            per_step_4 = metrics[4][index] / 3
            per_step_7 = metrics[7][index] / 6
            self.assertEqual(per_step_4, per_step_7)
            self.assertGreater(per_step_7, 0)

    def test_symbolic_verify_serving_layers_and_step_repeats(self):
        """A symbolic speculative walk (`s_verify` unpinned) must build
        serving layers cleanly for both backbone and `dfly`, attach the
        symbolic `s_verify - 1` repetition law to every `dfly_correction_step`
        leaf (including grafted collectives), and scale `StepSum` by
        `s_verify - 1` across K."""
        from backend.inference.framework_bindings import get_binding
        from backend.inference.gpu_specs import get_gpu
        from backend.inference.parallel_config import ParallelConfig
        from backend.inference.pipeline import analyze
        from backend.inference.row_roofline import StepSum
        from backend.inference.step_eval import evaluate_step

        res = self.model.resolved()
        cfg = ParallelConfig(tp_attention=8, tp_dense_ffn=8, ep_moe=8)
        fb = get_binding("best_fusion")

        # Symbolic walk (s_verify=2 is unpinned -> symbolic `s_verify`).
        se = evaluate_step(
            res, cfg, phase="decode", batch=1,
            input_tokens=4096, output_tokens=256, s_verify=2)
        backbone = analyze(
            res, parallel=cfg, phase="decode", step_eval=se,
            framework_binding=fb, timed_stacks=frozenset({""}),
            gpu=None, breakdown=False)
        self.assertTrue(backbone.per_op_timing)

        draft = analyze(
            res, parallel=cfg, phase="decode", step_eval=se,
            framework_binding=fb, timed_stacks=frozenset({"dfly"}),
            gpu=None, breakdown=False)
        corr_rows = [
            row for row in draft.per_op_timing
            if "dfly_correction_step" in (row.get("aggregation_id") or "")
        ]
        self.assertTrue(corr_rows)
        # Every correction-step row (including grafted collectives) carries
        # `step_repeats_law = s_verify - 1`.
        self.assertTrue(any(row.get("is_comm") for row in corr_rows))
        for row in corr_rows:
            self.assertEqual(str(row.get("step_repeats_law")), "s_verify - 1")
            self.assertEqual(row.get("step_repeats"), 1)

        # Concrete widths 4 (3 steps) and 7 (6 steps): StepSum doubles
        # correction-step FLOPs, bytes and SOL time exactly.
        values = {}
        for width in (4, 7):
            se_w = evaluate_step(
                res, cfg, phase="decode", batch=1,
                input_tokens=4096, output_tokens=256,
                s_verify=width, pinned=frozenset({"s_verify"}))
            out = analyze(
                res, parallel=cfg, phase="decode", step_eval=se_w,
                framework_binding=fb, timed_stacks=frozenset({"dfly"}),
                gpu=get_gpu("H100-SXM"), breakdown=False)
            rows_w = [
                row for row in out.per_op_timing
                if "dfly_correction_step" in (row.get("aggregation_id") or "")
            ]
            values[width] = {
                column: StepSum.of(rows_w).total(
                    lambda t: t.row[column])
                for column in (
                    "flops_per_rank", "access_bytes_per_rank",
                    "comm_bytes_per_rank", "t_op_s")
            }
        for column, answer in values[4].items():
            self.assertGreater(answer, 0, column)
            self.assertEqual(values[7][column], 2 * answer, column)

    def test_runtime_layer_counts_refuses_conflicting_step_repeats(self):
        """Two contributions that reach the same node with different
        step-loop repetition laws are a broken graph, not a last-writer-wins
        answer."""
        from types import SimpleNamespace

        from backend.arch.eval.analysis import Analysis
        from backend.arch.eval.layer import Layer

        node = SimpleNamespace(uid=1, children=(), display_path="shared.node")
        one = SimpleNamespace(node=node, storage_count=1,
                              count="s_verify - 1")
        two = SimpleNamespace(node=node, storage_count=1, count=2)
        program = SimpleNamespace(contributions=[one, two])
        program.multiplicity = lambda *args, **kwargs: Layer(program, {})

        analysis = Analysis.__new__(Analysis)
        analysis.program = program
        analysis.instances = Layer(None, {})
        analysis.recount = lambda counts, layer, source=None: Layer(program, {})
        analysis._contribution_count = lambda value: value

        with self.assertRaises(ValueError) as raised:
            analysis.runtime_layer_counts()
        self.assertIn("step-loop repetitions", str(raised.exception))

    def test_project_step_repeats_propagates_grafts_and_refuses_conflicts(self):
        """`Analysis.project_step_repeats` owns grafted-node propagation and
        fused-kernel repetition checks (not `inference/serving.py`)."""
        from types import SimpleNamespace

        from backend.arch.eval.analysis import Analysis
        from backend.arch.eval.layer import Layer, Rewrite

        root = SimpleNamespace(uid=10)
        graft = SimpleNamespace(uid=11)
        plain = SimpleNamespace(uid=20)
        step_block = SimpleNamespace(
            meta=SimpleNamespace(step_loop="s_verify - 1"),
            roots=(root,),
        )
        base_program = SimpleNamespace(blocks=(step_block,))
        pre_program = SimpleNamespace(
            nodes=lambda: (root, graft, plain),
            block_of=lambda uid: 0 if uid in (10, 11) else 1,
        )
        fused_same = SimpleNamespace(uid=100)
        post_same = SimpleNamespace(nodes=lambda: (fused_same, plain))
        rewrite_same = Rewrite(
            origins={100: (10, 11)},
            dropped=frozenset({10, 11}),
        )

        analysis = Analysis.__new__(Analysis)
        analysis.program = base_program

        raw = Layer(base_program, {10: "s_verify - 1", 20: 1})
        pre_layer, post_layer = analysis.project_step_repeats(
            raw, pre_program, rewrite_same, post_same)
        self.assertEqual(pre_layer.values, {
            10: "s_verify - 1",
            11: "s_verify - 1",
            20: 1,
        })
        self.assertEqual(post_layer.values, {
            100: "s_verify - 1",
            20: 1,
        })

        # A fused kernel spanning mixed step-loop repetitions is refused.
        fused_mixed = SimpleNamespace(uid=200)
        post_mixed = SimpleNamespace(nodes=lambda: (fused_mixed,))
        rewrite_mixed = Rewrite(
            origins={200: (10, 20)},
            dropped=frozenset({10, 20}),
        )
        with self.assertRaisesRegex(ValueError, "different step_loop"):
            analysis.project_step_repeats(
                raw, pre_program, rewrite_mixed, post_mixed)

        # A step_loop block whose roots disagree is refused.
        other_root = SimpleNamespace(uid=12)
        conflict_block = SimpleNamespace(
            meta=SimpleNamespace(step_loop="s_verify - 1"),
            roots=(root, other_root),
        )
        conflict_program = SimpleNamespace(blocks=(conflict_block,))
        analysis.program = conflict_program
        conflict_raw = Layer(conflict_program, {10: "s_verify - 1", 12: 2})
        with self.assertRaisesRegex(ValueError, "conflicting"):
            analysis.project_step_repeats(
                conflict_raw, pre_program, rewrite_same, post_same)

        # A layer from another Program is refused.
        with self.assertRaisesRegex(ValueError, "another Program"):
            analysis.project_step_repeats(
                raw, pre_program, rewrite_same, post_same)


if __name__ == "__main__":
    unittest.main()
