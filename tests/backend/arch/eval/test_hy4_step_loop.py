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


if __name__ == "__main__":
    unittest.main()
