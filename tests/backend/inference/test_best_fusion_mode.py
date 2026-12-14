"""The graph-only union of every shipped fusion binding."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.inference.calibration_overlay import (
    _resolve_overlay_context, resolve_framework_binding)
from backend.inference.framework_bindings import (
    BEST_FUSION, DEFAULT_FRAMEWORK, FRAMEWORK_BINDINGS, CardEnvironment,
    ServingDeployment, best_fusion_binding, match_order,
)
from backend.inference.gpu_specs import get_gpu
from backend.inference.parallel_sweep import default_sweep_gpus


class TestBestFusionBinding(unittest.TestCase):
    def test_it_is_the_union_of_every_shipped_binding(self):
        expected = set()
        for binding in FRAMEWORK_BINDINGS.values():
            expected.update(binding.fused_ops())
        binding = best_fusion_binding()
        self.assertEqual(set(binding.fused_ops()), expected)
        self.assertEqual(binding.framework, BEST_FUSION)
        self.assertNotIn(BEST_FUSION, FRAMEWORK_BINDINGS)

    def test_it_keeps_only_the_graph_half_of_each_condition(self):
        binding = best_fusion_binding()
        self.assertTrue(binding.op_implementations)
        for op, impl in binding.op_implementations:
            with self.subTest(op=op):
                self.assertIsNone(impl.source_anchor)
                for when in impl.whens:
                    self.assertIsNone(when.server_flag)
                    self.assertEqual(when.activation_dtype, ())
                    self.assertEqual(when.device, ())
                    self.assertIsNone(when.min_compute_capability)
                    self.assertIsNone(when.below_compute_capability)
                    self.assertEqual(when.refused_devices, ())

    def test_entries_use_the_shared_specificity_order(self):
        order = [match_order(op)
                 for op, _ in best_fusion_binding().op_implementations]
        self.assertEqual(order, sorted(order))

    def test_a_request_resolves_the_union(self):
        card = CardEnvironment.of(get_gpu("Ascend-910C-A3"))
        deployment = ServingDeployment.at(activation_dtype="BF16")
        framework, binding = resolve_framework_binding(
            framework=BEST_FUSION, deployment=deployment, card=card)
        self.assertEqual((framework, binding.framework),
                         (BEST_FUSION, BEST_FUSION))
        self.assertIn("fused_norm_rope", binding.fused_ops())
        self.assertIn("fused_qnorm_rope_kv_insert", binding.fused_ops())

    def test_an_undeployed_request_resolves_the_union(self):
        framework, binding = resolve_framework_binding(framework=BEST_FUSION)
        self.assertEqual((framework, binding.framework),
                         (BEST_FUSION, BEST_FUSION))
        self.assertIn("fused_norm_rope", binding.fused_ops())


    def test_an_unnamed_direct_estimate_keeps_the_concrete_default(self):
        framework, binding = resolve_framework_binding(framework=None)
        self.assertEqual(framework, DEFAULT_FRAMEWORK)
        self.assertEqual(binding.framework, DEFAULT_FRAMEWORK)

    def test_server_flags_are_refused_because_the_union_is_graph_only(self):
        with self.assertRaisesRegex(ValueError, "reads no server flag"):
            resolve_framework_binding(
                framework=BEST_FUSION,
                deployment=ServingDeployment.at(
                    activation_dtype="BF16", server_flags={"anything": True}),
                card=CardEnvironment.of(get_gpu("Ascend-910C-A3")))

    def test_the_default_scaling_series_spans_every_device(self):
        skus = default_sweep_gpus(BEST_FUSION)
        self.assertIn("Ascend-910C-A3", skus)
        self.assertIn("H100-SXM", skus)

    def test_the_warmed_scaling_sweep_defaults_to_post_fusion_envelope(self):
        from backend.api.warm import default_scaling_sweep_request
        request = default_scaling_sweep_request("test/Model")
        self.assertEqual(request.framework, BEST_FUSION)
        self.assertEqual(request.selection_mode, "envelope")
        self.assertTrue(request.sol_only)

    def test_the_gallery_layout_request_defaults_to_post_fusion_envelope(self):
        from backend.api.gallery_frontier import (
            _GALLERY_PRECISION, _layout_request)
        request = _layout_request(
            "test/Model", "B200", 0.9, _GALLERY_PRECISION.canonical(), {})
        self.assertEqual(request.framework, BEST_FUSION)
        self.assertEqual(request.selection_mode, "envelope")

    def test_latest_is_refused_because_the_union_dispatches_no_kernel(self):
        with self.assertRaisesRegex(ValueError, "graph-only union"):
            _resolve_overlay_context(
                framework=BEST_FUSION, selection_mode="latest",
                measurement_scope=None, calibration_rows=None,
                deployment=ServingDeployment.at(activation_dtype="BF16"),
                card=CardEnvironment.of(get_gpu("Ascend-910C-A3")))


if __name__ == "__main__":
    unittest.main()
