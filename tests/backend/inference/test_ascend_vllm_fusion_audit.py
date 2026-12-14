"""The v0.30.0 vLLM-Ascend fusion audit, as shipped facts.

These tests pin the decisions that are easy to lose in a later audit: the
one-launch candidates the plugin really has, the scopes that keep them from
over-matching, and the compatibility wrappers that look fused by name but
issue more than one launch.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.domain import Answers
from backend.inference.framework_bindings import (
    CardEnvironment,
    ServingDeployment,
    get_binding,
)
from backend.inference.gpu_specs import get_gpu


NPU = CardEnvironment.of(get_gpu("Ascend-910C-A3"))
BF16_NPU = ServingDeployment.at(activation_dtype="BF16")


class TestVllmAscendFusionAudit(unittest.TestCase):
    def _dispatched(self):
        binding = get_binding("vllm_ascend").deployed(BF16_NPU)
        return {
            op: (condition, gated)
            for op, condition, _impl, gated in binding.dispatched()
        }

    def test_audited_one_launch_fusions_are_bound(self):
        """Every high-confidence v0.30.0 launch reached the binding.

        This is not a wishlist: each source anchor in the binding names the
        wrapper and the launch site in the audited commit. The NPU card is
        part of the assertion because an entry whose card half cannot fire is
        a typo, not a binding.
        """
        dispatched = self._dispatched()
        expected = {
            "add_attn_res_combine_norm", "fused_eh_norm",
            "fused_recurrent_kda", "causal_conv1d_packed", "rmsnorm_gated",
            "fused_norm_rope", "fused_qk_mrope",
            "fused_qk_rmsnorm_rope_gate", "fused_qk_norm_rope",
            "fused_qk_norm_partial_rope", "merged_column_parallel_linear_wide",
            "moe_topk_softmax_bias", "moe_topk_sqrtsoftplus",
            "moe_topk_hash_sqrtsoftplus", "indexer_logits",
            "indexer_block_score",
        }
        self.assertLessEqual(expected, dispatched.keys())
        for op in expected:
            with self.subTest(op=op):
                _condition, gated = dispatched[op]
                self.assertTrue(Answers(NPU).decide(gated))

    def test_phase_and_architecture_scopes_survive_loading(self):
        """The graph conditions are the audit's, not the loader's defaults."""
        binding = get_binding("vllm_ascend")

        recurrent = binding.get("fused_recurrent_kda").when
        self.assertEqual(recurrent.graph.phase, ("decode",))
        self.assertEqual(recurrent.graph.architectures,
                         ("Glm5NextForConditionalGeneration",))

        latent_kv = binding.get("fused_norm_rope").when
        self.assertEqual(latent_kv.graph.architectures, (
            "DeepseekV32ForCausalLM", "DeepseekV4ForCausalLM",
            "GlmMoeDsaForCausalLM", "Glm5NextForConditionalGeneration",
        ))

        packed_conv = binding.get("causal_conv1d_packed").when
        self.assertEqual(packed_conv.graph.architectures, (
            "Glm5NextForConditionalGeneration",
            "KimiK3ForConditionalGeneration",
            "Qwen3NextForCausalLM",
            "Qwen3VLMoeForConditionalGeneration",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
        ))

        mrope = binding.get("fused_qk_mrope").when
        self.assertEqual(mrope.graph.architectures, (
            "Qwen3VLForConditionalGeneration",
            "Qwen3VLMoeForConditionalGeneration",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
        ))

        step_norm_rope = binding.get("fused_qk_norm_rope").when
        self.assertEqual(step_norm_rope.graph.architectures,
                         ("Step3p5ForCausalLM",))

        gated_mrope = binding.get("fused_qk_rmsnorm_rope_gate").when
        self.assertEqual(gated_mrope.graph.architectures, (
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
        ))

        minimax = binding.get("fused_qk_norm_partial_rope").when
        self.assertEqual(minimax.graph.architectures, (
            "MiniMaxM3SparseForCausalLM",
            "MiniMaxM3SparseForConditionalGeneration",
        ))
        self.assertEqual(minimax.activation_dtype, ("bf16",))
        self.assertEqual(dict(minimax.graph.dims),
                         {"d_head": (128,), "d_indexer_head": (128,)})

        wide_projection = binding.get(
            "merged_column_parallel_linear_wide").when
        self.assertEqual(wide_projection.graph.architectures, (
            "Glm5NextForConditionalGeneration", "Glm5NextForCausalLM",
            "KimiK3ForConditionalGeneration",
        ))

    def test_hyper_connection_scope_includes_deepseek_v4(self):
        """V4 uses the same HcPre/HcPost AscendC pair as GLM."""
        binding = get_binding("vllm_ascend")
        for op in ("mhc_pre", "mhc_post"):
            with self.subTest(op=op):
                self.assertIn("DeepseekV4ForCausalLM",
                              binding.get(op).when.graph.architectures)

    def test_multi_launch_compatibility_wrappers_stay_unbound(self):
        """Name similarity is not a launch count.

        vLLM-Ascend has wrappers for these CUDA spans, but its NPU bodies
        call two or more kernels (or ordinary torch ops). Binding them would
        understate the launch count, so the graph prices their members.
        """
        bound = set(get_binding("vllm_ascend").fused_ops())
        self.assertNotIn("fused_q_kv_rmsnorm", bound)
        self.assertNotIn("mhc_fused_post_pre", bound)
        self.assertNotIn("fused_hc_head", bound)
        self.assertNotIn("fused_rmsnorm_quant", bound)
        self.assertNotIn("fused_engram_gate", bound)


if __name__ == "__main__":
    unittest.main()
