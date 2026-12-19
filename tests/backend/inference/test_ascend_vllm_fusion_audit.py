"""The v0.35.0rc vLLM-Ascend fusion audit (Ascend 910C/A3 and 950DT/A5).

These tests pin the decisions that are easy to lose in a later audit: the
one-launch candidates the plugin really has, the scopes that keep them from
over-matching, the A5-only (`requires_peaks: [fp8]`) and opt-in flag gates,
and the compatibility wrappers that look fused by name but issue more than
one launch.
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
NPU_A5 = CardEnvironment.of(get_gpu("Ascend-950DT"))
BF16_NPU = ServingDeployment.at(activation_dtype="BF16")


class TestVllmAscendFusionAudit(unittest.TestCase):
    def _dispatched(self):
        binding = get_binding("vllm_ascend").deployed(BF16_NPU)
        return {
            op: (condition, gated)
            for op, condition, _impl, gated in binding.dispatched()
        }

    def test_audited_one_launch_fusions_are_bound(self):
        """Every high-confidence v0.35.0rc launch reached the binding.

        This is not a wishlist: each source anchor in the binding names the
        wrapper and the launch site in the audited commit. The NPU card is
        part of the assertion because an entry whose card half cannot fire is
        a typo, not a binding.
        """
        dispatched = self._dispatched()
        expected = {
            "add_attn_res_combine_norm", "fused_eh_norm",
            "causal_conv1d_packed", "rmsnorm_gated", "fused_qk_mrope",
            "fused_qk_rmsnorm_rope_gate", "fused_qk_norm_rope",
            "merged_column_parallel_linear_wide",
            "moe_topk_softmax_bias", "moe_topk_sqrtsoftplus",
            "moe_topk_hash_sqrtsoftplus", "indexer_logits",
            "indexer_block_score",
        }
        self.assertLessEqual(expected, dispatched.keys())
        self.assertNotIn("fused_qk_norm_partial_rope", dispatched)
        self.assertNotIn("fused_norm_rope", dispatched)
        self.assertNotIn("fused_recurrent_kda", dispatched)
        for op in expected:
            with self.subTest(op=op):
                _condition, gated = dispatched[op]
                self.assertTrue(Answers(NPU).decide(gated))

    def test_architecture_scopes_survive_loading(self):
        """The graph conditions are the audit's, not the loader's defaults."""
        binding = get_binding("vllm_ascend")

        packed_conv = binding.get("causal_conv1d_packed").when
        self.assertEqual(packed_conv.graph.architectures, (
            "Glm5NextForConditionalGeneration",
            "KimiK3ForConditionalGeneration",
            "Qwen3NextForCausalLM",
            "Qwen3VLMoeForConditionalGeneration",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen4ExpForConditionalGeneration",
            "Qwen4ExpForCausalLM",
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
            "Qwen4ExpForConditionalGeneration",
            "Qwen4ExpForCausalLM",
        ))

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
        self.assertNotIn("fused_recurrent_kda", bound)
        self.assertNotIn("fused_kpool_compress_store", bound)
        self.assertNotIn("flash_dsa_gated", bound)
        self.assertNotIn("allreduce_fused_rmsnorm", bound)

    def test_a5_only_fusions_gate_off_910c_and_fire_on_950dt(self):
        """A5 (DaVinci3 / FP8-capable) ops stay off on 910C-A3 and fire on 950DT."""
        dispatched = self._dispatched()
        a5_only = (
            "fused_rmsnorm_quant",
            "fused_engram_gate",
            "mhc_mega_post_pre",
            "mhc_pre_big_fuse",
            "silu_and_mul_with_clamp",
        )
        for op in a5_only:
            with self.subTest(op=op):
                self.assertIn(op, dispatched)
                _condition, gated = dispatched[op]
                self.assertFalse(Answers(NPU).decide(gated), f"{op} must stay off on 910C")
                self.assertTrue(Answers(NPU_A5).decide(gated), f"{op} must fire on 950DT")

    def test_flashmla_dsv41_is_opt_in_a5_tp1_only(self):
        """FLASHMLA_MEGA_ATTN_DSV41 stays off on default CANN path and fires only when opted in at TP=1."""
        default_dispatched = self._dispatched()
        self.assertNotIn("fused_mla_norm_rope_attn_rope_cast", default_dispatched)

        opt_in = get_binding("vllm_ascend").deployed(
            ServingDeployment.at(
                activation_dtype="BF16",
                server_flags={"attention_backend": "FLASHMLA_MEGA_ATTN_DSV41"},
            )
        )
        opt_map = {op: (cond, gated) for op, cond, _i, gated in opt_in.dispatched()}
        self.assertIn("fused_mla_norm_rope_attn_rope_cast", opt_map)
        cond, gated = opt_map["fused_mla_norm_rope_attn_rope_cast"]
        self.assertEqual(cond.world_local, ("tp_attention", "n_heads", (64,)))
        self.assertFalse(Answers(NPU).decide(gated))
        self.assertTrue(Answers(NPU_A5).decide(gated))


if __name__ == "__main__":
    unittest.main()
