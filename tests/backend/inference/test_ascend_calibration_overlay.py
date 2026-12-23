"""A measured Ascend row reaches the estimate that asked for it.

The write side (`kernel_bench`) and the read side (`calibration_overlay`)
are different programs, so a row measured under one key and looked up under
another is invisible — and invisible without failing, which is the whole
reason `point_keys` is the single derivation both read. These assert the
round trip end to end for Ascend 910C + vLLM-Ascend without committing a
bulk measurement CSV into git (real measurements live in the benchmark lake):

    plan_points -> emit.build_row -> validate_row -> calibration_overlay ->
    a row's `t_measured_s` column (both single-rank ops and cross-chassis
    supernode collectives keyed with `n_comm_domain=2`).
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.layout.parallel_config import ParallelConfig
from backend.inference import benchmarks
from backend.inference.framework_bindings import get_binding
from backend.inference.gpu_specs import get_gpu
from kernel_bench.driver import _job_with_comm_domain
from kernel_bench.emit import build_row
from kernel_bench.env import Env
from kernel_bench.invocation import Invocation
from kernel_bench.plan import PlanPoint
from kernel_bench.providers import Provider
from kernel_bench.sweep import plan_points
from kernel_bench.timing import LatencyStats
from tests.sweep_parity import Deployment

NPU = "Ascend-910C-A3"
MODEL = "Qwen/Qwen3-30B-A3B"
CORPUS_PARALLEL = dict(dp_attention=2, ep_moe=2)
CORPUS_SEQ = 8192


class _StubProvider(Provider):
    def version(self, env):
        return "2.10.0.post7"


def _emit_synthetic_rows(jobs, *, comm_domain: str = "host"):
    """Materialize validated Ascend measurement rows through the real write
    path (`Invocation.from_job` -> `emit.build_row` -> `validate_row`)."""
    gpu = get_gpu(NPU)
    env = Env("2.10.0.post7", "npu", "Ascend910_9362", NPU, gpu.mem_bw_gbps)
    binding = get_binding("vllm_ascend")
    by_op = {}
    for entry in binding.kernel_dispatches:
        by_op.setdefault(entry.op, (entry.library, entry.impl_id))

    out = []
    for raw in jobs:
        op = raw["op"]
        if op not in by_op:
            continue
        lib, impl_id = by_op[op]
        stamped = (_job_with_comm_domain(raw, comm_domain)
                   if comm_domain != "host" else raw)
        inv = Invocation.from_job(stamped)
        flops = float(inv.flops_per_rank or 0.0)
        access = float(inv.access_bytes_per_rank or 0.0)
        # Pick a realistic latency strictly above the card's roofline (50%
        # utilization) so achieved <= peak and t_measured >= t_sol.
        t_compute_s = flops / (gpu.bf16_tflops * 1e12) if flops > 0 else 0.0
        t_mem_s = access / (gpu.mem_bw_gbps * 1e9) if access > 0 else 0.0
        p50_us = max(max(t_compute_s, t_mem_s) * 2.0 * 1e6, 25.0)
        provider = _StubProvider(
            library=lib, signature=inv.signature, kernel_impl=impl_id,
            import_name="torch_npu", build=lambda *a: None)
        stats = LatencyStats(
            p50_us=p50_us, p95_us=p50_us * 1.05, mean_us=p50_us * 1.01,
            samples=10, timing_method="l2_drain_sweep_hold")
        row = build_row(inv, provider, stats, env,
                        date="2026-12-23", contributor="@test")
        benchmarks.validate_row(row)
        out.append(row)
    return out


def _estimate(rows=None):
    knobs = {"framework": "vllm_ascend"}
    if rows is not None:
        knobs["calibration_rows"] = rows
    return Deployment(
        model_id=MODEL, gpu_sku=NPU, knobs=knobs,
        selection_mode="latest" if rows is not None else "theoretical_only",
        parallel=ParallelConfig(**CORPUS_PARALLEL),
    ).direct(avg_input_tokens=CORPUS_SEQ, prefill_batch=1, decode_batch=1)


class TestTheOverlayFindsThem(unittest.TestCase):
    """The round trip: what the write side emits reaches the estimate."""

    @classmethod
    def setUpClass(cls):
        parallel = ParallelConfig(**CORPUS_PARALLEL)
        prefill_pt = PlanPoint(
            seq_len=CORPUS_SEQ, s_prefix_cached=0, s_verify=1, batch=1)
        decode_pt = PlanPoint(
            seq_len=CORPUS_SEQ, s_prefix_cached=0, s_verify=1, batch=1)
        prefill_jobs, _ = plan_points(
            MODEL, NPU, parallel, "prefill", [prefill_pt],
            avg_output_tokens=1, framework="vllm_ascend")[prefill_pt]
        decode_jobs, _ = plan_points(
            MODEL, NPU, parallel, "decode", [decode_pt],
            avg_output_tokens=1, framework="vllm_ascend")[decode_pt]
        cls.rows = (
            _emit_synthetic_rows(prefill_jobs)
            + _emit_synthetic_rows(decode_jobs)
        )
        cls.sol = _estimate()
        cls.measured = _estimate(rows=cls.rows)

    def _per_op(self, result):
        return [r for phase in ("per_op_timing", "per_op_timing_decode")
                for r in (result.get(phase) or [])]

    def test_emitted_rows_match_binding_libraries_and_page(self):
        declared = {e.library for e in get_binding("vllm_ascend").kernel_dispatches}
        self.assertTrue(self.rows)
        for r in self.rows:
            self.assertEqual(r["gpu"], NPU, r["op"])
            self.assertIn(r["framework"], declared, r["op"])
            self.assertNotEqual(r.get("timing_method"), "wall_clock", r["op"])
        pages = {json.loads(r["shape_json"]).get("kv_block_size")
                 for r in self.rows
                 if r["phase"] == "decode" and "attention" in r["op"]}
        self.assertTrue(pages <= {128, None}, sorted(p for p in pages if p))

    def test_the_theory_track_does_not_move_when_a_corpus_is_mounted(self):
        theory = [(r["op"], r.get("t_sol_s")) for r in self._per_op(self.sol)]
        with_rows = [(r["op"], r.get("t_sol_s"))
                     for r in self._per_op(self.measured)]
        self.assertEqual(theory, with_rows)

    def test_a_measured_row_reaches_the_op_that_asked_for_it(self):
        hit = [r for r in self._per_op(self.measured)
               if r.get("t_measured_s")]
        self.assertTrue(
            hit, "no measured row reached the estimate — the write side and "
                 "the read side derived different keys")

    def test_a_measured_time_never_beats_the_roofline(self):
        for r in self._per_op(self.measured):
            t_m, t_s = r.get("t_measured_s"), r.get("t_sol_s")
            if t_m and t_s:
                self.assertGreaterEqual(
                    t_m, t_s * 0.999,
                    f"{r['op']}: measured {t_m} beats SOL {t_s}")

    def test_a_cross_chassis_supernode_collective_reaches_the_estimate(self):
        """End-to-end check on a `n_comm_domain=2` (`scaleup`) collective row:
        planned & emitted on the write side for a 32-rank GLM-5.3-Flash
        supernode deployment, then hit by the read side's `RowIdentity`."""
        parallel = ParallelConfig(tp_attention=32, tp_dense_ffn=32,
                                  tp_moe_expert=32)
        pt = PlanPoint(seq_len=1024, s_prefix_cached=0, s_verify=1, batch=1)
        jobs, _ = plan_points(
            "zai-org/GLM-5.3-Flash", NPU, parallel, "prefill", [pt],
            avg_output_tokens=1, framework="vllm_ascend")[pt]
        comm_jobs = [j for j in jobs if j["op"] in ("all_reduce", "all_gather")]
        comm_rows = _emit_synthetic_rows(comm_jobs, comm_domain="scaleup")
        self.assertTrue(comm_rows)
        res = Deployment(
            model_id="zai-org/GLM-5.3-Flash", gpu_sku=NPU,
            knobs={"framework": "vllm_ascend",
                   "calibration_rows": comm_rows},
            selection_mode="latest",
            parallel=parallel,
        ).direct(avg_input_tokens=1024, prefill_batch=1, decode_batch=1)
        comm_hits = [
            r for r in (res.get("per_op_timing") or [])
            if r.get("is_comm") and r.get("t_measured_s")
        ]
        self.assertTrue(
            comm_hits,
            "cross-chassis supernode collective rows did not reach the "
            "32-rank Ascend estimate")


if __name__ == "__main__":
    unittest.main()
