"""Routed-MoE overlap as a plan mode, not a change to the traffic."""
from __future__ import annotations

import json
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.api._models import (
    InferenceEstimateRequest, InferenceEstimateSweepRequest,
    InferenceParallelSweepRequest,
)
from backend.api.estimate_env import resolve_estimate_environment
from backend.inference.capacity import (
    _PHASE_LAUNCH_TOTALS, _sum_phase_launches, estimate_capacity,
)
from backend.inference.sol_law import servingLawPoints
from backend.inference.overlap import (
    DEFAULT_OVERLAP_FEATURES, OVERLAP_FEATURES, OVERLAP_MODES,
    PUBLIC_OVERLAP_MODE, OverlapStage, overlap_features, overlap_mode,
    overlap_time, row_stage,
)
from backend.inference.card import Card
from backend.inference.parallel_config import ParallelConfig
from tests.snapshots import shared_loader, snapshot_config

_SNAP = PROJECT_ROOT / "backend" / "arch" / "snapshots"
_MODEL = "Qwen__Qwen3-30B-A3B"
_MODEL_ID = "Qwen/Qwen3-30B-A3B"


def _result(mode: str):
    cfg = json.loads((_SNAP / f"{_MODEL}.json").read_text())["config"]
    resolved = shared_loader().match(cfg, model_id=_MODEL.replace("__", "/", 1))
    return estimate_capacity(
        config=cfg, resolved=resolved, gpu_sku="H200", num_gpus=8,
        parallel=ParallelConfig(ep_moe=8, dp_attention=8), avg_input_tokens=4096,
        avg_output_tokens=256, overlap_mode=mode,
    )


class TestOverlapArithmetic(unittest.TestCase):
    def test_modes_and_their_critical_paths(self):
        self.assertEqual(OVERLAP_MODES, ("none", "sbo", "tbo", "auto"))
        self.assertEqual(overlap_mode(None), "none")
        with self.assertRaises(ValueError):
            overlap_mode("dbo")

        stages = {
            "routed_dispatch": 2.0, "routed_combine": 3.0,
            "shared_expert": 4.0, "routed_expert_down_gemm": 5.0,
            "attention": 6.0, "dense_ffn": 0.0, "routed_expert": 0.0,
            "tp_all_reduce": 0.0, "other": 0.0,
        }
        comm = {key: 0.0 for key in stages}
        comm.update({"routed_dispatch": 2.0, "routed_combine": 3.0})
        serial = sum(stages.values())

        # SBO has two windows: shared expert beside dispatch, and the routed
        # down GEMM (GEMM2) beside combine. A formula that only subtracts
        # min(D+C, H) misses the second window.
        sbo = overlap_time(serial, 0.0, "sbo", stages=stages,
                           stage_comm=comm, features=[])
        self.assertEqual(sbo["t_sol_s"], serial - 5.0)
        self.assertEqual(sbo["hidden_by_mode_s"], 5.0)
        self.assertEqual(sbo["plans"]["sbo"]["t_sol_s"], sbo["t_sol_s"])
        self.assertEqual(sbo["plans"]["sbo"]["hidden_comm_s"], 5.0)
        self.assertEqual(sbo["formula"],
                         "serial − min(dispatch, shared expert) "
                         "− min(combine, routed down GEMM)")

        # TBO keeps SGLang's ordered two-microbatch schedule, including its
        # fill/drain terms, rather than a naked max(compute, communication).
        tbo = overlap_time(serial, 0.0, "tbo", stages=stages,
                           stage_comm=comm, features=[])
        self.assertEqual(tbo["t_sol_s"],
                         serial - tbo["hidden_by_mode_s"])
        self.assertEqual(tbo["plans"]["tbo"]["t_sol_s"], tbo["t_sol_s"])
        self.assertEqual(
            tbo["plans"]["tbo"]["hidden_comm_s"],
            tbo["hidden_by_mode_s"])
        self.assertLess(tbo["hidden_by_mode_s"], serial)
        self.assertEqual(overlap_time(10.0, 4.0, "none")["t_sol_s"], 10.0)
        self.assertEqual(overlap_time(10.0, 0.0, "tbo")["t_sol_s"], 10.0)

        # `auto` is the planner's mode: it picks the better final critical
        # path and says both what was requested and what ran.
        auto = overlap_time(serial, 0.0, "auto", stages=stages,
                            stage_comm=comm, features=[])
        self.assertEqual(auto["requested_mode"], "auto")
        self.assertIn(auto["mode"], ("sbo", "tbo"))
        self.assertEqual(auto["mode"], (
            "tbo" if tbo["hidden_by_mode_s"] > sbo["hidden_by_mode_s"]
            else "sbo"))
        self.assertEqual(auto["t_sol_s"], (
            tbo["t_sol_s"] if auto["mode"] == "tbo" else sbo["t_sol_s"]))

    def test_auto_uses_the_final_critical_path_not_the_routed_window(self):
        """A mode that hides more routed bytes is not better once the
        non-routed features and the global compute budget are included."""
        stages = {
            "attention": 3.0, "dense_ffn": 10.0, "other": 10.0,
            "shared_expert": 1.0, "routed_expert": 10.0,
            "routed_expert_down_gemm": 1.0, "routed_dispatch": 2.0,
            "routed_combine": 2.0, "tp_all_reduce": 3.0,
        }
        comm = {key: 0.0 for key in stages}
        comm.update({
            "dense_ffn": 10.0, "other": 10.0, "shared_expert": 1.0,
            "routed_expert": 10.0, "routed_expert_down_gemm": 1.0,
            "routed_dispatch": 2.0, "routed_combine": 2.0,
            "tp_all_reduce": 3.0,
        })
        serial = sum(stages.values())
        common = dict(stages=stages, stage_comm=comm,
                      features=["tp_allreduce"])

        sbo = overlap_time(serial, 0.0, "sbo", **common)
        tbo = overlap_time(serial, 0.0, "tbo", **common)
        auto = overlap_time(serial, 0.0, "auto", **common)

        self.assertGreater(tbo["hidden_by_mode_s"],
                           sbo["hidden_by_mode_s"])
        self.assertEqual(sbo["t_sol_s"], tbo["t_sol_s"])
        self.assertEqual(auto["mode"], "sbo")
        self.assertEqual(auto["t_sol_s"], sbo["t_sol_s"])

    def test_auto_uses_the_final_critical_path_without_a_stage_split(self):
        """The legacy aggregate path still asks the planner, not a
        hard-coded SBO fallback."""
        sbo = overlap_time(10.0, 4.0, "sbo", combine=2.0)
        tbo = overlap_time(10.0, 4.0, "tbo", combine=2.0)
        auto = overlap_time(10.0, 4.0, "auto", combine=2.0)

        self.assertEqual((sbo["mode"], sbo["t_sol_s"]), ("sbo", 8.0))
        self.assertEqual((tbo["mode"], tbo["t_sol_s"]), ("tbo", 6.0))
        self.assertEqual((auto["mode"], auto["t_sol_s"]), ("tbo", 6.0))

        withheld = overlap_time(None, 4.0, "auto", combine=2.0)
        self.assertEqual(withheld["mode"], "sbo")
        self.assertIsNone(withheld["t_sol_s"])

    def test_feature_overlap_and_fused_norm_is_not_double_counted(self):
        self.assertEqual(OVERLAP_FEATURES,
                         ("tp_allreduce", "cp_ulysses"))
        self.assertEqual(overlap_features(None), DEFAULT_OVERLAP_FEATURES)
        self.assertEqual(overlap_features([]), ())
        with self.assertRaises(ValueError):
            overlap_features(["async_tp"])

        stages = {
            "attention": 8.0, "dense_ffn": 4.0, "tp_all_reduce": 3.0,
            "shared_expert": 0.0, "routed_expert": 0.0,
            "routed_expert_down_gemm": 0.0, "routed_dispatch": 0.0,
            "routed_combine": 0.0, "other": 0.0,
        }
        comm = {key: 0.0 for key in stages}
        comm.update({"attention": 2.0, "tp_all_reduce": 3.0})
        serial = sum(stages.values())

        plan = overlap_time(serial, 0.0, "none", stages=stages,
                            stage_comm=comm, cp_comm=2.0)
        self.assertEqual(plan["features"], list(DEFAULT_OVERLAP_FEATURES))
        # CP communication is hidden by attention COMPUTE, not by itself,
        # and the one TP feature owns the TP all-reduce bytes.
        self.assertEqual(plan["cp_ulysses_comm_s"], 2.0)
        self.assertEqual(plan["tp_allreduce_comm_s"], 3.0)
        self.assertEqual(plan["hidden_by_features_s"], 5.0)
        self.assertEqual(plan["t_sol_s"], 10.0)

        off = overlap_time(serial, 0.0, "none", stages=stages,
                           stage_comm=comm, cp_comm=2.0, features=[])
        self.assertEqual(off["t_sol_s"], serial)

        # A fused AllReduce+RMSNorm row is `other`, never TP-allreduce:
        # its bytes are already owned by the fusion plan.
        self.assertEqual(
            row_stage({"op": "allreduce_fused_rmsnorm", "role": None,
                       "comm_world": 8, "comm_op": "all_reduce"}).value,
            "other")
        stages["tp_all_reduce"] = 0.0
        stages["other"] = 1.0
        comm["tp_all_reduce"] = 0.0
        comm["other"] = 1.0
        fused = overlap_time(sum(stages.values()), 0.0, "none",
                             stages=stages, stage_comm=comm,
                             cp_comm=2.0, features=["tp_allreduce"])
        self.assertEqual(fused["tp_allreduce_comm_s"], 0.0)

    def test_stages_come_from_row_facts_without_a_spec_declaration(self):
        parallel = SimpleNamespace(tp_attention=4, tp_dense_ffn=4,
                                   tp_moe_expert=1)
        cases = [
            ({"role": "attention_swa", "op": "flash_attention"},
             OverlapStage.ATTENTION),
            ({"role": "ffn_moe_shared", "op": "linear"},
             OverlapStage.SHARED_EXPERT),
            ({"role": "ffn_moe", "op": "silu_and_mul",
              "moe_block_member": True}, OverlapStage.ROUTED_EXPERT),
            ({"role": "ffn_moe", "op": "linear",
              "moe_block_member": True, "node_dims": {"d_model": 2048},
              "shape_out": [16, 2048, 2048]},
             OverlapStage.ROUTED_EXPERT_DOWN_GEMM),
            ({"role": "ffn_moe", "op": "linear",
              "moe_block_member": True, "node_dims": {"d_model": 2048},
              "shape_weight": [16, 2048, 768],
              "shape_out": [16, 2048, 2048]},
             OverlapStage.ROUTED_EXPERT_DOWN_GEMM),
            ({"role": "ffn_moe", "op": "linear",
              "moe_block_member": True, "node_dims": {"d_model": 2048},
              "shape_weight": [16, 768, 2048],
              "shape_out": [16, 2048, 768]},
             OverlapStage.ROUTED_EXPERT),
            ({"role": "ffn_moe", "op": "permute",
              "moe_block_member": True, "node_dims": {"d_model": 2048},
              "shape_out": [16, 2048, 2048]},
             OverlapStage.ROUTED_EXPERT),
            ({"role": "ffn_moe", "op": "combine",
              "moe_block_member": True, "node_dims": {"d_model": 2048},
              "shape_out": [1, 4096, 2048]},
             OverlapStage.ROUTED_EXPERT),
            ({"role": "ffn_dense", "op": "all_to_all",
              "comm_route_leg": "dispatch"}, OverlapStage.ROUTED_DISPATCH),
            ({"role": "ffn_dense", "op": "all_to_all",
              "comm_route_leg": "combine"}, OverlapStage.ROUTED_COMBINE),
            ({"role": "attention", "op": "all_reduce", "comm_world": 4},
             OverlapStage.TP_ALL_REDUCE),
            ({"role": None, "op": "allreduce_fused_rmsnorm",
              "comm_world": 4, "comm_op": "all_reduce"}, OverlapStage.OTHER),
        ]
        for row, stage in cases:
            with self.subTest(row=row):
                self.assertEqual(row_stage(row, parallel), stage)

    def test_the_request_default_is_serial_mode_with_all_features(self):
        request = InferenceEstimateRequest(
            model_id="m", gpu_sku="H200")
        self.assertEqual(request.overlap_mode, "none")
        self.assertEqual(request.overlap_features,
                         list(DEFAULT_OVERLAP_FEATURES))
        self.assertEqual(
            InferenceEstimateRequest(
                model_id="m", gpu_sku="H200", overlap_mode="tbo").overlap_mode,
            "tbo")
        self.assertEqual(
            InferenceEstimateRequest(
                model_id="m", gpu_sku="H200", overlap_mode="auto").overlap_mode,
            "auto")
        with self.assertRaises(ValueError):
            InferenceEstimateRequest(
                model_id="m", gpu_sku="H200", overlap_mode="dbo")
        with self.assertRaises(ValueError):
            InferenceEstimateRequest(
                model_id="m", gpu_sku="H200",
                overlap_features=["fused_norm"])

    def test_request_boundaries_own_their_overlap_defaults(self):
        estimate = InferenceEstimateRequest(model_id="m", gpu_sku="H200")
        row = InferenceEstimateSweepRequest(
            model_id="m", gpu_sku="H200", seq_lens=[1024])
        parallel = InferenceParallelSweepRequest(
            model_id="m", gpu_sku="", contexts=[1024], modes=["tp_tp"])
        self.assertEqual(estimate.overlap_mode, "none")
        self.assertEqual(row.overlap_mode, "none")
        self.assertEqual(parallel.overlap_mode, PUBLIC_OVERLAP_MODE)

    def test_the_estimate_prices_the_mode_without_moving_traffic(self):
        results = {mode: _result(mode) for mode in OVERLAP_MODES}
        none, sbo, tbo, auto = (
            results[mode] for mode in OVERLAP_MODES)
        self.assertEqual(none["overlap_mode"], "none")
        for mode, result in results.items():
            phase = result["phases"]["decode"]
            self.assertEqual(result["overlap_mode"], mode)
            if mode == "auto":
                self.assertEqual(phase["overlap"]["requested_mode"], "auto")
                self.assertIn(phase["overlap"]["mode"], ("sbo", "tbo"))
            else:
                self.assertEqual(phase["overlap"]["mode"], mode)
            self.assertEqual(phase["flops_per_step"],
                             none["phases"]["decode"]["flops_per_step"])
            self.assertEqual(phase["total_bytes"],
                             none["phases"]["decode"]["total_bytes"])

        legs = {row.get("comm_route_leg")
                for row in sbo["per_op_timing_decode"]
                if row.get("comm_route_fanout")}
        self.assertEqual(legs, {"dispatch", "combine"})

        overlap = sbo["phases"]["decode"]["overlap"]
        serial = overlap["serial_t_sol_s"]
        routed = overlap["routed_comm_s"]
        dispatch = overlap["dispatch_comm_s"]
        combine = overlap["combine_comm_s"]
        shared = overlap["shared_expert_s"]
        down = overlap["routed_down_gemm_s"]
        self.assertGreater(routed, 0.0)
        self.assertGreater(combine, 0.0)
        self.assertGreater(down, 0.0)
        self.assertEqual(
            sbo["phases"]["decode"]["t_sol_s"],
            serial - min(dispatch, shared) - min(combine, down))
        self.assertEqual(
            tbo["phases"]["decode"]["t_sol_s"],
            serial - tbo["phases"]["decode"]["overlap"]["hidden_by_mode_s"])
        self.assertLessEqual(sbo["phases"]["decode"]["t_sol_s"],
                             none["phases"]["decode"]["t_sol_s"])

        ids = [a["id"] for a in sbo["assumptions"]]
        self.assertIn("routed_moe_overlap", ids)
        self.assertNotIn("routed_moe_overlap",
                         [a["id"] for a in none["assumptions"]])

        auto_overlap = auto["phases"]["decode"]["overlap"]
        self.assertEqual(auto_overlap["requested_mode"], "auto")
        self.assertEqual(
            auto_overlap["mode"],
            "tbo" if tbo["phases"]["decode"]["t_sol_s"]
            < sbo["phases"]["decode"]["t_sol_s"] else "sbo")

    def test_chunked_prefill_overlap_blocks_sum_instead_of_reusing_one(self):
        """A chunked prefill's overlap block must sum its chunks, not reuse
        the un-chunked phase's metadata beside a folded time."""
        stages = {
            "routed_dispatch": 2.0, "routed_combine": 3.0,
            "shared_expert": 4.0, "routed_expert_down_gemm": 5.0,
            "attention": 6.0, "dense_ffn": 0.0, "routed_expert": 0.0,
            "tp_all_reduce": 0.0, "other": 0.0,
        }
        comm = {key: 0.0 for key in stages}
        comm.update({"routed_dispatch": 2.0, "routed_combine": 3.0})

        def launch(scale: float) -> dict:
            phase = dict.fromkeys(_PHASE_LAUNCH_TOTALS, 0.0)
            walked = {key: value * scale for key, value in stages.items()}
            overlap = overlap_time(
                sum(walked.values()), 0.0, "sbo", stages=walked,
                stage_comm=comm, features=[])
            routed = walked["routed_dispatch"] + walked["routed_combine"]
            by_bound = {
                "compute": sum(walked.values()) - routed,
                "comm": max(0.0, routed - float(overlap["hidden_comm_s"])),
            }
            phase.update(
                t_sol_s=overlap["t_sol_s"], t_sol_by_bound=by_bound,
                overlap=overlap)
            return phase

        chunks = [launch(1.0), launch(0.5)]
        folded = _sum_phase_launches(chunks, repeat=1)
        for field in ("serial_t_sol_s", "hidden_comm_s", "t_sol_s"):
            self.assertEqual(
                folded["overlap"][field],
                sum(chunk["overlap"][field] for chunk in chunks))
        self.assertEqual(folded["t_sol_s"], folded["overlap"]["t_sol_s"])
        self.assertEqual(
            folded["overlap"]["stage_t_sol_s"]["routed_dispatch"], 3.0)
        for plan in ("sbo", "tbo"):
            self.assertIn(plan, folded["overlap"]["plans"])
            for field in ("hidden_comm_s", "t_sol_s", "final_t_sol_s",
                          "final_hidden_comm_s", "final_hidden_by_mode_s",
                          "final_hidden_by_features_s"):
                self.assertEqual(
                    folded["overlap"]["plans"][plan][field],
                    sum(chunk["overlap"]["plans"][plan][field]
                        for chunk in chunks))

    def test_chunked_auto_selects_one_schedule_for_the_folded_endpoint(self):
        """A folded `auto` plan names the better summed schedule, not chunk 1."""
        def phase(stages: dict, mode: str = "auto") -> dict:
            out = dict.fromkeys(_PHASE_LAUNCH_TOTALS, 0.0)
            overlap = overlap_time(
                sum(stages.values()), 0.0, mode, stages=stages,
                stage_comm={key: 0.0 for key in stages}, features=[])
            comm = stages["routed_dispatch"] + stages["routed_combine"]
            by_bound = {
                "compute": sum(stages.values()) - comm,
                "comm": max(0.0, comm - float(overlap["hidden_comm_s"])),
            }
            out.update(t_sol_s=overlap["t_sol_s"],
                       t_sol_by_bound=by_bound, overlap=overlap)
            return out

        # The first chunk favors SBO, the second TBO. The endpoint's answer is
        # the schedule with the lower summed plan time, with SBO winning ties.
        sbo_favor = {
            "routed_dispatch": 2.0, "routed_combine": 2.0,
            "shared_expert": 6.0, "routed_expert_down_gemm": 6.0,
            "attention": 0.0, "dense_ffn": 0.0, "routed_expert": 0.0,
            "tp_all_reduce": 0.0, "other": 0.0,
        }
        tbo_favor = {
            "routed_dispatch": 6.0, "routed_combine": 6.0,
            "shared_expert": 1.0, "routed_expert_down_gemm": 1.0,
            "attention": 2.0, "dense_ffn": 0.0, "routed_expert": 0.0,
            "tp_all_reduce": 0.0, "other": 0.0,
        }
        chunks = [phase(sbo_favor), phase(tbo_favor)]
        folded = _sum_phase_launches(chunks, repeat=1)
        plans = folded["overlap"]["plans"]
        selected = ("tbo"
                    if plans["tbo"]["final_t_sol_s"]
                    < plans["sbo"]["final_t_sol_s"]
                    else "sbo")
        self.assertEqual(folded["overlap"]["mode"], selected)
        self.assertEqual(folded["overlap"]["formula"],
                         plans[selected]["formula"])
        self.assertEqual(folded["overlap"]["t_sol_s"],
                         plans[selected]["final_t_sol_s"])
        self.assertEqual(folded["overlap"]["hidden_comm_s"],
                         plans[selected]["final_hidden_comm_s"])
        self.assertEqual(folded["overlap"]["hidden_by_mode_s"],
                         plans[selected]["final_hidden_by_mode_s"])
        self.assertEqual(folded["overlap"]["hidden_by_features_s"],
                         plans[selected]["final_hidden_by_features_s"])
        self.assertEqual(folded["t_sol_s"], folded["overlap"]["t_sol_s"])
        self.assertEqual(sum(folded["t_sol_by_bound"].values()),
                         folded["t_sol_s"])


class TestServingLawProjection(unittest.TestCase):
    def test_overlap_is_substituted_off_the_record_not_a_new_walk(self):
        snapshot_config(_MODEL_ID)
        request = InferenceEstimateRequest(
            model_id=_MODEL_ID, gpu_sku="H200",
            parallel=ParallelConfig(ep_moe=8, dp_attention=8).to_dict(),
            avg_input_tokens=4096, avg_output_tokens=256,
            selection_mode="theoretical_only")
        environment = resolve_estimate_environment(request)
        record = _record(environment)
        common = dict(card=Card.of("H200"), contexts=(4096,),
                      decodeBatches=(8,), outputTokens=256,
                      comm_latency_us=2.0, launch_floor_us=1.0)
        points = {
            mode: servingLawPoints(record, overlapMode=mode, **common)[0][0]
            for mode in OVERLAP_MODES
        }
        decode = {mode: point["phases"]["decode"]
                  for mode, point in points.items()}
        routed = decode["sbo"]["overlap"]["routed_comm_s"]
        combine = decode["sbo"]["overlap"]["combine_comm_s"]
        self.assertGreater(routed, 0.0)
        self.assertGreater(combine, 0.0)
        overlap = decode["sbo"]["overlap"]
        self.assertEqual(
            decode["sbo"]["t_sol_s"],
            overlap["serial_t_sol_s"]
            - min(overlap["dispatch_comm_s"], overlap["shared_expert_s"])
            - min(overlap["combine_comm_s"],
                  overlap["routed_down_gemm_s"]))
        for mode in ("sbo", "tbo"):
            self.assertEqual(decode[mode]["overlap"]["mode"], mode)
            self.assertLess(decode[mode]["t_sol_s"],
                            decode["none"]["t_sol_s"])
        self.assertLessEqual(decode["tbo"]["t_sol_s"],
                             decode["sbo"]["t_sol_s"])
        self.assertEqual(decode["auto"]["overlap"]["requested_mode"], "auto")
        self.assertEqual(
            decode["auto"]["t_sol_s"],
            min(decode["sbo"]["t_sol_s"], decode["tbo"]["t_sol_s"]))


def _record(environment):
    from backend.inference.sol_law import servingLawRecord
    return servingLawRecord(
        environment, gpu_sku="H200", anchorContext=4096, outputTokens=256,
        parallel=ParallelConfig(ep_moe=8, dp_attention=8),
        capacityCards=("H200",), capacityContexts=(4096,))


if __name__ == "__main__":
    unittest.main()
