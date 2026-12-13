"""Parallelism-scaling sweep — config enumeration + per-GPU throughput.

The Scaling panel's DP-EP / CP-EP / TP-EP / TP-TP charts sweep the deployment
degree X (num_gpus == X, dp_replicas=1), one series per GPU type, reporting
per-GPU throughput. Every enumerated config must be `validate()`-clean, an EP
degree must divide the experts, and whether the model deploys at X is the
layout's answer; EP modes must be empty for dense models.
"""
from __future__ import annotations

from typing import ClassVar

import dataclasses
import json
import sys
import unittest

import pytest
from unittest import mock
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.inference.phases import phase_throughput
from backend.inference.frontier import cloud_point, view_forms
from backend.inference.parallel_sweep import (
    ALL_MODES, EP_MODES, parallel_configs_for_mode, sweep_caps, is_moe,
    estimate_parallel_sweep, legal_parallel_degrees,
    layout_verdict, frontier_layouts, layout_label, config_for_degree,
    cloud_view, SweepCaps,
)
import backend.inference.framework_bindings as fb
from backend.inference.sweep_grid import SWEEP_MAX_GPUS
from backend.inference.card import Card
from backend.inference.parallel_config import ParallelConfig

SNAP = PROJECT_ROOT / "backend" / "arch" / "snapshots"


def _cfg(name):
    return json.loads((SNAP / name).read_text())["config"]


class TestConfigEnumeration(unittest.TestCase):
    def setUp(self):
        self.dsv3 = _cfg("deepseek-ai__DeepSeek-V3.json")
        self.dims = sweep_caps(self.dsv3, model_id="deepseek-ai/DeepSeek-V3")  # E=256 copies, 128 heads

    def test_every_config_valid_and_num_gpus_equals_x(self):
        for mode in ALL_MODES:
            for x, cfg in parallel_configs_for_mode(mode, self.dims):
                self.assertEqual(cfg.validate(), [], f"{mode}@{x} invalid: {cfg}")
                self.assertEqual(cfg.cluster_size, x,
                                 f"{mode}@{x}: num_gpus {cfg.cluster_size} != {x}")
                self.assertEqual(cfg.dp_replicas, 1)

    def test_ep_modes_cap_at_num_experts(self):
        """The expert copies cap the EP ladder, below the enumeration bound.

        Stated on a pool SMALLER than `SWEEP_MAX_GPUS`: with 256 copies and
        a bound of 128 the bound is what bites first, and the test would
        pass while reading nothing about experts."""
        copies = SWEEP_MAX_GPUS // 2
        caps = SweepCaps(moe_enabled=True, moe_pools=(_Pool(copies),))
        xs = [x for x, _ in parallel_configs_for_mode("dp_ep", caps)]
        self.assertEqual(max(xs), copies)
        self.assertTrue(all(x <= copies for x in xs))
        # And the sheet's own model stops at the bound, never past it.
        theirs = [x for x, _ in parallel_configs_for_mode("dp_ep", self.dims)]
        self.assertEqual(max(theirs), SWEEP_MAX_GPUS)

    def test_tensor_parallel_degrees_run_to_the_enumeration_bound(self):
        # Heads do not cap the ladder: past them the layout replicates, and
        # which degrees deploy is the layout's answer. TP-TP runs to the
        # bound; TP-EP still stops where the 256 expert copies stop dividing.
        xs = [x for x, _ in parallel_configs_for_mode("tp_tp", self.dims)]
        self.assertEqual(max(xs), SWEEP_MAX_GPUS)
        xs = [x for x, _ in parallel_configs_for_mode("tp_ep", self.dims)]
        self.assertEqual(max(xs), SWEEP_MAX_GPUS)

    def test_dp_ep_layout(self):
        """DP-EP puts the whole degree in attention DP and expert EP — at
        whatever the top rung is (`SWEEP_MAX_GPUS`, a product bound)."""
        degree, cfg = parallel_configs_for_mode("dp_ep", self.dims)[-1]
        self.assertEqual((cfg.dp_attention, cfg.ep_moe, cfg.tp_attention, cfg.cp),
                         (degree, degree, 1, 1))
        self.assertEqual(degree, SWEEP_MAX_GPUS)


class _Pool:
    def __init__(self, copies):
        self.n_expert_copies = copies


class TestFrontierLayouts(unittest.TestCase):
    """The deployments a decode frontier prices (`frontier_layouts`)."""

    def test_a_moe_splits_attention_tp_within_the_node_and_dp_across(self):
        caps = SweepCaps(moe_enabled=True, moe_pools=(_Pool(256),))
        labels = [layout_label(c) for c in frontier_layouts(caps, "B300", x_max=16)]
        self.assertEqual(labels, [
            "TP1",
            "EP2·DP2", "TP2·EP2", "CP2·EP2", "TP2",
            "EP4·DP4", "TP2·EP4·DP2", "TP4·EP4", "CP4·EP4", "TP4",
            "EP8·DP8", "TP2·EP8·DP4", "TP4·EP8·DP2", "TP8·EP8", "CP8·EP8", "TP8",
            "EP16·DP16", "TP2·EP16·DP8", "TP4·EP16·DP4", "TP8·EP16·DP2",
            "CP16·EP16", "TP16"])

    def test_its_ends_are_the_scaling_panels_dp_ep_and_tp_ep(self):
        caps = SweepCaps(moe_enabled=True, moe_pools=(_Pool(256),))
        layouts = frontier_layouts(caps, "B300", x_max=8)
        for mode in ("dp_ep", "tp_ep", "cp_ep", "tp_tp"):
            self.assertIn(config_for_degree(mode, 8), layouts, mode)
        for cfg in layouts:
            self.assertEqual(cfg.validate(), [])

    def test_a_dense_model_is_tensor_parallel_only(self):
        labels = [layout_label(c) for c in frontier_layouts(
            SweepCaps(moe_enabled=False), "B300", x_max=64)]
        self.assertEqual(labels, ["TP1", "TP2", "TP4", "TP8", "TP16", "TP32", "TP64"])

    def test_attention_tp_stops_at_the_gpus_node(self):
        caps = SweepCaps(moe_enabled=True, moe_pools=(_Pool(256),))
        tps = {g: max(c.tp_attention for c in frontier_layouts(caps, g, x_max=64)
                      if c.ep_moe > 1 and c.cp == 1)
               for g in ("B300", "GB200")}
        self.assertEqual(tps, {"B300": 8, "GB200": 64})

    def test_an_ep_degree_that_leaves_a_pool_fractional_is_skipped(self):
        caps = SweepCaps(moe_enabled=True, moe_pools=(_Pool(12),))
        eps = {c.ep_moe for c in frontier_layouts(caps, "B300", x_max=16)}
        self.assertEqual(eps, {1, 2, 4})


class TestTheLayoutDecidesTheLadder(unittest.TestCase):
    """A degree deploys when the layout walk an estimate starts from accepts
    it; a refused degree carries the layout's reason, and a degree past the
    enumeration bound is a different answer from a refused one."""

    def _resolved(self, stem):
        from tests.snapshots import shared_loader
        return shared_loader().match(_cfg(f"{stem}.json"),
                                     model_id=stem.replace("__", "/", 1))

    def test_cp_ep_runs_the_default_scheme_uncut_by_heads(self):
        """CP-EP runs the default prefill scheme, pcp, which gathers context
        rather than repartitioning heads: Qwen3-30B's 32 query heads bound
        nothing, and the ladder runs to its 128 expert copies. (A head
        repartition's limit is pinned in test_legal_cp / test_attention_plan_cp.)"""
        ladder = legal_parallel_degrees(
            self._resolved("Qwen__Qwen3-30B-A3B"), "cp_ep")
        self.assertEqual([r["x"] for r in ladder["accepted"]],
                         [2, 4, 8, 16, 32, 64, 128])
        self.assertEqual(ladder["refused"], [])
        # EP stops at the 128 copies, inside the bound: nothing past it.
        self.assertIsNone(ladder["beyond_cap"])

    def test_a_tp_degree_past_an_axis_deploys_with_its_replication_named(self):
        """The step's layout accepts a TP degree that some axis no longer
        divides, and names each such axis: its ranks hold copies."""
        for stem in ("Qwen__Qwen3-VL-235B-A22B-Instruct",
                     "moonshotai__Kimi-K2.5"):
            ladder = legal_parallel_degrees(self._resolved(stem), "tp_tp")
            with self.subTest(model=stem):
                at = {r["x"]: r for r in ladder["accepted"]}
                self.assertIn(32, at)
                self.assertTrue(at[32]["warnings"])
                # Said in the deployment's words (af468c39b): what the GPUs
                # hold instead of the split asked for.
                for warning in at[32]["warnings"]:
                    self.assertRegex(warning, "hold copies|keeps all of")
                self.assertEqual(ladder["beyond_cap"], {"cap": SWEEP_MAX_GPUS})

    def test_the_sampled_positions_are_not_a_cp_replication_warning(self):
        """`s_sampled` is `whole` in dims.yaml: the sampled rows live on the
        rank that owns them, no degree cuts them, so a CP degree is never
        "asked to split" them and an accepted one carries no warning."""
        ladder = legal_parallel_degrees(
            self._resolved("deepseek-ai__DeepSeek-V3"), "cp_ep")
        self.assertTrue(ladder["accepted"])
        for row in ladder["accepted"]:
            with self.subTest(x=row["x"]):
                self.assertEqual(row["warnings"], [])

    def test_a_degree_past_the_heads_replicates_and_says_so(self):
        from backend.inference.parallel_sweep import config_for_degree
        warnings = layout_verdict(self._resolved("moonshotai__Kimi-K3"),
                                  config_for_degree("tp_tp", 32))
        self.assertTrue(any("hold copies" in w or "keeps all of" in w
                            for w in warnings), warnings)


class TestMoEGating(unittest.TestCase):
    def test_dense_is_not_moe_ep_modes_empty(self):
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        self.assertFalse(is_moe(llama, model_id="meta-llama/Llama-3.2-1B"))
        env = _base_env(llama, "meta-llama/Llama-3.2-1B")
        for mode in EP_MODES:
            r = estimate_parallel_sweep(mode=mode, contexts=[1024],
                                        gpu_skus=["B300"], base_env=env)
            self.assertFalse(r["moe_enabled"])
            self.assertEqual(r["series"], [])

    def test_dense_tp_tp_runs(self):
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        env = _base_env(llama, "meta-llama/Llama-3.2-1B")
        r = estimate_parallel_sweep(mode="tp_tp", contexts=[1024],
                                    gpu_skus=["B300"], base_env=env)
        pts = [p for p in r["series"][0]["points"] if p["feasible"]]
        self.assertTrue(pts)
        # Both phases are the cloud's: every feasible degree, from one GPU.
        for phase, gpu in (("decode", "tok_s_per_gpu"),
                           ("prefill", "prefill_tok_s_per_gpu")):
            line = cloud_view(r["throughput_cloud"], phase=phase, form="line",
                              x="num_gpus", fix={"batch_key": ["max"]},
                              group_by=["gpu_sku"])
            (series,) = line["series"]
            self.assertEqual(series["points"][0]["num_gpus"], 1)
            self.assertTrue(all(p[gpu] > 0 for p in series["points"]), phase)

    def test_fixed_batch_is_honored_not_silently_max(self):
        # Regression: a pinned per-GPU batch must NOT price the same point as
        # "max" — _stamp_gpu_on_result used to rescale every point to the
        # capacity max, ignoring the requested batch. A pinned batch runs
        # both phases there; "max" runs one prefill request.
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        kw = dict(mode="tp_tp", contexts=[1024], gpu_skus=["B300"])
        r_max = estimate_parallel_sweep(
            batch="max", base_env=_base_env(llama, "meta-llama/Llama-3.2-1B"), **kw)
        r_pin = estimate_parallel_sweep(
            batch=4, base_env=_base_env(llama, "meta-llama/Llama-3.2-1B"), **kw)

        def first(r):
            pts = [p for p in r["throughput_cloud"] if "refused" not in p]
            self.assertTrue(pts)
            return pts[0]
        self.assertEqual(first(r_max)["prefill_batch"], 1)
        self.assertEqual(first(r_pin)["prefill_batch"], 4)
        self.assertNotEqual(first(r_max)["prefill_tok_s_per_gpu"],
                            first(r_pin)["prefill_tok_s_per_gpu"])


class TestPerGpuThroughput(unittest.TestCase):
    _DECODE: ClassVar[dict] = {"t_sol_s": 0.05,
               "binding": {"effective_tokens_per_step": 1000,
                           "effective_tokens_formula": {"symbolic": "B × 1",
                                                        "substituted": "1000 × 1"}}}

    def test_per_gpu_formula(self):
        # per-GPU = (effective_tokens / t_sol) × utm / GPUs, stated once by
        # `phase_throughput` — the payload the sweep reads.
        rates = phase_throughput(self._DECODE, unique_tokens_multiplier=8, num_gpus=8)
        self.assertAlmostEqual(rates["sol"]["per_gpu"], (1000 / 0.05) * 8 / 8)
        # OOM phase → None.
        self.assertIsNone(phase_throughput({"t_sol_s": 0}, unique_tokens_multiplier=1,
                                           num_gpus=1)["sol"])

    def test_a_phase_without_its_payload_has_no_point(self):
        # No second formula anywhere: a phase that carries no `throughput`
        # payload is not recomputed, so there is no point of it.
        self.assertIsNone(cloud_point({"phases": {"decode": dict(self._DECODE)}}))

    def test_attached_throughput_is_not_recomputed(self):
        r = {"phases": {"decode": {
                "batch": 8,
                "throughput": {"sol": {"per_gpu": 123.0, "per_request": 7.0,
                                       "time_per_output_token_s": 1 / 7.0},
                               "concurrent_requests": 8},
             }},
             "unique_tokens_multiplier": 8, "num_gpus": 8}
        self.assertEqual(cloud_point(r)["tok_s_per_gpu"], 123.0)
        self.assertEqual(cloud_point(r)["tok_s_per_user"], 7.0)

    def test_a_points_measured_track_is_never_the_sol_value(self):
        """Measured is a track beside theory: a phase with a SOL rate and no
        measured step time ships a SOL value and no measured value at all."""
        r = {"phases": {
            "decode": {"batch": 4, "throughput": {
                "sol": {"per_gpu": 40.0, "per_request": 10.0,
                        "time_per_output_token_s": 0.1},
                "measured": None, "concurrent_requests": 4}},
            "prefill": {"batch": 1, "t_sol_s": 0.05, "t_measured_s": None,
                        "throughput": {"sol": {"per_gpu": 123.0,
                                               "per_request": 123.0},
                                       "measured": None}}}}
        pt = cloud_point(r)
        self.assertEqual(pt["prefill_tok_s_per_gpu"], 123.0)
        self.assertNotIn("prefill_tok_s_per_gpu_measured", pt)
        self.assertIsNone(pt["prefill_t_measured_s"])

    def test_infeasible_point_carries_the_capacity_reason(self):
        from backend.inference.parallel_sweep import _point
        reason = "weights exceed usable HBM."
        pt = _point(2, ParallelConfig(), {"phases": {}, "max_decode_batch_per_gpu": 0,
                        "infeasibility_reason": reason}, context=1024)
        self.assertFalse(pt["feasible"])
        self.assertEqual(pt["reason"], reason)

    @pytest.mark.regression  # minutes-long
    def test_dsv3_dp_ep_series_shape(self):
        env = _base_env(_cfg("deepseek-ai__DeepSeek-V3.json"), "deepseek-ai/DeepSeek-V3")
        r = estimate_parallel_sweep(mode="dp_ep", contexts=[1024],
                                    gpu_skus=["B300"], base_env=env)
        self.assertTrue(r["moe_enabled"])
        feas = [p for p in r["series"][0]["points"] if p["feasible"]]
        self.assertTrue(feas)
        # per-GPU decode throughput (the cloud's max-batch line) rises off
        # the OOM floor then declines at scale.
        (line,) = cloud_view(r["throughput_cloud"], form="line", x="num_gpus",
                              fix={"batch_key": ["max"]},
                              group_by=["gpu_sku"])["series"]
        decs = [p["tok_s_per_gpu"] for p in line["points"]]
        self.assertEqual(max(decs), decs[decs.index(max(decs))])  # has a peak
        self.assertLess(decs[-1], max(decs))                       # declines by the top
        # The OOM floor says why, in the capacity layer's words: the
        # plain sentence it composes while the weights, the static KV and
        # the card's usable bytes are still in scope (`capacity`), which
        # the page shows as it is.
        oom = [p for p in r["series"][0]["points"] if not p["feasible"]]
        self.assertTrue(oom)
        for point in oom:
            self.assertRegex(point["reason"],
                             r"^weights \(.* GiB\).* exceed usable HBM "
                             r"\(.* GiB\) on B300 at this parallel config\. "
                             r"Raise TP/EP or use a smaller-weight model\.$")

    @pytest.mark.regression  # minutes-long
    def test_points_carry_hover_facts_batch_and_step_time(self):
        """Each point ships the batch its phase ran at and its step times —
        the hover tooltip says why per-GPU throughput saturates (B and t grow
        together at the max-batch operating point) instead of a stuck number."""
        env = _base_env(_cfg("deepseek-ai__DeepSeek-V3.json"), "deepseek-ai/DeepSeek-V3")
        r = estimate_parallel_sweep(mode="dp_ep", contexts=[1024],
                                    gpu_skus=["B300"], base_env=env)
        feas = [p for p in r["series"][0]["points"] if p["feasible"]]
        self.assertTrue(feas)
        for p in r["throughput_cloud"]:
            if "refused" in p:
                continue
            self.assertGreater(p["prefill_batch"], 0)
            self.assertGreater(p["prefill_t_s"], 0)
            # dp_ep: per-GPU rate × step time == the per-GPU batch.
            self.assertAlmostEqual(p["tok_s_per_gpu"] * p["tpot_s"],
                                   p["batch"], places=3)


class TestMeasuredTrackOnARealEstimate(unittest.TestCase):
    """With no measurement in play (theoretical-only lookup), a real estimate
    has no measured time anywhere: the phases, their throughput, and the
    sweep point all say None — never the SOL value under the measured name."""

    def test_theory_only_estimate_has_no_measured_track(self):
        from backend.inference.parallel_config import ParallelConfig
        from backend.inference.parallel_sweep import _estimate_layout, _point
        from tests.snapshots import shared_loader

        config = _cfg("Qwen__Qwen3-8B.json")
        resolved = shared_loader().match(config, model_id="Qwen/Qwen3-8B")
        stamped = _estimate_layout(dict(
            config=config, resolved=resolved, parallel=ParallelConfig(),
            num_gpus=1, contexts=[4096], avg_output_tokens=256,
            selection_mode="theoretical_only", gpu_skus=["H100-SXM"]))
        (entry,) = stamped["H100-SXM"]
        est = entry["sol"]
        for phase in ("prefill", "decode"):
            ph = est["phases"][phase]
            self.assertIsNotNone(ph["t_sol_s"])
            self.assertIsNone(ph["t_measured_s"], phase)
            self.assertEqual(ph["measured_rows"], 0)
            self.assertGreater(ph["total_rows"], 0)
            self.assertIsNone(ph["throughput"]["measured"], phase)
        pt = cloud_point(est)
        self.assertGreater(pt["prefill_tok_s_per_gpu"], 0)
        self.assertNotIn("prefill_tok_s_per_gpu_measured", pt)
        # The deployment's point says only whether it serves.
        chart = _point(1, ParallelConfig(), est, context=4096)
        self.assertTrue(chart["feasible"])
        self.assertEqual([k for k in chart if "prefill" in k], [])


class TestMultiModeBatch(unittest.TestCase):
    """Several axes in one call equal N single-mode calls, env resolved once."""

    def test_dense_batches_ep_skip_and_tp(self):
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        env = _base_env(llama, "meta-llama/Llama-3.2-1B")
        kw = dict(contexts=[1024], gpu_skus=["B300"], base_env=env)
        multi = estimate_parallel_sweep(modes=["dp_ep", "tp_tp"], **kw)
        self.assertEqual(set(multi["by_mode"]), {"dp_ep", "tp_tp"})
        self.assertFalse(multi["by_mode"]["dp_ep"]["moe_enabled"])
        self.assertEqual(multi["by_mode"]["dp_ep"]["series"], [])
        single_tp = estimate_parallel_sweep(mode="tp_tp", **kw)
        self.assertEqual(multi["by_mode"]["tp_tp"]["series"], single_tp["series"])
        self.assertEqual(multi["by_mode"]["tp_tp"]["moe_enabled"], single_tp["moe_enabled"])
        # Single-mode callers still see the flat shape.
        self.assertEqual(single_tp["mode"], "tp_tp")
        self.assertTrue(single_tp["series"])

    def test_forwards_request_selection_mode(self):
        """The Scaling panel's Measured toggle reads t_measured_s; the sweep
        must honour the request's selection_mode instead of forcing theory."""
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        env = _base_env(llama, "meta-llama/Llama-3.2-1B")
        env["selection_mode"] = "latest"
        captured = []

        def fake(payload):
            captured.append(payload.get("selection_mode"))
            return {"__error__": "skip"}

        with mock.patch("backend.measure.pool.pool_enabled", return_value=False), \
             mock.patch("backend.inference.parallel_sweep._estimate_layout_safe", fake):
            estimate_parallel_sweep(mode="tp_tp", contexts=[1024],
                                    gpu_skus=["B300"], base_env=env)
        self.assertTrue(captured)
        self.assertTrue(all(s == "latest" for s in captured))

    def test_unknown_mode_raises(self):
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        env = _base_env(llama, "meta-llama/Llama-3.2-1B")
        with self.assertRaises(ValueError):
            estimate_parallel_sweep(modes=["nope"], contexts=[1024],
                                    gpu_skus=["B300"], base_env=env)

    def test_two_gpus_match_per_sku_singles(self):
        """Walk once per answer to the cards' recorded decisions, restamp
        peaks on each card that reads it — must equal a dedicated call per
        SKU. H100-SXM and B300 are different environments (compute
        capability 9.0 and 10.3), so this is also the check that a card
        reads the other's walk only where it answers every recorded decision
        alike, and is then priced as its own walk would price it."""
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        env = _base_env(llama, "meta-llama/Llama-3.2-1B")
        kw = dict(mode="tp_tp", contexts=[1024], base_env=env)
        both = estimate_parallel_sweep(gpu_skus=["H100-SXM", "B300"], **kw)
        h100 = estimate_parallel_sweep(gpu_skus=["H100-SXM"], **kw)
        b300 = estimate_parallel_sweep(gpu_skus=["B300"], **kw)
        by = {s["gpu_sku"]: s["points"] for s in both["series"]}
        self.assertEqual(by["H100-SXM"], h100["series"][0]["points"])
        self.assertEqual(by["B300"], b300["series"][0]["points"])

    def test_points_past_the_published_context_say_so(self):
        # Every card's point, the restamped ones included, carries the
        # model's published context and whether this request runs past it.
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        env = _base_env(llama, "meta-llama/Llama-3.2-1B")
        for ctx, past in ((131072, False), (262144, True)):
            r = estimate_parallel_sweep(mode="tp_tp", contexts=[ctx],
                                        gpu_skus=["H100-SXM", "B300"],
                                        base_env=env)
            pts = [p for s in r["series"] for p in s["points"]]
            self.assertTrue(pts)
            for p in pts:
                self.assertEqual(p["beyond_max_context"], past, (ctx, p["x"]))
                self.assertEqual(p["max_context_tokens"], 131072)


class TestThroughputCloud(unittest.TestCase):
    """The Scaling panel's throughput point cloud — every layout of the
    sweep at every per-GPU decode batch of its ladder, read off the
    layout's walk, each point also carrying its deployment's prefill — and
    its frontiers and lines drawn as views of it (`cloud_view`)."""

    def test_prefill_is_the_cards_own_on_every_rung_of_its_ladder(self):
        """The sweep prices prefill once per (card, layout, context), at one
        request, and the cloud stamps it on every decode rung: the rungs of
        one deployment state one prefill, and a prefill line along the
        decode batch is therefore not a view of this cloud — the cloud's own
        answer, not a rule a reader keeps.

        A second route to the rate itself: the prompt the request reads over
        the step time the point publishes, neither of which is the
        throughput payload the point's rate comes from."""
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        env = _base_env(llama, "meta-llama/Llama-3.2-1B")
        r = estimate_parallel_sweep(mode="tp_tp", contexts=[1024, 4096],
                                    gpu_skus=["B300"], base_env=env)
        cloud = [p for p in r["throughput_cloud"] if "refused" not in p]
        self.assertTrue(cloud)
        rungs: dict = {}
        for p in cloud:
            self.assertEqual(p["prefill_batch"], 1)
            # prompt tokens over time to first token == the published rate.
            self.assertAlmostEqual(
                p["prefill_tok_s_per_user"] * p["prefill_t_s"],
                p["context"], places=3)
            # ... and per GPU is that over the deployment's GPUs.
            self.assertAlmostEqual(
                p["prefill_tok_s_per_gpu"] * p["num_gpus"],
                p["prefill_tok_s_per_user"], places=3)
            key = (p["gpu_sku"], p["mode"], p["num_gpus"], p["context"])
            rungs.setdefault(key, set()).add(
                (p["prefill_tok_s_per_gpu"], p["prefill_t_s"]))
        self.assertTrue(any(len([p for p in cloud
                                 if (p["gpu_sku"], p["mode"], p["num_gpus"],
                                     p["context"]) == key]) > 1
                            for key in rungs))
        for key, seen in rungs.items():
            self.assertEqual(len(seen), 1, key)
        forms = view_forms(r["throughput_cloud"])
        self.assertIsNone(forms["decode"]["batch"])
        self.assertIn("batch", forms["prefill"]["batch"])
        self.assertIsNone(forms["prefill"]["context"])
        self.assertIsNone(forms["prefill"]["num_gpus"])

    def test_a_view_holds_its_dimensions_and_fronts_each_group(self):
        def pt(gpu, mode, n, c, user, per_gpu):
            return {"mode": mode, "num_gpus": n, "layout": f"{mode}{n}",
                    "gpu_sku": gpu,
                    "context": 1024, "batch_key": f"b{c}",
                    "draft_tokens": 0, "acceptance": 1.0,
                    "ep_load_factor": 1.0, "concurrent_requests": c,
                    "tok_s_per_user": user, "tok_s_per_gpu": per_gpu}
        cloud = [pt("B300", "dp_ep", 8, 64, 100.0, 50.0),
                 pt("B300", "dp_ep", 8, 128, 80.0, 90.0),
                 pt("B300", "dp_ep", 8, 256, 70.0, 85.0),   # dominated
                 pt("B300", "tp_tp", 8, 64, 120.0, 40.0),
                 pt("B300", "dp_ep", 16, 64, 130.0, 30.0),
                 pt("H200", "dp_ep", 8, 64, 60.0, 20.0)]
        v = cloud_view(cloud, fix={"gpu_sku": ["B300"], "num_gpus": [8]},
                            group_by=["mode"])
        fronts = {s["group"]["mode"]: [(p["concurrent_requests"]) for p in s["frontier"]]
                  for s in v["series"]}
        self.assertEqual(fronts, {"dp_ep": [64, 128], "tp_tp": [64]})
        # A control offers what the OTHER held dimensions admit: GPU counts
        # B300 has, cards that have an 8-GPU layout.
        self.assertEqual(v["values"]["num_gpus"], [8, 16])
        self.assertEqual(v["values"]["gpu_sku"], ["B300", "H200"])
        self.assertEqual(v["values"]["batch_key"], ["b64", "b128", "b256"])
        # A dimension holds a set: every point at any of its values is drawn.
        both = cloud_view(cloud, fix={"num_gpus": [8, 16], "mode": ["dp_ep"]},
                               group_by=["gpu_sku", "num_gpus"])
        self.assertEqual({(s["group"]["gpu_sku"], s["group"]["num_gpus"])
                          for s in both["series"]},
                         {("B300", 8), ("B300", 16), ("H200", 8)})
        with self.assertRaises(ValueError):
            cloud_view(cloud, fix={"parallel": ["x"]}, group_by=[])

    def test_a_frontier_point_is_the_sweep_pinned_at_its_batch(self):
        # A second route: the same layout swept with its batch pinned (an
        # independent `_point_batches` override) prices the same decode.
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        kw = dict(mode="tp_tp", contexts=[1024], gpu_skus=["B300"])
        env = _base_env(llama, "meta-llama/Llama-3.2-1B")
        cloud = estimate_parallel_sweep(base_env=env, **kw)["throughput_cloud"]
        (line,) = cloud_view(cloud, fix={}, group_by=["gpu_sku"])["series"]
        # A line of a whole card is several deployments, so it is the best
        # any one of them reaches (`frontier.line_front`) and bends where
        # they hand over; the rungs are the points to re-price.
        front = [p for p in line["frontier"]
                 if not p.get("interpolated") and p["batch_key"] != "max"]
        self.assertGreater(len(front), 2)
        for pt in front[:3]:
            # Pinned, the layout's own point is priced at that batch
            # (`_point_rows` at the pinned batch) and the ladder rung reuses
            # it; unpinned, the rung is a substitution off the max point.
            pinned = estimate_parallel_sweep(base_env=env, batch=pt["batch"], **kw)
            (got,) = [p for p in pinned["throughput_cloud"]
                      if p["num_gpus"] == pt["num_gpus"]
                      and p["batch_key"] == pt["batch_key"]]
            self.assertEqual(got["batch"], pt["batch"])
            self.assertAlmostEqual(got["tok_s_per_gpu"], pt["tok_s_per_gpu"], places=6)
            self.assertAlmostEqual(got["tpot_s"], pt["tpot_s"], places=12)

    @pytest.mark.regression
    def test_cloud_concurrency_and_per_layout_fronts(self):
        dsv3 = _cfg("deepseek-ai__DeepSeek-V3.json")
        env = _base_env(dsv3, "deepseek-ai/DeepSeek-V3")
        r = estimate_parallel_sweep(modes=["dp_ep", "tp_tp"], contexts=[1024],
                                    gpu_skus=["B300"], base_env=env)
        cloud = r["throughput_cloud"]
        # One coordinate per deployment: the one-GPU one is `tp1`.
        self.assertTrue({p["mode"] for p in cloud} <= {"dp_ep", "tp_tp", "tp1"})
        for p in cloud:
            if "refused" in p:
                continue
            # A second route to the requests in flight: cluster tokens/s over
            # one request's tokens/s (plain decode, one token a step).
            self.assertAlmostEqual(
                p["concurrent_requests"],
                p["tok_s_per_gpu"] * p["num_gpus"] / p["tok_s_per_user"], places=6)
        # The card's envelope over every mode: each of its points is on its
        # own layout's front, and no point of the cloud beats one on both axes.
        (env_line,) = cloud_view(cloud, fix={}, group_by=["gpu_sku"])["series"]
        envelope = env_line["frontier"]
        self.assertTrue(envelope)
        key = lambda p: (p["mode"], p["x"], p["batch"])
        per_layout = {key(p) for s in cloud_view(
            cloud, fix={}, group_by=["mode", "num_gpus"])["series"]
            for p in s["frontier"]}
        self.assertTrue({key(p) for p in envelope} <= per_layout)
        for e in envelope:
            self.assertFalse(any(p["tok_s_per_user"] > e["tok_s_per_user"]
                                 and p["tok_s_per_gpu"] > e["tok_s_per_gpu"]
                                 for p in cloud), e)


def _base_env(config, model_id):
    return dict(
        config=config, gpu_sku="B300", gpu_memory_fraction=0.9,
        num_gpus=8, avg_output_tokens=256, parallel=None,
        selection_mode="theoretical_only", model_id=model_id,
    )


class TestSweepRobustness(unittest.TestCase):
    """A single invalid (mode, degree) point must not sink the whole sweep."""

    def test_a_card_that_cannot_time_the_format_drops_only_its_own_series(self):
        # NVFP4 W4A4 computes in FP4, which Hopper / Ada cards list no peak
        # for. Every layout used to fail on the series' first card and the
        # whole mode read "unavailable" ("TP does not apply to this model"),
        # though the Blackwell cards price it.
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        env = {**_base_env(llama, "meta-llama/Llama-3.2-1B"),
               "precision": {"preset": "w_nvfp4_w4a4_kv_fp8"}}
        r = estimate_parallel_sweep(mode="tp_tp", contexts=[1024],
                                    gpu_skus=["H100-SXM", "B300"], base_env=env)
        self.assertNotIn("unavailable", r)
        by = {s["gpu_sku"]: s["points"] for s in r["series"]}
        self.assertTrue(all("FP4" in p["error"] for p in by["H100-SXM"]))
        self.assertTrue(any(p["feasible"] for p in by["B300"]))
        # And the card that CAN time it is priced on the cloud both phases
        # are drawn from; the card that cannot is absent there, with why.
        priced = [p for p in r["throughput_cloud"] if "refused" not in p]
        self.assertTrue(priced)
        self.assertEqual({p["gpu_sku"] for p in priced}, {"B300"})
        self.assertTrue(all(p["prefill_tok_s_per_gpu"] > 0
                            and p["tok_s_per_gpu"] > 0 for p in priced))
        self.assertTrue(all("FP4" in p["reason"] for p in r["throughput_cloud"]
                            if p.get("gpu_sku") == "H100-SXM"))

    def test_ep_degrees_divide_expert_copies(self):
        # Step-3.7 has 288 expert copies (= 32·9). EP degrees that do not divide
        # 288 (64/128/256) are not deployments and must be dropped from the
        # ladder, not attempted and crashed at layout time.
        caps = sweep_caps(_cfg("stepfun-ai__Step-3.7-Flash.json"),
                          model_id="stepfun-ai/Step-3.7-Flash")
        self.assertEqual([p.n_expert_copies for p in caps.moe_pools], [288])
        for mode in EP_MODES:
            xs = [x for x, _ in parallel_configs_for_mode(mode, caps)]
            self.assertTrue(all(288 % x == 0 for x in xs),
                            f"{mode}: {xs} carries a non-divisor of 288")
            self.assertNotIn(64, xs)   # 288 % 64 == 32
            self.assertNotIn(128, xs)

    def test_restamping_a_preparation_moves_its_price_and_its_card(self):
        """A preparation restamped onto another card carries that card's
        price and the card itself (its kernels' dispatch is asked there);
        the framework binding carries no card and moves unchanged. Whether
        a walk taken elsewhere reads on it is asked where the walk's rows
        are read (`walks_on`)."""
        from backend.inference import capacity as cap

        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        prep = cap._capacity_preparation(
            config=llama, gpu_sku="H100-SXM",
            knobs=cap.CapacityKnobs(model_id="meta-llama/Llama-3.2-1B",
                                    framework="vllm"))
        moved = cap._restamp_gpu(prep, Card.of("B200"))
        self.assertEqual(moved.gpu_sku, "B200")
        self.assertEqual(prep.card.environment,
                         Card.of("H100-SXM").environment)
        self.assertEqual(moved.card.environment,
                         Card.of("B200").environment)
        self.assertEqual(moved.framework_binding, prep.framework_binding)

    def _fp8_walk(self):
        """MiniMax-M2.7, an FP8 checkpoint, walked on H100: its matmuls run
        FP8 there because the card lists the column (`peak_fp8`), a
        decision Ampere answers otherwise (weight-only, BF16)."""
        from backend.inference import capacity as cap

        config = _cfg("MiniMaxAI__MiniMax-M2.7.json")
        knobs = cap.CapacityKnobs(
            model_id="MiniMaxAI/MiniMax-M2.7", framework="vllm",
            parallel=ParallelConfig(tp_attention=8, tp_dense_ffn=8, ep_moe=8),
            num_gpus=8)
        prep = cap._capacity_preparation(
            config=config, gpu_sku="H100-SXM", knobs=knobs)
        pending = cap._capacity_pending(
            prep, avg_input_tokens=256, avg_output_tokens=16,
            prefill_batch_override=1, decode_batch_override=1, breakdown=False)
        return prep, pending

    def test_a_walks_rows_read_only_on_a_card_it_is_right_on(self):
        """The rows road (`capacity._point_rows` → `PendingEstimate.
        priced_on`) and the stamping road (`_stamp_gpu_on_result`) ask one
        question: does the card answer every card decision the walk
        recorded alike? On Ampere, which lists no FP8 column, the H100 walk
        is refused, naming the decision; on B200, which lists one, its rows
        are read. Unchecked, a crossing like this priced DeepSeek-V4-Flash's
        B200 prefill off an H100-SXM walk — 270 rows where B200's own walk
        has 274, the routed activation at BF16 where that card runs FP8."""
        from backend.arch.eval.analysis import Point
        from backend.inference import capacity as cap

        prep, pending = self._fp8_walk()
        base = pending.finish()
        batches = {"per_op_timing": 1, "per_op_timing_decode": 1,
                   "per_op_timing_draft": 1}
        a100 = cap._restamp_gpu(prep, Card.of("A100-80G-SXM"))
        with self.assertRaises(ValueError) as refused:
            cap._point_rows(base, a100, batches, pending, Point({}),
                            breakdown=False)
        self.assertIn("A100-80G-SXM", str(refused.exception))
        self.assertIn("peak_fp8", str(refused.exception))
        with self.assertRaises(ValueError):
            cap._stamp_gpu_on_result(
                base, a100, pending.ceilings, batches={}, rows={},
                walks=pending.walk_of_rows, point=Point({}),
                breakdown=False)
        moved = cap._point_rows(base, cap._restamp_gpu(prep, Card.of("B200")),
                                batches, pending, Point({}), breakdown=False)
        self.assertEqual(
            [len(moved[k]) for k in batches],
            [len(base.get(k) or []) for k in batches])

    def test_a_walk_read_on_another_card_dispatches_as_that_card(self):
        """A walk read on a card it is right on keys its rows as that card's
        own walk does: the provider a framework dispatches a row to is
        asked of the card the row is priced on (`walks_on` mints the walk
        read there, `PendingEstimate.keyed_at`). A BF16 Llama walked on
        B200 is admitted on H100, where vLLM dispatches attention to
        FlashAttention 3 (compute capability [9.0, 10.0)) and B200 to none:
        the keys read on H100 are H100's own, not B200's."""
        from backend.inference import capacity as cap

        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        knobs = cap.CapacityKnobs(model_id="meta-llama/Llama-3.2-1B",
                                  framework="vllm", selection_mode="envelope")

        def walked(sku):
            prep = cap._capacity_preparation(config=llama, gpu_sku=sku,
                                             knobs=knobs)
            return prep, cap._capacity_pending(
                prep, avg_input_tokens=256, avg_output_tokens=16,
                prefill_batch_override=1, decode_batch_override=1,
                breakdown=False)

        def keys(pending, sku):
            rows = {name: pending.finish()[name]
                    for name in pending.walk_of_rows}
            _rows, points = pending.keyed_at(rows, gpu_sku=sku)
            return {name: [pt.key for pt in pts]
                    for name, pts in points.items()}

        _b200, on_b200 = walked("B200")
        _h100, on_h100 = walked("H100-SXM")
        self.assertTrue(on_b200.admits(Card.of("H100-SXM")))
        read = keys(on_b200, "H100-SXM")
        self.assertEqual(read, keys(on_h100, "H100-SXM"))
        self.assertNotEqual(read, keys(on_b200, "B200"))

    def test_a_restamped_preparation_refuses_as_one_built_there(self):
        """Whether a card can load the weights at all is a fact of the card's
        price (`_preparation_fields`): a preparation restamped onto a card
        refuses it exactly as a preparation built there does. Qwen3-8B at
        15 % of HBM fits an H200 and not an H100, in both directions."""
        from backend.inference import capacity as cap

        qwen = _cfg("Qwen__Qwen3-8B.json")
        knobs = cap.CapacityKnobs(model_id="Qwen/Qwen3-8B",
                                  gpu_memory_fraction=0.15)
        built = {sku: cap._capacity_preparation(config=qwen, gpu_sku=sku,
                                                knobs=knobs)
                 for sku in ("H200", "H100-SXM")}
        self.assertIsNone(built["H200"].refusal_reason)
        self.assertIsNotNone(built["H100-SXM"].refusal_reason)
        for source, sku in (("H200", "H100-SXM"), ("H100-SXM", "H200")):
            self.assertEqual(
                cap._restamp_gpu(built[source], Card.of(sku)).refusal_reason,
                built[sku].refusal_reason, (source, sku))

    def test_one_road_refuses_both_an_off_card_and_an_off_stage_card(self):
        """`PendingEstimate.priced_on` is the one road from a walk to a
        card's numbers, and it asks BOTH facts a walk is a function of: the
        card decisions it recorded and the pipeline stage its ceilings
        bound."""
        from backend.inference import capacity as cap
        from backend.inference.card import Card

        prep, pending = self._fp8_walk()
        admitted = cap._restamp_gpu(prep, Card.of("H200"))
        pending.priced_on(admitted)

        class OwnStage:
            pp_stage = pending.ceilings.pp_stage

            def refuse_unless_one_stage(self, rows_stage, _gpu_sku):
                return None

        pending.priced_on(admitted, OwnStage())
        with self.assertRaises(ValueError) as refused:
            pending.priced_on(cap._restamp_gpu(prep, Card.of("A100-80G-SXM")))
        self.assertIn("peak_fp8", str(refused.exception))
        stage = pending.ceilings.pp_stage

        class OtherStage:
            pp_stage = 1 if stage != 1 else 2

            def refuse_unless_one_stage(self, rows_stage, gpu_sku):
                assert rows_stage != self.pp_stage
                raise ValueError(
                    f"{gpu_sku}: the rows to re-price are pipeline stage "
                    f"{rows_stage}'s, and this card's ceilings bind stage "
                    f"{self.pp_stage}")

        with self.assertRaises(ValueError) as off_stage:
            pending.priced_on(admitted, OtherStage())
        self.assertIn("pipeline stage", str(off_stage.exception))

    def test_a_result_with_no_prefill_rows_is_not_stamped_from_a_prefill_walk(self):
        """Small-batch Scaling can carry decode alone: its row lists say
        which phases exist, so the stamper must not ask every walk by name."""
        from backend.arch.eval.analysis import Point
        from backend.inference import capacity as cap

        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        knobs = cap.CapacityKnobs(model_id="meta-llama/Llama-3.2-1B")
        prep = cap._capacity_preparation(config=llama, gpu_sku="H100-SXM",
                                         knobs=knobs)
        pending = cap._capacity_pending(
            prep, avg_input_tokens=256, avg_output_tokens=16,
            prefill_batch_override=1, decode_batch_override=1, breakdown=False)
        base = pending.finish()
        rows = {"per_op_timing": [], "per_op_timing_decode":
                base["per_op_timing_decode"], "per_op_timing_draft": []}
        walks = {"per_op_timing_decode": pending.walk_of_rows[
            "per_op_timing_decode"]}
        out = cap._stamp_gpu_on_result(
            base, prep, pending.ceilings,
            batches={"per_op_timing": 1, "per_op_timing_decode": 1,
                     "per_op_timing_draft": 1},
            rows=rows, walks=walks, point=Point({}), breakdown=False)
        self.assertEqual(list(out["phases"]), ["decode"])
        self.assertTrue(out["phases"]["decode"])

    def test_the_default_series_is_the_framework_s_own_device(self):
        """The series a sweep defaults to is every card the framework runs
        on — and only those. The sheet spans two devices; a default that
        ignored `FrameworkBinding.devices` would walk vLLM onto an Ascend
        card, which is `FrameworkNotOnDevice`, not a sweep point."""
        import backend.inference.parallel_sweep as ps
        from backend.inference.gpu_specs import get_gpu

        ascend = [s for s in ps.DEFAULT_SWEEP_GPUS
                  if get_gpu(s).device == "npu"]
        self.assertTrue(ascend, "the sheet has no npu card to tell apart")
        self.assertEqual(sorted(ps.default_sweep_gpus("vllm_ascend")),
                         sorted(ascend))
        self.assertFalse(set(ps.default_sweep_gpus("vllm")) & set(ascend))
        self.assertEqual(ps.default_sweep_gpus(),
                         ps.default_sweep_gpus(fb.DEFAULT_FRAMEWORK))
        self.assertEqual(sorted(ps.default_sweep_gpus(fb.THEORY)),
                         sorted(ps.DEFAULT_SWEEP_GPUS))

    def test_an_explicit_off_device_card_is_still_refused(self):
        """Filtering the DEFAULT does not forgive an explicit ask: naming
        an Ascend card while running vLLM is the error it always was."""
        import backend.inference.parallel_sweep as ps
        from backend.inference.gpu_specs import get_gpu

        ascend = next(s for s in ps.DEFAULT_SWEEP_GPUS
                      if get_gpu(s).device == "npu")
        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        payload = {
            "config": llama, "model_id": "meta-llama/Llama-3.2-1B",
            "gpu_skus": [ascend], "contexts": [1024],
            "avg_output_tokens": 128, "parallel": ParallelConfig(),
            "num_gpus": 1, "selection_mode": "theoretical_only",
            "framework": "vllm",
        }
        with self.assertRaises(fb.FrameworkNotOnDevice):
            ps._estimate_layout(payload)

    def test_a_layout_walks_once_per_answer_to_its_card_decisions(self):
        """`_estimate_layout` over the theoretical series prepares once and
        walks once per answer to the card decisions a walk records: a BF16
        Llama asks every CUDA card only for its BF16 column, so those cards
        share one walk; a card of another platform answers the binding's
        device scope otherwise and walks its own — once per answer, not once
        per card, nor per environment.

        Counting the walks is the check that survives numbers that come out
        alike: a series walked per card again would show up here."""
        import backend.inference.capacity as cap
        import backend.inference.parallel_sweep as ps
        from backend.inference.gpu_specs import get_gpu

        series = list(ps.default_sweep_gpus(fb.THEORY))
        prepared, walked = [], []
        real_prep, real_pending = ps._capacity_preparation, cap._capacity_pending

        def spy_prep(*, config, gpu_sku, knobs):
            prepared.append(gpu_sku)
            return real_prep(config=config, gpu_sku=gpu_sku, knobs=knobs)

        def spy_pending(p, **kwargs):
            if kwargs.get("anchor"):
                walked.append(p.gpu_sku)
            return real_pending(p, **kwargs)

        llama = _cfg("meta-llama__Llama-3.2-1B.json")
        payload = {
            "config": llama, "model_id": "meta-llama/Llama-3.2-1B",
            "gpu_skus": series, "contexts": [1024, 4096],
            "avg_output_tokens": 128, "parallel": ParallelConfig(),
            "num_gpus": 1, "selection_mode": "theoretical_only",
            "framework": fb.THEORY,
        }
        with mock.patch.object(ps, "_capacity_preparation", spy_prep), \
                mock.patch.object(cap, "_capacity_pending", spy_pending):
            out = ps._estimate_layout(payload)
        self.assertEqual(sorted(out), sorted(series))
        self.assertEqual(prepared, [series[0]])
        devices = {get_gpu(sku).device for sku in series}
        self.assertEqual(len(walked), len(devices))
        self.assertEqual(walked[0], series[0])
        self.assertEqual({get_gpu(sku).device for sku in walked}, devices)
        self.assertTrue(all([e["context"] for e in out[s]] == [1024, 4096]
                            for s in series))

    def test_estimate_layout_safe_isolates_a_crash(self):
        import backend.inference.parallel_sweep as ps

        def boom(_payload):
            raise ValueError("kaboom")

        with mock.patch.object(ps, "_estimate_layout", boom):
            out = ps._estimate_layout_safe({"gpu_skus": ["B300"]})
        self.assertEqual(out, {ps._LAYOUT_ERROR_KEY: "kaboom"})

    @pytest.mark.regression  # minutes-long
    def test_a_wholly_failing_mode_collapses_to_unavailable(self):
        # A mode whose every point fails (a recurrent mixer / vision under CP)
        # comes back as an empty series carrying the reason — and the OTHER
        # modes still report, rather than the whole sweep raising.
        import backend.inference.parallel_sweep as ps
        env = _base_env(_cfg("deepseek-ai__DeepSeek-V3.json"), "deepseek-ai/DeepSeek-V3")
        real = ps._estimate_layout

        def fail_cp(payload):
            cfg = payload["parallel"]
            if getattr(cfg, "cp", 1) and cfg.cp > 1:
                raise ValueError("boom-cp")
            return real(payload)

        # Serial path so the in-process monkeypatch is seen (pool workers spawn).
        with mock.patch.object(ps, "_estimate_layout", fail_cp), \
             mock.patch("backend.measure.pool.pool_enabled", lambda: False):
            r = ps.estimate_parallel_sweep(
                modes=["dp_ep", "cp_ep"], contexts=[1024],
                gpu_skus=["B300"], base_env=env)
        bm = r["by_mode"]
        self.assertEqual(bm["cp_ep"]["series"], [])
        self.assertIn("boom-cp", bm["cp_ep"].get("unavailable", ""))
        self.assertTrue(any(s["points"] for s in bm["dp_ep"]["series"]),
                        "dp_ep must still report when cp_ep failed")


if __name__ == "__main__":
    unittest.main()


class TestOneDecodeCloud(unittest.TestCase):
    """The parallel sweep's decode cloud is every decode chart's data: it
    spans every context of the request and every mode's ladder from one GPU,
    and a point of it answers what the Context × Batch sweep answered for the
    same deployment (`test_a_cloud_point_is_the_context_batch_sweeps_decode`)."""

    LLAMA = "meta-llama/Llama-3.2-1B"

    @classmethod
    def setUpClass(cls):
        cls.env = _base_env(_cfg("meta-llama__Llama-3.2-1B.json"), cls.LLAMA)
        cls.sweep = estimate_parallel_sweep(
            modes=["tp_tp"], contexts=[1024, 16384], gpu_skus=["B300"],
            base_env=cls.env)

    def test_the_cloud_spans_every_context_and_starts_at_one_gpu(self):
        cloud = [p for p in self.sweep["throughput_cloud"] if "refused" not in p]
        self.assertEqual({p["context"] for p in cloud}, {1024, 16384})
        self.assertEqual(min(p["num_gpus"] for p in cloud), 1)
        # Each context its own capacity: the longer context fits fewer
        # requests, so its `max` rung sits at a lower batch.
        ceil = {p["context"]: p["batch"] for p in cloud
                if p["num_gpus"] == 1 and p["batch_key"] == "max"}
        self.assertGreater(ceil[1024], ceil[16384])
        # The chart points name their context too, one per degree each.
        pts = self.sweep["series"][0]["points"]
        self.assertEqual({p["context"] for p in pts}, {1024, 16384})
        self.assertEqual(pts[0]["x"], 1)

    def test_the_one_gpu_rung_is_one_cell_every_mode_reads(self):
        from backend.inference.parallel_sweep import ParallelSweepPlan
        from tests.snapshots import shared_loader
        env = {**_base_env(_cfg("deepseek-ai__DeepSeek-V3.json"),
                           "deepseek-ai/DeepSeek-V3")}
        with mock.patch("backend.inference.parallel_sweep.get_default_loader",
                        shared_loader):
            plan = ParallelSweepPlan.of(modes=list(ALL_MODES), contexts=[1024],
                                        base_env=env)
        ones = [c for c in plan.cells if c.x == 1]
        self.assertEqual(len(ones), 1)
        self.assertEqual(ones[0].modes, tuple(ALL_MODES))
        self.assertEqual(ones[0].parallel, ParallelConfig())


#: (model stem, cards the layout is priced on, layout, context, the card
#: checked). The first case is the one a broken context substitution turns
#: red cheaply (the default set runs it alone); the others reach the two
#: other ways a cloud point is moved off its walk: a card restamped onto
#: another card's walk it answers alike (H100 off H200) at a context the
#: walk was not taken at, and a card whose HBM binds another pipeline stage than the walk
#: card's (MiMo-V2-Flash at pp=4: H200 stage 0, H20 stage 3).
_ORACLE_CASES = [
    ("meta-llama__Llama-3.2-1B", ("B300",), {"tp_attention": 2, "tp_dense_ffn": 2,
                                             "tp_moe_expert": 2}, 16384, "B300"),
    ("meta-llama__Llama-3.2-1B", ("H100-SXM", "H200"),
     {"tp_attention": 2, "tp_dense_ffn": 2, "tp_moe_expert": 2}, 16384, "H100-SXM"),
    ("XiaomiMiMo__MiMo-V2-Flash", ("H200", "H20"), {"pp": 4}, 4096, "H20"),
]


@pytest.mark.parametrize("stem, cards, layout, context, card", _ORACLE_CASES)
def test_a_cloud_point_is_the_context_batch_sweeps_decode(stem, cards, layout,
                                                          context, card):
    """Oracle: the Context × Batch sweep — its own walk at that context, on
    that card, its batch a direct estimate's (`_direct_batches`) — prices
    the same (card, layout, context, batch) the parallel sweep's cloud read
    off another context's walk (and, but for the first case, another card's)
    at a ladder rung. The X=batch form answers what that chart did."""
    from backend.inference import parallel_sweep as ps
    from backend.inference.capacity import sweep_points
    from backend.inference.frontier import cloud_point

    model = stem.replace("__", "/", 1)
    env = {k: v for k, v in _base_env(_cfg(f"{stem}.json"), model).items()
           if k not in ("gpu_sku", "num_gpus", "parallel")}
    parallel = ParallelConfig(**layout)
    swept = ps._estimate_layout({
        **env, "parallel": parallel, "num_gpus": parallel.cluster_size,
        "gpu_skus": list(cards), "contexts": [1024, context],
        "decode_ladder": ps.SCALING_DECODE_LADDER})
    (entry,) = [e for e in swept[card] if e.get("context") == context]
    (rung,) = [p for p in entry["ladder"] if p["batch_key"] == "b16"]
    got = cloud_point(rung)
    plan, walked = sweep_points(
        seq_lens=[context], gpu_sku=card, parallel=parallel,
        num_gpus=parallel.cluster_size,
        batch_grid=[{"key": "b16", "prefill_batch_size": 1,
                     "decode_batch_size": 16}], **env)
    (want,) = plan.throughput_cloud([[pt["sol"] for pt in seq] for seq in walked])
    assert got["batch"] == want["batch"] == 16
    assert got["tok_s_per_gpu"] == pytest.approx(want["tok_s_per_gpu"], rel=1e-9)
    assert got["tpot_s"] == pytest.approx(want["tpot_s"], rel=1e-9)


def test_a_context_the_layout_refuses_is_its_own_absence():
    """One context that cannot be priced (a refusal at that length) is that
    context's absent point, with the reason; the layout's other contexts
    still price, and the chart point there says why."""
    from backend.inference import capacity as cap
    from backend.inference.parallel_sweep import ParallelSweepPlan, run_layout_cell
    from tests.snapshots import shared_loader

    real = cap.ContextAnchors.at

    def refuse_long(self, pw, *, length, prefix, schedule):
        if length == 4096:
            raise ValueError("this deployment refuses 4096 tokens")
        return real(self, pw, length=length, prefix=prefix, schedule=schedule)

    env = _base_env(_cfg("meta-llama__Llama-3.2-1B.json"), "meta-llama/Llama-3.2-1B")
    with mock.patch("backend.inference.parallel_sweep.get_default_loader",
                    shared_loader):
        plan = ParallelSweepPlan.of(modes=["tp_tp"], contexts=[1024, 4096],
                                    gpu_skus=["B300"], base_env=env)
    plan = dataclasses.replace(plan, cells=plan.cells[:1])
    with mock.patch.object(cap.ContextAnchors, "at", refuse_long):
        results = [run_layout_cell(c) for c in plan.cells]
    out = plan.assemble(results)
    by_ctx = {p["context"]: p for p in out["throughput_cloud"] if "refused" in p}
    assert set(by_ctx) == {4096}
    assert by_ctx[4096]["refused"] == "layout"
    assert "refuses 4096" in by_ctx[4096]["reason"]
    assert any(p["context"] == 1024 and "tok_s_per_gpu" in p
               for p in out["throughput_cloud"])
    points = {p["context"]: p for p in out["series"][0]["points"]}
    assert points[1024]["feasible"]
    assert "refuses 4096" in points[4096]["error"]


@pytest.mark.regression  # a minute: one sweep layout and four direct estimates
def test_a_point_the_context_walk_does_not_dispatch_as_is_its_own_walk():
    """Oracle: sglang binds Qwen3.8-Flash-Next's `hc_combine_norm` fusion on
    B200 only at decode batch 1 of a plain step, which the context's walk
    (batch a law) records as a decision it took otherwise
    (`WalkDomain`). The sweep's point and ladder rung there are priced off
    a walk with the batch pinned (`ContextAnchor.read`), so each is a
    direct estimate at that batch — the decode row list (op and dtype, in
    order) and its step time — on both sides of the decision. GB200, asked
    after B200 in the same process, reads B200's anchor walk off the kept
    walks (`capacity._kept_overlay`) as the anchor it is (`Point.anchor`)."""
    from backend.inference import parallel_sweep as ps
    from backend.inference.capacity import estimate_capacity

    model = "Qwen/Qwen3.8-Flash-Next"
    env = {k: v for k, v in _base_env(
        _cfg("Qwen__Qwen3.8-Flash-Next.json"), model).items()
        if k not in ("gpu_sku", "num_gpus", "parallel")}
    env["framework"] = "sglang"
    parallel = ParallelConfig(tp_attention=8, tp_dense_ffn=8, ep_moe=8)

    def decode_rows(result):
        return [(r.get("op"), r.get("act_dtype"))
                for r in result["per_op_timing_decode"]]

    for card, contexts in (("B200", [1024, 4096]), ("GB200", [1024])):
        swept = ps._estimate_layout({
            **env, "parallel": parallel, "num_gpus": parallel.cluster_size,
            "gpu_skus": [card], "contexts": contexts,
            "decode_ladder": [1, 8], "decode_batch_size": 1})
        for entry in swept[card]:
            assert "sol" in entry, (card, entry)
            direct = {b: estimate_capacity(
                gpu_sku=card, avg_input_tokens=entry["context"],
                parallel=parallel, decode_batch_size=b, **env) for b in (1, 8)}
            assert decode_rows(direct[1]) != decode_rows(direct[8])
            assert decode_rows(entry["sol"]) == decode_rows(direct[1])
            rungs = {r["batch_key"]: r["phases"]["decode"]["t_sol_s"]
                     for r in entry["ladder"]}
            for b in (1, 8):
                assert rungs[f"b{b}"] == pytest.approx(
                    direct[b]["phases"]["decode"]["t_sol_s"], rel=1e-9)
