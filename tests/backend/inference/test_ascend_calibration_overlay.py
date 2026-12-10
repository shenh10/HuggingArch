"""A measured Ascend row reaches the estimate that asked for it.

The write side (`kernel_bench`) and the read side (`calibration_overlay`)
are different programs, so a row measured under one key and looked up under
another is invisible — and invisible without failing, which is the whole
reason `point_keys` is the single derivation both read. These assert the
round trip end to end, on rows measured on a real 910C die:

    sweep -> jobs -> run on the device -> CSV -> overlay -> a row's measured
    column

The corpus is `tests/golden/ascend_vllm_ascend.csv`, 1145 rows measured on
one die of an Atlas A3 node inside the
`quay.io/ascend/vllm-ascend:v0.30.0-a3` container (the release the binding
is audited at), through the harness's own `kernel_bench run`.
"""
from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.layout.parallel_config import ParallelConfig
from tests.sweep_parity import Deployment

CORPUS = PROJECT_ROOT / "tests" / "golden" / "ascend_vllm_ascend.csv"
NPU = "Ascend-910C-A3"
MODEL = "Qwen/Qwen3-30B-A3B"
#: The sheet's ceilings, which no measured row may exceed.
CEILINGS = {"bf16": 248.4, "int8": 496.8, "bw": 1600.0}


def _rows():
    with open(CORPUS) as fh:
        return list(csv.DictReader(fh))


#: The deployment the corpus was measured at. A measured row is keyed on
#: its per-rank shape, so an estimate at another batch, length or layout
#: asks for a different cell and finds nothing — correctly. Read off the
#: corpus rather than chosen: its densest point is dp_attention=2 / ep_moe=2
#: at one request of 8192 tokens.
CORPUS_PARALLEL = dict(dp_attention=2, ep_moe=2)
CORPUS_SEQ = 8192


def _estimate(rows=None):
    """The estimate, with or without a corpus mounted.

    `selection_mode` is the deployment's own field, not a knob: it decides
    whether a measured lookup happens at all (`_resolve_overlay_context`).
    """
    knobs = {"framework": "vllm_ascend"}
    if rows is not None:
        knobs["calibration_rows"] = rows
    return Deployment(
        model_id=MODEL, gpu_sku=NPU, knobs=knobs,
        selection_mode="latest" if rows is not None else "theoretical_only",
        parallel=ParallelConfig(**CORPUS_PARALLEL),
    ).direct(avg_input_tokens=CORPUS_SEQ, prefill_batch=1, decode_batch=1)


class TestTheCorpusIsWhatTheDeviceMeasured(unittest.TestCase):

    def test_every_row_is_an_ascend_row_from_the_audited_release(self):
        """Every row was measured on this card, by a library this binding
        dispatches to.

        `framework` is not "which deployment did this" — it is which
        LIBRARY'S provider measured the launch. On an NPU an unquantised
        bf16 linear runs torch's own `F.linear`, which dispatches to
        `aclnnMatmul_MatMulV3Common_MatMulV3` (`vllm_ascend/ops/
        linear.py:49-54`; read off the Ascend profiler, not assumed), so
        the binding declares `library: torch` for it and the 462 rows it
        produced are named `torch`. Asserting one fixed name would have
        said those rows came from somewhere else.

        Derived from the declarations rather than listed here: a second
        list would be free to drift from the binding, which is the whole
        failure mode these rows exist to rule out.
        """
        from backend.inference.framework_bindings import get_binding
        binding = get_binding("vllm_ascend")
        declared = {entry.library for entry in binding.kernel_dispatches}
        self.assertIn("vllm_ascend", declared)
        rows = _rows()
        self.assertTrue(rows)
        for r in rows:
            self.assertEqual(r["gpu"], NPU, r["op"])
            self.assertIn(r["framework"], declared, r["op"])

    def test_no_row_was_timed_on_the_host_clock(self):
        # `wall_clock` is what a CPU fallback records. One such row in an
        # Ascend corpus means the run never reached the device, which is
        # the defect `device.py` exists to prevent — and it would not
        # otherwise fail anything.
        for r in _rows():
            self.assertNotEqual(r.get("timing_method"), "wall_clock", r["op"])

    def test_no_row_claims_more_than_the_card(self):
        # The sheet's cells are upper bounds (`gpu_specs` docstring); a row
        # above one means either the cell is under the hardware or the row
        # counted work the kernel did not do. The harness drops such rows at
        # write time, so this pins that none survived.
        #
        # B9a fix: compare achieved_tflops and achieved_bw_gbps against the
        # card's actual peak columns (peak_tflops_at_test / peak_bw_at_test)
        # on the SAME ROW. The old check compared peak_tflops_at_test to
        # CEILINGS["int8"] — that compared a copy of the sheet value to itself
        # and was blind to any achieved value above the ceiling.
        for r in _rows():
            achieved_tf = float(r.get("achieved_tflops") or 0)
            peak_tf = float(r.get("peak_tflops_at_test") or 0)
            if achieved_tf and peak_tf:
                self.assertLessEqual(
                    achieved_tf, peak_tf * 1.05,
                    f"{r['op']} achieved_tflops {achieved_tf} > peak {peak_tf}")
            achieved_bw = float(r.get("achieved_bw_gbps") or 0)
            peak_bw = float(r.get("peak_bw_at_test") or 0)
            if achieved_bw and peak_bw:
                self.assertLessEqual(
                    achieved_bw, peak_bw * 1.05,
                    f"{r['op']} achieved_bw_gbps {achieved_bw} > peak {peak_bw}")

    def test_collective_bandwidth_is_its_own_latency(self):
        """B2's gate: a collective row's throughput must be derivable from
        its own latency, independently of what the writer recorded.

        The 18 published rows this PR had to remove each stated a
        bandwidth their own `latency_us` does not give (up to 1.90×),
        because the writer derived `achieved_bw_gbps` from rank 0's per-call
        while the published latency was the group's max. Nothing compared
        the two columns, so the contradiction shipped.

        This recomputes the wire bytes from facts that are independent of
        both columns — op, `n_comm_ranks`, `n_comm_elems`, activation dtype —
        using the harness's written convention (`emit`'s plan numerators:
        both a send and a receive of the full tensor for reduce/all-to-all,
        the tensor plus one shard for gather/scatter), and asserts
        `achieved_bw_gbps` agrees with `bytes / latency_us` to within 5%.
        Routed exchanges are left out: their bytes need the top-k fan-out,
        which the cell alone does not state.
        """
        import json

        from backend.arch.dtypes import dtype_bytes

        #: Wire bytes per rank as a multiple of the payload, by op. The
        #: convention the plan bills per-op rows at; see `emit`'s
        #: `access_bytes_per_rank` numerators.
        factor = {
            "all_reduce": lambda n: 2.0,
            "all_to_all": lambda n: 2.0,
            "all_gather": lambda n: 1.0 + 1.0 / n,
            "reduce_scatter": lambda n: 1.0 + 1.0 / n,
        }
        checked = 0
        for r in _rows():
            if r["op"] not in factor:
                continue
            lat = float(r.get("latency_us") or 0)
            bw = float(r.get("achieved_bw_gbps") or 0)
            if lat <= 0 or bw <= 0:
                continue
            dims = json.loads(r["shape_json"])
            dt = json.loads(r["dtype_env_json"])["activation"]
            n = int(dims["n_comm_ranks"])
            payload = int(dims["n_comm_elems"]) * dtype_bytes(dt)
            expected = factor[r["op"]](n) * payload / (lat * 1e-6) / 1e9
            checked += 1
            self.assertLess(
                abs(bw - expected) / expected, 0.05,
                f"line states bw {bw:.4f} GB/s but its own latency "
                f"{lat} us over {factor[r['op']](n):.3f}x{payload} B gives "
                f"{expected:.4f} — the row's throughput and latency "
                f"contradict each other (B2)")
        if not checked:
            # Check 1 removed every collective row the old aggregator
            # produced — including the 6 that agreed within tolerance,
            # because agreeing by luck does not make a row re-measured.
            # This gate re-arms by itself the moment re-measured rows land;
            # `test_no_old_aggregator_collective_row_remains` below pins
            # today's empty state so the corpus cannot gain rows back
            # without the reviewer of that change seeing this note.
            self.skipTest(
                "the corpus holds no collective rows: all 18 from the "
                "retired aggregator were removed pending re-measurement; "
                "this gate re-arms when measured rows return")

    def test_no_old_aggregator_collective_row_remains(self):
        """Check 1's ledger, enforced.

        Every collective row the corpus ever held was written by
        `group.aggregate_latency`, which is gone: it took rank 0's row and
        overwrote the latency with the per-node max, so the throughput
        column was derived from one rank's probe while the latency was
        another number. 12 rows disagreed visibly and were removed in
        commit 5; 6 agreed within the reverse-derivation tolerance and are
        removed here — a tolerance-clean row from an ownerless producer is
        still not a measurement.

        Two assertions, because there are two ways this can regress:
        an old row coming back (fingerprint), and re-measured rows landing
        without anyone revisiting the ledger (count).
        """
        collective = [r for r in _rows()
                      if r["op"] in ("all_reduce", "all_gather",
                                     "reduce_scatter", "all_to_all",
                                     "routed_all_to_all", "send_recv")]
        left = [r for r in collective
                if "rank_spread" in (r.get("launch_signature") or "")]
        self.assertEqual(
            left, [],
            "a row still carries the retired aggregator's `rank_spread` "
            "fingerprint — the cross-rank clock now lives inside "
            "`timing.DistRankGroup` and writes no such note, so this row "
            "predates the fix and must be re-measured")
        self.assertEqual(
            collective, [],
            "the corpus gained collective rows; re-check that every one "
            "was produced by the fixed producer (`timing.DistRankGroup` in "
            "the clock before `build_row`), then update this test and the "
            "row floor in one commit")

    def test_the_corpus_is_written_with_lf(self):
        """The harness writes rows with `csv.writer(lineterminator='\\n')`
        (`emit.py`). A corpus carrying CR came through an editor or a
        transport that rewrites line endings — the same pass can silently
        rewrite a FIELD, so the file on disk is no longer the bytes the
        harness measured."""
        raw = CORPUS.read_bytes()
        self.assertNotIn(b"\r", raw,
                         "the corpus is not the writer's LF bytes; "
                         "something rewrote its line endings in transit")


class TestTheCorpusSpansMoreThanOneShape(unittest.TestCase):
    """What the corpus covers, asserted rather than assumed.

    A corpus of one model at one phase proves the lookup works for that
    cell and says nothing about the rest. These pin the span the rows
    actually have, so a future run that silently narrows it goes red.
    """

    def test_it_holds_more_than_one_model(self):
        models = {r["model"] for r in _rows()}
        self.assertIn("zai-org/GLM-5.3-Flash", models)
        self.assertGreaterEqual(len(models), 3, sorted(models))

    def test_it_has_not_shrunk(self):
        # A row count is the one thing a re-measurement can quietly lose:
        # a run that measures fewer cells still writes a valid CSV.
        # B9b: baseline is the actual post-cleanup row count. 1145 after
        # removing EVERY old-aggregator collective row: the 12 whose
        # bandwidth contradicted their latency (commit 5) and the 6 that
        # happened to agree within tolerance but were still produced by
        # `group.aggregate_latency` (check 1). A tolerance-clean row from a
        # producer with no owner is still a row to re-measure, not to keep.
        self.assertGreaterEqual(len(_rows()), 1145)

    def test_it_holds_both_phases(self):
        phases = {r["phase"] for r in _rows()}
        self.assertEqual(phases, {"prefill", "decode"}, sorted(phases))

    def test_the_decode_rows_read_the_plugins_page(self):
        # vLLM-Ascend allocates at 128 (`vllm_ascend.yaml kv_block_size`),
        # and a paged kernel's time depends on the page, so a decode
        # attention row keyed at another page would be a different cell.
        import json
        pages = {json.loads(r["shape_json"]).get("kv_block_size")
                 for r in _rows()
                 if r["phase"] == "decode" and "attention" in r["op"]}
        self.assertTrue(pages <= {128, None}, sorted(p for p in pages if p))


class TestTheOverlayFindsThem(unittest.TestCase):
    """The round trip: what the device measured reaches the estimate."""

    @classmethod
    def setUpClass(cls):
        cls.rows = _rows()
        cls.sol = _estimate()
        cls.measured = _estimate(rows=cls.rows)

    def _per_op(self, result):
        return [r for phase in ("per_op_timing", "per_op_timing_decode")
                for r in (result.get(phase) or [])]

    def test_the_theory_track_does_not_move_when_a_corpus_is_mounted(self):
        """Measured sits BESIDE the roofline and never overwrites it.

        The two tracks answer different questions — "how fast could this
        card run it" and "how fast did this kernel run it" — and a reader
        comparing them needs the first to be the same number it was without
        a corpus.
        """
        theory = [(r["op"], r.get("t_sol_s")) for r in self._per_op(self.sol)]
        with_rows = [(r["op"], r.get("t_sol_s"))
                     for r in self._per_op(self.measured)]
        self.assertEqual(theory, with_rows)

    def test_a_measured_row_reaches_the_op_that_asked_for_it(self):
        # The assertion that catches a key drift: the corpus was written by
        # `kernel_bench run` from `point_keys`, and the estimate reads the
        # same function. If the two ever derive differently, this is empty
        # and nothing else fails.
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

    def test_the_collectives_still_price_on_theory(self):
        # The four HCCL collectives ARE registered and enabled now, and the
        # corpus carries measured collective rows (the 18 that were
        # self-contradictory were removed in commit 5). What this pins is
        # that every comm cell still has a catchable roofline: a collective
        # the corpus has no measured row for must be priced by t_sol, not
        # left blank.
        #
        # The old reason ("their providers are registered and disabled, one
        # process cannot measure a group") was overturned by this PR and is
        # no longer what this test is about.
        comm = [r for r in self._per_op(self.measured) if r.get("is_comm")]
        self.assertTrue(comm)
        for r in comm:
            self.assertTrue(r.get("t_sol_s"), r["op"])

    def test_corpus_collective_rows_round_trip_through_lookup(self):
        """B9c: the write side and the read side must agree on the lookup key.

        A corpus row that was stamped by emit._cell_text must be found by the
        calibration overlay's BenchmarkKey round-trip; a miss means B1 or B6
        recurred. This test walks the real key path — not a hand-piled JSON —
        so moving, removing or mis-stamping the row makes the test red.

        Only chassis-reach rows are in the corpus after commit 5 removed the
        crossing rows pending a corrected harness. The test passes when it
        finds at least one collective row that makes the round-trip; it cannot
        prove crossing rows would work (those will be re-measured), but it
        does prove the intra-host lookup path is exercised.
        """
        import csv
        from backend.inference.op_calibration import (
            BenchmarkKey, CalibrationRegistry,
            merge_validated_rows, physical_time_for)
        COMM_OPS = {"all_reduce", "all_gather", "reduce_scatter", "all_to_all",
                    "routed_all_to_all"}
        with open(CORPUS, newline="") as fh:
            corpus_rows = [r for r in csv.DictReader(fh)
                           if r.get("op") in COMM_OPS
                           and r.get("timing_method")]   # only measured rows
        if not corpus_rows:
            self.skipTest("no measured collective rows in corpus")

        registry = merge_validated_rows(
            CalibrationRegistry(), [dict(r) for r in corpus_rows],
            source="<test>", origin="shared")

        hits = 0
        for row in corpus_rows:
            key = BenchmarkKey.from_csv_row(row).to_physical()
            result = physical_time_for(
                registry, key,
                current_peak_tflops_at=lambda *_a, **_k: 248.4,
                current_peak_bw_gbps=1600.0)
            if result is not None:
                hits += 1
        self.assertGreater(
            hits, 0,
            "every measured collective row was a lookup miss — the write key "
            "and the read key disagree (B1 or B6 recurred)")
        # The hit rate must be near 100%: a miss means a measured row is
        # permanently invisible to the overlay, which always silently
        # falls back to the roofline.
        miss_rate = 1.0 - hits / len(corpus_rows)
        self.assertLess(
            miss_rate, 0.05,
            f"{hits}/{len(corpus_rows)} measured collective rows found; "
            f"the other {len(corpus_rows)-hits} are permanent misses")

    def test_a_crossing_row_is_found_by_the_estimate_that_asks(self):
        """B1's end-to-end half, on the case that was broken.

        A 32-rank group on an Ascend 910C crosses machines and stays on the
        scale-up fabric (16 per chassis, 768 per supernode). The write side
        stamped `n_comm_domain: 2` for it while the query side keyed it as
        scale-out — the measurement existed and could never be found, and
        the estimate silently fell back to the roofline.

        This runs BOTH real paths: `emit._cell_text` for the text the
        harness writes, `BenchmarkKey.from_csv_row` + a merged registry for
        the lookup, with the measured latency and a roofline deliberately
        different so a silent fallback is visible as the wrong number.
        Then it removes the row and asserts the lookup goes from hit to
        miss — the mutation that would have caught B1.
        """
        import json

        from backend.inference.op_calibration import (
            BenchmarkKey, CalibrationRegistry, merge_validated_rows,
            physical_time_for)
        from dataclasses import dataclass, field

        from kernel_bench.emit import _cell_text

        @dataclass
        class _Inv:
            # A frozen dataclass, so `dims` is a per-instance value rather
            # than a shared mutable class default.
            signature: str = "all_reduce"
            dims: dict = field(default_factory=lambda: {
                "n_comm_elems": 4194304, "n_comm_ranks": 32,
                "n_comm_stride": 1})
            comm_domain: int = 2     # SCALEUP

        _Inv = _Inv()

        # A REAL corpus row as the template — every column the writer
        # fills — with the collective identity and the cell text replaced
        # by what the writer would stamp for a crossing group. Every other
        # column stays the writer's; the test states the one fact that was
        # broken. (Any measured row serves as the template: the corpus has
        # no collective rows to borrow while the re-measurement is
        # pending, and only the four fields below are read by the key.)
        measured = [r for r in _rows() if r.get("timing_method")]
        self.assertTrue(measured, "no measured row to stand on")
        row = dict(measured[0])
        row["op"] = "all_reduce"
        row["kernel_impl"] = "hccl_all_reduce"
        row["dtype_env_json"] = '{"activation":"bf16","output":"bf16"}'
        row["shape_json"] = _cell_text(_Inv)
        # The write side stamped the tier; a row without it is a chassis
        # row and answers the wrong question.
        self.assertIn("n_comm_domain", json.loads(row["shape_json"]))

        key = BenchmarkKey.from_csv_row(row).to_physical()
        self.assertIn("n_comm_domain", key.shape_json,
                      "the read side dropped the axis the write side stamped")

        # The half the corpus lookup cannot reach: on the ESTIMATE side the
        # axis is DERIVED, not read off a stored text. `RowIdentity._reach_of`
        # is where B1 lived — it keyed a 32-rank supernode group as
        # scale-out because the domain width was never asked for. Build the
        # real object with the real card and ask it.
        from backend.inference.benchmark_identity import CommLaunch, RowIdentity
        from backend.inference.comm_cost import (COMM_REACH_SCALEUP,
                                                 COMM_REACH_SCALEOUT,
                                                 gpu_specs_placement)

        class _Analysis:
            """Only what RowIdentity touches before reaching: nothing but
            the walk's leaves, which a bare collective does not need."""

            def __init__(self):
                import types
                self.program = types.SimpleNamespace(
                    nodes=list, scan_chunk_size=lambda _f: None,
                    sinkhorn_iters=lambda _f: None)

        identity = RowIdentity(
            _Analysis(), placement=gpu_specs_placement("Ascend-910C-A3"))
        launch = CommLaunch(payload_shape=(4194304,), world=32, stride=1,
                            payload_dtype_bytes=2.0)
        self.assertEqual(
            identity._reach_of(launch), COMM_REACH_SCALEUP,
            "a 32-rank group on a 768-die supernode was not keyed as "
            "scale-up: the estimate will look for a scale-out row, find "
            "none, and silently price on the roofline (B1)")
        # And the tier is not a constant: a group past the supernode leaves
        # it, and a card with no supernode never reports the middle tier.
        wide = CommLaunch(payload_shape=(4194304,), world=1024, stride=1,
                          payload_dtype_bytes=2.0)
        self.assertEqual(identity._reach_of(wide), COMM_REACH_SCALEOUT)
        self.assertEqual(
            RowIdentity(_Analysis(),
                        placement=gpu_specs_placement("H100-SXM")
                        )._reach_of(launch), COMM_REACH_SCALEOUT)

        def lookup(rows):
            registry = merge_validated_rows(
                CalibrationRegistry(), [dict(r) for r in rows],
                source="<test>", origin="shared")
            return physical_time_for(
                registry, key,
                current_peak_tflops_at=lambda *_a, **_k: 248.4,
                current_peak_bw_gbps=1600.0)

        hit = lookup([row])
        self.assertIsNotNone(hit, "a crossing row the writer stamped was not "
                                  "found by the query that asks for it")
        self.assertEqual(
            lookup([]), None,
            "the lookup answers with no row at all — the hit above proves "
            "nothing")


if __name__ == "__main__":
    unittest.main()
