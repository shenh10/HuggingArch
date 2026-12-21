"""A job is one rank's launch, so under pipeline parallelism it is a stage's.

`plan` used to walk the whole model whatever the deployment was, so at pp>1
its rows were byte-identical to pp=1 and every job claimed the model's own
layer count. No rank runs that: DeepSeek-V3's 61 layers at pp=4 are held
15/15/16/15, and a per-layer kernel was billed 58 times per rank per step
where the busiest rank runs 16. It was silent rather than a lookup miss,
because the parallel signature does carry `pp`, so those rows got their own
key and were found — with a count no rank has, off by a factor that grows
with pp.

The fix asks the walk for the rank: `analyze(stage=s)` already projects one
stage (`layout.stages.StageView.rows`), so every stage is walked and the
jobs are folded back into one per launch. What this file pins:

  * a stage's count is the layers IT holds, and the stages' counts sum to
    the whole model's (`stage_layer_ranges`, uneven splits included);
  * the measurement is unchanged by the split — same keys, same per-launch
    numerators — which is why one job stands for every stage;
  * `launches x the job's per-launch FLOPs` is the FLOPs of the row of the
    rank the job names;
  * pp=1 walks once and folds nothing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tests.snapshots import resolve_snapshot

from backend.arch.layout.parallel_config import stage_layer_ranges
from backend.inference.benchmark_identity import RowIdentity
from backend.inference.framework_bindings import DEFAULT_FRAMEWORK, get_binding
from backend.inference.parallel_config import ParallelConfig
from backend.inference.pipeline import analyze
from kernel_bench.plan import (
    _one_job_per_launch,
    build_jobs,
)

#: Walks two snapshots at four pipeline degrees — a per-model test, which
#: this repository does not run on every push (CLAUDE.md §5). Run it with
#: `-m regression` when changing the plan or the stage placement.
pytestmark = pytest.mark.regression

#: 28 layers, so `stage_layer_ranges(28, 8)` is the uneven 3/3/3/4/4/4/4/3
#: the dim registry documents — the heaviest stage is 4 and the first and
#: last stages (which also carry the embedding and the head) are 3.
SMALL = "meta-llama__Llama-3.2-3B"
MODEL_ID = "meta-llama/Llama-3.2-3B"
SMALL_LAYERS = 28

SEQ = 2048
BATCH = 8


def _resolved(name=SMALL):
    return resolve_snapshot(name)


def _jobs(resolved, *, pp: int, phase: str = "decode"):
    jobs, _dropped = build_jobs(avg_output_tokens=0,
        model_id=MODEL_ID, batch_size=BATCH, seq_len=SEQ, phase=phase,
        parallel=(ParallelConfig.from_dict({"pp": pp}) if pp > 1
                  else ParallelConfig()),
        resolved=resolved)
    return jobs


def _rows(resolved, *, pp: int, stage, phase: str = "decode", knobs=None):
    """One stage's per-op rows, walked the way the plan walks them."""
    deployment = dict(knobs or {})
    if pp > 1:
        deployment["pp"] = pp
    result = analyze(
        resolved,
        parallel=(ParallelConfig.from_dict(deployment) if deployment
                  else ParallelConfig()),
        framework_binding=get_binding(DEFAULT_FRAMEWORK),
        batch_size=BATCH,
        avg_input_tokens=SEQ, avg_output_tokens=0,
        phase=phase,
        stage=stage, include_aux_timing=True, breakdown=False, gpu=None)
    return result


def _held_runs(results):
    """`{aggregation id: max over stages of the runs that stage holds}`,
    read off what each row's node declares: the iterations it runs at
    (`Program.occurrence_layers` — a launch across a layer seam runs at
    every layer but the first of its stack, a node a launch took some runs
    of at the rest) and the stage each of those runs is placed on
    (`Rule.stage_of`). Not the rows' own counts: the plan folds those, so
    reading them back would ask the fold about itself.

    `results` is `{stage: analyze result}` for one deployment, the stage
    None for the whole model."""
    from backend.arch.eval.launch import FusedNode

    held = {}
    for stage, result in results.items():
        program = result.program
        stage_of = result.analysis.rule.stage_of(result.analysis)
        for row in result.per_op_timing:
            uid = int(row["uid"])
            node = program.by_uid(uid)
            # A launch is placed where the origin it runs with is.
            placed = node.home if isinstance(node, FusedNode) else uid
            runs = sum(1 for it in program.occurrence_layers(uid)
                       if stage is None
                       or stage_of(program, placed, it) == stage)
            key = row["aggregation_id"]
            held[key] = max(held.get(key, 0), runs)
    return held


def _stages(resolved, pp, **kwargs):
    """`{stage: analyze result}` for every stage of `pp` (None at pp=1)."""
    return ({None: _rows(resolved, pp=1, stage=None, **kwargs)} if pp == 1
            else {s: _rows(resolved, pp=pp, stage=s, **kwargs)
                  for s in range(pp)})


def _by_key(jobs):
    """Jobs by the measurement key plus the kernel parameters, which is what
    one lake row is (the paged-KV fan-out writes one job per block size)."""
    out = {}
    for job in jobs:
        key = (job["signature"], job["node_spec_id"],
               tuple(sorted(job["dims"].items())),
               tuple(sorted(job["dtype_env"].items())),
               tuple(sorted((k, str(v)) for k, v
                            in job["kernel_params"].items())))
        assert key not in out, f"two jobs under one lake row: {key}"
        out[key] = job
    return out


class TestAStageBillsItsOwnLayers(unittest.TestCase):
    """The count a job publishes is the layers one rank holds."""

    @classmethod
    def setUpClass(cls):
        cls.resolved = _resolved()
        cls.at = {pp: _by_key(_jobs(cls.resolved, pp=pp)) for pp in (1, 4, 8)}
        cls.walked = {pp: _stages(cls.resolved, pp) for pp in (1, 4, 8)}

    def test_a_per_layer_kernel_counts_the_heaviest_stage(self):
        # The count a job publishes is the runs of its launch the busiest
        # stage holds. For a kernel of every layer that is the stage's share
        # of the 28; a launch across a layer seam runs at every layer but
        # the first of its stack, and a pipeline cut is no seam, so its runs
        # are what each kernel declares (`_held_runs`), not one number for
        # every per-layer kernel.
        for pp, expected in ((1, SMALL_LAYERS), (4, 7), (8, 4)):
            held = max(len(r) for r in stage_layer_ranges(SMALL_LAYERS, pp))
            self.assertEqual(
                expected, held,
                f"pp={pp}: the partition itself changed; the expectation "
                f"below is written against `stage_layer_ranges`")
            runs = _held_runs(self.walked[pp])
            per_layer = {key: job for key, job in self.at[pp].items()
                         if job["count_per_step"] > 1}
            self.assertTrue(per_layer, f"pp={pp}: no per-layer job at all")
            # Most per-layer kernels still run at every layer a stage holds.
            self.assertTrue(any(job["count_per_step"] == held
                                for job in per_layer.values()))
            # A second route, through no node's declaration: the partition
            # alone. A kernel of every layer runs at each layer the busiest
            # stage holds, and a launch across a seam at each but the
            # stage's first (the stack's first layer, or the one a cut
            # opens bare) — `held` or `held - 1`, nothing else.
            for key, job in per_layer.items():
                self.assertIn(
                    job["count_per_step"], (held, held - 1),
                    f"pp={pp}: {key[0]} [{key[1]}] bills "
                    f"{job['count_per_step']}; a per-layer kernel of a "
                    f"{held}-layer stage runs {held} or {held - 1} times")
            for key, job in per_layer.items():
                self.assertEqual(
                    runs[key[1]], job["count_per_step"],
                    f"pp={pp}: {key[0]} [{key[1]}] bills "
                    f"{job['count_per_step']} launches per rank per step, "
                    f"but its busiest stage runs it {runs[key[1]]} times")

    def test_the_split_adds_the_hop_and_moves_nothing_else(self):
        # Splitting the layers across ranks does not change what any kernel
        # is measured at: same keys, same per-launch numerators. That is why
        # ONE job can stand for every stage — a measurement key names no
        # stage. The one thing a pipeline ADDS is its own hop, which has no
        # pp=1 counterpart because there is no cut to send across.
        #
        # And the runs a cut leaves to a layer's own nodes. A pipeline cut
        # is a hop, not a layer seam (`fusion.Seams`): the residual add of
        # the last layer before it runs where it was made and the norm after
        # it opens its stage bare, so the add a launch across the seam takes
        # whole at pp=1 keeps a run of its own at the cut. Such a measurement
        # is no new kernel: its node is one a launch took some runs of
        # (`Rewrite.partly`). Anything else the split adds is the defect this
        # test exists for.
        base = self.at[1]
        for pp in (4, 8):
            added = {key: self.at[pp][key] for key in set(self.at[pp]) - set(base)}
            left_at_a_cut = {
                row["aggregation_id"]
                for result in self.walked[pp].values()
                for row in result.per_op_timing
                if result.rewrite.partly(int(row["uid"]))}
            self.assertEqual(
                [], sorted(key[0] for key in added
                           if key[0] != "send_recv"
                           and key[1] not in left_at_a_cut),
                f"pp={pp}: the split added a measurement that is neither a "
                f"hop nor a run a cut left to a layer's own node")
            self.assertEqual(
                [], sorted(set(base) - set(self.at[pp])),
                f"pp={pp}: the split dropped a measurement")
            for key, job in added.items():
                if key[0] != "send_recv":
                    continue
                # One hop per rank per step, whatever the stage count: a
                # rank sends once across its own exit cut. Its world is the
                # pipeline group the cut spans.
                self.assertEqual(
                    1, job["count_per_step"],
                    f"pp={pp}: {key[1]} sends {job['count_per_step']} times "
                    f"per rank per step")
                self.assertEqual(pp, job["dims"]["n_comm_ranks"],
                                 f"pp={pp}: the hop's world is not the "
                                 f"pipeline group")
            for key, job in self.at[pp].items():
                if key in added:
                    continue
                for field in ("flops_per_rank", "access_bytes_per_rank",
                              "shape_in", "shape_out", "shape_weight",
                              "dims", "dtype_env"):
                    want, got = base[key][field], job[field]
                    if isinstance(want, float) and isinstance(got, float):
                        # FLOPs are rounded once, after scaling by the count
                        # (`phases.compute_per_op_timing`), so a per-launch
                        # numerator read off a 4-layer stage and off the
                        # whole 28 differ by under half a FLOP.
                        self.assertLessEqual(
                            abs(want - got), 1.0,
                            f"pp={pp}: {key[0]} [{key[1]}] {field} moved "
                            f"{want} -> {got}, more than rounding")
                    else:
                        self.assertEqual(
                            want, got,
                            f"pp={pp}: {key[0]} [{key[1]}] {field} moved")


class TestTheStagesAccountForTheWholeModel(unittest.TestCase):
    """Σ over stages is the whole model, stage by stage and row by row."""

    @classmethod
    def setUpClass(cls):
        cls.resolved = _resolved()

    def _counts(self, pp, stage):
        rows = _rows(self.resolved, pp=pp, stage=stage).per_op_timing
        out = {}
        for row in rows:
            key = row["aggregation_id"]
            self.assertNotIn(key, out, "two rows under one aggregation id")
            out[key] = int(row["count_per_step"])
        return out

    def _member_runs(self, pp, stage):
        """How many times each pre-fusion node runs on `stage`, over every
        row that runs it: its own row, and each launch that took runs of it
        (`fusion_matches`, one run of each member per run of the launch)."""
        result = _rows(self.resolved, pp=pp, stage=stage)
        members = {match["fused_aggregation_id"]:
                   match["matched_aggregation_ids"]
                   for match in result.fusion_matches}
        out = {}
        for row in result.per_op_timing:
            count = int(row["count_per_step"])
            for member in members.get(row["aggregation_id"],
                                      (row["aggregation_id"],)):
                out[member] = out.get(member, 0) + count
        return out

    def test_every_rows_counts_sum_over_the_stages(self):
        # What a split conserves is how often each of the model's kernels'
        # work runs, not how the rows group it: a pipeline cut is no layer
        # seam (`fusion.Seams`), so the add before a cut and the norm after
        # it run as rows of their own at pp>1 where pp=1 runs them inside a
        # launch across the seam. Counted per pre-fusion node, over every
        # row that runs it, Σ over the stages is the whole model — a run
        # lost, or counted on two stages, is the defect this test exists
        # for.
        whole = self._member_runs(1, None)
        for pp in (2, 4, 8):
            per_stage = [self._member_runs(pp, s) for s in range(pp)]
            for path, total in whole.items():
                summed = sum(stage.get(path, 0) for stage in per_stage)
                self.assertEqual(
                    total, summed,
                    f"pp={pp}: {path} runs {total} times per step over the "
                    f"model but {summed} over its stages")

    def test_a_stages_count_is_the_layers_it_holds(self):
        # The rows the whole model runs once per layer — named by what they
        # count, not by this spec's template name.
        whole = self._counts(1, None)
        per_layer = {key for key, n in whole.items() if n == SMALL_LAYERS}
        self.assertTrue(per_layer, "no row runs once per layer")
        for pp in (2, 4, 8):
            held = [len(r) for r in stage_layer_ranges(SMALL_LAYERS, pp)]
            for stage, expected in enumerate(held):
                counts = self._counts(pp, stage)
                for key in per_layer:
                    self.assertEqual(
                        expected, counts[key],
                        f"pp={pp} stage {stage} holds {expected} of "
                        f"{SMALL_LAYERS} layers, but {key} runs "
                        f"{counts[key]} times there")


class TestLaunchesTimesTheJobIsTheRanksRow(unittest.TestCase):
    """`launches x the job's per-launch numerator == the row's` — of the row
    of the rank the job names, which is the point: before this the two sides
    were different ranks and the identity held against neither.

    Every job is checked, and both numerators. This used to skip whichever
    signatures the plan recomputed from the benched dims
    (`_benched_roofline`, a projection with its own account) — that helper is
    gone, so there is nothing left to skip: FLOPs and bytes alike are the
    walk's row over the launches the rank makes of it.
    """

    def test_the_identity_holds_against_the_stage_that_runs_it(self):
        resolved = _resolved()
        pp = 8
        jobs = _jobs(resolved, pp=pp)
        walked = [_rows(resolved, pp=pp, stage=s) for s in range(pp)]
        # Per row, the share of a launch one call is (`RowIdentity.cadence`,
        # what `PointRow.billed` multiplies the launches by).
        rows = [
            (row, float(RowIdentity(result).cadence(row)))
            for result in walked for row in result.per_op_timing]
        checked = 0
        for job in jobs:
            found = [
                (row, events) for row, events in rows
                if row["aggregation_id"] == job["node_spec_id"]
                and int(row["count_per_step"]) == job["count_per_step"]
            ]
            self.assertTrue(
                found,
                f"{job['signature']} [{job['node_spec_id']}] bills "
                f"{job['count_per_step']} launches per rank per step, and no "
                f"stage's row runs it that many times")
            row, cadence = found[0]
            launches = job["count_per_step"] * cadence
            for field in ("flops_per_rank", "access_bytes_per_rank"):
                if job[field] is None:
                    self.assertIsNone(row.get(field),
                                      f"{job['node_spec_id']}: {field}")
                    continue
                self.assertAlmostEqual(
                    float(row[field]),
                    launches * job[field],
                    delta=max(1.0, 1e-9 * float(row[field])),
                    msg=(f"{job['signature']} [{job['node_spec_id']}]: "
                         f"{launches} launches x {job[field]} is not the "
                         f"{row[field]} its rank's row runs ({field})"))
            checked += 1
        self.assertGreater(checked, 0, "no job to check")


class TestTwoTemplatesAreTwoAccounts(unittest.TestCase):
    """The audit's own case, and CLAUDE.md §2.5's: DeepSeek-V3's 61 layers
    are 3 dense-FFN then 58 MoE, and `stage_layer_ranges(61, 4)` deals them
    15/15/16/15. The three dense layers all land on stage 0; the MoE
    template splits 12/15/16/15. A job of each template therefore bills a
    different number, and neither is 61 or 58 — the assignment is not
    flattened into one per-layer count.
    """

    def test_each_template_bills_its_own_busiest_stage(self):
        resolved = _resolved("deepseek-ai__DeepSeek-V3")
        jobs, _dropped = build_jobs(avg_output_tokens=0,
            model_id="deepseek-ai/DeepSeek-V3", batch_size=BATCH,
            seq_len=SEQ, phase="decode", resolved=resolved,
            parallel=ParallelConfig.from_dict(
                {"pp": 4, "tp_attention": 8, "ep_moe": 8}))
        self.assertEqual([15, 15, 16, 15],
                         [len(r) for r in stage_layer_ranges(61, 4)])
        counts = {}
        for job in jobs:
            counts.setdefault(job["count_per_step"], []).append(job)
        # The MoE template (58 layers, busiest stage 16) and the dense one
        # (3 layers, all on stage 0): kernels of every layer bill those.
        # Nothing bills 58 or 61 — the assignment is not flattened.
        for count in (3, 16):
            self.assertTrue(counts[count],
                            f"no job bills {count} launches per step")
        self.assertFalse({58, 61} & set(counts),
                         "a job bills a whole template's or the model's layers")
        # A second route, through no node's declaration: the checkpoint's
        # config (which layers are dense) and the partition alone. A job
        # runs once per step (a model-level op, the dense → MoE junction),
        # or at each layer of one template its busiest stage holds, or — a
        # launch across a seam — at each but that stage's first.
        from tests.snapshots import snapshot_config
        config = snapshot_config("deepseek-ai/DeepSeek-V3")
        n_layers = config["num_hidden_layers"]
        dense = range(config["first_k_dense_replace"])
        templates = (set(dense), set(range(len(dense), n_layers)))
        allowed = {1}
        for layers in templates:
            busiest = max(len(layers & set(r))
                          for r in stage_layer_ranges(n_layers, 4))
            allowed |= {busiest, busiest - 1}
        self.assertEqual({1, 2, 3, 15, 16}, allowed)
        for job in jobs:
            self.assertIn(
                job["count_per_step"], allowed,
                f"{job['signature']} [{job['node_spec_id']}] bills "
                f"{job['count_per_step']} launches per rank per step")
        # A launch across a layer seam runs at every layer of its template
        # but the first (the dense → MoE junction runs once, at layer 3),
        # and a pipeline cut is no seam, so every job bills the runs its
        # kernel declares on its busiest stage (`_held_runs`).
        runs = _held_runs(_stages(resolved, 4, knobs={
            "tp_attention": 8, "ep_moe": 8}))
        for job in jobs:
            if job["signature"] == "send_recv":
                continue    # the pipeline's hop: once per step, per cut
            self.assertEqual(
                runs[job["node_spec_id"]], job["count_per_step"],
                f"{job['signature']} [{job['node_spec_id']}] bills "
                f"{job['count_per_step']} launches per rank per step, but "
                f"its busiest stage runs it {runs[job['node_spec_id']]} times")


class TestCollectivesFoldLikeAnythingElse(unittest.TestCase):
    """A collective is a launch, so the stage fold is its fold too.

    Bare collectives became measurable alongside this change (F6), and they
    need the fold for two different reasons:

      * a collective INSIDE a layer runs once per layer, so at pp>1 a stage
        runs it as often as it holds layers — DeepSeek-V3's per-layer MoE
        all-reduce and its fused attention all-reduce bill 16 at pp=4, not
        58. Without the per-stage walk the new collective jobs would have
        shipped carrying F7 themselves;
      * the pipeline's own hop is one row per cut, and the cuts are the same
        launch — same payload, same world, same cell. pp-1 stage rows fold
        to the one measurement, at the one-per-step a rank actually sends.

    The fold's identity for them is `RowIdentity.of`'s own cell
    (`_collective_identity`: `n_comm_elems` / `n_comm_ranks` /
    `n_comm_stride`), carried whole — not a second reading of it.
    """

    @classmethod
    def setUpClass(cls):
        cls.resolved = _resolved("deepseek-ai__DeepSeek-V3")
        cls.pp = 4
        cls.jobs, _dropped = build_jobs(avg_output_tokens=0,
            model_id="deepseek-ai/DeepSeek-V3", batch_size=BATCH,
            seq_len=SEQ, phase="decode", resolved=cls.resolved,
            parallel=ParallelConfig.from_dict(
                {"pp": cls.pp, "tp_attention": 8, "ep_moe": 8}))

    def test_a_collective_inside_a_layer_counts_by_stage(self):
        # Per template, exactly as a GEMM does: the 58 MoE layers' busiest
        # stage holds 16 of them, the 3 dense-FFN layers all sit on stage 0.
        # A collective is no more flattened across an assignment than a
        # matmul is (CLAUDE.md §2.5).
        self.assertEqual([15, 15, 16, 15],
                         [len(r) for r in stage_layer_ranges(61, self.pp)])
        counts = sorted({job["count_per_step"] for job in self.jobs
                         if job["count_per_step"] > 1
                         and job["signature"] in ("all_reduce",
                                                  "allreduce_fused_rmsnorm")})
        self.assertEqual(
            [3, 16], counts,
            f"per-layer collectives bill {counts} collectives per rank per "
            f"step; the two templates' busiest stages hold 3 and 16 layers "
            f"(and the whole model's 58 and 3 is what no rank runs)")

    def test_every_cut_is_one_hop_measurement(self):
        # Each stage but the last sends across its own exit cut, and every
        # one of those rows is the same launch.
        sent = []
        for stage in range(self.pp):
            rows = [row for row in _rows(self.resolved, pp=self.pp,
                                         stage=stage,
                                         knobs={"tp_attention": 8,
                                                "ep_moe": 8}).per_op_timing
                    if row["op"] == "send_recv"]
            sent.append([(int(row["count_per_step"]), row["comm_world"],
                          tuple(row["comm_payload_shape"])) for row in rows])
        self.assertEqual([], sent[-1], "the last stage has an exit cut")
        for stage, rows in enumerate(sent[:-1]):
            self.assertEqual(
                [(1, self.pp, sent[0][0][2])], rows,
                f"stage {stage} does not send one hop of the cut's payload "
                f"over the pipeline group")
        hops = [job for job in self.jobs if job["signature"] == "send_recv"]
        self.assertEqual(
            1, len(hops),
            f"{self.pp - 1} cuts sending one launch became {len(hops)} "
            f"measurements")
        self.assertEqual(1, hops[0]["count_per_step"])
        self.assertEqual(self.pp, hops[0]["dims"]["n_comm_ranks"])

    def test_the_fold_keys_a_collective_by_the_rows_own_cell(self):
        # The identity the fold folds on IS the measurement key's bytes, so
        # a collective job's `dims` are the cell `RowIdentity` published and
        # nothing else: no shape axes a collective has no business carrying.
        for job in self.jobs:
            if not job["signature"].startswith(("all_", "reduce_", "send_")):
                continue
            self.assertEqual(
                {"n_comm_elems", "n_comm_ranks", "n_comm_stride"},
                set(job["dims"]),
                f"{job['signature']} [{job['node_spec_id']}] is keyed by "
                f"something other than the row's collective cell")


class TestWithoutAPipelineNothingChanges(unittest.TestCase):
    """pp=1 is one rank, walked once, folded not at all — and the whole
    export is pinned so that stays a gate and not a claim.

    `PIN` is what `main` exported for this cell before the per-stage walk
    landed, confirmed by dumping both revisions and diffing (and
    independently by review). It is the complete export, jobs and dropped
    list, in order — so anything that moves a shape, a numerator, a dtype
    env or the dropped set shows up here with the field named.

    It therefore also moves for a legitimate reason: a change to what the
    plan exports a numerator FROM, or to this model's spec, re-pins it.
    Re-pin with `python <this file> --repin` and say in the commit what moved
    and why.

    This re-pin moves only `spec_hash`, on all 13 jobs, from
    `a5db1dd4182df015` to `e3243ce142e6baf5`: the architecture cleanup's
    explicit component `input_kinds` and stream/cache `edge_kind` declarations
    changed the resolved spec's content hash. No shape, count, numerator,
    dtype environment, physical key, dropped entry, or other job field moved.

    Before this re-pin, it was last re-pinned for two fields that
    had been ADDED to a job without it: `numerator` (6dacf3cac, how the access
    arrived at) and `operand_ports` (0c2123579, which port of its plan each
    operand of a fused launch fills). All 13 jobs gained both; no shape,
    numerator, dtype environment, count or dropped entry moved, and the
    pinned values of every field that existed before are unchanged — the pin
    had simply not been told about two new ones, and said so on 11-16 and
    every night since. Before that, the known FLOPs coefficient correction
    moved the FLOPs of the norm and activation jobs and every job's
    `spec_hash`. The hash was not arithmetic: `048690aa0` made the
    stream/cache/state edge kinds explicit, adding `edge_kind` to Llama's
    resolved stream and GQA cache declarations, but this pin was not
    regenerated in that commit. The FLOPs commit's re-pin was the first clean
    export that observed the already-changed spec content. No shape, count,
    numerator, dtype environment, or dropped entry moved. Before that, a
    fusion began to match across the
    seam between two layers (`fusion.Seams`): the closing `add` job and the
    final `norm` job left (every layer's add now runs inside the launch into
    the next layer's input norm, the last one inside the launch into the
    final norm), `input_layernorm` bills 1 launch (layer 0, which reads the
    embedding) instead of 28, and two `fused_add_rmsnorm` jobs arrived —
    `input_layernorm__seam` at 27 and `norm__seam@block` at 1 — with the
    per-launch numerators of the in-layer `fused_add_rmsnorm`. Before that,
    the fusion plans began to be tried in one structural order, which swapped
    the order of the `silu_and_mul` and `post_attention_layernorm` jobs and
    moved nothing in either. Before that, every job began to state its
    leaf's variant facts beside its key: all 13 jobs gained `variant: {}`,
    and no other field, shape, numerator, dtype environment or dropped entry
    moved. Before that, no dtype slot borrowed a
    model-level value any more: a job that streams no weight omits `weight`
    (it was the activation's), one that touches no cache omits `kv` (it was
    the step's widest cache), which moved `dtype_env` and `physical_key` on
    all 13 jobs and nothing else. Before that, `metadata` stopped borrowing
    the model's scale dtype, moving the same two fields.
    """

    PIN = PROJECT_ROOT / "tests" / "golden" / "kernel_bench_plan_pp1.json"

    @staticmethod
    def export(resolved):
        """The cell's complete export, through one JSON round trip so a
        tuple and a list of the same numbers compare equal."""
        jobs, dropped = build_jobs(avg_output_tokens=0,
            model_id=MODEL_ID, batch_size=BATCH, seq_len=SEQ, phase="decode",
            parallel=ParallelConfig(), resolved=resolved)
        return json.loads(json.dumps(
            {"jobs": jobs, "dropped": sorted(dropped)},
            sort_keys=True, default=str))

    def test_the_whole_pp1_export_is_what_it_was(self):
        now = self.export(_resolved())
        pinned = json.loads(self.PIN.read_text())
        self.assertEqual(pinned["dropped"], now["dropped"],
                         "the dropped list moved")
        self.assertEqual(
            len(pinned["jobs"]), len(now["jobs"]),
            f"{len(pinned['jobs'])} jobs were pinned, {len(now['jobs'])} "
            f"exported")
        for index, (was, is_now) in enumerate(zip(pinned["jobs"],
                                                  now["jobs"], strict=True)):
            for field in sorted(set(was) | set(is_now)):
                self.assertEqual(
                    was.get(field), is_now.get(field),
                    f"job {index} ({is_now.get('op')} "
                    f"[{is_now.get('node_spec_id')}]): {field} moved")

    def test_the_pinned_spec_hash_comes_from_a_stable_clean_resolution(self):
        """The pp1 hash is content-derived and export-stable.

        The review failure came from attributing the hash move to FLOPs. It
        moved because edge-kind declarations changed the resolved spec, and
        the earlier commit missed this pin. Asking two fresh resolutions and
        an export around them makes that diagnosis executable: a build path
        that rewrote the spec, depended on the checkout path, or carried a
        stale hash fails here before the golden comparison can blame a number.
        """
        clean = _resolved()
        before = clean.identity_hash()
        exported = self.export(clean)
        self.assertEqual(before, clean.identity_hash(),
                         "building jobs rewrote the resolved spec")
        self.assertEqual(before, _resolved().identity_hash(),
                         "a fresh resolution of the same clean tree hashed "
                         "differently")
        self.assertEqual({job["spec_hash"] for job in exported["jobs"]},
                         {before},
                         "the exported jobs do not all carry the clean "
                         "resolution's hash")
        self.assertEqual(exported, self.export(_resolved()),
                         "the pp1 export is not reproducible")
        for seed in ("0", "1"):
            with self.subTest(python_hash_seed=seed):
                child = subprocess.run(
                    [sys.executable, "-c",
                     "from tests.snapshots import resolve_snapshot\n"
                     "print(resolve_snapshot("
                     "'meta-llama__Llama-3.2-3B').identity_hash())"],
                    cwd=PROJECT_ROOT, text=True, capture_output=True, check=True,
                    env={**os.environ, "PYTHONHASHSEED": seed})
                self.assertEqual(child.stdout.strip(), before)

    def test_one_rank_is_returned_as_walked(self):
        # The fold copies nothing and reorders nothing on a single rank: the
        # jobs come back as the objects the walk's own pass built.
        job = {"signature": "gemm", "count_per_step": 3}
        self.assertEqual([job], _one_job_per_launch([[(("k",), job)]]))
        self.assertIs(job, _one_job_per_launch([[(("k",), job)]])[0])

    def test_the_count_is_the_walks_own(self):
        resolved = _resolved()
        whole = {row["aggregation_id"]: int(row["count_per_step"])
                 for row in _rows(resolved, pp=1, stage=None).per_op_timing}
        for job in _jobs(resolved, pp=1):
            self.assertEqual(
                whole[job["node_spec_id"]], job["count_per_step"],
                f"{job['signature']} [{job['node_spec_id']}]: the job's "
                f"count is not the row's")

    def test_no_row_is_skipped_for_running_nowhere(self):
        # The one behaviour the per-stage walk adds to the pp=1 path is the
        # skip of a row the rank runs zero times. Without a pipeline no row
        # is one, so the skip cannot fire and the export above is reachable
        # for every measurable row.
        for row in _rows(_resolved(), pp=1, stage=None).per_op_timing:
            self.assertGreaterEqual(
                int(row["count_per_step"]), 1,
                f"{row['aggregation_id']} runs 0 times without a pipeline, "
                f"so the plan would now skip a row it used to export")


class TestTheDeclaredPerRankFieldsAreTheOnesThatMove(unittest.TestCase):
    """What a stage may differ on, re-derived from a walked pipeline.

    `plan.PER_RANK_FIELDS` declares which of a job's fields are the rank's
    own, and `_one_job_per_launch` folds on that declaration. A declaration
    and its consumer are one route: if the declaration is wrong, the fold is
    wrong with it and agrees with itself. So this asks the walk instead —
    every stage of a real pipeline is walked, the jobs are compared field by
    field BEFORE the fold sees them, and a field that moves between stages
    without being declared fails here.

    That is the check 6dacf3cac needed: it added `numerator`, a per-rank
    quantity, and the fold went on believing three fields were. The symptom
    was a hard raise on every pp>1 plan, which no routine mode produces
    (`sweep.ALL_MODES` has no pp), so what caught it was this file going red
    in the nightly pins lane — three weeks later. This test names the field.
    """

    def _per_stage(self, *, pp: int):
        """The per-stage jobs the fold is handed, before it folds them.

        The fold is stood in for rather than called: it REFUSES a plan whose
        stages differ on a field it was not told about, so calling it here
        would make this test fail with its verdict instead of with the field
        name — the reading the diagnosis of 6dacf3cac had to be done by hand
        from. The stand-in returns one stage's jobs, which is enough for the
        plan to finish building; what this test reads is the input.
        """
        from kernel_bench import plan

        captured = []
        original = plan._one_job_per_launch

        def capture(per_rank):
            captured.append(per_rank)
            return [job for _launch, job in per_rank[0]]

        plan._one_job_per_launch = capture
        try:
            _jobs(_resolved(), pp=pp)
        finally:
            plan._one_job_per_launch = original
        self.assertTrue(captured, "the plan folded nothing at pp>1")
        return captured[0]

    def test_no_undeclared_field_moves_between_stages(self):
        from kernel_bench.plan import PER_RANK_FIELDS

        per_stage = self._per_stage(pp=8)
        self.assertGreater(len(per_stage), 1, "fewer than two stages walked")
        seen: dict = {}
        for stage in per_stage:
            for launch, job in stage:
                first = seen.setdefault(launch, job)
                if first is job:
                    continue
                for field in sorted(set(first) | set(job)):
                    if first.get(field) == job.get(field):
                        continue
                    self.assertIn(
                        field, PER_RANK_FIELDS,
                        f"{job.get('op')} [{job.get('node_spec_id')}]: "
                        f"{field} differs between the stages that run one "
                        f"launch ({first.get(field)!r} vs "
                        f"{job.get(field)!r}) but is not declared a "
                        f"per-rank field, so the fold would refuse this "
                        f"plan — declare it in plan.PER_RANK_FIELDS if a "
                        f"stage may hold its own value, or state it per "
                        f"launch and not per rank")

    def test_the_walk_does_move_the_declared_ones(self):
        """The control: a pipeline where nothing differed would pass the test
        above while saying nothing. pp has to be a degree whose split is
        UNEVEN for anything to move: at pp=4 the 28 layers are held 7/7/7/7
        and every stage bills a per-layer kernel alike, so this test ran on
        pp=4 and judged nothing until it said so. At pp=8 they are held
        3/3/3/4/4/4/4/3, so the counts and the numerators over them differ
        between stages."""
        from kernel_bench.plan import PER_RANK_FIELDS

        moved = set()
        seen: dict = {}
        for stage in self._per_stage(pp=8):
            for launch, job in stage:
                first = seen.setdefault(launch, job)
                if first is job:
                    continue
                moved.update(field for field in set(first) | set(job)
                             if first.get(field) != job.get(field))
        self.assertTrue(moved & PER_RANK_FIELDS,
                        "no declared per-rank field moved between stages, so "
                        "the test above had nothing to judge")


def _repin() -> None:
    """Rewrite `PIN` from this tree (`--repin`)."""
    path = TestWithoutAPipelineNothingChanges.PIN
    payload = TestWithoutAPipelineNothingChanges.export(_resolved())
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(payload['jobs'])} jobs → {path}")


if __name__ == "__main__":
    if "--repin" in sys.argv:
        _repin()
    else:
        unittest.main()
