"""Dynamic carried step loops: one stored body, `steps` executions."""
from __future__ import annotations

import math
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.program import Program
from backend.arch.eval.analysis import pair_stored
from backend.arch.eval.dim import value_of
from backend.arch.eval.traffic import derive
from backend.arch.eval.transforms import Deployment
from backend.arch.layout.stages import StagePlacement
from backend.arch.layout.parallel_config import ParallelConfig
from backend.arch.layout.physical_cost import PhysicalProjection
from backend.arch.loader import SpecLoader
from backend.arch.spec_tree import iter_leaves
from backend.inference.speculative_draft import SpeculativeDraft


VOCAB = 128
WIDTH = 32
FUSE = 64


def _spec() -> str:
    return textwrap.dedent("""\
        match:
          model_type: [test_step_loop]
          model_id: [test_step_loop]
        dims:
          n_vocab: config.vocab_size
          d_model: config.hidden_size
          d_ffn: config.fuse_width
        blocks:
          draft_block:
            inputs: [hidden]
            input_kinds: [activation]
            graph:
              dense:
                op: linear
                in: hidden
                dims: { in: d_model, out: d_model }
                weight_axes: [{ replicated: true }, { replicated: true }]
            outputs: [dense]
          correction_step:
            inputs: [hidden_row, previous_id]
            input_kinds: [activation, tokens]
            graph:
              hidden_norm:
                op: rmsnorm
                in: hidden_row
                dim: d_model
                weight_axes: [{ replicated: true }]
              prev_embed:
                op: embedding
                in: previous_id
                dims: { n_vocab: n_vocab, d_model: d_model }
                weight_axes: [{ world: attention, parts: n_vocab, fit: pad }, { replicated: true }]
                tied_weight: { to: embed }
              embed_norm:
                op: rmsnorm
                in: prev_embed
                dim: d_model
                weight_axes: [{ replicated: true }]
              fused:
                op: concat
                in: [hidden_norm, embed_norm]
                dims: { in_a: d_model, in_b: d_model, out: d_ffn }
              correction:
                op: linear
                in: fused
                dims: { in: d_ffn, out: d_model }
                weight_axes: [{ replicated: true }, { world: dense_ffn, parts: d_ffn, fit: exact }]
              logits:
                op: linear
                in: correction
                boundary_role: output_head
                dims: { in: d_model, out: n_vocab }
                weight_axes: [{ world: attention, parts: n_vocab, fit: pad }, { replicated: true }]
                tied_weight: { to: head }
              next_id:
                op: token_sample
                in: logits
                dims: { n_vocab: n_vocab, s_sampled: "1" }
            outputs: [next_id]
        model_inputs:
          input_ids: { kind: tokens }
        model:
          - name: embed
            op: embedding
            inputs: [input_ids]
            boundary_role: input_embedding
            dims: { n_vocab: n_vocab, d_model: d_model }
            weight_axes: [{ world: attention, parts: n_vocab, fit: pad }, { replicated: true }]
          - name: head
            op: linear
            boundary_role: output_head
            inputs: [embed]
            dims: { in: d_model, out: n_vocab }
            weight_axes: [{ world: attention, parts: n_vocab, fit: pad }, { replicated: true }]
          - name: last_logits
            op: slice
            inputs: [head]
            axis: 1
            dims: { out: "1", start: "n_verify - 1" }
          - name: sampled
            op: token_sample
            inputs: [last_logits]
            dims: { n_vocab: n_vocab }
          - name: draft
            group: true
            aux_kind: speculative
            speculative_mode: block_parallel
            checkpoint: { prefix: draft, index: local }
            inputs: [embed, sampled]
            layers:
              - name: draft_layers
                repeat: "5"
                template: draft_block
                inputs: [embed]
              - name: correction_step
                template: correction_step
                inputs: [embed, sampled]
                step_loop:
                  steps: "n_verify - 1"
                  step_slice:
                    input: 0
                    axis: 1
                    start: "1"
                    stride: "1"
                    width: "1"
                  carries:
                    previous_id:
                      init: 1
                      next_from: next_id
    """)


def _program_spec(spec: str) -> tuple[object, Program]:
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        for sub in ("components/library", "components/adapters",
                    "components/drafts", "models"):
            (base / sub).mkdir(parents=True)
        (base / "models" / "test_step_loop.yaml").write_text(spec)
        resolved = SpecLoader(base_dir=str(base)).match(
            {
                "model_type": "test_step_loop",
                "model_id": "test_step_loop",
                "vocab_size": VOCAB,
                "hidden_size": WIDTH,
                "fuse_width": FUSE,
                "torch_dtype": "bfloat16",
            },
            model_id="test_step_loop",
        )
        return resolved, Program.of(resolved)


def _program(n_verify: int) -> tuple[Program, object]:
    del n_verify
    return _program_spec(_spec())


def _analysis(program: Program, n_verify: int):
    # Width 1 is the walk that does not speculate. Under the width law that
    # is a pin the caller states, not a special case hidden in the engine.
    return Deployment(program).during("decode").at(
        batch=1, input_tokens=n_verify, s_verify=n_verify,
        pinned=frozenset({"s_verify"}) if n_verify == 1 else frozenset(),
    ).analyze()


def _step_templates(program: Program):
    return tuple(
        template for template in program.blocks
        if template.meta.step_loop is not None)


def _active_steps(program: Program, analysis) -> int:
    (template,) = _step_templates(program)
    if isinstance(template.executions, int):
        return int(template.executions)
    return int(value_of(analysis.binding["n_verify"])) - 1


def _step_nodes(program: Program):
    out = []
    for template in _step_templates(program):
        if template.executions:
            out.extend(template.nodes())
    return tuple(out)


def _draft_step_cost(program: Program, analysis) -> tuple[float, float, float]:
    traffic = derive(analysis)
    multiplicity = analysis.layer_multiplicity()
    flops = weight_reads = activation = 0.0
    for node in _step_nodes(program):
        count = multiplicity.values.get(node.uid, 1)
        cost = analysis.cost.values.get(node.uid)
        row = traffic.values.get(node.uid)
        if cost is not None:
            flops += float(cost.flops) * count
        if row is not None:
            weight_reads += float(row.weight_reads) * count
            activation += float(row.act_reads + row.act_writes) * count
    return flops, weight_reads, activation


def _stored_bytes(resolved) -> int:
    # The synthetic model is BF16 throughout.
    return sum(
        math.prod(leaf.shape) * leaf.multiplicity * 2
        for leaf in iter_leaves(resolved))


def _resident_table_bytes(program: Program) -> int:
    analysis = Deployment(program).during("decode").at(
        batch=1, input_tokens=7, s_verify=7).analyze()
    total = 0
    for uid in analysis.storage.values:
        for row in pair_stored(uid, analysis.storage.values.get(uid),
                               analysis.formats.values.get(uid)):
            if row.rep is None:
                continue
            total += int(row.rep.resident.weight_bytes_for(
                row.tensor.elements))
    return total


class TestDynamicStepLoop(unittest.TestCase):
    def test_one_stored_copy_at_every_verify_width(self):
        widths = (1, 4, 7)
        programs = [_program(width) for width in widths]
        bytes_ = [_stored_bytes(resolved) for resolved, _program_object in programs]
        self.assertEqual(len(set(bytes_)), 1, bytes_)
        for _resolved, program in programs:
            self.assertEqual(
                sum(template.meta.stored_count
                    for template in _step_templates(program)), 1)

    def test_step_costs_are_zero_three_six(self):
        results = {}
        for width in (1, 4, 7):
            _resolved, program = _program(width)
            analysis = _analysis(program, width)
            results[width] = _draft_step_cost(program, analysis)
            self.assertEqual(_active_steps(program, analysis), width - 1)
        for index, metric in enumerate(("flops", "weight reads", "activation")):
            values = [results[width][index] for width in (1, 4, 7)]
            self.assertEqual(values[0], 0, (metric, values))
            self.assertEqual(values[1] * 2, values[2], (metric, values))
            self.assertGreater(values[2], 0, (metric, values))

    def test_the_dfly_stack_is_not_multiplied_by_steps(self):
        for width in (1, 4, 7):
            _resolved, program = _program(width)
            dense = [
                template for template in program.blocks
                if template.name == "draft_block"
            ]
            self.assertEqual(
                [(template.count, template.executions) for template in dense],
                [(5, 5)])
            analysis = _analysis(program, width)
            self.assertEqual(_active_steps(program, analysis), width - 1)

    def test_zero_steps_never_builds_a_slice_interval(self):
        _resolved, program = _program(1)
        analysis = _analysis(program, 1)
        self.assertEqual(_active_steps(program, analysis), 0)
        self.assertEqual(_draft_step_cost(program, analysis), (0, 0, 0))

    def test_the_carry_is_a_strict_i32_fixed_point(self):
        _resolved, program = _program(7)
        stage = next(
            stage for stack in program.stacks for stage in stack.stages
            if getattr(stage, "template", None) is not None
            and stage.template.meta.step_loop is not None)
        carry = stage.carry
        self.assertIsNotNone(carry)
        self.assertEqual(carry.stream, "previous_id")
        self.assertEqual(carry.formal, 1)
        analysis = _analysis(program, 7)
        next_nodes = [
            node for node in program.nodes()
            if node.name == "next_id" and node.uid in analysis.shapes.values]
        # One IR body: the runtime multiplier is cost, not six graph copies.
        self.assertEqual(len(next_nodes), 1)
        self.assertTrue(all(
            analysis.shapes.values[node.uid].out[1] == 1
            for node in next_nodes))

    def test_the_named_step_exit_is_authoritative_not_the_last_output(self):
        spec = _spec().replace(
            "    outputs: [next_id]\n",
            "      wide_id:\n"
            "        op: token_block\n"
            "        in: previous_id\n"
            "        dims: { out: \"2\", fill_token: \"0\" }\n"
            "    outputs: [next_id, wide_id]\n")
        _resolved, program = _program_spec(spec)
        stage = next(
            stage for stack in program.stacks for stage in stack.stages
            if getattr(stage, "template", None) is not None
            and stage.template.meta.step_loop is not None)
        self.assertEqual(stage.carry.next_from, "next_id")
        analysis = _analysis(program, 7)
        by_name = {node.name: node for node in program.nodes()}
        # `wide_id` is a valid I32 output, but it is [B, 2]. Carrying it (the
        # last output) would fail the fixed point; carrying `next_id` must not.
        self.assertEqual(analysis.shapes.values[by_name["next_id"].uid].out,
                         (1, 1))
        self.assertEqual(analysis.shapes.values[by_name["wide_id"].uid].out,
                         (1, 2))

    def test_pp2_stage_rows_follow_active_steps_and_storage_stays_one(self):
        for width, active in ((1, 0), (7, 6)):
            with self.subTest(width=width):
                _resolved, program = _program(width)
                analysis = _analysis(program, width)
                placement = StagePlacement.of(analysis, 2)
                scope = program.included_stack_names(include_aux=True)
                next_id = next(node for node in program.nodes()
                               if node.name == "next_id")
                views = [placement.view(stage) for stage in range(2)]
                self.assertEqual(
                    [view.rows(scope).values[next_id.uid] for view in views],
                    [0, active])
                self.assertEqual(
                    [view.weights(scope).values[next_id.uid]
                     for view in views],
                    [0, 1])

    def test_block_parallel_draft_runs_one_wide_forward(self):
        resolved, program = _program(7)
        draft = SpeculativeDraft.of(program, draft_tokens=6)
        self.assertEqual(draft.mode, "block_parallel")
        self.assertEqual(draft.stacks, ("draft",))
        self.assertEqual(draft.forwards, 1)
        self.assertEqual(draft.tokens_per_forward, 7)
        self.assertEqual(
            SpeculativeDraft.forward_point({"s_verify": 7},
                                           mode="block_parallel")["s_verify"],
            7)
        self.assertEqual(
            draft.cache_scope(program),
            program.included_stack_names())
        from backend.arch.layout.parallel_config import ParallelConfig
        walked = draft.walk(
            resolved, ParallelConfig(), batch=1,
            avg_input_tokens=64, avg_output_tokens=1)
        self.assertEqual(walked["s_verify"], 7)
        self.assertEqual(walked["timed_stacks"], frozenset(("draft",)))
        self.assertEqual(
            int(value_of(
                walked["step_eval"].analysis.binding["s_query"])), 7)
        self.assertEqual(_active_steps(program, walked["step_eval"].analysis), 6)

    def test_removing_the_shared_embedding_tie_adds_one_table(self):
        tied = _program_spec(_spec())[1]
        untied = _program_spec(
            _spec().replace("        tied_weight: { to: embed }\n", ""))[1]
        self.assertEqual(_resident_table_bytes(untied)
                         - _resident_table_bytes(tied), VOCAB * WIDTH * 2)

    def test_vocabulary_tp_couples_token_sample_and_splits_dense_ffn(self):
        _resolved, program = _program(7)
        parallel = ParallelConfig(tp_attention=8, tp_dense_ffn=8)
        analysis = Deployment(program, config=parallel).during("decode").at(
            batch=1, input_tokens=7, s_verify=7).analyze()
        samples = {node.uid for node in program.nodes()
                   if node.op == "token_sample"}
        repairs = [record for record in analysis.redistributes
                   if record.node in samples]
        self.assertTrue(repairs)
        self.assertTrue(all(
            record.collectives == (("tp_attention", "all_gather"),)
            for record in repairs))

        def correction_reads(spec):
            _resolved, mutated = _program_spec(spec)
            walked = Deployment(mutated, config=parallel).during("decode").at(
                batch=1, input_tokens=7, s_verify=7).analyze()
            (correction,) = [node for node in mutated.nodes()
                             if node.name == "correction"]
            projection = PhysicalProjection(walked)
            (artifact,) = [row for row in projection.artifacts
                           if row.node_uid == correction.uid]
            return int(artifact.resident_bytes_per_rank)

        split = correction_reads(_spec())
        replicated = correction_reads(_spec().replace(
            "weight_axes: [{ replicated: true }, "
            "{ world: dense_ffn, parts: d_ffn, fit: exact }]\n",
            "weight_axes: [{ replicated: true }, { replicated: true }]\n", 1))
        self.assertEqual(split * 8, replicated)

    def test_a_non_token_carry_output_is_refused(self):
        spec = (_spec()
                .replace("    outputs: [next_id]\n",
                         "    outputs: [next_id, correction]\n")
                .replace("next_from: next_id", "next_from: correction"))
        with self.assertRaisesRegex(
                Exception, "does not emit an I32 token edge"):
            _program_spec(spec)

    def test_a_step_start_past_the_runtime_window_is_refused(self):
        spec = _spec().replace('start: "1"', 'start: "2"', 1)
        _resolved, program = _program_spec(spec)
        with self.assertRaisesRegex(Exception, "step loop traverses"):
            Deployment(program).during("decode").at(
                batch=1, input_tokens=7, s_verify=7).analyze()

    def test_a_step_loop_template_cannot_declare_persistent_cache(self):
        spec = _spec().replace(
            "    outputs: [next_id]\n",
            "    cache:\n"
            "      entries:\n"
            "        - { edge_kind: state, state: previous_id, kind: token_window, "
            "carrier: next_id, shape: [\"1\"], dtype: I32 }\n"
            "    outputs: [next_id]\n")
        with self.assertRaisesRegex(
                Exception, "persistent cache entries"):
            _program_spec(spec)


if __name__ == "__main__":
    unittest.main()
