"""The typed token boundary and storage-only embedding ties.

`token_sample` is the graph's boundary from a logits row to an integer id,
and `token_block` is the scheduler's constructed speculative query block.  A
draft embedding may tie to the model's input table: one stored copy, one
lookup billed at every call site.
"""
from __future__ import annotations

import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.analysis import pair_stored
from backend.arch.eval.program import Program, TiedRead
from backend.arch.eval.traffic import derive
from backend.arch.eval.transforms import Deployment
from backend.arch.loader import SpecLoadError, SpecLoader
from backend.arch.ops import OP_REGISTRY
from backend.arch.layout.axis_use import AXIS_USE
from backend.inference.op_signatures import get_signature, op_signature


VOCAB = 120832
WIDTH = 6144
BLOCK = 7
TABLE_BYTES = VOCAB * WIDTH * 2


def _spec(*, tied: bool = True, target: str = "embed",
          graph_width: str = "d_model", seed_extent: str = "1") -> str:
    tie = f"tied_weight: {{ to: {target} }}" if tied else ""
    return textwrap.dedent(f"""\
        match:
          model_type: [test_token_boundary]
          model_id: [test_token_boundary]
        dims:
          n_vocab: config.vocab_size
          d_model: config.hidden_size
          d_head: config.head_dim
          n_verify: config.n_verify
        blocks:
          draft_step:
            inputs: [draft_ids]
            input_kinds: [tokens]
            graph:
              prev_embed:
                op: embedding
                in: draft_ids
                dims: {{ n_vocab: n_vocab, d_model: {graph_width} }}
                {tie}
            outputs: [prev_embed]
        model_inputs:
          input_ids: {{ kind: tokens }}
        model:
          - name: embed
            op: embedding
            inputs: [input_ids]
            boundary_role: input_embedding
            dims: {{ n_vocab: n_vocab, d_model: d_model }}
          - name: head
            op: linear
            boundary_role: output_head
            inputs: [embed]
            dims: {{ in: d_model, out: n_vocab }}
          - name: sampled
            op: token_sample
            inputs: [head]
            dims: {{ n_vocab: n_vocab }}
          - name: draft_ids
            op: token_block
            inputs: [sampled]
            dims: {{ s_seed: "{seed_extent}", out: "7", fill_token: "0" }}
          - name: draft
            template: draft_step
            inputs: [draft_ids]
    """)


def _program(spec: str) -> Program:
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        for sub in ("components/library", "components/adapters",
                    "components/drafts", "models"):
            (base / sub).mkdir(parents=True)
        (base / "models" / "test_token_boundary.yaml").write_text(spec)
        resolved = SpecLoader(base_dir=str(base)).match(
            {
                "model_type": "test_token_boundary",
                "model_id": "test_token_boundary",
                "vocab_size": VOCAB,
                "hidden_size": WIDTH,
                "head_dim": 4,
                "n_verify": BLOCK,
                "torch_dtype": "bfloat16",
            },
            model_id="test_token_boundary",
        )
        return Program.of(resolved)


def _node(program: Program, op: str):
    nodes = [node for node in program.nodes() if node.op == op]
    (node,) = nodes
    return node


class TestTokenBoundary(unittest.TestCase):
    def test_registration_declares_the_generic_boundary(self):
        sample = OP_REGISTRY["token_sample"]
        block = OP_REGISTRY["token_block"]
        self.assertEqual(sample.couples_on, ("n_vocab",))
        self.assertEqual(sample.output_kind, "tokens")
        self.assertEqual(sample.output_dtype, "I32")
        self.assertEqual(sample.shape_in, ("B", "s_sampled", "n_vocab"))
        self.assertEqual(sample.shape_out, ("B", "s_sampled"))
        self.assertEqual(block.shape_in, ("B", "s_seed"))
        self.assertEqual(block.shape_out, ("B", "out"))
        self.assertEqual(block.consts, ("fill_token",))
        self.assertEqual(block.required_dims, ("out",))
        self.assertIsNotNone(block.input_contract)
        self.assertEqual(block.output_kind, "tokens")
        self.assertEqual(block.output_dtype, "I32")
        self.assertIn("sample", AXIS_USE["token_sample"]["n_vocab"].param)
        self.assertEqual(op_signature("token_sample"), "token_sample")
        self.assertEqual(op_signature("token_block"), "token_block")
        signature = get_signature("token_block")
        self.assertEqual(signature.inputs[0].axes, ("B", 1))
        self.assertIn("out", signature.cell_dims)
        self.assertIn("out", signature.identity_dims)
        self.assertNotIn("s_seed", signature.cell_dims)
        self.assertNotIn("s_seed", signature.identity_dims)

    def test_the_boundary_emits_i32_tokens_without_an_activation_cast(self):
        program = _program(_spec())
        analysis = Deployment(program).at(batch=1, input_tokens=1).analyze()
        sample = _node(program, "token_sample")
        block = _node(program, "token_block")
        self.assertEqual(
            [int(extent) for extent in analysis.shapes.values[sample.uid].out],
            [1, 1])
        self.assertEqual(
            [int(extent) for extent in analysis.shapes.values[block.uid].out],
            [1, BLOCK])
        traffic = derive(analysis).values
        self.assertEqual(int(traffic[sample.uid].act_writes), 4)
        self.assertEqual(int(traffic[block.uid].act_writes), BLOCK * 4)

    def test_an_activation_cannot_pose_as_lookup_ids(self):
        spec = _spec().replace(
            "  - name: draft_ids\n"
            "    op: token_block\n"
            "    inputs: [sampled]\n"
            "    dims: { s_seed: \"1\", out: \"7\", fill_token: \"0\" }\n",
            "  - name: draft_ids\n"
            "    op: linear\n"
            "    inputs: [embed]\n"
            "    dims: { in: d_model, out: d_model }\n")
        # Formal `input_kinds` on `draft_step` refuses the activation on its
        # token-id slot at load time before the walk runs.
        with self.assertRaisesRegex(
                SpecLoadError,
                r"Model layer 'draft' input 0 reads 'draft_ids': kind mismatch"):
            _program(spec)

    def test_a_graph_embedding_ties_storage_but_bills_every_lookup(self):
        program = _program(_spec())
        analysis = Deployment(program).at(batch=1, input_tokens=1).analyze()
        embed = next(node for node in program.nodes() if node.name == "embed")
        prev_embed = next(
            node for node in program.nodes() if node.name == "prev_embed")
        self.assertEqual(prev_embed.tied_to, "embed")
        self.assertEqual(program.read_aliases, {
            prev_embed.uid: {embed.uid: TiedRead(1, split=False)}
        })
        self.assertIn(embed.uid, analysis.storage.values)
        self.assertNotIn(prev_embed.uid, analysis.storage.values)
        draft_lookup = derive(analysis).values[prev_embed.uid]
        self.assertEqual(int(draft_lookup.weight_reads),
                         BLOCK * WIDTH * 2)

    def test_removing_the_tie_adds_exactly_one_table(self):
        tied = Deployment(_program(_spec())).at(
            batch=1, input_tokens=1).analyze()
        untied = Deployment(_program(_spec(tied=False))).at(
            batch=1, input_tokens=1).analyze()

        def resident_bytes(analysis):
            total = 0
            for uid in analysis.storage.values:
                for row in pair_stored(
                        uid, analysis.storage.values.get(uid),
                        analysis.formats.values.get(uid)):
                    if row.rep is None:
                        continue
                    total += int(row.rep.resident.weight_bytes_for(
                        row.tensor.elements))
            return total

        self.assertEqual(resident_bytes(untied) - resident_bytes(tied),
                         TABLE_BYTES)

    def test_an_embedding_tie_may_not_reuse_a_non_embedding(self):
        with self.assertRaisesRegex(
                Exception, "may tie only to an earlier `op: embedding`"):
            _program(_spec(target="head"))

    def test_token_block_refuses_more_than_one_seed(self):
        with self.assertRaisesRegex(
                Exception, "seed axis of 2"):
            Deployment(_program(_spec(seed_extent="2"))).at(
                batch=1, input_tokens=1).analyze()

    def test_a_graph_embedding_tie_refuses_mismatched_geometry(self):
        with self.assertRaisesRegex(
                Exception, "weight shape .* cannot tie"):
            _program(_spec(graph_width="d_head"))


if __name__ == "__main__":
    unittest.main()
