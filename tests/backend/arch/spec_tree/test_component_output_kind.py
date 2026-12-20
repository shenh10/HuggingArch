"""The primary output kind a component declares survives the walk into IR."""

from __future__ import annotations

import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.program import Program
from backend.arch.eval.transforms import Deployment
from backend.arch.loader import SpecLoader
from backend.arch.spec_tree.nodes import SpecIRNode


SPEC = """\
match:
  model_type: [test_component_output_kind]
  model_id: [test_component_output_kind]
dims:
  n_vocab: config.vocab_size
  d_model: config.hidden_size
model_inputs:
  input_ids: { kind: tokens }
blocks:
  token_source:
    inputs: [logits]
    input_kinds: [activation]
    graph:
      ids:
        op: token_sample
        in: logits
        dims: { n_vocab: n_vocab }
    outputs: [ids]
  draft_step:
    inputs: [draft_ids]
    input_kinds: [tokens]
    graph:
      prev_embed:
        op: embedding
        in: draft_ids
        dims: { n_vocab: n_vocab, d_model: d_model }
    outputs: [prev_embed]
model:
  - name: embed
    op: embedding
    inputs: [input_ids]
    boundary_role: input_embedding
    dims: { n_vocab: n_vocab, d_model: d_model }
  - name: head
    op: linear
    inputs: [embed]
    boundary_role: output_head
    dims: { in: d_model, out: n_vocab }
  - name: sampled
    op: token_source
    inputs: [head]
  - name: draft_ids
    op: token_block
    inputs: [sampled]
    dims: { s_seed: "1", out: "7", fill_token: "0" }
  - name: draft
    template: draft_step
    inputs: [draft_ids]
"""


CUSTOM_VIEW = """\
  pad_tokens:
    description: "Preserve token ids through a custom view."
    flops: "0"
    params: "0"
    signature: { x: [B, s_ctx] }
    couples_on: []
    shape_kind: preserve
    preserving_sources: [0]
    preserves_input_kind: true
"""


def _custom_spec(*, component: bool) -> str:
    blocks = (
        """\
blocks:
  token_view:
    inputs: [ids]
    input_kinds: [tokens]
    graph:
      out:
        op: pad_tokens
        in: ids
    outputs: [out]
""" if component else """\
blocks:
  noop:
    graph:
      out: { op: identity, in: x }
    outputs: [out]
""")
    producer = (
        "  - name: ids\n    op: token_view\n    inputs: [input_ids]\n"
        if component else
        "  - name: ids\n    op: pad_tokens\n    inputs: [input_ids]\n")
    return f"""\
match:
  model_type: [test_custom_preserving_view]
  model_id: [test_custom_preserving_view]
dims:
  n_vocab: config.vocab_size
  d_model: config.hidden_size
model_inputs:
  input_ids: {{ kind: tokens }}
custom_ops:
{CUSTOM_VIEW}{blocks}model:
{producer}  - name: lookup
    op: embedding
    inputs: [ids]
    boundary_role: input_embedding
    dims: {{ n_vocab: n_vocab, d_model: d_model }}
  - name: head
    op: linear
    inputs: [lookup]
    boundary_role: output_head
    dims: {{ in: d_model, out: n_vocab }}
"""


def _program() -> Program:
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        for sub in ("components/library", "components/adapters",
                    "components/drafts", "models"):
            (base / sub).mkdir(parents=True)
        (base / "models" / "test_component_output_kind.yaml").write_text(
            textwrap.dedent(SPEC)
        )
        loader = SpecLoader(base_dir=str(base))
        return Program.of(loader.match(
            {"model_type": "test_component_output_kind",
             "vocab_size": 8,
             "hidden_size": 8,
             "torch_dtype": "bfloat16"},
            model_id="test_component_output_kind"))


def _custom_program(*, component: bool) -> Program:
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        for sub in ("components/library", "components/adapters",
                    "components/drafts", "models"):
            (base / sub).mkdir(parents=True)
        (base / "models" / "test_custom_preserving_view.yaml").write_text(
            _custom_spec(component=component)
        )
        loader = SpecLoader(base_dir=str(base))
        return Program.of(loader.match(
            {"model_type": "test_custom_preserving_view",
             "vocab_size": 8,
             "hidden_size": 8,
             "torch_dtype": "bfloat16"},
            model_id="test_custom_preserving_view"))


def _unstated_program() -> str:
    return _custom_spec(component=True).replace(
        "    input_kinds: [tokens]\n", "")


class TestComponentPrimaryOutputKind(unittest.TestCase):
    def test_the_walk_copies_the_primary_output_kind_into_ir(self):
        program = _program()
        component = next(node for node in program.nodes()
                         if node.op == "token_source")
        self.assertTrue(component.is_component)
        self.assertEqual(component.primary_output_kind, "tokens")
        self.assertEqual(component.produced_kind(), "tokens")

    def test_a_component_token_output_feeds_a_lookup(self):
        program = _program()
        analysis = Deployment(program).at(batch=1, input_tokens=1).analyze()
        self.assertEqual(len(analysis.shapes.values), 6)

    def test_an_unstated_component_output_kind_is_not_activation(self):
        node = SpecIRNode(name="box", op="box", is_component=True)
        self.assertIsNone(node.produced_kind())

    def test_a_direct_custom_preserving_view_carries_tokens(self):
        program = _custom_program(component=False)
        view = next(node for node in program.nodes()
                    if node.op == "pad_tokens")
        self.assertEqual(
            view.produced_kind(program.resolved.spec.model_inputs),
            "tokens")
        analysis = Deployment(program).at(batch=1, input_tokens=1).analyze()
        self.assertEqual(len(analysis.shapes.values), 3)

    def test_a_component_wrapped_custom_preserving_view_carries_tokens(self):
        program = _custom_program(component=True)
        component = next(node for node in program.nodes()
                         if node.op == "token_view")
        self.assertEqual(component.primary_output_kind, "tokens")
        self.assertEqual(component.produced_kind(), "tokens")
        analysis = Deployment(program).at(batch=1, input_tokens=1).analyze()
        self.assertEqual(len(analysis.shapes.values), 4)

    def test_a_polymorphic_preserving_component_carries_its_callers_kind(self):
        """A polymorphic preserving component has no static template kind,
        so its instantiated IR node delegates to its live output child and
        carries the caller's edge kind."""
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for sub in ("components/library", "components/adapters",
                        "components/drafts", "models"):
                (base / sub).mkdir(parents=True)
            (base / "models" / "test_custom_preserving_view.yaml").write_text(
                _unstated_program())
            loader = SpecLoader(base_dir=str(base))
            resolved = loader.match(
                {"model_type": "test_custom_preserving_view",
                 "vocab_size": 8, "hidden_size": 8,
                 "torch_dtype": "bfloat16"},
                model_id="test_custom_preserving_view")
            program = Program.of(resolved)
            component = next(node for node in program.nodes()
                             if node.op == "token_view")
            self.assertIsNone(component.primary_output_kind)
            self.assertEqual(
                component.produced_kind(program.resolved.spec.model_inputs),
                "tokens")
            analysis = Deployment(program).at(
                batch=1, input_tokens=1).analyze()
            self.assertEqual(len(analysis.shapes.values), 4)

    def test_a_polymorphic_component_without_known_caller_stays_unstated(self):
        """Without a known caller edge kind, a polymorphic preserving
        component still answers None rather than guessing activation."""
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for sub in ("components/library", "components/adapters",
                        "components/drafts", "models"):
                (base / sub).mkdir(parents=True)
            (base / "models" / "test_custom_preserving_view.yaml").write_text(
                _unstated_program())
            loader = SpecLoader(base_dir=str(base))
            resolved = loader.match(
                {"model_type": "test_custom_preserving_view",
                 "vocab_size": 8, "hidden_size": 8,
                 "torch_dtype": "bfloat16"},
                model_id="test_custom_preserving_view")
            program = Program.of(resolved)
            component = next(node for node in program.nodes()
                             if node.op == "token_view")
            self.assertIsNone(component.produced_kind())

    def test_head_broadcast_over_cache_preserves_cache_kind(self):
        """Real polymorphic wrappers such as `head_broadcast` must keep
        `cache` edges as `cache` at their IR component node, not drop them
        to None / activation."""
        from tests.snapshots import resolve_snapshot, shared_loader

        resolved = resolve_snapshot("tencent/Hy4", shared_loader())
        program = Program.of(resolved)
        broadcasts = [
            node for node in program.nodes()
            if node.op == "head_broadcast"
            and node.inputs_obj
            and node.inputs_obj[0].src is not None
            and node.inputs_obj[0].src.produced_kind(
                resolved.spec.model_inputs, node.inputs_obj[0].port) == "cache"
        ]
        self.assertTrue(broadcasts)
        for node in broadcasts:
            self.assertEqual(
                node.produced_kind(resolved.spec.model_inputs), "cache")


if __name__ == "__main__":
    unittest.main()
