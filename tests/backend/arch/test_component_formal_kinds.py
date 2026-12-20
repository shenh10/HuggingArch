"""Standalone components answer every formal's edge kind.

A caller→formal edge check only answers when the component declares the
formal's kind; before this guard a component could state `inputs:` and
leave every formal unstated, so wiring the wrong stream into it passed.
The exception is a formal every published use leaves polymorphic: a
preserving output chain traces back to it, nothing reads it as a value,
and no fixed-kind secondary port or stream publishes it.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.spec_parsing import parse_document, parse_component_source


class TestComponentFormalKinds(unittest.TestCase):
    def _component(self, **overrides):
        graph = overrides.pop("graph", {
            "norm": {"op": "rmsnorm", "in": "x", "dim": "d_model"},
        })
        raw = {
            "role": "norm",
            "inputs": overrides.pop("inputs", ["x", "input_ids"]),
            "graph": graph,
            "outputs": overrides.pop("outputs", ["norm"]),
        }
        raw.update(overrides)
        return raw

    def test_a_formal_without_a_kind_is_refused(self):
        with self.assertRaisesRegex(
            ValueError,
            r"input_kinds states only 0 kind\(s\): x, input_ids",
        ):
            parse_component_source(
                self._component(), identity="unstated_kinds")

    def test_a_partial_kind_declaration_is_refused(self):
        with self.assertRaisesRegex(
            ValueError, "input_ids carry no declared edge kind"):
            parse_component_source(
                self._component(input_kinds=["activation"]),
                identity="prefix_kinds")

    def test_a_full_kind_declaration_is_accepted(self):
        doc = parse_component_source(
            self._component(input_kinds=["activation", "tokens"]),
            identity="stated_kinds")
        self.assertEqual(doc.graph.input_kinds, ["activation", "tokens"])

    def test_a_preserving_view_chain_formal_is_exempt(self):
        # identity is a preserving view: the output's kind is whatever the
        # formal it follows carries, so THAT formal is the caller's to state,
        # not the component's. A sibling formal is still checked: the guard
        # exempts the polymorphic source, not the whole component.
        raw = self._component(
            input_kinds=["activation", "tokens"],
            graph={"rows": {"op": "identity", "in": "x"}},
            outputs=["rows"])
        doc = parse_component_source(raw, identity="polymorphic")
        self.assertEqual(doc.graph.input_kinds, ["activation", "tokens"])

    def test_only_the_formal_the_chain_reaches_is_exempt(self):
        # x is the preserving source; input_ids is an ordinary formal and
        # must state its kind even though its sibling is polymorphic.
        with self.assertRaisesRegex(
                ValueError, "input_ids carry no declared edge kind"):
            parse_component_source(
                self._component(
                    graph={"rows": {"op": "identity", "in": "x"}},
                    outputs=["rows"]),
                identity="mixed_formals")

    def test_a_dual_use_formal_is_not_exempt(self):
        # The same formal feeds an identity passthrough AND real compute
        # (a norm): the norm constrains the formal's kind, so an identity
        # output beside it must not make the formal polymorphic.
        raw = self._component(
            graph={
                "passthrough": {"op": "identity", "in": "x"},
                "norm": {"op": "rmsnorm", "in": "x", "dim": "d_model"},
            },
            outputs=["passthrough", "norm"])
        with self.assertRaisesRegex(
                ValueError, "x, input_ids carry no declared edge kind"):
            parse_component_source(raw, identity="dual_use")

    def test_a_dual_use_formal_may_state_its_kind(self):
        raw = self._component(
            input_kinds=["activation", "tokens"],
            graph={
                "passthrough": {"op": "identity", "in": "x"},
                "norm": {"op": "rmsnorm", "in": "x", "dim": "d_model"},
            },
            outputs=["passthrough", "norm"])
        doc = parse_component_source(raw, identity="dual_use_stated")
        self.assertEqual(doc.graph.input_kinds, ["activation", "tokens"])

    def test_a_secondary_port_kind_fixes_the_formal(self):
        # The primary output is a passthrough, but the secondary port
        # publishes the same formal with a declared kind: that boundary
        # fixes the formal's kind, so it must be stated.
        raw = self._component(
            graph={
                "primary": {"op": "identity", "in": "x"},
                "secondary": {"op": "identity", "in": "x"},
            },
            outputs=["primary"],
            secondary_outputs={"foo": "secondary"},
            secondary_output_kinds={"foo": "cache"})
        with self.assertRaisesRegex(
                ValueError, "x, input_ids carry no declared edge kind"):
            parse_component_source(raw, identity="secondary_fixes")

    def test_a_stream_output_kind_fixes_the_formal(self):
        raw = self._component(
            graph={
                "primary": {"op": "identity", "in": "x"},
                "stream": {"op": "identity", "in": "x"},
            },
            outputs=["primary"],
            stream_out={"foo": "stream"},
            stream_out_kinds={"foo": "cache"})
        with self.assertRaisesRegex(
                ValueError, "x, input_ids carry no declared edge kind"):
            parse_component_source(raw, identity="stream_fixes")

    def test_a_port_secondary_output_kind_fixes_the_formal(self):
        # The secondary target is a dotted port ref (`multi.post`), the
        # documented form: the fixed-kind boundary must still be resolved
        # to the producing node rather than looked up as a literal key.
        raw = self._component(
            custom_ops={
                "multi_view": {
                    "signature": {"x": ["B", "s_ctx", "d_model"]},
                    "couples_on": [],
                    "shape_kind": "preserve",
                    "description": "test multi-output preserving view",
                    "preserving_sources": [0],
                    "preserves_input_kind": True,
                    "secondary_outputs": {"post": ["B", "s_ctx", "d_model"]},
                    "secondary_output_kinds": {"post": "cache"},
                }
            },
            graph={
                "primary": {"op": "identity", "in": "x"},
                "multi": {"op": "multi_view", "in": "x"},
            },
            outputs=["primary"],
            secondary_outputs={"foo": "multi.post"},
            secondary_output_kinds={"foo": "cache"})
        with self.assertRaisesRegex(
                ValueError, "x, input_ids carry no declared edge kind"):
            parse_component_source(raw, identity="port_secondary_fixes")

    def test_a_direct_secondary_formal_target_fixes_the_formal(self):
        # A secondary port may publish a formal directly; its declared kind
        # fixes that formal even when the primary output is a passthrough.
        raw = self._component(
            graph={"primary": {"op": "identity", "in": "x"}},
            outputs=["primary"],
            secondary_outputs={"foo": "x"},
            secondary_output_kinds={"foo": "cache"})
        with self.assertRaisesRegex(
                ValueError, "x, input_ids carry no declared edge kind"):
            parse_component_source(raw, identity="direct_formal_secondary")

    def test_a_transformed_output_is_not_exempt(self):
        # The output passes through real compute (a norm), so the formal it
        # reads must say its kind: the norm output is an activation, not
        # whatever the caller handed in.
        with self.assertRaisesRegex(
                ValueError, "input_ids carry no declared edge kind"):
            parse_component_source(
                self._component(
                    input_kinds=["tokens"],
                    graph={"w": {
                        "op": "rmsnorm", "in": "input_ids",
                        "dim": "d_model"}},
                    outputs=["w"]),
                identity="transformed_output")

    def test_the_schema_default_single_formal_must_state_its_kind(self):
        # `inputs:` unstated is the schema default ([x]); that default is
        # the same contract, not an exemption from it.
        raw = self._component()
        del raw["inputs"]
        with self.assertRaisesRegex(
                ValueError, "x carry no declared edge kind"):
            parse_component_source(raw, identity="default_formal")

    def test_the_schema_default_single_formal_may_be_polymorphic(self):
        # The default formal still earns the preserving exemption when the
        # graph is a pure view chain, exactly as an explicit formal does.
        raw = self._component()
        del raw["inputs"]
        raw["graph"] = {"out": {"op": "identity", "in": "x"}}
        raw["outputs"] = ["out"]
        doc = parse_component_source(raw, identity="default_polymorphic")
        self.assertEqual(doc.graph.inputs, ["x"])
        self.assertIsNone(doc.graph.input_kinds)


class TestRealComponentFormalKinds(unittest.TestCase):
    """The shipped declarations the guard exists to keep true."""

    def test_the_token_id_formals_declare_tokens(self):
        raw = Path(
            PROJECT_ROOT / "backend" / "arch" / "components" / "library"
            / "dsv4_moe_hash.yaml").read_text()
        self.assertIn("input_kinds: [activation, tokens]", raw)

    def test_the_shared_index_keys_declare_cache(self):
        raw = Path(
            PROJECT_ROOT / "backend" / "arch" / "components" / "library"
            / "csa2_index_score.yaml").read_text()
        self.assertIn("input_kinds: [activation, activation, cache]", raw)


class TestInlineBlockFormalKinds(unittest.TestCase):
    def _document(self, block):
        document = {
            "match": {"model_type": ["inline_formal_kinds"],
                      "model_id": ["inline_formal_kinds"]},
            "dims": {"d_model": "config.hidden_size"},
            "custom_ops": {
                "custom_view": {
                    "signature": {"x": ["B", "s_ctx", "d_model"]},
                    "couples_on": [],
                    "shape_kind": "preserve",
                    "description": "test inline custom preserving view",
                    "preserving_sources": [0],
                    "preserves_input_kind": True,
                }
            },
            "blocks": {"blk": block},
            "model_inputs": {"input_ids": {"kind": "tokens"}},
            "model": [{
                "name": "embed", "op": "embedding",
                "boundary_role": "input_embedding",
                "inputs": ["input_ids"],
                "dims": {"n_vocab": "d_model", "d_model": "d_model"},
                "weight_axes": [
                    {"replicated": True}, {"replicated": True}],
            }, {
                "name": "probe", "template": "blk",
                "inputs": ["embed"],
            }, {
                "name": "head", "op": "linear",
                "boundary_role": "output_head",
                "dims": {"in": "d_model", "out": "d_model"},
                "weight_axes": [
                    {"replicated": True}, {"replicated": True}],
                "inputs": ["probe"],
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inline_formal_kinds.yaml"
            import yaml
            path.write_text(yaml.safe_dump(document))
            return parse_document(document, str(path))

    def test_a_document_custom_preserving_view_exempts_the_formal(self):
        # An inline block shares the model document's custom ops: the guard
        # resolves the preserving view there, exactly as a standalone
        # component resolves its own.
        document = self._document({
            "inputs": ["x"],
            "graph": {"out": {"op": "custom_view", "in": "x"}},
            "outputs": ["out"],
        })
        self.assertIsNone(document.blocks["blk"].input_kinds)


if __name__ == "__main__":
    unittest.main()
