"""Declarations are immutable after construction.

A declaration is a fact the registry, IR, layout, and rendering all read.
Mutating an `OpSpec` in flight (a loader decorating it, an experiment
tweaking a coefficient) changes every consumer's answer silently; the
registry snapshot could not isolate it because the object was shared.
Construction-time normalization still fills unstated fields — that is
the declaration completing itself, not a runtime mutation.
"""
from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.ops import OP_REGISTRY
from backend.arch.schema.custom_ops import CustomOpSpec


class TestImmutablePrimitiveDeclarations(unittest.TestCase):
    def test_a_registered_primitive_refuses_runtime_mutation(self):
        spec = OP_REGISTRY["linear"]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.output_kind = "cache"

    def test_construction_still_normalizes_the_output_default(self):
        # Unstated output kind means activation; the constructor fills it,
        # and the completed declaration stays frozen afterwards.
        spec = OP_REGISTRY["rmsnorm"]
        self.assertEqual(spec.output_kind, "activation")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.output_kind = None



    def test_nested_primitive_maps_refuse_mutation(self):
        """A frozen dataclass that still owns mutable dicts shares its
        fields with whoever reaches into them; the registry snapshot
        cannot isolate that channel, so the maps themselves refuse."""
        spec = OP_REGISTRY["hc_split_sinkhorn"]
        with self.assertRaises(TypeError):
            spec.secondary_output_kinds["post"] = "cache"
        with self.assertRaises(TypeError):
            spec.secondary_outputs["post"] = ("B",)
        with self.assertRaises(TypeError):
            spec.axis_use["s_ctx"] = spec.axis_use.get("s_ctx")

    def test_axis_use_declarations_refuse_mutation(self):
        from backend.arch.op_contract import AxisUseDecl
        declaration = AxisUseDecl(category="contract", param="sum")
        with self.assertRaisesRegex(Exception, "Instance is frozen"):
            declaration.category = "separable"


class TestImmutableCustomDeclarations(unittest.TestCase):
    def _cop(self, **kw):
        base = dict(signature={"x": ["B", "s_ctx", "d_model"]},
                    couples_on=[], shape_kind="preserve",
                    description="test-only novel primitive")
        base.update(kw)
        return CustomOpSpec(**base)

    def test_custom_sequences_refuse_mutation(self):
        """Lists became tuples: append is not a mutation channel."""
        cop = self._cop()
        with self.assertRaises(AttributeError):
            cop.couples_on.append("d_model")
        with self.assertRaises(AttributeError):
            cop.weight_shape.append("d_model")

    def test_nested_custom_maps_refuse_mutation(self):
        cop = self._cop()
        with self.assertRaises(TypeError):
            cop.signature["x"] = ["changed"]

    def test_nested_maps_refuse_inplace_union(self):
        spec = OP_REGISTRY["hc_split_sinkhorn"]
        original = dict(spec.secondary_output_kinds)

        nested = spec.secondary_output_kinds
        with self.assertRaises(TypeError):
            nested |= {"post": "cache"}
        self.assertEqual(dict(nested), original)

        # Augmented field assignment evaluates the nested `|=` before the
        # frozen field assignment can reject it.  The mapping must refuse
        # first, or the caller sees an exception and a mutated declaration.
        with self.assertRaises(TypeError):
            spec.secondary_output_kinds |= {"post": "cache"}
        self.assertEqual(dict(spec.secondary_output_kinds), original)

    def test_model_copy_update_reenters_the_declaration_contract(self):
        cop = self._cop()
        copy = cop.model_copy(update={
            "signature": {"x": ["B", "s_ctx", "d_model"]},
            "input_kinds": ("tokens",),
        })
        with self.assertRaises(TypeError):
            copy.signature["new"] = ["changed"]
        self.assertEqual(dict(cop.signature), copy.signature)
        self.assertEqual(copy.input_kinds, ("tokens",))

    def test_a_custom_op_refuses_runtime_mutation(self):
        cop = self._cop()
        with self.assertRaisesRegex(Exception, "Instance is frozen"):
            cop.output_kind = "cache"

    def test_construction_still_normalizes_the_output_default(self):
        cop = self._cop()
        self.assertEqual(cop.output_kind, "activation")
        with self.assertRaisesRegex(Exception, "Instance is frozen"):
            cop.output_kind = None


if __name__ == "__main__":
    unittest.main()
