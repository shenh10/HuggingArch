"""A spec-declared op is laid out by what it declares, not by its name.

Four custom ops used to appear by name in three layout tables — the
handler dispatch, the axis-use tags, the law-slot table — so a new custom
op needed a Python edit in a package that must not know it exists. The
declaration now decides: a `[Out, In]` weight is the linear family, a
recurrent state is the recurrent family, and a geometry op says how it
couples in its own `axis_use`. The law-slot table is gone too: a
homomorphism law names its operands itself.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from pydantic import ValidationError

from backend.arch.layout import linear as _linear, recurrent as _recurrent
from backend.arch.eval.refusal import SpecRefusal
from backend.arch.layout import propagation
from backend.arch.layout.foldlaw import HOMOMORPHISM_REGISTRY
from backend.arch.layout.layout import (Replicated, Segmented,
                                        axis_fully_replicated, sharded)
from backend.arch.layout.propagation import custom_handler, layout_gap, layout_handler
from backend.arch.layout.axis_use import registry_violations
from backend.arch.ops_base import AxisUseDecl, OpSpec
from backend.arch.ops import build_custom_op_spec
from backend.arch.schema.custom_ops import CustomOpSpec
from backend.arch.spec_tree.nodes import SpecIRNode
from backend.inference.parallel_config import ParallelConfig

LINEAR = dict(flops="2 * B * s_ctx * In * Out", params="In * Out",
              weight_shape=["Out", "In"], signature={"x": ["B", "s_ctx", "In"]},
              shape_kind="axis_replace", out_key="Out", axis_locked=-1,
              couples_on=["In"], description="a packed expert projection no primitive stores")
RECURRENT = dict(flops="0", params="0",
                 signature={"q": ["B", "s_ctx", "H", "d_head"]},
                 shape_kind="preserve", couples_on=["s_ctx", "d_head"],
                 carries_recurrent_state=True,
                 description="a gated recurrence no primitive expresses",
                 axis_use={"s_ctx": {"category": "recurrent"},
                           "d_head": {"category": "recurrent"}})
GEOMETRY = dict(flops="0", params="0", signature={"x": ["B", "s_ctx", "d"]},
                shape_kind="axis_replace", out_key="Out", axis_locked=-1,
                couples_on=["s_ctx"], description="a patch fold no primitive expresses",
                axis_use={"s_ctx": {"category": "window", "param": "2x2 fold"}})


def _spec(name, raw):
    return CustomOpSpec(**raw)


class TestFamilyComesFromTheDeclaration(unittest.TestCase):
    def test_the_three_families(self):
        self.assertIs(custom_handler(_spec("p", LINEAR)), _linear.custom_linear)
        self.assertIs(custom_handler(_spec("r", RECURRENT)), _recurrent.recurrence)
        self.assertIsNone(custom_handler(_spec("g", GEOMETRY)))

    def test_linear_tags_are_derived_not_declared(self):
        spec = _spec("p", LINEAR)
        self.assertEqual({axis: use.model_dump() for axis, use in spec.layout_axis_use().items()},
                         {"In": {"category": "contract", "param": "sum", "plan": "", "note": ""}})
        # The registered-op form built from it declares no layout family of
        # its own; the walk is handed the CustomOpSpec, not this.
        self.assertIsNone(build_custom_op_spec("p", spec).layout_family)
        with self.assertRaisesRegex(ValidationError, "derived"):
            CustomOpSpec(**{**LINEAR, "axis_use": {"In": {"category": "contract", "param": "sum"}}})

    def test_every_coupled_axis_says_how(self):
        with self.assertRaisesRegex(ValidationError, "exactly the tagged axes"):
            CustomOpSpec(**{**GEOMETRY, "couples_on": ["s_ctx", "d"]})
        with self.assertRaisesRegex(ValidationError, "not one of"):
            CustomOpSpec(**{**GEOMETRY, "axis_use": {"s_ctx": {"category": "sideways"}}})


#: Hy4's draft-index builder: one operand, and the recurrence runs along the
#: only axis it tags. The family's law used to be a three-rank-4-operand one,
#: so this declaration reached it and raised mid-walk. Its output axis is one
#: the op MAKES (`axis_replace` to `n_out`), which is why operand 0's layout
#: is not the product.
ONE_OPERAND = dict(flops="B * s_ctx", params="0",
                   signature={"target_topk": ["B", "s_ctx", "n_in"]},
                   shape_kind="axis_replace", out_key="n_out", axis_locked=-1,
                   couples_on=["s_ctx"], carries_recurrent_state=True,
                   description="a draft-index recurrence no primitive expresses",
                   axis_use={"s_ctx": {"category": "recurrent"}})
#: GLA's q/k/v recurrence, the shape the old law assumed.
THREE_OPERANDS = dict(flops="B * s_ctx", params="0",
                      signature={"q": ["B", "H", "s_ctx", "d_head"],
                                 "k": ["B", "H", "s_ctx", "d_head"],
                                 "v": ["B", "H", "s_ctx", "d_head"]},
                      shape_kind="preserve", input_roles=["q", "k", "v"],
                      couples_on=["s_ctx", "d_head"],
                      carries_recurrent_state=True,
                      description="a gated q/k/v recurrence no primitive expresses",
                      axis_use={"s_ctx": {"category": "recurrent"},
                                "d_head": {"category": "recurrent"}})


class TestTheRecurrentLawReadsTheDeclaration(unittest.TestCase):
    """One family, one law: it holds whole the axes THIS declaration tags,
    at the positions this declaration's operand shapes put them."""

    def _placed(self, declared, layouts, shapes, mesh):
        rule = propagation.LayoutPropagation.of(ParallelConfig(**mesh), "prefill")
        node = SpecIRNode(name="probe.recurrence", op="a_recurrence",
                          is_component=False, uid=-4101)
        states = [None if layout is None
                  else propagation.EdgeState(tuple(axis(rule) for axis in layout))
                  for layout in layouts]
        required, produced = rule.transition(
            node, states, False, shapes, op_spec=CustomOpSpec(**declared))
        prices = tuple(rule.lower_diff(arrived, need, node=node, input_index=index)
                       for index, (arrived, need) in enumerate(
                           zip(states, required, strict=True))
                       if arrived is not None)
        return required, produced, prices

    def test_a_one_operand_recurrence_gathers_the_axis_it_tags(self):
        """And the axis the op MAKES is not the axis it replaced.

        `n_in` is this op's input width and `n_out` its output width; the
        law that copied operand 0's layout handed `n_out` whatever placement
        `n_in` arrived with — here a tp cut of an axis that does not exist
        downstream. Nothing crashes, the rank matches, and every per-rank
        extent below it is a fraction of the truth.
        """
        whole = lambda rule: Replicated(scope=rule.universe)
        required, produced, prices = self._placed(
            ONE_OPERAND,
            [(whole, lambda rule: sharded(rule.families["cp"]),
              lambda rule: sharded(rule.families["tp_attention"]))],
            [[1, 128, 32]], {"cp": 2, "tp_attention": 2})
        # The tagged axis is held whole and the gather is priced; the
        # untagged one is the declaration's to call separable.
        self.assertEqual([axis_fully_replicated(axis)
                          for axis in required[0].layout],
                         [True, True, False])
        self.assertEqual(prices, ((("cp", "all_gather"),),))
        self.assertEqual(len(produced.layout), 3)
        self.assertTrue(axis_fully_replicated(produced.layout[2]))
        self.assertNotEqual(produced.layout, required[0].layout)

    def test_an_operand_the_declaration_names_must_arrive(self):
        """Pricing only what arrived is an optimistic number here: the law's
        answer is every tagged axis whole on every operand carrying it."""
        whole = lambda rule: Replicated(scope=rule.universe)
        with self.assertRaisesRegex(ValueError, "neither hold nor price"):
            self._placed(THREE_OPERANDS, [(whole,) * 4, None, (whole,) * 4],
                         [[1, 8, 128, 64]] * 3, {"cp": 2})
        with self.assertRaisesRegex(ValueError, "shapes that arrived"):
            self._placed(THREE_OPERANDS, [(whole,) * 4] * 3,
                         [[1, 8, 128, 64], None, [1, 8, 128, 64]],
                         {"cp": 2})

    def test_a_q_k_v_recurrence_gathers_both_and_keeps_the_rest(self):
        """What the law that assumed this shape did, it still does: every
        tagged axis whole on every operand, the untagged cut untouched."""
        whole = lambda rule: Replicated(scope=rule.universe)
        layout = (lambda rule: sharded(rule.request_family), whole,
                  lambda rule: sharded(rule.families["cp"]),
                  lambda rule: sharded(rule.families["tp_attention"]))
        required, produced, prices = self._placed(
            THREE_OPERANDS, [layout] * 3, [[1, 8, 128, 64]] * 3,
            {"cp": 2, "tp_attention": 2, "dp_attention": 2})
        for need in required:
            self.assertEqual(
                [axis_fully_replicated(axis) for axis in need.layout],
                [False, True, True, True])
            self.assertEqual(
                set(prices[0]), {("cp", "all_gather"),
                                 ("tp_attention", "all_gather")})
        # `preserve`: every output axis comes from an operand that names it.
        self.assertEqual(produced.layout, required[0].layout)

    def test_the_product_does_not_name_which_operand_it_came_from(self):
        """Operands agreeing on an axis may arrive in different FORMS.

        `rule.align` passes structural equality OR both sides uncut, so
        GLA's q — whose `d_head` is the `Segmented` sum its rope/nope
        concat left — agrees with v's plain `Replicated` on that axis. The
        product is the DimMap applied, and the DimMap names one operand per
        output axis, so the form of an axis every operand carries would
        otherwise be whichever operand the map happened to name: q's
        segments recorded on an output axis whose width is v's, with
        `Replicated -> Segmented` no lowering downstream.
        """
        whole = lambda rule: Replicated(scope=rule.universe)
        concatenated = lambda rule: Segmented(
            segments=((0, 32, Replicated(scope=rule.universe)),
                      (32, 32, Replicated(scope=rule.universe))))
        cut = lambda rule: sharded(rule.families["tp_attention"])
        mesh = {"cp": 2, "tp_attention": 2}
        shapes = [[1, 8, 128, 64]] * 3

        def product_when(forms):
            _required, produced, _prices = self._placed(
                THREE_OPERANDS,
                [(whole, cut, lambda rule: sharded(rule.families["cp"]), form)
                 for form in forms], shapes, mesh)
            return produced.layout

        required, produced, _prices = self._placed(
            THREE_OPERANDS,
            [(whole, cut, lambda rule: sharded(rule.families["cp"]), form)
             for form in (concatenated, concatenated, whole)], shapes, mesh)
        # The segment injection is the OPERAND's fact and stays on it.
        self.assertIsInstance(required[0].layout[3], Segmented)
        self.assertIsInstance(required[2].layout[3], Replicated)
        # The product states an uncut axis in the one form that means uncut.
        self.assertIsInstance(produced.layout[3], Replicated)
        # And so it does not matter which operand carries which form.
        self.assertEqual(
            product_when((concatenated, concatenated, whole)),
            product_when((whole, whole, concatenated)))

    def test_operands_naming_one_axis_must_agree_on_its_extent(self):
        whole = lambda rule: Replicated(scope=rule.universe)
        with self.assertRaisesRegex(ValueError, "H extents do not agree"):
            self._placed(THREE_OPERANDS, [(whole,) * 4] * 3,
                         [[1, 8, 128, 64], [1, 4, 128, 64], [1, 8, 128, 64]],
                         {"cp": 2})


class TestAHalfDeclaredRecurrenceIsRefusedAtLoad(unittest.TestCase):
    """The law's requirements are the declaration's; a declaration no law
    can place is refused where declarations are read, not mid-walk. One
    rule, asked by both kinds that enter the family."""

    def test_a_streamed_state_names_the_axes_it_runs_along(self):
        with self.assertRaisesRegex(ValidationError, "both halves"):
            CustomOpSpec(**{**ONE_OPERAND, "axis_use": {}, "couples_on": []})
        with self.assertRaisesRegex(ValueError, "both halves"):
            _recurrent_proposal(couples_on=(), axis_use={})

    def test_a_recurrent_axis_names_the_state_it_streams(self):
        with self.assertRaisesRegex(ValidationError, "both halves"):
            CustomOpSpec(**{**ONE_OPERAND, "carries_recurrent_state": False})

    def test_a_tagged_axis_names_an_axis_the_operands_declare(self):
        with self.assertRaisesRegex(ValidationError, "not present in signature"):
            CustomOpSpec(**{**ONE_OPERAND, "couples_on": ["s_ctxx"],
                            "axis_use": {"s_ctxx": {"category": "recurrent"}}})

    def test_a_recurrent_tag_names_no_parameter(self):
        """It named "the state axis" for a law that selected one tagged axis
        by it; the law holds every tagged axis, so nothing reads it."""
        with self.assertRaisesRegex(ValidationError, "takes no `param`"):
            CustomOpSpec(**{**ONE_OPERAND,
                            "axis_use": {"s_ctx": {"category": "recurrent",
                                                   "param": "state"}}})

    def test_a_tag_this_law_does_not_read_is_refused_not_ignored(self):
        """A reduced axis in a recurrence is the same omission as a weight
        that carries a state, from the other side: this law reads
        `recurrent` tags and no others, so a cut contract axis would leave
        no Partial and no all-reduce — the output claiming Block, the
        number optimistic, nothing refused.
        """
        for category, param in (("contract", "sum"), ("normalize", "rms"),
                                ("window", "4"), ("route", "")):
            tag = {"category": category}
            if param:
                tag["param"] = param
            with self.assertRaisesRegex(ValidationError, "no others"):
                CustomOpSpec(**{**THREE_OPERANDS,
                                "axis_use": {"s_ctx": {"category": "recurrent"},
                                             "d_head": tag}})
        with self.assertRaisesRegex(ValueError, "no others"):
            _recurrent_proposal(
                axis_use={"s_ctx": AxisUseDecl(category="recurrent"),
                          "d_head": AxisUseDecl(category="contract",
                                                param="sum")})
        # And a declaration whose every tag it does read still loads.
        self.assertEqual(CustomOpSpec(**THREE_OPERANDS).layout_family,
                         "recurrent")

    def test_a_weight_that_carries_a_state_names_the_two_laws(self):
        """Layer 1 refuses what no law places — and says which laws, and
        what to write instead. Holding a linear map to the recurrent rule
        asked it for the one field the linear family forbids, which left
        this declaration unwritable in any form."""
        with self.assertRaisesRegex(ValidationError, "two laws at once"):
            CustomOpSpec(**{**LINEAR, "carries_recurrent_state": True})
        self.assertEqual(
            CustomOpSpec(**{**LINEAR,
                            "carries_recurrent_state": False}).layout_family,
            "linear")


#: A recurrence whose output axis is the two operands' axis joined. The
#: DimMap says `concat`, and no layout transfer says where a concatenated
#: axis lives, so the law can place every input of this and then have no
#: answer for its product.
CONCAT_PRODUCT = dict(flops="B * s_ctx", params="0",
                      signature={"a": ["B", "s_ctx", "d_head"],
                                 "b": ["B", "s_ctx", "d_head"]},
                      shape_kind="axis_concat", couples_on=["s_ctx"],
                      carries_recurrent_state=True,
                      description="a recurrence over two joined streams",
                      axis_use={"s_ctx": {"category": "recurrent"}})
SELECT_PRODUCT = dict(CONCAT_PRODUCT, shape_kind="axis_select",
                      out_key="n_sel", axis_locked=-1,
                      signature={"a": ["B", "s_ctx", "d_head"]},
                      description="a recurrence over a selected axis")
BROADCAST_PRODUCT = dict(CONCAT_PRODUCT, shape_kind="broadcast",
                         description="a recurrence over broadcast operands")


class TestADeclarationNoTransferPlacesIsRefusedBeforeTheWalk(unittest.TestCase):
    """The law produces its output axes through the generic transfer, and
    that transfer has a rule for some DimMap source kinds and not others.
    A declaration compiling to one it has no rule for used to load, be
    placed as far as its inputs, and die inside the law on a sentence that
    named neither the family nor anything to write instead.
    """

    def _walk(self, declared, operands):
        rule = propagation.LayoutPropagation.of(ParallelConfig(cp=2), "prefill")
        node = SpecIRNode(name="probe.recurrence", op="a_recurrence",
                          is_component=False, uid=-4102)
        whole = propagation.EdgeState(
            tuple(Replicated(scope=rule.universe) for _ in range(3)))
        return rule.transition(node, [whole] * operands, False,
                               [[1, 128, 64]] * operands,
                               op_spec=CustomOpSpec(**declared))

    def test_the_gap_names_the_kind_and_what_to_write(self):
        for declared, kind, operands in ((CONCAT_PRODUCT, "concat", 2),
                                         (SELECT_PRODUCT, "select", 1),
                                         (BROADCAST_PRODUCT, "broadcast", 2)):
            spec = CustomOpSpec(**declared)
            gap = layout_gap("a_recurrence", spec)
            self.assertIn(kind, gap)
            self.assertIn("ops.py", gap)
            # Refused at the dispatch, with the node and that sentence —
            # not mid-law as "kind 'select' is not a layout transfer".
            with self.assertRaises(SpecRefusal) as caught:
                self._walk(declared, operands)
            self.assertIn(kind, caught.exception.fix)

    def test_a_declaration_the_transfer_places_is_not_refused(self):
        for declared in (ONE_OPERAND, THREE_OPERANDS):
            spec = CustomOpSpec(**declared)
            self.assertIsNone(layout_gap("a_recurrence", spec))
        # Both declaration kinds are probed, so both must pass the ones it
        # places: a proposal's `preserve` DimMap is all `from`.
        self.assertIsNone(layout_gap("proposed_scan", _recurrent_proposal()))


def _recurrent_proposal(**over):
    """A recurrence an op proposal registers, declaring its own family."""
    base = dict(
        name="proposed_scan", shape_in=("B", "H", "s_ctx", "d_head"),
        shape_out=("B", "H", "s_ctx", "d_head"), weight_shape=(),
        out_key=None, shape_kind="preserve",
        couples_on=("s_ctx", "d_head"), carries_recurrent_state=True,
        layout_family="recurrent",
        axis_use={"s_ctx": AxisUseDecl(category="recurrent"),
                  "d_head": AxisUseDecl(category="recurrent")})
    base.update(over)
    return _proposed(**base)


def _proposed(**over):
    """A registered op an op proposal adds: no hand-written handler."""
    base = dict(name="proposed_proj", flops_fn=lambda d: 0, params_fn=lambda d: 0,
                shape_in=("B", "s_ctx", "In"), shape_out=("B", "s_ctx", "Out"),
                shape_kind="axis_replace", out_key="Out",
                weight_shape=("Out", "In"), couples_on=("In",),
                layout_family="linear")
    base.update(over)
    return OpSpec(**base)


class TestAProposedOpDeclaresItsFamily(unittest.TestCase):
    """An op a proposal registers has no `_HANDLERS` entry; the layout family
    it declares is what places it, exactly as for a spec-declared op."""

    def test_the_declared_family_dispatches(self):
        self.assertIs(layout_handler("proposed_proj", _proposed()), _linear.custom_linear)
        recurrent = _recurrent_proposal()
        self.assertIs(layout_handler("proposed_scan", recurrent),
                      _recurrent.recurrence)
        self.assertFalse([v for v in registry_violations({"proposed_scan": recurrent})
                          if v.startswith("proposed_scan")])

    def test_no_family_no_law_and_the_gap_names_the_fix(self):
        bare = _proposed(layout_family=None, weight_shape=(), couples_on=())
        self.assertIsNone(layout_handler("proposed_proj", bare))
        self.assertIn('layout_family=\"linear\"', layout_gap("proposed_proj", bare))

    def test_an_incomplete_declaration_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no layout law"):
            _proposed(layout_family="geometry")
        with self.assertRaisesRegex(ValueError, r"weight_shape=\(Out, In\)"):
            _proposed(weight_shape=("In", "Out"))
        with self.assertRaisesRegex(ValueError, "both halves"):
            _proposed(layout_family="recurrent", weight_shape=(), out_key=None)
        # The tags are matched to operand axes BY NAME, so a name no
        # operand carries tags nothing: the law would hold no axis whole
        # and price no gather through a recurrence.
        with self.assertRaisesRegex(ValueError, "not present in signature"):
            _recurrent_proposal(
                couples_on=("s_ctx", "d_haed"),
                axis_use={"s_ctx": AxisUseDecl(category="recurrent"),
                          "d_haed": AxisUseDecl(category="recurrent")})
        with self.assertRaisesRegex(ValueError, "declare `layout_family`"):
            _proposed(layout_family=None, axis_use={
                "In": AxisUseDecl(category="contract", param="sum")})


class TestTheLawNamesItsOperands(unittest.TestCase):
    """What the hand-kept `_LAW_SLOTS` table used to restate."""

    def test_named_laws(self):
        self.assertEqual(HOMOMORPHISM_REGISTRY["linear"].slots(1), ("in",))
        self.assertEqual(HOMOMORPHISM_REGISTRY["linear_external_weight"].slots(2), ("in", "weight"))
        self.assertEqual(HOMOMORPHISM_REGISTRY["combine"].slots(2), ("expert_out", "routing"))
        self.assertEqual(HOMOMORPHISM_REGISTRY["add"].slots(2), ("a", "b"))

    def test_an_arity_the_law_does_not_describe_gets_no_slots(self):
        self.assertIsNone(HOMOMORPHISM_REGISTRY["linear"].slots(2))

    def test_a_wildcard_law_is_positional(self):
        self.assertEqual(len(HOMOMORPHISM_REGISTRY["concat"].slots(3)), 3)


if __name__ == "__main__":
    unittest.main()
