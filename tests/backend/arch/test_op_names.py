"""Every op name a module matches against is an op that exists, and every op
a module's own rule covers is a name that module matches against.

A `frozenset` of op names is a branch condition written as data, and it fails
in two ways data cannot report. A name nobody registered matches nothing,
forever, while reading exactly like a live rule. Four sets were in that state
when this file was written, and each missing name marked a real gap rather
than a
harmless typo:

  * `validate._activation._ACT_OPS` named `swiglu` / `geglu` / `gelu_tanh`,
    which are FFN compounds and not activations, and did not name
    `relu_squared`, which is one — so NemotronH's squared-ReLU FFN was
    invisible to the activation check.
  * `structural.spec_graph._TENSOR_MATH_OPS` named `activation`. Activations
    are registered individually, so the list covered none of them and every
    activation node read to the structural comparator as a named submodule
    call in the forward.
  * the former fusion implementation named `view` and `reshape`, which
    do not exist, alongside `transpose`, which the `OpSpec.is_view_op` branch
    immediately below already handled with identical code.
  * `axis_propagation._RANK_STRICT` named `matmul`. There is no generic
    contraction op.

The other direction is the same fact read backwards, and it is the worse of
the two: a registered op the set OMITS is silently outside the law, and
whoever registered the op had no way to know the law existed. `head_repeat`
was declared in four of the five tables that key a layout law by op name, and
absent from the one that places a node — so a spec using it would have been
refused at publish with nothing saying which table was short. That direction
needs a second route to the set, which is what the `Rule` is: in terms the
ops themselves declare, what this set claims. A rule binds in one or both
directions — `must_name` so an op the law misses can go red, `only_names` so
a row the declarations already generate can — and a rule that binds in
NEITHER is refused. That refusal is the point: the predecessor took a
sentence (`absence_is_declared(reason)`), skipped the set, and a sentence
nothing evaluates cannot be wrong. One was wrong for months —
`_CALL_SITE_DIMS` claimed "an op not named here puts no requirement on a call
site's `dims:`" while `view_split`'s DimMap read those very `dims:`.

The check needs no list of its own: `op_names()` / `op_keyed()` register what
they build, so importing the modules is what populates it. That tables
register themselves AT ALL is `tests/meta/test_op_name_tables.py`, which reads
the source rather than the registry.
"""
from __future__ import annotations

import importlib
import pkgutil
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.op_names import _DECLARED, universe, verify_all


def _import_backend() -> None:
    """Import every backend module, so every declaration has run.

    Modules that fail to import on their own (optional deps, side effects)
    are skipped rather than failing this test — a set they declare is then
    simply not checked, which is the same coverage the old hand-written check
    had and no worse.
    """
    import backend

    for info in pkgutil.walk_packages(backend.__path__, prefix="backend."):
        try:
            importlib.import_module(info.name)
        except Exception:
            continue


class TestDeclaredOpNames(unittest.TestCase):
    def test_no_set_names_an_op_that_does_not_exist_and_none_omits_one(self):
        _import_backend()
        self.assertGreater(len(_DECLARED), 0, "nothing registered — did "
                                              "`op_names` stop being used?")
        self.assertEqual(verify_all(), {})

    def test_the_missing_member_direction_can_fail(self):
        """A table whose rule covers an op it does not name is reported.

        Without this the green above is ambiguous: every table could have
        declared its absence away and `verify_all` would check nothing but
        dead names, which is where it started.
        """
        _import_backend()
        from backend.arch.op_names import Declared, _DECLARED as declared

        from backend.arch.op_names import membership_is

        probe = Declared(
            module="test", label="PROBE", names=frozenset({"linear"}),
            rule=membership_is("ops with a weight",
                               lambda name, spec: bool(spec.has_weight())),
            source=(__file__, 0))
        declared.append(probe)
        try:
            complaints = verify_all().get("test.PROBE", [])
        finally:
            declared.remove(probe)
        self.assertTrue(complaints)
        self.assertTrue(any("embedding" in c for c in complaints),
                        f"expected the omitted weight-bearing ops, got "
                        f"{complaints}")

    def test_every_set_can_be_contradicted_in_some_direction(self):
        """No set states nothing. `_register` refuses a rule that binds
        neither way, so this holds by construction — asserted because the
        construction is the whole protection: the moment one set may say
        "absence is fine" in prose, every set may."""
        _import_backend()
        from backend.arch.op_names import _DECLARED as declared

        unbound = [e.where for e in declared
                   if e.rule.must_name is None and e.rule.only_names is None]
        self.assertEqual(unbound, [])
        both = [e.where for e in declared
                if e.rule.must_name is not None
                and e.rule.only_names is not None]
        self.assertIn("backend.arch.layout.propagation._HANDLERS", both)
        self.assertIn("backend.arch.layout.axis_use.AXIS_USE", both)

    def test_a_rule_that_binds_in_neither_direction_cannot_be_written(self):
        """The escape hatch, gone rather than guarded.

        A `Rule` is one predicate plus a `Bound`, both required, so "a rule
        that binds nowhere" is not a value this module can hold — the
        refusal is the language's, which is one fewer check to keep.
        """
        from backend.arch.op_names import Bound, Rule

        with self.assertRaises(TypeError):
            Rule("absence is fine, trust me")
        self.assertEqual(
            [b for b in Bound if Rule("why", lambda n, s: True, b).must_name
             is None and Rule("why", lambda n, s: True, b).only_names is None],
            [], "a Bound member that binds in neither direction is the "
                "escape hatch wearing an enum")

    def test_a_rule_that_selects_no_op_is_reported(self):
        """The escape hatch's second form: a predicate that cannot select
        anything is prose wearing a lambda, and it would make the set's
        membership unfalsifiable exactly as the prose did."""
        _import_backend()
        from backend.arch.op_names import (
            Declared, _DECLARED as declared, must_cover)

        probe = Declared(
            module="test", label="VACUOUS", names=frozenset({"linear"}),
            rule=must_cover("no op is ever this",
                            lambda name, spec: False),
            source=(__file__, 0))
        declared.append(probe)
        try:
            complaints = verify_all().get("test.VACUOUS", [])
        finally:
            declared.remove(probe)
        self.assertTrue(any("selects no registered op" in c
                            for c in complaints), complaints)

    def test_an_upper_bound_that_covers_every_op_is_reported(self):
        """The vacuous rule's other half. `must_cover` with a predicate
        nothing satisfies and `may_only_cover` with one everything satisfies
        are the same claim about nothing, read in the two directions."""
        _import_backend()
        from backend.arch.op_names import (
            Declared, _DECLARED as declared, may_only_cover)

        probe = Declared(
            module="test", label="EVERYTHING", names=frozenset({"linear"}),
            rule=may_only_cover("every op is this",
                                lambda name, spec: True),
            source=(__file__, 0))
        declared.append(probe)
        try:
            complaints = verify_all().get("test.EVERYTHING", [])
        finally:
            declared.remove(probe)
        self.assertTrue(any("covers every registered op" in c
                            for c in complaints), complaints)

    def test_the_universe_is_the_two_things_an_op_ref_can_be(self):
        """A spec node's `op` resolves to a registered primitive or a declared
        component, and nothing else. If this ever shrinks to one of the two,
        every compound name in every set starts reading as a name nobody
        registered."""
        from backend.arch.ops import OP_REGISTRY

        known = universe()
        self.assertTrue(set(OP_REGISTRY) <= known)
        self.assertIn("swiglu_ffn", known, "component names must be in scope")
        self.assertIn("linear", known, "primitive names must be in scope")

    def test_the_view_only_components_are_named(self):
        """`view_only_components()` is derived off the same library scan, and a
        derived set fails silently in one more way than a hand-kept one: the
        scan stops matching and the answer is empty rather than wrong. It read
        a `name:` key for a while after that key was retired, so it was empty,
        and the two byte-walkers that ask it stopped crossing a head reshape
        with nothing said. Name what it must contain: the three head reshapes,
        and CSA2's three slot fillers that hand on what an earlier layer
        published (a shared latent, its compressed rows, a shared top-k)."""
        from backend.arch.op_names import view_only_components

        self.assertEqual(view_only_components(),
                         frozenset({"head_split", "head_merge",
                                    "head_broadcast", "csa2_shared_latent",
                                    "csa2_compress_borrowed",
                                    "csa2_shared_selection"}))

    def test_is_view_name_reads_the_registry_not_a_second_table(self):
        from backend.arch.op_names import is_view_name

        self.assertTrue(is_view_name("transpose"))
        self.assertTrue(is_view_name("view_split"))
        self.assertTrue(is_view_name("head_merge"))
        self.assertFalse(is_view_name("concat"))
        self.assertFalse(is_view_name("linear"))


if __name__ == "__main__":
    unittest.main()
