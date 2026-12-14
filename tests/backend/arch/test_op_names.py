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
        self.assertIn("backend.arch.axis_propagation._EXPLICIT_DM", both)
        explicit_dm = next(
            e for e in declared
            if e.where == "backend.arch.axis_propagation._EXPLICIT_DM"
        )
        from backend.arch.op_names import Bound, inventory
        self.assertIs(explicit_dm.rule.bound, Bound.EXACTLY)
        self.assertIs(explicit_dm.rule.must_name, explicit_dm.rule.only_names)
        inv = {where: bounds for where, _size, bounds, _why in inventory()}
        self.assertEqual(
            inv["backend.arch.axis_propagation._EXPLICIT_DM"],
            "must_name+only_names",
        )

    def test_explicit_dm_upper_bound_rejects_template_derived_ops(self):
        """Adding any template-derived EXPLICIT op (including
        `reuse_target_topk_indices`) or a non-EXPLICIT op into `_EXPLICIT_DM`
        must fail `verify_all()` via its upper bound — preventing hand maps
        from shadowing ops whose declarations already state their DimMap."""
        _import_backend()
        from backend.arch.op_names import Declared, _DECLARED as declared
        from backend.arch.ops import OP_REGISTRY, ShapeKind

        explicit_dm = next(
            e for e in declared
            if e.where == "backend.arch.axis_propagation._EXPLICIT_DM"
        )
        template_derived_explicit = {
            name for name, spec in OP_REGISTRY.items()
            if spec.shape_kind is ShapeKind.EXPLICIT
            and name not in explicit_dm.names
        }
        self.assertEqual(
            template_derived_explicit,
            {
                "attention_score", "attention_score_unscaled", "combine",
                "embedding", "gated_delta_rule",
                "hash_embedding", "hash_route", "hc_split_sinkhorn",
                "mamba2_scan", "permute", "reuse_target_topk_indices",
                "softmax_with_sink", "swa_attention_apply",
                "swa_attention_score", "swa_softmax_key0_bias",
                "swa_softmax_with_sink", "token_sample", "token_block",
                "unpad", "learned_query_attn_res",
            },
        )
        for forbidden in (*sorted(template_derived_explicit), "linear", "kv_cache_view"):
            probe = Declared(
                module="test",
                label=f"EXPLICIT_DM_WITH_{forbidden.upper()}",
                names=explicit_dm.names | {forbidden},
                rule=explicit_dm.rule,
                source=(__file__, 0),
            )
            declared.append(probe)
            try:
                complaints = verify_all().get(probe.where, [])
            finally:
                declared.remove(probe)
            self.assertTrue(
                any(f"{forbidden!r}" in c for c in complaints),
                f"expected upper bound to reject {forbidden!r}, got {complaints}",
            )

    def test_explicit_dm_lower_bound_rejects_omitted_ops(self):
        """Removing any structurally non-derivable EXPLICIT op (output-less or
        repeated output label within one input operand, e.g. `hc_mix`) or any
        `dim_map_exceeds_templates` op from `_EXPLICIT_DM` must fail
        `verify_all()`."""
        _import_backend()
        from backend.arch.op_names import Declared, _DECLARED as declared
        from backend.arch.ops import OP_REGISTRY

        explicit_dm = next(
            e for e in declared
            if e.where == "backend.arch.axis_propagation._EXPLICIT_DM"
        )
        structurally_non_derivable = {
            name for name, spec in OP_REGISTRY.items()
            if not spec._templates_structurally_derivable()
        }
        self.assertTrue(
            {"view_split", "broadcast", "patchify", "hc_mix"}
            <= structurally_non_derivable
        )
        must_keep = (
            *sorted(structurally_non_derivable),
            "conv2d", "dsa_attention_score", "indexer_logits",
            "slice", "sum_reduce", "stack_append",
        )
        for omitted in must_keep:
            probe = Declared(
                module="test",
                label=f"EXPLICIT_DM_WITHOUT_{omitted.upper()}",
                names=explicit_dm.names - {omitted},
                rule=explicit_dm.rule,
                source=(__file__, 0),
            )
            declared.append(probe)
            try:
                complaints = verify_all().get(probe.where, [])
            finally:
                declared.remove(probe)
            self.assertTrue(
                any(f"{omitted!r}" in c for c in complaints),
                f"expected lower bound to reject omitting {omitted!r}, got {complaints}",
            )

    def test_explicit_dm_rule_is_causal_and_lower_implies_upper(self):
        """Verify on synthetic OpSpecs that:
        1. a future EXPLICIT op with valid identifier templates is refused by
           default (even when an output label appears across different inputs);
        2. a non-EXPLICIT op gaining `call_site_dims_contract` is NOT admitted;
        3. an EXPLICIT op whose templates are structurally non-derivable — no
           `shape_out`, missing `shape_in` (`declared_forms == ()`), an empty
           operand, non-identifier labels in `shape_in` or `shape_out`, or a
           repeated `shape_out` label within a single input operand — is ALWAYS
           required and allowed (even if `is_dispatch_boundary=True` or
           `lookup` is set), with no lower/upper contradiction;
        4. `dim_map_exceeds_templates=True` is refused on every structurally
           non-derivable EXPLICIT op.
        """
        _import_backend()
        from backend.arch.op_names import _DECLARED as declared
        from backend.arch.ops import Lookup, OpSpec, ShapeKind

        rule = next(
            e.rule for e in declared
            if e.where == "backend.arch.axis_propagation._EXPLICIT_DM"
        )

        def zero(_d):
            return 0

        future_template_explicit = OpSpec(
            "future_template_explicit",
            flops_fn=zero, params_fn=zero,
            shape_in=("B", "s_ctx", "in"),
            shape_out=("B", "s_ctx", "out"),
            shape_kind=ShapeKind.EXPLICIT,
        )
        self.assertTrue(future_template_explicit.has_derivable_dim_map())
        self.assertFalse(rule.only_names("future_template_explicit", future_template_explicit))

        shared_across_operands = OpSpec(
            "shared_across_operands",
            flops_fn=zero, params_fn=zero,
            shape_in=(("B", "s_ctx", "d"), ("B", "s_ctx", "k")),
            shape_out=("B", "s_ctx", "k"),
            shape_kind=ShapeKind.EXPLICIT,
        )
        self.assertTrue(shared_across_operands.has_derivable_dim_map())
        self.assertFalse(rule.only_names("shared_across_operands", shared_across_operands))

        contracted_axis_replace = OpSpec(
            "contracted_axis_replace",
            flops_fn=zero, params_fn=zero,
            shape_in=("B", "s_ctx", "in"),
            shape_out=("B", "s_ctx", "out"),
            shape_kind=ShapeKind.AXIS_REPLACE,
            out_key="out",
            call_site_dims_contract=lambda dims: None,
        )
        self.assertTrue(contracted_axis_replace.has_derivable_dim_map())
        self.assertFalse(rule.only_names("contracted_axis_replace", contracted_axis_replace))

        structural_cases = (
            dict(
                name="dispatch_without_shape_out",
                shape_in=(), shape_out=(),
                is_dispatch_boundary=True,
            ),
            dict(
                name="lookup_without_shape_out",
                shape_in=("B", "s_ctx"), shape_out=(),
                weight_shape=("n_vocab", "d_model"),
                lookup=Lookup(ids=0),
            ),
            dict(
                name="explicit_missing_shape_in",
                shape_in=(), shape_out=("B", "s_ctx"),
            ),
            dict(
                name="explicit_empty_operand",
                shape_in=(("B", "s_ctx"), ()), shape_out=("B", "s_ctx"),
            ),
            dict(
                name="explicit_non_identifier_out",
                shape_in=("B", "s_ctx"), shape_out=("B", "1"),
            ),
            dict(
                name="explicit_non_identifier_in",
                shape_in=("B", "2*d"), shape_out=("B", "d"),
            ),
            dict(
                name="explicit_repeated_out_label_in_one_operand",
                shape_in=(("B", "s_ctx", "c", "c"), ("B", "s_ctx", "c", "d")),
                shape_out=("B", "s_ctx", "c", "d"),
            ),
        )
        for kwargs in structural_cases:
            spec = OpSpec(
                flops_fn=zero, params_fn=zero,
                shape_kind=ShapeKind.EXPLICIT,
                **kwargs,
            )
            self.assertFalse(spec.has_derivable_dim_map(), spec.name)
            self.assertTrue(rule.must_name(spec.name, spec), spec.name)
            self.assertTrue(rule.only_names(spec.name, spec), spec.name)
            with self.assertRaisesRegex(ValueError, "dim_map_exceeds_templates"):
                OpSpec(
                    flops_fn=zero, params_fn=zero,
                    shape_kind=ShapeKind.EXPLICIT,
                    dim_map_exceeds_templates=True,
                    **kwargs,
                )

    @staticmethod
    def _probe_exceeds_derivation(spec, hand_fn):
        """Check whether `hand_fn` genuinely diverges from `axis_propagation`'s
        full `_derive_dim_map` derivation path on at least one valid declared
        probe (and produces valid `len(hand_dm) == ro` on every valid probe).

        Returns `(ok, detail)`:
          * Baseline is the full `_derive_dim_map` path (signature derivation
            plus every kind-dispatch fallback: BROADCAST, PRESERVE,
            AXIS_REPLACE, AXIS_SELECT, AXIS_CONCAT, PERMUTE, CONTRACT, SOURCE).
          * Output rank `ro` comes from `rank_out(spec, node, ir)`; illegal
            ranks (`ro is None`) are skipped and never treated as divergence.
          * No synthetic `r + 1` probe is fabricated for `input_rank_is_exact=False`
            EXPLICIT ops, so a template-complete op cannot pass merely by
            forcing `signature_for` to return `None` off its declared forms.
          * A degenerate single-representative map (same `(kind, part, dim_key)`
            on every output axis, with `hand.refs` a non-empty subset of
            `derived.refs` on `from`/`select`/`concat`/`broadcast`) is NOT
            accepted as exceeding templates.
        """
        from backend.arch.axis_propagation import _derive_dim_map, rank_out
        from backend.arch.ops import ShapeKind
        from backend.arch.shape_node import ShapeProbe, _Ref

        def _is_redundant_or_single_rep(hand_dm, derived_dm) -> bool:
            if derived_dm is None or len(hand_dm) != len(derived_dm):
                return False
            for h, d in zip(hand_dm, derived_dm, strict=True):
                if (h.kind, h.part, h.dim_key) != (d.kind, d.part, d.dim_key):
                    return False
                if h.refs == d.refs:
                    continue
                if (h.kind in ("from", "select", "concat", "broadcast")
                        and h.refs and set(h.refs) <= set(d.refs)):
                    continue
                return False
            return True

        def _make_probe(in_ranks, ro=None, *, axis=None, axes=None, dims_raw=None):
            max_r = max(in_ranks, default=0)
            # Trailing-aligned non-unit extents (>= 2) so BROADCAST
            # `elementwise_broadcast_axes` does not mistake extent 1 for a
            # broadcastable unit axis.
            base = tuple(range(2, 2 + max_r))
            in_shapes = tuple(base[max_r - r:] for r in in_ranks)
            node = ShapeProbe(
                out_shape=tuple(range(2, 2 + ro)) if ro is not None else (),
                axis=axis,
                axes=axes,
                dims_raw=dims_raw or {},
                inputs_obj=tuple(
                    _Ref(src=ShapeProbe(out_shape=sh)) for sh in in_shapes
                ),
            )
            return node, in_shapes

        forms = spec.declared_forms
        if forms:
            rank_tuples = [tuple(len(t) for t in form) for form in forms]
        elif spec.shape_kind is ShapeKind.SOURCE:
            rank_tuples = [()]
        elif spec.shape_kind is ShapeKind.PERMUTE:
            rank_tuples = [(len(spec.permute_to),) if spec.permute_to else (3,)]
        elif spec.shape_kind in (
            ShapeKind.BROADCAST, ShapeKind.CONTRACT, ShapeKind.AXIS_CONCAT,
        ):
            rank_tuples = [(3, 3)]
        else:
            rank_tuples = [(3,)]

        diverged = False
        probed = 0
        for ir in rank_tuples:
            axes = None
            if spec.shape_kind is ShapeKind.PERMUTE and not spec.permute_to and ir:
                axes = tuple(reversed(range(ir[0])))
            configs = [
                {"axis": None, "axes": axes, "dims_raw": None},
                {"axis": 0, "axes": axes, "dims_raw": None},
            ]
            if (spec.call_site_dims_contract is not None
                    and spec.call_site_dims_contract({"start": 1}) is None):
                configs.append({"axis": None, "axes": axes, "dims_raw": {"start": 1}})
            for cfg in configs:
                p0, in_shapes = _make_probe(ir, None, **cfg)
                ro = rank_out(spec, p0, ir)
                if ro is None:
                    continue
                node, _ = _make_probe(ir, ro, **cfg)
                derived_dm = _derive_dim_map(
                    spec, node, ro, in_ranks=ir, in_shapes=in_shapes,
                )
                r_in0 = ir[0] if ir else 0
                try:
                    hand_dm = tuple(hand_fn(node, r_in0, ro))
                except Exception as exc:
                    return (
                        False,
                        f"{spec.name!r} hand map raised {exc!r} on valid probe "
                        f"ir={ir}, ro={ro}, cfg={cfg}",
                    )
                if len(hand_dm) != ro:
                    return (
                        False,
                        f"{spec.name!r} hand map returned {len(hand_dm)} dims "
                        f"for valid rank_out={ro} (ir={ir}, cfg={cfg})",
                    )
                probed += 1
                if derived_dm is None or not _is_redundant_or_single_rep(hand_dm, derived_dm):
                    diverged = True
        if probed == 0:
            return False, f"{spec.name!r} had no valid rank_out probe"
        if not diverged:
            return (
                False,
                f"{spec.name!r} sets dim_map_exceeds_templates=True but its "
                f"hand DimMap matched (or only dropped cross-input refs from) "
                f"full derivation on every valid probe",
            )
        return True, ""

    def test_every_dim_map_exceeds_templates_op_diverges_from_template_derivation(self):
        """`dim_map_exceeds_templates` is falsifiable: every op that declares
        it must genuinely diverge from the full `_derive_dim_map` path on a
        valid probe (not merely drop cross-input refs or exploit a bogus rank),
        so a redundant or degraded hand map cannot hide behind the flag."""
        from backend.arch.axis_propagation import _EXPLICIT_DM
        from backend.arch.ops import OP_REGISTRY

        flagged = [
            (name, spec) for name, spec in sorted(OP_REGISTRY.items())
            if spec.dim_map_exceeds_templates
        ]
        self.assertTrue(flagged)
        for name, spec in flagged:
            ok, detail = self._probe_exceeds_derivation(spec, _EXPLICIT_DM[name])
            self.assertTrue(ok, detail)

    def test_dim_map_exceeds_templates_falsification_gate_rejects_mutations(self):
        """Negative mutation self-test of the falsification gate itself:
        wrapping `linear`, `add`, `embedding`, `permute`, `transpose`, or a
        single-representative degraded copy of a multi-input op with
        `dim_map_exceeds_templates=True` must ALL be rejected by the gate."""
        from dataclasses import replace

        from backend.arch.axis_propagation import DimSource, _derive_dim_map
        from backend.arch.ops import OP_REGISTRY

        def _real_derived_hand(spec):
            def _fn(node, r_in0, ro):
                del r_in0
                in_shapes = tuple(ref.src.out_shape for ref in node.inputs_obj)
                in_ranks = tuple(len(sh) for sh in in_shapes)
                dm = _derive_dim_map(
                    spec, node, ro, in_ranks=in_ranks, in_shapes=in_shapes,
                )
                assert dm is not None
                return list(dm)
            return _fn

        def _single_rep_degraded_hand(spec):
            real_fn = _real_derived_hand(spec)
            def _fn(node, r_in0, ro):
                return [
                    DimSource(s.kind, s.refs[:1], s.part, s.dim_key)
                    if s.kind in ("from", "select", "concat", "broadcast")
                    and len(s.refs) > 1
                    else s
                    for s in real_fn(node, r_in0, ro)
                ]
            return _fn

        for op_name in ("linear", "add", "embedding", "permute", "transpose"):
            mutated = replace(OP_REGISTRY[op_name], dim_map_exceeds_templates=True)
            ok, detail = self._probe_exceeds_derivation(
                mutated, _real_derived_hand(mutated),
            )
            self.assertFalse(
                ok,
                f"falsification gate failed to reject redundant {op_name!r}",
            )
            self.assertIn("dim_map_exceeds_templates", detail)

        for op_name in ("attention_score", "swa_attention_apply", "unpad"):
            mutated = replace(OP_REGISTRY[op_name], dim_map_exceeds_templates=True)
            ok, detail = self._probe_exceeds_derivation(
                mutated, _single_rep_degraded_hand(mutated),
            )
            self.assertFalse(
                ok,
                f"falsification gate failed to reject single-rep copy of {op_name!r}",
            )
            self.assertIn("cross-input refs", detail)

        # Also reject a non-first single-representative copy (e.g. old
        # `_dm_copy_input(2)` on `gated_delta_rule`) and a wrong-length map.
        gdr = replace(OP_REGISTRY["gated_delta_rule"], dim_map_exceeds_templates=True)
        ok_gdr, _ = self._probe_exceeds_derivation(
            gdr,
            lambda node, r_in0, ro: [DimSource("from", ((2, j),)) for j in range(ro)],
        )
        self.assertFalse(
            ok_gdr,
            "falsification gate failed to reject single-input copy of gated_delta_rule",
        )

        bad_len = replace(OP_REGISTRY["embedding"], dim_map_exceeds_templates=True)
        ok_len, detail_len = self._probe_exceeds_derivation(
            bad_len,
            lambda node, r_in0, ro: [DimSource("new")] * (ro + 1),
        )
        self.assertFalse(ok_len, "falsification gate failed to reject wrong-length hand map")
        self.assertIn("rank_out=", detail_len)

    def test_a_rule_that_binds_in_neither_direction_cannot_be_written(self):
        """The escape hatch, gone rather than guarded.

        A `Rule` is one predicate plus a `Bound`, both required, so "a rule
        that binds nowhere" is not a value this module can hold — the
        refusal is the language's, which is one fewer check to keep.
        """
        from backend.arch.op_names import Bound, Rule

        with self.assertRaises(TypeError):
            Rule("absence is fine, trust me")
        with self.assertRaises(TypeError):
            Rule("no second predicate slot", lambda n, s: True, Bound.AT_LEAST,
                 upper=lambda n, s: True)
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
