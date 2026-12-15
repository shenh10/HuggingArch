"""Gates for phase 1b: the tagged axis_use registry must agree with
`couples_on` exactly (custom ops included — the gate-equals-implementation
discipline), and every dispatch graph in the corpus must satisfy the three
routed-zone rules that replaced the route state machine. Synthetic
violations prove each rule can actually fire, and the full classification
is pinned verbatim: a drift is a design change and fails here first."""
from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.ops import OP_REGISTRY
from backend.arch.layout import axis_use as au
from backend.arch.shape_node import ShapeProbe, _Ref as _ShapeRef
from backend.arch.layout.zone import (
    graph_boundary, iter_component_graphs, validate_dispatch_region)
from tools.corpus_pins.checks.route_zone import graph_violations
from tools.corpus_pins.pins.route_components import ROUTE_COMPONENTS

ARCH_ROOT = PROJECT_ROOT / "backend" / "arch"


def _custom_declarations():
    """(source, name) -> (CustomOpSpec, OpSpec) for every custom op the YAML
    corpus declares. Parse failures raise: a gate that skips is no gate."""
    from backend.arch.schema.custom_ops import CustomOpSpec
    found = {}
    for pattern in ("*.yaml", "*.yml"):
        for path in sorted(ARCH_ROOT.rglob(pattern)):
            doc = yaml.safe_load(path.read_text())
            if not isinstance(doc, dict):
                continue
            for name, raw in (doc.get("custom_ops") or {}).items():
                cop = CustomOpSpec(**raw)
                found[(str(path.relative_to(ARCH_ROOT)), name)] = (cop, cop)
    return found

#: The route-component census, pinned as RELATIVE PATHS — a bare count
#: lets an addition and a removal cancel; same-named files in different
#: directories must not collapse. Pin P6, `tests/golden/pins/route_components.json`.
ROUTE_COMPONENT_FILES = set(ROUTE_COMPONENTS.load())

#: (op, axis) -> (category, param, plan), pinned verbatim.
SNAPSHOT = {'attention_apply': {'s_kv': ('contract',
                              'online_attention',
                              'attention_kernel'),
                     's_query': ('separable', '', 'attention_kernel')},
 'attention_score': {'d_head': ('contract', 'sum', ''),
                     's_kv': ('separable', '', 'attention_kernel'),
                     's_query': ('separable', '', 'attention_kernel')},
 'attention_score_unscaled': {'d_head': ('contract', 'sum', ''),
                              's_kv': ('separable', '', 'attention_kernel'),
                              's_query': ('separable', '', 'attention_kernel')},
 'attn_res_combine': {'Sar': ('normalize', 'softmax', ''),
                      'd_model': ('contract', 'sum', '')},
 'combine': {'n_expert_copies': ('route', '', ''), 'M': ('route', '', '')},
 'conv1d': {'C_in': ('contract', 'sum', ''),
            's_ctx': ('window', 'kernel_size-1 halo', '')},
 'conv2d': {'C_in': ('contract', 'sum', ''),
            's_ctx': ('window', 'kernel window halo', '')},
 'dsa_attention_apply': {'s_kv': ('contract',
                                  'online_attention',
                                  'attention_kernel'),
                         's_query': ('separable', '', 'attention_kernel')},
 'dsa_attention_score': {'d_head': ('contract', 'sum', ''),
                         's_kv': ('separable', '', 'attention_kernel'),
                         's_query': ('separable', '', 'attention_kernel')},
 'dsa_softmax': {'s_kv': ('normalize', 'softmax', 'attention_kernel')},
 'dsa_topk_mask': {'s_kv': ('normalize', 'topk', 'attention_kernel')},
 'embedding': {'n_vocab': ('contract', 'sum', '')},
 'gated_delta_rule': {'d_lin_k_head': ('recurrent', '', ''),
                      's_ctx': ('recurrent', '', '')},
 'gather': {'in': ('route', '', '')},
 'group_max': {'in': ('contract', 'group_max', '')},
 'group_mask_apply': {'in': ('route', '', ''),
                      'n_groups_active': ('route', '', '')},
 'group_top2_sum': {'in': ('contract', 'top2_sum', '')},
 'hash_embedding': {'n_vocab': ('contract', 'sum', '')},
 'hash_route': {'n_vocab': ('route', '', '')},
 'hc_mix': {'n_hidden_copies': ('contract', 'sum', '')},
 'hc_split_sinkhorn': {'d_hc_mix': ('normalize', 'sinkhorn', '')},
 'token_sample': {'n_vocab': ('normalize', 'sample', '')},
 'indexer_logits': {'d_indexer_head': ('contract', 'sum', ''),
                    'n_indexer_heads': ('contract', 'sum', ''),
                    's_kv': ('separable', '', 'attention_kernel'),
                    's_query': ('separable', '', 'attention_kernel')},
 'l2norm': {'dim': ('normalize', 'l2', '')},
 'hadamard_transform': {'dim': ('normalize', 'hadamard', '')},
 'layernorm': {'dim': ('normalize', 'mean_var', '')},
 'linear': {'in': ('contract', 'sum', '')},
 'linear_external_weight': {'in': ('contract', 'sum', '')},
 'linear_param': {'in': ('contract', 'sum', '')},
 'mamba2_scan': {'d_ssm_state': ('recurrent', '', ''),
                 's_ctx': ('recurrent', '', '')},
 'mrope': {'dim': ('window', 'pairing dim/2', '')},
 'normalize_sum_one': {'in': ('normalize', 'sum', '')},
 'per_head_linear': {'in': ('contract', 'sum', '')},
 'permute': {'B': ('route', '', ''), 's_ctx': ('route', '', '')},
 'quantise_activation': {'dim': ('normalize', 'amax', '')},
 'rmsnorm': {'dim': ('normalize', 'rms', '')},
 'rmsnorm_one_plus': {'dim': ('normalize', 'rms', '')},
 'rmsnorm_unscaled': {'dim': ('normalize', 'rms', '')},
 'rope': {'dim': ('window', 'pairing dim/2', '')},
 'rope_2d': {'dim': ('window', 'pairing dim/2', '')},
 'rope_emb': {'dim': ('window', 'pairing dim/2', '')},
 'rope_emb_inverse': {'dim': ('window', 'pairing dim/2', '')},
 'xdrope': {'dim': ('window', 'pairing dim/2', '')},
 'kv_cache_view': {'s_in': ('window', 's_kv', '')},
 'learned_query_attn_res': {'Sar': ('normalize', 'softmax', ''),
                            'd_model': ('contract', 'sum', '')},
 'sliding_window_kv': {'s_in': ('window', 's_window', '')},
 'softmax': {'s_kv': ('normalize', 'softmax', 'attention_kernel')},
 'softmax_act': {'dim': ('normalize', 'softmax', '')},
 'softmax_with_sink': {'s_kv': ('normalize',
                                 'softmax',
                                 'attention_kernel')},
 'sum_reduce': {'in': ('contract', 'sum', '')},
 'max_reduce': {'in': ('contract', 'max', '')},
 'swa_attention_apply': {'s_attend': ('contract',
                                      'online_attention',
                                      'attention_kernel'),
                         's_kv': ('contract',
                                  'online_attention',
                                  'attention_kernel'),
                         's_query': ('separable', '', 'attention_kernel')},
 'swa_attention_score': {'d_head': ('contract', 'sum', ''),
                         's_kv': ('window', 's_window', 'attention_kernel'),
                         's_query': ('separable', '', 'attention_kernel')},
 'swa_softmax': {'s_attend': ('normalize', 'softmax', 'attention_kernel')},
 'swa_softmax_key0_bias': {'s_attend': ('normalize',
                                    'softmax',
                                    'attention_kernel')},
 'swa_softmax_with_sink': {'s_attend': ('normalize',
                                    'softmax',
                                    'attention_kernel')},
 'token_sink_softmax': {'s_attend': ('normalize',
                                     'softmax',
                                     'attention_kernel')},
 'relative_distance_bias': {'in': ('route', '', ''),
                            's_attend': ('separable', '', 'attention_kernel'),
                            's_query': ('separable', '', 'attention_kernel')},
 'reuse_target_topk_indices': {'in': ('route', '', ''),
                               'target_rows': ('route', '', '')},
 'topk': {'in': ('normalize', 'topk', '')}}

#: Same pin for the spec-scoped custom ops.
CUSTOM_SNAPSHOT = {'dynamic_tap_short_conv': {'s_ctx': ('recurrent', '', '')},
 'gla_simple_recurrence': {'d_head': ('recurrent', '', ''),
                           's_ctx': ('recurrent', '', '')},
 'mxfp4_fused_linear': {'In': ('contract', 'sum', '')},
 'packed_expert_linear': {'In': ('contract', 'sum', '')},
 'packed_quant_expert_linear': {'In_logical // pack': ('contract', 'sum', '')},
 'rel_logits_contract': {'d_rel_logits': ('contract', 'sum', '')}}


class TestAxisUseGate(unittest.TestCase):
    def test_registry_matches_couples_on_exactly(self):
        self.assertEqual(au.registry_violations(OP_REGISTRY), [])

    def test_every_custom_op_is_declared_and_tagged(self):
        # Scan the YAML source of truth — BOTH extensions, parse failures
        # RAISE (a gate that skips its inputs is no gate), duplicates
        # across sources are detected by (source, op). The tags come from
        # the same declaration (`axis_use`, derived for the linear family),
        # so the only thing left to check is that they cover `couples_on`
        # exactly and that every declaration parses.
        found = _custom_declarations()
        names = [name for _, name in found]
        self.assertEqual(len(names), len(set(names)),
                         "same custom op declared in two sources — the "
                         "gate must see every declaration separately")
        self.assertGreaterEqual(len(found), 3)
        for (src, name), (cop, spec) in sorted(found.items()):
            tagged = au.custom_axis_use(spec)
            self.assertTrue(tagged or not cop.couples_on,
                            f"custom op {name} in {src} couples but tags nothing")
            self.assertEqual(set(tagged), set(cop.couples_on),
                             f"custom op {name}: tags vs couples_on differ")

    def test_categories_are_closed_and_parameterized(self):
        custom = {name: au.custom_axis_use(spec)
                  for (_, name), (_, spec) in _custom_declarations().items()}
        for table in (au.AXIS_USE, custom):
            for op, axes in table.items():
                for axis, use in axes.items():
                    self.assertIn(use.category, au.CATEGORIES)
                    if use.category in (au.CONTRACT, au.NORMALIZE,
                                        au.WINDOW):
                        self.assertTrue(use.param, f"{op}.{axis}")

    def test_explicit_separable_carries_its_justification(self):
        for op, axes in au.AXIS_USE.items():
            for axis, use in axes.items():
                if use.category == au.SEPARABLE:
                    self.assertTrue(use.note, f"{op}.{axis}: bare separable")
                    self.assertTrue(use.plan, f"{op}.{axis}: a separable "
                                    "coupling must name its owning plan")

    def test_produces_partial_is_structural(self):
        # The generic sharded-contract -> Partial rule is answered by the
        # type, not by prose: exotic statistics and plan-owned axes say no.
        self.assertTrue(au.AXIS_USE["linear"]["in"].admits_deferred_reduction)
        self.assertTrue(au.AXIS_USE["embedding"]["n_vocab"].admits_deferred_reduction)
        self.assertFalse(
            au.AXIS_USE["group_top2_sum"]["in"].admits_deferred_reduction)
        self.assertFalse(
            au.AXIS_USE["attention_apply"]["s_kv"].admits_deferred_reduction)
        self.assertFalse(au.AXIS_USE["topk"]["in"].admits_deferred_reduction)
        self.assertFalse(
            au.AXIS_USE["swa_attention_apply"]["s_kv"].admits_deferred_reduction)
        # normalize axes whose online form exists carry the owning plan —
        # machine-readable eligibility, not prose.
        for op in ("softmax", "softmax_with_sink", "dsa_softmax", "swa_softmax",
                   "swa_softmax_with_sink", "swa_softmax_key0_bias"):
            axis = next(iter(au.AXIS_USE[op]))
            self.assertEqual(au.AXIS_USE[op][axis].plan, "attention_kernel",
                             op)

    def test_geometry_exemption_is_exact(self):
        for op in au.GEOMETRY_OPS:
            self.assertIn(op, OP_REGISTRY)
            self.assertNotIn(op, au.AXIS_USE)

    def test_gate_rejects_empty_tag_and_geometry_drift(self):
        class FakeSpec:
            layout_family = None

            def __init__(self, couples):
                self.couples_on = couples
        fake = {op: FakeSpec(tuple(au.AXIS_USE[op])) for op in au.AXIS_USE}
        fake["silu"] = FakeSpec(())
        au.AXIS_USE["silu"] = {}
        try:
            self.assertTrue(any("silu" in v
                                for v in au.registry_violations(fake)))
        finally:
            del au.AXIS_USE["silu"]
        fake2 = dict(fake)
        fake2["concat"] = FakeSpec(("in_a", "in_b", "smuggled"))
        self.assertTrue(any("geometry couples_on drifted" in v
                            for v in au.registry_violations(fake2)))

    def test_classification_snapshot(self):
        custom = {name: au.custom_axis_use(spec)
                  for (_, name), (_, spec) in _custom_declarations().items()}
        for table, snap in ((au.AXIS_USE, SNAPSHOT),
                            (custom, CUSTOM_SNAPSHOT)):
            actual = {op: {ax: (u.category, u.param, u.plan)
                           for ax, u in axes.items()}
                      for op, axes in table.items()}
            self.assertEqual(actual, snap)


class _RecordingRule:
    """Records which axes a handler asked to hold whole.

    `LayoutPropagation.whole_axis` raises `NotImplementedError` for a
    plan-owned axis that is actually sharded, so a handler that asks for one
    is loud rather than wrong. What is NOT loud is the opposite mistake —
    passing a non-plan coupled axis straight through — which is why the
    selection itself is what these pin.
    """

    def __init__(self):
        self.held = []

    def whole_axis(self, node, state, index, use=None, what=""):
        self.held.append(index)
        return state

    def replicated(self):
        raise AssertionError("not needed by hold_coupled_whole")


class _State:
    def __init__(self, rank):
        self.layout = tuple(range(rank))


@dataclass(frozen=True)
class _OpNode(ShapeProbe):
    """A `ShapeProbe` that also carries its op — `ShapeProbe` deliberately
    does not, since resolving a name belongs to the side that has the op, but
    `coupled_axes` is given the node and reads both."""

    op: str = ""
    display_path: str = ""


class TestHoldCoupledWhole(unittest.TestCase):
    """Which coupled axes a gather holds whole, and which belong to a plan.

    Measured case (Inkling-2-Small's windowed layer at cp=2 under `ulysses`):
    a head repartition moves the score matrix's cut off the query rows at the
    kernel's entry, so a bias that held — or passed through — its own query
    cut would hand the `add` two layouts that do not tile. The pairing axes
    are the attention plan's to place; only the gathered distance axis is the
    handler's.
    """

    def _node(self, op, rank):
        return _OpNode(
            op=op, display_path=f"<test>.{op}",
            out_shape=tuple(range(rank)),
            inputs_obj=(_ShapeRef(src=ShapeProbe(
                out_shape=tuple(range(rank)))),))

    def test_bias_holds_only_the_gathered_axis(self):
        rule = _RecordingRule()
        node = self._node("relative_distance_bias", 4)
        au.hold_coupled_whole(rule, node, _State(4), "indexed over", (4,))
        # labels ('B', 'n_heads', 's_query', 'in'): `s_query` is the score
        # matrix's pairing axis and plan-owned, `in` is the gathered profile.
        self.assertEqual(rule.held, [3])

    def test_index_builder_holds_both_of_its_coupled_axes(self):
        rule = _RecordingRule()
        node = self._node("reuse_target_topk_indices", 3)
        au.hold_coupled_whole(rule, node, _State(3), "indexed over", (3,))
        # labels ('B', 'target_rows', 'in'): neither is a plan's, so both the
        # streamed state axis and the arithmetic index axis arrive whole.
        self.assertEqual(rule.held, [1, 2])

    def test_a_rank_no_signature_describes_is_refused(self):
        rule = _RecordingRule()
        node = self._node("relative_distance_bias", 3)
        with self.assertRaisesRegex(ValueError, "no signature of"):
            au.hold_coupled_whole(rule, node, _State(3), "indexed over",
                                  (3,))
        self.assertEqual(rule.held, [])


class TestPlanSeam(unittest.TestCase):
    """Which operands the attention kernel plan places, read off the ops.

    Measured on Inkling-2-Small at tp=2 and tp=8 with cp=2 (`ulysses`,
    prefill): the bias arrived cut `Block(tp)` on heads against a score cut
    `Product(tp, cp)`, and the `add` refused the model — "alignment law
    violated on broadcast output axis 1". Naming the kernel's own score/apply
    ports here, as a roster, is what left a second producer of the same score
    matrix outside the seam law.
    """

    def _node(self, op, rank, ports=1):
        return _OpNode(
            op=op, display_path=f"<test>.{op}",
            out_shape=tuple(range(rank)),
            inputs_obj=tuple(
                _ShapeRef(src=ShapeProbe(out_shape=tuple(range(rank))))
                for _ in range(ports)))

    def _seam(self, op, index, rank=4, ports=1):
        return au.plan_seam(
            self._node(op, rank, ports), index, au.ATTENTION_KERNEL)

    def test_a_second_producer_of_the_score_crosses_the_same_seam(self):
        # `[B, n_heads, s_query, in]`: free heads, query rows the plan cuts.
        # gather False = those rows are a query length, so they must DIVIDE
        # the sequence degree rather than gather.
        self.assertEqual(self._seam("relative_distance_bias", 0),
                         au.Seam(1, 2, False))

    def test_the_kernels_own_operands_answer_as_they_always_did(self):
        self.assertEqual(self._seam("attention_score", 0, ports=2),
                         au.Seam(1, 2, False))
        self.assertEqual(self._seam("attention_score", 1, ports=2),
                         au.Seam(1, 2, True))
        self.assertEqual(self._seam("attention_apply", 1, ports=2),
                         au.Seam(1, 2, True))
        # A windowed score's keys are the plan's too: the window says WHICH
        # keys a query attends, not who holds them.
        self.assertEqual(self._seam("swa_attention_score", 1, ports=2),
                         au.Seam(1, 2, True))

    def test_a_transposed_operand_states_its_own_two_axes(self):
        # The per-token sink is `[B, s_query, n_heads]` — heads and rows the
        # other way round from the kernel's own `[B, H, rows, D]`. Located
        # from the dim registry's kinds, its seam is axis 2 over axis 1; a
        # reader holding the kernel's order instead read "no seam" and the
        # law was left replicating the whole sink, one all_gather of the head
        # cut that no rank needs.
        self.assertEqual(self._seam("token_sink_softmax", 1, ports=2),
                         au.Seam(2, 1, False))

    def test_the_plans_own_joint_output_crosses_nothing(self):
        # An apply's score matrix carries TWO sequence axes — queries by
        # keys — so it is the plan's own joint output and arrives already
        # interior; asking it to enter would price an exchange that does not
        # happen.
        self.assertIsNone(self._seam("attention_apply", 0, ports=2))

    def test_an_op_that_contracts_its_heads_has_none_to_repartition(self):
        # The DSA indexer weights its heads together. Reading its rows alone
        # would make its 64 indexer heads a divisibility constraint on the
        # sequence degree, which cut DeepSeek-V3.2's legal ulysses degrees
        # from 128 to 64 while the walk never repartitions that node at all.
        self.assertIsNone(self._seam("indexer_logits", 0, ports=3))

    def test_a_softmax_passes_its_rows_through(self):
        # A sink softmax's first operand is the score matrix itself, queries
        # by keys, so it crosses nothing for the same reason an apply's does.
        self.assertIsNone(self._seam("token_sink_softmax", 0, ports=2))

    def test_an_op_outside_the_plan_has_no_seam(self):
        self.assertIsNone(self._seam("rmsnorm", 0))


class TestRecurrenceDeclarationsReachTheirLaw(unittest.TestCase):
    """An op declaring `carries_recurrent_state` must be placed by the law
    that reads it.

    The registration gate pairs the declaration with its `recurrent` axis
    tags, but nothing paired either with the LAW: a draft index builder
    declared both halves and was laid out by `geometry.index_gather`, which
    reads only `AxisUse.plan`. The declaration bought no layout and only an
    obligation on the spec that ran it.
    """

    def test_every_recurrence_is_handled_by_the_recurrent_family(self):
        from backend.arch.layout.propagation import _HANDLERS
        for name, spec in sorted(OP_REGISTRY.items()):
            if not spec.carries_recurrent_state:
                continue
            handler = _HANDLERS.get(name)
            self.assertIsNotNone(handler, name)
            self.assertEqual(
                handler.__module__, "backend.arch.layout.recurrent",
                f"{name} declares `carries_recurrent_state` but is placed by "
                f"{handler.__module__}, which never reads it")


class TestRoutedZoneCorpus(unittest.TestCase):
    def test_every_dispatch_graph_in_corpus_is_zone_clean(self):
        violations = graph_violations(iter_component_graphs(ARCH_ROOT))
        self.assertEqual(violations, [])
        self.assertEqual(set(ROUTE_COMPONENTS.measure_all()), ROUTE_COMPONENT_FILES)


class TestRoutedZoneRulesFire(unittest.TestCase):
    def _clean(self):
        return {
            "gate": {"op": "router_softmax_topk", "in": "x"},
            "permute": {"op": "permute", "in": ["x", "gate"]},
            "experts": {"op": "swiglu_ffn", "in": "permute"},
            "combine": {"op": "combine", "in": ["experts", "gate"]},
            "shared": {"op": "swiglu_ffn", "in": "x"},
            "moe_out": {"op": "add", "in": ["combine", "shared"]},
        }

    def test_clean_graph_passes(self):
        self.assertEqual(validate_dispatch_region(self._clean(), ("moe_out",)),
                         [])

    def test_r1_mismatched_routing_operand_fires(self):
        g = self._clean()
        g["gate2"] = {"op": "router_softmax_topk", "in": "x"}
        g["combine"] = {"op": "combine", "in": ["experts", "gate2"]}
        self.assertTrue(any("same routing SSA operand" in v
                            for v in validate_dispatch_region(g, ())))

    def test_r1_extra_or_smuggled_operand_fires(self):
        g = self._clean()
        g["combine"] = {"op": "combine", "in": ["experts", "gate",
                                                "experts"]}
        self.assertTrue(any("exactly" in v
                            for v in validate_dispatch_region(g, ())))
        g2 = self._clean()
        g2["combine"] = {"op": "combine", "in": ["experts", "permute"]}
        self.assertTrue(any("same routing SSA operand" in v
                            for v in validate_dispatch_region(g2, ())))

    def test_unrelated_combine_is_not_a_pair(self):
        g = self._clean()
        g["combine"] = {"op": "combine", "in": ["shared", "gate"]}
        self.assertTrue(any("does not bracket" in v
                            for v in validate_dispatch_region(g, ())))

    def test_r2_outside_token_tensor_into_zone_fires(self):
        g = self._clean()
        g["experts"] = {"op": "swiglu_ffn", "in": ["permute", "x"]}
        self.assertTrue(any("outside the routed zone" in v
                            for v in validate_dispatch_region(g, ())))

    def test_r2_name_disguise_does_not_pass(self):
        g = self._clean()
        g["x.weight"] = {"op": "add", "in": "x"}
        g["experts"] = {"op": "swiglu_ffn", "in": ["permute", "x.weight"]}
        self.assertTrue(any("outside the routed zone" in v
                            for v in validate_dispatch_region(g, ())))

    def test_r2_parameters_are_welcome_inside(self):
        g = self._clean()
        g["experts.bias"] = {"op": "parameter_vector", "dim": "d"}
        g["experts"] = {"op": "swiglu_ffn",
                        "in": ["permute", "experts.bias"]}
        self.assertEqual(validate_dispatch_region(g, ("moe_out",)), [])

    def test_escape_by_mixing_is_r2(self):
        g = self._clean()
        g["leak"] = {"op": "add", "in": ["experts", "x"]}
        self.assertTrue(any("outside the routed zone" in v
                            for v in validate_dispatch_region(g, ())))

    def test_escape_by_flow_through_taints_the_boundary(self):
        g = self._clean()
        g["moe_out"] = {"op": "add", "in": ["experts", "shared"]}
        self.assertTrue(any("must exit through combine" in v
                            for v in validate_dispatch_region(g, ("moe_out",))))

    def test_dispatch_output_is_itself_routed(self):
        # The dispatch's own output IS routed rows: exposing it (or one of
        # its ports) as any boundary tensor escapes combine.
        g = self._clean()
        for boundary in (("permute",), ("permute.some_port",)):
            r = validate_dispatch_region(g, boundary)
            self.assertTrue(any("must exit through combine" in v for v in r),
                            boundary)

    def test_boundary_maps_and_cache_entries_are_producer_refs(self):
        # stream_out / secondary_outputs are alias -> ref maps and cache
        # entries are persistent endpoints: a zone tensor in any of them
        # escapes.
        g = self._clean()
        doc = {"graph": g, "outputs": ["moe_out"],
               "stream_out": {"alias": "experts"},
               "cache": {"entries": ["moe_out", {"node": "experts"}]}}
        boundary = graph_boundary(doc)
        self.assertIn("experts", boundary)
        r = validate_dispatch_region(g, boundary)
        self.assertTrue(any("must exit through combine" in v for v in r))

    def test_zone_derives_boundary_keys_from_block_graph_schema(self):
        """`zone.py` derives boundary-exit keys from `BlockGraph` field markers
        (no handwritten `BOUNDARY_KEYS` tuple), and escaping through any
        marked exit field is caught by `validate_dispatch_region`."""
        from backend.arch.layout import zone as zone_mod
        from backend.arch.schema import BLOCK_GRAPH_OUTPUT_KEYS, BlockGraph

        self.assertFalse(hasattr(zone_mod, "BOUNDARY_KEYS"))
        self.assertEqual(
            BLOCK_GRAPH_OUTPUT_KEYS, BlockGraph.boundary_output_fields()
        )
        g = self._clean()
        for key in BLOCK_GRAPH_OUTPUT_KEYS:
            with self.subTest(key=key):
                payload = ["experts"] if key == "outputs" else {"alias": "experts"}
                doc = {"graph": g, key: payload}
                boundary = graph_boundary(doc)
                self.assertIn("experts", boundary)
                violations = validate_dispatch_region(g, boundary)
                self.assertTrue(
                    any("must exit through combine" in v for v in violations),
                    violations,
                )

    def test_dead_routed_branch_fires(self):
        g = self._clean()
        g["dead"] = {"op": "silu", "in": "experts"}
        self.assertTrue(any("never reaches combine" in v
                            for v in validate_dispatch_region(g, ("moe_out",))))

    def test_port_references_resolve_to_their_producer(self):
        g = self._clean()
        g["tap"] = {"op": "add", "in": "experts.partial_port"}
        r = validate_dispatch_region(g, ("tap",))
        self.assertTrue(any("must exit through combine" in v for v in r), r)

    def test_nested_pairs_are_loud_not_guessed(self):
        g = self._clean()
        g["permute2"] = {"op": "permute", "in": ["combine", "gate"]}
        g["combine2"] = {"op": "combine", "in": ["permute2", "gate"]}
        r = validate_dispatch_region(g, ())
        self.assertEqual(len(r), 1)
        self.assertIn("nested routing", r[0])


if __name__ == "__main__":
    unittest.main()
