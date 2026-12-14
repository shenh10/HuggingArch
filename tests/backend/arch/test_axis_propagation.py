"""Axis-identity transfer — positional sharding map per op (DimMap analogue).

Falsification: each op kind must move a sharded axis to the correct OUTPUT
position (or drop it on contraction), tracked by POSITION so a concretized head
axis (`64` not `N`) behaves identically. A wrong permutation, split slot, or
contraction handling breaks a specific case.

Engine: backend/inference/axis_propagation.axis_transfer.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.axis_propagation import (
    axis_transfer,
    dim_map,
    edge_consistency_errors,
    rank_out,
    shape_consistency_errors,
)
from backend.arch.eval.dim import Dim, value_of
from backend.arch.shape_node import ShapeProbe, _Ref as _ShapeRef


def _values(shape):
    return tuple(int(value_of(axis)) for axis in shape)


def _evaluated_rows(result):
    """Primitive graph nodes joined to their semantic Shape layer by UID."""
    analysis = result.analysis
    for node in analysis.program.nodes():
        shape = analysis.shapes.values.get(node.uid)
        if shape is None or shape.out is None:
            continue
        out = [int(value_of(axis)) for axis in shape.out]
        ins = [
            [int(value_of(axis)) for axis in dims]
            for dims in shape.ins
        ]
        yield (
            node.aggregation_id,
            node,
            ins,
            out,
            analysis.node_dims.values.get(node.uid) or node.dims or None,
        )


def _Src(rank):
    return ShapeProbe(out_shape=tuple(range(rank)))


def _Ref(rank):
    return _ShapeRef(src=_Src(rank))


def _Node(rank_out, axes=None, axis=None, in_ranks=(), dims_raw=None,
          shape=None):
    """Minimal ShapeNode stand-in: an output rank (or an explicit `shape`
    override), optional permute axes / replace axis, input ranks (for the
    explicit / arity-sensitive kinds), and optional declared factor names."""
    return ShapeProbe(
        out_shape=tuple(range(rank_out)) if shape is None else shape,
        axes=axes, axis=axis, dims_raw=dims_raw or {},
        inputs_obj=tuple(_Ref(r) for r in in_ranks))


class TestAxisTransfer(unittest.TestCase):
    def test_preserve_identity(self):
        n = _Node(4, in_ranks=(4,))
        self.assertEqual(axis_transfer("rmsnorm", n, 1), 1)
        self.assertEqual(axis_transfer("softmax", n, 1), 1)

    def test_permute_follows_axes(self):
        # transpose [0,2,1,3]: out[j] comes from in[axes[j]]; input axis 2 lands
        # at output 1, input 1 at output 2.
        n = _Node(4, axes=[0, 2, 1, 3], in_ranks=(4,))
        self.assertEqual(axis_transfer("transpose", n, 2), 1)
        self.assertEqual(axis_transfer("transpose", n, 1), 2)

    def test_contract_drops_K_keeps_batch(self):
        # attention_apply: [B,N,Sq,Lq]·[B,N,Lq,D] → [B,N,Sq,D]. Head N (1) passes;
        # the last axis of operand 0 (Lq, contracted) is dropped.
        n = _Node(4, in_ranks=(4, 4))
        self.assertEqual(axis_transfer("attention_apply", n, 1), 1)
        self.assertIsNone(axis_transfer("attention_apply", n, 3))

    def test_axis_replace_drops_feature(self):
        # linear [B,S,in] → [B,S,out]: the last (feature) axis is rewritten — an
        # input shard on it (row-parallel) does not survive as the same axis.
        n = _Node(3, in_ranks=(3,))
        self.assertIsNone(axis_transfer("linear", n, 2))
        self.assertEqual(axis_transfer("linear", n, 1), 1)

    def test_view_split_feature_to_head_count(self):
        # [B,S,feat] → [B,S,N,D]: feature (last in) → head count N (rank_out-2).
        n = _Node(4, axis=-1, in_ranks=(3,))
        self.assertEqual(axis_transfer("view_split", n, 2), 2)  # → N slot
        self.assertEqual(axis_transfer("view_split", n, 0), 0)

    def test_view_merge_head_to_feature(self):
        # [B,S,N,D] → [B,S,feat]: head N (rank_in-2) → merged feature (last out).
        n = _Node(3, in_ranks=(4,))
        self.assertEqual(axis_transfer("view_merge", n, 2), 2)

    def test_attention_score_head_passes_D_drops(self):
        # [B,N,Sq,D]·[B,N,Lq,D] → [B,N,Sq,Lq]: head N (1) passes; D (last) gone.
        n = _Node(4, in_ranks=(4, 4))
        self.assertEqual(axis_transfer("attention_score", n, 1), 1)
        self.assertIsNone(axis_transfer("attention_score", n, 3))

    def test_positional_not_symbolic(self):
        # The transfer never reads an axis symbol, so it is identical whether
        # the head axis is rendered N or a concrete 64 — only the rank matters.
        n = _Node(4, axes=[0, 2, 1, 3], in_ranks=(4,))
        # same call, no symbol anywhere — position 2 → 1 regardless of labels.
        self.assertEqual(axis_transfer("transpose", n, 2), 1)


class TestDimMapStructure(unittest.TestCase):
    def test_view_split_map(self):
        n = _Node(4, axis=-1, in_ranks=(3,))
        dm = dim_map("view_split", n)
        self.assertEqual([s.kind for s in dm], ["from", "from", "split", "split"])
        self.assertEqual(dm[2].part, 0)  # N (head count)
        self.assertEqual(dm[3].part, 1)  # D (per-head)

    def test_contract_map_last_from_input1(self):
        n = _Node(4, in_ranks=(4, 4))
        dm = dim_map("attention_apply", n)
        self.assertEqual(dm[-1].refs, ((1, 3),))  # N (out) from V's last dim

    def test_broadcast_inserts_one_new_axis_and_shifts_the_rest(self):
        n = _Node(4, axis=-2, in_ranks=(3,))
        dm = dim_map("broadcast", n)
        self.assertEqual(
            [(source.kind, source.refs) for source in dm],
            [
                ("from", ((0, 0),)),
                ("from", ((0, 1),)),
                ("new", ()),
                ("from", ((0, 2),)),
            ],
        )

    def test_elementwise_unit_axis_is_not_an_index_source(self):
        gate = ShapeProbe(out_shape=(Dim.symbol("gate", 1),))
        activation = ShapeProbe(out_shape=(
            Dim.symbol("B", 2),
            Dim.symbol("s_ctx", 8),
            Dim.symbol("d_model", 16),
        ))
        node = ShapeProbe(
            out_shape=activation.out_shape,
            inputs_obj=(
                _ShapeRef(src=gate, port=""),
                _ShapeRef(src=activation, port=""),
            ),
        )

        dm = dim_map("mul", node)

        self.assertEqual(dm[-1].refs, ((1, 2),))
        self.assertIsNone(axis_transfer("mul", node, 0, input_index=0))
        self.assertEqual(axis_transfer("mul", node, 2, input_index=1), 2)

    def test_dsa_score_last_axis_is_bound_s_kv(self):
        # Score writes a new last axis sized by the walk's `s_kv` (already
        # Min(s_kv, n_topk_keys)). That is not K's stored sequence.
        n = _Node(4, in_ranks=(4, 4))
        dm = dim_map("dsa_attention_score", n)
        self.assertEqual([s.kind for s in dm], ["from", "from", "from", "new"])
        self.assertEqual(dm[3].dim_key, "s_kv")
        self.assertEqual(axis_transfer("dsa_attention_score", n, 1), 1)
        self.assertEqual(dm[1].refs, ((0, 1),))

    def test_dsa_softmax_and_apply_keep_their_kinds(self):
        # Softmax is preserve; apply is contract. Neither invents a last axis.
        n_sm = _Node(4, in_ranks=(4,))
        dm_sm = dim_map("dsa_softmax", n_sm)
        self.assertEqual([s.kind for s in dm_sm], ["from", "from", "from", "from"])
        self.assertEqual(axis_transfer("dsa_softmax", n_sm, 1), 1)

        n_ap = _Node(4, in_ranks=(4, 4))
        dm_ap = dim_map("dsa_attention_apply", n_ap)
        self.assertEqual([s.kind for s in dm_ap], ["from", "from", "from", "from"])
        self.assertEqual(dm_ap[3].refs, ((1, 3),))
        self.assertEqual(axis_transfer("dsa_attention_apply", n_ap, 1), 1)

    def test_reuse_target_topk_resizes_both_rows_and_width(self):
        """A draft step's index builder re-sizes TWO axes of one operand.

        One row per draft query, not per target token, and a width the built
        list's rather than the snapshot's. Every axis-rewriting kind rewrites
        exactly one axis, so either axis coming back `from` means the rule
        collapsed to one of them and the draft rows would be read as the
        target's.
        """
        n = _Node(3, in_ranks=(3,))
        dm = dim_map("reuse_target_topk_indices", n)
        self.assertEqual([s.kind for s in dm], ["from", "new", "new"])
        self.assertEqual((dm[1].dim_key, dm[2].dim_key), ("draft_rows", "out"))
        self.assertEqual(dm[0].refs, ((0, 0),))
        self.assertEqual(rank_out("reuse_target_topk_indices", n, (3,)), 3)

    def test_relative_distance_bias_consumes_the_distance_axis(self):
        """The profile is gathered over at the query-key distance, so the
        distance axis does not survive: the output's last axis is the attended
        keys, a new axis, not the operand's."""
        n = _Node(4, in_ranks=(4,))
        dm = dim_map("relative_distance_bias", n)
        self.assertEqual([s.kind for s in dm], ["from", "from", "from", "new"])
        self.assertEqual(dm[3].dim_key, "s_attend")
        self.assertEqual(axis_transfer("relative_distance_bias", n, 2), 2)

    def test_token_sink_softmax_pairs_the_sink_by_label(self):
        """The sink arrives `[B, s_query, n_heads]` against a score matrix
        `[B, n_heads, s_query, s_attend]`, so heads and queries sit at
        TRANSPOSED positions. The co-placement law reads that pairing off the
        map; refs that follow position rather than label would co-place a
        rank's heads against another rank's queries.
        """
        n = _Node(4, in_ranks=(4, 3))
        dm = dim_map("token_sink_softmax", n)
        self.assertEqual([s.kind for s in dm], ["from", "from", "from", "from"])
        self.assertEqual(dm[0].refs, ((0, 0), (1, 0)))      # B  <-> B
        self.assertEqual(dm[1].refs, ((0, 1), (1, 2)))      # heads   <-> axis 2
        self.assertEqual(dm[2].refs, ((0, 2), (1, 1)))      # queries <-> axis 1
        self.assertEqual(dm[3].refs, ((0, 3),))             # the sink is spent

    def test_position_log_scale_preserves_every_axis(self):
        """The factor is built from the token's own position inside the same
        elementwise pass, so nothing is read from a second operand and no axis
        moves.

        What this pins is the ARITY and the per-position identity: the
        tempting alternative form — a source buffer of scales plus a `mul` —
        is a second operand, and that is what goes red here. A `preserve`
        op's `shape_out` is derived, not read, so it is documentation and
        this cannot speak for it.
        """
        n = _Node(4, in_ranks=(4,))
        dm = dim_map("position_log_scale", n)
        self.assertEqual([s.kind for s in dm], ["from", "from", "from", "from"])
        self.assertEqual([s.refs for s in dm],
                         [((0, 0),), ((0, 1),), ((0, 2),), ((0, 3),)])


class TestShapeConsistency(unittest.TestCase):
    """The dim-map's size relations must agree with resolved shapes — the
    cross-check the size-only compute_shape_out lacks."""

    def test_view_split_product_holds(self):
        # [B,S,384] → [B,S,3,128]: split parts 3*128 == 384. Consistent.
        n = _Node(4, axis=-1, in_ranks=(3,))
        self.assertEqual(
            shape_consistency_errors("view_split", n,
                                     [(1, 64, 384)], (1, 64, 3, 128)), [])

    def test_view_split_bad_product_flagged(self):
        # 3*128 = 384 != 999 → inconsistency caught.
        n = _Node(4, axis=-1, in_ranks=(3,))
        errs = shape_consistency_errors("view_split", n,
                                        [(1, 64, 999)], (1, 64, 3, 128))
        self.assertTrue(errs)

    def test_dim_map_consistent_with_engine_shapes(self):
        """End-to-end: every mappable leaf of every shipped model has a DimMap
        whose size relations match the engine's resolved shapes — a complete,
        self-validating shape propagation. Includes Step-3.7 / MiMo whose head
        axis concretizes to 64, the case that defeats symbol matching: the
        positional DimMap validates them identically."""
        import json
        from tests.snapshots import shared_loader
        from backend.inference.parallel_config import ParallelConfig
        from backend.inference.pipeline import analyze
        root = Path(__file__).resolve().parents[3]
        snaps = [
            "meta-llama__Llama-3.2-3B.json", "deepseek-ai__DeepSeek-V3.json",
            "moonshotai__Kimi-K2.5.json", "XiaomiMiMo__MiMo-V2.5.json",
            "stepfun-ai__Step-3.7-Flash.json",
        ]

        def _ints(shape):
            return shape and all(isinstance(x, int) for x in shape)

        def _norm_in(si):
            if not si:
                return []
            return list(si) if isinstance(si[0], (list, tuple)) else [si]

        seen = False
        for name in snaps:
            snap = root / "backend/arch/snapshots" / name
            if not snap.exists():
                continue
            seen = True
            resolved = shared_loader().match(json.loads(snap.read_text())["config"],
                                             model_id=snap.stem.replace("__", "/", 1))
            r = analyze(resolved_spec=resolved,
                        parallel=ParallelConfig(tp_attention=1),
                        batch_size=1, avg_input_tokens=64, avg_output_tokens=0, phase="prefill", breakdown=False, gpu=None)
            checked = 0
            for sid, ir, in_shapes, out_shape, _dims in _evaluated_rows(r):
                if not _ints(out_shape):
                    continue
                in_shapes = [s for s in in_shapes if _ints(s)]
                if not in_shapes:
                    continue
                node = _Node(len(out_shape),
                             axes=getattr(ir, "axes", None),
                             axis=getattr(ir, "axis", None),
                             in_ranks=tuple(len(s) for s in in_shapes))
                errs = shape_consistency_errors(ir.op, node, in_shapes, out_shape)
                self.assertEqual(errs, [], f"{name} {sid} ({ir.op}): {errs}")
                checked += 1
            self.assertTrue(checked, f"{name}: no mappable leaves checked")
        self.assertTrue(seen, "no snapshots present")


class TestEdgeConsistency(unittest.TestCase):
    """Rank-sensitive ops flag an input arriving at a rank no declared form
    of the op gives that operand (mis-wired edge / missing reshape);
    rank-polymorphic ops don't."""

    @staticmethod
    def _errors(op, in_shapes, rank_out):
        node = _Node(rank_out, in_ranks=tuple(len(s) for s in in_shapes))
        return edge_consistency_errors(op, node, in_shapes, rank_out)

    def test_attention_score_wrong_rank_flagged(self):
        # expects rank-4 Q/K; a rank-3 input → mis-wired / missing head reshape.
        errs = self._errors(
            "attention_score", [(1, 64, 128), (1, 8, 64, 128)], 4)
        self.assertTrue(errs)
        self.assertIn("input 0", errs[0])

    def test_attention_score_right_rank_clean(self):
        self.assertEqual(self._errors(
            "attention_score", [(1, 8, 64, 128), (1, 8, 64, 128)], 4), [])

    def test_a_selection_at_a_rank_no_form_declares_is_flagged(self):
        """The score's third operand is declared too — in `alt_shape_in`, at
        the two ranks a selection comes at. Checked against `shape_in` alone
        the operand was not checked at all: a rank-2 index buffer passed this
        gate and failed inside the layout law instead."""
        errs = self._errors(
            "dsa_attention_score",
            [(1, 64, 7, 576), (1, 1, 2048, 576), (1, 2048)], 4)
        self.assertTrue(errs)
        self.assertIn("input 2", errs[0])
        self.assertIn("expects 3", errs[0])

    def test_a_selection_at_either_declared_rank_is_clean(self):
        """One index row per query, and one per KV head: both are declared,
        so neither is a mis-wired edge."""
        self.assertEqual(self._errors(
            "dsa_attention_score",
            [(1, 64, 7, 576), (1, 1, 2048, 576), (1, 7, 2048)], 4), [])
        self.assertEqual(self._errors(
            "dsa_attention_score",
            [(1, 64, 1, 192), (1, 4, 1, 192), (1, 4, 1, 16)], 4), [])

    def test_pointwise_rank_polymorphic_skipped(self):
        # rmsnorm (PRESERVE) runs on any rank — never flag.
        self.assertEqual(self._errors("rmsnorm", [(1, 64)], 2), [])
        self.assertEqual(self._errors("linear", [(1, 64, 8, 128)], 4), [])


class TestDimMapPropagator(unittest.TestCase):
    """The DimMap is a second, independent shape PROPAGATOR (given inputs,
    infer each output shape) — the declarative form of the engine's procedural
    compute_shape_out. The two agree on every mappable leaf of every model
    (zero mismatch), which is the DimMap being the propagator.
    """

    def test_dimmap_propagation_matches_engine(self):
        import json
        from backend.arch.axis_propagation import infer_shape
        from tests.snapshots import shared_loader
        from backend.inference.parallel_config import ParallelConfig
        from backend.inference.pipeline import analyze
        root = Path(__file__).resolve().parents[3]

        def _ints(sh):
            return bool(sh) and all(isinstance(x, int) for x in sh)

        def _norm_in(si):
            if not si:
                return []
            return list(si) if isinstance(si[0], (list, tuple)) else [si]

        seen = False
        for name in ("meta-llama__Llama-3.2-3B.json",
                     "deepseek-ai__DeepSeek-V3.json",
                     "stepfun-ai__Step-3.7-Flash.json"):
            snap = root / "backend/arch/snapshots" / name
            if not snap.exists():
                continue
            seen = True
            resolved = shared_loader().match(json.loads(snap.read_text())["config"],
                                             model_id=snap.stem.replace("__", "/", 1))
            r = analyze(resolved_spec=resolved,
                        parallel=ParallelConfig(tp_attention=1),
                        batch_size=1, avg_input_tokens=64, avg_output_tokens=0, phase="prefill", breakdown=False, gpu=None)
            checked = 0
            for sid, ir, ins, out, dims in _evaluated_rows(r):
                ins = [s for s in ins if _ints(s)]
                if not _ints(out) or not ins:
                    continue
                node = _Node(len(out), axes=getattr(ir, "axes", None),
                             axis=getattr(ir, "axis", None),
                             in_ranks=tuple(len(s) for s in ins))
                inferred = infer_shape(ir.op, node, ins, dims)
                if inferred is None:
                    continue
                self.assertEqual(
                    _values(inferred), tuple(out),
                    f"{name} {sid} ({ir.op}): DimMap inferred {inferred} "
                    f"!= engine {out}")
                checked += 1
            self.assertTrue(checked, f"{name}: no mappable leaves inferred")
        self.assertTrue(seen, "no snapshots present")


class TestIRCarriesPermutation(unittest.TestCase):
    """`transpose` registers `permute_to=None`, so its DimMap is derivable ONLY
    from the call-site permutation. That list lives on `GraphNode.axes`, and
    until `SpecIRNode.axes` existed the walker dropped it — so `dim_map` /
    `axis_transfer` returned None for every transpose and permute node in every
    model, and both the shape cross-check and the sharded-axis transfer silently
    skipped them. These pin the field through the walk and the resulting
    coverage, so a future walker change can't drop it again unnoticed.
    """

    # Floor, not a target. Remainder is leftover SOURCE / EXPLICIT ops
    # whose correspondence is still unwritten, not a missing field.
    COVERAGE_FLOOR = 0.88

    #: Three structural representatives, not a census: a plain dense model,
    #: an MLA/DSA + MoE model with many call-site permutations, and a
    #: vision/language model with a different transpose inventory. Together
    #: they still exercise 55 transpose call sites and over 400 primitive rows;
    #: the omitted models repeat those geometries at greater walk cost.
    MODELS = (
        "meta-llama__Llama-3.2-3B",
        "deepseek-ai__DeepSeek-V3.2",
        "XiaomiMiMo__MiMo-V2.5",
    )

    @staticmethod
    def _Evaluated(ir, out_rank, in_ranks):
        """`dim_map` needs the output RANK, which a `SpecIRNode` does not carry
        (its `out_shape` is the declared shape of source ops only) —
        ranks live in the evaluated shape layer. So the DimMap is a function of
        BOTH representations: the permutation / axis from the IR and the ranks
        from `Analysis.shapes`.
        """
        return ShapeProbe(
            out_shape=tuple(range(out_rank)), axes=ir.axes, axis=ir.axis,
            dims_raw=dict(ir.dims_raw),
            inputs_obj=tuple(_Ref(r) for r in in_ranks))

    def _analyzed(self, name):
        import json
        from tests.snapshots import shared_loader
        from backend.inference.parallel_config import ParallelConfig
        from backend.inference.pipeline import analyze
        snap = (Path(__file__).resolve().parents[3]
                / "backend/arch/snapshots" / f"{name}.json")
        if not snap.exists():
            return None
        resolved = shared_loader().match(json.loads(snap.read_text())["config"],
                                         model_id=snap.stem.replace("__", "/", 1))
        return analyze(resolved_spec=resolved,
                       parallel=ParallelConfig(tp_attention=1),
                       batch_size=1, avg_input_tokens=64, avg_output_tokens=0, phase="prefill", breakdown=False, gpu=None)

    def test_permute_ops_carry_axes_into_the_ir(self):
        import json
        from tests.snapshots import shared_loader
        from backend.arch.spec_tree import iter_tree
        root = Path(__file__).resolve().parents[3]
        seen_transpose = False
        for name in self.MODELS:
            snap = root / "backend/arch/snapshots" / f"{name}.json"
            if not snap.exists():
                continue
            resolved = shared_loader().match(json.loads(snap.read_text())["config"],
                                             model_id=snap.stem.replace("__", "/", 1))
            tree = iter_tree(resolved)

            def _walk(nodes):
                nonlocal seen_transpose
                for n in nodes:
                    if n.op == "transpose":
                        seen_transpose = True
                        self.assertIsNotNone(
                            n.axes,
                            f"{name} {n.display_path}: transpose lost its "
                            f"`axes` permutation walking into the IR")
                        rank = len(n.axes)
                        self.assertTrue(
                            dim_map(n.op, self._Evaluated(n, rank, (rank,))),
                            f"{name} {n.display_path}: transpose has `axes` "
                            f"but no DimMap")
                    _walk(n.children)

            _walk(list(tree.top_level))
            for _meta, roots in tree.blocks:
                _walk(roots)
        self.assertTrue(seen_transpose, "no transpose node in any model")

    def test_dimmap_coverage_floor(self):
        from backend.arch.axis_propagation import infer_shape
        from backend.arch.ops import is_primitive

        def _ints(sh):
            return bool(sh) and all(isinstance(x, int) for x in sh)

        def _norm_in(si):
            if not si:
                return []
            return list(si) if isinstance(si[0], (list, tuple)) else [si]

        total = mapped = inferred_ok = 0
        seen = False
        for name in self.MODELS:
            r = self._analyzed(name)
            if r is None:
                continue
            seen = True
            for sid, ir, ins, out, dims in _evaluated_rows(r):
                # Components have no OpSpec — their correspondence is the
                # composition of their children's, nothing to declare.
                if not is_primitive(ir.op):
                    continue
                ins = [s for s in ins if _ints(s)]
                if not _ints(out) or not ins:
                    continue
                total += 1
                node = self._Evaluated(ir, len(out),
                                       tuple(len(s) for s in ins))
                if dim_map(ir.op, node) is not None:
                    mapped += 1
                got = infer_shape(ir.op, node, ins, dims)
                if got is None:
                    continue
                inferred_ok += 1
                self.assertEqual(
                    _values(got), tuple(out),
                    f"{name} {sid} ({ir.op}): DimMap inferred {got} "
                    f"!= engine {out}")
        self.assertTrue(seen, "no snapshots present")
        self.assertGreaterEqual(mapped / total, self.COVERAGE_FLOOR,
                                f"DimMap axis coverage fell to "
                                f"{mapped}/{total}")
        self.assertGreaterEqual(inferred_ok / total, self.COVERAGE_FLOOR,
                                f"DimMap shape coverage fell to "
                                f"{inferred_ok}/{total}")


class TestRankOut(unittest.TestCase):
    """Output rank derived FORWARD from the input ranks.

    `dim_map` reads the output rank off the node, which works for checking a
    shape the engine already computed but is circular for producing one. These
    pin the forward rule, whose falsification is sharp: a wrong rank
    reinterprets every axis position after it, so the rule must either be right
    or say None. Reporting a plausible-but-wrong rank is the one unacceptable
    outcome, which is why the model-wide test asserts zero wrong answers rather
    than a mismatch budget.
    """

    def test_rank_by_shape_kind(self):
        n4 = _Node(4, in_ranks=(4,))
        for op in ("rmsnorm", "silu", "softmax"):        # PRESERVE
            self.assertEqual(rank_out(op, n4, (4,)), 4, op)
        self.assertEqual(rank_out("linear", n4, (3,)), 3)        # AXIS_REPLACE
        self.assertEqual(rank_out("concat", n4, (3, 3)), 3)      # AXIS_CONCAT
        # CONTRACT: A[B,N,Sq,Lq] · V[B,N,Lq,D] → [B,N,Sq,D]; input0's rank
        # survives with its last axis swapped for input1's.
        self.assertEqual(rank_out("attention_apply", n4, (4, 4)), 4)

    def test_unregistered_op_reports_none(self):
        self.assertIsNone(rank_out("no_such_op", _Node(3), (3,)))

    def test_rank_of_view_ops(self):
        self.assertEqual(rank_out("view_split", _Node(4), (3,)), 4)
        self.assertEqual(rank_out("view_merge", _Node(3), (4,)), 3)

    def test_permute_rank_is_the_permutation_length(self):
        n = _Node(4, axes=[0, 2, 1, 3], in_ranks=(4,))
        self.assertEqual(rank_out("transpose", n, (4,)), 4)

    def test_permute_disagreeing_with_input_rank_reports_none(self):
        """A 4-entry permutation on a rank-3 input is a mis-wired call site.
        Reporting 4 would let the caller build a shape of the wrong rank."""
        n = _Node(4, axes=[0, 2, 1, 3], in_ranks=(3,))
        self.assertIsNone(rank_out("transpose", n, (3,)))

    def test_no_input_ranks_reports_none(self):
        """Nothing to derive from — must not fall back to a default rank."""
        self.assertIsNone(rank_out("rmsnorm", _Node(3), ()))
        self.assertIsNone(rank_out("linear", _Node(3), ()))

    def test_authored_explicit_ranks(self):
        """Ranks written next to the DimMap, not guessed from a leftover op."""
        self.assertEqual(rank_out("combine", _Node(3, in_ranks=(3,)), (3,)), 3)
        self.assertEqual(rank_out("sum_reduce", _Node(3, in_ranks=(3,)), (3,)), 2)
        self.assertEqual(
            rank_out("gated_delta_rule", _Node(4, in_ranks=(4, 4, 4, 4, 3)),
                     (4, 4, 4, 4, 3)),
            4)

    def test_unwritten_explicit_rank_reports_none(self):
        """SOURCE / leftover EXPLICIT with no rank rule return None, never a guess."""
        n = _Node(4, in_ranks=(4,), shape=())
        self.assertIsNone(rank_out("parameter_tensor", n, ()))

    def test_broadcast_rank_inserts_one_axis(self):
        self.assertEqual(rank_out(
            "broadcast", _Node(4, axis=-2, in_ranks=(3,)), (3,)), 4)

    def test_forward_rank_agrees_with_engine_on_shipped_models(self):
        from backend.arch.ops import is_primitive

        def _ints(sh):
            return bool(sh) and all(isinstance(x, int) for x in sh)

        def _norm_in(si):
            if not si:
                return []
            return list(si) if isinstance(si[0], (list, tuple)) else [si]

        total = ok = none = 0
        seen = False
        for name in TestIRCarriesPermutation.MODELS:
            r = TestIRCarriesPermutation._analyzed(self, name)
            if r is None:
                continue
            seen = True
            for sid, ir, ins, out, _dims in _evaluated_rows(r):
                if not is_primitive(ir.op):
                    continue
                if not _ints(out):
                    continue
                ins = [s for s in ins if _ints(s)]
                total += 1
                # `ir` is the real IR node, which carries no output shape —
                # so this cannot leak the rank it is being asked to predict.
                got = rank_out(ir.op, ir, tuple(len(s) for s in ins))
                if got is None:
                    none += 1
                    continue
                self.assertEqual(
                    got, len(out),
                    f"{name} {sid} ({ir.op}): forward rank {got} != "
                    f"engine rank {len(out)} for shape {out}")
                ok += 1
        self.assertTrue(seen, "no snapshots present")
        # 90.5% derived at the time of writing; the remainder is the same known
        # op list the DimMap is missing, plus a handful of linears whose input
        # shape never resolves to ints.
        self.assertGreaterEqual(ok / total, 0.88,
                                f"forward rank coverage fell to {ok}/{total} "
                                f"({none} None)")


class TestArrivingRanksAreNotOptional(unittest.TestCase):
    """Which declared form describes a node is answered from the operands
    that arrive at it. A caller holding them and not handing them over gets
    the form declared first instead, which is a guess — so the parameter has
    no default and every caller states whether it holds them. `dim_map` had
    derived them from the shapes it was given and dropped them at the call.
    """

    def test_the_arriving_ranks_have_no_default(self):
        import inspect

        from backend.arch.axis_propagation import signature_for
        self.assertIs(
            inspect.signature(signature_for).parameters["in_ranks"].default,
            inspect.Parameter.empty)

    def test_signature_for_rejects_none_in_ranks(self):
        from backend.arch.axis_propagation import signature_for
        from backend.arch.ops import OP_REGISTRY

        with self.assertRaises(TypeError):
            signature_for(OP_REGISTRY["dsa_attention_score"], _Node(4), 4, None)

    def test_signature_for_rejects_unwired_empty_in_ranks_on_non_source_ops(self):
        """An unwired empty tuple `()` is only valid arriving ranks for a
        zero-arity `ShapeKind.SOURCE` op; non-source ops must never fall back
        to first-declared-wins when given `()`."""
        from backend.arch.axis_propagation import signature_for
        from backend.arch.ops import OP_REGISTRY

        for op in ("dsa_attention_score", "attention_score", "rmsnorm", "permute"):
            self.assertIsNone(
                signature_for(OP_REGISTRY[op], _Node(4), 4, ()), op)

    def test_signature_for_multi_form_op_does_not_fallback_on_unmatched_arity(self):
        """A multi-form op wired at an arity no form declares (`(4,)` for
        2/3-operand `dsa_attention_score`) returns `None` instead of picking
        form 0, while a single-form op (`permute` wired with 2 operands,
        declaring 1) keeps its single declared form."""
        from backend.arch.axis_propagation import signature_for
        from backend.arch.ops import OP_REGISTRY

        self.assertIsNone(
            signature_for(OP_REGISTRY["dsa_attention_score"], _Node(4), 4, (4,)))
        perm_sig = signature_for(
            OP_REGISTRY["permute"], _Node(3, in_ranks=(3, 3)), 3, (3, 3))
        self.assertIsNotNone(perm_sig)
        self.assertEqual(perm_sig.out, ("n_expert_copies", "M", "d_model"))

    def test_coupled_axes_and_hold_coupled_whole_reject_none_in_ranks(self):
        from dataclasses import dataclass
        from backend.arch.layout import axis_use as au

        @dataclass(frozen=True)
        class _OpProbe(ShapeProbe):
            op: str = ""
            display_path: str = ""

        class _State:
            layout = (0, 1, 2, 3)

        class _Rule:
            def whole_axis(self, node, state, index, use=None, what=""):
                return state

        node = _OpProbe(
            op="dsa_attention_score",
            display_path="<test>.score",
            out_shape=tuple(range(4)),
            inputs_obj=(_Ref(4), _Ref(4), _Ref(3)),
        )
        with self.assertRaises(TypeError):
            au.coupled_axes(node, 4, None)
        with self.assertRaises(TypeError):
            au.hold_coupled_whole(_Rule(), node, _State(), "test", None)


class TestCheckingModeVsPreWalk(unittest.TestCase):
    """Checking-mode `dim_map` and `_node_in_ranks` are strictly separated
    from pre-walk queries:

    * Unwired nodes (`inputs_obj=()`) carry no arriving ranks for non-source
      ops and never trigger `signature_for(..., ())` first-declared fallback.
    * Partial upstream shapes (a wired source missing `out_shape`) produce
      `None` input ranks and do not fall back to pre-walk queries.
    * Zero-arity `ShapeKind.SOURCE` ops still succeed with empty `inputs_obj`.
    * `shape_consistency_errors` passes its own `in_shapes` directly into
      `dim_map` instead of relying on checking-mode back-lookup.
    """

    def test_unwired_non_source_node_does_not_fall_back_to_signature(self):
        # `permute` has no fallback branch after `signature_for` (EXPLICIT,
        # not in `_EXPLICIT_DM`), so it directly witnesses whether checking
        # mode bypassed `_node_in_ranks` into `signature_for(..., ())` or a
        # pre-walk fallback.
        unwired = _Node(3)  # inputs_obj == ()
        self.assertIsNone(dim_map("permute", unwired))

        # Partial upstream shapes: one resolved input, one unresolved source.
        partial = ShapeProbe(
            out_shape=tuple(range(3)),
            inputs_obj=(_Ref(3), _ShapeRef(src=ShapeProbe())),
        )
        self.assertIsNone(dim_map("permute", partial))

        # Complete wired inputs (even 2 wired vs 1 declared): checking mode
        # resolves concrete `in_ranks=(3, 3)` and succeeds.
        wired = _Node(3, in_ranks=(3, 3))
        dm = dim_map("permute", wired)
        self.assertIsNotNone(dm)
        self.assertEqual([s.kind for s in dm], ["new", "new", "from"])

    def test_zero_arity_source_op_works_with_empty_inputs(self):
        dm = dim_map("parameter_tensor", _Node(2))
        self.assertIsNotNone(dm)
        self.assertEqual([s.kind for s in dm], ["new", "new"])

    def test_shape_consistency_errors_uses_in_shapes_on_unwired_node(self):
        """`shape_consistency_errors` already holds `in_shapes`; even when
        `node` carries no `inputs_obj`, it must derive `dim_map` from
        `in_shapes` and catch mismatches."""
        unwired_apply = ShapeProbe(out_shape=tuple(range(4)))
        self.assertEqual(
            shape_consistency_errors(
                "attention_apply",
                unwired_apply,
                [(1, 8, 4, 16), (1, 8, 16, 32)],
                (1, 8, 4, 32),
            ),
            [],
        )
        errs = shape_consistency_errors(
            "attention_apply",
            unwired_apply,
            [(1, 8, 4, 16), (1, 8, 16, 32)],
            (1, 8, 4, 64),
        )
        self.assertEqual(len(errs), 1)
        self.assertIn("in[1][3]=32 != out=64", errs[0])


class TestBeforeWalkQueries(unittest.TestCase):
    """Before the walk no arriving operand ranks exist yet.

    Two constructively safe queries replace the unguarded full-signature
    return:
    * `operand_labels_before_walk(spec, node, rank_out, input_index)` returns
      ONLY that operand's `Tuple[str, ...]` (structurally incapable of leaking
      unagreed sibling operands).
    * `agreed_signature_before_walk(spec, node, rank_out)` returns a full
      `IndexSignature` ONLY when every fitting form agrees across ALL operands
      and the entire output half (no `reads=()` bypass).
    """

    def test_disagreeing_selection_operand_returns_none(self):
        from backend.arch.axis_propagation import (
            agreed_signature_before_walk,
            operand_labels_before_walk,
        )
        from backend.arch.ops import OP_REGISTRY

        for op in ("dsa_attention_score", "attention_score"):
            spec = OP_REGISTRY[op]
            # Both with 3 wired operands (narrows to the two 3-input forms)
            # and with an unwired probe (all 3 fitting forms).
            for node in (_Node(4, in_ranks=(4, 4, 3)), ShapeProbe()):
                self.assertIsNone(
                    operand_labels_before_walk(spec, node, 4, 2),
                    (op, node))
                self.assertIsNone(
                    agreed_signature_before_walk(spec, node, 4),
                    (op, node))

    def test_single_operand_returns_only_agreed_labels_tuple(self):
        from backend.arch.axis_propagation import (
            operand_labels_before_walk,
            signature_for,
        )
        from backend.arch.ops import OP_REGISTRY

        spec = OP_REGISTRY["dsa_attention_score"]
        node = _Node(4, in_ranks=(4, 4, 3))
        for idx in (0, 1):
            labels = operand_labels_before_walk(spec, node, 4, idx)
            self.assertIsInstance(labels, tuple)
            for ranks in ((4, 4, 3), (4, 4, 4)):
                ranked = signature_for(spec, node, 4, ranks)
                self.assertEqual(labels, ranked.ins[idx])
        # Negative index is refused.
        self.assertIsNone(operand_labels_before_walk(spec, node, 4, -1))

    def test_wired_arity_narrowing_disambiguates_two_operand_score(self):
        from backend.arch.axis_propagation import (
            agreed_signature_before_walk,
            operand_labels_before_walk,
            signature_for,
        )
        from backend.arch.ops import OP_REGISTRY

        spec = OP_REGISTRY["dsa_attention_score"]
        two_in = _Node(4, in_ranks=(4, 4))
        # Only one 2-operand form exists -> full agreed signature succeeds,
        # matches ranked `signature_for(..., (4, 4))`, and operand 2 is None.
        agreed = agreed_signature_before_walk(spec, two_in, 4)
        self.assertEqual(agreed, signature_for(spec, two_in, 4, (4, 4)))
        self.assertIsNone(operand_labels_before_walk(spec, two_in, 4, 2))

    def test_before_walk_queries_are_sound_against_ranked_signature_for(self):
        """Independent contract over the whole registry (using only public
        `signature_for` and `spec.declared_forms`, no private internals):
        whenever `operand_labels_before_walk` or `agreed_signature_before_walk`
        returns an answer at `(spec, rank_out)`, every ranked `signature_for`
        for any declared form fitting `rank_out` must agree with it."""
        from backend.arch.axis_propagation import (
            agreed_signature_before_walk,
            operand_labels_before_walk,
            signature_for,
        )
        from backend.arch.ops import OP_REGISTRY

        probe = ShapeProbe()
        checked = 0
        for name, spec in sorted(OP_REGISTRY.items()):
            if not spec.declared_forms:
                continue
            for rout in range(1, 7):
                ranked_sigs = []
                for form in spec.declared_forms:
                    ranks = tuple(len(t) for t in form)
                    if not ranks or any(r == 0 for r in ranks):
                        continue
                    sig = signature_for(spec, probe, rout, ranks)
                    if sig is not None and sig not in ranked_sigs:
                        ranked_sigs.append(sig)
                if not ranked_sigs:
                    continue
                agreed = agreed_signature_before_walk(spec, probe, rout)
                if len(ranked_sigs) > 1:
                    self.assertIsNone(agreed, (name, rout))
                else:
                    self.assertEqual(agreed, ranked_sigs[0], (name, rout))
                max_in = max(len(s.ins) for s in ranked_sigs)
                for idx in range(max_in):
                    checked += 1
                    got = operand_labels_before_walk(spec, probe, rout, idx)
                    all_have = all(idx < len(s.ins) for s in ranked_sigs)
                    distinct = (
                        {s.ins[idx] for s in ranked_sigs} if all_have else set()
                    )
                    if all_have and len(distinct) == 1:
                        self.assertEqual(got, next(iter(distinct)), (name, rout, idx))
                    else:
                        self.assertIsNone(got, (name, rout, idx))
        self.assertGreater(checked, 0)


class TestRewrittenAxisBounds(unittest.TestCase):
    """An axis-rewriting kind's axis is resolved once, bounds included.

    `signature_for` promises `None` when the templates do not describe a node
    — "a signature that does not fit is not evidence about the node" — and an
    axis outside the template is the plainest case of not fitting. All three
    kinds that rewrite one axis read it from the same two declarations
    (`axis_locked`, else the call site's `axis`, else the last), so they
    answer its bounds from one place too.
    """

    @staticmethod
    def _signature(op, node, rank_out_):
        from backend.arch.axis_propagation import signature_for
        from backend.arch.ops import OP_REGISTRY
        in_ranks = tuple(len(ref.src.out_shape) for ref in node.inputs_obj)
        return signature_for(OP_REGISTRY[op], node, rank_out_, in_ranks)

    def test_an_axis_past_the_template_does_not_fit(self):
        """`concat` on axis 3 of rank-3 operands: Inkling's draft wrote it
        after a `sum_reduce` had dropped the head axis, and it raised
        `IndexError: tuple index out of range` from inside the AXIS_CONCAT
        branch instead of refusing."""
        node = _Node(3, axis=3, in_ranks=(3, 3))
        self.assertIsNone(self._signature("concat", node, 3))
        # the caller falls back to positional dispatch rather than crashing
        self.assertEqual(rank_out("concat", node, (3, 3)), 3)

    def test_an_axis_past_the_negative_end_does_not_fit(self):
        """The two kinds that did bound their axis bounded only the positive
        end, so axis -4 of a rank-3 template resolved to -1 and labelled the
        LAST axis — a plausible-but-wrong answer, the one outcome this
        machinery must never give."""
        for op, rank in (("concat", 3), ("slice", 3), ("topk", 3)):
            node = _Node(rank, axis=-(rank + 1), in_ranks=(rank,) * 2)
            self.assertIsNone(self._signature(op, node, rank), op)

    def test_axes_inside_the_template_still_resolve(self):
        """The guard refuses only what does not fit: the ordinary call sites,
        and the rank-4 form `alt_shape_in` carries, are unchanged."""
        inside = self._signature("concat", _Node(3, axis=-1, in_ranks=(3, 3)), 3)
        self.assertIsNotNone(inside)
        self.assertEqual(inside.ins[0], ("B", "s_ctx", "in_a"))
        rank4 = self._signature("concat", _Node(4, axis=3, in_ranks=(4, 4)), 4)
        self.assertIsNotNone(rank4)
        self.assertEqual(rank4.ins[0], ("B", "n_heads", "s_ctx", "in_a"))


class TestTheFormsAreTheDeclarationsToList(unittest.TestCase):
    """Which forms an op accepts is the declaration's own answer, in one
    shape for both kinds (`declared_forms`).

    The chooser (`signature_for`) used to concatenate `shape_in` with
    `alt_shape_in` and decode the encoding itself, and `shape_in` on a YAML
    op is its FIRST OPERAND ONLY (`CustomOpSpec.shape_in`). So a YAML op
    declaring three operands was described by a form naming one, and a law
    reading the third operand's axes off that found none.
    """

    DESC = ("a probe op: it cannot be decomposed into registered primitives, "
            "it exists to be handed to the form chooser")

    def _yaml_score(self):
        from backend.arch.schema.custom_ops import CustomOpSpec
        return CustomOpSpec(
            signature={"q": ["B", "n_heads", "s_query", "d_head"],
                       "k": ["B", "n_heads", "s_query", "d_head"],
                       "sel": ["B", "s_query", "k"]},
            shape_kind="preserve", couples_on=[], description=self.DESC)

    def test_a_yaml_op_is_described_by_every_operand_it_declares(self):
        from backend.arch.axis_propagation import signature_for
        spec = self._yaml_score()
        self.assertEqual(len(spec.operand_shapes), 3)
        sig = signature_for(spec, _Node(4, in_ranks=(4, 4, 3)), 4, (4, 4, 3))
        self.assertIsNotNone(sig)
        self.assertEqual(len(sig.ins), 3)
        self.assertEqual(sig.ins[2], ("B", "s_query", "k"))

    def test_both_kinds_list_their_forms_the_same_way(self):
        from backend.arch.ops import OP_REGISTRY
        # A registered op: its primary form, then each alternate rank, every
        # one of them a tuple per operand.
        forms = OP_REGISTRY["dsa_attention_score"].declared_forms
        self.assertEqual([[len(one) for one in form] for form in forms],
                         [[4, 4], [4, 4, 3], [4, 4, 4]])
        # A YAML op: the one form its `signature:` is, in the same shape.
        self.assertEqual(self._yaml_score().declared_forms,
                         (self._yaml_score().operand_shapes,))

    def test_an_op_declaring_no_form_still_reads_its_call_site(self):
        """`transpose` carries no template on purpose — its mapping is the
        call site's `axes` — so "no declared form" must stay a form the
        chooser is offered rather than nothing to iterate."""
        from backend.arch.axis_propagation import signature_for
        from backend.arch.ops import OP_REGISTRY
        spec = OP_REGISTRY["transpose"]
        self.assertEqual(spec.declared_forms, ())
        sig = signature_for(spec, _Node(2, axes=[1, 0], in_ranks=(2,)), 2, (2,))
        self.assertIsNotNone(sig)
        self.assertEqual((sig.ins, sig.out), ((("a0", "a1"),), ("a1", "a0")))


class TestDimMapValidator(unittest.TestCase):
    """The inspector's per-op DimMap consistency check runs clean on the
    shipped models (their dataflow geometry is dim-correspondence-consistent),
    and is falsifiable (the bad-product unit test above)."""

    def test_validator_clean_on_shipped_models(self):
        import json
        from tests.snapshots import shared_loader
        from backend.arch.validate._shapes import (
            run_dim_map_consistency_check,
        )
        root = Path(__file__).resolve().parents[3]
        seen = False
        for name in ("meta-llama__Llama-3.2-3B.json",
                     "deepseek-ai__DeepSeek-V3.json",
                     "stepfun-ai__Step-3.7-Flash.json"):
            snap = root / "backend/arch/snapshots" / name
            if not snap.exists():
                continue
            seen = True
            resolved = shared_loader().match(json.loads(snap.read_text())["config"],
                                             model_id=snap.stem.replace("__", "/", 1))
            from backend.arch.eval.projection import project_model
            issues = run_dim_map_consistency_check(
                resolved, project_model(resolved).block_results)
            self.assertEqual(
                issues, [], f"{name}: dim-map mismatches {issues[:4]}")
        self.assertTrue(seen, "no snapshots present")

    def test_symbolic_operand_preserves_slots_and_checks_sympy_integers(self):
        """A 3-operand node whose operand 1 has a symbolic extent must keep
        operand 2 at index 2 (not shift it down to index 1), and `sympy.Integer`
        extents must still be checked rather than erased to None."""
        import sympy as sp
        from types import SimpleNamespace
        from backend.arch.eval.projection.result import NodeReport
        from backend.arch.ops import OP_REGISTRY
        from backend.arch.validate._shapes import run_dim_map_consistency_check

        s_kv = sp.Symbol("s_kv")

        def _report(ins, out):
            nr = NodeReport(
                name="qk_score",
                op="dsa_attention_score",
                flops=0,
                params=0,
                declaration=OP_REGISTRY["dsa_attention_score"],
                shape_in=ins,
                shape_out=out,
            )
            return [("blk", 1, SimpleNamespace(nodes=[nr]))]

        # Valid 3-operand score with symbolic K sequence length -> clean.
        valid_ins = [[1, 64, 7, 576], [1, 1, s_kv, 576], [1, 7, 2048]]
        self.assertEqual(
            run_dim_map_consistency_check(
                None, _report(valid_ins, [1, 64, 7, 2048])),
            [],
        )

        # Mutate operand 2 to rank 2 -> refused on INPUT 2 (not shifted to 1).
        bad_sel_ins = [[1, 64, 7, 576], [1, 1, s_kv, 576], [1, 2048]]
        (finding,) = run_dim_map_consistency_check(
            None, _report(bad_sel_ins, [1, 64, 7, 2048]))
        self.assertEqual(finding.kind, "edge_rank_mismatch")
        self.assertIn("input 2 has rank 2", finding.detail)

        # Mutate concrete axis using sympy.Integer -> still caught as
        # dim_map_mismatch (sympy.Integer is NOT a Python int subclass).
        bad_q_sympy = [
            [sp.Integer(1), sp.Integer(64), sp.Integer(9), sp.Integer(576)],
            [1, 1, s_kv, 576],
            [1, 7, 2048],
        ]
        (dim_finding,) = run_dim_map_consistency_check(
            None, _report(bad_q_sympy, [1, 64, 7, 2048]))
        self.assertEqual(dim_finding.kind, "dim_map_mismatch")
        self.assertIn("in[0][2]=9 != out=7", dim_finding.detail)

    def test_a_rank_view_keeps_a_selections_call_site_expansion(self):
        """A report's rank view must carry the call site, not just its ranks.

        `dsa_topk_mask` is an expanding selection only when its declaration
        says `group_size` / `include_tail`. The validator's rank-only node used
        to drop those authored keys, so the same walk that inferred width 3
        from an empty block list also judged that expansion as a plain
        selection growing from 0 to 3 — one declaration read two ways.
        """
        from types import SimpleNamespace
        from backend.arch.eval.projection.result import NodeReport
        from backend.arch.ops import OP_REGISTRY
        from backend.arch.validate._shapes import run_dim_map_consistency_check

        def _report(dims_raw):
            nr = NodeReport(
                name="index_topk",
                op="dsa_topk_mask",
                flops=0,
                params=0,
                declaration=OP_REGISTRY["dsa_topk_mask"],
                shape_in=[[1, 1, 0]],
                shape_out=[1, 1, 3],
                ir_node=SimpleNamespace(
                    axis=None, axes=None, dims_raw=dims_raw),
            )
            return [("blk", 1, SimpleNamespace(nodes=[nr]))]

        expansion = {
            "k": "n_topk_keys // compress_ratio",
            "group_size": "compress_ratio",
            "include_tail": "1",
        }
        self.assertEqual(run_dim_map_consistency_check(None, _report(expansion)), [])

        (plain_finding,) = run_dim_map_consistency_check(
            None, _report({"k": "n_topk_keys // compress_ratio"}))
        self.assertEqual(plain_finding.kind, "dim_map_mismatch")
        self.assertIn("selection from in[0][2]=0 grew to out=3",
                      plain_finding.detail)

    def test_a_fused_rank_view_has_no_authored_dims_to_read(self):
        """A fused launch is an identity, not an evaluated spec node.

        It can be the `ir_node` behind a report leaf and intentionally has no
        `dims_raw`; the validator must treat that as "labels unknown", not
        raise before the primitive-declaration check skips the launch.
        """
        from types import SimpleNamespace
        from backend.arch.eval.launch import FusedNode
        from backend.arch.eval.projection.result import NodeReport
        from backend.arch.validate._shapes import run_dim_map_consistency_check

        nr = NodeReport(
            name="fused",
            op="fused_add_rmsnorm",
            flops=0,
            params=0,
            declaration=None,
            shape_in=[[1, 2]],
            shape_out=[1, 2],
            ir_node=FusedNode(uid=7, op="fused_add_rmsnorm", origins=(1, 2)),
        )
        blocks = [("blk", 1, SimpleNamespace(nodes=[nr]))]
        self.assertEqual(run_dim_map_consistency_check(None, blocks), [])

    def test_symbolic_broadcast_accepts_valid_and_refuses_mutated_concrete_axis(self):
        """Symbolic axes in a broadcast op must stay symbolic (never erased
        to None with a whole-node bypass) so concrete axis mismatches are
        still refused."""
        import sympy as sp
        from types import SimpleNamespace
        from backend.arch.eval.projection.result import NodeReport
        from backend.arch.ops import OP_REGISTRY
        from backend.arch.validate._shapes import run_dim_map_consistency_check

        s_ctx = sp.Symbol("s_ctx")

        def _broadcast_report(ins, out):
            nr = NodeReport(
                name="resid",
                op="add",
                flops=0,
                params=0,
                declaration=OP_REGISTRY["add"],
                shape_in=ins,
                shape_out=out,
            )
            return [("blk", 1, SimpleNamespace(nodes=[nr]))]

        # Valid trailing broadcast with symbolic s_ctx -> clean.
        self.assertEqual(
            run_dim_map_consistency_check(
                None, _broadcast_report([[1, s_ctx, 512], [512]], [1, s_ctx, 512])),
            [],
        )
        # Negative mutation 1: incompatible concrete trailing dim [512] vs [256].
        (bad_in,) = run_dim_map_consistency_check(
            None, _broadcast_report([[1, s_ctx, 512], [256]], [1, s_ctx, 512]))
        self.assertEqual(bad_in.kind, "dim_map_mismatch")
        self.assertIn("512", bad_in.detail)
        self.assertIn("256", bad_in.detail)

        # Negative mutation 2: output concrete axis disagrees with broadcast result.
        (bad_out,) = run_dim_map_consistency_check(
            None, _broadcast_report([[1, s_ctx, 512], [512]], [1, s_ctx, 256]))
        self.assertEqual(bad_out.kind, "dim_map_mismatch")
        self.assertIn("broadcast output", bad_out.detail)

    def test_custom_op_checked_via_materialized_declaration(self):
        """`run_dim_map_consistency_check` consumes `NodeReport.declaration`
        for `CustomOpSpec` just like `OpSpec`: exact-rank custom ops check
        ranks without AttributeError on `spec.name`, and broadcast custom ops
        validate broadcast extents."""
        from dataclasses import replace
        from types import SimpleNamespace
        from backend.arch.eval.projection import project_model
        from backend.arch.loader import SpecLoader
        from backend.arch.schema import (
            ArchSpec, BlockGraph, CustomOpSpec, GraphNode, ModelLayer,
        )
        from backend.arch.validate._shapes import run_dim_map_consistency_check

        exact_op = CustomOpSpec(
            signature={
                "a": ["B", "s_ctx", "d_model"],
                "b": ["B", "s_ctx", "d_model"],
            },
            shape_kind="preserve",
            input_rank_is_exact=True,
            couples_on=[],
            description="test exact-rank custom op",
        )
        bcast_op = CustomOpSpec(
            signature={
                "x": ["B", "s_ctx", "d_model"],
                "scale": ["B", "s_ctx", "d_model"],
            },
            shape_kind="broadcast",
            couples_on=[],
            description="test broadcast custom op",
        )
        spec = ArchSpec(
            name="custom_dimmap_test",
            model_inputs={"input_ids": {"kind": "tokens"}},
            dims={"d_model": "config.hidden_size", "n_vocab": "32"},
            custom_ops={"exact_mix": exact_op, "bcast_scale": bcast_op},
            blocks={
                "blk": BlockGraph(
                    graph={
                        "y": GraphNode(op="exact_mix", inputs=["x", "x"]),
                        "s": GraphNode(op="parameter_vector", inputs=[],
                                       dims={"dim": "d_model"}),
                        "z": GraphNode(op="bcast_scale", inputs=["y", "s"]),
                    },
                    outputs=["z"],
                ),
            },
            model=[
                ModelLayer(name="embed", op="embedding", inputs=["input_ids"],
                           boundary_role="input_embedding",
                           dims={"n_vocab": "n_vocab", "d_model": "d_model"}),
                ModelLayer(name="layers", template="blk", repeat="1",
                           inputs=["embed"]),
            ],
        )
        resolved = SpecLoader().resolve(
            spec, {"hidden_size": 16, "torch_dtype": "bfloat16"})
        report = project_model(resolved, batch=1, input_tokens=4)
        self.assertEqual(
            run_dim_map_consistency_check(resolved, report.block_results), [])

        # Find the real projected `NodeReport` leaves (carrying real
        # `CustomOpSpec` on `nr.declaration`).
        leaves = {nr.name: nr for _t, _c, br in report.block_results for nr in br.nodes}
        self.assertIs(leaves["y"].declaration, exact_op)
        self.assertIs(leaves["z"].declaration, bcast_op)

        # Negative mutation 1: wrong rank on exact_mix input 1 -> edge_rank_mismatch
        # naming `exact_mix` (no AttributeError on CustomOpSpec lacking `.name`).
        bad_rank_y = replace(leaves["y"], shape_in=[[1, 4, 16], [1, 16]])
        findings = run_dim_map_consistency_check(
            resolved, [("blk", 1, SimpleNamespace(nodes=[bad_rank_y]))])
        edge_findings = [f for f in findings if f.kind == "edge_rank_mismatch"]
        self.assertEqual(len(edge_findings), 1)
        self.assertIn("exact_mix input 1 has rank 2", edge_findings[0].detail)

        # Negative mutation 2: incompatible broadcast on bcast_scale -> dim_map_mismatch.
        bad_bcast_z = replace(leaves["z"], shape_in=[[1, 4, 16], [8]])
        (bcast_finding,) = run_dim_map_consistency_check(
            resolved, [("blk", 1, SimpleNamespace(nodes=[bad_bcast_z]))])
        self.assertEqual(bcast_finding.kind, "dim_map_mismatch")
        self.assertIn("16", bcast_finding.detail)
        self.assertIn("8", bcast_finding.detail)


class TestDimThroughAuthoredShape(unittest.TestCase):
    """An authored rule receives Dims and hands Dims back.

    The mapping itself is written (DimMap). Dim is only the carrier: a
    copied axis keeps the name it arrived with, a named new axis keeps
    the binding's name. Nothing here invents a correspondence.
    """

    def test_infer_shape_copies_dim_and_reads_named_new(self):
        from backend.arch.axis_propagation import infer_shape

        node = _Node(4, axis=-1, in_ranks=(3,),
                     dims_raw={"n_heads": "n_heads", "d_head": "d_head"})
        ins = [(
            Dim.symbol("B", 1),
            Dim.symbol("s_ctx", 64),
            Dim.symbol("d_model", 4096),
        )]
        dims = {
            "n_heads": Dim.symbol("n_heads", 32),
            "d_head": Dim.symbol("d_head", 128),
        }
        out = infer_shape("view_split", node, ins, dims)
        self.assertIsNotNone(out)
        self.assertTrue(out[0].is_("B"))
        self.assertTrue(out[1].is_("s_ctx"))
        self.assertTrue(out[2].is_("n_heads"))
        self.assertTrue(out[3].is_("d_head"))

    def test_gated_delta_restates_v_not_a_guess(self):
        from backend.arch.axis_propagation import infer_shape

        node = _Node(4, in_ranks=(4, 4, 4, 4, 3))
        v = (
            Dim.symbol("B", 1),
            Dim.symbol("n_lin_v_heads", 32),
            Dim.symbol("s_ctx", 64),
            Dim.symbol("d_lin_v_head", 128),
        )
        other = (
            Dim.symbol("B", 1),
            Dim.symbol("n_lin_k_heads", 16),
            Dim.symbol("s_ctx", 64),
            Dim.symbol("d_lin_k_head", 128),
        )
        ins = [other, other, v, v, v[:3]]
        out = infer_shape("gated_delta_rule", node, ins, {})
        self.assertEqual(out, v)
        self.assertTrue(out[1].is_("n_lin_v_heads"))

    def test_a_lookup_keeps_the_ids_axes_and_adds_the_row_width(self):
        """The ids' two axes ARE the output's first two — the same Dim
        objects, not a second reading of `B` / `s_ctx` from the frame."""
        from backend.arch.axis_propagation import infer_shape

        ids = (Dim.symbol("B", 2), Dim.symbol("s_ctx", 64))
        dims = {
            "B": Dim.symbol("B", 7),
            "s_ctx": Dim.symbol("s_ctx", 9),
            "d_model": Dim.symbol("d_model", 4096),
            "n_vocab": Dim.symbol("n_vocab", 32000),
        }
        out = infer_shape("embedding", _Node(3, in_ranks=(2,)), [ids], dims)
        self.assertEqual([int(x) for x in out], [2, 64, 4096])
        self.assertIs(out[0], ids[0])
        self.assertIs(out[1], ids[1])
        self.assertTrue(out[2].is_("d_model"))

    def test_permute_writes_the_expert_buffer(self):
        """`[n_expert_copies, M, d_model]`: the experts outermost, `M` the
        mean rows one expert receives. Both come out of the op's own
        template through the general signature path, bound the way the walk
        binds them on the dispatch node."""
        from backend.arch.axis_propagation import infer_shape

        ins = [(
            Dim.symbol("B", 2),
            Dim.symbol("s_ctx", 64),
            Dim.symbol("d_model", 4096),
        )]
        dims = {"n_expert_copies": Dim.symbol("n_expert_copies", 128),
                "M": Dim.symbol("M", 8)}
        out = infer_shape("permute", _Node(3, in_ranks=(3,)), ins, dims)
        self.assertTrue(out[0].is_("n_expert_copies"))
        self.assertEqual(int(out[0]), 128)
        self.assertTrue(out[1].is_("M"))
        self.assertEqual(int(out[1]), 8)
        self.assertTrue(out[2].is_("d_model"))

    def test_combine_takes_its_token_axes_from_the_routing_operand(self):
        """The inverse: the expert axis and `M` go, and `B` / `s_ctx` come
        from the second operand, which is the only tensor here that still
        carries them. Positional, out of the templates."""
        from backend.arch.axis_propagation import infer_shape

        ins = [
            (Dim.symbol("n_expert_copies", 128), Dim.symbol("M", 8),
             Dim.symbol("d_model", 4096)),
            (Dim.symbol("B", 2), Dim.symbol("s_ctx", 64),
             Dim.symbol("n_experts_active", 8)),
        ]
        out = infer_shape("combine", _Node(3, in_ranks=(3, 3)), ins, {})
        self.assertTrue(out[0].is_("B"))
        self.assertTrue(out[1].is_("s_ctx"))
        self.assertTrue(out[2].is_("d_model"))
        self.assertEqual([int(x) for x in out], [2, 64, 4096])

    def test_axis_view_split_folds_and_marker_preserves(self):
        from backend.arch.axis_propagation import infer_shape

        seq = Dim.symbol("s_ctx", 64)
        dim = Dim.symbol("dim", 128)
        ins = [(Dim.symbol("B", 1), seq, dim)]
        # The collapse moved upstream: an axis-named view_split factors the
        # sequence into (slots, window) — exact product — and
        # token_pool_compressor is the shape-preserving KV-law marker on the
        # already-pooled latent.
        folded = infer_shape(
            "view_split", _Node(4, axis=1, in_ranks=(3,),
                                dims_raw={"s_slots": "", "window": ""}), ins,
            {"s_slots": Dim.symbol("s_slots", 16),
             "window": Dim.symbol("window", 4)})
        self.assertTrue(folded[0].is_("B"))
        self.assertEqual(int(folded[1]), 16)
        self.assertEqual(int(folded[2]), 4)
        self.assertTrue(folded[3].is_("dim"))

        pooled_in = [(Dim.symbol("B", 1), Dim.symbol("s_ctx", 16), dim)]
        pooled = infer_shape(
            "token_pool_compressor", _Node(3, in_ranks=(3,)), pooled_in,
            {"compress_ratio": Dim.symbol("compress_ratio", 4)})
        self.assertTrue(pooled[0].is_("B"))
        self.assertEqual(int(pooled[1]), 16)
        self.assertTrue(pooled[2].is_("dim"))

        # Exact product: a fold whose factors do not multiply back to the
        # split axis is a shape error, never a rounded tail.
        node = _Node(4, axis=1, in_ranks=(3,),
                     dims_raw={"s_slots": "", "window": ""})
        self.assertEqual(shape_consistency_errors(
            "view_split", node, [(1, 64, 128)], (1, 16, 4, 128)), [])
        self.assertTrue(shape_consistency_errors(
            "view_split", node, [(1, 66, 128)], (1, 17, 4, 128)))
        # The split axis must exist on the input.
        with self.assertRaisesRegex(ValueError, "outside input rank"):
            infer_shape(
                "view_split", _Node(4, axis=3, in_ranks=(3,),
                                    dims_raw={"s_slots": "", "window": ""}),
                ins, {"s_slots": Dim.symbol("s_slots", 16),
                      "window": Dim.symbol("window", 4)})

        merged = infer_shape(
            "spatial_merge", _Node(3, in_ranks=(3,)), ins,
            {"n_spatial_merge": Dim.symbol("n_spatial_merge", 2)})
        self.assertEqual(int(merged[1]), 16)
        self.assertEqual(int(merged[2]), 512)
        self.assertIn("s_ctx", merged[1].names)
        self.assertIn("dim", merged[2].names)


class TestCallSiteDimsAreOwnedByTheOps(unittest.TestCase):
    """Which ops put a requirement on a call site's `dims:` is the OPS'
    fact, measured off their own DimMaps.

    This used to be a two-name table beside `call_site_dims_error`
    (`view_merge`, `slice`) whose stated reason was that every other op's
    DimMap "reads only its operands' shapes". `view_split`'s does not: it
    takes the names of the two axes it cuts into from the call site's
    `dims:`, in authored order, so a stray `out:` there became the outer
    axis's NAME. The spec loaded, resolved and walked, and failed three
    nodes later on the width a `linear` expected.

    The route here is structurally different from the declaration it
    checks: it RUNS each op's DimMap over a `dims_raw` that records what
    was read, and demands a contract from every op that read one. A new
    reshape op that reads its call site's dims and declares no contract
    goes red here with nothing else saying so.
    """

    def _reading_ops(self):
        from backend.arch.ops import OP_REGISTRY

        found = set()
        for name, spec in sorted(OP_REGISTRY.items()):
            read = []

            class _Recording(dict):
                def __iter__(self):
                    read.append(True)
                    return super().__iter__()

                def __contains__(self, key):
                    read.append(True)
                    return super().__contains__(key)

                def get(self, key, default=None):
                    read.append(True)
                    return super().get(key, default)

                def __getitem__(self, key):
                    read.append(True)
                    return super().__getitem__(key)

            probe = ShapeProbe.probe()
            object.__setattr__(probe, "dims_raw",
                               _Recording({"out": 8, "start": 0}))
            for rank in range(2, 6):
                try:
                    dim_map(spec, probe,
                            in_ranks=(rank,) * max(1, len(spec.operand_shapes)))
                except (ValueError, IndexError, KeyError, TypeError,
                        AttributeError):
                    continue
            if read:
                found.add(name)
        return found

    def test_an_op_whose_dimmap_reads_the_call_site_declares_a_contract(self):
        from backend.arch.ops import OP_REGISTRY

        reading = self._reading_ops()
        self.assertTrue(reading, "the probe recorded nothing — it stopped "
                                 "reaching any DimMap")
        missing = sorted(name for name in reading
                         if OP_REGISTRY[name].call_site_dims_contract is None)
        self.assertEqual(missing, [], (
            "these ops' DimMaps read the call site's `dims:` and the ops say "
            "nothing about what may be written there, so an author's stray "
            "key is read as data: " + ", ".join(missing)))
        self.assertLessEqual({"view_split", "slice"}, reading,
                             "the two DimMaps that read `dims_raw` today")

    def test_a_view_split_refuses_the_key_it_would_read_as_a_name(self):
        from backend.arch.axis_propagation import call_site_dims_error

        self.assertIn("out", call_site_dims_error(
            "view_split", {"out": 512, "d_head": 128}) or "")
        self.assertIsNone(call_site_dims_error(
            "view_split", {"n_heads": 4, "d_head": 128}))
        self.assertIsNone(call_site_dims_error(
            "view_split", {"in": 512, "n_kv_heads": 4, "d_head": 128}))
        self.assertIn("both", call_site_dims_error(
            "view_split", {"n_heads": 4}) or "")


if __name__ == "__main__":
    unittest.main()
