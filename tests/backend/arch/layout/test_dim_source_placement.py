"""Falsifiable enum and behavioral gates for `DIM_SOURCE_PLACEMENT` and `DimSourceKind`."""
from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

from backend.arch.axis_propagation import DIM_SOURCE_KINDS, DimSource, DimSourceKind
from backend.arch.layout import geometry
from backend.arch.layout.edge import EdgeState
from backend.arch.layout.geometry import DIM_SOURCE_PLACEMENT, geometry_from_dim_map
from backend.arch.layout.layout import sharded
from backend.arch.layout.parallel_config import ParallelConfig
from backend.arch.layout.propagation import LayoutPropagation


UNPLACED_DIM_SOURCE_KINDS = frozenset({
    DimSourceKind.CONCAT,
    DimSourceKind.BROADCAST,
    DimSourceKind.SELECT,
    # A block-expanding selection is placed by its op's own hand-written law
    # (`layout.attention.dsa_topk_mask`, `layout.moe.topk`), which requires
    # the ranked block axis whole and replicates the token-index axis — the
    # same reason `select` is unplaced here.
    DimSourceKind.SELECT_EXPAND,
    DimSourceKind.CONST,
    DimSourceKind.EXTEND,
})


class TestDimSourcePlacementGate(unittest.TestCase):
    def test_dim_source_placement_keys_and_partition_reconcile_with_enum(self):
        self.assertTrue(
            all(isinstance(k, DimSourceKind) for k in DIM_SOURCE_PLACEMENT)
        )
        self.assertTrue(
            all(callable(handler) for handler in DIM_SOURCE_PLACEMENT.values())
        )
        self.assertEqual(DIM_SOURCE_KINDS, frozenset(k.value for k in DimSourceKind))
        mapped = frozenset(DIM_SOURCE_PLACEMENT)
        self.assertEqual(mapped & UNPLACED_DIM_SOURCE_KINDS, frozenset())
        self.assertEqual(mapped | UNPLACED_DIM_SOURCE_KINDS, frozenset(DimSourceKind))

    def test_dim_source_normalizes_enum_and_rejects_unknown_kinds(self):
        for member in DimSourceKind:
            self.assertIs(DimSource(member).kind, member)
            self.assertIs(DimSource(member.value).kind, member)
        for bad in ("not_a_real_kind", "", 123, None):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "unknown DimSource.kind"),
            ):
                DimSource(bad)

    def test_every_mapped_dim_source_kind_dispatches_in_geometry_from_dim_map(self):
        base_rule = LayoutPropagation.of(ParallelConfig(tp_attention=2), "prefill")
        rule = replace(base_rule, env={1: {"h": 4, "d": 8}})
        rep = rule.replicated()
        cut = sharded(rule.families["tp_attention"])
        node = SimpleNamespace(uid=1, op="custom_op", display_path="test_node")

        cases = (
            (
                DimSourceKind.FROM,
                (DimSource(DimSourceKind.FROM, ((0, 0),)),),
                EdgeState((cut,)),
                (8,),
                (cut,),
            ),
            (
                DimSourceKind.SPLIT,
                (
                    DimSource(DimSourceKind.SPLIT, ((0, 0),), part=0, dim_key="h"),
                    DimSource(DimSourceKind.SPLIT, ((0, 0),), part=1, dim_key="d"),
                ),
                EdgeState((cut,)),
                (32,),
                (cut, rep),
            ),
            (
                DimSourceKind.MERGE,
                (DimSource(DimSourceKind.MERGE, ((0, 0), (0, 1))),),
                EdgeState((cut, rep)),
                (8, 4),
                (cut,),
            ),
            (
                DimSourceKind.FRAMES,
                (DimSource(DimSourceKind.FRAMES, ((0, 0), (0, 1)), dim_key="temporal"),),
                EdgeState((cut, rep)),
                (4, 8),
                (cut,),
            ),
            (
                DimSourceKind.NEW,
                (DimSource(DimSourceKind.NEW, dim_key="d"),),
                EdgeState((rep,)),
                (8,),
                (rep,),
            ),
            (
                DimSourceKind.GRID,
                (DimSource(DimSourceKind.GRID, ((0, 0), (0, 1)), dim_key="patch"),),
                EdgeState((rep, rep)),
                (8, 8),
                (rep,),
            ),
            (
                DimSourceKind.FRAME_GRID,
                (DimSource(DimSourceKind.FRAME_GRID, ((0, 0), (0, 1), (0, 2))),),
                EdgeState((rep, rep, rep)),
                (4, 8, 8),
                (rep,),
            ),
            (
                DimSourceKind.MUL,
                (DimSource(DimSourceKind.MUL, ((0, 0),), part=1, dim_key="k"),),
                EdgeState((rep,)),
                (8,),
                (rep,),
            ),
            (
                DimSourceKind.DIV,
                (DimSource(DimSourceKind.DIV, ((0, 0),), part=1, dim_key="k"),),
                EdgeState((rep,)),
                (8,),
                (rep,),
            ),
            (
                DimSourceKind.CEIL_DIV,
                (DimSource(DimSourceKind.CEIL_DIV, ((0, 0),), part=1, dim_key="k"),),
                EdgeState((rep,)),
                (8,),
                (rep,),
            ),
        )
        tested = set()
        for kind, sources, state, shape, expected_layout in cases:
            tested.add(kind)
            with self.subTest(kind=kind.value):
                with mock.patch.object(geometry, "dim_map", return_value=sources):
                    _in_states, out_state = geometry_from_dim_map(
                        rule, node, [state], [shape]
                    )
                self.assertEqual(out_state.layout, expected_layout)
        self.assertEqual(tested, set(DIM_SOURCE_PLACEMENT))

        # Verify scaled and frames cut-input rejection paths too.
        for scaled_kind in (DimSourceKind.MUL, DimSourceKind.DIV, DimSourceKind.CEIL_DIV):
            with (
                self.subTest(cut_scaled=scaled_kind.value),
                mock.patch.object(
                    geometry,
                    "dim_map",
                    return_value=(DimSource(scaled_kind, ((0, 0),), part=1),),
                ),
                self.assertRaisesRegex(
                    ValueError, rf"is scaled \({scaled_kind.value}\) but arrives cut"
                ),
            ):
                geometry_from_dim_map(rule, node, [EdgeState((cut,))], [(8,)])
        with (
            mock.patch.object(
                geometry,
                "dim_map",
                return_value=(DimSource(DimSourceKind.FRAMES, ((0, 0), (0, 1))),),
            ),
            self.assertRaisesRegex(ValueError, "frames arrive cut"),
        ):
            geometry_from_dim_map(rule, node, [EdgeState((rep, cut))], [(4, 8)])

    def test_every_unmapped_dim_source_kind_refused_in_geometry_from_dim_map(self):
        rule = LayoutPropagation.of(ParallelConfig(), "prefill")
        node = SimpleNamespace(uid=1, op="custom_op", display_path="test_node")
        state = EdgeState((rule.replicated(),))
        unmapped = set(DimSourceKind) - set(DIM_SOURCE_PLACEMENT)
        self.assertEqual(unmapped, UNPLACED_DIM_SOURCE_KINDS)
        for kind in sorted(unmapped):
            with (
                self.subTest(kind=kind.value),
                mock.patch.object(geometry, "dim_map", return_value=(DimSource(kind),)),
                self.assertRaisesRegex(
                    ValueError, rf"'{kind.value}' is not a layout transfer"
                ),
            ):
                geometry_from_dim_map(rule, node, [state], [(4,)])


if __name__ == "__main__":
    unittest.main()
