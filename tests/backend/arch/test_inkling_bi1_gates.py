"""Direct unit & counterfactual tests for Inkling B-I1 deliverables:

- Gate G1: reject undeclared ghost `dims:` keys on `custom_ops` call sites
  (blocks, components, standalone component YAML, and model-level `op:` layers).
- Gate G3: promote unwired weight-owning projections inside components and
  backbone blocks to hard `dead_end_weighted_projection` findings under the
  `structural` lever (while respecting `boundary_role: output_head` and
  leaving parameterless / bare-parameter nodes to `_unread_parameters`).
- Slice-offset ownership: B-I1's shape-consistency check must not duplicate
  Qwen B-Q2's `_slice_offsets.py` gate; overlapping/omitted sibling slices are
  owned by the B-Q2 line when the merge batch is assembled.
- Library components:
  * `router_noaux_tc` and `router_noaux_tc_expert_bias` prune their three
    group-routing nodes when `n_expert_groups == n_groups_active` and keep
    them when `n_expert_groups > n_groups_active`.
  * `perception_encoder_block` requires and forwards its `act` slot to
    `perception_encoder_mlp` across both `Program.of` and `specialize_block`.
  * `inkling_local_attention` and `inkling_global_attention` wire the learned
    relative-position branch (`wr_du -> rel_split_heads -> rel_logits_proj
    (linear_param, stored_axes=[1,0]) -> rel_bias -> qk_biased -> softmax`)
    with zero dead-end projections, zero shape mismatches, transposed disk
    storage, and clean TP8 + CP2(ulysses/pcp) analysis.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

import yaml

from backend.arch.block_synthesis import specialize_block
from backend.arch.eval.program import Program
from backend.arch.eval.projection import project_model
from backend.arch.eval.transforms import Deployment
from backend.arch.layout.parallel_config import ParallelConfig
from backend.arch.layout.weight_endpoints import WeightGeometry
from backend.arch.loader import SpecLoader
from backend.arch.spec_parsing import parse_component_source
from backend.arch.validate._ablation import AblationLever
from backend.arch.validate._shapes import _run_shape_consistency_check
from backend.arch.validate._structural import (
    _collect_templates,
    _dead_end_warnings,
    run_dead_end_projection_check,
)
from tests.snapshots import own_walk


def _load_inline_spec(loader: SpecLoader, raw_spec: dict):
    with tempfile.TemporaryDirectory() as tmp:
        models_dir = Path(tmp) / "models"
        models_dir.mkdir()
        path = models_dir / f"{raw_spec['match']['model_type'][0]}.yaml"
        path.write_text(yaml.safe_dump(raw_spec))
        return loader.load_model_spec(str(path))


def _minimal_spec(blocks: dict, *, extra_dims: dict | None = None,
                  custom_ops: dict | None = None,
                  per_layer: dict | None = None,
                  block_template: str = "blk",
                  extra_layers: list | None = None) -> dict:
    dims = {
        "d_model": "config.hidden_size",
        "n_vocab": "config.vocab_size",
        "n_layers": "config.num_hidden_layers",
    }
    if extra_dims:
        dims.update(extra_dims)
    layer_entry = {
        "name": "layers",
        "inputs": ["embed"],
        "repeat": "n_layers",
        "streams": {"hidden": {"edge_kind": "activation", "carries": True}},
    }
    if per_layer is not None:
        layer_entry["per_layer"] = per_layer
    else:
        layer_entry["template"] = block_template
    model = [
        {
            "name": "embed",
            "op": "embedding",
            "inputs": ["input_ids"],
            "boundary_role": "input_embedding",
            "dims": {"n_vocab": "n_vocab", "d_model": "d_model"},
            "weight_axes": [
                {"world": "attention", "parts": "n_vocab", "fit": "pad"},
                {"replicated": True},
            ],
        },
        layer_entry,
    ]
    if extra_layers:
        model.extend(extra_layers)
    model.append({
        "name": "head",
        "op": "linear",
        "inputs": [model[-1]["name"]],
        "boundary_role": "output_head",
        "dims": {"in": "d_model", "out": "n_vocab"},
        "weight_axes": [
            {"world": "attention", "parts": "n_vocab", "fit": "pad"},
            {"replicated": True},
        ],
    })
    spec = {
        "match": {"model_type": ["bi1_synth"]},
        "model_inputs": {"input_ids": {"kind": "tokens"}},
        "dims": dims,
        "blocks": blocks,
        "model": model,
    }
    if custom_ops is not None:
        spec["custom_ops"] = custom_ops
    return spec


class TestGateG1CustomOpGhostDims(unittest.TestCase):
    """Gate G1: undeclared ghost keys in `dims:` / `dim:` on custom_ops."""

    _CUSTOM_OP: ClassVar[dict] = {
        "rel_contract": {
            "flops": "2 * B * H * S * d_rel_logits * d_rel_proj",
            "params": "d_rel_logits * d_rel_proj",
            "signature": {"x": ["B", "H", "S", "d_rel_logits"]},
            "shape_kind": "axis_replace",
            "out_key": "d_rel_proj",
            "couples_on": ["d_rel_logits"],
            "description": "Synthetic custom op for G1 ghost-dim gate tests.",
        }
    }

    def setUp(self):
        self.loader = SpecLoader()

    def test_block_node_ghost_dim_is_rejected(self):
        raw = _minimal_spec(
            blocks={
                "blk": {
                    "input_kinds": ["activation"], "graph": {
                        "proj": {
                            "op": "rel_contract",
                            "in": "x",
                            "dims": {
                                "d_model": "n_heads",
                                "d_rel_logits": "d_rel_logits",
                                "d_rel_proj": "d_rel_proj",
                            },
                        }
                    },
                    "outputs": ["proj"],
                }
            },
            extra_dims={
                "n_heads": "config.num_attention_heads",
                "d_rel_logits": "config.d_rel",
                "d_rel_proj": "config.rel_extent",
            },
            custom_ops=self._CUSTOM_OP,
        )
        with self.assertRaisesRegex(ValueError, "undeclared dim key.*d_model"):
            _load_inline_spec(self.loader, raw)

    def test_block_node_declared_dims_accepted(self):
        raw = _minimal_spec(
            blocks={
                "blk": {
                    "input_kinds": ["activation"], "graph": {
                        "proj": {
                            "op": "rel_contract",
                            "in": "x",
                            "dims": {
                                "H": "n_heads",
                                "d_rel_logits": "d_rel_logits",
                                "d_rel_proj": "d_rel_proj",
                            },
                        }
                    },
                    "outputs": ["proj"],
                }
            },
            extra_dims={
                "n_heads": "config.num_attention_heads",
                "d_rel_logits": "config.d_rel",
                "d_rel_proj": "config.rel_extent",
            },
            custom_ops=self._CUSTOM_OP,
        )
        spec = _load_inline_spec(self.loader, raw)
        self.assertIsNotNone(spec)

    def test_model_layer_ghost_dim_is_rejected(self):
        raw = _minimal_spec(
            blocks={"blk": {"input_kinds": ["activation"], "graph": {"id": {"op": "silu", "in": "x", "dim": "d_model"}}, "outputs": ["id"]}},
            extra_dims={
                "n_heads": "config.num_attention_heads",
                "d_rel_logits": "config.d_rel",
                "d_rel_proj": "config.rel_extent",
            },
            custom_ops=self._CUSTOM_OP,
            extra_layers=[{
                "name": "side_custom",
                "op": "rel_contract",
                "inputs": ["layers"],
                "dims": {
                    "ghost_axis": "n_heads",
                    "d_rel_logits": "d_rel_logits",
                    "d_rel_proj": "d_rel_proj",
                },
            }],
        )
        with self.assertRaisesRegex(ValueError, "undeclared dim key.*ghost_axis"):
            _load_inline_spec(self.loader, raw)

    def test_standalone_component_ghost_dim_is_rejected(self):
        comp_yaml = {
            "custom_ops": self._CUSTOM_OP,
            "role": "attention",
            "inputs": ["x"],
            "input_kinds": ["activation"], "graph": {
                "proj": {
                    "op": "rel_contract",
                    "in": "x",
                    "dims": {
                        "d_model": "n_heads",
                        "d_rel_logits": "d_rel_logits",
                        "d_rel_proj": "d_rel_proj",
                    },
                }
            },
            "outputs": ["proj"],
        }
        with self.assertRaisesRegex(ValueError, "undeclared dim key.*d_model"):
            parse_component_source(comp_yaml, identity="ghost_comp")


class TestGateG3DeadEndWeightedProjection(unittest.TestCase):
    """Gate G3: unwired weight-owning projection fails publish gate."""

    def setUp(self):
        self.loader = SpecLoader()
        self.cfg = {
            "model_type": "bi1_synth",
            "torch_dtype": "bfloat16",
            "hidden_size": 64,
            "vocab_size": 128,
            "num_hidden_layers": 2,
        }

    def test_unwired_linear_projection_is_flagged(self):
        raw = _minimal_spec(blocks={
            "blk": {
                "input_kinds": ["activation"], "graph": {
                    "main_proj": {
                        "op": "linear",
                        "in": "x",
                        "dims": {"in": "d_model", "out": "d_model"},
                        "weight_axes": [{"replicated": True}, {"replicated": True}],
                    },
                    "wr_du": {
                        "op": "linear",
                        "in": "x",
                        "dims": {"in": "d_model", "out": "d_model"},
                        "weight_axes": [{"replicated": True}, {"replicated": True}],
                    },
                },
                "outputs": ["main_proj"],
            }
        })
        res = self.loader.resolve(_load_inline_spec(self.loader, raw), self.cfg)
        findings = run_dead_end_projection_check(res)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].kind, "dead_end_weighted_projection")
        self.assertEqual(findings[0].node, "wr_du")
        self.assertEqual(findings[0].lever, AblationLever.STRUCTURAL)

    def test_weighted_projection_error_replaces_dead_end_warning(self):
        """G3 owns weighted dead ends; it does not add a second severity.

        The counterfactual has both a weighted and a non-weighted dead node.
        The former must be a gate error only, while the latter remains an
        ordinary `dead_end_node` warning.
        """
        raw = _minimal_spec(blocks={
            "blk": {
                "input_kinds": ["activation"], "graph": {
                    "main_proj": {
                        "op": "linear",
                        "in": "x",
                        "dims": {"in": "d_model", "out": "d_model"},
                        "weight_axes": [{"replicated": True}, {"replicated": True}],
                    },
                    "wr_du": {
                        "op": "linear",
                        "in": "x",
                        "dims": {"in": "d_model", "out": "d_model"},
                        "weight_axes": [{"replicated": True}, {"replicated": True}],
                    },
                    "bare_param": {
                        "op": "parameter_vector",
                        "dim": "d_model",
                        "weight_axes": [{"replicated": True}],
                    },
                },
                "outputs": ["main_proj"],
            }
        })
        res = self.loader.resolve(_load_inline_spec(self.loader, raw), self.cfg)
        errors = run_dead_end_projection_check(res)
        warnings = _dead_end_warnings(res, _collect_templates(res))

        self.assertEqual(
            [(f.template, f.node) for f in errors],
            [("blk", "wr_du")],
        )
        dead_end_details = [
            f.detail for f in warnings if f.kind == "dead_end_node"]
        self.assertEqual(len(dead_end_details), 1)
        self.assertIn("node 'bare_param'", dead_end_details[0])
        self.assertNotIn("node 'wr_du'", dead_end_details[0])

    def test_wired_projection_and_output_head_exempt_pass(self):
        raw = _minimal_spec(blocks={
            "blk": {
                "input_kinds": ["activation"], "graph": {
                    "main_proj": {
                        "op": "linear",
                        "in": "x",
                        "dims": {"in": "d_model", "out": "d_model"},
                        "weight_axes": [{"replicated": True}, {"replicated": True}],
                    },
                    "wr_du": {
                        "op": "linear",
                        "in": "x",
                        "dims": {"in": "d_model", "out": "d_model"},
                        "weight_axes": [{"replicated": True}, {"replicated": True}],
                    },
                    "merged": {"op": "add", "in": ["main_proj", "wr_du"], "dim": "d_model"},
                    "side_head": {
                        "op": "linear",
                        "in": "merged",
                        "boundary_role": "output_head",
                        "dims": {"in": "d_model", "out": "n_vocab"},
                        "weight_axes": [{"replicated": True}, {"replicated": True}],
                    },
                    "bare_param": {
                        "op": "parameter_vector",
                        "dim": "d_model",
                        "weight_axes": [{"replicated": True}],
                    },
                },
                "outputs": ["merged"],
            }
        })
        res = self.loader.resolve(_load_inline_spec(self.loader, raw), self.cfg)
        self.assertEqual(run_dead_end_projection_check(res), [])


class TestSliceOffsetGateOwnership(unittest.TestCase):
    """B-Q2's `_slice_offsets.py` is the sole slice-offset/overlap owner."""

    def setUp(self):
        self.loader = SpecLoader()
        self.cfg = {
            "model_type": "bi1_synth",
            "torch_dtype": "bfloat16",
            "hidden_size": 64,
            "intermediate_size": 32,
            "vocab_size": 128,
            "num_hidden_layers": 1,
        }

    def _run_slice_block(self, gate_dims: dict, up_dims: dict):
        raw = _minimal_spec(
            extra_dims={"d_ffn": "config.intermediate_size"},
            blocks={
                "blk": {
                    "input_kinds": ["activation"], "graph": {
                        "fused": {
                            "op": "linear",
                            "in": "x",
                            "dims": {"in": "d_model", "out": "2 * d_ffn"},
                            "weight_axes": [{"replicated": True}, {"replicated": True}],
                        },
                        "gate_slice": {"op": "slice", "in": "fused", "dims": gate_dims},
                        "up_slice": {"op": "slice", "in": "fused", "dims": up_dims},
                        "joined": {"op": "mul", "in": ["gate_slice", "up_slice"], "dim": "d_ffn"},
                        "down": {
                            "op": "linear",
                            "in": "joined",
                            "dims": {"in": "d_ffn", "out": "d_model"},
                            "weight_axes": [{"replicated": True}, {"replicated": True}],
                        },
                    },
                    "outputs": ["down"],
                }
            },
        )
        res = self.loader.resolve(_load_inline_spec(self.loader, raw), self.cfg)
        mr = project_model(res, checkpoint=True)
        return _run_shape_consistency_check(res, mr.block_results)

    def test_shape_consistency_does_not_duplicate_bq2_slice_gate(self):
        """A repeated slice offset is B-Q2's finding, not a second owner.

        B-I1 deliberately emits no slice-offset finding here. Once B-Q2 is
        merged into the batch, `run_slice_offset_check` owns this defect in
        `slice_offset_errors` / `slice_offset_warnings`.
        """
        issues = self._run_slice_block(
            {"in": "2 * d_ffn", "out": "d_ffn", "start": "0"},
            {"in": "2 * d_ffn", "out": "d_ffn"},
        )
        kinds = {
            "overlapping_slice",
            "slice_interval_overlap",
            "slice_start_omitted",
            "slice_out_of_bounds",
            "slice_segment_misaligned",
        }
        self.assertEqual([f for f in issues if f.kind in kinds], [])


class TestLibraryComponentsBI1(unittest.TestCase):
    """Direct tests for router_noaux_tc{,_expert_bias}, perception_encoder_block,
    and inkling_{local,global}_attention."""

    def setUp(self):
        self.loader = SpecLoader()

    def test_router_noaux_tc_and_expert_bias_group_pruning(self):
        for comp_name in ("router_noaux_tc", "router_noaux_tc_expert_bias"):
            raw = _minimal_spec(
                extra_dims={
                    "n_experts": "config.n_routed_experts",
                    "n_expert_groups": "config.n_group",
                    "n_groups_active": "config.topk_group",
                    "n_experts_active": "config.num_experts_per_tok",
                },
                blocks={
                    "blk": {
                        "input_kinds": ["activation"], "graph": {
                            "gate": {"op": comp_name, "in": "x"},
                            "pass_x": {"op": "add", "in": ["x", "x"], "dim": "d_model"},
                        },
                        "outputs": ["pass_x"],
                    }
                },
            )
            spec = _load_inline_spec(self.loader, raw)
            base_cfg = {
                "model_type": "bi1_synth",
                "torch_dtype": "bfloat16",
                "hidden_size": 64,
                "vocab_size": 128,
                "num_hidden_layers": 1,
                "n_routed_experts": 16,
                "num_experts_per_tok": 2,
                "routed_scaling_factor": 1.0,
            }
            # n_group == topk_group == 1 -> group routing nodes pruned
            res_ungrouped = self.loader.resolve(spec, {**base_cfg, "n_group": 1, "topk_group": 1})
            ops_ungrouped = {
                n.op for n in Program.of(res_ungrouped).nodes()
                if n.parent and n.parent.op == comp_name
            }
            self.assertNotIn("group_top2_sum", ops_ungrouped, comp_name)
            self.assertNotIn("group_mask_apply", ops_ungrouped, comp_name)

            # n_group == 4 > topk_group == 2 -> group routing nodes retained
            res_grouped = self.loader.resolve(spec, {**base_cfg, "n_group": 4, "topk_group": 2})
            ops_grouped = {
                n.op for n in Program.of(res_grouped).nodes()
                if n.parent and n.parent.op == comp_name
            }
            self.assertIn("group_top2_sum", ops_grouped, comp_name)
            self.assertIn("group_mask_apply", ops_grouped, comp_name)

    def test_perception_encoder_block_act_slot_forwarding_and_required(self):
        comp = self.loader.component("perception_encoder_block")
        # Missing `act` must fail in specialize_block (no default).
        with self.assertRaisesRegex(ValueError, "forwards parameter <act>"):
            specialize_block(
                comp, "perception_encoder_block",
                {"attn": "perception_encoder_attention"},
            )
        # Binding `act` forwards into `mlp.params["act"]`.
        spec_blk = specialize_block(
            comp, "perception_encoder_block",
            {"attn": "perception_encoder_attention", "act": "gelu"},
        )
        self.assertEqual(spec_blk.graph["mlp"].params["act"], "gelu")

        # Inline forwarding via SpecTreeWalker resolves `<act>` to the bound op.
        for act_op in ("quick_gelu", "gelu"):
            raw = _minimal_spec(
                extra_dims={
                    "d_vis_model": "config.hidden_size",
                    "n_vis_heads": "config.num_attention_heads",
                    "d_vis_head": "config.head_dim",
                    "d_vis_ffn": "config.intermediate_size",
                },
                blocks={
                    "blk": {
                        "input_kinds": ["activation"], "graph": {
                            "pe": {
                                "op": "perception_encoder_block",
                                "in": "x",
                                "params": {
                                    "attn": "perception_encoder_attention",
                                    "act": act_op,
                                },
                            }
                        },
                        "outputs": ["pe"],
                    }
                },
            )
            cfg = {
                "model_type": "bi1_synth",
                "torch_dtype": "bfloat16",
                "hidden_size": 64,
                "num_attention_heads": 4,
                "head_dim": 16,
                "intermediate_size": 128,
                "vocab_size": 128,
                "num_hidden_layers": 1,
            }
            res = self.loader.resolve(_load_inline_spec(self.loader, raw), cfg)
            mlp_act_ops = [
                n.op for n in Program.of(res).nodes()
                if n.name == "act" and n.parent and n.parent.op == "perception_encoder_mlp"
            ]
            self.assertEqual(mlp_act_ops, [act_op])

    def test_inkling_local_and_global_attention_rel_bias_and_parallel(self):
        raw = _minimal_spec(
            extra_dims={
                "n_heads": "config.num_attention_heads",
                "d_head": "config.head_dim",
                "n_kv_heads": "config.num_key_value_heads",
                "n_kv_heads_swa": "config.swa_num_key_value_heads",
                "s_window": "config.sliding_window_size",
                "s_conv_kernel": "config.sconv_kernel_size",
                "d_rel_proj": "config.rel_extent",
                "d_rel_logits": "config.d_rel",
            },
            blocks={
                "blk_local": {
                    "input_kinds": ["activation"], "graph": {"attn": {"op": "inkling_local_attention", "in": "x"}},
                    "outputs": ["attn"],
                },
                "blk_global": {
                    "input_kinds": ["activation"],
                    "graph": {"attn": {"op": "inkling_global_attention", "in": "x"}},
                    "outputs": ["attn"],
                },
            },
            per_layer={
                "assign": [
                    {"type": "local", "stride": "2", "offset": "0"},
                    {"type": "global", "rest": True},
                ],
                "map": {
                    "local": {"template": "blk_local"},
                    "global": {"template": "blk_global"},
                },
            },
        )
        cfg = {
            "model_type": "bi1_synth",
            "torch_dtype": "bfloat16",
            "hidden_size": 4096,
            "num_attention_heads": 64,
            "head_dim": 128,
            "num_key_value_heads": 8,
            "swa_num_key_value_heads": 16,
            "sliding_window_size": 512,
            "sconv_kernel_size": 4,
            "rel_extent": 1024,
            "d_rel": 16,
            "vocab_size": 32768,
            "num_hidden_layers": 4,
        }
        res = self.loader.resolve(_load_inline_spec(self.loader, raw), cfg)
        self.assertEqual(run_dead_end_projection_check(res), [])
        mr = project_model(res, batch=1, input_tokens=1024, checkpoint=True)
        self.assertEqual(_run_shape_consistency_check(res, mr.block_results), [])

        prog = Program.of(res)
        # Verify rel_logits_proj uses transposed disk storage via stored_axes=[1, 0].
        analysis_single = own_walk(
            Deployment(prog).at(batch=1, input_tokens=1024),
            why="synthetic B-I1 inkling_{local,global}_attention verification",
        )
        logical_shapes = {}
        checkpoint_shapes = {}
        for n in prog.nodes():
            if n.name == "rel_logits_proj":
                self.assertEqual(n.stored_axes, (1, 0))
                tensors = analysis_single.storage.values.get(n.uid) or ()
                geom = WeightGeometry.of(n, n.declaration.weight_shape, tensors)
                logical_shapes[n.template] = [tuple(int(d) for d in t.shape) for t in tensors]
                checkpoint_shapes[n.template] = [
                    tuple(int(d) for d in geom.to_checkpoint(t.shape)) for t in tensors
                ]
        self.assertEqual(logical_shapes["blk_local"], [(512, 16)])
        self.assertEqual(logical_shapes["blk_global"], [(1024, 16)])
        self.assertEqual(checkpoint_shapes["blk_local"], [(16, 512)])
        self.assertEqual(checkpoint_shapes["blk_global"], [(16, 1024)])

        # Verify TP8 and CP2(ulysses / pcp) analyze cleanly.
        qk_biased_uids = [n.uid for n in prog.nodes() if n.name == "qk_biased"]
        self.assertEqual(len(qk_biased_uids), 2)
        for dep in (
            Deployment(prog).at(batch=1, input_tokens=1024).on(tp=8),
            Deployment(
                prog,
                config=ParallelConfig(tp_attention=4, tp_dense_ffn=4, cp=2, cp_scheme="ulysses"),
            ).at(batch=1, input_tokens=1024),
            Deployment(
                prog,
                config=ParallelConfig(tp_attention=4, tp_dense_ffn=4, cp=2, cp_scheme="pcp"),
            ).at(batch=1, input_tokens=1024),
        ):
            ans = own_walk(dep, why="synthetic B-I1 parallel layout verification")
            for uid in qk_biased_uids:
                self.assertIn(uid, ans.shapes.values)


if __name__ == "__main__":
    unittest.main()
