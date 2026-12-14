"""The generic conv-merge ViT tower and its row-wise newline interleave."""
from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.program import Program
from backend.arch.eval.dim import value_of
from backend.arch.eval.transforms import Deployment
from backend.arch.loader import SpecLoader


COMPONENT = (PROJECT_ROOT / "backend" / "arch" / "components" / "library"
             / "vit_convmerge_newline_tower.yaml")


def _model() -> str:
    return textwrap.dedent("""\
        match:
          model_type: [test_vit_convmerge_newline]
          model_id: [test_vit_convmerge_newline]
        dims:
          d_model: config.hidden_size
          n_vocab: config.vocab_size
          d_vis_model: config.vision_config.hidden_size
          n_vis_heads: config.vision_config.num_attention_heads
          d_vis_head: d_vis_model // n_vis_heads
          d_vis_ffn: config.vision_config.intermediate_size
          n_vis_layers: config.vision_config.num_hidden_layers
          n_vis_channels: config.vision_config.num_channels
          s_patch: config.vision_config.patch_size
          n_spatial_merge: config.vision_config.spatial_merge_size
          s_vis_max_image: config.vision_config.max_image_size
          n_vis_pos_slots: "(s_vis_max_image // s_patch) ** 2 + 1"
        model_inputs:
          input_ids: { kind: tokens }
          pixel_values: { kind: image, axes: [n_img, img_h, img_w] }
        model:
          - { name: embed, op: embedding, inputs: [input_ids],
              boundary_role: input_embedding,
              dims: { n_vocab: n_vocab, d_model: d_model },
              weight_axes: [{ replicated: true }, { replicated: true }] }
          - name: vit
            group: true
            aux_kind: vision
            checkpoint: { root: "" }
            layers:
              - { name: vit.patchify, op: patchify, inputs: [pixel_values],
                  dims: { patch: s_patch, temporal: "1",
                          channels: n_vis_channels,
                          align: s_patch * n_spatial_merge },
                  segment: item, source_anchor: "a test processor" }
              - { name: vit, template: vit_convmerge_newline_tower,
                  inputs: [vit.patchify] }
          - { name: merge, op: scatter_rows_replace, inputs: [embed, vit],
              prompt_slots: { domain: pixel_values, defines: true,
                              source_anchor: "a test merge" } }
          - { name: head, op: linear, boundary_role: output_head,
              inputs: [merge], dims: { in: d_model, out: n_vocab },
              weight_axes: [{ replicated: true }, { replicated: true }] }
    """)


def _program() -> Program:
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        (base / "models").mkdir()
        os.symlink(
            PROJECT_ROOT / "backend" / "arch" / "components",
            base / "components", target_is_directory=True)
        (base / "models" / "test_vit_convmerge_newline.yaml").write_text(
            _model())
        resolved = SpecLoader(base_dir=str(base)).match(
            {
                "model_type": "test_vit_convmerge_newline",
                "model_id": "test_vit_convmerge_newline",
                "hidden_size": 8,
                "vocab_size": 16,
                "torch_dtype": "bfloat16",
                "vision_config": {
                    "hidden_size": 8,
                    "num_attention_heads": 2,
                    "intermediate_size": 16,
                    "num_hidden_layers": 1,
                    "num_channels": 3,
                    "patch_size": 2,
                    "spatial_merge_size": 2,
                    "max_image_size": 8,
                },
            },
            model_id="test_vit_convmerge_newline",
        )
        return Program.of(resolved)


class TestVitConvmergeNewlineTower(unittest.TestCase):
    def test_the_library_component_is_generic_and_declares_no_local_symbols(self):
        text = COMPONENT.read_text()
        self.assertNotIn("dim_symbols:", text)
        self.assertNotIn("# UNRESOLVED", text)
        self.assertNotIn("tencent/Hy4", text)
        component = SpecLoader()._component_lib[
            "vit_convmerge_newline_tower"]
        self.assertEqual(component.role, "aux_block")
        self.assertEqual(
            component.graph["vit.perceive.newline_concat"].axis, 2)

    def test_position_slots_are_derived_from_config_not_a_checkpoint(self):
        program = _program()
        self.assertEqual(program.resolved.dim_values["s_vis_max_image"], 8)
        self.assertEqual(program.resolved.dim_values["n_vis_pos_slots"], 17)
        self.assertEqual(program.resolved.spec.dim_symbols, {})
        self.assertNotIn(
            "checkpoint.",
            program.resolved.spec.dims["n_vis_pos_slots"])

    def test_the_newline_is_interleaved_row_wise(self):
        program = _program()
        media = {"pixel_values": {"n_img": 1, "img_h": 16, "img_w": 16}}
        deployment = Deployment(program).at(batch=1, media=media)
        self.assertEqual(deployment.media_tokens()["pixel_values"], 20)
        node = next(node for node in program.nodes()
                    if node.name == "vit.perceive.sequence")
        analysis = deployment.during("encode", stack="vit").analyze()
        shape = analysis.shapes.values[node.uid].out
        self.assertEqual(int(value_of(shape[-2])), 20)
        self.assertEqual(int(value_of(shape[-1])), 8)


if __name__ == "__main__":
    unittest.main()
