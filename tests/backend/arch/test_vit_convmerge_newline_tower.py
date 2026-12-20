"""The generic conv-merge ViT tower and its row-wise newline interleave."""
from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.program import Program
from backend.arch.eval.dim import value_of
from backend.arch.eval.transforms import Deployment
from backend.arch.loader import SpecLoader
from backend.arch.schema.graph import BlockGraph, GraphNode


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
                  segment: temporal_patch, source_anchor: "a test processor" }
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


def _video_model() -> str:
    return textwrap.dedent("""\
        match:
          model_type: [test_vit_convmerge_newline_video]
          model_id: [test_vit_convmerge_newline_video]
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
          pixel_values_videos:
            { kind: video, axes: [n_vid, vid_frames, vid_h, vid_w] }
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
                  segment: temporal_patch, source_anchor: "a test processor" }
              - { name: vit, template: vit_convmerge_newline_tower,
                  inputs: [vit.patchify],
                  dims: { n_img: n_img, img_h: img_h, img_w: img_w } }
          - { name: video, call: vit, inputs: [pixel_values_videos],
              dims: { n_img: "n_vid * ceiling(vid_frames / 1)",
                      img_h: vid_h, img_w: vid_w } }
          - { name: merge, op: scatter_rows_replace,
              inputs: [embed, vit, video],
              prompt_slots:
                { vit: { domain: pixel_values, defines: true,
                         source_anchor: "a test merge" },
                  video: { domain: pixel_values_videos, defines: true,
                           source_anchor: "a test merge" } } }
          - { name: head, op: linear, boundary_role: output_head,
              inputs: [merge], dims: { in: d_model, out: n_vocab },
              weight_axes: [{ replicated: true }, { replicated: true }] }
    """)


def _resolve_authored_model(model_text: str, model_type: str, config: dict):
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        (base / "models").mkdir()
        os.symlink(
            PROJECT_ROOT / "backend" / "arch" / "components",
            base / "components", target_is_directory=True)
        (base / "models" / f"{model_type}.yaml").write_text(model_text)
        return SpecLoader(base_dir=str(base)).match(
            config, model_id=model_type)


def _resolve_video_model(model_text: str | None = None):
    model_text = _video_model() if model_text is None else model_text
    return _resolve_authored_model(
        model_text,
        "test_vit_convmerge_newline_video",
        {
            "model_type": "test_vit_convmerge_newline_video",
            "model_id": "test_vit_convmerge_newline_video",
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
    )


def _video_program() -> Program:
    return Program.of(_resolve_video_model())


def _video_model_rebinding(dim: str, value: str) -> str:
    text = _video_model().replace(
        "dims: { n_img: n_img, img_h: img_h, img_w: img_w } }",
        f"dims: {{ n_img: n_img, img_h: img_h, img_w: img_w, "
        f"{dim}: {dim} }} }}")
    text = text.replace(
        "img_h: vid_h, img_w: vid_w } }",
        f"img_h: vid_h, img_w: vid_w, {dim}: {value} }} }}")
    assert text != _video_model()
    return text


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

    def test_a_video_call_rebinds_the_towers_item_and_grid_axes(self):
        """Two 8x4 frames each merge to two rows and one column.

        The newline column makes four rows per frame, so two frames hand over
        eight rows. The call rebinds the image tower's item/grid axes to the
        video's; it does not copy the tower or mix the image item count into
        the video walk.
        """
        program = _video_program()
        media = {
            "pixel_values": {"n_img": 1, "img_h": 16, "img_w": 16},
            "pixel_values_videos": {
                "n_vid": 1, "vid_frames": 2, "vid_h": 8, "vid_w": 4},
        }
        deployment = Deployment(program).at(batch=1, media=media)
        self.assertEqual(
            deployment.media_tokens(),
            {"pixel_values": 20, "pixel_values_videos": 8})
        analysis = deployment.during("encode", stack="video").analyze()
        node = next(node for node in program.nodes()
                    if node.name == "vit.perceive.sequence"
                    and node.stack_name == "video")
        shape = analysis.shapes.values[node.uid].out
        self.assertEqual(int(value_of(shape[0])), 2)
        self.assertEqual(int(value_of(shape[-2])), 4)
        self.assertEqual(
            int(value_of(shape[0])) * int(value_of(shape[-2])), 8)
        self.assertEqual(int(value_of(shape[-1])), 8)

    def test_runtime_dims_cannot_reach_a_layer_count_or_weight_geometry(self):
        layer_count = BlockGraph(
            inputs=["x"],
            graph={"layers": GraphNode(
                op="identity", inputs=["x"], chain="n_vis_layers")},
            outputs=["layers"],
            runtime_dims=("n_vis_layers",),
        )
        self.assertIn("counts layers", layer_count.runtime_dims_error())

        weight_geometry = BlockGraph(
            inputs=["x"],
            graph={"proj": GraphNode(
                op="linear", inputs=["x"],
                dims={"in": "runtime_width", "out": "runtime_width"})},
            outputs=["proj"],
            runtime_dims=("runtime_width",),
        )
        self.assertIn("stored geometry", weight_geometry.runtime_dims_error())

    def test_runtime_dims_cannot_reach_structure_through_a_nested_component(self):
        inner = BlockGraph(
            inputs=["x"],
            graph={"layers": GraphNode(
                op="identity", inputs=["x"], chain="depth")},
            outputs=["layers"],
        )
        outer = BlockGraph(
            inputs=["x"],
            graph={"tower": GraphNode(
                op="inner", inputs=["x"], dims={"depth": "n_img"})},
            outputs=["tower"],
            runtime_dims=("n_img",),
        )
        error = outer.runtime_dims_error({"inner": inner}.get)
        self.assertIn("n_img", error)
        self.assertIn("copy count", error)

    def test_runtime_dims_cannot_reach_a_custom_ops_weight_shape(self):
        model = textwrap.dedent("""\
            match: { model_type: [test_runtime_weight], model_id: [test_runtime_weight] }
            dims:
              d_model: config.hidden_size
              n_vocab: config.vocab_size
            custom_ops:
              review_weight:
                flops: "out * In"
                params: "out * In"
                signature: { x: [In] }
                shape_kind: axis_replace
                out_key: out
                couples_on: [In]
                description: test weight-bearing custom op
                weight_shape: [out, In]
            blocks:
              runtime_weight:
                runtime_dims: [img_w]
                input_kinds: [activation]
                graph:
                  proj: { op: review_weight, in: x, dims: { In: img_w, out: img_w } }
                outputs: [proj]
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, inputs: [input_ids],
                  boundary_role: input_embedding,
                  dims: { n_vocab: n_vocab, d_model: d_model } }
              - { name: weight, template: runtime_weight, inputs: [embed],
                  dims: { img_w: img_w } }
              - { name: head, op: linear, boundary_role: output_head,
                  inputs: [weight], dims: { in: d_model, out: n_vocab } }
        """)
        with pytest.raises(
                Exception,
                match=r"Component 'runtime_weight'.*runtime dim\(s\) \['img_w'\]"):
            _resolve_authored_model(
                model, "test_runtime_weight",
                {"model_type": "test_runtime_weight", "hidden_size": 8,
                 "vocab_size": 16})

    def test_runtime_dims_cannot_hide_in_an_open_component_parameter(self):
        model = textwrap.dedent("""\
            match: { model_type: [test_runtime_param], model_id: [test_runtime_param] }
            dims:
              d_model: config.hidden_size
              n_vocab: config.vocab_size
            blocks:
              review_inner:
                input_kinds: [activation]
                graph:
                  layers: { op: identity, in: x, chain: depth }
                outputs: [layers]
              review_outer:
                params:
                  inner: { kind: component }
                input_kinds: [activation]
                graph:
                  tower: { op: <inner>, in: x, dims: { depth: img_w } }
                outputs: [tower]
              review_wrapper:
                runtime_dims: [img_w]
                input_kinds: [activation]
                graph:
                  tower: { op: review_outer, in: x,
                           params: { inner: review_inner },
                           dims: { img_w: img_w } }
                outputs: [tower]
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, inputs: [input_ids],
                  boundary_role: input_embedding,
                  dims: { n_vocab: n_vocab, d_model: d_model } }
              - { name: wrapper, template: review_wrapper, inputs: [embed],
                  dims: { img_w: img_w } }
              - { name: head, op: linear, boundary_role: output_head,
                  inputs: [wrapper], dims: { in: d_model, out: n_vocab } }
        """)
        with pytest.raises(
                Exception,
                match=r"Component 'review_wrapper'.*runtime dim\(s\) \['img_w'\]"):
            _resolve_authored_model(
                model, "test_runtime_param",
                {"model_type": "test_runtime_param", "hidden_size": 8,
                 "vocab_size": 16})

    def test_runtime_dims_cannot_hide_in_a_forwarded_component_parameter(self):
        model = textwrap.dedent("""\
            match: { model_type: [test_runtime_forwarded], model_id: [test_runtime_forwarded] }
            dims:
              d_model: config.hidden_size
              n_vocab: config.vocab_size
            blocks:
              review_inner:
                input_kinds: [activation]
                graph:
                  layers: { op: identity, in: x, chain: depth }
                outputs: [layers]
              review_b:
                params:
                  inner: { kind: component }
                input_kinds: [activation]
                graph:
                  tower: { op: <inner>, in: x, dims: { depth: img_w } }
                outputs: [tower]
              review_a:
                params:
                  inner: { kind: component }
                input_kinds: [activation]
                graph:
                  tower: { op: review_b, in: x, params: { inner: <inner> } }
                outputs: [tower]
              review_top:
                runtime_dims: [img_w]
                input_kinds: [activation]
                graph:
                  tower: { op: review_a, in: x,
                           params: { inner: review_inner },
                           dims: { img_w: img_w } }
                outputs: [tower]
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, inputs: [input_ids],
                  boundary_role: input_embedding,
                  dims: { n_vocab: n_vocab, d_model: d_model } }
              - { name: top, template: review_top, inputs: [embed],
                  dims: { img_w: img_w } }
              - { name: head, op: linear, boundary_role: output_head,
                  inputs: [top], dims: { in: d_model, out: n_vocab } }
        """)
        with pytest.raises(
                Exception,
                match=r"Component 'review_top'.*runtime dim\(s\) \['img_w'\]"):
            _resolve_authored_model(
                model, "test_runtime_forwarded",
                {"model_type": "test_runtime_forwarded", "hidden_size": 8,
                 "vocab_size": 16})

    def test_a_call_cannot_rebind_the_tower_layer_count(self):
        with pytest.raises(Exception, match=r"n_vis_layers.*runtime_dims"):
            _resolve_video_model(_video_model_rebinding(
                "n_vis_layers", "vid_frames"))

    def test_a_call_cannot_rebind_a_weight_dim(self):
        with pytest.raises(Exception, match=r"d_vis_model.*runtime_dims"):
            _resolve_video_model(_video_model_rebinding(
                "d_vis_model", "vid_h"))

    def test_a_call_cannot_rebind_a_derived_or_undeclared_dim(self):
        with pytest.raises(Exception, match=r"n_expert_copies.*derived"):
            _resolve_video_model(_video_model_rebinding(
                "n_expert_copies", "n_vid"))
        with pytest.raises(Exception, match=r"n_media.*runtime_dims"):
            _resolve_video_model(_video_model_rebinding(
                "n_media", "n_vid"))


if __name__ == "__main__":
    unittest.main()
