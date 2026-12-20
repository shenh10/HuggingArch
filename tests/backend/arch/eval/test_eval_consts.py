"""Function constants: what a clamp clamps to, what beta a SiTU gate runs at.

An op says only THAT its math takes a real number beside its operands
(`OpSpec.consts`: `clamp` takes `clamp_limit`, `situ` takes `situ_beta` and
`situ_linear_beta`). Where a model publishes it is the spec's: its `dims:`
binds the symbol (kind `constant`) to a config field, in the config scope it
lives in, and a node or call site rebinds it with `dims:` — so a vision
tower's clamp reads the tower's bound, not the backbone's. The walk reads
each constant from the node's own frame and records it per node
(`Analysis.consts`); a constant the config does not publish is absent,
never defaulted.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.dim_resolution import resolve_dimensions
from backend.arch.eval.program import Program
from backend.arch.eval.transforms import Deployment
from backend.arch.ops import OP_REGISTRY
import backend.arch.dims as dims
from tests.snapshots import shared_loader, snapshot_config

_IMAGE = {"pixel_values": {"n_img": 1, "img_h": 224, "img_w": 224}}


def _deployment(model_id: str, config: dict | None = None) -> Deployment:
    resolved = shared_loader().match(
        config if config is not None else snapshot_config(model_id),
        model_id=model_id)
    return Deployment(Program.of(resolved)).at(input_tokens=128)


def _consts_by_op(analysis) -> dict:
    """`{(op, stack): {constants}}` over the walk, one entry per distinct
    binding — a key with two bindings would collapse to a set of two."""
    out: dict = {}
    for uid, consts in analysis.consts.values.items():
        node = analysis.program.by_uid(uid)
        out.setdefault((node.op, node.stack_name), set()).add(
            tuple(sorted(consts.items())))
    return out


def test_every_declared_constant_is_a_constant_symbol():
    """The op names the symbol; dims.yaml says what it is. A const that is
    not a registered `constant` would be read as an extent."""
    kinds = dims.kinds()
    for name, spec in OP_REGISTRY.items():
        for const in spec.consts:
            assert kinds.get(const) == "constant", (name, const)


@pytest.mark.parametrize("model_id, want", [
    ("deepseek-ai/DeepSeek-V4-Flash", {("clamp_limit", 10.0)}),
    ("zai-org/GLM-5.3-Flash", {("clamp_limit", 10.0)}),
    ("moonshotai/Kimi-K3", {("situ_beta", 4.0), ("situ_linear_beta", 25.0)}),
    ("Qwen/Qwen3-8B", set()),
])
def test_the_backbone_reads_the_spec_binding(model_id, want):
    analysis = _deployment(model_id).analyze()
    got = {pair for bindings in _consts_by_op(analysis).values()
           for binding in bindings for pair in binding}
    assert got == want


def test_a_vision_tower_reads_its_own_scope():
    """GLM-5.3 publishes the bound twice, 10.0 in each scope, so a tower that
    read the backbone's would go unnoticed. Move the tower's and see whose
    each clamp takes — fractional, too, since a bound is no extent."""
    config = snapshot_config("zai-org/GLM-5.3-Flash")
    config["vision_config"]["swiglu_limit"] = 7.5
    deployment = _deployment("zai-org/GLM-5.3-Flash", config).at(media=_IMAGE)
    backbone = _consts_by_op(deployment.analyze())
    assert backbone and all(b == {(("clamp_limit", 10.0),)}
                            for b in backbone.values())
    (vision,) = [e for e in deployment.encoders() if e.phase.stack == "vision"]
    tower = _consts_by_op(vision.analyze())
    assert tower and all(b == {(("clamp_limit", 7.5),)}
                         for b in tower.values())


def test_an_unpublished_constant_is_absent_not_defaulted():
    config = snapshot_config("zai-org/GLM-5.3-Flash")
    del config["vision_config"]["swiglu_limit"]
    deployment = _deployment("zai-org/GLM-5.3-Flash", config).at(media=_IMAGE)
    assert "vis_clamp_limit" not in deployment.program.resolved.dim_values
    (vision,) = [e for e in deployment.encoders() if e.phase.stack == "vision"]
    analysis = vision.analyze()
    clamps = [n for n in analysis.program.nodes() if n.op in ("clamp", "clamp_max")]
    assert {n.op for n in clamps} == {"clamp", "clamp_max"}
    assert not any(n.uid in analysis.consts.values for n in clamps)


def test_clamp_max_declares_clamp_limit_and_costs_one_bound():
    """`clamp_max` is upper-only (`min(x, clamp_limit)`) and `clamp` is
    two-sided (`min(max(x, -clamp_limit), clamp_limit)`); both take
    `clamp_limit`, but the one-sided form performs one compare-select and
    the two-sided form performs two."""
    c, cm = OP_REGISTRY["clamp"], OP_REGISTRY["clamp_max"]
    d = {"B": 2, "s_ctx": 16, "dim": 64}
    assert c.consts == ("clamp_limit",)
    assert cm.consts == ("clamp_limit",)
    assert c.flops_fn(d) == 2 * (2 * 16 * 64)
    assert cm.flops_fn(d) == 2 * 16 * 64
    assert cm.params_fn(d) == c.params_fn(d) == 0
    assert (cm.shape_in, cm.shape_out) == (c.shape_in, c.shape_out)


@pytest.mark.parametrize("model_id, limit, expects_fused", [
    ("tencent/Hy4-preview", 10.0, True),
    ("deepseek-ai/DeepSeek-V4-Flash", 10.0, True),
    ("deepseek-ai/DeepSeek-V4-Pro", 10.0, True),
    ("deepseek-ai/DeepSeek-V4.1-Flash", 10.0, True),
    ("stepfun-ai/Step-5-Preview", 7.0, False),
    ("zai-org/GLM-5.3-Flash", 10.0, True),
])
def test_six_clamped_models_bind_limit_and_preserve_fusion_drift(
    model_id, limit, expects_fused,
):
    """All 6 clamped published models run `clamp_max` on the upper-only gate
    branch and `clamp` on the two-sided up branch, with one vs two
    compare-selects per element, finite `clamp_limit` in `Analysis.consts`,
    and exact FLOPs conservation across `silu_and_mul_with_clamp` fusion."""
    from backend.arch.eval.fusion import Framework, rebase_analysis
    from backend.inference.framework_bindings import CardEnvironment, get_binding
    from backend.inference.fusion_plans import FUSION_SCHEMES
    from backend.inference.gpu_specs import get_gpu

    fw = Framework.of(
        get_binding("vllm"), FUSION_SCHEMES, CardEnvironment.of(get_gpu("H100-SXM")),
    )
    resolved = shared_loader().match(snapshot_config(model_id), model_id=model_id)
    prog = Program.of(resolved)
    for phase in ("prefill", "decode"):
        a = Deployment(prog).during(phase).at(batch=1, input_tokens=32).analyze()
        cmax = [n for n in a.program.walked_nodes() if not n.children and n.op == "clamp_max"]
        cboth = [n for n in a.program.walked_nodes() if not n.children and n.op == "clamp"]
        assert cmax and cboth, (model_id, phase)
        assert len(cmax) == len(cboth), (model_id, phase)
        assert all(
            a.consts.values.get(n.uid) == {"clamp_limit": limit}
            for n in cmax + cboth
        ), (model_id, phase)
        # Every clamp pair has the same shape, so the two-sided rows cost
        # exactly twice the one-sided rows under the corrected coefficient.
        assert (
            sum(int(a.cost.values[n.uid].flops) for n in cboth)
            == 2 * sum(int(a.cost.values[n.uid].flops) for n in cmax)
        ), (model_id, phase)

        fused_prog, rewrite = fw.rewrite(a.program, a)
        fused_a = rebase_analysis(a, fused_prog, rewrite)
        fused_clamps = [
            n for n in fused_a.program.walked_nodes()
            if not n.children and n.op == "silu_and_mul_with_clamp"
        ]
        if expects_fused:
            assert fused_clamps, (model_id, phase)
            # Every fused clamped-SwiGLU conserves the exact FLOPs of its
            # absorbed origins (clamp_max + clamp + silu + mul) and carries the
            # model's clamp_limit constant.
            for node in fused_clamps:
                origin_uids = rewrite.origins[node.uid]
                origin_ops = {a.program.by_uid(u).op for u in origin_uids}
                assert {"clamp_max", "clamp", "silu", "mul"} <= origin_ops, (
                    model_id, phase, origin_ops,
                )
                assert int(fused_a.cost.values[node.uid].flops) == sum(
                    int(a.cost.values[u].flops) for u in origin_uids
                ), (model_id, phase, node.display_path)
                assert fused_a.consts.values.get(node.uid) == {
                    "clamp_limit": limit,
                }, (model_id, phase, node.display_path)
            # No standalone backbone clamp_max/clamp remains unfused.
            assert not any(
                n.op in ("clamp_max", "clamp")
                for n in fused_a.program.walked_nodes()
                if not n.children
            ), (model_id, phase)
        else:
            assert not fused_clamps, (model_id, phase)


def test_a_constant_binding_keeps_the_number_and_may_be_unbound():
    config = {"swiglu_limit": 7.5, "hidden_size": 64}
    got = resolve_dimensions(
        {"d_model": "config.hidden_size",
         "clamp_limit": "config.swiglu_limit",
         "situ_beta": "config.activation_situ_beta"}, config)
    assert got["clamp_limit"] == 7.5
    assert "situ_beta" not in got
    # An extent stays held to a whole number.
    with pytest.raises(ValueError, match="whole number"):
        resolve_dimensions({"d_model": "config.swiglu_limit"}, config)
    # A field the config sets to something else is not "unpublished".
    with pytest.raises(ValueError, match="not a number"):
        resolve_dimensions({"clamp_limit": "config.swiglu_limit"},
                           {"swiglu_limit": "auto"})
