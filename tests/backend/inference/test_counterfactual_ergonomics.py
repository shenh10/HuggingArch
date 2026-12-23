"""Counterfactual, offline-overlay, and architecture-gated fusion ergonomics.

Pins the four contracts that synthetic / counterfactual sweep callers depend on:

1. `SpecLoader.resolve` snapshots `config` (no in-place caller mutation leak)
   while internal walk clones preserve config identity (`Program.is_for`);
   `_capacity_input` loudly rejects conflicting non-empty `config` alongside
   `knobs.resolved`; and `_KEPT_OVERLAYS` separates `WalkCellKey.config` so
   config-only differences (`architectures`) never serve a stale unfused
   overlay while keeping `ResolvedSpec.identity_hash()` (`BenchmarkKey`)
   unchanged.
2. `SpecLoader.match` / `resolve` / `resolve_by_name` accept an explicit
   `checkpoint=CheckpointHeader.absent(...)` to suppress HuggingFace Hub
   fetches on synthetic non-`custom:` model ids, refuse passing both `header`
   and `checkpoint`, and forward an attached overlay root into
   `CheckpointHeader.of(..., overlay_dir=...)`.
3. Public `backend.analyzer.analyze_resolved(resolved)` reads `resolved.config`
   directly and skips `_fetch_model_str` by default (`fetch_model_str=False`).
4. `CapacityKnobs(serve_as_architectures=...)` / `ServingDeployment` activates
   architecture-gated framework fusions (including `best_fusion`) without
   mutating `config["architectures"]`.  `architecture_gated_fusions(...)`
   reports architecture-blocked candidates and their other declared gates; it
   does not claim that clearing the architecture gate activates a fusion.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.analyzer import _analyze_from_spec, analyze_resolved
from backend.arch import dim_resolution
from backend.arch.dim_resolution import CheckpointHeader
from backend.arch.eval.program import Program
from backend.arch.loader import SpecLoader, get_default_loader
from backend.inference.capacity import CapacityKnobs, estimate_capacity
from backend.inference.framework_bindings import ServingDeployment
from backend.inference.parallel_config import ParallelConfig
from backend.inference.serving import architecture_gated_fusions
from backend.inference.walk_registry import WALK_CELLS


SNAPSHOTS = Path(__file__).resolve().parents[3] / "backend" / "arch" / "snapshots"


def _snapshot_config(filename: str) -> dict:
    return json.loads((SNAPSHOTS / filename).read_text())["config"]


def test_spec_loader_snapshots_config_while_clones_keep_identity():
    loader = get_default_loader()
    cfg = _snapshot_config("Qwen__Qwen3-30B-A3B.json")
    orig_archs = list(cfg["architectures"])

    resolved = loader.match(
        cfg,
        model_id="Qwen/Qwen3-30B-A3B",
        checkpoint=CheckpointHeader.absent("unit-test"),
    )
    assert resolved is not None

    # Mutating caller's dict (including nested lists) must not affect resolved.
    cfg["architectures"].append("MutatedClass")
    cfg["hidden_size"] = 999999
    assert resolved.config["architectures"] == orig_archs
    assert resolved.config["hidden_size"] != 999999

    # Internal spec clones preserve config object identity for Program.is_for.
    clone = resolved.with_spec(resolved.spec)
    assert clone.config is resolved.config
    assert Program.of(resolved).is_for(resolved)


def test_checkpoint_absent_suppresses_hub_and_rejects_dual_args(tmp_path):
    loader = get_default_loader()
    cfg = _snapshot_config("Qwen__Qwen3-30B-A3B.json")

    with patch.object(
        dim_resolution.hf_metadata,
        "fetch_metadata",
        side_effect=AssertionError("Hub fetch must not run when checkpoint is absent"),
    ):
        resolved = loader.match(
            cfg,
            model_id="Qwen/Qwen3-30B-A3B",
            checkpoint=CheckpointHeader.absent("offline-counterfactual"),
        )
        assert resolved is not None
        assert resolved.checkpoint.unquantised_float_dtypes(None) == {}

    with pytest.raises(ValueError, match="not both"):
        loader.match(
            cfg,
            model_id="Qwen/Qwen3-30B-A3B",
            header={},
            checkpoint=CheckpointHeader.absent("conflict"),
        )

    # Attached overlay root is forwarded to CheckpointHeader.of -> fetch_metadata.
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    base_spec_path = (
        Path(__file__).resolve().parents[3]
        / "backend"
        / "arch"
        / "models"
        / "qwen3_moe.yaml"
    )
    overlay_spec = base_spec_path.read_text().replace(
        "model_type: [qwen3_moe]", "model_id: [bench/overlay_test_model]", 1
    )
    (models_dir / "overlay_qwen3_test.yaml").write_text(overlay_spec)

    custom_loader = SpecLoader()
    assert custom_loader.attach_overlay(str(tmp_path))

    seen_calls: list[tuple[str, str | None]] = []

    def _fake_fetch(model_id: str, *, overlay_dir: str | None = None, **_kw):
        seen_calls.append((model_id, overlay_dir))
        return {"header": None}

    with patch.object(dim_resolution.hf_metadata, "fetch_metadata", _fake_fetch):
        ov_resolved = custom_loader.match(cfg, model_id="bench/overlay_test_model")
        assert ov_resolved is not None
        assert ov_resolved.checkpoint.unquantised_float_dtypes(None) == {}

    assert seen_calls == [("bench/overlay_test_model", str(tmp_path.resolve()))]


def test_analyze_resolved_skips_model_str_by_default_and_matches_internal():
    loader = get_default_loader()
    cfg = _snapshot_config("Qwen__Qwen3-30B-A3B.json")
    resolved = loader.match(
        cfg,
        model_id="Qwen/Qwen3-30B-A3B",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    assert resolved is not None

    with patch(
        "backend.analyzer._fetch_model_str",
        side_effect=AssertionError("_fetch_model_str must not run by default"),
    ):
        public_out = analyze_resolved(resolved, model_id="synthetic/qwen3")

    internal_out = _analyze_from_spec(
        "synthetic/qwen3",
        resolved.config,
        resolved,
        {},
        1,
        2048,
        "float16",
        fetch_model_str=False,
    )
    assert public_out["model_str"] == ""
    assert public_out["summary"] == internal_out["summary"]
    assert public_out["summary"]["total_params"] > 0
    assert public_out["summary"]["total_active_params"] > 0

    with patch(
        "backend.analyzer._fetch_model_str",
        return_value="ModelSkeleton()",
    ) as mock_fetch:
        with_str = analyze_resolved(
            resolved,
            model_id="synthetic/qwen3",
            fetch_model_str=True,
            overlay_dir="/tmp/overlay",
        )
    assert with_str["model_str"] == "ModelSkeleton()"
    mock_fetch.assert_called_once_with(
        "synthetic/qwen3", trust_remote_code=False, overlay_dir="/tmp/overlay"
    )


def test_kept_overlay_separates_config_and_serve_as_architectures_activates_fusions():
    """Config-only changes under the same `model_id` & `identity_hash()` must
    not return a stale unfused overlay, and `serve_as_architectures` activates
    architecture-gated fusions without mutating `config["architectures"]`."""
    loader = get_default_loader()
    cfg_with_arch = _snapshot_config("Qwen__Qwen3-30B-A3B.json")
    cfg_no_arch = copy.deepcopy(cfg_with_arch)
    cfg_no_arch.pop("architectures", None)

    r_no = loader.match(
        cfg_no_arch,
        model_id="Qwen/Qwen3-30B-A3B",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    r_yes = loader.match(
        cfg_with_arch,
        model_id="Qwen/Qwen3-30B-A3B",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    assert r_no is not None and r_yes is not None
    # BenchmarkKey spec_hash stability: identity_hash stays unchanged.
    assert r_no.identity_hash() == r_yes.identity_hash()

    WALK_CELLS.clear()

    def _ops(res, *, framework="sglang", serve_as=()):
        out = estimate_capacity(
            config={},
            gpu_sku="H100-SXM",
            avg_input_tokens=256,
            avg_output_tokens=16,
            prefill_batch_size=1,
            decode_batch_size=1,
            knobs=CapacityKnobs(
                model_id="Qwen/Qwen3-30B-A3B",
                resolved=res,
                parallel=ParallelConfig(tp_attention=1, tp_dense_ffn=1),
                framework=framework,
                selection_mode="theoretical_only",
                serve_as_architectures=serve_as,
            ),
        )
        return {row["op"] for row in out["per_op_timing"]}

    ops_no = _ops(r_no)
    # Run r_yes immediately after r_no in the same process: must NOT collide in _KEPT_OVERLAYS.
    ops_yes = _ops(r_yes)
    # Opting into serve_as_architectures on r_no must match r_yes without touching r_no.config.
    ops_serve_as = _ops(r_no, serve_as=("Qwen3MoeForCausalLM",))
    ops_best_fusion = _ops(
        r_no, framework="best_fusion", serve_as=("Qwen3MoeForCausalLM",)
    )

    assert "moe_topk_softmax" not in ops_no
    assert "fused_q_kv_rmsnorm" not in ops_no
    # `serve_as` clears the architecture clause only.  The default server
    # flag and precision/card/graph clauses still keep this fusion off.
    assert "fused_qk_norm_rope" not in ops_serve_as
    assert "moe_topk_softmax" in ops_yes
    assert "fused_q_kv_rmsnorm" in ops_yes
    assert ops_serve_as == ops_yes
    assert "moe_topk_softmax" in ops_best_fusion
    assert "architectures" not in r_no.config

    # Passing a disagreeing non-empty config alongside knobs.resolved refuses loudly.
    with pytest.raises(ValueError, match=r"knobs\.resolved\.config"):
        estimate_capacity(
            config=cfg_with_arch,
            gpu_sku="H100-SXM",
            avg_input_tokens=256,
            avg_output_tokens=16,
            knobs=CapacityKnobs(
                model_id="Qwen/Qwen3-30B-A3B",
                resolved=r_no,
                parallel=ParallelConfig(tp_attention=1, tp_dense_ffn=1),
                framework="sglang",
                selection_mode="theoretical_only",
            ),
        )


def test_architecture_gated_fusion_candidates_report_other_gates():
    loader = get_default_loader()

    # Model with no architecture-gated SGLang candidates.
    q25_cfg = _snapshot_config("Qwen__Qwen2.5-7B.json")
    q25_cfg.pop("architectures", None)
    r_q25 = loader.match(
        q25_cfg,
        model_id="Qwen/Qwen2.5-7B",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    assert architecture_gated_fusions(r_q25, framework="sglang") == ()
    assert architecture_gated_fusions(r_q25, framework="theory") == ()

    # Qwen3-30B-A3B without architectures reports architecture-blocked
    # candidates together with every other declared gate.
    q3_cfg = _snapshot_config("Qwen__Qwen3-30B-A3B.json")
    q3_cfg.pop("architectures", None)
    r_q3 = loader.match(
        q3_cfg,
        model_id="Qwen/Qwen3-30B-A3B",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    gated_before = architecture_gated_fusions(r_q3, framework="sglang")
    assert {g.fused_op for g in gated_before} == {
        "fused_q_kv_rmsnorm",
        "fused_qk_norm_rope",
        "moe_topk_softmax",
    }
    assert all("Qwen3MoeForCausalLM" in g.required_architectures for g in gated_before)
    gates = {g.fused_op: dict(g.other_gates) for g in gated_before}
    assert gates["fused_q_kv_rmsnorm"] == {
        "device": ("cuda",),
        "refused_devices": ("npu",),
    }
    assert gates["fused_qk_norm_rope"] == {
        "activation_dtype": ("bf16",),
        "device": ("cuda",),
        "head_dim": (64, 128, 256),
        "refused_devices": ("npu",),
        "rotation_covers_head": True,
        "server_flag": (
            ("default", False),
            ("name", "enable_fused_qk_norm_rope"),
            ("value", True),
        ),
    }
    assert gates["moe_topk_softmax"] == {
        "device": ("cuda",),
        "refused_devices": ("npu",),
    }
    # Omission after `serve_as` means the architecture clause is cleared, not
    # that the fusion is active: `fused_qk_norm_rope` still has six other
    # gates above (including its default-off server flag).
    assert (
        architecture_gated_fusions(
            r_q3,
            framework="sglang",
            serve_as_architectures=("Qwen3MoeForCausalLM",),
        )
        == ()
    )

    # DeepSeek-V4.1-Flash reports Blackwell mHC fusions when architectures is stripped.
    v41_cfg = _snapshot_config("deepseek-ai__DeepSeek-V4.1-Flash.json")
    v41_cfg.pop("architectures", None)
    r_v41 = loader.match(
        v41_cfg,
        model_id="deepseek-ai/DeepSeek-V4.1-Flash",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    v41_gated = architecture_gated_fusions(r_v41, framework="sglang")
    v41_before = {g.fused_op for g in v41_gated}
    v41_gates = {g.fused_op: dict(g.other_gates) for g in v41_gated}
    assert v41_gates["mhc_post_combine_norm"] == {
        "device": ("cuda",),
        "min_compute_capability": "10.0",
        "phase": ("prefill",),
        "refused_devices": ("npu",),
    }
    assert v41_gates["mhc_pre_gemm_stream"] == {
        "device": ("cuda",),
        "refused_devices": ("npu",),
    }
    v41_after = {
        g.fused_op
        for g in architecture_gated_fusions(
            r_v41,
            framework="sglang",
            serve_as_architectures=("DeepseekV41ForCausalLM",),
        )
    }
    assert {"mhc_post_combine_norm", "mhc_pre_gemm_stream"} <= v41_before
    assert not any("mhc" in op for op in v41_after)

    # Validation rejects bare strings and empty entries across both APIs.
    with pytest.raises(ValueError, match="sequence of class names"):
        ServingDeployment.of(serve_as_architectures="Qwen3MoeForCausalLM")
    with pytest.raises(ValueError, match="non-empty strings"):
        ServingDeployment.of(serve_as_architectures=("",))
    with pytest.raises(ValueError, match="sequence of class names"):
        architecture_gated_fusions(
            r_q3, framework="sglang", serve_as_architectures="Qwen3MoeForCausalLM"
        )
