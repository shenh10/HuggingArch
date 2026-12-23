"""Counterfactual, offline-overlay, and architecture-gated fusion ergonomics.

Pins the contracts that synthetic / counterfactual sweep callers depend on:

1. Config & checkpoint cache isolation:
   - `SpecLoader.resolve` snapshots `config` (no in-place caller mutation leak)
     while internal walk clones preserve config identity (`Program.is_for`).
   - `_capacity_input` loudly rejects conflicting non-empty `config` alongside
     `knobs.resolved`.
   - `WalkCellKey` and `_KEPT_OVERLAYS` separate both `config` (`architectures`)
     and `shipped_dtype()` (`CheckpointHeader.absent(...)` vs real header)
     while keeping `ResolvedSpec.identity_hash()` (`BenchmarkKey`) unchanged.
2. Offline checkpoint & overlay metadata control:
   - `SpecLoader.match` / `resolve` / `resolve_by_name` accept an explicit
     `checkpoint=CheckpointHeader.absent(...)` to suppress HuggingFace Hub
     fetches on synthetic non-`custom:` model ids, refuse passing both `header`
     and `checkpoint` even on a spec miss, and forward an attached overlay root
     (through symlinks and shared-spec + overlay-snapshot setups) into
     `CheckpointHeader.of(..., overlay_dir=...)`.
3. Public `backend.analyzer.analyze_resolved(resolved)`:
   - Deep-copies `resolved.config` so caller mutations on returned payloads
     never alias back into `resolved` / `Program` / `WALK_CELLS`.
   - Skips `_fetch_model_str` by default (`fetch_model_str=False`), refuses
     `resolved=None` and `fetch_model_str=True` with empty `model_id`, and
     inherits `overlay_dir` from `resolved.declared_by`.
4. Explicit `serve_as_architectures` & single-owner `architecture_gated_fusions`:
   - `CapacityKnobs` normalizes sequences/generators and rejects bare strings.
   - `ServingWalkFacts` / `PublicServingLawRequest.covers` respect
     `serve_as_architectures` without altering empty-producer artifact JSON.
   - `architecture_gated_fusions(...)` runs the real serving-graph pipeline
     (`materialize_comm_tree → materialize_casts → Fusion.rewrite`), matching
     `rewrite_serving_graph` across cast-grafted, mixed ungated+gated, seam,
     prefill-rebound, and `_closed`-filtered ops, and reporting non-arch gates
     per matching `when:` clause with unique keys.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.analyzer import _analyze_from_spec, analyze_resolved
from backend.arch import dim_resolution
from backend.arch.dim_resolution import CheckpointHeader
from backend.arch.eval.domain import Answers
from backend.arch.eval.precision import PrecisionProfile
from backend.arch.eval.program import Program
from backend.arch.eval.transforms import DECODE, PREFILL
from backend.arch.layout.physical_cost import PhysicalProjection
from backend.arch.loader import SpecLoader, get_default_loader
from backend.inference.capacity import CapacityKnobs, estimate_capacity
from backend.inference.card import Card
from backend.inference.framework_bindings import (
    BEST_FUSION,
    ServingDeployment,
    best_fusion_binding,
    get_binding,
)
from backend.inference.parallel_config import ParallelConfig
from backend.inference.serving import (
    _bind_serving_analysis,
    _symbolic_phase_analysis,
    architecture_gated_fusions,
    rewrite_serving_graph,
)
from backend.inference.serving_projection import PublicServingLawRequest
from backend.inference.sol_data import ServingWalkFacts
from backend.inference.walk_registry import WALK_CELLS


SNAPSHOTS = Path(__file__).resolve().parents[3] / "backend" / "arch" / "snapshots"


def _snapshot(filename: str) -> dict:
    return json.loads((SNAPSHOTS / filename).read_text())


def _snapshot_config(filename: str) -> dict:
    return _snapshot(filename)["config"]


def _oracle_unlocked_ops(
    resolved,
    *,
    framework: str,
    gpu_sku: str,
    serve_as: tuple[str, ...],
    framework_options: dict | None = None,
) -> set[str]:
    """Ops whose real `_bind_serving_analysis -> rewrite_serving_graph` match
    count rises under `serve_as`."""
    binding = (best_fusion_binding() if framework == BEST_FUSION
               else get_binding(framework))
    assert binding is not None
    parallel = binding.parallel_with_placements(
        ParallelConfig().for_program(Program.of(resolved))
    )
    card_env = Card.of(gpu_sku).environment
    answers = Answers(card_env)
    prec = PrecisionProfile.from_request(None)
    unlocked: set[str] = set()
    for phase in (PREFILL, DECODE):
        raw = _symbolic_phase_analysis(resolved, phase, parallel, prec)
        b_dep = ServingDeployment.at(
            activation_dtype=raw.resolved_precision.model_dtype,
            kv_block_size=binding.kv_block_size,
            tensor_parallel=parallel.tp_attention,
            expert_parallel=parallel.ep_moe,
            server_flags=framework_options,
        )
        c_dep = ServingDeployment.at(
            activation_dtype=raw.resolved_precision.model_dtype,
            kv_block_size=binding.kv_block_size,
            tensor_parallel=parallel.tp_attention,
            expert_parallel=parallel.ep_moe,
            server_flags=framework_options,
            serve_as_architectures=serve_as,
        )
        b_no = binding.deployed(b_dep, card=card_env)
        b_yes = binding.deployed(c_dep, card=card_env)
        ba, _ = _bind_serving_analysis(raw, b_no, answers, card_env)
        ca, _ = _bind_serving_analysis(raw, b_yes, answers, card_env)
        with ba.assumed():
            m_no = rewrite_serving_graph(
                ba,
                framework_binding=b_no,
                local_shapes=PhysicalProjection(ba).kernel_shapes,
                answers=answers,
            ).fusion_matches
        with ca.assumed():
            m_yes = rewrite_serving_graph(
                ca,
                framework_binding=b_yes,
                local_shapes=PhysicalProjection(ca).kernel_shapes,
                answers=answers,
            ).fusion_matches
        c_no: dict[str, int] = {}
        for m in m_no:
            c_no[m["fused_op"]] = c_no.get(m["fused_op"], 0) + 1
        c_yes: dict[str, int] = {}
        for m in m_yes:
            c_yes[m["fused_op"]] = c_yes.get(m["fused_op"], 0) + 1
        for op, cnt in c_yes.items():
            if cnt > c_no.get(op, 0):
                unlocked.add(op)
    return unlocked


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


def test_checkpoint_absent_suppresses_hub_and_overlay_resolution(tmp_path):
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

    # Refuses both header and checkpoint even on a spec miss.
    with pytest.raises(ValueError, match="not both"):
        loader.match(
            cfg,
            model_id="nonexistent/missing-model",
            header={},
            checkpoint=CheckpointHeader.absent("conflict"),
        )
    with pytest.raises(ValueError, match="not both"):
        loader.resolve_by_name(
            "nonexistent_spec_name",
            cfg,
            header={},
            checkpoint=CheckpointHeader.absent("conflict"),
        )

    # Attached overlay root (even mounted through a symlink) is forwarded into
    # CheckpointHeader.of -> fetch_metadata, for BOTH overlay specs and shared
    # specs whose snapshot lives under `<overlay>/snapshots/`.
    real_overlay = tmp_path / "real_overlay"
    models_dir = real_overlay / "models"
    snaps_dir = real_overlay / "snapshots"
    models_dir.mkdir(parents=True)
    snaps_dir.mkdir(parents=True)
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
    (snaps_dir / "bench__shared_spec_snap.json").write_text("{}")

    link_overlay = tmp_path / "link_overlay"
    link_overlay.symlink_to(real_overlay)

    custom_loader = SpecLoader()
    assert custom_loader.attach_overlay(str(link_overlay))

    seen_calls: list[tuple[str, str | None]] = []

    def _fake_fetch(model_id: str, *, overlay_dir: str | None = None, **_kw):
        seen_calls.append((model_id, overlay_dir))
        return {"header": None}

    with patch.object(dim_resolution.hf_metadata, "fetch_metadata", _fake_fetch):
        ov_resolved = custom_loader.match(cfg, model_id="bench/overlay_test_model")
        assert ov_resolved is not None
        assert ov_resolved.checkpoint.unquantised_float_dtypes(None) == {}

        shared_resolved = custom_loader.resolve_by_name(
            "qwen3_moe", cfg, model_id="bench/shared_spec_snap"
        )
        assert shared_resolved is not None
        assert shared_resolved.checkpoint.unquantised_float_dtypes(None) == {}

    expected_root = str(real_overlay.resolve())
    assert seen_calls == [
        ("bench/overlay_test_model", expected_root),
        ("bench/shared_spec_snap", expected_root),
    ]

    # Non-`models` overlay_model_dirs must not derive a bogus parent overlay root.
    custom_dir = tmp_path / "arbitrary_specs"
    custom_dir.mkdir()
    (custom_dir / "overlay_qwen3_test.yaml").write_text(overlay_spec)
    raw_loader = SpecLoader(overlay_model_dirs=[str(custom_dir)])
    raw_spec = raw_loader.spec_for_model_id("bench/overlay_test_model")
    assert raw_spec is not None
    assert raw_loader.overlay_for_spec(raw_spec) is None

    # Symlinked `<overlay>/models -> arbitrary_specs` still resolves its parent overlay root.
    sym_overlay = tmp_path / "sym_models_overlay"
    sym_overlay.mkdir()
    (sym_overlay / "models").symlink_to(custom_dir)
    sym_loader = SpecLoader()
    assert sym_loader.attach_overlay(str(sym_overlay))
    sym_spec = sym_loader.spec_for_model_id("bench/overlay_test_model")
    assert sym_spec is not None
    assert sym_loader.overlay_for_spec(sym_spec) == str(sym_overlay.resolve())


def test_walk_and_overlay_caches_separate_absent_vs_real_checkpoint_header():
    """Same (model_id, config) resolved with `CheckpointHeader.absent` vs real
    safetensors header must never pollute WALK_CELLS or _KEPT_OVERLAYS."""
    loader = get_default_loader()
    snap = _snapshot("google__gemma-2-9b.json")
    cfg = copy.deepcopy(snap["config"])
    cfg["torch_dtype"] = "bfloat16"

    r_abs = loader.match(
        cfg,
        model_id="google/gemma-2-9b",
        checkpoint=CheckpointHeader.absent("offline-counterfactual"),
    )
    r_real = loader.match(cfg, model_id="google/gemma-2-9b")
    assert r_abs is not None and r_real is not None
    assert r_abs.identity_hash() == r_real.identity_hash()
    assert r_abs.shipped_dtype()[0] == "BF16"
    assert r_real.shipped_dtype()[0] == "F32"

    def _run(res):
        return estimate_capacity(
            config={},
            gpu_sku="H100-SXM",
            avg_input_tokens=256,
            avg_output_tokens=16,
            prefill_batch_size=1,
            decode_batch_size=1,
            knobs=CapacityKnobs(
                model_id="google/gemma-2-9b",
                resolved=res,
                parallel=ParallelConfig(tp_attention=1, tp_dense_ffn=1),
                framework="vllm",
                selection_mode="theoretical_only",
            ),
        )

    # Cold reference for real checkpoint.
    WALK_CELLS.clear()
    cold_real = _run(r_real)

    # Warm r_abs first, then r_real in the same process: must match cold_real.
    WALK_CELLS.clear()
    warm_abs = _run(r_abs)
    warm_real = _run(r_real)

    def _activation_row(est):
        return next(
            row for row in est["precision"]["effective"]
            if row["category"] == "activations"
        )

    assert warm_abs["precision"]["overridden"] is False
    assert _activation_row(warm_abs)["as_shipped"] == "BF16"
    assert warm_real["precision"] == cold_real["precision"]
    assert warm_real["precision"]["overridden"] is True
    assert _activation_row(warm_real)["as_shipped"] == "FP32"


def test_serving_walk_facts_and_public_covers_track_serve_as_architectures():
    """Public producer JSON stays unchanged when empty, while any non-empty
    `serve_as_architectures` prevents `PublicServingLawRequest.covers` from
    silently reusing the default public serving law."""
    producer = ServingWalkFacts.producer()
    producer_json = producer.to_json()
    assert "serveAsArchitectures" not in producer_json
    assert ServingWalkFacts.from_record(producer_json) == producer

    custom_facts = replace(
        producer, serve_as_architectures=("Qwen3MoeForCausalLM",)
    )
    custom_json = custom_facts.to_json()
    assert custom_json["serveAsArchitectures"] == ["Qwen3MoeForCausalLM"]
    assert ServingWalkFacts.from_record(custom_json) == custom_facts
    assert ServingWalkFacts.from_environment(
        custom_facts.to_environment()
    ) == custom_facts

    base_env = producer.to_environment()
    assert PublicServingLawRequest.covers(environment=base_env, contexts=(4096,))
    assert not PublicServingLawRequest.covers(
        environment={
            **base_env,
            "serve_as_architectures": ("Qwen3MoeForCausalLM",),
        },
        contexts=(4096,),
    )


def test_analyze_resolved_isolates_config_and_validates_inputs(tmp_path):
    loader = get_default_loader()
    cfg = _snapshot_config("Qwen__Qwen3-30B-A3B.json")
    resolved = loader.match(
        cfg,
        model_id="Qwen/Qwen3-30B-A3B",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    assert resolved is not None

    with pytest.raises(ValueError, match="ResolvedSpec"):
        analyze_resolved(None)
    with pytest.raises(ValueError, match="non-empty model_id"):
        analyze_resolved(resolved, model_id="", fetch_model_str=True)

    with patch(
        "backend.analyzer._fetch_model_str",
        side_effect=AssertionError("_fetch_model_str must not run by default"),
    ):
        public_out = analyze_resolved(resolved, model_id="synthetic/qwen3")

    # Returned config dicts must be isolated deep copies, never aliases of resolved.config.
    assert public_out["config"] is not resolved.config
    public_out["config"]["architectures"].clear()
    assert resolved.config["architectures"] == ["Qwen3MoeForCausalLM"]
    assert Program.of(resolved).architectures == ("Qwen3MoeForCausalLM",)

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

    # Inherits overlay_dir from resolved.declared_by when omitted.
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    base_spec_path = (
        Path(__file__).resolve().parents[3]
        / "backend"
        / "arch"
        / "models"
        / "qwen3_moe.yaml"
    )
    (models_dir / "ov.yaml").write_text(
        base_spec_path.read_text().replace(
            "model_type: [qwen3_moe]", "model_id: [bench/analyze_ov]", 1
        )
    )
    ov_loader = SpecLoader()
    assert ov_loader.attach_overlay(str(tmp_path))
    ov_resolved = ov_loader.match(
        cfg,
        model_id="bench/analyze_ov",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    assert ov_resolved is not None
    with patch(
        "backend.analyzer._fetch_model_str",
        return_value="OverlaySkeleton()",
    ) as ov_fetch:
        analyze_resolved(
            ov_resolved, model_id="bench/analyze_ov", fetch_model_str=True
        )
    ov_fetch.assert_called_once_with(
        "bench/analyze_ov",
        trust_remote_code=False,
        overlay_dir=str(tmp_path.resolve()),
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
    assert r_no.identity_hash() == r_yes.identity_hash()

    # CapacityKnobs normalizes lists / generators into canonical tuples and refuses bare strings.
    k_list = CapacityKnobs(serve_as_architectures=["Qwen3MoeForCausalLM"])
    k_gen = CapacityKnobs(
        serve_as_architectures=(x for x in ["Qwen3MoeForCausalLM"])
    )
    assert k_list.serve_as_architectures == ("Qwen3MoeForCausalLM",)
    assert k_list == k_gen
    with pytest.raises(ValueError, match="sequence of class names"):
        CapacityKnobs(serve_as_architectures="Qwen3MoeForCausalLM")
    with pytest.raises(ValueError, match="sequence of class names"):
        CapacityKnobs(serve_as_architectures={"Qwen3MoeForCausalLM": 1})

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
    ops_yes = _ops(r_yes)
    ops_serve_as = _ops(r_no, serve_as=["Qwen3MoeForCausalLM"])
    ops_best_fusion = _ops(
        r_no, framework="best_fusion", serve_as=("Qwen3MoeForCausalLM",)
    )

    assert "moe_topk_softmax" not in ops_no
    assert "fused_q_kv_rmsnorm" not in ops_no
    assert "fused_qk_norm_rope" not in ops_serve_as
    assert "moe_topk_softmax" in ops_yes
    assert "fused_q_kv_rmsnorm" in ops_yes
    assert ops_serve_as == ops_yes
    assert "moe_topk_softmax" in ops_best_fusion
    assert "architectures" not in r_no.config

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


def test_architecture_gated_fusions_matches_real_rewrite_and_groups_clauses():
    loader = get_default_loader()

    # 1. Zero false positives on a model with no arch-gated SGLang kernels.
    q25_cfg = _snapshot_config("Qwen__Qwen2.5-7B.json")
    q25_cfg.pop("architectures", None)
    r_q25 = loader.match(
        q25_cfg,
        model_id="Qwen/Qwen2.5-7B",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    assert architecture_gated_fusions(r_q25, framework="sglang") == ()
    assert architecture_gated_fusions(r_q25, framework="theory") == ()
    with pytest.raises(ValueError, match="Unknown framework"):
        architecture_gated_fusions(r_q25, framework="sglang_typo")

    # 2. Qwen3-30B-A3B: per-clause gates keep unique keys; framework_options,
    #    FP16 activation_dtype, and sequence-sharded parallelisms all behave cleanly.
    q3_cfg = _snapshot_config("Qwen__Qwen3-30B-A3B.json")
    q3_cfg.pop("architectures", None)
    r_q3 = loader.match(
        q3_cfg,
        model_id="Qwen/Qwen3-30B-A3B",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    gated_q3 = architecture_gated_fusions(r_q3, framework="sglang")
    assert {g.fused_op for g in gated_q3} == {
        "fused_q_kv_rmsnorm",
        "fused_qk_norm_rope",
        "moe_topk_softmax",
    }
    for g in gated_q3:
        for clause in g.clause_gates:
            assert len(dict(clause)) == len(clause)
        assert g.clauses
    by_op = {g.fused_op: [dict(c) for c in g.clause_gates] for g in gated_q3}
    assert by_op["fused_qk_norm_rope"] == [{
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
    }]
    # Explicit framework_options filters out server-flag-disabled ops.
    gated_q3_default_flags = architecture_gated_fusions(
        r_q3,
        framework="sglang",
        gpu_sku="H100-SXM",
        framework_options={"enable_fused_qk_norm_rope": False},
    )
    assert {g.fused_op for g in gated_q3_default_flags} == {
        "fused_q_kv_rmsnorm",
        "moe_topk_softmax",
    }
    # Sequence-sharded parallelisms (`cp=2`, `sequence_parallel=True`) run under `analysis.assumed()`.
    for par in (
        ParallelConfig(cp=2),
        ParallelConfig(tp_attention=2, tp_dense_ffn=2, sequence_parallel=True),
    ):
        assert {
            g.fused_op
            for g in architecture_gated_fusions(
                r_q3, framework="sglang", gpu_sku="H100-SXM", parallel=par
            )
        } == {"fused_q_kv_rmsnorm", "fused_qk_norm_rope", "moe_topk_softmax"}

    # FP16 model enforces `activation_dtype` consistently for framework_options=None and {}.
    q3_fp16_cfg = copy.deepcopy(q3_cfg)
    q3_fp16_cfg["torch_dtype"] = "float16"
    r_q3_fp16 = loader.match(
        q3_fp16_cfg,
        model_id="Qwen/Qwen3-30B-A3B",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    fp16_none = {
        g.fused_op
        for g in architecture_gated_fusions(
            r_q3_fp16, framework="sglang", gpu_sku="H100-SXM"
        )
    }
    fp16_empty = {
        g.fused_op
        for g in architecture_gated_fusions(
            r_q3_fp16,
            framework="sglang",
            gpu_sku="H100-SXM",
            framework_options={},
        )
    }
    assert fp16_none == fp16_empty == {"fused_q_kv_rmsnorm", "moe_topk_softmax"}

    assert (
        architecture_gated_fusions(
            r_q3,
            framework="sglang",
            serve_as_architectures=("Qwen3MoeForCausalLM",),
        )
        == ()
    )

    # 3. Bidirectional differential oracle on DeepSeek-V4.1-Flash (vllm + deep_gemm):
    #    exact match (0 FN, 0 FP) including cast-grafted fusions, excluding
    #    preempted (`mhc_fused_post_pre`, `fused_q_kv_rmsnorm`) & non-closed (`fused_eh_norm`).
    v41_cfg_full = _snapshot_config("deepseek-ai__DeepSeek-V4.1-Flash.json")
    v41_orig = tuple(v41_cfg_full["architectures"])
    v41_cfg = copy.deepcopy(v41_cfg_full)
    v41_cfg.pop("architectures", None)
    r_v41 = loader.match(
        v41_cfg,
        model_id="deepseek-ai/DeepSeek-V4.1-Flash",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    v41_opts = {"moe_backend": "deep_gemm"}
    v41_vllm_gated = architecture_gated_fusions(
        r_v41, framework="vllm", gpu_sku="B200", framework_options=v41_opts
    )
    v41_vllm_for_arch = {
        g.fused_op
        for g in v41_vllm_gated
        if any(v41_orig[0] in c.required_architectures for c in g.clauses)
    }
    v41_vllm_oracle = _oracle_unlocked_ops(
        r_v41,
        framework="vllm",
        gpu_sku="B200",
        serve_as=v41_orig,
        framework_options=v41_opts,
    )
    assert v41_vllm_for_arch == v41_vllm_oracle
    assert {
        "fused_mla_norm_rope_attn_rope_cast",
        "fused_q_kv_rmsnorm_quant",
    } <= v41_vllm_for_arch
    assert "fused_eh_norm" not in v41_vllm_for_arch
    assert "mhc_fused_post_pre" not in v41_vllm_for_arch

    # Kept-architecture V4.1 must not report dead preempted `ihc_post`.
    r_v41_kept = loader.match(
        v41_cfg_full,
        model_id="deepseek-ai/DeepSeek-V4.1-Flash",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    assert "ihc_post" not in {
        g.fused_op
        for g in architecture_gated_fusions(
            r_v41_kept, framework="sglang", gpu_sku="B200"
        )
    }

    # Card scoping: SM100-only `mhc_mega_post_pre` appears on B200 (verified
    # above via `v41_vllm_for_arch`), not on SM90 H100.
    assert "mhc_mega_post_pre" in v41_vllm_for_arch
    v41_vllm_h100 = {
        g.fused_op
        for g in architecture_gated_fusions(
            r_v41, framework="vllm", gpu_sku="H100-SXM", framework_options=v41_opts
        )
    }
    assert "mhc_mega_post_pre" not in v41_vllm_h100

    # 4. Bidirectional exactness on mixed ungated+gated (`causal_conv1d` on Qwen3.8-Flash-Next).
    q38_cfg = _snapshot_config("Qwen__Qwen3.8-Flash-Next.json")
    q38_orig = tuple(q38_cfg["architectures"])
    q38_cfg.pop("architectures", None)
    r_q38 = loader.match(q38_cfg, model_id="Qwen/Qwen3.8-Flash-Next")
    assert r_q38 is not None
    q38_gated = architecture_gated_fusions(
        r_q38, framework="vllm_ascend", gpu_sku="Ascend-910C-A3"
    )
    q38_for_arch = {
        g.fused_op
        for g in q38_gated
        if any(
            q38_orig[0] in c.required_architectures
            and "server_flag" not in dict(c.other_gates)
            for c in g.clauses
        )
    }
    q38_oracle = _oracle_unlocked_ops(
        r_q38,
        framework="vllm_ascend",
        gpu_sku="Ascend-910C-A3",
        serve_as=q38_orig,
    )
    assert "causal_conv1d" in q38_for_arch
    assert q38_for_arch == q38_oracle

    # 5. Bidirectional exactness on cross-layer seam fusion (`mhc_fused_post_pre`).
    v4_cfg = _snapshot_config("deepseek-ai__DeepSeek-V4-Flash.json")
    v4_orig = tuple(v4_cfg["architectures"])
    v4_cfg.pop("architectures", None)
    r_v4 = loader.match(v4_cfg, model_id="deepseek-ai/DeepSeek-V4-Flash")
    assert r_v4 is not None
    v4_gated = architecture_gated_fusions(r_v4, framework="sglang", gpu_sku="B200")
    v4_for_arch = {
        g.fused_op
        for g in v4_gated
        if any(
            v4_orig[0] in c.required_architectures
            and "server_flag" not in dict(c.other_gates)
            for c in g.clauses
        )
    }
    v4_oracle = _oracle_unlocked_ops(
        r_v4, framework="sglang", gpu_sku="B200", serve_as=v4_orig
    )
    assert "mhc_fused_post_pre" in v4_for_arch
    assert v4_for_arch == v4_oracle

    # 6. Multi-clause op preserves per-clause attribution without key clobbering.
    k31_cfg = _snapshot_config("moonshotai__Kimi-K3.1-pro.json")
    k31_orig = tuple(k31_cfg["architectures"])
    k31_cfg.pop("architectures", None)
    r_k31 = loader.match(
        k31_cfg,
        model_id="moonshotai/Kimi-K3.1-pro",
        checkpoint=CheckpointHeader.absent("offline"),
    )
    assert r_k31 is not None
    k31_gated = architecture_gated_fusions(
        r_k31, framework="vllm", gpu_sku="H100-SXM"
    )
    for g in k31_gated:
        for clause in g.clause_gates:
            assert len(dict(clause)) == len(clause)
    k31_for_arch = {
        g.fused_op
        for g in k31_gated
        if any(
            k31_orig[0] in c.required_architectures
            and "server_flag" not in dict(c.other_gates)
            for c in g.clauses
        )
    }
    k31_oracle = _oracle_unlocked_ops(
        r_k31, framework="vllm", gpu_sku="H100-SXM", serve_as=k31_orig
    )
    assert k31_for_arch == k31_oracle
    assert "causal_conv1d_packed" not in k31_for_arch

    # Validation rejects bare strings, dicts, and empty entries across APIs.
    with pytest.raises(ValueError, match="sequence of class names"):
        ServingDeployment.of(serve_as_architectures="Qwen3MoeForCausalLM")
    with pytest.raises(ValueError, match="sequence of class names"):
        ServingDeployment.of(serve_as_architectures={"Qwen3MoeForCausalLM": 1})
    with pytest.raises(ValueError, match="non-empty strings"):
        ServingDeployment.of(serve_as_architectures=("",))
    with pytest.raises(ValueError, match="sequence of class names"):
        architecture_gated_fusions(
            r_q3, framework="sglang", serve_as_architectures="Qwen3MoeForCausalLM"
        )
