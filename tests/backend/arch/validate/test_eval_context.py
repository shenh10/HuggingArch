"""Contract tests for the shared validate `EvalContext`.

One `validate()` run used to rebuild `Program.of(resolved)` and re-run
`Deployment._walk` 11+ times across independent check modules. `EvalContext`
shares one `Program` and at most one symbolic walk per `(phase, checkpoint)`
surface, materializing concrete workload points via `Analysis.at(Point(...))`.
"""
from __future__ import annotations

from unittest import mock

import pytest

from backend.arch.eval.program import Program
from backend.arch.eval.transforms import Deployment
from backend.arch.eval.transforms_deployment import Deployment as _DeploymentImpl
from backend.arch.validate import validate
from backend.arch.validate._eval_context import EvalContext
from tests.snapshots import resolve_snapshot, shared_loader


def test_text_model_validate_shares_one_prefill_and_one_decode_walk():
    orig_walk = _DeploymentImpl._walk
    orig_program_of = Program.of
    walks = []
    base_programs = []

    def spy_walk(self, binding, *, checkpoint=False):
        if self.phase.stack is None:
            walks.append((self.phase.kind, checkpoint))
        return orig_walk(self, binding, checkpoint=checkpoint)

    def spy_program_of(cls, resolved, ir=None):
        prog = orig_program_of.__func__(cls, resolved, ir=ir)
        if resolved.site is None:
            base_programs.append(resolved.spec.name)
        return prog

    with mock.patch.object(_DeploymentImpl, "_walk", spy_walk), \
            mock.patch.object(Program, "of", classmethod(spy_program_of)):
        result = validate("deepseek-ai/DeepSeek-V3")

    assert result["valid"] is True, result["errors"]
    assert walks == [("prefill", False), ("decode", False)]
    # 1 base program + at most 1 decode-rebound program (prefill has no variant).
    assert len(base_programs) <= 3


def test_multimodal_validate_bounds_walks_to_four_phase_checkpoint_surfaces():
    orig_walk = _DeploymentImpl._walk
    walks = []

    def spy_walk(self, binding, *, checkpoint=False):
        if self.phase.stack is None:
            walks.append((self.phase.kind, checkpoint))
        return orig_walk(self, binding, checkpoint=checkpoint)

    with mock.patch.object(_DeploymentImpl, "_walk", spy_walk):
        result = validate("Qwen/Qwen3.8-Flash-Next")

    assert result["valid"] is True, result["errors"]
    assert len(walks) == len(set(walks))
    assert len(walks) <= 4
    assert ("prefill", True) in walks
    assert ("decode", True) in walks


def test_eval_context_points_match_standalone_deployments():
    resolved = resolve_snapshot("Qwen/Qwen3.8-Flash-Next", shared_loader())
    ctx = EvalContext(resolved)

    shared_p128 = ctx.analysis("prefill", batch=2, input_tokens=128)
    standalone_p128 = Deployment(Program.of(resolved)).at(
        batch=2, input_tokens=128,
    ).with_dims(dp_attention=1).analyze()
    assert shared_p128.shapes.values == standalone_p128.shapes.values
    assert shared_p128.total().flops == standalone_p128.total().flops

    shared_d16 = ctx.analysis("decode", batch=1, input_tokens=16)
    standalone_d16 = Deployment(Program.of(resolved)).at(
        batch=1, input_tokens=16,
    ).during("decode", cache_len=16).analyze()
    assert shared_d16.binding.get("s_kv") == standalone_d16.binding.get("s_kv")
    assert shared_d16.shapes.values == standalone_d16.shapes.values


def test_eval_context_caches_walk_failures_without_rewalking():
    resolved = resolve_snapshot("deepseek-ai/DeepSeek-V3", shared_loader())
    ctx = EvalContext(resolved)
    calls = 0

    def boom(self, binding, *, checkpoint=False):
        nonlocal calls
        calls += 1
        raise RuntimeError("boom during decode walk")

    with mock.patch.object(_DeploymentImpl, "_walk", boom):
        with pytest.raises(RuntimeError, match="boom during decode walk"):
            ctx.analysis("decode", batch=1, input_tokens=1)
        with pytest.raises(RuntimeError, match="boom during decode walk"):
            ctx.analysis("decode", batch=1, input_tokens=16)

    assert calls == 1
