"""Focused contracts for explicit registry snapshots and contexts."""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch import dims, ops_base
from backend.arch.ops_base import CONFIG_NAME_TO_OP
from backend.arch.ops_registry import (
    OP_REGISTRY,
    PENDING_OP_PATCH_ENV,
    apply_pending_op_patch,
    configured_registry_from_env,
    load_pending_op_patch,
    load_registry_from_env,
)
from backend.arch.registry_context import registry_snapshot


_PATCH = '''\
NEW_DIM_SYMBOLS = ["d_zzz_context"]
OP_REGISTRATIONS = """
register_op(OpSpec("zzz_context_probe",
    flops_fn=_zero,
    params_fn=_zero,
    shape_in=("B", "s_ctx", "d_zzz_context"),
    shape_out=("B", "s_ctx", "d_zzz_context"),
    shape_kind="preserve",
    formula="y = x",
    description="registry context probe",
    config_names=("zzz_context_probe",),
    required_dims=("d_zzz_context",),
))
"""
'''

_DIM_FRAGMENT = """\
d_zzz_context:
  kind: split_width
  shardable_by: [moe_expert]
  group: backbone
  meaning: registry context probe width
"""


def _write_patch(root: Path) -> Path:
    patch = root / "patch.py"
    patch.write_text(_PATCH, encoding="utf-8")
    (root / "dims.yaml").write_text(_DIM_FRAGMENT, encoding="utf-8")
    return patch


def _probe_is_live() -> bool:
    return ("zzz_context_probe" in OP_REGISTRY
            and "d_zzz_context" in ops_base._CANONICAL_DIMS
            and dims.is_registered("d_zzz_context"))


def test_local_symbols_context_is_thread_local_and_never_global():
    row = {
        "kind": "whole",
        "group": "per_arch_one_offs",
        "meaning": "Context-local symbol.",
    }
    assert not hasattr(dims, "LOCAL")
    seen_in_other_thread: list[bool] = []
    entered = threading.Event()
    proceed = threading.Event()

    def probe_other_thread() -> None:
        assert entered.wait(timeout=2)
        seen_in_other_thread.append("d_context_local" in dims.symbols())
        proceed.set()

    worker = threading.Thread(target=probe_other_thread)
    worker.start()
    with dims.local_symbols_context({"d_context_local": row}, owner="main"):
        assert "d_context_local" in dims.symbols()
        entered.set()
        assert proceed.wait(timeout=2)
    worker.join(timeout=5)
    assert seen_in_other_thread == [False]
    assert "d_context_local" not in dims.symbols()


def test_loading_a_pending_patch_does_not_mutate_shared_registry(tmp_path):
    patch = _write_patch(tmp_path)
    before = registry_snapshot()

    pending = load_pending_op_patch(str(patch))

    assert pending.names == ("zzz_context_probe",)
    assert not _probe_is_live()
    assert dict(OP_REGISTRY) == dict(before.ops)
    assert dict(ops_base._CANONICAL_DIMS) == dict(before.canonical_dims)
    assert dict(CONFIG_NAME_TO_OP) == dict(before.config_names)
    assert not dims.is_registered("d_zzz_context")

    try:
        pending.snapshot.install()
        assert _probe_is_live()
    finally:
        before.install()
    assert not _probe_is_live()


def test_environment_configuration_loads_without_installing(tmp_path):
    patch = _write_patch(tmp_path)
    before = registry_snapshot()
    env = {
        "HA_STRIP_OPS": "linear",
        PENDING_OP_PATCH_ENV: str(patch),
    }

    with mock.patch.dict("os.environ", env):
        configured = load_registry_from_env()

    assert configured.names == ("linear", "zzz_context_probe")
    assert "linear" in OP_REGISTRY
    assert not _probe_is_live()

    try:
        configured.snapshot.install()
        assert "linear" not in OP_REGISTRY
        assert _probe_is_live()
    finally:
        before.install()
    assert "linear" in OP_REGISTRY
    assert not _probe_is_live()


def test_failed_pending_load_restores_the_prior_snapshot(tmp_path):
    patch = _write_patch(tmp_path)
    patch.write_text(
        _PATCH.replace(
            'flops_fn=_zero,',
            'flops_fn=not_a_registration_name,',
        ),
        encoding="utf-8",
    )
    before = registry_snapshot()

    with pytest.raises(ValueError, match="unknown name"):
        load_pending_op_patch(str(patch))

    assert dict(OP_REGISTRY) == dict(before.ops)
    assert dict(CONFIG_NAME_TO_OP) == dict(before.config_names)
    assert dict(ops_base._CANONICAL_DIMS) == dict(before.canonical_dims)
    assert not dims.pending_overlay_entries()


def test_registry_context_restores_all_global_surfaces(tmp_path):
    patch = _write_patch(tmp_path)
    before = registry_snapshot()

    with mock.patch.dict("os.environ", {PENDING_OP_PATCH_ENV: str(patch)}), \
            configured_registry_from_env() as configured:
            assert configured.names == ("zzz_context_probe",)
            assert _probe_is_live()
            assert dict(dims.pending_overlay_entries()) == dict(
                before.pending_dims) | {"d_zzz_context": {
                    "kind": "split_width",
                    "shardable_by": ["moe_expert"],
                    "group": "backbone",
                    "meaning": "registry context probe width",
                }}

    assert not _probe_is_live()
    assert dict(OP_REGISTRY) == dict(before.ops)
    assert dict(ops_base._CANONICAL_DIMS) == dict(before.canonical_dims)
    assert dict(CONFIG_NAME_TO_OP) == dict(before.config_names)
    assert not dims.pending_overlay_entries()


def test_registry_context_blocks_concurrent_installation(tmp_path):
    patch = _write_patch(tmp_path)
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    (other_dir / "patch.py").write_text(
        _PATCH.replace("zzz_context_probe", "zzz_other_probe")
              .replace("d_zzz_context", "d_zzz_other"),
        encoding="utf-8",
    )
    (other_dir / "dims.yaml").write_text(
        _DIM_FRAGMENT.replace("d_zzz_context", "d_zzz_other"),
        encoding="utf-8",
    )
    before = registry_snapshot()
    attempt_started = threading.Event()
    install_done = threading.Event()

    def install_pending_patch() -> None:
        attempt_started.set()
        apply_pending_op_patch(str(other_dir / "patch.py"))
        install_done.set()

    try:
        with mock.patch.dict("os.environ", {PENDING_OP_PATCH_ENV: str(patch)}), \
                configured_registry_from_env():
                worker = threading.Thread(target=install_pending_patch)
                worker.start()
                assert attempt_started.wait(timeout=2)
                worker.join(timeout=0.2)
                assert worker.is_alive()
                assert not install_done.is_set()
                assert _probe_is_live()
                assert "zzz_other_probe" not in OP_REGISTRY
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert install_done.is_set()
        assert not _probe_is_live()
        assert "zzz_other_probe" in OP_REGISTRY
        assert "d_zzz_other" in ops_base._CANONICAL_DIMS
    finally:
        before.install()
    assert not _probe_is_live()
