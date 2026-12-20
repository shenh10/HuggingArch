"""HA_PENDING_OP_PATCH registers a proposal op in THIS process only."""
from __future__ import annotations

import sys
import os
import subprocess
from pathlib import Path
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.ops_registry import (
    OP_REGISTRY,
    PENDING_OP_PATCH_ENV,
    apply_pending_op_patch,
    configured_registry_from_env,
    strip_ops_from_env,
)
from backend.arch.promote_op_proposal import read_artifacts
from backend.arch.ops_patch_eval import evaluate_registration
from backend.arch import ops_patch_eval
from backend.arch import promote_op_proposal as promote


_PATCH = '''\
NEW_DIM_SYMBOLS = []
OP_REGISTRATIONS = """
register_op(OpSpec("zzz_pending_probe",
    flops_fn=_zero,
    params_fn=_zero,
    shape_in=("B", "s_ctx", "d_model"),
    shape_out=("B", "s_ctx", "d_model"),
    shape_kind="preserve",
    formula="y = x",
    description="test probe",
    required_dims=(),
))
"""
'''


def test_apply_pending_op_patch_registers_and_is_reversible(tmp_path):
    patch = tmp_path / "patch.py"
    patch.write_text(_PATCH, encoding="utf-8")
    assert "zzz_pending_probe" not in OP_REGISTRY
    added = apply_pending_op_patch(str(patch))
    assert added == ("zzz_pending_probe",)
    assert "zzz_pending_probe" in OP_REGISTRY
    OP_REGISTRY.pop("zzz_pending_probe")
    assert "zzz_pending_probe" not in OP_REGISTRY


def test_registration_lambdas_are_evaluated_not_executed(tmp_path):
    """A proposal's cost lambdas become restricted AST closures."""
    patch = tmp_path / "patch.py"
    patch.write_text(
        'OP_REGISTRATIONS = """\n'
        'register_op(OpSpec("zzz_pending_probe",\n'
        '    flops_fn=lambda d: 2 * d["B"] * d["s_ctx"] * d["d_model"],\n'
        '    params_fn=lambda d, scale=3: scale * d["d_model"],\n'
        '    shape_in=("B", "s_ctx", "d_model"),\n'
        '    shape_out=("B", "s_ctx", "d_model"),\n'
        '    shape_kind="preserve",\n'
        '    formula="y = x",\n'
        '    description="test probe",\n'
        '    required_dims=("d_model",),\n'
        '))\n'
        '"""\n',
        encoding="utf-8",
    )
    added = apply_pending_op_patch(str(patch))
    assert added == ("zzz_pending_probe",)
    op = OP_REGISTRY["zzz_pending_probe"]
    try:
        assert int(op.flops_fn(
            {"B": 2, "s_ctx": 3, "d_model": 4})) == 48
        assert int(op.params_fn({"d_model": 4})) == 12
    finally:
        OP_REGISTRY.pop("zzz_pending_probe", None)


def test_registration_lambdas_cannot_delay_registry_mutation(tmp_path):
    """A cost lambda runs after the registration window and its rollback.

    It therefore sees the declaration/runtime environment, not the
    registration environment: `register_op` is deliberately absent, so a
    delayed call cannot add an op after the patch has reported success.
    """
    patch = tmp_path / "patch.py"
    patch.write_text(
        'OP_REGISTRATIONS = """\n'
        'register_op(OpSpec("zzz_pending_probe",\n'
        '    flops_fn=lambda d: register_op(OpSpec("zzz_late_probe",\n'
        '        flops_fn=_zero, params_fn=_zero,\n'
        '        shape_in=("B", "s_ctx", "d_model"),\n'
        '        shape_out=("B", "s_ctx", "d_model"),\n'
        '        shape_kind="preserve", formula="y = x",\n'
        '        description="late mutation", required_dims=())),\n'
        '    params_fn=_zero,\n'
        '    shape_in=("B", "s_ctx", "d_model"),\n'
        '    shape_out=("B", "s_ctx", "d_model"),\n'
        '    shape_kind="preserve", formula="y = x",\n'
        '    description="delayed mutation probe", required_dims=(),\n'
        '))\n'
        '"""\n',
        encoding="utf-8",
    )
    assert apply_pending_op_patch(str(patch)) == ("zzz_pending_probe",)
    op = OP_REGISTRY["zzz_pending_probe"]
    try:
        with pytest.raises(ValueError, match="unknown name 'register_op'"):
            op.flops_fn({})
        assert "zzz_late_probe" not in OP_REGISTRY
    finally:
        OP_REGISTRY.pop("zzz_pending_probe", None)


def test_safe_builtin_policy_is_exact():
    """The restricted evaluator names the builtins it may call, and no more."""
    expected = (
        abs, all, any, bool, divmod, enumerate, float, frozenset, int,
        len, list, map, max, min, range, reversed, set, sorted, str, sum,
        tuple, zip,
    )
    safe = ops_patch_eval._SAFE_BUILTINS

    assert tuple(safe.values()) == expected
    assert set(safe) == {builtin.__name__ for builtin in expected}
    assert not (
        {"eval", "exec", "compile", "open", "__import__"}
        & set(safe)
    )


def test_patch_fields_come_from_the_artifact_schema():
    """The parser and default row cannot drift on patch field names."""
    assert frozenset(
        {"DIM_SECTION_COMMENT", "NEW_DIM_SYMBOLS", "OP_REGISTRATIONS"}
    ) == promote._PATCH_FIELDS


def test_registration_lambdas_keep_the_safe_builtin_vocabulary(tmp_path):
    """The restricted walk retains the old namespace's harmless `all` /
    `any`, so an existing proposal expression does not regress."""
    patch = tmp_path / "patch.py"
    patch.write_text(
        'OP_REGISTRATIONS = """\n'
        'register_op(OpSpec("zzz_pending_probe",\n'
        '    flops_fn=lambda d: int(all([d["B"] > 0]) and any([d["s_ctx"] > 0]))\n'
        '                       * d["B"] * d["s_ctx"] * d["d_model"],\n'
        '    params_fn=_zero,\n'
        '    shape_in=("B", "s_ctx", "d_model"),\n'
        '    shape_out=("B", "s_ctx", "d_model"),\n'
        '    shape_kind="preserve", formula="y = x",\n'
        '    description="builtin probe", required_dims=("d_model",),\n'
        '))\n'
        '"""\n',
        encoding="utf-8",
    )
    assert apply_pending_op_patch(str(patch)) == ("zzz_pending_probe",)
    op = OP_REGISTRY["zzz_pending_probe"]
    try:
        assert int(op.flops_fn(
            {"B": 2, "s_ctx": 3, "d_model": 4})) == 24
    finally:
        OP_REGISTRY.pop("zzz_pending_probe", None)


def test_registration_lambdas_follow_python_call_arity(tmp_path):
    patch = tmp_path / "patch.py"
    patch.write_text(
        'OP_REGISTRATIONS = """\n'
        'register_op(OpSpec("zzz_pending_probe",\n'
        '    flops_fn=lambda d, flag=False: 0 if not flag else d["B"],\n'
        '    params_fn=_zero,\n'
        '    shape_in=("B",), shape_out=("B",),\n'
        '    shape_kind="preserve", formula="y = x",\n'
        '    description="arity probe", required_dims=(),\n'
        '))\n'
        '"""\n',
        encoding="utf-8",
    )
    assert apply_pending_op_patch(str(patch)) == ("zzz_pending_probe",)
    op = OP_REGISTRY["zzz_pending_probe"]
    try:
        assert op.flops_fn({"B": 2}, flag=False) == 0
        with pytest.raises(TypeError, match="multiple values"):
            op.flops_fn({"B": 2}, d={"B": 3})
    finally:
        OP_REGISTRY.pop("zzz_pending_probe", None)


def test_registration_dim_helpers_are_values_not_a_module(tmp_path):
    """`_dim.minimum(...)` is the spelling the registry's own rows use, so
    proposals may use it too — but `_dim` is a helper value, never the module
    whose traversal the evaluator refuses."""
    patch = tmp_path / "patch.py"
    patch.write_text(
        'OP_REGISTRATIONS = """\n'
        'register_op(OpSpec("zzz_pending_probe",\n'
        '    flops_fn=lambda d: _dim.minimum(d["B"], 2) * d["d_model"],\n'
        '    params_fn=_zero,\n'
        '    shape_in=("B", "d_model"), shape_out=("B", "d_model"),\n'
        '    shape_kind="preserve", formula="y = x",\n'
        '    description="dim helper probe", required_dims=("d_model",),\n'
        '))\n'
        '"""\n',
        encoding="utf-8",
    )
    assert apply_pending_op_patch(str(patch)) == ("zzz_pending_probe",)
    op = OP_REGISTRY["zzz_pending_probe"]
    try:
        assert int(op.flops_fn({"B": 5, "d_model": 3})) == 6
    finally:
        OP_REGISTRY.pop("zzz_pending_probe", None)


def test_registration_lambdas_close_over_their_own_locals(tmp_path):
    """A lambda body may itself contain a lambda; the inner one closes over
    the outer argument just as Python's closure does."""
    patch = tmp_path / "patch.py"
    patch.write_text(
        'OP_REGISTRATIONS = """\n'
        'register_op(OpSpec("zzz_pending_probe",\n'
        '    flops_fn=lambda d: (lambda scale: scale * d["B"])(2),\n'
        '    params_fn=_zero,\n'
        '    shape_in=("B",), shape_out=("B",),\n'
        '    shape_kind="preserve", formula="y = x",\n'
        '    description="nested lambda probe", required_dims=(),\n'
        '))\n'
        '"""\n',
        encoding="utf-8",
    )
    assert apply_pending_op_patch(str(patch)) == ("zzz_pending_probe",)
    op = OP_REGISTRY["zzz_pending_probe"]
    try:
        assert int(op.flops_fn({"B": 3})) == 6
    finally:
        OP_REGISTRY.pop("zzz_pending_probe", None)


def test_registration_lambda_defaults_use_the_runtime_environment(tmp_path):
    """A default expression may itself be a lambda; it closes over the same
    runtime environment rather than reaching back into registration."""
    patch = tmp_path / "patch.py"
    patch.write_text(
        'OP_REGISTRATIONS = """\n'
        'register_op(OpSpec("zzz_pending_probe",\n'
        '    flops_fn=lambda d, factor=lambda: 7: factor() * d["B"],\n'
        '    params_fn=_zero,\n'
        '    shape_in=("B",), shape_out=("B",),\n'
        '    shape_kind="preserve", formula="y = x",\n'
        '    description="default lambda probe", required_dims=(),\n'
        '))\n'
        '"""\n',
        encoding="utf-8",
    )
    assert apply_pending_op_patch(str(patch)) == ("zzz_pending_probe",)
    op = OP_REGISTRY["zzz_pending_probe"]
    try:
        assert int(op.flops_fn({"B": 3})) == 21
    finally:
        OP_REGISTRY.pop("zzz_pending_probe", None)


def test_apply_pending_op_patch_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        apply_pending_op_patch(str(tmp_path / "nope.py"))


def test_strip_ops_from_env_removes_only_named_ops():
    """The experiment strips exactly the named ops from this process."""
    linear = OP_REGISTRY["linear"]
    with mock.patch.dict("os.environ", {"HA_STRIP_OPS": "linear, no_such_op"}):
        assert strip_ops_from_env() == ("linear",)
        assert "linear" not in OP_REGISTRY
        assert "embedding" in OP_REGISTRY
    OP_REGISTRY["linear"] = linear


def test_configured_registry_from_env_applies_and_restores_patch(tmp_path):
    patch = tmp_path / "patch.py"
    patch.write_text(_PATCH, encoding="utf-8")
    with mock.patch.dict("os.environ", {PENDING_OP_PATCH_ENV: str(patch)}), \
            configured_registry_from_env() as configured:
            assert configured.names == ("zzz_pending_probe",)
            assert "zzz_pending_probe" in OP_REGISTRY
    assert "zzz_pending_probe" not in OP_REGISTRY


def test_import_does_not_apply_pending_patch(tmp_path):
    """Importing the registry is side-effect free; configuration is explicit."""
    patch = tmp_path / "patch.py"
    patch.write_text(_PATCH, encoding="utf-8")
    code = (
        "from backend.arch.ops_registry import OP_REGISTRY; "
        "assert 'zzz_pending_probe' not in OP_REGISTRY"
    )
    env = {**os.environ, PENDING_OP_PATCH_ENV: str(patch)}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_patch_artifacts_are_read_without_executing_patch_py(tmp_path):
    """Reading a proposal never runs its patch module."""
    marker = tmp_path / "executed"
    patch = tmp_path / "patch.py"
    patch.write_text(
        '"""proposal"""\n'
        "NEW_DIM_SYMBOLS = []\n"
        'OP_REGISTRATIONS = ""\n'
        f"open({str(marker)!r}, 'w')\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="may only assign"):
        read_artifacts(tmp_path)
    assert not marker.exists()


def test_patch_registration_may_strip_a_string_literal(tmp_path):
    patch = tmp_path / "patch.py"
    patch.write_text('OP_REGISTRATIONS = """\nprobe\n""".strip()\n',
                     encoding="utf-8")
    assert read_artifacts(tmp_path)["registration"] == "probe"


def test_pending_patch_cannot_replace_a_registered_op(tmp_path):
    """A proposal is an addition, not a second spelling of a primitive."""
    patch = tmp_path / "patch.py"
    patch.write_text(_PATCH.replace('"zzz_pending_probe"', '"linear"'),
                     encoding="utf-8")
    linear = OP_REGISTRY["linear"]
    with pytest.raises(ValueError, match="proposal ops must be novel"):
        apply_pending_op_patch(str(patch))
    assert OP_REGISTRY["linear"] is linear


def test_pending_patch_registration_has_no_builtin_escape(tmp_path):
    patch = tmp_path / "patch.py"
    marker = tmp_path / "escaped"
    registration = f"open({str(marker)!r}, 'w')"
    patch.write_text(f"OP_REGISTRATIONS = {registration!r}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown name"):
        apply_pending_op_patch(str(patch))
    assert not marker.exists()


def test_registration_rejects_private_attribute_access(tmp_path):
    """The AST walk refuses the usual Python escape hatch."""
    registration = 'sp.__dict__["open"]("nope", "w")'
    patch = tmp_path / "patch.py"
    patch.write_text(f"OP_REGISTRATIONS = {registration!r}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="private attribute"):
        apply_pending_op_patch(str(patch))


def test_registration_rejects_module_attribute_access(tmp_path):
    """A public module member is not a safe surface: SymPy's `sympify`
    evaluates Python expression strings, reopening the channel this
    evaluator exists to close. Modules are not handed to registration, and
    even one passed by a future caller cannot be traversed."""
    patch = tmp_path / "patch.py"
    registration = (
        'sp.sympify("__import__(\'math\').sqrt(4)")'
    )
    patch.write_text(f"OP_REGISTRATIONS = {registration!r}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown name 'sp'"):
        apply_pending_op_patch(str(patch))


def test_evaluator_refuses_module_attribute_access_even_if_supplied():
    """The AST walk itself refuses module traversal, not merely the current
    allowlist, so a future environment entry point cannot reintroduce the
    `sympify` bypass."""
    import sympy as sp

    with pytest.raises(ValueError, match="module attribute access"):
        evaluate_registration(
            'sp.sympify("__import__(\'math\').sqrt(4)")',
            {"sp": sp},
            {"sp": sp},
        )


def test_registration_rejects_statements(tmp_path):
    """A proposal string is one expression, never a code block."""
    registration = 'open("nope", "w") or 1'
    patch = tmp_path / "patch.py"
    patch.write_text(f"OP_REGISTRATIONS = {registration!r}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown name"):
        apply_pending_op_patch(str(patch))


_FRAGMENT = """\
d_zzz_probe:
  kind: split_width
  shardable_by: [moe_expert]
  group: backbone
  meaning: pending-op probe width
"""


def test_apply_pending_op_patch_rejects_non_mapping_fragment(tmp_path):
    from backend.arch import dims

    patch = tmp_path / "patch.py"
    patch.write_text(_PATCH, encoding="utf-8")
    (tmp_path / "dims.yaml").write_text("- not a mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        apply_pending_op_patch(str(patch))
    assert "zzz_pending_probe" not in OP_REGISTRY
    assert not dims.is_registered("d_zzz_probe")


def test_apply_pending_op_patch_overlays_dims_fragment(tmp_path):
    from backend.arch import dims, ops_base

    patch = tmp_path / "patch.py"
    patch.write_text(
        _PATCH.replace("NEW_DIM_SYMBOLS = []", 'NEW_DIM_SYMBOLS = ["d_zzz_probe"]'),
        encoding="utf-8",
    )
    (tmp_path / "dims.yaml").write_text(_FRAGMENT, encoding="utf-8")
    assert not dims.is_registered("d_zzz_probe")
    try:
        apply_pending_op_patch(str(patch))
        assert dims.is_registered("d_zzz_probe")
        assert dims.get("d_zzz_probe").kind == "split_width"
        assert "d_zzz_probe" in ops_base._CANONICAL_DIMS
    finally:
        OP_REGISTRY.pop("zzz_pending_probe", None)
        ops_base._CANONICAL_DIMS.pop("d_zzz_probe", None)
        dims.overlay_pending(None)
        assert not dims.is_registered("d_zzz_probe")
