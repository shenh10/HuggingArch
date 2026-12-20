"""The graph-internal gates judge the decode form too (`_orchestrator`).

A component's `decode_variant` is the same component in the form a decode
step runs. Before this, `_Checks` ran the slice-offset, score-scaling and
selection-width gates over the prefill walk alone, so a decode-only defect —
a wrong `start:`, a re-added `scale_const`, a dropped `group_size` — left
`valid: true` with 0 errors. The decode walk the packing checks already built
is shared with the three gates, and their findings are merged to one
statement per defect.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.arch.eval.dim import Dim
from backend.arch.eval.program import Program
from backend.arch.eval.projection import project_model
from backend.arch.eval.transforms import Deployment
from backend.arch.loader import SpecLoader
from backend.arch.validate import _orchestrator as O
from backend.arch.validate import _score_scaling as scaling
from backend.arch.validate import _selection_width as width
from backend.arch.validate import _slice_offsets as slices
from backend.arch.validate._finding import Finding
from tests.snapshots import resolve_snapshot, shared_loader

QSA = "Qwen/Qwen3.8-Flash-Next"


@pytest.fixture(scope="module")
def graphs():
    resolved = resolve_snapshot(QSA, shared_loader())
    deployment = Deployment(Program.of(resolved)).at(
        batch=1, input_tokens=1)
    return deployment.analyze(), deployment.during("decode").checkpoint()


def _shell(prefill, decode=None, crash=None):
    checks = object.__new__(O._Checks)
    checks.model_result = SimpleNamespace(analysis=prefill)
    checks.decode = decode
    checks.decode_crash = crash or []
    return checks


def test_the_decode_walk_is_the_decode_form(graphs):
    _prefill, decode = graphs
    window = next(n for n in decode.program.nodes()
                  if (n.name or "").endswith("index_k_win")
                  and "key_pool" in n.display_path)
    # The decode form's slot axis is `s_ctx / compress_ratio` (the block a
    # step completes); the prefill form writes `floor(...)` over a usable
    # prefix. Same display path, different component.
    assert window.dims_raw["s_slots"] == "s_ctx / compress_ratio"


def test_each_graph_gate_sees_the_prefill_and_the_decode_walk(graphs):
    prefill, decode = graphs
    checks = _shell(prefill, decode)
    seen = []

    def spy(analysis):
        seen.append(analysis)
        return []

    for _gate in (slices.run_slice_offset_check,
                  scaling.run_score_scaling_check,
                  width.run_selection_width_check):
        seen.clear()
        checks._over_both_graphs(spy)
        assert seen == [prefill, decode]


def test_the_three_gates_are_clean_on_the_qsa_decode_walk(graphs):
    _prefill, decode = graphs
    errors, warnings = slices.run_slice_offset_check(decode)
    assert errors == []
    assert not [f for f in warnings if "qsa" in (f.node or "")]
    assert scaling.run_score_scaling_check(decode) == ([], [])
    assert width.run_selection_width_check(decode) == []


def test_a_decode_only_slice_regression_reaches_the_verdict(graphs):
    """The counterfactual: prefill clean, the decode form's `index_k_pe`
    taking a window outside its axis. The merge reports the decode finding."""
    prefill, decode = graphs
    node = next(n for n in decode.program.nodes()
                if n.op == "slice" and (n.name or "").endswith("index_k_pe")
                and "key_pool" in n.display_path)
    own = decode.node_dims.values[node.uid]
    original = own["start"]
    own["start"] = Dim.of(999)
    try:
        checks = _shell(prefill, decode)
        errors, _warnings = checks._over_both_graphs(
            slices.run_slice_offset_check)
    finally:
        own["start"] = original
    assert any(f.kind == slices.BOUNDS and "index_k_pe" in f.detail
               for f in errors)
    # Prefill alone says nothing: the defect is the decode form's.
    assert slices.run_slice_offset_check(prefill)[0] == []


def test_a_crashed_decode_walk_gates_instead_of_passing_unseen(graphs):
    prefill, _decode = graphs
    crash = Finding(kind="check_crashed", detail="decode walk raised")
    checks = _shell(prefill, decode=None, crash=[crash])
    errors, warnings = checks._over_both_graphs(
        slices.run_slice_offset_check)
    assert any(f.kind == "check_crashed" for f in errors)
    assert any(f.kind == "check_crashed" for f in warnings)


# A one-block model whose prefill FFN tiles its fused gate/up projection and
# whose decode form shifts the `up` window past the axis. Nothing else
# differs between the forms, so the only finding is the decode one.
_DECODE_SLICE_SPEC = """
match:
  model_type: [_test_decode_slice_gate]
dims:
  d_model: config.hidden_size
  d_ffn: config.intermediate_size
  n_vocab: config.vocab_size
  n_layers: config.num_hidden_layers
blocks:
  mlp:
    role: ffn_dense
    decode_variant: mlp_decode
    input_kinds: [activation]
    graph:
      gate_up: { op: linear, in: x, dims: { in: d_model, out: "2 * d_ffn" }, weight_axes: [{ replicated: true }, { replicated: true }] }
      gate: { op: slice, in: gate_up, dims: { in: "2 * d_ffn", out: d_ffn, start: "0" } }
      up: { op: slice, in: gate_up, dims: { in: "2 * d_ffn", out: d_ffn, start: d_ffn } }
      act: { op: silu, in: gate, dim: d_ffn }
      mul: { op: mul, in: [act, up], dim: d_ffn }
      down: { op: linear, in: mul, dims: { in: d_ffn, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [down]
  mlp_decode:
    role: ffn_dense
    input_kinds: [activation]
    graph:
      gate_up: { op: linear, in: x, dims: { in: d_model, out: "2 * d_ffn" }, weight_axes: [{ replicated: true }, { replicated: true }] }
      gate: { op: slice, in: gate_up, dims: { in: "2 * d_ffn", out: d_ffn, start: "0" } }
      up: { op: slice, in: gate_up, dims: { in: "2 * d_ffn", out: d_ffn, start: "d_ffn + 1" } }
      act: { op: silu, in: gate, dim: d_ffn }
      mul: { op: mul, in: [act, up], dim: d_ffn }
      down: { op: linear, in: mul, dims: { in: d_ffn, out: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
    outputs: [down]
model_inputs:
  input_ids: { kind: tokens }
model:
  - { name: embed_tokens, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ replicated: true }, { replicated: true }] }
  - name: layers
    repeat: n_layers
    template: mlp
    inputs: [embed_tokens]
    streams: {hidden: { edge_kind: activation, carries: true } }
  - { name: lm_head, op: linear, boundary_role: output_head, inputs: [layers],
      dims: { in: d_model, out: n_vocab }, weight_axes: [{ replicated: true }, { replicated: true }] }
"""


def test_validate_gates_a_decode_only_slice_regression(tmp_path, monkeypatch):
    """End to end through `_Checks`: the prefill walk is clean, and the one
    out-of-bounds window lives in the decode form."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    models = tmp_path / "models"
    models.mkdir()
    (models / "demo.yaml").write_text(_DECODE_SLICE_SPEC)
    loader = SpecLoader(overlay_model_dirs=[str(models)])
    spec = loader.load_model_spec(str(models / "demo.yaml"))
    config = {
        "model_type": "_test_decode_slice_gate", "torch_dtype": "bfloat16",
        "hidden_size": 16, "intermediate_size": 8, "vocab_size": 32,
        "num_hidden_layers": 1,
    }
    resolved = loader.resolve(spec, config, model_id="demo")
    model_result = project_model(resolved, checkpoint=True)
    assert slices.run_slice_offset_check(model_result.analysis)[0] == []

    checks = O._Checks("demo", resolved, config, model_result, None)
    assert checks.decode is not None
    assert checks.crashed == []
    assert [f.kind for f in checks.slice_offset_errors] == [slices.BOUNDS]
    assert "up__mlp" in checks.slice_offset_errors[0].detail
    errors = O._gating_errors(
        checks, None, model_result, [], [], lambda lever: False)
    assert any("up__mlp" in str(error) for error in errors)
