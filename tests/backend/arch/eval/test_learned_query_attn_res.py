"""The learned-query AttnRes primitive and its reference oracle."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import textwrap

import pytest

try:
    import torch
except ModuleNotFoundError:
    torch = None

from backend.arch.eval.dim import value_of
from backend.arch.eval.program import Program
from backend.arch.eval.transforms import Deployment, ParallelConfig
from backend.arch.loader import SpecLoader
from backend.arch.ops import OP_REGISTRY


requires_torch = pytest.mark.skipif(
    torch is None, reason="torch reference oracle is not installed")


os.environ.setdefault("HF_HUB_OFFLINE", "1")

D = 8
V = 8


def _resolved(n_queries: int):
    text = textwrap.dedent(f"""\
        match: {{ model_type: [learned_query], model_id: [learned_query] }}
        checkpoint: {{ root: model }}
        dims:
          d_model: config.hidden_size
          n_vocab: config.vocab_size
          n_queries: "{n_queries}"
          n_layers: "2"
        blocks:
          block:
            input_kinds: [activation]
            graph:
              query: {{ op: parameter_tensor, shape: [n_queries, d_model],
                        weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
              history: {{ op: stack_init, in: x }}
              res: {{ op: learned_query_attn_res, in: [x, history, query] }}
              q_slice: {{ op: slice, in: res, axis: 2,
                          dims: {{ in: n_queries, out: "1", start: "0" }} }}
              flat: {{ op: view_merge, in: q_slice }}
            outputs: [flat]
        model_inputs:
          input_ids: {{ kind: tokens }}
        model:
          - {{ name: embed, op: embedding, inputs: [input_ids],
               boundary_role: input_embedding, dims: {{ n_vocab: n_vocab, d_model: d_model }},
               weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
          - {{ name: layers, inputs: [embed], repeat: n_layers,
               streams: {{hidden: {{ edge_kind: activation, carries: true }} }}, template: block }}
          - {{ name: head, op: linear, boundary_role: output_head,
               inputs: [layers], dims: {{ in: d_model, out: n_vocab }},
               weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    """)
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        for sub in ("components/library", "components/adapters",
                    "components/drafts", "models"):
            (base / sub).mkdir(parents=True)
        (base / "models" / "learned_query.yaml").write_text(text)
        return SpecLoader(base_dir=str(base)).match(
            {"model_type": "learned_query", "hidden_size": D,
             "vocab_size": V, "torch_dtype": "bfloat16"},
            model_id="learned_query")


def _oracle(prefix, history, query):
    cat = torch.cat([history, prefix.unsqueeze(2)], dim=2)
    normalized = cat * torch.rsqrt(
        cat.pow(2).mean(-1, keepdim=True) + 1e-6)
    scores = torch.einsum("btnd,jd->btjn", normalized, query)
    scores = scores / (normalized.shape[-1] ** 0.5)
    weights = torch.softmax(scores, dim=2)
    return torch.einsum("btjn,btnd->btjd", weights, normalized)


@pytest.mark.parametrize("n_queries", [1, 3])
@requires_torch
def test_reference_matches_the_source_formula(n_queries):
    from kernel_bench.refs import _learned_query_attn_res_reference

    torch.manual_seed(7)
    prefix = torch.randn(2, 5, D)
    history = torch.randn(2, 5, 3, D)
    query = torch.randn(n_queries, D)
    got = _learned_query_attn_res_reference(
        {"prefix": prefix, "history": history, "query": query})
    expected = _oracle(prefix, history, query)
    assert got.shape == (2, 5, n_queries, D)
    torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)


@requires_torch
def test_distinct_queries_produce_distinct_outputs():
    from kernel_bench.refs import _learned_query_attn_res_reference

    torch.manual_seed(11)
    prefix = torch.randn(1, 3, D)
    history = torch.randn(1, 3, 2, D)
    queries = torch.eye(3, D)
    outputs = _learned_query_attn_res_reference(
        {"prefix": prefix, "history": history, "query": queries})
    assert not torch.allclose(outputs[:, :, 0], outputs[:, :, 1])
    assert not torch.allclose(outputs[:, :, 1], outputs[:, :, 2])


def test_registry_declares_exact_layout_and_flops():
    op = OP_REGISTRY["learned_query_attn_res"]
    assert op.shape_in == (
        ("B", "s_ctx", "d_model"),
        ("B", "s_ctx", "Sar", "d_model"),
        ("n_queries", "d_model"),
    )
    assert op.shape_out == ("B", "s_ctx", "n_queries", "d_model")
    assert op.input_rank_is_exact
    dims = {"B": 2, "s_ctx": 5, "Sar": 3, "d_model": D}
    assert int(op.flops_fn({**dims, "n_queries": 1})) == 3 * 2 * 5 * 4 * D
    assert int(op.flops_fn({**dims, "n_queries": 3})) == 7 * 2 * 5 * 4 * D


def test_layout_preserves_s_ctx_and_sar_under_tp8_cp2():
    program = Program.of(_resolved(3))
    node = next(n for n in program.nodes() if n.op == "learned_query_attn_res")
    analysis = Deployment(
        program,
        config=ParallelConfig(tp_attention=8, tp_dense_ffn=8,
                              tp_moe_expert=8, ep_moe=2, cp=2),
    ).at(batch=1, input_tokens=4).analyze()
    shape = analysis.shapes.values[node.uid]
    assert [len(port) for port in shape.ins] == [3, 4, 2]
    assert len(shape.out) == 4
    history = shape.ins[1]
    assert history[1].is_("s_query")
    assert int(value_of(history[2])) == 1
    assert shape.out[1].is_("s_query")
    assert shape.out[2].is_("n_queries")
