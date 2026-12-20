"""Per-layer sibling checkpoint addresses, joined exactly by index."""
from __future__ import annotations

from pathlib import Path
import os
import tempfile
import textwrap

import pydantic
import pytest

from backend.arch.eval.program import Program
from backend.arch.eval.transforms import Deployment
from backend.arch.loader import SpecLoader
from backend.arch.schema.graph import BlockGraph, GraphNode
from backend.arch.schema.model import CheckpointAddress
from backend.arch.spec_tree import iter_leaves
from backend.arch.validate._matching import CheckpointJoin
from backend.hf.header import SafetensorsHeader


os.environ.setdefault("HF_HUB_OFFLINE", "1")


D = 8
V = 8


def _directories(base: Path) -> None:
    for sub in ("components/library", "components/adapters",
                "components/drafts", "models"):
        (base / sub).mkdir(parents=True)


def _load(text: str, *, name: str = "sibling_address"):
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        _directories(base)
        (base / "models" / f"{name}.yaml").write_text(text)
        loader = SpecLoader(base_dir=str(base))
        return loader.match(
            {"model_type": name, "hidden_size": D, "vocab_size": V,
             "torch_dtype": "bfloat16"},
            model_id=name)


VALID = textwrap.dedent(f"""\
    match: {{ model_type: [sibling_address], model_id: [sibling_address] }}
    checkpoint: {{ root: model }}
    dims:
      d_model: config.hidden_size
      n_vocab: config.vocab_size
      n_layers: "4"
    blocks:
      first:
        input_kinds: [activation]
        graph:
          mlp_query: {{ op: parameter_vector, dim: d_model, module: null,
                        checkpoint: {{ prefix: model.bank, index: stack, offset: "0" }},
                        weight_axes: [{{ replicated: true }}] }}
          out: {{ op: mul, in: [x, mlp_query], dim: d_model }}
        outputs: [out]
      rest:
        input_kinds: [activation]
        graph:
          norm: {{ op: rmsnorm, in: x, dim: d_model,
                   weight_axes: [{{ replicated: true }}] }}
          mlp_query: {{ op: parameter_vector, dim: d_model, module: null,
                        checkpoint: {{ prefix: model.bank, index: stack, offset: "0" }},
                        weight_axes: [{{ replicated: true }}] }}
          attn_query: {{ op: parameter_tensor, module: null,
                         shape: ["3", d_model],
                         checkpoint: {{ prefix: model.sibling, index: stack, offset: "-1" }},
                         weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
          q_row: {{ op: slice, in: attn_query, axis: 0,
                    dims: {{ in: "3", out: "1", start: "0" }} }}
          q_flat: {{ op: view_merge, in: q_row }}
          attn_scaled: {{ op: mul, in: [norm, q_flat], dim: d_model }}
          out: {{ op: mul, in: [attn_scaled, mlp_query], dim: d_model }}
        outputs: [out]
    model_inputs:
      input_ids: {{ kind: tokens }}
    model:
      - {{ name: embed, op: embedding, inputs: [input_ids],
           boundary_role: input_embedding, dims: {{ n_vocab: n_vocab, d_model: d_model }},
           weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
      - name: layers
        inputs: [embed]
        repeat: n_layers
        streams: {{hidden: {{ edge_kind: activation, carries: true }} }}
        per_layer:
          assign:
            - {{ type: first, layers: ["0"] }}
            - {{ type: rest, rest: true }}
          map:
            first: {{ template: first }}
            rest: {{ template: rest }}
      - {{ name: head, op: linear, boundary_role: output_head, inputs: [layers],
           dims: {{ in: d_model, out: n_vocab }},
           weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
""")


def _header() -> SafetensorsHeader:
    tensors = {
        "model.embed.weight": ("BF16", (V, D)),
        "model.head.weight": ("BF16", (V, D)),
        **{f"model.layers.{layer}.norm.weight": ("BF16", (D,))
           for layer in range(4)},
        **{f"model.bank.{index}": ("BF16", (D,))
           for index in range(4)},
        **{f"model.sibling.{index}": ("BF16", (3, D))
           for index in range(3)},
    }
    return SafetensorsHeader.from_tensors(tensors)


def _node(program: Program, op: str, name: str):
    return next(node for node in program.nodes()
                if node.op == op and node.name == name)


@pytest.fixture(scope="module")
def resolved():
    return _load(VALID)


@pytest.fixture(scope="module")
def program(resolved):
    return Program.of(resolved)


@pytest.fixture(scope="module")
def analysis(program):
    return (Deployment(program).at(batch=1, input_tokens=4)
            .checkpoint())


def test_external_and_structural_names_use_one_address(resolved, program):
    leaves = iter_leaves(resolved)
    by_key = {(leaf.op, leaf.template): leaf for leaf in leaves}
    assert by_key[("parameter_vector", "first")].tensor_name == (
        "model.bank.{0}")
    assert by_key[("parameter_vector", "rest")].tensor_name == (
        "model.bank.{1-3}")
    assert by_key[("parameter_tensor", "rest")].tensor_name == (
        "model.sibling.{0-2}")
    assert by_key[("rmsnorm", "rest")].tensor_name == (
        "model.layers.X.norm.weight")

    mlp = [node for node in program.nodes()
           if node.op == "parameter_vector" and node.name == "mlp_query"]
    attn = _node(program, "parameter_tensor", "attn_query")
    ordinary = _node(program, "rmsnorm", "norm")
    assert {node.checkpoint_module for node in mlp} == {
        "model.bank.{0}", "model.bank.{1-3}"}
    assert attn.checkpoint_module == "model.sibling.{0-2}"
    assert program.checkpoint_prefix(ordinary) == "model.layers.X."
    assert program.stored_layers(attn.uid) == (1, 2, 3)


def test_the_offset_and_heterogeneous_shapes_claim_exact_indices(analysis):
    rows = {row.name: row for row in analysis.iter_checkpoint()}
    assert rows["model.bank.{0}"].shape == (D,)
    assert rows["model.bank.{1-3}"].shape == (D,)
    assert rows["model.sibling.{0-2}"].shape == (3, D)
    join = CheckpointJoin.of(analysis, _header())
    assert not join.unmatched_header
    assert not join.absent
    assert not [row for row in analysis.iter_checkpoint()
                if row.name.startswith("model.layers.")
                and row.name not in {"model.layers.X.norm.weight"}]


def test_storage_rows_and_leaves_agree(analysis):
    leaf_names = {leaf.tensor_name
                  for leaf in iter_leaves(analysis.program.resolved)}
    row_names = {row.name for row in analysis.iter_checkpoint()}
    assert {"model.bank.{0}", "model.bank.{1-3}",
            "model.sibling.{0-2}"} <= leaf_names
    assert {"model.bank.{0}", "model.bank.{1-3}",
            "model.sibling.{0-2}"} <= row_names
    checkpoint_rows = list(analysis.iter_checkpoint())
    assert len(row_names) == len(checkpoint_rows)


def test_missing_prefix_module_leaf_and_own_copies_are_refused():
    address = CheckpointAddress(prefix="model.bank", index="stack")
    with pytest.raises(pydantic.ValidationError, match="module: null"):
        GraphNode(op="parameter_vector", dim="d_model",
                  checkpoint=address)
    with pytest.raises(pydantic.ValidationError, match="prefix"):
        GraphNode(op="parameter_vector", dim="d_model", module=None,
                  checkpoint=CheckpointAddress(index="stack"))
    with pytest.raises(pydantic.ValidationError, match="parameter leaf"):
        GraphNode(op="add", module=None, checkpoint=address)
    with pytest.raises(pydantic.ValidationError, match="repeat"):
        GraphNode(op="parameter_vector", dim="d_model", module=None,
                  repeat="2", checkpoint=address)


def test_an_unread_sibling_is_refused():
    query = GraphNode(
        op="parameter_vector", dim="d_model", module=None,
        checkpoint=CheckpointAddress(prefix="model.bank", index="stack"))
    out = GraphNode(op="scale_const", inputs=["x"],
                    dims={"in": "d_model"})
    with pytest.raises(pydantic.ValidationError, match="no node reads it"):
        BlockGraph(graph={"query": query, "out": out}, inputs=["x"],
                   outputs=["out"])


def test_the_local_copy_address_is_unchanged():
    node = GraphNode(
        op="parameter_vector", dim="d_model", repeat="2",
        checkpoint=CheckpointAddress(index="local"))
    assert node.checkpoint.index == "local"


@pytest.mark.parametrize("mutation,match", [
    ('offset: "-2"', "negative bank index"),
    ('offset: "unknown"', "not an integer"),
])
def test_bad_offsets_are_refused_at_build(mutation, match):
    text = VALID.replace('prefix: model.sibling, index: stack, offset: "-1"',
                         f'prefix: model.sibling, index: stack, {mutation}')
    with pytest.raises(ValueError, match=match):
        iter_leaves(_load(text))


def test_stack_address_outside_an_indexed_block_is_refused():
    text = textwrap.dedent(f"""\
        match: {{ model_type: [outside], model_id: [outside] }}
        checkpoint: {{ root: model }}
        dims: {{ d_model: config.hidden_size, n_vocab: config.vocab_size }}
        blocks:
          standalone:
            input_kinds: [activation]
            graph:
              query: {{ op: parameter_vector, dim: d_model, module: null,
                        checkpoint: {{ prefix: model.bank, index: stack }},
                        weight_axes: [{{ replicated: true }}] }}
              out: {{ op: mul, in: [x, query], dim: d_model }}
            outputs: [out]
        model_inputs:
          input_ids: {{ kind: tokens }}
        model:
          - {{ name: embed, op: embedding, inputs: [input_ids],
               boundary_role: input_embedding, dims: {{ n_vocab: n_vocab, d_model: d_model }},
               weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
          - {{ name: standalone, op: standalone, inputs: [embed] }}
          - {{ name: head, op: linear, boundary_role: output_head,
               inputs: [standalone], dims: {{ in: d_model, out: n_vocab }},
               weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    """)
    with pytest.raises(ValueError, match="outside an indexed block"):
        iter_leaves(_load(text, name="outside"))


def test_stack_address_in_a_one_shot_template_is_refused():
    text = textwrap.dedent(f"""\
        match: {{ model_type: [one_shot], model_id: [one_shot] }}
        checkpoint: {{ root: model }}
        dims: {{ d_model: config.hidden_size, n_vocab: config.vocab_size }}
        blocks:
          standalone:
            input_kinds: [activation]
            graph:
              query: {{ op: parameter_vector, dim: d_model, module: null,
                        checkpoint: {{ prefix: model.bank, index: stack, offset: "0" }},
                        weight_axes: [{{ replicated: true }}] }}
              out: {{ op: mul, in: [x, query], dim: d_model }}
            outputs: [out]
        model_inputs:
          input_ids: {{ kind: tokens }}
        model:
          - {{ name: embed, op: embedding, inputs: [input_ids],
               boundary_role: input_embedding, dims: {{ n_vocab: n_vocab, d_model: d_model }},
               weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
          - {{ name: standalone, template: standalone, inputs: [embed] }}
          - {{ name: head, op: linear, boundary_role: output_head,
               inputs: [standalone], dims: {{ in: d_model, out: n_vocab }},
               weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
    """)
    with pytest.raises(ValueError, match="outside an indexed block"):
        iter_leaves(_load(text, name="one_shot"))
