"""The inner-stream table's ownership boundary.

These tests pin the schedule fields `iter_tree` publishes and the refusals
that belong to the stream-table owner. Edge-kind compatibility and the
whole-stack walk cycle are deliberately tested at their own owners: the
table consumes those answers rather than re-deriving them.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest

from backend.arch.eval.program import Program
from backend.arch.eval.refusal import SpecRefusal
from backend.arch.loader import SpecLoadError, SpecLoader
from backend.arch.spec_tree.build import SpecTreeWalker
from backend.arch.spec_tree import StreamReadRefusal, iter_tree


_BLOCKS = """\
blocks:
  w:
    input_kinds: [activation]
    stream_out: { s: n }
    stream_out_kinds: { s: activation }
    graph:
      n: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [n]
  r:
    input_kinds: [activation]
    reads: [s]
    read_kinds: { s: activation }
    graph:
      g: { op: mul, in: [x, s], dim: d_model }
    outputs: [g]
  plain:
    input_kinds: [activation]
    graph:
      n: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [n]
  gate:
    inputs: [h, x0]
    input_kinds: [activation, activation]
    graph:
      n: { op: rmsnorm, in: x0, dim: d_model, weight_axes: [{ replicated: true }] }
      a: { op: add, in: [h, n], dim: d_model }
    outputs: [a]
"""

_EMBED = """\
  - { name: embed, op: embedding, inputs: [input_ids], boundary_role: input_embedding,
      dims: { n_vocab: d_model, d_model: d_model },
      weight_axes: [{ replicated: true }, { replicated: true }] }
"""

_HEAD = """\
  - { name: head, op: linear, boundary_role: output_head, inputs: [layers],
      dims: { in: d_model, out: d_model },
      weight_axes: [{ replicated: true }, { replicated: true }] }
"""


def _load(name: str, text: str, **config):
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        for sub in ("components/library", "components/adapters",
                    "components/drafts", "models"):
            (base / sub).mkdir(parents=True)
        (base / "models" / f"{name}.yaml").write_text(text)
        return SpecLoader(base_dir=str(base)).match(
            {"model_type": name, "torch_dtype": "bfloat16", "hidden_size": 8,
             **config}, model_id=name)


def _spec(name: str, assign: str, *, blocks: str = _BLOCKS,
          streams: str = "s: { edge_kind: activation }",
          loop: str = "", extra: str = "") -> str:
    """A six-layer stack; `assign` rows select the blocks above."""
    types = "\n        ".join(
        f"{name}: {{ template: {name} }}"
        for name in dict.fromkeys(re.findall(r"type: (\w+)", assign)))
    loop_line = f"    loop: {loop}\n" if loop else ""
    return f"""\
match: {{ model_type: [{name}], model_id: [{name}] }}
dims: {{ d_model: config.hidden_size, n_layers: "6", loop_first: "2", loop_last: "3" }}
{blocks}model_inputs:
  input_ids: {{ kind: tokens }}
model:
{_EMBED}  - name: layers
    inputs: [embed]
    repeat: n_layers
{loop_line}    streams: {{hidden: {{ edge_kind: activation, carries: true }}, {streams} }}
    per_layer:
      assign:
{assign}      map:
        {types}
{_HEAD}{extra}"""


def _rows(*rows: str) -> str:
    return "".join(f"        - {row}\n" for row in rows)


def test_the_published_schedule_pairs_readers_with_one_writer():
    """The tree API is unchanged: one row per reader, one writer uid, and
    the authored `reads_from` form beside them."""
    resolved = _load("stc_schedule", _spec("stc_schedule", _rows(
        '{ type: w, layers: ["0", "2"] }',
        '{ type: r, layers: ["3", "4", "5"], reads_from: { s: "0" } }',
        '{ type: plain, layers: ["1"] }')))
    ir = iter_tree(resolved)
    reader = next(meta for meta, roots in ir.blocks
                  if meta.template_name == "r")
    writer_roots = next(roots for meta, roots in ir.blocks
                        if meta.template_name == "w")
    stack = reader.iteration_owner
    writer_uid = next(node.uid for node in writer_roots if node.name == "n")

    assert ir.stream_reads == {
        (stack, layer, "s"): (stack, 0) for layer in (3, 4, 5)
    }
    assert ir.stream_writes == {
        (stack, 0, "s"): writer_uid,
        (stack, 2, "s"): writer_uid,
    }
    assert ir.stream_read_forms == {
        (stack, layer, "s"): "0" for layer in (3, 4, 5)
    }


def test_raw_tree_finalization_publishes_the_stream_schedule():
    """`RawSpecIRTree.finalize()` is the complete lifecycle, not a structural
    half-finalization followed by a caller remembering the stream table."""
    resolved = _load("stc_raw_finalize", _spec("stc_raw_finalize", _rows(
        '{ type: w, layers: ["0", "2"] }',
        '{ type: r, layers: ["3", "4", "5"], reads_from: { s: "0" } }',
        '{ type: plain, layers: ["1"] }')))
    raw = SpecTreeWalker(resolved).build_ir_tree()

    ir = raw.finalize()

    assert ir.stream_reads
    assert ir.stream_read_forms
    assert ir.stream_writes
    published = iter_tree(resolved)
    assert (published.stream_reads, published.stream_read_forms,
            published.stream_writes) == (
        ir.stream_reads, ir.stream_read_forms, ir.stream_writes)


def test_a_reader_without_a_declared_source_is_refused():
    resolved = _load("stc_missing", _spec("stc_missing", _rows(
        '{ type: w, layers: ["0"] }',
        '{ type: r, rest: true }')))
    with pytest.raises(StreamReadRefusal) as refused:
        iter_tree(resolved)
    assert refused.value.declaration == "reads_from"
    assert "names no layer it reads it from" in str(refused.value)
    assert "layers 0 write it" in refused.value.fix


def test_stream_refusal_leaves_no_publication_state(monkeypatch) -> None:
    """A refused stream table is not cached or partially scheduled."""
    resolved = _load("stc_refusal_state", _spec("stc_refusal_state", _rows(
        '{ type: w, layers: ["0"] }',
        '{ type: r, rest: true }')))
    raw = SpecTreeWalker(resolved).build_ir_tree()
    monkeypatch.setattr(resolved, "_spec_tree_ir_cache", None)

    with pytest.raises(StreamReadRefusal):
        raw.finalize()

    tree = raw._tree
    assert tree._construction_stage == "structural"
    assert (tree.stream_reads, tree.stream_read_forms,
            tree.stream_writes) == ({}, {}, {})
    assert resolved._spec_tree_ir_cache is None
    with pytest.raises(RuntimeError, match="one-shot"):
        raw.finalize()

    with pytest.raises(StreamReadRefusal):
        iter_tree(resolved)
    assert resolved._spec_tree_ir_cache is None


def test_one_layer_writes_one_value_for_a_stream():
    blocks = _BLOCKS + """\
  both:
    input_kinds: [activation]
    graph:
      a: { op: w, in: x }
      b: { op: w, in: a }
    outputs: [b]
"""
    resolved = _load("stc_twice", _spec("stc_twice", _rows(
        '{ type: both, rest: true }'), blocks=blocks))
    with pytest.raises(StreamReadRefusal, match="writes stream 's' 2 times"):
        iter_tree(resolved)


def test_a_looped_reader_selects_the_named_pass_execution():
    """Authored layer numbers stay stored-layer numbers; the table resolves
    them to the execution the declaration selects."""
    resolved = _load("stc_pass", _spec("stc_pass", _rows(
        '{ type: r, pass: 2, reads_from: { s: { pass: 1 } } }',
        '{ type: w, rest: true }'),
        loop="{ layers: [loop_first, loop_last], passes: 2, "
             "gate: { template: gate, "
             "checkpoint: { prefix: model.loop_gates } } }"))
    ir = iter_tree(resolved)
    assert {layer: source[1]
            for (_stack, layer, _name), source in ir.stream_reads.items()} == {
        5: 2, 6: 3,
    }


def test_edge_kind_disagreement_is_refused_before_the_table():
    """The schema owns the edge-kind contract, so a disagreement is a load
    error rather than a schedule ambiguity silently resolved later."""
    text = _spec("stc_kind", _rows(
        '{ type: w, layers: ["0"] }',
        '{ type: r, rest: true, reads_from: { s: "0" } }'))
    text = text.replace("stream_out_kinds: { s: activation }",
                        "stream_out_kinds: { s: mask }")
    with pytest.raises(SpecLoadError, match=(
            "stream 's' declares edge kind 'activation', but "
            "`stream_out_kinds` says 'mask'")):
        _load("stc_kind", text)


def test_a_cross_stack_cycle_is_refused_by_the_stack_order_owner():
    """The table publishes the stream edge; `Program.walk_stacks` combines
    it with named reads and refuses the cycle."""
    blocks = _BLOCKS + """\
  hw:
    input_kinds: [activation]
    stream_out: { t: n }
    stream_out_kinds: { t: activation }
    graph:
      n: { op: rmsnorm, in: x, dim: d_model, weight_axes: [{ replicated: true }] }
    outputs: [n]
  tr:
    input_kinds: [activation]
    reads: [t]
    read_kinds: { t: activation }
    graph:
      g: { op: mul, in: [x, t], dim: d_model }
    outputs: [g]
"""
    extra = """\
  - name: mtp
    group: true
    aux_kind: mtp
    inputs: [layers]
    repeat: "1"
    checkpoint: { prefix: mtp, index: local }
    streams: {hidden: { edge_kind: activation, carries: true }, t: { edge_kind: activation } }
    layers:
      - { name: blk, template: hw, inputs: [layers] }
"""
    resolved = _load("stc_cycle", _spec("stc_cycle", _rows(
        '{ type: w, layers: ["0"] }',
        '{ type: tr, layers: ["1"], reads_from: { t: { stack: mtp, layer: "0" } } }',
        '{ type: plain, rest: true }'), blocks=blocks, extra=extra))
    ir = iter_tree(resolved)
    assert len(ir.stream_reads) == 1

    with pytest.raises(SpecRefusal) as refused:
        _ = Program.of(resolved).walk_stacks
    assert refused.value.declaration == "reads_from"
    assert "backbone -> mtp -> backbone" in str(refused.value)
