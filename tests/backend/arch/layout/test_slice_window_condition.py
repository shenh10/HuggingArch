"""A slice of a constant window out of the sequence: the point says it fits.

A graph may take a fixed number of rows out of an axis whose extent is the
step's: a speculative drafter scoring the `block_size - 1` query positions
after its anchor, or the crop a whole-stream join synthesises for a reader
that drops a leading row (`eval/program.py`'s `{reader}_{stream}_crop{j}`,
which declares a `start` and no width). Whether that interval lies inside
the axis is a condition on the workload, not a question the walk may
decide: one walk answers every prompt length, and a prompt of 4 and a
prompt of 4096 disagree about a window of 6.

What raised it was an Hy4 drafter spec in flight, under repair — no spec in
the tree takes a constant window out of the sequence (`grep "op: slice"` of
the models declares `start` on feature axes only), which is why the gate
that walks the library symbolically has never seen this shape. The toy spec
below is that shape, in the default set.

So the walk writes the window's extent (6 rows, whatever the prompt) and
records the condition (`dim.require`), which is stated once at the SLICE door
of the transfer table and replayed at the point (`Analysis.admit`): a prompt
long enough is read, a shorter one is refused with the interval in that
point's numbers, and named with the node that stated the condition — by the
time a point breaks it, the walk that wrote it is over.
"""
from __future__ import annotations

import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Optional

import pytest
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.refusal import refusal_node

#: `s_dspark_block` is a declared whole count (`arch/dims.yaml`) — DSv4.1's
#: draft-block length, borrowed here because it is a declared count of
#: exactly this kind. The window is the block's queries after its anchor, so
#: the slice's width is a number and the axis it comes out of is the step's.
SPEC = """\
match: {{ model_type: [{name}], model_id: [{name}] }}
dims:
  d_model: config.hidden_size
  n_layers: "1"
  s_dspark_block: "7"
blocks:
  blk:
    input_kinds: [activation]
    graph:
      w: {{ op: slice, in: x, axis: 1,
            dims: {{ out: "s_dspark_block - 1", start: "0" }} }}
      n: {{ op: rmsnorm, in: w, dim: d_model,
            weight_axes: [{{ replicated: true }}] }}
    outputs: [n]
model_inputs:
  input_ids: {{ kind: tokens }}
model:
  - {{ name: embed, op: embedding, inputs: [input_ids],
      boundary_role: input_embedding,
      dims: {{ n_vocab: d_model, d_model: d_model }},
      weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
  - {{ name: layers, repeat: n_layers, template: blk, inputs: [embed],
      streams: {{hidden: {{ edge_kind: activation, carries: true }} }} }}
  - {{ name: head, op: linear, boundary_role: output_head,
      dims: {{ in: d_model, out: d_model }}, inputs: [layers],
      weight_axes: [{{ replicated: true }}, {{ replicated: true }}] }}
"""

D_MODEL = 8
#: The window: `s_dspark_block - 1` rows.
WINDOW = 6


def _walk(name: str, *, input_tokens: int = 4096, symbolic: bool = True,
          spec: str = SPEC, mesh: Optional[dict] = None):
    """The walk of the toy model, and the point it reads back.

    Symbolic by default — the walk over every prompt length, read back at
    `input_tokens` — and numeric when `symbolic` is false, which is the
    domain where the owner decides the condition on the spot instead of
    recording it.

    A mesh, because a trivial rule places nothing (`Evaluator._place`) and
    the question here is the layout handler's.
    """
    from backend.arch.eval.program import Program
    from backend.arch.eval.transforms import Deployment
    from backend.arch.layout.parallel_config import ParallelConfig
    from backend.arch.loader import SpecLoader

    base = Path(tempfile.mkdtemp())
    for sub in ("components/library", "components/adapters",
                "components/drafts", "models"):
        (base / sub).mkdir(parents=True)
    (base / "models" / f"{name}.yaml").write_text(spec.format(name=name))
    resolved = SpecLoader(base_dir=str(base)).match(
        {"model_type": name, "torch_dtype": "bfloat16",
         "hidden_size": D_MODEL}, model_id=name)
    deployment = replace(
        Deployment(Program.of(resolved)).at(
            batch=1, input_tokens=input_tokens, output_tokens=0,
            s_prefix_cached=0, s_verify=1),
        config=ParallelConfig.from_dict(mesh or {"tp_dense_ffn": 2}))
    if not symbolic:
        return deployment.analyze(), {}
    workload, point = deployment.workload.symbolic()
    return replace(deployment, workload=workload).analyze(), point


def _slice_node(analysis):
    """The graph's one slice node."""
    return next(n for n in analysis.program.walked_nodes() if n.op == "slice")


def _window(analysis):
    """The slice node's shape: what it was handed, and what it hands on."""
    return analysis.shapes.values[_slice_node(analysis).uid]


def test_the_window_is_its_own_width_whatever_the_prompt():
    analysis, _point = _walk("slicewindow_width")
    shape = _window(analysis)
    # The axis arrives as the step's law and leaves as the window: a slice of
    # a constant width is that width, not a case of the prompt.
    assert "s_input" in str(shape.ins[0][1])
    assert int(shape.out[1]) == WINDOW


def test_whether_the_window_fits_is_the_points_to_answer():
    from backend.arch.eval.dim import value_of

    analysis, point = _walk("slicewindow_condition")
    arriving = value_of(_window(analysis).ins[0][1])
    # Not rebuilt here: the condition is the one the arriving axis makes it.
    assert [a.condition for a in analysis.assumptions] == \
        [sp.Le(WINDOW, arriving)]

    analysis.admit(point)                    # 4096 rows hold a 6-row window
    with pytest.raises(ValueError, match=r"bad interval \[0, 6\) of 4") as bad:
        analysis.admit({**point, "s_input": 4})
    # The refusal names the node whose handling stated the condition, which
    # no scope at `admit` time still is: without it a 78-layer graph reports
    # an interval and no slice.
    assert refusal_node(bad.value) == _slice_node(analysis).display_path


def test_every_condition_the_walk_records_names_where_it_was_stated():
    """A site is the walk's to name, and not only inside the per-node loop.

    The sequence cut states that the rows divide its world where the rows
    arrive — before any node is handled — and every node the cut reaches
    states the same condition again. One condition is held once and the
    first statement keeps the site (`Assumption.site`), so an arrival that
    does not name itself cannot be repaired by any node downstream: the
    refusal a short, odd prompt gets is the only one of its kind a request
    sees, and it would name nobody.
    """
    analysis, point = _walk("slicewindow_sites", mesh={"cp": 2})
    stated = {a.site for a in analysis.assumptions}
    # The cut's condition and the window's: two statements, two sites, and
    # the one stated outside the per-node loop is the input that arrives.
    assert "input_ids" in stated
    assert len(stated) > 1 and None not in stated

    analysis.admit(point)                      # 4096 rows: even, and long
    with pytest.raises(ValueError, match="does not divide") as odd:
        analysis.admit({**point, "s_input": 4095})
    assert refusal_node(odd.value) == "input_ids"


def test_a_deployment_at_a_short_prompt_is_refused_with_its_node():
    """The route a request takes, which is the one that has to refuse.

    A deployment asked at counts is this same walk read at that point
    (`transforms.Deployment.analyze` → `Analysis.at`), so even here the
    refusal is the condition's, replayed — there is no second, numeric walk
    that would refuse on the spot. Which is the whole reason the node has to
    travel with the condition: every refusal of this kind a request sees
    comes from here, long after the node was handled.
    """
    with pytest.raises(ValueError, match=r"bad interval \[0, 6\) of 4") as bad:
        _walk("slicewindow_numeric", input_tokens=4, symbolic=False)
    assert refusal_node(bad.value) is not None


#: The sibling shape: the window comes out of an axis the graph CONCATENATED
#: (a sum of segments, `layout.Segmented`), and declares no offset, so the
#: handler has to find which run of segments comes to the width. Here the
#: runs are the step's law and a constant, and no comparison of the two is
#: the walk's to make.
SEGMENTED_SPEC = SPEC.replace(
    """      w: {{ op: slice, in: x, axis: 1,
            dims: {{ out: "s_dspark_block - 1", start: "0" }} }}
      n: {{ op: rmsnorm, in: w, dim: d_model,""",
    """      pad: {{ op: slice, in: x, axis: 1,
            dims: {{ out: "s_dspark_block - 1", start: "0" }} }}
      join: {{ op: concat, in: [pad, x], axis: 1,
            dims: {{ in_a: "s_dspark_block - 1", in_b: s_query,
                    out: "s_query + s_dspark_block - 1" }} }}
      w: {{ op: slice, in: join, axis: 1,
            dims: {{ out: "s_dspark_block - 1" }} }}
      n: {{ op: rmsnorm, in: w, dim: d_model,""")


def test_which_run_of_segments_the_window_comes_out_of_is_asked_of_the_laws():
    """The run is found by the identity of the laws, not by ordering them.

    `[6, s_query]` holds exactly one run of 6 rows — the leading segment —
    and saying so takes no comparison of 6 with the step's law, which is a
    question the walk cannot answer and must not pretend to: the run whose
    extents come to the width at some points only is no run of it.
    """
    analysis, point = _walk("slicewindow_segmented", spec=SEGMENTED_SPEC)
    window = next(n for n in analysis.program.walked_nodes()
                  if n.name.endswith("w"))
    shape = analysis.shapes.values[window.uid]
    assert int(shape.out[1]) == WINDOW
    analysis.admit(point)
