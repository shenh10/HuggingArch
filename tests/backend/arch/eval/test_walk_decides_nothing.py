"""The walk decides nothing about the workload.

For one model, deployment, phase and precision the topology is fixed and the
workload only changes numbers. So a walk over the workload as symbols — the
batch, the prompt, the cached prefix, the output, the verify width — asks no
question of them: a value that differs between points is written as the
cases it is (`dim.where`, `Min`, `Max`, `floor`), a condition on the point
is recorded (`dim.require`), never chosen.

The algebra enforces it: a comparison of two laws in the workload's symbols
(`dim.equal`, `dim.is_zero`, a `Dim`'s truth) raises `dim.Undecided`. This
walks the cohort below with no point at all — the walk and every reader of
it (per-rank flops, shapes, cost, HBM traffic, cache) — so a decision
anywhere on that road fails here.

WHAT THIS GATE LETS THROUGH, AND ON WHOSE WORD. `backend/arch/eval/refusal.py`
owns the classification: a `LayoutRefusal` is "this layout does not deploy",
which a mesh may legitimately say about a model (`parallel_sweep` turns it
into an unavailable degree), and it is not a decision about the workload —
the graph, the layouts and the collectives are the same at every point
whatever it says. Every other exception is, in that file's words, "an engine
bug: it must stay loud" — and the defect this gate exists for arrives as
one: `Undecided` is a `TypeError`, as is SymPy's own refusal to boolean an
undecided relational. So the admissible outcome is read off the refusal
vocabulary, not off a list of cases known to fail.

AND ON WHOSE WORD IT IS AN ANSWER. The same vocabulary says one column more:
a refusal raised as one of its KINDS names whose it is — a `SpecRefusal` its
`declaration`, an `EngineGap` the `capability` that is missing, a
`DeploymentRefusal` the `knobs` — while the base raised bare "states no
owner, and is not claimed for any side". A gate cannot read an answer off a
refusal that is nobody's, so an ownerless one reddens here. One stood in the
corpus when this was written (DeepSeek-V4.1-Flash on `cp8` in prefill, from
`geometry.step_kv` at `attn.kv_live__dsv41_dspark_attention`), and it now
names its owner as an `EngineGap` (`capability="step_kv on a cut sequence axis"`,
registered as `docs/known_limitations.md` §1.4).

THE COHORT IS DERIVED. One case per spec under `backend/arch/models/` × mesh
× phase, paired with its snapshot by `tests.snapshots.pinned_spec_configs`
(the corpus's own answer: a snapshot's resolution names the spec files it
reads, `base:` chain included). A spec no snapshot reaches SKIPS with that
reason — it is IN the cohort and says why it did not walk, so admitting the
model (its snapshot, and the identity spec that resolves the snapshot to it)
turns it into a walk with nobody editing this file. It used to be
five model ids written here, out of 102 specs, under a class-level
`regression` mark, so the default run took none of them and the sweep took 5%
of the corpus (CLAUDE.md §1.4, §5.5).

THE FIRST CASE IS THE DISCRIMINATING ONE, and it is a fixture rather than a
corpus model because the corpus has no spec of the shape that reddens: a
window of a CONSTANT number of rows taken off an axis whose extent is the
step's law. Measured — no corpus case reddens on the defect with
`geometry.slice_axis`'s deleted interval check put back (377 of the 378 walk
clean; the 378th is the `EngineGap` refusal above), and the fixture reddens
with the message that reported the defect in the first place
(`cannot determine truth value of Relational: Max(1, Max(1, s_input) -
Min(s_prefix, Max(1, s_input))) < 6`). The fixture walks prefill only: in
decode the step is one row wide for a spec that declares no draft, so a
six-row window out of it is refused at the point with that point's number,
which is the right answer and a different proposition from this one.

What this gate still does not reach — the comparisons in `layout/` that no
corpus graph walks through, and the meshes that call no layout handler at all
— is written down beside the rule, in `docs/symbolic_evaluation.md` §3.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.eval.dim import maximum
from backend.arch.eval.refusal import LayoutRefusal
from backend.arch.eval.transforms import Deployment
from backend.arch.layout.parallel_config import ParallelConfig
from tests.backend.arch.eval.test_eval_symbolic_workload import _readers
from tests.snapshots import (STRUCTURAL_SNAPSHOT_IDS, own_walk,
                             pinned_spec_configs, shared_program, shared_walk,
                             spec_walks_at)

#: `cp8` first, and that is load-bearing: a rule that cuts nothing asks the
#: geometry handlers nothing (`Evaluator._place`), so the fixture's own shape
#: passes under `tp1` and is only seen under a mesh that cuts an axis of the
#: graph. The first case of the first mesh is the one the default run takes.
MESHES = {"cp8": {"cp": 8}, "tp1": {},
          "dp8ep8": {"dp_attention": 8, "ep_moe": 8}}

#: A spec of the shape the corpus lacks: a window of `s_dspark_block - 1 = 6`
#: rows taken off the sequence axis, whose extent in prefill is the step's
#: law. `s_dspark_block` is the registered draft-block symbol
#: (`backend/arch/dims.yaml`); the block is inline so the fixture needs no
#: component library beside it.
FIXTURE_SPEC = """\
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


@dataclass(frozen=True)
class Case:
    """One walk the gate takes: whose graph, on which mesh, in which phase.

    `snapshot` is the stem of the snapshot that pins a config for `spec`, or
    None when the corpus pins none — then the case skips with that reason.
    `spec` is None for the fixture, which is its own graph.
    """
    spec: Optional[str]
    snapshot: Optional[str]
    mesh: str
    phase: str

    @property
    def id(self) -> str:
        return f"{self.spec or 'window-fixture'}-{self.mesh}-{self.phase}"


def _cohort() -> Tuple[Case, ...]:
    """Every case, the discriminating one first.

    A snapshot walks once per mesh and phase however many specs of its
    `base:` chain it is the config for: the walk is the same walk, and this
    gate asks about the walk.
    """
    cases = [Case(None, None, mesh, "prefill") for mesh in MESHES]
    walked: set = set()
    for spec, snapshot in pinned_spec_configs():
        if snapshot is None:
            cases.append(Case(spec, None, next(iter(MESHES)), "prefill"))
            continue
        for mesh in MESHES:
            for phase in ("prefill", "decode"):
                if (snapshot, mesh, phase) in walked:
                    continue
                walked.add((snapshot, mesh, phase))
                cases.append(Case(spec, snapshot, mesh, phase))
    return tuple(cases)


COHORT = _cohort()


def _fixture_program(name: str):
    """`Program.of` the fixture spec, written to a tree of its own.

    The header is supplied empty rather than left to be fetched: a resolution
    reads it, and a name no hub holds would otherwise go to the network.
    """
    from backend.arch.eval.program import Program
    from backend.arch.loader import SpecLoader
    from backend.hf.header import SafetensorsHeader

    base = Path(tempfile.mkdtemp())
    for sub in ("components/library", "components/adapters",
                "components/drafts", "models"):
        (base / sub).mkdir(parents=True)
    (base / "models" / f"{name}.yaml").write_text(
        FIXTURE_SPEC.format(name=name), encoding="utf-8")
    resolved = SpecLoader(base_dir=str(base)).match(
        {"model_type": name, "torch_dtype": "bfloat16", "hidden_size": 8},
        model_id=name, header=SafetensorsHeader.from_tensors({}))
    if resolved is None:
        raise AssertionError(f"{name}: the fixture spec did not resolve")
    return Program.of(resolved)


def _symbolic_deployment(program, mesh, phase):
    deployment = Deployment(program).at(
        batch=1, input_tokens=4096, output_tokens=1024, s_prefix_cached=0,
        s_verify=1)
    if phase == "decode":
        deployment = deployment.during("decode")
    if mesh:
        deployment = replace(deployment,
                             config=ParallelConfig.from_dict(mesh))
    workload, _point = deployment.workload.symbolic()
    workload = replace(workload, logit_positions=(
        1 if phase == "prefill" else maximum(1, workload.s_verify)))
    return replace(deployment, workload=workload)


@pytest.mark.parametrize("case", COHORT, ids=[c.id for c in COHORT])
def test_no_decision_reads_a_workload_symbol(case):
    program = (_fixture_program(f"walkgate_{case.mesh}") if case.spec is None
               else shared_program(spec_walks_at(case.spec, case.snapshot)))
    deployment = _symbolic_deployment(program, MESHES[case.mesh], case.phase)
    try:
        _readers(own_walk(deployment, why=(
            "_readers opens Analysis.assumed(), which writes the assumption "
            "ledger back to the analysis when the scope closes")))
    except LayoutRefusal as refusal:
        # Not a decision about the workload: `eval/refusal.py` declares this
        # one "this layout does not deploy", which a mesh may say of a model.
        # Every other exception is, in that file's words, an engine bug.
        #
        # Which is answer enough is that file's word too, one column further
        # in: a refusal raised AS one of its kinds names whose it is — the
        # spec's `declaration`, the engine's missing `capability`, the
        # deployment's `knobs`, the length an `IndivisibleSequence` was given.
        # The base raised bare "states no owner, and is not claimed for any
        # side", so it is nobody's answer, and a gate cannot read an answer
        # off it. Asking for the class it was raised as, rather than listing
        # the kinds, is what keeps a kind added to that vocabulary from
        # needing a second edit here.
        if type(refusal) is LayoutRefusal:
            raise AssertionError(
                f"{case.id}: the walk refused the layout, and the refusal "
                f"names no owner — it was raised as `LayoutRefusal` itself, "
                f"which `backend/arch/eval/refusal.py` says 'states no owner, "
                f"and is not claimed for any side'. Raise it as the kind it "
                f"is (the engine's own gap, the spec's declaration, the "
                f"deployment's knobs) so it reads as somebody's: {refusal}"
            ) from refusal


class TestNoWalkTakesTheCountsAsNumbers(unittest.TestCase):
    """There is one walk: over the workload's counts as symbols. A
    deployment whose counts are numbers is that walk read at its point
    (`Deployment.analyze`), and the walk itself refuses numbers — there is
    no second, numeric walk to agree or disagree with it.

    The model is the corpus's own first representative
    (`tests.snapshots.STRUCTURAL_SNAPSHOT_IDS`, kept most-defect-sensitive
    first); what is under test is the deployment, not the graph."""

    MODEL = STRUCTURAL_SNAPSHOT_IDS[0]

    def test_a_walk_of_numeric_counts_is_refused(self):
        deployment = Deployment(shared_program(self.MODEL)).at(
            batch=2, input_tokens=64)
        with self.assertRaises(TypeError):
            deployment._walk(deployment.binding())

    def test_a_count_stated_as_a_sympy_number_is_refused(self):
        """A SymPy number is a number: it neither walks as one nor slips past
        the point as a law of the caller's own."""
        import sympy as sp
        program = shared_program(self.MODEL)
        for number in (sp.Integer(2), sp.Rational(4, 2), sp.Float(2.0)):
            with self.subTest(number=repr(number)):
                with self.assertRaises(ValueError):
                    shared_walk(Deployment(program).at(batch=number,
                                           input_tokens=64))
                deployment = Deployment(program).at(
                    batch=2, input_tokens=sp.Integer(64))
                workload, _point = Deployment(program).at(
                    batch=2, input_tokens=64).workload.symbolic()
                with self.assertRaises(TypeError):
                    replace(deployment, workload=replace(
                        workload, batch=number))._walk(deployment.binding())

    def test_a_numeric_deployment_is_the_symbolic_walk_at_its_point(self):
        deployment = Deployment(shared_program(self.MODEL)).at(
            batch=2, input_tokens=64)
        workload, point = deployment.workload.symbolic()
        walk = shared_walk(replace(deployment, workload=workload))
        self.assertEqual(walk.at(point).total(), shared_walk(deployment).total())


if __name__ == "__main__":
    unittest.main()
