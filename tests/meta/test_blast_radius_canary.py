"""Phase 3 blast-radius acceptance canaries.

For each evolution surface these canaries create a full Git worktree at
``HEAD``, apply a small realistic change to the real declaration owner, add a
focused test that drives production architecture paths, run that test with
JUnit accounting, and ask Git which files changed.

A matching baseline is an acceptance result for the green canaries, not
merely a measurement.  Every focused test must collect and pass at least one
test, skip none, and fail none.  A declaration must reach the required
downstream layer, and the only permitted changed files are the declaration
owner and its focused test.  A forbidden sync point therefore fails
acceptance instead of merely being recorded.

The separate ``known_sync_debt`` section is the honest form of a red canary:
the focused production path is green only because a declared sync point was
edited.  Those reports are accepted as measured debt, never as Phase 3
acceptance, and each one names the exact production file that made the
declaration-only claim false.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional

import pytest


REPO = Path(__file__).resolve().parents[2]
BASELINE_PATH = REPO / "tests" / "meta" / "blast_radius_canary_baseline.json"
GENERATOR_PATH = (
    REPO / "scripts" / "generate_blast_radius_canary_baseline.py"
)


# These are tripwire paths, not a pass/fail quality claim.  A canary that has
# to edit one of them records that fact in its baseline report.
SYNC_POINTS = (
    "backend/arch/ops.py",
    "backend/arch/ops_registry.py",
    "backend/arch/ops_base.py",
    "backend/arch/op_names.py",
    "backend/arch/schema/graph.py",
    "backend/arch/schema/spec.py",
    "backend/arch/schema/custom_ops.py",
    "backend/arch/spec_parsing.py",
    "backend/arch/spec_tree/build.py",
    "backend/rendering/projection.py",
    "backend/arch/eval/evaluator.py",
    "backend/arch/layout/propagation.py",
    "backend/arch/layout/axis_use.py",
    "backend/inference/op_signatures_catalog.py",
    "backend/arch/eval/fusion.py",
    "backend/spec_worker/_prompts/templates/schema.md",
    "web/src/wire.ts",
    "web/src/pages/BlockDag.tsx",
)


PRIMITIVE_OWNER = "backend/arch/ops_declarations.py"
PRIMITIVE_TEST = "tests/backend/arch/test_primitive_blast_radius.py"
HARD_PRIMITIVE_OWNER = "backend/arch/ops_declarations.py"
HARD_PRIMITIVE_TEST = "tests/backend/arch/test_hard_primitive_blast_radius.py"
COMPONENT_OWNER = "backend/arch/components/library/debug_tap_component.yaml"
COMPONENT_TEST = "tests/backend/arch/test_component_blast_radius.py"
SECONDARY_PORT_OWNER = "backend/arch/components/library/hc_pre.yaml"
SECONDARY_PORT_TEST = "tests/backend/arch/test_secondary_port_blast_radius.py"
EDGE_KIND_OWNER = "backend/arch/op_contract.py"
EDGE_KIND_TEST = "tests/backend/arch/test_edge_kind_blast_radius.py"
STATE_KIND_OWNER = "backend/arch/cache_families.yaml"
STATE_KIND_TEST = "tests/backend/arch/test_state_kind_blast_radius.py"
NEGATIVE_OWNER = "backend/arch/ops_declarations.py"
NEGATIVE_TEST = "tests/backend/arch/test_negative_blast_radius.py"
INFERENCE_SIGNATURE_OWNER = "backend/arch/ops_declarations.py"
INFERENCE_SIGNATURE_SYNC_OWNER = (
    "backend/inference/op_signatures_catalog.py")
INFERENCE_SIGNATURE_TEST = (
    "tests/backend/arch/test_inference_signature_blast_radius.py")


ARCHITECTURE_PATH_REQUIREMENTS = {
    # Every canary has to leave the declaration layer, not merely mutate it.
    "_all": (
        "component_parser", "spec_parser", "model_spine", "ir_build",
        "evaluation", "rendering", "layout", "docs_prompt", "frontend_wire",
        "inference_signature",
    ),
    "secondary_port": ("model_spine", "ir_build", "evaluation", "rendering"),
}

# Paths a canary must reach *all* of, not merely one of.  Edge-kind reads the
# real frontend wire; hard primitives must drive a parallel layout walk; and
# a state kind must reach both layout storage and the generated docs prompt.
# An any-of requirement here would let a docs-only state canary pass while
# layout stayed unexercised.
ARCHITECTURE_PATH_REQUIRED_ALL = {
    "edge_kind": ("rendering", "frontend_wire"),
    "hard_primitive": ("evaluation", "layout", "rendering"),
    "inference_signature": ("evaluation", "layout", "inference_signature"),
    "state_kind": ("layout", "docs_prompt"),
}


def _write(root: Path, relative: str, text: str) -> None:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _patch_primitive(root: Path) -> None:
    """Add a realistic zero-copy debug-tap primitive."""
    owner = root / PRIMITIVE_OWNER
    text = owner.read_text(encoding="utf-8")
    marker = '\n\nregister_op(OpSpec("identity",'
    assert marker in text, "the identity primitive declaration moved"
    declaration = textwrap.dedent(
        """

        # A zero-copy debug tap: the same view contract as identity, named
        # for instrumentation paths that must not be optimized into the
        # surrounding compute expression.
        register_op(OpSpec("debug_tap",
            couples_on=(),
            flops_fn=_zero,
            params_fn=_zero,
            shape_in=("B", "s_ctx", "in"),
            shape_out=("B", "s_ctx", "in"),
            shape_kind="preserve",
            preserving_sources=(0,),
            preserves_input_kind=True,
            description="View-op: expose a tensor at a debug boundary "
                        "without copying it or changing its kind.",
            is_view_op=True,
        ))
        """
    )
    text = text.replace(marker, declaration + marker, 1)
    owner.write_text(text, encoding="utf-8")

    _write(
        root,
        PRIMITIVE_TEST,
        textwrap.dedent(
            """\
            from __future__ import annotations

            import sys
            import tempfile
            from pathlib import Path

            PROJECT_ROOT = Path(__file__).resolve().parents[3]
            sys.path.insert(0, str(PROJECT_ROOT))

            from backend.arch.eval.program import Program
            from backend.arch.eval.transforms import Deployment
            from backend.arch.loader import SpecLoader
            from backend.rendering import build_block_graph_data


            MODEL = '''\\
            match:
              model_type: [primitive_blast_radius]
              model_id: [primitive/blast-radius]
            dims:
              d_model: config.hidden_size
              n_layers: config.num_hidden_layers
            blocks:
              probe:
                input_kinds: [activation]
                graph:
                  tap: { op: debug_tap, in: x }
                outputs: [tap]
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, boundary_role: input_embedding,
                  inputs: [input_ids], dims: { n_vocab: d_model, d_model: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }] }
              - { name: layers, repeat: n_layers, template: probe, inputs: [embed],
                  streams: { hidden: { edge_kind: activation, carries: true } } }
              - { name: head, op: linear, boundary_role: output_head,
                  dims: { in: d_model, out: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }],
                  inputs: [layers] }
            '''


            def _resolved():
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "primitive_blast_radius.yaml"
                    path.write_text(MODEL, encoding="utf-8")
                    loader = SpecLoader(overlay_model_dirs=[str(directory)])
                    return loader.resolve(
                        loader.get("primitive_blast_radius"),
                        {
                            "model_type": "primitive_blast_radius",
                            "hidden_size": 8,
                            "num_hidden_layers": 2,
                            "vocab_size": 16,
                            "torch_dtype": "bfloat16",
                        },
                    )


            def test_debug_tap_reaches_ir_evaluation_and_rendering():
                resolved = _resolved()
                program = Program.of(resolved)
                tap = next(node for node in program.nodes()
                           if node.op == "debug_tap")
                assert tap.declaration.preserving_sources == (0,)

                analysis = Deployment(program).at(
                    batch=1, input_tokens=4).analyze()
                assert int(analysis.cost.values[tap.uid].flops) == 0

                graph, unmatched = build_block_graph_data(
                    resolved, batch_size=1, seq_len=4)
                assert not unmatched
                rendered = [node for node in graph["probe"]["nodes"]
                            if node["op"] == "debug_tap"]
                assert [node["tensor_out"] for node in rendered] == ["[1,4,8]"]
            """
        ),
    )


def _patch_hard_primitive(root: Path) -> None:
    """Add a contraction primitive that must survive a real parallel walk."""
    owner = root / HARD_PRIMITIVE_OWNER
    text = owner.read_text(encoding="utf-8")
    marker = '\n\nregister_op(OpSpec("identity",'
    assert marker in text, "the identity primitive declaration moved"
    declaration = textwrap.dedent(
        """

        # A hard primitive probe: a real contraction with a cost law and a
        # declared layout family, rather than another zero-cost view.
        register_op(OpSpec("debug_contract",
            layout_family="linear",
            couples_on=("in",),
            flops_fn=lambda d: 2 * d["B"] * d["s_ctx"] * d["in"] * d["out"],
            params_fn=lambda d: d["in"] * d["out"],
            shape_in=("B", "s_ctx", "in"),
            shape_out=("B", "s_ctx", "out"),
            shape_kind="axis_replace", out_key="out", axis_locked=-1,
            weight_shape=("out", "in"),
            tensors=(TensorDecl(".weight", ("out", "in")),),
            required_dims=("in", "out"),
            description="A real contraction used by the hard layout canary.",
        ))
        """
    )
    text = text.replace(marker, declaration + marker, 1)
    owner.write_text(text, encoding="utf-8")

    _write(
        root,
        HARD_PRIMITIVE_TEST,
        textwrap.dedent(
            """\
            from __future__ import annotations

            import sys
            import tempfile
            from pathlib import Path

            PROJECT_ROOT = Path(__file__).resolve().parents[3]
            sys.path.insert(0, str(PROJECT_ROOT))

            from backend.arch.eval.program import Program
            from backend.arch.eval.transforms import Deployment
            from backend.arch.layout.layout import axis_fully_replicated
            from backend.arch.loader import SpecLoader
            from backend.rendering import build_block_graph_data


            MODEL = '''\\
            match:
              model_type: [hard_primitive_blast_radius]
              model_id: [hard-primitive/blast-radius]
            dims:
              d_model: config.hidden_size
              d_ffn: config.intermediate_size
              n_layers: config.num_hidden_layers
              n_vocab: config.vocab_size
            blocks:
              probe:
                input_kinds: [activation]
                graph:
                  contract:
                    op: debug_contract
                    in: x
                    dims: { in: d_model, out: d_ffn }
                    weight_axes:
                      - { world: dense_ffn, parts: d_ffn, fit: exact }
                      - { replicated: true }
                  restore:
                    op: linear
                    in: contract
                    dims: { in: d_ffn, out: d_model }
                    weight_axes: [{ replicated: true }, { replicated: true }]
                outputs: [restore]
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, boundary_role: input_embedding,
                  inputs: [input_ids],
                  dims: { n_vocab: n_vocab, d_model: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }] }
              - { name: layers, repeat: n_layers, template: probe,
                  inputs: [embed],
                  streams: { hidden: { edge_kind: activation, carries: true } } }
              - { name: head, op: linear, boundary_role: output_head,
                  dims: { in: d_model, out: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }],
                  inputs: [layers] }
            '''


            def _resolved():
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "hard_primitive_blast_radius.yaml"
                    path.write_text(MODEL, encoding="utf-8")
                    loader = SpecLoader(overlay_model_dirs=[str(directory)])
                    return loader.resolve(
                        loader.get("hard_primitive_blast_radius"),
                        {
                            "model_type": "hard_primitive_blast_radius",
                            "hidden_size": 8,
                            "intermediate_size": 16,
                            "num_hidden_layers": 2,
                            "vocab_size": 16,
                            "torch_dtype": "bfloat16",
                        },
                    )


            def test_debug_contract_reaches_layout_and_rendering():
                # The declaration must also satisfy the repository's other
                # contracts: an op-name table coverage gap is a red canary,
                # not a private focused-test green.
                from backend.arch.op_names import verify_all
                assert verify_all() == {}

                resolved = _resolved()
                program = Program.of(resolved)
                contract = next(node for node in program.nodes()
                                if node.op == "debug_contract")
                assert contract.declaration.layout_family == "linear"
                assert contract.declaration.couples_on == ("in",)

                analysis = Deployment(program).on(tp=2).at(
                    batch=1, input_tokens=4).analyze()
                assert not analysis.rule.is_trivial
                assert int(analysis.cost.values[contract.uid].flops) == 1024

                placement = analysis.rule.weights[contract.uid]
                assert not axis_fully_replicated(placement.slots["out"])
                assert axis_fully_replicated(placement.slots["in"])
                shapes = analysis.rule.rank_shapes(analysis)
                assert shapes[contract.uid].out[-1] == 8
                assert shapes[contract.uid].ins[0][-1] == 8

                graph, unmatched = build_block_graph_data(
                    resolved, batch_size=1, seq_len=4)
                assert not unmatched
                rendered = [node for node in graph["probe"]["nodes"]
                            if node["op"] == "debug_contract"]
                assert [node["tensor_out"] for node in rendered] == ["[1,4,16]"]
                assert rendered[0]["flops"] == 1024
            """
        ),
    )


def _write_inference_signature_catalog(root: Path) -> None:
    """The catalog half of the inference-signature canary patch."""
    catalog = root / INFERENCE_SIGNATURE_SYNC_OWNER
    catalog_text = catalog.read_text(encoding="utf-8")
    catalog_marker = "\n\nregister_signature(OpSignature(\n    name=\"gqa_attention\","
    assert catalog_marker in catalog_text, "the first signature declaration moved"
    signature = textwrap.dedent(
        """

        register_signature(OpSignature(
            name="debug_serving",
            binds_ops=("debug_serving",),
            inputs=(
                TensorLayout("x", ("B", "s_query", "d_reduce")),
            ),
            structural_axes=("d_out",),
            output_axes=("d_out",),
            engine_inputs=(
                ("x", TensorLayout("x", ("B", "s_query", "d_reduce"))),
            ),
            primitive_ports=("x",),
            dtype_slots=("activation",),
            doc=(
                "A debug contraction whose engine shape is zipped into the "
                "physical serving cell {B, s_query, d_reduce, d_out}."
            ),
        ))
        """
    )
    catalog_text = catalog_text.replace(
        catalog_marker, signature + catalog_marker, 1)
    catalog.write_text(catalog_text, encoding="utf-8")



def _patch_inference_signature(
        root: Path, *, declaration_only: bool = False) -> None:
    """Add a serving primitive and the signature its projection needs.

    The arch declaration alone cannot reach the inference signature table:
    ``op_signature`` maps an unbound op to its own name, and the serving
    projection then has no ``OpSignature`` to zip engine shapes into a
    physical key.  This patch therefore edits the catalog as well, which is
    exactly the sync point the known-debt canary must report.

    ``declaration_only`` skips the catalog edit: the debt report measures
    that the focused test then fails, so the day declaration-only evolution
    works the probe turns green and this canary is owed promotion.
    """
    owner = root / INFERENCE_SIGNATURE_OWNER
    text = owner.read_text(encoding="utf-8")
    marker = '\n\nregister_op(OpSpec("identity",'
    assert marker in text, "the identity primitive declaration moved"
    declaration = textwrap.dedent(
        """

        # A serving-side hard primitive: the arch declaration owns the graph
        # walk, while the inference catalog must own the physical kernel
        # identity.  The split is the blast radius this canary measures.
        register_op(OpSpec("debug_serving",
            layout_family="linear",
            couples_on=("in",),
            flops_fn=lambda d: 2 * d["B"] * d["s_ctx"] * d["in"] * d["out"],
            params_fn=lambda d: d["in"] * d["out"],
            shape_in=("B", "s_ctx", "in"),
            shape_out=("B", "s_ctx", "out"),
            shape_kind="axis_replace", out_key="out", axis_locked=-1,
            weight_shape=("out", "in"),
            tensors=(TensorDecl(".weight", ("out", "in")),),
            required_dims=("in", "out"),
            description="A contraction used by the inference-signature canary.",
        ))
        """
    )
    text = text.replace(marker, declaration + marker, 1)
    owner.write_text(text, encoding="utf-8")

    if declaration_only:
        # The focused test below still runs; only the sync point's edit is
        # withheld, so its failing assertions are the necessity fact.
        pass
    else:
        _write_inference_signature_catalog(root)
    _write(
        root,
        INFERENCE_SIGNATURE_TEST,
        textwrap.dedent(
            """\
            from __future__ import annotations

            import json
            import sys
            import tempfile
            from pathlib import Path

            PROJECT_ROOT = Path(__file__).resolve().parents[3]
            sys.path.insert(0, str(PROJECT_ROOT))

            from backend.arch.eval.program import Program
            from backend.arch.eval.transforms import Deployment
            from backend.arch.loader import SpecLoader
            from backend.inference.benchmark_identity import (
                identity_shape_from_shape_in, resolve_op)
            from backend.inference.op_signatures import (
                get_signature, op_bindings, op_signature)


            MODEL = '''\\
            match:
              model_type: [inference_signature_blast_radius]
              model_id: [inference-signature/blast-radius]
            dims:
              d_model: config.hidden_size
              d_reduce: config.hidden_size
              d_ffn: config.intermediate_size
              n_layers: config.num_hidden_layers
              n_vocab: config.vocab_size
            blocks:
              probe:
                input_kinds: [activation]
                graph:
                  contract:
                    op: debug_serving
                    in: x
                    dims: { in: d_reduce, out: d_ffn }
                    weight_axes:
                      - { world: dense_ffn, parts: d_ffn, fit: exact }
                      - { replicated: true }
                  restore:
                    op: linear
                    in: contract
                    dims: { in: d_ffn, out: d_model }
                    weight_axes: [{ replicated: true }, { replicated: true }]
                outputs: [restore]
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, boundary_role: input_embedding,
                  inputs: [input_ids],
                  dims: { n_vocab: n_vocab, d_model: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }] }
              - { name: layers, repeat: n_layers, template: probe,
                  inputs: [embed],
                  streams: { hidden: { edge_kind: activation, carries: true } } }
              - { name: head, op: linear, boundary_role: output_head,
                  dims: { in: d_model, out: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }],
                  inputs: [layers] }
            '''


            def _resolved():
                with tempfile.TemporaryDirectory() as directory:
                    path = (Path(directory)
                            / "inference_signature_blast_radius.yaml")
                    path.write_text(MODEL, encoding="utf-8")
                    loader = SpecLoader(overlay_model_dirs=[str(directory)])
                    return loader.resolve(
                        loader.get("inference_signature_blast_radius"),
                        {
                            "model_type": "inference_signature_blast_radius",
                            "hidden_size": 8,
                            "intermediate_size": 16,
                            "num_hidden_layers": 2,
                            "vocab_size": 16,
                            "torch_dtype": "bfloat16",
                        },
                    )


            def test_debug_serving_reaches_the_inference_projection():
                # A canary may not be privately green: the new primitive must
                # still satisfy the repository's other op-name contracts.
                from backend.arch.op_names import verify_all
                assert verify_all() == {}

                assert op_bindings()["debug_serving"] == "debug_serving"
                assert op_signature("debug_serving") == "debug_serving"
                signature = get_signature("debug_serving")
                assert signature is not None
                assert signature.primitive_ports == ("x",)
                assert set(signature.cell_dims) == {
                    "B", "s_query", "d_reduce", "d_out"}
                assert resolve_op("debug_serving") == "debug_serving"

                resolved = _resolved()
                program = Program.of(resolved)
                contract = next(node for node in program.nodes()
                                if node.op == "debug_serving")
                assert contract.declaration.layout_family == "linear"

                analysis = Deployment(program).on(tp=2).at(
                    batch=1, input_tokens=4).analyze()
                assert int(analysis.cost.values[contract.uid].flops) == 1024
                assert not analysis.rule.is_trivial

                # The projection consumes the walk's own answers: the
                # operand and output shapes come from the evaluated program,
                # not from literals beside the assertion, and the placement
                # the layout walk produced is the one the serving cell for
                # this rank describes.
                from backend.arch.layout.layout import axis_fully_replicated
                rank = analysis.rule.rank_shapes(analysis)[contract.uid]
                in_shape = list(rank.ins[0])
                out_shape = list(rank.out)
                assert in_shape == [1, 4, 8]
                assert out_shape == [1, 4, 8]
                placement = analysis.rule.weights[contract.uid]
                assert not axis_fully_replicated(placement.slots["out"])
                assert axis_fully_replicated(placement.slots["in"])

                # `identity_shape_from_shape_in()` describes the launch
                # geometry for this rank, so the output must be the local
                # shape produced by the TP walk, not the global extent.
                identity = identity_shape_from_shape_in(
                    "debug_serving",
                    in_shape,
                    shape_out=out_shape,
                    operand_ports=[["x"]],
                )
                cell = json.loads(identity)
                assert cell == {
                    "B": 1, "s_query": 4, "d_reduce": 8, "d_out": 8}
            """
        ),
    )


def _patch_component(root: Path) -> None:
    """Add a real library component, not a fixture-only stub."""
    _write(
        root,
        COMPONENT_OWNER,
        textwrap.dedent(
            """\
            # A component-level debug boundary. The main output stays a value
            # tensor; callers can place this component without changing the
            # tensor's shape or edge kind.
            description: "Pass a tensor through a named component boundary for instrumentation."
            inputs: [x]

            graph:
              tap: { op: identity, in: x }
              out: { op: identity, in: tap }

            outputs: [out]
            """
        ),
    )

    _write(
        root,
        COMPONENT_TEST,
        textwrap.dedent(
            """\
            from __future__ import annotations

            import sys
            import tempfile
            from pathlib import Path

            PROJECT_ROOT = Path(__file__).resolve().parents[3]
            sys.path.insert(0, str(PROJECT_ROOT))

            from backend.arch.eval.program import Program
            from backend.arch.eval.transforms import Deployment
            from backend.arch.loader import SpecLoader
            from backend.rendering import build_block_graph_data


            MODEL = '''\\
            match:
              model_type: [component_blast_radius]
              model_id: [component/blast-radius]
            dims:
              d_model: config.hidden_size
              n_layers: config.num_hidden_layers
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, boundary_role: input_embedding,
                  inputs: [input_ids], dims: { n_vocab: d_model, d_model: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }] }
              - { name: layers, repeat: n_layers, template: debug_tap_component,
                  inputs: [embed],
                  streams: { hidden: { edge_kind: activation, carries: true } } }
              - { name: head, op: linear, boundary_role: output_head,
                  dims: { in: d_model, out: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }],
                  inputs: [layers] }
            '''


            def _resolved():
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "component_blast_radius.yaml"
                    path.write_text(MODEL, encoding="utf-8")
                    loader = SpecLoader(overlay_model_dirs=[str(directory)])
                    return loader.resolve(
                        loader.get("component_blast_radius"),
                        {
                            "model_type": "component_blast_radius",
                            "hidden_size": 8,
                            "num_hidden_layers": 2,
                            "vocab_size": 16,
                            "torch_dtype": "bfloat16",
                        },
                    )


            def test_debug_tap_component_reaches_ir_evaluation_and_rendering():
                resolved = _resolved()
                program = Program.of(resolved)
                ops = [node.op for node in program.nodes()]
                assert ops.count("identity") == 2

                analysis = Deployment(program).at(
                    batch=1, input_tokens=4).analyze()
                assert all(
                    int(analysis.cost.values[node.uid].flops) == 0
                    for node in program.nodes() if node.op == "identity"
                )

                graph, unmatched = build_block_graph_data(
                    resolved, batch_size=1, seq_len=4)
                assert not unmatched
                rendered = [node for node in graph["debug_tap_component"]["nodes"]
                            if node["op"] == "identity"]
                assert len(rendered) == 2
            """
        ),
    )


def _patch_secondary_port(root: Path) -> None:
    """Expose hc_pre's existing ``pre`` split as a named secondary port."""
    owner = root / SECONDARY_PORT_OWNER
    text = owner.read_text(encoding="utf-8")
    old_outputs = (
        "secondary_outputs:\n"
        "  post: split.post\n"
        "  comb: split.comb\n"
    )
    old_kinds = (
        "secondary_output_kinds:\n"
        "  post: activation\n"
        "  comb: activation\n"
    )
    assert old_outputs in text, (
        "hc_pre.yaml no longer has the secondary-output block this canary patches"
    )
    assert old_kinds in text, (
        "hc_pre.yaml no longer has the secondary-kind block this canary patches"
    )
    text = text.replace(
        old_outputs,
        "secondary_outputs:\n"
        "  pre: split\n"
        "  post: split.post\n"
        "  comb: split.comb\n",
        1,
    )
    text = text.replace(
        old_kinds,
        "secondary_output_kinds:\n"
        "  pre: activation\n"
        "  post: activation\n"
        "  comb: activation\n",
        1,
    )
    owner.write_text(text, encoding="utf-8")

    _write(
        root,
        SECONDARY_PORT_TEST,
        textwrap.dedent(
            """\
            from __future__ import annotations

            import sys
            import tempfile
            from pathlib import Path

            PROJECT_ROOT = Path(__file__).resolve().parents[3]
            sys.path.insert(0, str(PROJECT_ROOT))

            from backend.arch.eval.program import Program
            from backend.arch.eval.transforms import Deployment
            from backend.arch.loader import SpecLoader
            from backend.rendering import build_block_graph_data


            MODEL = '''\\
            match:
              model_type: [secondary_port_blast_radius]
              model_id: [secondary-port/blast-radius]
            dims:
              d_model: config.hidden_size
              n_layers: config.num_hidden_layers
              n_hidden_copies: 2
              d_hc_mix: "4 * n_hidden_copies"
            blocks:
              probe:
                inputs: [x, fn, scale, base]
                input_kinds: [activation, activation, activation, activation]
                graph:
                  hc: { op: hc_pre, in: [x, fn, scale, base] }
                  pre: { op: identity, in: hc.pre }
                outputs: [pre]
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, boundary_role: input_embedding,
                  inputs: [input_ids], dims: { n_vocab: d_model, d_model: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }] }
              - { name: x_hc, op: view_split, in: embed, axis: -1,
                  dims: { n_heads: n_hidden_copies, d_head: d_model } }
              - { name: fn, op: parameter_tensor, role: hyper_connection,
                  shape: [d_hc_mix, "n_hidden_copies * d_model"],
                  weight_axes: [{ replicated: true }, { replicated: true }] }
              - { name: scale, op: parameter_vector, role: hyper_connection,
                  dim: "3", weight_axes: [{ replicated: true }] }
              - { name: base, op: parameter_vector, role: hyper_connection,
                  dim: d_hc_mix, weight_axes: [{ replicated: true }] }
              - { name: layers, repeat: n_layers, template: probe,
                  inputs: [x_hc, fn, scale, base],
                  streams: { hidden: { edge_kind: activation, carries: true } } }
              - { name: head, op: linear, boundary_role: output_head,
                  dims: { in: n_hidden_copies, out: n_hidden_copies },
                  weight_axes: [{ replicated: true }, { replicated: true }],
                  inputs: [layers] }
            '''


            def _resolved():
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "secondary_port_blast_radius.yaml"
                    path.write_text(MODEL, encoding="utf-8")
                    loader = SpecLoader(overlay_model_dirs=[str(directory)])
                    return loader.resolve(
                        loader.get("secondary_port_blast_radius"),
                        {
                            "model_type": "secondary_port_blast_radius",
                            "hidden_size": 8,
                            "num_hidden_layers": 2,
                            "vocab_size": 16,
                            "torch_dtype": "bfloat16",
                        },
                    )


            def test_hc_pre_port_reaches_spine_ir_evaluation_and_rendering():
                component = SpecLoader().component("hc_pre")
                assert component.secondary_outputs["pre"] == "split"
                assert component.secondary_output_kinds["pre"] == "activation"
                assert component.output_kind(port="pre") == "activation"

                formula = component.derived_formula()
                assert "split" in formula
                assert "split.post" in formula

                resolved = _resolved()
                program = Program.of(resolved)
                hc = next(node for node in program.nodes() if node.op == "hc_pre")
                assert dict(hc.secondary_outputs)["pre"] == "split"
                assert dict(hc.secondary_output_kinds)["pre"] == "activation"
                assert hc.produced_kind(port="pre") == "activation"

                analysis = Deployment(program).at(
                    batch=1, input_tokens=4).analyze()
                pre = next(node for node in program.nodes()
                           if node.name == "pre" and node.op == "identity")
                assert int(analysis.cost.values[pre.uid].flops) == 0

                graph, unmatched = build_block_graph_data(
                    resolved, batch_size=1, seq_len=4)
                assert not unmatched
                rendered_hc = next(node for node in graph["probe"]["nodes"]
                                   if node["op"] == "hc_pre")
                assert rendered_hc["tensor_outs"]["pre"] == "[1,4,2]"
                rendered_pre = next(node for node in graph["probe"]["nodes"]
                                    if node["id"] == "probe|pre__probe")
                assert rendered_pre["operands"][0]["port"] == "pre"
            """
        ),
    )


def _patch_edge_kind(root: Path) -> None:
    """Extend the real edge-kind vocabulary and exercise it through a spec."""
    owner = root / EDGE_KIND_OWNER
    text = owner.read_text(encoding="utf-8")
    old_comment = "# KV cache tensor. Declared on OpSpec"
    old_literal = (
        'EdgeKind = Literal["activation", "tokens", "state", "mask", "cache"]'
    )
    assert old_comment in text, "edge-kind vocabulary prose moved"
    assert old_literal in text, "edge-kind vocabulary declaration moved"
    text = text.replace(
        old_comment,
        "# KV cache tensor; `debug_signal` is a side-channel diagnostic "
        "tensor consumed only\n# by instrumentation. Declared on OpSpec",
        1,
    )
    text = text.replace(
        old_literal,
        'EdgeKind = Literal["activation", "tokens", "state", "mask", '
        '"cache", "debug_signal"]',
        1,
    )
    owner.write_text(text, encoding="utf-8")

    _write(
        root,
        EDGE_KIND_TEST,
        textwrap.dedent(
            """\
            from __future__ import annotations

            import sys
            import tempfile
            from pathlib import Path

            PROJECT_ROOT = Path(__file__).resolve().parents[3]
            sys.path.insert(0, str(PROJECT_ROOT))

            from backend.arch.eval.program import Program
            from backend.arch.eval.transforms import Deployment
            from backend.arch.loader import SpecLoader
            from backend.rendering import build_block_graph_data


            MODEL = '''\\
            match:
              model_type: [edge_kind_blast_radius]
              model_id: [edge-kind/blast-radius]
            dims:
              d_model: config.hidden_size
              n_layers: config.num_hidden_layers
            custom_ops:
              debug_signal_view:
                description: "Publish a side-channel diagnostic view."
                flops: "0"
                params: "0"
                signature: { x: [B, s_ctx, d_model] }
                couples_on: []
                shape_kind: axis_replace
                out_key: d_model
                output_kind: debug_signal
              debug_signal_sink:
                description: "Consume a side-channel diagnostic view."
                flops: "0"
                params: "0"
                signature: { x: [B, s_ctx, d_model] }
                couples_on: []
                shape_kind: axis_replace
                out_key: d_model
                input_kinds: [debug_signal]
                output_kind: activation
            blocks:
              debug:
                input_kinds: [activation]
                graph:
                  signal: { op: debug_signal_view, in: x, dims: { d_model: d_model } }
                  inner_sink: { op: debug_signal_sink, in: signal,
                                dims: { d_model: d_model } }
                outputs: [signal]
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, boundary_role: input_embedding,
                  inputs: [input_ids], dims: { n_vocab: d_model, d_model: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }] }
              - { name: layers, repeat: n_layers, template: debug, inputs: [embed],
                  streams: { hidden: { edge_kind: debug_signal, carries: true } } }
              - { name: sink, op: debug_signal_sink,
                  dims: { d_model: d_model },
                  inputs: [layers] }
              - { name: head, op: linear, boundary_role: output_head,
                  dims: { in: d_model, out: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }],
                  inputs: [sink] }
            '''


            def _resolved():
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "edge_kind_blast_radius.yaml"
                    path.write_text(MODEL, encoding="utf-8")
                    loader = SpecLoader(overlay_model_dirs=[str(directory)])
                    return loader.resolve(
                        loader.get("edge_kind_blast_radius"),
                        {
                            "model_type": "edge_kind_blast_radius",
                            "hidden_size": 8,
                            "num_hidden_layers": 2,
                            "vocab_size": 16,
                            "torch_dtype": "bfloat16",
                        },
                    )


            def test_debug_signal_kind_reaches_parser_ir_evaluation_and_rendering():
                resolved = _resolved()
                program = Program.of(resolved)
                signal = next(node for node in program.nodes()
                              if node.op == "debug_signal_view")
                assert signal.produced_kind(resolved.spec.model_inputs) == "debug_signal"

                analysis = Deployment(program).at(
                    batch=1, input_tokens=4).analyze()
                assert int(analysis.cost.values[signal.uid].flops) == 0

                graph, unmatched = build_block_graph_data(
                    resolved, batch_size=1, seq_len=4)
                assert not unmatched
                rendered = next(node for node in graph["debug"]["nodes"]
                                if node["op"] == "debug_signal_view")
                assert rendered["declaration"]["sigma"][1] == "debug_signal"
                edge = next(edge for edge in graph["debug"]["edges"]
                            if edge["kind"] == "debug_signal")
                assert "style" not in edge


            def test_frontend_wire_stays_open_at_the_edge_kind_vocabulary():
                wire = (PROJECT_ROOT / "web" / "src" / "wire.ts").read_text(
                    encoding="utf-8")
                assert "export type EdgeKind" not in wire
                assert "export type EdgeStyle" not in wire
                assert "kind?: string" in wire
                assert "kind: string" in wire
                assert "style: EdgeStyle" not in wire
            """
        ),
    )


def _patch_state_kind(root: Path) -> None:
    """Register a state slot kind and make layout consume its storage law."""
    owner = root / STATE_KIND_OWNER
    text = owner.read_text(encoding="utf-8")
    marker = (
        "  conv_state:\n"
        "    storage: state\n"
        "    meaning: A causal convolution's window of its last kernel_size inputs.\n"
    )
    assert marker in text, "the cache slot-kind table moved"
    text = text.replace(
        marker,
        marker
        + "  debug_state:\n"
          "    storage: state\n"
          "    meaning: A diagnostic snapshot retained between steps for instrumentation.\n",
        1,
    )
    owner.write_text(text, encoding="utf-8")

    _write(
        root,
        STATE_KIND_TEST,
        textwrap.dedent(
            """\
            from __future__ import annotations

            import sys
            import tempfile
            from pathlib import Path

            PROJECT_ROOT = Path(__file__).resolve().parents[3]
            sys.path.insert(0, str(PROJECT_ROOT))

            from backend.arch.cache_families import slot_kinds
            from backend.arch.eval.program import Program
            from backend.arch.eval.transforms import Deployment
            from backend.arch.layout.physical_cache import physical_cache_view
            from backend.arch.loader import SpecLoader
            from backend.rendering import build_block_graph_data
            from backend.spec_worker._prompts import system as prompt_system


            DRAFT = '''\\
            role: attention
            description: "A component that keeps one diagnostic state."
            cache:
              family: GQA
              entries:
                - { edge_kind: state, state: debug_snapshot,
                    kind: debug_state, carrier: tap, shape: [d_model] }
            graph:
              tap: { op: identity, in: x }
            outputs: [tap]
            '''

            MODEL = '''\\
            match:
              model_type: [state_kind_blast_radius]
              model_id: [state-kind/blast-radius]
            drafts: [debug_state_component]
            dims:
              d_model: config.hidden_size
              n_layers: config.num_hidden_layers
            blocks:
              probe:
                input_kinds: [activation]
                graph:
                  state_probe: { op: debug_state_component, in: x }
                outputs: [state_probe]
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, boundary_role: input_embedding,
                  inputs: [input_ids], dims: { n_vocab: d_model, d_model: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }] }
              - { name: layers, repeat: n_layers, template: probe, inputs: [embed],
                  streams: { hidden: { edge_kind: activation, carries: true } } }
              - { name: head, op: linear, boundary_role: output_head,
                  dims: { in: d_model, out: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }],
                  inputs: [layers] }
            '''


            def _resolved():
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    drafts = root / "components" / "drafts"
                    drafts.mkdir(parents=True)
                    (drafts / "debug_state_component.yaml").write_text(
                        DRAFT, encoding="utf-8")
                    (root / "state_kind_blast_radius.yaml").write_text(
                        MODEL, encoding="utf-8")
                    loader = SpecLoader(
                        overlay_model_dirs=[str(root)],
                        overlay_draft_dirs=[str(drafts)],
                    )
                    return loader.resolve(
                        loader.get("state_kind_blast_radius"),
                        {
                            "model_type": "state_kind_blast_radius",
                            "hidden_size": 8,
                            "num_hidden_layers": 2,
                            "vocab_size": 16,
                            "torch_dtype": "bfloat16",
                        },
                    )


            def test_debug_state_reaches_layout_rendering_and_prompt():
                assert slot_kinds()["debug_state"].storage == "state"
                doc = prompt_system.schema_doc()
                assert (
                    "| `debug_state` | A diagnostic snapshot retained between "
                    "steps for instrumentation. |" in doc
                )

                resolved = _resolved()
                program = Program.of(resolved)
                component = next(node for node in program.nodes()
                                 if node.op == "debug_state_component")
                entry = component.kv_states[0]
                assert (entry.state, entry.kind) == ("debug_snapshot", "debug_state")

                analysis = Deployment(program).during(
                    "decode", cache_len=4).at(
                    batch=1, input_tokens=1).analyze()
                cache = physical_cache_view(analysis)
                assert [row.count for row in cache.entries] == [2]
                tensors = [tensor for row in cache.entries
                           for tensor in row.cache.tensors]
                assert [tensor.kind for tensor in tensors] == ["debug_state"]
                assert all(tensor.recurrent for tensor in tensors)
                assert all(tensor.positions_over == 1 for tensor in tensors)
                assert cache.storage_bytes_at(4) == 32.0

                graph, unmatched = build_block_graph_data(
                    resolved, batch_size=1, seq_len=4)
                assert not unmatched
                rendered = next(node for block in graph.values()
                                for node in block["nodes"]
                                if node["op"] == "debug_state_component")
                kv = rendered["kv"]
                assert kv["state_bytes_per_request"] == 16
                assert kv["writes"][0]["recurrent"] is True
                assert kv["reads"][0]["recurrent"] is True
                assert kv["writes"][0]["tensor"] == "debug_snapshot"
            """
        ),
    )


def _patch_negative(root: Path) -> None:
    """Delete a real primitive and require both failure modes to be clear."""
    owner = root / NEGATIVE_OWNER
    text = owner.read_text(encoding="utf-8")
    start = text.index('register_op(OpSpec("identity",')
    end = text.index("\n\n# A one-step shift", start)
    owner.write_text(text[:start] + text[end:], encoding="utf-8")

    _write(
        root,
        NEGATIVE_TEST,
        textwrap.dedent(
            """\
            from __future__ import annotations

            import sys
            import tempfile
            from pathlib import Path

            import pytest

            PROJECT_ROOT = Path(__file__).resolve().parents[3]
            sys.path.insert(0, str(PROJECT_ROOT))

            from backend.arch.eval.program import Program
            from backend.arch.loader import SpecLoader, SpecLoadError


            MISSING_DECLARATION = '''\\
            match:
              model_type: [negative_blast_radius]
              model_id: [negative/blast-radius]
            dims:
              d_model: config.hidden_size
              n_layers: config.num_hidden_layers
            blocks:
              probe:
                input_kinds: [activation]
                graph:
                  out: { op: identity, in: x }
                outputs: [out]
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, boundary_role: input_embedding,
                  inputs: [input_ids], dims: { n_vocab: d_model, d_model: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }] }
              - { name: layers, repeat: n_layers, template: probe, inputs: [embed],
                  streams: { hidden: { edge_kind: activation, carries: true } } }
              - { name: head, op: linear, boundary_role: output_head,
                  dims: { in: d_model, out: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }],
                  inputs: [layers] }
            '''


            WRONG_KIND = '''\\
            match:
              model_type: [negative_kind_blast_radius]
              model_id: [negative-kind/blast-radius]
            dims:
              d_model: config.hidden_size
              n_layers: config.num_hidden_layers
            custom_ops:
              bad_kind:
                description: "Deliberately spell an edge kind wrong."
                flops: "0"
                params: "0"
                signature: { x: [B, s_ctx, d_model] }
                couples_on: []
                shape_kind: axis_replace
                out_key: d_model
                output_kind: sparkle
            blocks:
              probe:
                input_kinds: [activation]
                graph:
                  out: { op: bad_kind, in: x, dims: { d_model: d_model } }
                outputs: [out]
            model_inputs:
              input_ids: { kind: tokens }
            model:
              - { name: embed, op: embedding, boundary_role: input_embedding,
                  inputs: [input_ids], dims: { n_vocab: d_model, d_model: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }] }
              - { name: layers, repeat: n_layers, template: probe, inputs: [embed],
                  streams: { hidden: { edge_kind: activation, carries: true } } }
              - { name: head, op: linear, boundary_role: output_head,
                  dims: { in: d_model, out: d_model },
                  weight_axes: [{ replicated: true }, { replicated: true }],
                  inputs: [layers] }
            '''


            def _write_model(directory: Path, name: str, model: str) -> None:
                (directory / f"{name}.yaml").write_text(model, encoding="utf-8")


            def test_deleted_primitive_refuses_with_a_clear_owner_error():
                with tempfile.TemporaryDirectory() as directory:
                    _write_model(
                        Path(directory), "negative_blast_radius", MISSING_DECLARATION)
                    loader = SpecLoader(overlay_model_dirs=[directory])
                    spec = loader.get("negative_blast_radius")
                    assert spec is not None
                    resolved = loader.resolve(
                        spec,
                        {
                            "model_type": "negative_blast_radius",
                            "hidden_size": 8,
                            "num_hidden_layers": 2,
                            "vocab_size": 16,
                            "torch_dtype": "bfloat16",
                        },
                    )
                    with pytest.raises(ValueError) as caught:
                        Program.of(resolved)

                message = str(caught.value)
                assert "op 'identity'" in message
                assert "neither a registered primitive" in message
                assert "a custom op of this spec" in message
                assert "a component" in message


            def test_wrong_edge_kind_refuses_at_the_parser_boundary():
                with tempfile.TemporaryDirectory() as directory:
                    _write_model(
                        Path(directory), "negative_kind_blast_radius", WRONG_KIND)
                    loader = SpecLoader(overlay_model_dirs=[directory])
                    with pytest.raises(SpecLoadError) as caught:
                        loader.resolve_by_name(
                            "negative_kind_blast_radius",
                            {
                                "model_type": "negative_kind_blast_radius",
                                "hidden_size": 8,
                                "num_hidden_layers": 2,
                                "vocab_size": 16,
                                "torch_dtype": "bfloat16",
                            },
                        )

                message = str(caught.value)
                assert "CustomOpSpec.output_kind: unknown kind 'sparkle'" in message
                assert "valid: ['activation', 'cache', 'mask', 'state', 'tokens']" in message
            """
        ),
    )


CANARIES: dict[str, dict[str, Any]] = {
    "primitive": {
        "concept": "primitive",
        "declaration_owner": PRIMITIVE_OWNER,
        "focused_test": PRIMITIVE_TEST,
        "architecture_paths": (
            "spec_parser", "ir_build", "evaluation", "rendering",
        ),
        "patch": _patch_primitive,
    },
    "hard_primitive": {
        "concept": "hard_primitive",
        "declaration_owner": HARD_PRIMITIVE_OWNER,
        "focused_test": HARD_PRIMITIVE_TEST,
        "architecture_paths": (
            "spec_parser", "ir_build", "evaluation", "layout", "rendering"),
        "patch": _patch_hard_primitive,
    },
    "component": {
        "concept": "component",
        "declaration_owner": COMPONENT_OWNER,
        "focused_test": COMPONENT_TEST,
        "architecture_paths": (
            "component_parser", "ir_build", "evaluation", "rendering"),
        "patch": _patch_component,
    },
    "secondary_port": {
        "concept": "secondary_port",
        "declaration_owner": SECONDARY_PORT_OWNER,
        "focused_test": SECONDARY_PORT_TEST,
        "architecture_paths": (
            "component_parser", "model_spine", "ir_build", "evaluation",
            "rendering"),
        "patch": _patch_secondary_port,
    },
    "edge_kind": {
        "concept": "edge_kind",
        "declaration_owner": EDGE_KIND_OWNER,
        "focused_test": EDGE_KIND_TEST,
        "architecture_paths": (
            "spec_parser", "ir_build", "evaluation", "rendering",
            "frontend_wire"),
        "patch": _patch_edge_kind,
    },
    "state_kind": {
        "concept": "state_kind",
        "declaration_owner": STATE_KIND_OWNER,
        "focused_test": STATE_KIND_TEST,
        "architecture_paths": (
            "component_parser", "spec_parser", "ir_build", "evaluation",
            "layout", "rendering", "docs_prompt"),
        "patch": _patch_state_kind,
    },
    "negative": {
        "concept": "negative",
        "declaration_owner": NEGATIVE_OWNER,
        "focused_test": NEGATIVE_TEST,
        "architecture_paths": ("spec_parser", "ir_build"),
        "patch": _patch_negative,
    },
}


SYNC_DEBT_CANARIES: dict[str, dict[str, Any]] = {
    "inference_signature": {
        "concept": "inference_signature",
        "declaration_owner": INFERENCE_SIGNATURE_OWNER,
        "sync_point_owners": (INFERENCE_SIGNATURE_SYNC_OWNER,),
        "focused_test": INFERENCE_SIGNATURE_TEST,
        "architecture_paths": (
            "spec_parser", "ir_build", "evaluation", "layout",
            "inference_signature"),
        "patch": _patch_inference_signature,
        "declaration_only_patch": (
            lambda root: _patch_inference_signature(
                root, declaration_only=True)),
    },
}


def _git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


SOURCE_FINGERPRINT_PREFIXES = (
    "backend/",
)
SOURCE_FINGERPRINT_FILES = (
    GENERATOR_PATH.relative_to(REPO).as_posix(),
    "pyproject.toml",
    "tests/conftest.py",
    "uv.lock",
    "web/src/wire.ts",
    "web/src/pages/BlockDag.tsx",
)


def _source_fingerprint_paths() -> list[str]:
    """The source closure that can change a canary measurement.

    Git history is deliberately not part of this identity: squash-and-merge
    rewrites commits, so a recorded draft commit can become unreachable.  The
    full backend tree and the root test conftest are covered instead of a
    hand-written import allowlist, which cannot drift from runtime imports.
    The generator is a source (unlike the self-referential baseline/harness);
    changing it therefore requires regeneration.
    """
    excluded = {
        BASELINE_PATH.relative_to(REPO).as_posix(),
        Path(__file__).relative_to(REPO).as_posix(),
    }
    tracked = _git(REPO, "ls-files", "-z").split("\0")
    return sorted(
        path for path in tracked
        if path
        and path not in excluded
        and (path in SOURCE_FINGERPRINT_FILES
             or path.startswith(SOURCE_FINGERPRINT_PREFIXES))
    )


def _source_fingerprint() -> str:
    """Hash the current canary-relevant source tree, not a commit graph."""
    digest = hashlib.sha256()
    for path in _source_fingerprint_paths():
        data = (REPO / path).read_bytes()
        digest.update(len(path).to_bytes(2, "big"))
        digest.update(path.encode("utf-8"))
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _focused_test_counts(junit_path: Path) -> dict[str, int]:
    root = ET.parse(junit_path).getroot()
    suites = (
        root.findall("testsuite")
        if root.tag == "testsuites" else [root]
    )

    def total(attribute: str) -> int:
        return sum(int(suite.get(attribute, "0")) for suite in suites)

    collected = total("tests")
    failures = total("failures")
    errors = total("errors")
    skipped = total("skipped")
    report = {
        "collected": collected,
        "passed": collected - failures - errors - skipped,
        "skipped": skipped,
        "failed": failures + errors,
    }
    return report


def _run_focused_test_raw(
    root: Path, focused_test: str
) -> tuple[int, dict[str, int], str, str]:
    """Run the focused test and report exit code, counts, and output.

    No acceptance judgement: the declaration-only necessity probe expects
    a failing run, so the runner reports and the callers decide.
    """
    environment = os.environ.copy()
    environment["PYTHONPATH"] = (
        str(root) + os.pathsep + environment.get("PYTHONPATH", ""))
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    with tempfile.TemporaryDirectory(prefix="canary-junit-") as report_root:
        junit_path = Path(report_root) / "junit.xml"
        completed = subprocess.run(
            [
                sys.executable, "-m", "pytest", "-q",
                "-p", "no:cacheprovider", "--disable-warnings",
                f"--junitxml={junit_path}", focused_test,
            ],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        counts = (
            _focused_test_counts(junit_path)
            if junit_path.is_file() else {
                "collected": 0, "passed": 0, "skipped": 0, "failed": 0,
            }
        )

    return (
        completed.returncode, counts,
        completed.stdout, completed.stderr,
    )


def _run_focused_test(root: Path, focused_test: str) -> dict[str, Any]:
    """Run the focused test and demand an acceptable green result."""
    exit_code, counts, stdout, stderr = _run_focused_test_raw(
        root, focused_test)
    problems = []
    if exit_code != 0:
        problems.append(f"exit code {exit_code}")
    if counts["collected"] <= 0:
        problems.append("no test was collected")
    if counts["passed"] <= 0:
        problems.append("no test passed")
    if counts["skipped"] != 0:
        problems.append(f"{counts['skipped']} test(s) skipped")
    if counts["failed"] != 0:
        problems.append(f"{counts['failed']} test(s) failed")
    if problems:
        raise AssertionError(
            f"focused canary test is not acceptable ({focused_test}): "
            + "; ".join(problems)
            + f"\npytest stdout:\n{stdout}\n"
            f"pytest stderr:\n{stderr}"
        )

    return {
        "exit_code": exit_code,
        **counts,
    }


def _changed_paths(root: Path) -> list[str]:
    output = _git(
        root, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    return sorted(
        entry[3:] for entry in output.split("\0") if entry
    )


def _report_for(
    root: Path, concept: str, *, sync_debt: bool = False
) -> dict[str, Any]:
    canary = SYNC_DEBT_CANARIES[concept] if sync_debt else CANARIES[concept]
    focused_test = canary["focused_test"]
    focused_result = _run_focused_test(root, focused_test)
    changed = _changed_paths(root)
    forbidden = sorted(set(changed).intersection(SYNC_POINTS))
    other_tests = sorted(
        path for path in changed
        if path.startswith("tests/") and path != focused_test
    )
    production = sorted(
        path for path in changed
        if not path.startswith("tests/")
    )
    report = {
        "concept": concept,
        "declaration_owner": canary["declaration_owner"],
        "sync_point_owners": list(canary.get("sync_point_owners", ())),
        "focused_test": focused_test,
        "architecture_paths": list(canary["architecture_paths"]),
        "focused_test_exit_code": focused_result["exit_code"],
        "focused_test_counts": {
            key: focused_result[key]
            for key in ("collected", "passed", "skipped", "failed")
        },
        "changed_files": changed,
        "production_files": production,
        "focused_test_files": [focused_test] if focused_test in changed else [],
        "other_test_files": other_tests,
        "forbidden_sync_points": forbidden,
        "counts": {
            "changed_files": len(changed),
            "production_files": len(production),
            "focused_test_files": 1 if focused_test in changed else 0,
            "other_test_files": len(other_tests),
            "forbidden_sync_points": len(forbidden),
        },
    }
    if sync_debt:
        report["phase3_acceptance"] = False
        report["debt_status"] = "required_sync_point"
    _validate_canary_acceptance(canary, report, sync_debt=sync_debt)
    return report


def _validate_canary_acceptance(
    canary: dict[str, Any], report: dict[str, Any], *,
    sync_debt: bool = False,
) -> None:
    """Turn a measured canary into a pass/fail or declared-debt contract."""
    counts = report["focused_test_counts"]
    assert report["focused_test_exit_code"] == 0
    assert counts["collected"] > 0, "focused canary collected no tests"
    assert counts["passed"] > 0, "focused canary passed no tests"
    assert counts["skipped"] == 0, "focused canary tests may not be skipped"
    assert counts["failed"] == 0, "focused canary tests may not fail"

    expected_sync_points = sorted(canary.get("sync_point_owners", ()))
    expected_paths = sorted(
        {canary["declaration_owner"], canary["focused_test"],
         *expected_sync_points})
    assert report["changed_files"] == expected_paths, (
        f"{report['concept']} canary blast radius is not measured: "
        f"expected exactly {expected_paths}, got {report['changed_files']}"
    )
    assert report["focused_test_files"] == [canary["focused_test"]]
    expected_production = sorted(
        {canary["declaration_owner"], *expected_sync_points})
    assert report["production_files"] == expected_production
    assert report["other_test_files"] == []
    assert report["sync_point_owners"] == expected_sync_points
    if sync_debt:
        assert expected_sync_points, (
            "a known-sync-debt canary must name the sync point that makes "
            "declaration-only evolution false")
        assert report["forbidden_sync_points"] == expected_sync_points, (
            f"{report['concept']} known sync debt changed: expected "
            f"{expected_sync_points}, got {report['forbidden_sync_points']}"
        )
    else:
        assert not expected_sync_points
        assert report["forbidden_sync_points"] == []

    allowed_paths = ARCHITECTURE_PATH_REQUIREMENTS["_all"]
    architecture_paths = report["architecture_paths"]
    assert architecture_paths, (
        f"{report['concept']} canary does not name a production path"
    )
    assert set(architecture_paths) <= set(allowed_paths), (
        f"{report['concept']} names unknown architecture paths: "
        f"{sorted(set(architecture_paths) - set(allowed_paths))}"
    )
    required = ARCHITECTURE_PATH_REQUIREMENTS.get(report["concept"], ())
    if required:
        assert set(architecture_paths) & set(required), (
            f"{report['concept']} canary must reach one of {required}; "
            f"it names {architecture_paths}"
        )
    required_all = ARCHITECTURE_PATH_REQUIRED_ALL.get(report["concept"], ())
    missing = sorted(set(required_all) - set(architecture_paths))
    assert not missing, (
        f"{report['concept']} canary must reach all of {required_all}; "
        f"it is missing {missing}"
    )


def _measure_canary(
    concept: str, worktree_parent: Path, *, sync_debt: bool = False
) -> dict[str, Any]:
    canary = SYNC_DEBT_CANARIES[concept] if sync_debt else CANARIES[concept]
    declaration_only: Optional[dict[str, Any]] = None
    if sync_debt:
        declaration_only = _measure_declaration_only_probe(
            canary, worktree_parent)
    worktree = worktree_parent / (
        f"{concept}-sync-debt-worktree" if sync_debt
        else f"{concept}-worktree")
    _git(REPO, "worktree", "add", "--detach", str(worktree), "HEAD")
    try:
        canary["patch"](worktree)
        for sync_point in SYNC_POINTS:
            assert (worktree / sync_point).is_file(), (
                f"forbidden sync point moved or missing: {sync_point}"
            )
        report = _report_for(worktree, concept, sync_debt=sync_debt)
        if declaration_only is not None:
            report["declaration_only"] = declaration_only
            _validate_declaration_only_probe(canary, declaration_only)
        return report
    finally:
        _git(REPO, "worktree", "remove", "--force", str(worktree))


def _measure_declaration_only_probe(
    canary: dict[str, Any], worktree_parent: Path
) -> dict[str, Any]:
    """Run the focused test with the sync point's edit deliberately absent.

    The debt report needs the necessity fact, not the edit fact: an edited
    catalog proves nothing by itself (the patch wrote it), while a focused
    test that fails without the catalog proves the sync point is still
    load-bearing.  The day this probe passes, the debt is gone and the
    canary is owed promotion to the green set.
    """
    worktree = worktree_parent / (
        f"{canary['concept']}-declaration-only-worktree")
    _git(REPO, "worktree", "add", "--detach", str(worktree), "HEAD")
    try:
        canary["declaration_only_patch"](worktree)
        exit_code, counts, _stdout, _stderr = _run_focused_test_raw(
            worktree, canary["focused_test"])
        return {
            "focused_test_exit_code": exit_code,
            "focused_test_counts": counts,
            "changed_files": _changed_paths(worktree),
        }
    finally:
        _git(REPO, "worktree", "remove", "--force", str(worktree))


def _validate_declaration_only_probe(
    canary: dict[str, Any], probe: dict[str, Any]
) -> None:
    """The real reverse tripwire: debt must still be necessary.

    Editing the catalog proves nothing (the patch wrote it); the focused
    test failing without that edit is the fact that the sync point is still
    load-bearing.  When this probe turns green, declaration-only evolution
    works and the canary must be promoted out of ``known_sync_debt``.
    """
    assert probe["focused_test_exit_code"] != 0, (
        f"{canary['concept']} is no longer debt: the declaration-only "
        "focused test passed, so promote the canary to the green set and "
        "regenerate the baseline"
    )
    assert probe["focused_test_counts"]["collected"] > 0, (
        "the declaration-only probe collected no tests: it must run the "
        "same focused test, only without the sync point's edit"
    )
    assert probe["focused_test_counts"]["failed"] > 0, (
        "the declaration-only probe must fail a test, not merely exit "
        "non-zero for an unrelated reason"
    )
    assert probe["focused_test_counts"]["skipped"] == 0, (
        "the declaration-only probe may not skip the focused test"
    )
    expected = sorted({canary["declaration_owner"], canary["focused_test"]})
    assert probe["changed_files"] == expected, (
        f"{canary['concept']} declaration-only probe changed more than "
        f"the declaration and the focused test: {probe['changed_files']}"
    )


def generate_baseline(output: Path = BASELINE_PATH) -> None:
    """Generate the checked-in baseline from full worktrees at HEAD."""
    reports: dict[str, dict[str, Any]] = {}
    sync_debt_reports: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="blast-radius-baseline-") as parent:
        worktree_parent = Path(parent)
        for concept in CANARIES:
            reports[concept] = _measure_canary(concept, worktree_parent)
        for concept in SYNC_DEBT_CANARIES:
            sync_debt_reports[concept] = _measure_canary(
                concept, worktree_parent, sync_debt=True)

    baseline = {
        "schema_version": 7,
        "generator": "scripts/generate_blast_radius_canary_baseline.py",
        "source_fingerprint": _source_fingerprint(),
        "harness_sha256": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest(),
        "canaries": reports,
        "known_sync_debt": sync_debt_reports,
    }
    validate_generated_baseline(baseline)
    output.write_text(
        json.dumps(baseline, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_baseline() -> dict[str, Any]:
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def validate_generated_baseline(baseline: dict[str, Any]) -> None:
    """Validate report quality and the complete generation provenance.

    This is the one owner of the checked-in baseline contract.  Both the
    generator's `--check` mode and pytest consume this answer, so they cannot
    disagree about a stale source fingerprint or harness.
    """
    assert baseline["schema_version"] == 7
    assert baseline["generator"] == (
        GENERATOR_PATH.relative_to(REPO).as_posix())
    assert set(baseline["canaries"]) == set(CANARIES)
    for concept, report in baseline["canaries"].items():
        _validate_canary_acceptance(CANARIES[concept], report)
    assert set(baseline["known_sync_debt"]) == set(SYNC_DEBT_CANARIES)
    for concept, report in baseline["known_sync_debt"].items():
        _validate_canary_acceptance(
            SYNC_DEBT_CANARIES[concept], report, sync_debt=True)
        assert report["phase3_acceptance"] is False
        assert report["debt_status"] == "required_sync_point"
        _validate_declaration_only_probe(
            SYNC_DEBT_CANARIES[concept], report["declaration_only"])
    assert len(baseline["source_fingerprint"]) == 64
    assert baseline["source_fingerprint"] == _source_fingerprint()
    assert baseline["harness_sha256"] == hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest()


def test_sync_point_tripwire_paths_exist_in_the_real_repository() -> None:
    missing = [
        sync_point for sync_point in SYNC_POINTS
        if not (REPO / sync_point).is_file()
    ]
    assert not missing, f"sync-point tripwire paths moved: {missing}"


def test_baseline_has_checkable_generation_provenance() -> None:
    baseline = _load_baseline()
    validate_generated_baseline(baseline)
    assert GENERATOR_PATH.is_file(), "baseline generator is missing"

    # The script and pytest must consume the same provenance owner.
    checked = subprocess.run(
        [
            sys.executable, str(GENERATOR_PATH), "--check",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr


def test_source_fingerprint_scope_is_explicit() -> None:
    excluded = {
        BASELINE_PATH.relative_to(REPO).as_posix(),
        Path(__file__).relative_to(REPO).as_posix(),
    }
    paths = _source_fingerprint_paths()
    assert paths == sorted(paths)
    assert GENERATOR_PATH.relative_to(REPO).as_posix() in paths
    assert "backend/operands.py" in paths
    assert "backend/inference/serving_projection.py" in paths
    assert "backend/spec_worker/_prompts/templates/schema.md" in paths
    assert "tests/conftest.py" in paths
    assert not any(
        path in excluded or path.startswith("docs/") for path in paths)
    assert not any(path.startswith("README") for path in paths)
    assert not any(
        path.startswith("web/")
        and path not in {"web/src/wire.ts", "web/src/pages/BlockDag.tsx"}
        for path in paths)


@pytest.mark.parametrize("concept", sorted(CANARIES))
def test_blast_radius_canary_matches_generated_baseline(
    concept: str, tmp_path: Path
) -> None:
    baseline = _load_baseline()
    report = _measure_canary(concept, tmp_path)
    expected = baseline["canaries"][concept]
    assert report == expected, (
        f"{concept} blast-radius measurement changed. If the change is "
        "intentional, regenerate "
        "tests/meta/blast_radius_canary_baseline.json with "
        "scripts/generate_blast_radius_canary_baseline.py; do not edit the "
        "counts by hand."
    )


@pytest.mark.parametrize("concept", sorted(SYNC_DEBT_CANARIES))
def test_known_sync_debt_canary_matches_generated_baseline(
    concept: str, tmp_path: Path
) -> None:
    baseline = _load_baseline()
    report = _measure_canary(concept, tmp_path, sync_debt=True)
    expected = baseline["known_sync_debt"][concept]
    assert report == expected, (
        f"{concept} known sync-debt measurement changed. If the change is "
        "intentional, regenerate "
        "tests/meta/blast_radius_canary_baseline.json with "
        "scripts/generate_blast_radius_canary_baseline.py; do not edit the "
        "sync points by hand."
    )
    assert report["forbidden_sync_points"], (
        f"{concept} is no longer debt: promote it to the green canaries "
        "when declaration-only evolution works"
    )


if __name__ == "__main__":
    generate_baseline()
