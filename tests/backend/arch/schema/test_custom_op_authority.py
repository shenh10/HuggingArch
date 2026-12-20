"""OP_REGISTRY is the sole authority for built-in primitive names.

Covers:
  1. Paired collision + negative-control matrix across every authoring and
     validation entry point (`_parse_component_document`, `parse_component_source`,
     `component_structure_signature`, `component_reuse.read_candidate`,
     `parse_document`, `SpecDocument.model_validate`, `ArchSpec.model_validate`,
     and `SpecLoader` library/draft loading).
  2. Multi-collision deterministic sorting, balanced error guidance, and
     multiple registered primitive classes.
  3. Strict three-stage error ordering (document shape / retired / unknown keys
     -> `custom_ops` Mapping + `CustomOpSpec` schema + collision -> `BlockGraph`).
  4. Inline `blocks.<name>.custom_ops` hard rejection (no silent drop).
  5. All op-resolution consumers agree `OP_REGISTRY` wins without fallthrough
     (`resolve_op_declaration`, `OpRef.resolve`, `SpecTreeWalker`,
     `ArchSpec._op_declaration` / `_check_model_op_arity` /
     `_check_custom_op_callsites` / `_streams_recurrent_state`,
     `parse_input_ref`, `validate._shapes` via materialized
     `NodeReport.declaration`, `spec_migrate._thread_omitted_inputs`).
  6. End-to-end passing path for legal novel `custom_ops` across standalone
     components, model documents, `SpecLoader`, `iter_tree`, and `Program`.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

from backend.arch.component_reuse import read_candidate
from backend.arch.component_signature import component_structure_signature
from backend.arch.document import SpecDocument
from backend.arch.eval.op_ref import OpRef
from backend.arch.eval.program import Program
from backend.arch.eval.projection import project_model
from backend.arch.eval.projection.result import NodeReport
from backend.arch.loader import SpecLoader, SpecLoadError
from backend.arch.ops import OP_REGISTRY, ShapeKind
from backend.arch.schema import (
    ArchSpec,
    BlockGraph,
    CustomOpSpec,
    GraphNode,
    ModelLayer,
    OpDeclaration,
    check_custom_op_collisions,
    parse_custom_ops,
    parse_input_ref,
    resolve_op_declaration,
)
from backend.arch.schema.spec import _streams_recurrent_state
from backend.arch.spec_migrate import _thread_omitted_inputs
from backend.arch.spec_parsing import (
    ComponentDocument,
    _parse_block_graph,
    _parse_component_document,
    parse_component_source,
    parse_document,
)
from backend.arch.spec_tree import iter_tree
from backend.arch.spec_tree.build import SpecTreeWalker
from backend.arch.validate._shapes import (
    _run_shape_consistency_check,
    run_dim_map_consistency_check,
)


# ---------------------------------------------------------------------------
# Shared fixture builders (every sample is schema-valid except the tested flaw)
# ---------------------------------------------------------------------------

def _custom_op_raw(**overrides) -> dict:
    base = {
        "flops": "B * S * D",
        "params": "0",
        "signature": {"x": ["B", "S", "D"]},
        "shape_kind": "preserve",
        "couples_on": [],
        "formula": "y = x",
        "description": "test custom op declaration",
    }
    base.update(overrides)
    return base


# (op_name, node_inputs, valid_dims_for_yaml, expected_missing_dim_fragment)
_PRIMITIVE_CASES = [
    pytest.param("linear", ["x"], {"dims": {"in": "d_model", "out": "d_model"}}, "['in', 'out']", id="linear"),
    pytest.param("rmsnorm", ["x"], {"dim": "d_model"}, "['dim']", id="rmsnorm"),
    pytest.param(
        "add",
        ["x", "x"],
        {"dim": "d_model"},
        "['dim']",
        id="add",
    ),
]


def _yaml_component_missing_dim(op_name: str = "linear", inputs: list[str] | None = None) -> dict:
    """Valid component YAML mapping whose sole defect is missing required dims."""
    in_list = inputs or ["x"]
    return {
        "input_kinds": ["activation"], "graph": {
            "proj": {"op": op_name, "in": list(in_list)},
        },
        "outputs": ["proj"],
    }


def _yaml_component_complete(
    op_name: str = "linear",
    inputs: list[str] | None = None,
    extra_dims: dict | None = None,
) -> dict:
    """Completely valid standalone component YAML mapping."""
    in_list = inputs or ["x"]
    node = {
        "op": op_name,
        "in": list(in_list),
        **(extra_dims or {"dims": {"in": "d_model", "out": "d_model"}}),
    }
    return {
        "input_kinds": ["activation"], "graph": {"proj": node},
        "outputs": ["proj"],
    }


def _pydantic_block_missing_dim(op_name: str = "linear", inputs: list[str] | None = None) -> dict:
    """Valid Pydantic BlockGraph payload (`inputs`, not YAML `in`) whose sole
    defect is missing required dim bindings on `op_name`."""
    in_list = inputs or ["x"]
    return {
        "input_kinds": ["activation"], "graph": {
            "proj": {"op": op_name, "inputs": list(in_list)},
        },
        "outputs": ["proj"],
    }


def _pydantic_valid_block() -> dict:
    return {
        "input_kinds": ["activation"], "graph": {
            "proj": {
                "op": "linear",
                "inputs": ["x"],
                "dims": {"in": "d_model", "out": "d_model"},
            },
        },
        "outputs": ["proj"],
    }


def _valid_model_layers(use_yaml_in: bool = False) -> list[dict]:
    in_key = "in" if use_yaml_in else "inputs"
    return [
        {
            "name": "embed_tokens",
            "op": "embedding",
            "boundary_role": "input_embedding",
            in_key: ["input_ids"],
            "dims": {"n_vocab": "n_vocab", "d_model": "d_model"},
        },
        {
            "name": "layers",
            "template": "block",
            in_key: ["embed_tokens"],
        },
        {
            "name": "lm_head",
            "op": "linear",
            "boundary_role": "output_head",
            in_key: ["layers"],
            "dims": {"in": "d_model", "out": "n_vocab"},
        },
    ]


def _valid_yaml_model_doc(
    *,
    block: dict,
    custom_ops: dict | None = None,
    extra: dict | None = None,
) -> dict:
    doc = {
        "match": {"model_type": ["collision_demo"]},
        "dims": {"d_model": "config.hidden_size", "n_vocab": "config.vocab_size"},
        "model_inputs": {"input_ids": {"kind": "tokens"}},
        "blocks": {"block": block},
        "model": _valid_model_layers(use_yaml_in=True),
    }
    if custom_ops is not None:
        doc["custom_ops"] = custom_ops
    if extra:
        doc.update(extra)
    return doc


def _valid_spec_document_payload(
    *,
    block: dict,
    custom_ops: dict | None = None,
    extra: dict | None = None,
) -> dict:
    doc = {
        "match": {"model_type": ["collision_demo"]},
        "dims": {"d_model": "config.hidden_size", "n_vocab": "config.vocab_size"},
        "model_inputs": {"input_ids": {"kind": "tokens"}},
        "blocks": {"block": block},
        "model": _valid_model_layers(use_yaml_in=False),
    }
    if custom_ops is not None:
        doc["custom_ops"] = custom_ops
    if extra:
        doc.update(extra)
    return doc


def _valid_arch_spec_payload(
    *,
    block: dict,
    custom_ops: dict | None = None,
) -> dict:
    spec = {
        "name": "collision_demo",
        "dims": {"d_model": "config.hidden_size", "n_vocab": "config.vocab_size"},
        "model_inputs": {"input_ids": {"kind": "tokens"}},
        "blocks": {"block": block},
        "model": _valid_model_layers(use_yaml_in=False),
    }
    if custom_ops is not None:
        spec["custom_ops"] = custom_ops
    return spec


def _invoke_entry(
    entry: str,
    *,
    op_name: str,
    inputs: list[str],
    custom_ops: dict | None,
    tmp_path: Path,
) -> None:
    """Run one entry point against a fixture whose ONLY block defect is
    missing required dim bindings on `op_name`."""
    if entry == "parse_component_source":
        raw = _yaml_component_missing_dim(op_name, inputs)
        if custom_ops is not None:
            raw["custom_ops"] = custom_ops
        parse_component_source(raw, identity="demo")
    elif entry == "_parse_component_document":
        raw = _yaml_component_missing_dim(op_name, inputs)
        if custom_ops is not None:
            raw["custom_ops"] = custom_ops
        _parse_component_document(raw, str(tmp_path / "components" / "library" / "demo.yaml"))
    elif entry == "component_structure_signature":
        raw = _yaml_component_missing_dim(op_name, inputs)
        if custom_ops is not None:
            raw["custom_ops"] = custom_ops
        component_structure_signature(yaml.safe_dump(raw), path="library/demo.yaml")
    elif entry == "read_candidate":
        raw = _yaml_component_missing_dim(op_name, inputs)
        if custom_ops is not None:
            raw["custom_ops"] = custom_ops
        candidate = tmp_path / "demo.yaml"
        candidate.write_text(yaml.safe_dump(raw), encoding="utf-8")
        read_candidate(str(candidate))
    elif entry == "parse_document":
        raw = _valid_yaml_model_doc(
            block=_yaml_component_missing_dim(op_name, inputs),
            custom_ops=custom_ops,
        )
        parse_document(raw, str(tmp_path / "models" / "collision_demo.yaml"))
    elif entry == "SpecDocument.model_validate":
        raw = _valid_spec_document_payload(
            block=_pydantic_block_missing_dim(op_name, inputs),
            custom_ops=custom_ops,
        )
        SpecDocument.model_validate(raw)
    elif entry == "ArchSpec.model_validate":
        raw = _valid_arch_spec_payload(
            block=_pydantic_block_missing_dim(op_name, inputs),
            custom_ops=custom_ops,
        )
        ArchSpec.model_validate(raw)
    else:
        raise AssertionError(f"unknown entry: {entry}")


_COMPONENT_ENTRIES = (
    "component_structure_signature",
    "read_candidate",
    "_parse_component_document",
    "parse_component_source",
)


# ---------------------------------------------------------------------------
# 1. Paired matrix: every entry point x negative control & collision priority
# ---------------------------------------------------------------------------

def _assert_paired_negative_control_and_collision(
    entry: str,
    *,
    op_name: str,
    inputs: list[str],
    expected_missing: str,
    tmp_path: Path,
) -> None:
    """Without `custom_ops`, EVERY entry fails uniquely on BlockGraph's missing
    required dim binding error. Adding a colliding `custom_ops` entry surfaces
    the authoritative ownership error FIRST (before BlockGraph dim noise)."""
    # Negative control: removing `custom_ops` MUST deterministically hit the
    # BlockGraph missing-required-dim error (proving the fixture has no other
    # schema flaws).
    with pytest.raises(ValueError) as neg:
        _invoke_entry(entry, op_name=op_name, inputs=inputs, custom_ops=None, tmp_path=tmp_path)
    neg_msg = str(neg.value)
    assert "missing required dim binding" in neg_msg, neg_msg
    assert expected_missing in neg_msg, neg_msg
    if isinstance(neg.value, ValidationError):
        errs = neg.value.errors()
        assert len(errs) == 1, errs
        expected_loc = (
            ("blocks", "block")
            if entry in ("SpecDocument.model_validate", "ArchSpec.model_validate")
            else ()
        )
        assert errs[0]["loc"] == expected_loc, errs

    # Positive assertion: adding colliding `custom_ops` raises the collision
    # ownership error FIRST (and in parser entries, before BlockGraph even runs).
    with pytest.raises(ValueError) as pos:
        _invoke_entry(
            entry,
            op_name=op_name,
            inputs=inputs,
            custom_ops={op_name: _custom_op_raw()},
            tmp_path=tmp_path,
        )
    pos_msg = str(pos.value)
    assert f"custom_ops shadows registered primitive(s) [{op_name!r}]" in pos_msg
    # Balanced remediation guidance: both valid fixes are named.
    assert "remove the YAML custom_ops entry" in pos_msg
    assert "choose a novel custom-op name" in pos_msg
    if isinstance(pos.value, ValidationError):
        errs = pos.value.errors()
        assert errs[0]["loc"] == ("custom_ops",), errs
        assert "custom_ops shadows registered primitive" in errs[0]["msg"]
    else:
        assert "missing required dim binding" not in pos_msg


@pytest.mark.parametrize("op_name, inputs, _valid_dims, expected_missing", _PRIMITIVE_CASES)
def test_standalone_component_entries_paired_negative_control_and_collision(
    op_name, inputs, _valid_dims, expected_missing, tmp_path
):
    for entry in _COMPONENT_ENTRIES:
        _assert_paired_negative_control_and_collision(
            entry, op_name=op_name, inputs=inputs,
            expected_missing=expected_missing, tmp_path=tmp_path,
        )


@pytest.mark.parametrize("op_name, inputs, _valid_dims, expected_missing", _PRIMITIVE_CASES)
def test_parse_document_paired_negative_control_and_collision(
    op_name, inputs, _valid_dims, expected_missing, tmp_path
):
    _assert_paired_negative_control_and_collision(
        "parse_document", op_name=op_name, inputs=inputs,
        expected_missing=expected_missing, tmp_path=tmp_path,
    )


@pytest.mark.parametrize("op_name, inputs, _valid_dims, expected_missing", _PRIMITIVE_CASES)
def test_spec_document_paired_negative_control_and_collision(
    op_name, inputs, _valid_dims, expected_missing, tmp_path
):
    _assert_paired_negative_control_and_collision(
        "SpecDocument.model_validate", op_name=op_name, inputs=inputs,
        expected_missing=expected_missing, tmp_path=tmp_path,
    )


@pytest.mark.parametrize("op_name, inputs, _valid_dims, expected_missing", _PRIMITIVE_CASES)
def test_arch_spec_paired_negative_control_and_collision(
    op_name, inputs, _valid_dims, expected_missing, tmp_path
):
    _assert_paired_negative_control_and_collision(
        "ArchSpec.model_validate", op_name=op_name, inputs=inputs,
        expected_missing=expected_missing, tmp_path=tmp_path,
    )


@pytest.mark.parametrize("op_name, inputs, valid_dims, _expected_missing", _PRIMITIVE_CASES)
def test_complete_component_with_colliding_custom_op_is_still_hard_rejected(
    op_name, inputs, valid_dims, _expected_missing, tmp_path
):
    """Even when every dim binding is valid, standalone component entry points
    (`component_structure_signature`, `read_candidate`, `_parse_component_document`)
    MUST still reject shadowing `custom_ops` rather than returning a signature."""
    raw = _yaml_component_complete(op_name, inputs=inputs, extra_dims=valid_dims)
    raw["custom_ops"] = {op_name: _custom_op_raw()}

    with pytest.raises(ValueError, match="custom_ops shadows registered primitive"):
        component_structure_signature(yaml.safe_dump(raw), path="library/bad.yaml")

    cand = tmp_path / "bad.yaml"
    cand.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="custom_ops shadows registered primitive"):
        read_candidate(str(cand))

    with pytest.raises(ValueError, match="custom_ops shadows registered primitive"):
        _parse_component_document(raw, str(tmp_path / "components" / "library" / "bad.yaml"))


def test_multiple_collisions_are_reported_sorted():
    with pytest.raises(ValueError) as exc:
        parse_custom_ops({
            "rmsnorm": _custom_op_raw(),
            "novel_custom_op": _custom_op_raw(),
            "linear": _custom_op_raw(),
            "embedding": _custom_op_raw(),
        })
    msg = str(exc.value)
    assert "['embedding', 'linear', 'rmsnorm']" in msg
    assert "novel_custom_op" not in msg


def test_from_attributes_validation_still_rejects_collisions():
    """`SpecDocument` and `ArchSpec` reject collisions even via `from_attributes=True`
    (non-Mapping objects, which a `mode='before'` Mapping check used to bypass)."""
    cop = CustomOpSpec(**_custom_op_raw())
    block = BlockGraph.model_validate(_pydantic_valid_block())
    layers = [ModelLayer.model_validate(layer) for layer in _valid_model_layers(False)]

    doc_obj = SimpleNamespace(
        match=None,
        derived_from=None,
        dims={"d_model": "config.hidden_size", "n_vocab": "config.vocab_size"},
        dim_symbols={},
        view={},
        model_inputs={},
        model=layers,
        checkpoint=None,
        components={},
        custom_ops={"linear": cop},
        blocks={"block": block},
        drafts=[],
        quant_context=None,
        validation_exemptions={},
    )
    with pytest.raises(ValidationError, match="custom_ops shadows registered primitive"):
        SpecDocument.model_validate(doc_obj, from_attributes=True)

    spec_obj = SimpleNamespace(
        schema_version="1.0",
        name="demo",
        derived_from=None,
        dims={"d_model": "config.hidden_size", "n_vocab": "config.vocab_size"},
        dim_symbols={},
        view={},
        custom_ops={"linear": cop},
        blocks={"block": block},
        model=layers,
        model_inputs={},
        checkpoint=None,
        components={},
        component_roles={},
        unresolved_note=None,
        source_path=None,
        validation_exemptions={},
        quant_context=None,
    )
    with pytest.raises(ValidationError, match="custom_ops shadows registered primitive"):
        ArchSpec.model_validate(spec_obj, from_attributes=True)


# ---------------------------------------------------------------------------
# 2. Inline `blocks.<name>.custom_ops` is hard-rejected (no silent drop)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "inline_custom_ops",
    [
        pytest.param({"linear": _custom_op_raw()}, id="colliding"),
        pytest.param({"novel_inline_op": _custom_op_raw()}, id="novel"),
        pytest.param({"garbage": "not_a_dict"}, id="garbage"),
    ],
)
def test_inline_blocks_custom_ops_is_hard_rejected_before_block_validation(
    inline_custom_ops, tmp_path
):
    """Inline `blocks:` cannot declare `custom_ops:` — both `_parse_block_graph`
    and `parse_document` reject it before `BlockGraph` dim validation."""
    block_with_custom_ops = {
        **_yaml_component_missing_dim("linear"),
        "custom_ops": inline_custom_ops,
    }
    with pytest.raises(ValueError, match="cannot declare `custom_ops:`"):
        _parse_block_graph(block_with_custom_ops, identity="block")

    raw_doc = _valid_yaml_model_doc(block=block_with_custom_ops)
    with pytest.raises(ValueError, match="cannot declare `custom_ops:`"):
        parse_document(raw_doc, str(tmp_path / "models" / "inline_bad.yaml"))


# ---------------------------------------------------------------------------
# 3. Three-stage error ordering: shell -> custom_ops type -> collision -> graph
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_doc", [
    pytest.param(["not", "a", "mapping"], id="list"),
    pytest.param("scalar", id="str"),
    pytest.param(None, id="none"),
])
def test_non_dict_component_raises_value_error_not_attribute_error(bad_doc, tmp_path):
    with pytest.raises(ValueError, match="must be a YAML mapping"):
        _parse_component_document(bad_doc, str(tmp_path / "components" / "library" / "bad.yaml"))

    yaml_text = yaml.safe_dump(bad_doc)
    with pytest.raises(ValueError, match="must be a YAML mapping"):
        component_structure_signature(yaml_text, path="library/bad.yaml")

    cand = tmp_path / "bad.yaml"
    cand.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError, match="must be a YAML mapping"):
        read_candidate(str(cand))


@pytest.mark.parametrize("retired_field, expected_msg", [
    pytest.param({"name": "legacy_name"}, "named by the thing that holds it", id="retired-name"),
    pytest.param({"kv_label": "GQA"}, "removed KV field", id="retired-kv"),
    pytest.param({"unknown_top_key": 1}, "Unknown component/block field", id="unknown-key"),
])
def test_component_shell_errors_preempt_custom_op_collision(retired_field, expected_msg, tmp_path):
    """Stage 1 (retired/unknown keys) runs BEFORE Stage 2 (`custom_ops` collision)."""
    raw = {
        **retired_field,
        "custom_ops": {"linear": _custom_op_raw()},
        **_yaml_component_complete("linear"),
    }
    with pytest.raises(ValueError, match=expected_msg):
        _parse_component_document(raw, str(tmp_path / "components" / "library" / "bad.yaml"))
    with pytest.raises(ValueError, match=expected_msg):
        component_structure_signature(yaml.safe_dump(raw), path="library/bad.yaml")


@pytest.mark.parametrize("bad_table", [
    pytest.param(["linear"], id="list"),
    pytest.param("linear", id="str"),
    pytest.param(123, id="int"),
])
def test_non_mapping_custom_ops_is_rejected_everywhere(bad_table, tmp_path):
    """Non-Mapping `custom_ops` never silently passes or crashes with AttributeError."""
    with pytest.raises(ValueError, match="must be a mapping"):
        check_custom_op_collisions(bad_table)
    with pytest.raises(ValueError, match="must be a mapping"):
        parse_custom_ops(bad_table)

    comp = {**_yaml_component_complete("linear"), "custom_ops": bad_table}
    with pytest.raises(ValueError, match="must be a mapping"):
        _parse_component_document(comp, str(tmp_path / "components" / "library" / "bad.yaml"))
    with pytest.raises(ValueError, match="must be a mapping"):
        component_structure_signature(yaml.safe_dump(comp), path="library/bad.yaml")
    cand = tmp_path / "bad.yaml"
    cand.write_text(yaml.safe_dump(comp), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        read_candidate(str(cand))

    doc = _valid_yaml_model_doc(block=_yaml_component_complete("linear"), custom_ops=bad_table)
    with pytest.raises(ValueError, match="must be a mapping"):
        parse_document(doc, str(tmp_path / "models" / "bad.yaml"))

    with pytest.raises(ValidationError) as doc_err:
        SpecDocument.model_validate(
            _valid_spec_document_payload(block=_pydantic_valid_block(), custom_ops=bad_table)
        )
    assert any(e["loc"] == ("custom_ops",) and e["type"] == "dict_type" for e in doc_err.value.errors())

    with pytest.raises(ValidationError) as spec_err:
        ArchSpec.model_validate(
            _valid_arch_spec_payload(block=_pydantic_valid_block(), custom_ops=bad_table)
        )
    assert any(e["loc"] == ("custom_ops",) and e["type"] == "dict_type" for e in spec_err.value.errors())


@pytest.mark.parametrize("bad_entry, expected_type", [
    pytest.param("not_a_dict", "model_type", id="string-entry"),
    pytest.param({"shape_kind": "not_a_real_kind", "signature": {"x": ["B", "D"]}, "couples_on": [], "description": "x"}, "value_error", id="bad-shape-kind"),
])
def test_malformed_custom_op_spec_reports_schema_error_not_collision(bad_entry, expected_type, tmp_path):
    """Within Stage 2, `CustomOpSpec` schema/type errors are reported BEFORE
    `OP_REGISTRY` collision checking — never masked as a collision."""
    bad_table = {"linear": bad_entry}

    with pytest.raises(ValidationError) as exc:
        parse_custom_ops(bad_table)
    assert "shadows registered primitive" not in str(exc.value)
    assert any(e["type"] == expected_type for e in exc.value.errors())

    comp = {**_yaml_component_missing_dim("linear"), "custom_ops": bad_table}
    with pytest.raises(ValueError) as comp_exc:
        _parse_component_document(comp, str(tmp_path / "components" / "library" / "bad.yaml"))
    assert "shadows registered primitive" not in str(comp_exc.value)
    assert "missing required dim binding" not in str(comp_exc.value)

    with pytest.raises(ValueError) as sig_exc:
        component_structure_signature(yaml.safe_dump(comp), path="library/bad.yaml")
    assert "shadows registered primitive" not in str(sig_exc.value)

    doc = _valid_yaml_model_doc(block=_yaml_component_missing_dim("linear"), custom_ops=bad_table)
    with pytest.raises(ValueError) as pd_exc:
        parse_document(doc, str(tmp_path / "models" / "bad.yaml"))
    assert "shadows registered primitive" not in str(pd_exc.value)
    assert "missing required dim binding" not in str(pd_exc.value)

    with pytest.raises(ValidationError) as sd_exc:
        SpecDocument.model_validate(
            _valid_spec_document_payload(block=_pydantic_valid_block(), custom_ops=bad_table)
        )
    assert "shadows registered primitive" not in str(sd_exc.value)
    assert any(e["loc"][:2] == ("custom_ops", "linear") for e in sd_exc.value.errors())

    with pytest.raises(ValidationError) as as_exc:
        ArchSpec.model_validate(
            _valid_arch_spec_payload(block=_pydantic_valid_block(), custom_ops=bad_table)
        )
    assert "shadows registered primitive" not in str(as_exc.value)
    assert any(e["loc"][:2] == ("custom_ops", "linear") for e in as_exc.value.errors())


def test_model_document_extra_top_level_key_is_never_swallowed(tmp_path):
    """Unknown top-level keys on `parse_document` preempt collision; on
    `SpecDocument.model_validate`, `extra_forbidden` is preserved alongside
    field errors rather than swallowed by a `mode='before'` hook."""
    raw_yaml = _valid_yaml_model_doc(
        block=_yaml_component_complete("linear"),
        custom_ops={"linear": _custom_op_raw()},
        extra={"name": "illegal_top_key", "model_types": ["illegal"]},
    )
    with pytest.raises(ValueError) as pd_exc:
        parse_document(raw_yaml, str(tmp_path / "models" / "bad.yaml"))
    assert "unknown top-level spec field" in str(pd_exc.value)
    assert "shadows registered primitive" not in str(pd_exc.value)

    raw_sd = _valid_spec_document_payload(
        block=_pydantic_valid_block(),
        custom_ops={"linear": _custom_op_raw()},
        extra={"name": "illegal_top_key"},
    )
    with pytest.raises(ValidationError) as sd_exc:
        SpecDocument.model_validate(raw_sd)
    types_by_loc = {(e["loc"], e["type"]) for e in sd_exc.value.errors()}
    assert (("name",), "extra_forbidden") in types_by_loc


# ---------------------------------------------------------------------------
# 4. SpecLoader integration: no partial pollution & draft rejection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_custom_ops",
    [
        pytest.param({"linear": _custom_op_raw()}, id="collision"),
        pytest.param(["linear"], id="non-mapping"),
        pytest.param({"novel_bad": "not_a_dict"}, id="malformed-entry"),
    ],
)
def test_spec_loader_rejects_bad_library_and_draft_custom_ops_atomically(
    bad_custom_ops, tmp_path
):
    """A library component with invalid/colliding `custom_ops` never leaves a
    half-written entry in `_component_lib` and never crashes scan with
    `AttributeError`; a draft component records its error and fails on activation."""
    lib_dir = tmp_path / "components" / "library"
    draft_dir = tmp_path / "components" / "drafts"
    models_dir = tmp_path / "models"
    lib_dir.mkdir(parents=True)
    draft_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    bad_comp = {**_yaml_component_complete("linear"), "custom_ops": bad_custom_ops}
    (lib_dir / "bad_lib_comp.yaml").write_text(yaml.safe_dump(bad_comp), encoding="utf-8")
    (draft_dir / "bad_draft_comp.yaml").write_text(yaml.safe_dump(bad_comp), encoding="utf-8")

    model_using_draft = {
        "match": {"model_type": ["draft_consumer"]},
        "dims": {"d_model": "config.hidden_size", "n_vocab": "config.vocab_size"},
        "drafts": ["bad_draft_comp"],
        "blocks": {
            "block": {
                "input_kinds": ["activation"], "graph": {"c": {"op": "bad_draft_comp", "in": ["x"]}},
                "outputs": ["c"],
            }
        },
        "model": _valid_model_layers(use_yaml_in=True),
    }
    model_path = models_dir / "draft_consumer.yaml"
    model_path.write_text(yaml.safe_dump(model_using_draft), encoding="utf-8")

    loader = SpecLoader(base_dir=str(tmp_path))
    # Atomic: library component was rejected cleanly and did NOT pollute _component_lib.
    assert "bad_lib_comp" not in loader._component_lib
    assert "bad_lib_comp" not in loader._component_custom_ops
    # Draft error recorded cleanly; activating it via load_model_spec raises.
    assert "bad_draft_comp" in loader._draft_errors
    assert "bad_draft_comp" not in loader._draft_lib
    with pytest.raises((SpecLoadError, ValueError)):
        loader.load_model_spec(str(model_path))


# ---------------------------------------------------------------------------
# 5. Every op-resolution consumer agrees OP_REGISTRY is the unique authority
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("prim_name", ["linear", "rmsnorm", "embedding"])
def test_all_op_resolvers_give_op_registry_sole_authority(prim_name):
    """Even when a shadowing `CustomOpSpec` is injected directly (bypassing
    load-time rejection via `model_construct` / fake objects), EVERY op
    declaration consumer across schema, IR, eval, validate, and migrate still
    resolves `prim_name` to `OP_REGISTRY[prim_name]` and never falls through."""
    shadow = CustomOpSpec(**_custom_op_raw(
        signature={"a": ["B", "S", "D"], "b": ["B", "S", "D"]},
        shape_kind="axis_replace",
        out_key="out",
        couples_on=[],
        secondary_outputs={"shadow_port": ["B", "S", "D"]},
        secondary_output_kinds={"shadow_port": "activation"},
    ))
    novel = CustomOpSpec(**_custom_op_raw(
        signature={"a": ["B", "S", "D"], "b": ["B", "S", "D"]},
        shape_kind="axis_replace",
        out_key="out",
        couples_on=[],
        secondary_outputs={"aux": ["B", "S", "D"]},
        secondary_output_kinds={"aux": "activation"},
    ))
    custom_ops = {prim_name: shadow, "novel_op": novel}

    # 5a. resolve_op_declaration (Mapping and callable lookup)
    res_prim = resolve_op_declaration(prim_name, custom_ops)
    assert res_prim == OpDeclaration(OP_REGISTRY[prim_name], False)
    assert res_prim.spec is OP_REGISTRY[prim_name]
    assert resolve_op_declaration(prim_name, custom_ops.get) == res_prim

    res_novel = resolve_op_declaration("novel_op", custom_ops)
    assert res_novel == OpDeclaration(novel, True)
    assert res_novel.spec is novel
    assert resolve_op_declaration("nonexistent_op", custom_ops) is None
    assert resolve_op_declaration(None, custom_ops) is None

    # 5b. OpRef.resolve
    fake_program = SimpleNamespace(custom_op=custom_ops.get)
    ref_prim = OpRef.resolve(prim_name, fake_program)
    assert ref_prim is not None
    assert ref_prim._custom is False
    assert ref_prim._spec is OP_REGISTRY[prim_name]
    assert ShapeKind(ref_prim.shape_kind) is OP_REGISTRY[prim_name].shape_kind

    ref_novel = OpRef.resolve("novel_op", fake_program)
    assert ref_novel is not None
    assert ref_novel._custom is True
    assert ref_novel._spec is novel
    assert ShapeKind(ref_novel.shape_kind) is ShapeKind.AXIS_REPLACE
    assert OpRef.resolve("nonexistent_op", fake_program) is None

    # 5c. SpecTreeWalker._declaration_for (also the single declaration source
    # materialized onto NodeReport.declaration for validate._shapes)
    walker = SpecTreeWalker.__new__(SpecTreeWalker)
    walker.custom_ops = custom_ops
    prim_decl = walker._declaration_for(prim_name)
    novel_decl = walker._declaration_for("novel_op")
    assert prim_decl is OP_REGISTRY[prim_name]
    assert ShapeKind(prim_decl.shape_kind) is OP_REGISTRY[prim_name].shape_kind
    assert novel_decl is novel
    assert ShapeKind(novel_decl.shape_kind) is ShapeKind.AXIS_REPLACE
    assert walker._declaration_for("nonexistent_op") is None

    # 5d. parse_input_ref: NO fallthrough to custom_ops for shadowed primitive
    graph = {
        "p": GraphNode(op=prim_name, inputs=["x"]),
        "n": GraphNode(op="novel_op", inputs=["x", "y"]),
    }
    assert parse_input_ref("p.shadow_port", graph, custom_ops=custom_ops) == (
        "p.shadow_port", "out"
    )
    assert parse_input_ref("n.aux", graph, custom_ops=custom_ops) == ("n", "aux")

    # 5e. _streams_recurrent_state
    assert _streams_recurrent_state(prim_name, custom_ops) is OP_REGISTRY[prim_name].carries_recurrent_state


def test_arch_spec_arity_and_callsites_prefer_op_registry_over_shadow_custom_op():
    """When a shadowing 2-input `custom_ops['linear']` is injected via
    `model_construct`, `ArchSpec._check_model_op_arity` and
    `_check_custom_op_callsites` still enforce `OP_REGISTRY['linear']` (1 input)
    and do NOT let `custom_ops` hijack the built-in primitive."""
    shadow_two_input = CustomOpSpec(**_custom_op_raw(
        signature={"a": ["B", "S", "D"], "b": ["B", "S", "D"]},
        secondary_outputs={"shadow_port": ["B", "S", "D"]},
        secondary_output_kinds={"shadow_port": "activation"},
    ))
    novel_two_input = CustomOpSpec(**_custom_op_raw(
        signature={"a": ["B", "S", "D"], "b": ["B", "S", "D"]},
    ))
    block = BlockGraph.model_validate(_pydantic_valid_block())
    layers = [ModelLayer.model_validate(layer) for layer in _valid_model_layers(False)]
    # Built-in `lm_head` (`op="linear"`, 1 input `["layers"]`) must pass arity!
    spec = ArchSpec.model_construct(
        schema_version="1.0",
        name="shadow_test",
        dims={"d_model": "config.hidden_size", "n_vocab": "config.vocab_size"},
        custom_ops={"linear": shadow_two_input, "novel_pair": novel_two_input},
        blocks={"block": block},
        model=layers,
        components={},
        component_roles={},
    )
    assert spec._op_declaration("linear") is OP_REGISTRY["linear"]
    assert spec._op_declaration("novel_pair") is novel_two_input
    spec._check_model_op_arity()
    spec._check_custom_op_callsites()

    # Contrast: a model layer calling the genuine 2-input `novel_pair` with 1
    # input MUST fail with the custom-op arity message.
    bad_novel_spec = ArchSpec.model_construct(
        schema_version="1.0",
        name="novel_arity_test",
        dims={"d_model": "config.hidden_size", "n_vocab": "config.vocab_size"},
        custom_ops={"novel_pair": novel_two_input},
        blocks={"block": block},
        model=[
            *layers[:-1],
            ModelLayer(name="bad_novel", op="novel_pair", inputs=["layers"]),
            layers[-1],
        ],
        components={},
        component_roles={},
    )
    with pytest.raises(ValueError, match="custom op 'novel_pair'"):
        bad_novel_spec._check_model_op_arity()


def test_spec_tree_walker_from_custom_op_ignores_shadow_entry():
    """A leaf calling built-in `linear` gets `declaration is OP_REGISTRY['linear']`
    and `from_custom_op is False` even if a shadowing `CustomOpSpec` with
    `out_key` is injected into `spec.custom_ops`."""
    shadow_with_out_key = CustomOpSpec(**_custom_op_raw(
        shape_kind="axis_replace",
        out_key="out",
        couples_on=[],
    ))
    block = BlockGraph.model_validate(_pydantic_valid_block())
    layers = [ModelLayer.model_validate(layer) for layer in _valid_model_layers(False)]
    spec = ArchSpec.model_construct(
        schema_version="1.0",
        name="walker_shadow_test",
        dims={"d_model": "config.hidden_size", "n_vocab": "config.vocab_size"},
        dim_symbols={},
        view={},
        custom_ops={"linear": shadow_with_out_key},
        blocks={"block": block},
        model=layers,
        model_inputs={},
        checkpoint=None,
        components={},
        component_roles={},
    )
    resolved = SpecLoader().resolve(spec, {"hidden_size": 64, "vocab_size": 128})
    tree = iter_tree(resolved)
    block_leaves = [n for _meta, nodes in tree.blocks for n in nodes if n.op == "linear"]
    assert block_leaves
    for leaf in block_leaves:
        assert leaf.declaration is OP_REGISTRY["linear"]
        assert leaf.from_custom_op is False


def test_validate_shapes_prefers_op_registry_over_shadow_custom_op():
    """`validate._shapes` consumes the materialized `NodeReport.declaration`
    (populated from `SpecTreeWalker` / `resolve_op_declaration` through
    `project_model`). Injecting shadowing `custom_ops` entries for built-in
    `concat`, `add`, and `linear` must not alter shape-consistency or
    dim-map checks, while a genuine novel `custom_op` still flows through."""
    novel_pair = CustomOpSpec(**_custom_op_raw(
        flops="B * s_ctx * d_model",
        signature={
            "a": ["B", "s_ctx", "d_model"],
            "b": ["B", "s_ctx", "d_model"],
        },
        shape_kind="preserve",
        input_rank_is_exact=True,
        formula="y = novel_pair(a, b)",
    ))
    shadow_concat = CustomOpSpec(**_custom_op_raw(
        signature={
            "a": ["B", "s_ctx", "d_model"],
            "b": ["B", "s_ctx", "d_model"],
        },
        shape_kind="broadcast",
    ))
    shadow_add = CustomOpSpec(**_custom_op_raw(
        signature={
            "a": ["B", "s_ctx", "d_model"],
            "b": ["B", "s_ctx", "d_model"],
        },
        shape_kind="preserve",
        input_rank_is_exact=True,
    ))
    shadow_linear = CustomOpSpec(**_custom_op_raw(
        signature={"x": ["B", "s_ctx", "d_model"]},
        shape_kind="preserve",
    ))

    base_spec = ArchSpec(
        name="validate_shapes_shadow_test",
        model_inputs={"input_ids": {"kind": "tokens"}},
        dims={
            "d_model": "config.hidden_size",
            "d_head": "d_model // 2",
            "n_vocab": "config.vocab_size",
        },
        custom_ops={"novel_pair": novel_pair},
        blocks={
            "block": BlockGraph(
                graph={
                    "half_a": GraphNode(
                        op="linear", inputs=["x"], dims={"in": "d_model", "out": "d_head"}
                    ),
                    "half_b": GraphNode(
                        op="linear", inputs=["x"], dims={"in": "d_model", "out": "d_head"}
                    ),
                    "joined": GraphNode(op="concat", inputs=["half_a", "half_b"], axis=-1),
                    "bias": GraphNode(
                        op="parameter_vector", inputs=[], dims={"dim": "d_model"}
                    ),
                    "biased": GraphNode(
                        op="add", inputs=["joined", "bias"], dims={"dim": "d_model"}
                    ),
                    "out": GraphNode(op="novel_pair", inputs=["biased", "x"]),
                },
                outputs=["out"],
            ),
        },
        model=[ModelLayer.model_validate(layer) for layer in _valid_model_layers(False)],
    )
    # Inject shadowing custom_ops bypassing load-time collision rejection.
    spec = base_spec.model_copy(
        update={
            "custom_ops": {
                "concat": shadow_concat,
                "add": shadow_add,
                "linear": shadow_linear,
                "novel_pair": novel_pair,
            }
        }
    )
    resolved = SpecLoader().resolve(
        spec, {"hidden_size": 16, "vocab_size": 32, "torch_dtype": "bfloat16"}
    )
    report = project_model(resolved, batch=1, input_tokens=8)
    leaves = {nr.name: nr for _t, _c, br in report.block_results for nr in br.nodes}

    assert leaves["half_a"].declaration is OP_REGISTRY["linear"]
    assert leaves["joined"].declaration is OP_REGISTRY["concat"]
    assert leaves["biased"].declaration is OP_REGISTRY["add"]
    assert leaves["out"].declaration is novel_pair
    assert _run_shape_consistency_check(resolved, report.block_results) == []
    assert run_dim_map_consistency_check(resolved, report.block_results) == []

    # Built-in `concat` keeps AXIS_CONCAT (shadowing `broadcast` must not silence mismatch).
    bad_concat = replace(leaves["joined"], shape_in=[[1, 8, 8], [1, 4, 8]])
    (concat_finding,) = _run_shape_consistency_check(
        resolved, [("block", 1, SimpleNamespace(nodes=[bad_concat]))]
    )
    assert concat_finding.kind == "concat_dim_mismatch"
    assert _run_shape_consistency_check(
        resolved,
        [("block", 1, SimpleNamespace(nodes=[replace(bad_concat, declaration=shadow_concat)]))],
    ) == []

    # Built-in `add` keeps BROADCAST (shadowing exact `preserve` must not falsely reject).
    unit_add = replace(leaves["biased"], shape_in=[[1, 8, 16], [1, 1, 16]], shape_out=[1, 8, 16])
    assert _run_shape_consistency_check(
        resolved, [("block", 1, SimpleNamespace(nodes=[unit_add]))]
    ) == []
    (shadow_add_finding,) = _run_shape_consistency_check(
        resolved,
        [("block", 1, SimpleNamespace(nodes=[replace(unit_add, declaration=shadow_add)]))],
    )
    assert shadow_add_finding.kind == "axis_extent_mismatch"

    # Built-in `linear` keeps AXIS_REPLACE (shadowing `preserve` would fail dim-map check).
    (shadow_linear_finding,) = run_dim_map_consistency_check(
        resolved,
        [("block", 1, SimpleNamespace(nodes=[replace(leaves["half_a"], declaration=shadow_linear)]))],
    )
    assert shadow_linear_finding.kind == "dim_map_mismatch"

    # Genuine novel `custom_op` still routes through NodeReport.declaration.
    bad_novel = replace(leaves["out"], shape_in=[[1, 8, 16], [1, 2, 16]])
    (novel_finding,) = _run_shape_consistency_check(
        resolved, [("block", 1, SimpleNamespace(nodes=[bad_novel]))]
    )
    assert novel_finding.kind == "axis_extent_mismatch"
    assert "s_ctx" in novel_finding.detail

    # Undeclared / unknown op (`declaration=None`) is skipped cleanly.
    unknown_nr = NodeReport(
        name="u",
        op="nonexistent_op",
        flops=0,
        params=0,
        declaration=None,
        shape_in=[[1, 8, 16], [1, 2, 16]],
        shape_out=[1, 8, 16],
    )
    assert _run_shape_consistency_check(
        resolved, [("block", 1, SimpleNamespace(nodes=[unknown_nr]))]
    ) == []
    assert run_dim_map_consistency_check(
        resolved, [("block", 1, SimpleNamespace(nodes=[unknown_nr]))]
    ) == []


def test_spec_migrate_thread_omitted_inputs_prefers_op_registry():
    """A shadowing `custom_ops: {linear: {shape_kind: source}}` must NOT trick
    `_thread_omitted_inputs` into treating built-in `linear` as a SOURCE op;
    a genuine novel custom op with `shape_kind: source` IS treated as a source."""
    layers = [
        {"name": "embed", "op": "embedding", "boundary_role": "input_embedding"},
        {"name": "proj", "op": "linear"},
        {"name": "novel_src", "op": "novel_table_source"},
    ]
    notes: list[str] = []
    blockers: list[str] = []
    _thread_omitted_inputs(
        layers,
        {
            "linear": {"shape_kind": "source"},
            "novel_table_source": {"shape_kind": "source"},
        },
        notes,
        blockers,
    )
    # Built-in `linear` was NOT treated as SOURCE, so it received threaded input.
    assert layers[1]["inputs"] == ["embed"]
    # Genuine novel custom op with `shape_kind: source` stayed inputless.
    assert "inputs" not in layers[2]


# ---------------------------------------------------------------------------
# 6. End-to-end happy path: legal novel custom_ops through all layers
# ---------------------------------------------------------------------------

def test_novel_custom_op_end_to_end_component_and_model_pipeline(tmp_path):
    """A legal novel `custom_ops` entry passes cleanly through component
    parsing, structure signatures, reuse candidate reading, `SpecLoader`,
    `SpecDocument`, `ArchSpec`, `iter_tree`, and `Program` / `OpRef.resolve`."""
    novel_raw = _custom_op_raw(
        flops="2 * B * s_ctx * d_model",
        params="0",
        signature={"x": ["B", "s_ctx", "d_model"]},
        shape_kind="preserve",
        couples_on=[],
        formula="y = novel_mix(x)",
        description="test-only novel mixer primitive",
    )
    comp_raw = {
        "custom_ops": {"novel_mixer_op": novel_raw},
        "input_kinds": ["activation"], "graph": {
            "mix": {"op": "novel_mixer_op", "in": ["x"]},
        },
        "outputs": ["mix"],
    }
    lib_dir = tmp_path / "components" / "library"
    models_dir = tmp_path / "models"
    lib_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)
    comp_path = lib_dir / "novel_mixer_comp.yaml"
    comp_text = yaml.safe_dump(comp_raw)
    comp_path.write_text(comp_text, encoding="utf-8")

    # Standalone component parsers all accept and preserve the novel custom op.
    parsed = _parse_component_document(comp_raw, str(comp_path))
    assert isinstance(parsed, ComponentDocument)
    assert parsed.name == "novel_mixer_comp"
    assert list(parsed.custom_ops) == ["novel_mixer_op"]
    assert isinstance(parsed.custom_ops["novel_mixer_op"], CustomOpSpec)

    sig = component_structure_signature(comp_text, path=str(comp_path))
    assert len(sig) == 64
    assert sig == component_structure_signature(comp_text, path="draft/novel_mixer_comp.yaml")

    cand_name, cand_graph = read_candidate(str(comp_path))
    assert cand_name == "novel_mixer_comp"
    assert "mix" in cand_graph.graph

    # Model spec referencing both a component custom_op AND a top-level novel custom_op.
    model_novel_raw = _custom_op_raw(
        flops="B * s_ctx * d_model",
        params="0",
        signature={"x": ["B", "s_ctx", "d_model"]},
        shape_kind="preserve",
        couples_on=[],
        formula="y = novel_scale(x)",
        description="test-only model-level novel scale primitive",
    )
    model_raw = {
        "match": {"model_type": ["novel_demo"]},
        "dims": {"d_model": "config.hidden_size", "n_vocab": "config.vocab_size"},
        "model_inputs": {"input_ids": {"kind": "tokens"}},
        "custom_ops": {"novel_scale_op": model_novel_raw},
        "blocks": {
            "block": {
                "input_kinds": ["activation"], "graph": {
                    "mix": {"op": "novel_mixer_comp", "in": ["x"]},
                    "scale": {"op": "novel_scale_op", "in": ["mix"]},
                },
                "outputs": ["scale"],
            },
        },
        "model": _valid_model_layers(use_yaml_in=True),
    }
    model_path = models_dir / "novel_demo.yaml"
    model_path.write_text(yaml.safe_dump(model_raw), encoding="utf-8")

    doc = parse_document(model_raw, str(model_path))
    assert list(doc.custom_ops) == ["novel_scale_op"]

    loader = SpecLoader(base_dir=str(tmp_path))
    spec = loader.load_model_spec(str(model_path))
    assert set(spec.custom_ops) == {"novel_mixer_op", "novel_scale_op"}

    resolved = loader.resolve(spec, {"hidden_size": 64, "vocab_size": 128})
    tree = iter_tree(resolved)
    leaves = {}
    def _collect(nodes):
        for n in nodes:
            leaves[n.op] = n
            _collect(n.children or [])
    for _meta, nodes in tree.blocks:
        _collect(nodes)

    assert leaves["novel_mixer_op"].declaration is spec.custom_ops["novel_mixer_op"]
    assert leaves["novel_scale_op"].declaration is spec.custom_ops["novel_scale_op"]

    prog = Program.of(resolved)
    for op_name in ("novel_mixer_op", "novel_scale_op"):
        ref = OpRef.resolve(op_name, prog)
        assert ref is not None
        assert ref._custom is True
        assert ref._spec is spec.custom_ops[op_name]


def test_check_custom_op_collisions_and_parse_custom_ops_allow_empty_and_novel():
    check_custom_op_collisions(None)
    check_custom_op_collisions({})
    check_custom_op_collisions({"novel_test_op": _custom_op_raw()})

    assert parse_custom_ops(None) == {}
    assert parse_custom_ops({}) == {}
    parsed = parse_custom_ops({"novel_test_op": _custom_op_raw()})
    assert isinstance(parsed["novel_test_op"], CustomOpSpec)
