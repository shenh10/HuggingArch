"""The schema prompt is checked against the schema it teaches.

Three boundaries matter:
  • registry tables are generated from the registries that own a vocabulary;
  • hand-written field inventories still name the Pydantic authoring schema;
  • hand-written YAML examples parse and honour closed edge-kind contracts.

The tests deliberately read the schema through Pydantic and the registry
builders. They do not keep a second list of expected fields or enums.
"""
from __future__ import annotations

import re
import typing
from pathlib import Path

import yaml

from backend.arch.cache_families import all_families, slot_kinds
from backend.arch.document import SpecDocument
from backend.arch.ops_base import (
    AXIS_USE_CATEGORIES,
    EDGE_KIND_VOCABULARY,
    INPUT_ROLES,
    INPUT_USAGE_VOCABULARY,
)
from backend.arch.ops import OP_REGISTRY
from backend.arch.ops_registry import stripped_op_names
from backend.arch.quant_schemes import QUANT_SCHEMES, SCHEME_NONE
from backend.arch.roles import all_roles
from backend.arch.schema import BlockGraph, CustomOpSpec, GraphNode, ModelLayer
from backend.arch.spec_parsing import parse_custom_ops
from backend.spec_worker._prompts import components as prompt_components
from backend.spec_worker._prompts import system as prompt_system


TEMPLATE = Path(prompt_system.__file__).resolve().parent / "templates" / "schema.md"
TEMPLATE_TEXT = TEMPLATE.read_text(encoding="utf-8")
YAML_BLOCKS = re.findall(r"```yaml\n(.*?)```", TEMPLATE_TEXT, re.S)


def _code_spans(text: str) -> set[str]:
    return set(re.findall(r"`([^`]+)`", text))


def _table_first_cells(table: str) -> set[str]:
    cells = set()
    for line in table.splitlines():
        if not line.startswith("| `"):
            continue
        match = re.search(r"`([^`]+)`", line)
        if match:
            cells.add(match.group(1))
    return cells


def _literal_values(model) -> set[str]:
    def read(annotation) -> set[str]:
        origin = typing.get_origin(annotation)
        if origin is typing.Literal:
            return {v for v in typing.get_args(annotation) if isinstance(v, str)}
        args = typing.get_args(annotation)
        if not args:
            return set()
        return set().union(*(read(arg) for arg in args))

    return set().union(*(read(field.annotation)
                         for field in model.model_fields.values()))


def _authored_fields(model, *, skip: frozenset[str] = frozenset()) -> set[str]:
    return {
        name for name, field in model.model_fields.items()
        if name not in skip
        and not (field.json_schema_extra or {}).get("loader_derived")
    }


def test_the_top_level_example_names_every_authoring_field():
    example = yaml.safe_load(YAML_BLOCKS[0])
    assert isinstance(example, dict)
    assert set(example) == set(SpecDocument.model_fields)


def test_the_custom_op_inventory_names_every_authoring_field():
    prompt = prompt_system.schema_doc()
    start = prompt.index("The complete `custom_ops` entry key set")
    end = prompt.index("Rules for custom_ops:", start)
    listed = _code_spans(prompt[start:end]) - {"custom_ops"}
    assert listed == set(CustomOpSpec.model_fields)


def test_the_component_inventory_names_every_authoring_field():
    prompt = prompt_system.schema_doc()
    start = prompt.index("The loader's complete authored block/component key set")
    end = prompt.index("`decode_variant` names", start)
    listed = _code_spans(prompt[start:end])
    expected = _authored_fields(BlockGraph) | {"custom_ops"}
    assert listed == expected


def test_author_facing_model_and_node_fields_reach_the_prompt():
    prompt = prompt_system.build_system_prompt()
    missing = []
    for model, skip in (
        (ModelLayer, frozenset({"assignments"})),
        (GraphNode, frozenset()),
        (CustomOpSpec, frozenset()),
    ):
        for name in _authored_fields(model, skip=skip):
            yaml_name = name[:-1] if name.endswith("_") else name
            if f"`{yaml_name}`" not in prompt and f"{yaml_name}:" not in prompt:
                missing.append(f"{model.__name__}.{name}")
    assert missing == []


def test_model_and_component_literals_reach_the_prompt():
    prompt = prompt_system.build_system_prompt()
    values = _literal_values(ModelLayer) | _literal_values(BlockGraph)
    missing = sorted(
        value for value in values
        if not re.search(rf"\b{re.escape(value)}\b", prompt)
    )
    assert missing == []


def test_generated_registry_tables_cover_their_sources():
    tables = prompt_components.schema_registry_tables()

    assert _table_first_cells(tables["{roles_table}"]) == set(all_roles())
    assert _table_first_cells(tables["{cache_families_table}"]) \
        == set(all_families())
    assert _table_first_cells(tables["{cache_slot_kinds_table}"]) \
        - {"node:", "state:"} == set(slot_kinds())
    assert _code_spans(tables["{yaml_shape_kinds}"]) \
        == set(CustomOpSpec.__private_attributes__["_YAML_SHAPE_KINDS"].default)
    assert _code_spans(tables["{input_roles}"]) \
        == {role.key for role in INPUT_ROLES}
    assert _code_spans(tables["{input_usages}"]) \
        == set(INPUT_USAGE_VOCABULARY)
    assert _code_spans(tables["{edge_kinds}"]) \
        == set(EDGE_KIND_VOCABULARY)
    assert _code_spans(tables["{axis_use_categories}"]) \
        == set(AXIS_USE_CATEGORIES)
    assert _table_first_cells(tables["{quant_schemes_table}"]) \
        == {SCHEME_NONE.name, *QUANT_SCHEMES}


def test_the_primitive_op_table_covers_the_registry_and_its_ports():
    ops_doc = prompt_components.build_primitive_ops_doc()
    rows = {}
    for row in ops_doc.splitlines():
        if not row.startswith("| ") or row.startswith("| Op "):
            continue
        cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", row)[1:-1]]
        rows[cells[0]] = cells
    assert set(rows) == set(OP_REGISTRY) - set(stripped_op_names())

    for name, spec in OP_REGISTRY.items():
        if name in stripped_op_names():
            continue
        outputs = rows[name][5]
        expected = ["out", *spec.secondary_outputs]
        assert outputs == ", ".join(expected) + (
            " (multi-output: ref as `<node>.<port>`)"
            if spec.secondary_outputs else ""
        )


def test_registry_placeholders_are_generated_into_the_schema_prompt():
    prompt_system._load_template.cache_clear()
    tables = prompt_components.schema_registry_tables()
    for placeholder in tables:
        assert placeholder in TEMPLATE_TEXT

    prompt = prompt_system.schema_doc()
    assert all(placeholder not in prompt for placeholder in tables)
    assert prompt in prompt_system.build_system_prompt()


def test_prompt_yaml_examples_parse():
    errors = []
    for index, block in enumerate(YAML_BLOCKS, start=1):
        try:
            yaml.safe_load(block)
        except yaml.YAMLError as exc:
            errors.append(f"block {index}: {exc}")
    assert errors == []


def test_every_prompt_stream_example_declares_a_closed_edge_kind():
    def stream_errors(value, path: str) -> list[str]:
        if not isinstance(value, dict):
            return []
        errors = []
        streams = value.get("streams")
        if isinstance(streams, dict):
            for name, declaration in streams.items():
                if not isinstance(declaration, dict):
                    errors.append(f"{path}.{name}: not a mapping")
                elif declaration.get("edge_kind") not in EDGE_KIND_VOCABULARY:
                    errors.append(
                        f"{path}.{name}: edge_kind="
                        f"{declaration.get('edge_kind')!r}")
        for key, child in value.items():
            if key != "streams":
                errors.extend(stream_errors(child, f"{path}.{key}"))
        return errors

    errors = []
    for index, block in enumerate(YAML_BLOCKS, start=1):
        parsed = yaml.safe_load(block)
        errors.extend(
            f"block {index}: {error}"
            for error in stream_errors(parsed, "")
        )
    assert errors == []


def test_the_prompt_teaches_the_formal_kind_guard():
    """The prompt may not reintroduce the unstated-formal hole the loader
    refuses: partial-prefix advice would teach authors the old contract."""
    prompt = prompt_system.schema_doc()
    assert "must state every formal's kind" in prompt
    assert "non-empty prefix" not in prompt


def test_custom_op_examples_parse_through_the_real_entry_point():
    examples = []
    for block in YAML_BLOCKS:
        parsed = yaml.safe_load(block)
        custom_ops = parsed.get("custom_ops") if isinstance(parsed, dict) else None
        if (
            isinstance(custom_ops, dict)
            and custom_ops
            and all(isinstance(declaration, dict)
                    for declaration in custom_ops.values())
        ):
            examples.append(custom_ops)
    assert examples
    for custom_ops in examples:
        parse_custom_ops(custom_ops)
