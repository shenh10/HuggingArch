"""Field-for-field contract between rendering's TypedDicts and TypeScript."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, ForwardRef, get_type_hints, is_typeddict

from backend.rendering import projection
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WIRE_TS = PROJECT_ROOT / "web" / "src" / "wire.ts"


TS_NAMES = {
    "AbsorbedParamProjection": "AbsorbedParam",
    "ArchLayerProjection": "ArchLayer",
    "ArchSectionProjection": "ArchSection",
    "ArchSlotProjection": "ArchSlot",
    "ArchStreamCellProjection": "StreamCell",
    "ArchStreamRowProjection": "StreamRow",
    "ArchStreamSourceProjection": "StreamSource",
    "ArchitectureEdgeProjection": "ArchitectureEdge",
    "ArchitectureModelInputProjection": "ArchitectureModelInput",
    "ArchitectureViewProjection": "ArchitectureView",
    "BlockEdgeProjection": "BlockEdge",
    "BlockGraphEntryProjection": "BlockGraphEntry",
    "BlockGraphProjection": "BlockGraph",
    "BlockNodeProjection": "BlockNode",
    "DeclarationCardProjection": "DeclarationCard",
    "DeclarationIdentityProjection": "DeclarationIdentity",
    "DerivedDeclarationProjection": "DerivedDeclaration",
    "DerivedGroupProjection": "DerivedGroup",
    "DerivedGroupsProjection": "DerivedGroups",
    "DerivedHistogramProjection": "DerivedHistogram",
    "KVProjection": "KVMark",
    "KVReadProjection": "KVRead",
    "KVReadTermProjection": "KVReadTerm",
    "KVWriteProjection": "KVWrite",
    "L1BoxProjection": "L1Box",
    "L1Projection": "L1Data",
    "L1TotalsProjection": "L1Totals",
    "ModelConfigAttentionProjection": "ModelConfigAttention",
    "ModelConfigBlockTypeProjection": "ModelConfigBlockType",
    "ModelConfigDimProjection": "ModelConfigDim",
    "ModelConfigFactProjection": "ModelConfigFact",
    "ModelConfigFamilyProjection": "ModelConfigFamily",
    "ModelConfigFfnProjection": "ModelConfigFfn",
    "ModelConfigNormProjection": "ModelConfigNorm",
    "ModelConfigProjection": "ModelConfig",
    "ModelConfigSwaProjection": "ModelConfigSwa",
    "OperandProjection": "Operand",
    "ServingGraphProjection": "ServingGraph",
    "StageProjection": "Stage",
}


def _schema_source(annotation: Any) -> str:
    if isinstance(annotation, ForwardRef):
        return annotation.__forward_arg__
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).replace("typing.", "")


def _parse_annotation(annotation: Any) -> ast.expr:
    return ast.parse(_schema_source(annotation), mode="eval").body


def _called_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _array_ts(element: str) -> str:
    if "|" in element or "<" in element or "[" in element:
        return f"Array<{element}>"
    return f"{element}[]"


def _union_ts(parts: list[str]) -> str:
    unique: list[str] = []
    for part in parts:
        if part not in unique:
            unique.append(part)
    return unique[0] if unique == ["number"] else "|".join(unique)


def _annotation_to_ts(node: ast.expr) -> str:
    if isinstance(node, ast.Constant):
        if node.value is None:
            return "null"
        if isinstance(node.value, str):
            return json.dumps(node.value)
        raise AssertionError(f"unsupported literal annotation: {node.value!r}")
    if isinstance(node, ast.Name):
        names = {
            "bool": "boolean",
            "float": "number",
            "int": "number",
            "str": "string",
            "NoneType": "null",
            "Any": "unknown",
            "object": "unknown",
        }
        if node.id in names:
            return names[node.id]
        return TS_NAMES.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return TS_NAMES.get(node.attr, node.attr)
    if not isinstance(node, ast.Subscript):
        raise AssertionError(f"unsupported annotation node: {ast.dump(node)}")

    constructor = _called_name(node.value)
    if constructor in {"Required", "NotRequired"}:
        return _annotation_to_ts(node.slice)
    if constructor == "Optional":
        return _union_ts([_annotation_to_ts(node.slice), "null"])

    if constructor == "Union":
        if not isinstance(node.slice, ast.Tuple):
            raise AssertionError("Union without an argument tuple")
        return _union_ts([_annotation_to_ts(item) for item in node.slice.elts])

    if constructor == "Literal":
        if not isinstance(node.slice, ast.Tuple):
            raise AssertionError("Literal without an argument tuple")
        return _union_ts([_annotation_to_ts(item) for item in node.slice.elts])

    if constructor == "List":
        return _array_ts(_annotation_to_ts(node.slice))

    if constructor == "Dict":
        if not isinstance(node.slice, ast.Tuple) or len(node.slice.elts) != 2:
            raise AssertionError("Dict annotation is not key/value")
        key, value = node.slice.elts
        return f"Record<{_annotation_to_ts(key)}, {_annotation_to_ts(value)}>"

    if constructor == "Tuple":
        if not isinstance(node.slice, ast.Tuple):
            raise AssertionError("Tuple annotation is not an argument tuple")
        args = node.slice.elts
        if (
            len(args) == 2
            and isinstance(args[1], ast.Constant)
            and args[1].value is Ellipsis
        ):
            return _array_ts(_annotation_to_ts(args[0]))
        return "[" + ", ".join(_annotation_to_ts(item) for item in args) + "]"

    raise AssertionError(f"unsupported annotation constructor: {constructor}")


def _required(annotation: Any, total: bool) -> bool:
    node = _parse_annotation(annotation)
    if not isinstance(node, ast.Subscript):
        return total
    marker = _called_name(node.value)
    if marker == "Required":
        return True
    if marker == "NotRequired":
        return False
    return total


def _normalize_ts(type_text: str) -> str:
    return _canonicalize_ts(re.sub(r"\s+", "", type_text).replace(",]", "]"))


def _resolve_ts_alias(
    type_text: str,
    ts_types: dict[str, tuple[str, Any]],
) -> str:
    """Resolve a top-level TypeScript type alias to its declared union."""
    if type_text in ts_types and ts_types[type_text][0] == "alias":
        return ts_types[type_text][1]
    return type_text


def _split_top_level(type_text: str, separator: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(type_text):
        if char in "<[":
            depth += 1
        elif char in ">]":
            depth -= 1
        elif char == separator and depth == 0:
            parts.append(type_text[start:index])
            start = index + 1
    parts.append(type_text[start:])
    return parts


def _canonicalize_ts(type_text: str) -> str:
    """Canonicalize a TypeScript type so union order cannot fail the wire test."""
    parts = _split_top_level(type_text, "|")
    if len(parts) > 1:
        return "|".join(sorted(_canonicalize_ts(part) for part in parts))
    if type_text.endswith("[]"):
        return _canonicalize_ts(type_text[:-2]) + "[]"
    for prefix in ("Array<", "Record<", "ReadonlyArray<"):
        if type_text.startswith(prefix):
            inner = type_text[len(prefix):-1]
            if prefix == "Record<":
                key, value = _split_top_level(inner, ",")
                return prefix + _canonicalize_ts(key) + "," + _canonicalize_ts(value) + ">"
            return prefix + _canonicalize_ts(inner) + ">"
    return type_text


def _without_comments(source: str) -> str:
    """Remove TypeScript comments without changing string literals."""
    output: list[str] = []
    index = 0
    quote: str | None = None
    escaped = False
    while index < len(source):
        char = source[index]
        if quote is not None:
            output.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            index += 1
            continue
        if char in {'"', "'"}:
            quote = char
            output.append(char)
        elif char == "/" and source[index : index + 2] == "//":
            end = source.find("\n", index)
            index = len(source) if end == -1 else end
            continue
        elif char == "/" and source[index : index + 2] == "/*":
            end = source.find("*/", index + 2)
            index = len(source) if end == -1 else end + 2
            output.append(" ")
            continue
        else:
            output.append(char)
        index += 1
    return "".join(output)


def _closing_brace(source: str, opening: int) -> int:
    depth = 0
    quote: str | None = None
    escaped = False
    for index in range(opening, len(source)):
        char = source[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {'"', "'"}:
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    raise AssertionError("unterminated TypeScript object type")


def _ts_types(source: str) -> dict[str, tuple[str, Any]]:
    types: dict[str, tuple[str, Any]] = {}
    for match in re.finditer(r"export type ([A-Za-z_$][A-Za-z0-9_$]*) =", source):
        name = match.group(1)
        after = match.end()
        while source[after].isspace():
            after += 1
        if source[after] != "{":
            end = source.index(";", after)
            types[name] = ("alias", _normalize_ts(source[after:end]))
            continue
        closing = _closing_brace(source, after)
        body = source[after + 1 : closing]
        properties = _ts_properties(body)
        types[name] = ("object", properties)
    return types


def _ts_properties(body: str) -> dict[str, tuple[bool, str]]:
    parts: list[str] = []
    depth = 0
    quote: str | None = None
    escaped = False
    start = 0
    for index, char in enumerate(body):
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {'"', "'"}:
            quote = char
        elif char in "[{<":
            depth += 1
        elif char in "]}>":
            depth -= 1
        elif char == ";" and depth == 0:
            parts.append(body[start:index])
            start = index + 1
    parts.append(body[start:])

    properties: dict[str, tuple[bool, str]] = {}
    for part in parts:
        if not part.strip():
            continue
        match = re.fullmatch(
            r"\s*([A-Za-z_$][A-Za-z0-9_$]*)(\?)?:\s*(.*?)\s*",
            part,
            re.DOTALL,
        )
        if match is None:
            raise AssertionError(f"cannot parse TypeScript property: {part!r}")
        name, optional, type_text = match.groups()
        properties[name] = (optional is None, _normalize_ts(type_text))
    return properties


def test_frontend_wire_types_match_backend_projection_field_for_field():
    backend = {
        name: value
        for name, value in vars(projection).items()
        if is_typeddict(value)
    }
    backend["BlockGraphProjection"] = projection.BlockGraphProjection
    assert set(backend) == set(TS_NAMES), (
        "update TS_NAMES (and web/src/wire.ts) when rendering adds a projection"
    )

    ts_types = _ts_types(_without_comments(WIRE_TS.read_text()))
    assert set(ts_types) == set(TS_NAMES.values()), (
        "web/src/wire.ts must contain exactly the frontend projection types"
    )

    failures: list[str] = []
    for backend_name in sorted(backend):
        schema = backend[backend_name]
        ts_name = TS_NAMES[backend_name]
        kind, actual = ts_types[ts_name]

        if backend_name == "BlockGraphProjection":
            expected = _annotation_to_ts(_parse_annotation(schema))
            if kind != "alias" or actual != _normalize_ts(expected):
                failures.append(f"{ts_name}: expected {expected}, found {actual}")
            continue

        resolved = get_type_hints(schema)
        total = bool(schema.__total__)

        expected: dict[str, tuple[bool, str]] = {}
        for field, annotation in resolved.items():
            required = _required(schema.__annotations__[field], total)
            expected[field] = (required, _normalize_ts(
                _annotation_to_ts(_parse_annotation(annotation))
            ))

        if kind != "object":
            failures.append(f"{ts_name}: expected an object type")
            continue
        if set(actual) != set(expected):
            failures.append(
                f"{ts_name}: backend fields {sorted(expected)} "
                f"vs TypeScript fields {sorted(actual)}"
            )
        for field in sorted(set(actual) & set(expected)):
            actual_required, actual_type = actual[field]
            expected_required, expected_type = expected[field]
            if actual_required != expected_required:
                failures.append(
                    f"{ts_name}.{field}: required={actual_required}, "
                    f"expected {expected_required}"
                )
            if actual_type != expected_type:
                actual_type = _resolve_ts_alias(actual_type, ts_types)
                if actual_type == expected_type:
                    continue
                failures.append(
                    f"{ts_name}.{field}: type {actual_type}, "
                    f"expected {expected_type}"
                )

    assert not failures, "\n".join(failures)
