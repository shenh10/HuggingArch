"""A conservative structural identity for component YAML documents.

The signature deliberately includes every field that can change evaluation or
reference resolution and excludes only prose (`description`; YAML comments are
not represented after parsing). It is used to decide whether two same-named
components are interchangeable, so a formatting-only change must not look like
a conflict and a changed dim binding must.
"""
from __future__ import annotations

from backend.arch.yaml_load import load_yaml
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import yaml

from backend.arch.spec_parsing import parse_component_source


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def component_structure_signature(text: str, *, path: str = "<component>") -> str:
    """Return a stable SHA-256 identity for one component document.

    Parsing through ``parse_component_source`` enforces the exact same shell,
    ``custom_ops`` ownership, and ``BlockGraph`` validation the loader uses.
    Invalid candidates therefore raise; callers treat them as repairable data
    errors, never as “structurally different but usable” documents.
    """
    try:
        raw = load_yaml(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: component YAML is not parseable: {exc}") from exc
    doc = parse_component_source(raw, identity=Path(path).stem)
    payload: Dict[str, Any] = {
        "component": doc.graph.model_dump(mode="json", exclude={"description"}),
        "custom_ops": {
            str(name): spec.model_dump(mode="json")
            for name, spec in doc.custom_ops.items()
        },
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()
