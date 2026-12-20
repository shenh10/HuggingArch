"""StreamSpec dump and round-trip contracts."""
from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.schema.model import ModelLayer, StreamSpec


def test_unset_optional_fields_stay_out_of_the_dump():
    raw = {"edge_kind": "activation"}
    stream = StreamSpec.model_validate(raw)

    dump = stream.model_dump()
    roundtripped = StreamSpec.model_validate(dump)

    assert dump == raw
    assert roundtripped == stream
    assert roundtripped.model_dump() == dump


def test_an_explicit_false_round_trips():
    raw = {"edge_kind": "activation", "carries": False}
    stream = StreamSpec.model_validate(raw)

    dump = stream.model_dump()
    roundtripped = StreamSpec.model_validate(dump)

    assert dump == raw
    assert roundtripped == stream
    assert roundtripped.model_dump() == dump


def test_from_serializes_by_alias_and_does_not_leak_its_python_name():
    raw = {
        "edge_kind": "activation",
        "from": "hidden",
        "before": [0, 3],
        "src": "test",
    }
    stream = StreamSpec.model_validate(raw)

    dump = stream.model_dump()
    roundtripped = StreamSpec.model_validate(dump)

    assert "from_" not in dump
    assert dump["from"] == "hidden"
    assert json.loads(stream.model_dump_json()) == dump
    assert roundtripped == stream
    assert roundtripped.model_dump() == dump


def test_a_nested_stream_dump_uses_the_same_contract():
    raw = {
        "edge_kind": "state",
        "from": "out",
        "after": "every",
        "index": "block",
        "src": "test",
    }
    stream = StreamSpec.model_validate(raw)
    layer = ModelLayer.model_validate({
        "name": "stack",
        "template": "blk",
        "repeat": "2",
        "streams": {"history": raw},
    })

    nested = layer.model_dump()["streams"]["history"]

    assert nested == stream.model_dump()
    assert StreamSpec.model_validate(nested) == stream
