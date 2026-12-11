"""`tools.corpus_pins.pins.index_refusals.refusals` refuses a crashed check
rather than silently reporting zero refusals."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.corpus_pins.corpus import CorpusModel
from tools.corpus_pins.pins.index_refusals import refusals


def test_refusals_raises_when_a_validate_check_crashes(monkeypatch):
    """When `_guarded` turns an exception into `checks.crashed`, `refusals()`
    must raise instead of returning an empty count that only a loose floor
    could notice."""
    import backend.arch.validate._orchestrator as orch

    monkeypatch.setattr(
        orch, "validate",
        lambda _model_id: {
            "valid": False,
            "checks": {
                "ran": ["dim-map consistency check"],
                "skipped": [],
                "crashed": ["dim-map consistency check"],
            },
        },
    )
    with pytest.raises(RuntimeError, match="dim-map consistency check"):
        refusals(CorpusModel("fake-org__Fake-Model"))


def test_refusals_raises_when_validate_aborts_before_checks(monkeypatch):
    """An early validate failure returns no `checks` dict at all; that must
    also raise instead of reporting zero refusals."""
    import backend.arch.validate._orchestrator as orch

    monkeypatch.setattr(
        orch, "validate",
        lambda _model_id: {"valid": False, "errors": ["No spec matched"]},
    )
    with pytest.raises(RuntimeError, match="did not complete checks"):
        refusals(CorpusModel("fake-org__Fake-Model"))


def test_refusals_succeeds_when_no_check_crashed(monkeypatch):
    import backend.arch.validate._orchestrator as orch

    monkeypatch.setattr(
        orch, "validate",
        lambda _model_id: {
            "valid": True,
            "checks": {
                "ran": ["dim-map consistency check"],
                "skipped": [],
                "crashed": [],
            },
        },
    )
    assert refusals(CorpusModel("fake-org__Fake-Model")) == {}
