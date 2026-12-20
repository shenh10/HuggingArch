#!/usr/bin/env python3
"""Generate or check the Phase 3 blast-radius canary baseline.

The canary harness stays in the test module so the generator and the test
cannot drift.  This script loads that harness, writes its measured report,
and refuses a report that is not either an acceptance result or an explicitly
declared known-sync-debt result.  Expected paths and counts must never be
hand-edited.
"""
from __future__ import annotations

import argparse
import json
import importlib.util
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[1]
HARNESS_PATH = ROOT / "tests" / "meta" / "test_blast_radius_canary.py"
OUTPUT_PATH = ROOT / "tests" / "meta" / "blast_radius_canary_baseline.json"


def _load_harness() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "blast_radius_canary_harness", HARNESS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load canary harness: {HARNESS_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the checked-in generated baseline without writing it",
    )
    arguments = parser.parse_args()
    harness = _load_harness()
    if arguments.check:
        baseline = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        harness.validate_generated_baseline(baseline)
        action = "checked"
    else:
        harness.generate_baseline(OUTPUT_PATH)
        baseline = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        harness.validate_generated_baseline(baseline)
        action = "wrote"

    for concept in sorted(baseline["canaries"]):
        counts = baseline["canaries"][concept]["focused_test_counts"]
        print(
            f"{concept}: {counts['passed']}/{counts['collected']} passed, "
            f"{counts['skipped']} skipped, {counts['failed']} failed"
        )
    for concept, report in sorted(baseline["known_sync_debt"].items()):
        counts = report["focused_test_counts"]
        sync_points = ", ".join(report["forbidden_sync_points"])
        print(
            f"known sync debt {concept}: "
            f"{counts['passed']}/{counts['collected']} passed, "
            f"{counts['skipped']} skipped, {counts['failed']} failed; "
            f"sync points: {sync_points}"
        )
    print(f"{action} {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
