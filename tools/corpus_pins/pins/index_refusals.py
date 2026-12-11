"""P7: the nodes whose op templates do not describe them (index-signature
refusals), per model.

`shape_in` is an einsum signature, and `IndexSignature` labels every axis of
every input and the output. When no template of an op fits a node at the rank
it is applied, the signature is refused and the caller falls back to
positional dispatch. Each refusal belongs to a family `op@rank`. A family is
explained when another model already brings the same family; an unexplained
family needs a person's note (decision D4).

The file keeps `{stem: {count, families, note}}`. The test holds each model
at or under its count and the corpus total within 20 of the sum.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Tuple

from tools.corpus_pins.corpus import CorpusModel
from tools.corpus_pins.pin import Doc, JsonMapPin, Row, Scope

#: how far under the pinned total the corpus may fall before the pins must
#: be lowered, so an improvement cannot drift back unnoticed
SLACK = 20


def family(op: str, rank: int) -> str:
    return f"{op}@{rank}"


def refusals_in_block_results(block_results: Any) -> Dict[str, int]:
    """Count index-signature template refusals across projected block results.

    Walks the exact leaf sequence `run_dim_map_consistency_check` inspects
    (`iter_dim_map_leaves`) and queries `axis_propagation.template_refused`
    directly — no monkey-patching of `dim_map`, no duplicated private
    dispatch, and no `_guarded` wrapper that could swallow an exception into
    a zero count."""
    from backend.arch.axis_propagation import template_refused
    from backend.arch.validate import iter_dim_map_leaves

    counts: collections.Counter = collections.Counter()
    for _parent, nr, _raw_ins, _raw_out, ins, out, node in iter_dim_map_leaves(
        block_results
    ):
        in_ranks = tuple(len(s) for s in ins)
        if template_refused(nr.declaration, node, len(out), in_ranks):
            counts[family(nr.op, len(out))] += 1
    return dict(sorted(counts.items()))


def refusals(model: CorpusModel) -> Dict[str, int]:
    """`{family: count}` for one model, measured directly on its checkpoint
    projection. Any error during resolution, projection, or template matching
    propagates directly instead of being masked by unrelated validate checks."""
    from backend.arch.eval.projection import project_model

    resolved = model.resolved()
    report = project_model(resolved, checkpoint=True)
    return refusals_in_block_results(report.block_results)


def unexplained(families: Dict[str, int], known: Iterator[str]) -> List[str]:
    """The families no other model already brings."""
    seen = set(known)
    return [fam for fam in families if fam not in seen]


@dataclass(frozen=True)
class IndexRefusalsPin(JsonMapPin):
    def measure(self, model: CorpusModel) -> Row:
        families = refusals(model)
        return {model.stem: {"count": sum(families.values()), "families": families,
                             "note": ""}}

    def value_matches(self, recorded: Any, measured: Any) -> bool:
        """As the test holds it: at or under the model's pinned count."""
        return measured["count"] <= recorded["count"]

    def totals(self, doc: Doc) -> Tuple[int, int]:
        """(pinned sum, floor): the corpus total may not exceed the sum nor
        fall more than `SLACK` under it."""
        pinned = sum(entry["count"] for entry in doc.values())
        return pinned, pinned - SLACK


INDEX_REFUSALS = IndexRefusalsPin(
    id="P7",
    title="index-signature refusals",
    scope=Scope.REQUIRED,
    artifact="tests/golden/pins/index_refusals.json",
    owner_tests=(
        "tests/backend/arch/test_index_signature_coverage.py::"
        "TestIndexSignatureCoverage::test_the_templates_still_describe_what_they_did",
    ),
    waits_on=("G4",),
)
