"""A finding kind the spec-generation prompt teaches must be one a check can
write.

The prompt is where a spec author learns what a validate finding means and how
to repair it, so a kind named there that no check constructs is a word the
author is taught and no producer can write. Read from the two ends: the kinds
the prompt names, against the `kind=` literals the checks build their findings
with.

The case this guards: the rule behind `axis_extent_mismatch` widened from the
axes an op contracts to every axis two of its inputs share, and nothing was red
while the prompt still explained the narrower one — the only reader of that
sentence is another agent, which cannot say it was confused.

Scope is the `*_mismatch` family, which is where the prompt spells kinds out.
Widening it is not free in the other direction: a check may build its kind from
a module constant (`OPEN_KIND`, `SPEC_KIND`, `ENGINE_KIND`, `KIND`), which the
`kind="..."` read below does not see, so a naive widening reds on words that do
have a producer. Closing that gap means the checks declaring their kinds rather
than spelling them at the construction site.
"""
from __future__ import annotations

import re
from pathlib import Path

from backend.spec_worker._prompts import system as _sys

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ROOT / "backend" / "arch" / "validate"


def _produced() -> set[str]:
    return {kind for module in CHECKS.glob("*.py")
            for kind in re.findall(r'kind="([a-z_]+)"', module.read_text())}


def test_every_mismatch_kind_the_prompt_teaches_has_a_producer():
    _sys._load_template.cache_clear()
    prompt = _sys.build_system_prompt()
    taught = set(re.findall(r"`([a-z_]+_mismatch)`", prompt))
    assert taught, "the prompt names no finding kinds"
    assert sorted(taught - _produced()) == []
