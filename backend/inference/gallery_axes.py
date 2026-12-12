"""Emit the Gallery control-bar axes for the React app.

React must not hand-write a second copy of `sweep_grid` presets.
`web/src/gallery/axes.json` is generated from this module; tests pin
the file to `GALLERY_*` / `AUDIT_PARALLEL`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from backend.arch.snapshots import iter_snapshot_ids
from backend.inference.sweep_grid import (
    AUDIT_PARALLEL,
    SPEC_ACCEPTANCE_DEFAULT,
    SPEC_ACCEPTANCE_RATES,
    SPEC_DRAFT_TOKENS,
    GALLERY_GPUS,
    GALLERY_LANDING_GPU,
    GALLERY_LANDING_VENDORS,
    GALLERY_PARALLEL_PRESETS,
)

_WEB_AXES = Path(__file__).resolve().parents[2] / "web" / "src" / "gallery" / "axes.json"


def _preset_label(p: Dict[str, int]) -> str:
    if not p:
        return "Single GPU · TP1"
    if "tp_attention" in p:
        n = int(p["tp_attention"])
        return f"{n}×GPU · TP{n} (attn+dense+expert)"
    ep = int(p.get("ep_moe", 1))
    dp = int(p.get("dp_attention", 1))
    n = max(ep, dp)
    return f"{n}×GPU · TP1/EP{ep}/CP1/DP{dp} (default)"


def _landing_vendors() -> List[str]:
    """The vendors the Gallery opens on, checked against the corpus as the
    axes are written. A vendor named here and not shipped would reach the
    page as a filter that holds nothing — and a filter holding nothing is
    the same state as a reader clearing the filter, so the page would open
    on every vendor and say nothing about the typo. Rejected here instead,
    where the declaration is: the page then needs no intersection of its
    own, and no page-side rule about what an unshipped vendor means."""
    owners = {model_id.split("/", 1)[0].lower() for model_id in iter_snapshot_ids()}
    missing = [v for v in GALLERY_LANDING_VENDORS if v not in owners]
    if missing:
        raise ValueError(
            f"GALLERY_LANDING_VENDORS names {missing}, which the corpus does "
            f"not ship; it must be owner slugs of backend/arch/snapshots")
    return list(GALLERY_LANDING_VENDORS)


def axes_payload() -> Dict[str, Any]:
    presets: List[Dict[str, Any]] = [
        {"label": _preset_label(dict(p)), "value": dict(p)}
        for p in GALLERY_PARALLEL_PRESETS
    ]
    return {
        "landing_gpu": GALLERY_LANDING_GPU,
        "landing_vendors": _landing_vendors(),
        "gpus": list(GALLERY_GPUS),
        "draft_tokens": list(SPEC_DRAFT_TOKENS),
        "acceptance_rates": list(SPEC_ACCEPTANCE_RATES),
        "acceptance_default": SPEC_ACCEPTANCE_DEFAULT,
        "parallel_presets": presets,
        "audit_parallel": AUDIT_PARALLEL.non_default_dict(),
    }


def write_web_axes(path: Path | None = None) -> Path:
    dest = path or _WEB_AXES
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(axes_payload(), indent=2, ensure_ascii=False) + "\n")
    return dest
