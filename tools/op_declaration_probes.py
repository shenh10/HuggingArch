"""Re-derive, from the frozen corpus, the measurements behind the op-name
declarations — each one by a route the declaration does not take.

A claim like "`conv1d` is a named submodule in every forward that has one",
or "no fold law on a view op moves a number", cannot be checked by reading
the field that states it: the field IS the claim. Each probe here answers
the same question off a different source — the frozen `forward_source` text
in the snapshots, or a second engine run with one declaration mutated — and
prints what it found, so a reviewer can re-run the number instead of taking
it on report.

These PRINT; they assert nothing. A property that should hold forever
belongs in a test, and those live in `tests/meta/test_op_name_tables.py` and
`tests/backend/arch/test_op_names.py`. What is here is the evidence under a
one-time judgement, kept runnable because the judgement is only as good as
the measurement beneath it.

    uv run --no-sync python -m tools.op_declaration_probes forward-form conv1d
    uv run --no-sync python -m tools.op_declaration_probes forward-form rope
    uv run --no-sync python -m tools.op_declaration_probes fold-laws [--derive [--within-bound]]
    uv run --no-sync python -m tools.op_declaration_probes structural-warnings
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.corpus_pins.corpus import Corpus, CorpusModel, shared_loader


def _modeling_text(model: CorpusModel) -> str:
    """Every modeling file frozen with this snapshot, concatenated — the
    same text the structural comparator reads its forward out of."""
    files = (model.payload.get("forward_source") or {}).get("files") or []
    return "\n".join(f["text"] for f in files)


def _spec_ops(model: CorpusModel) -> Set[str]:
    """The ops this model's spec walks, read off the one expansion."""
    from backend.arch.spec_tree.build import iter_tree

    tree = iter_tree(model.resolved(shared_loader()))
    found: Set[str] = set()

    def walk(nodes: Any) -> None:
        for node in nodes:
            if node.op:
                found.add(node.op)
            walk(node.children or ())

    walk(tree.top_level)
    for _meta, roots in tree.blocks:
        walk(roots)
    return found


def forward_form(op: str) -> int:
    """How each corpus forward WRITES this op: as a named `self.<name>(...)`
    submodule, or as an inline expression / free function.

    `OpSpec.inline_in_forward` states this per OP. Measured here per (model,
    op), which is the granularity the fact really has: where the two columns
    disagree across models, the declaration is a prior standing in for a
    per-model derivation, and for the models in the minority the comparator
    either hunts for a call no forward writes or drops a node it could have
    compared.
    """
    from backend.arch.ops import OP_REGISTRY

    named = re.compile(r"self\.[A-Za-z0-9_.]*" + re.escape(op)
                       + r"[A-Za-z0-9_]*\s*\(")
    # A free function reaching the same kernel: `F.conv1d(...)`,
    # `causal_conv1d_fn(...)`, `apply_rotary_pos_emb(...)`.
    free = re.compile(r"(?<![\w.])[A-Za-z_][A-Za-z0-9_]*" + re.escape(op)
                      + r"[A-Za-z0-9_]*\s*\(")
    spec = OP_REGISTRY[op]
    print(f"op {op!r}: inline_in_forward={spec.inline_in_forward}, "
          f"has_forward_submodule={spec.has_forward_submodule()}")
    # Denominator: the models whose SPEC WALKS the op. Not the models whose
    # modeling source merely mentions it — a model can ship a mixer class it
    # never instantiates for this checkpoint, and the comparator only ever
    # asks the question for nodes a spec actually has.
    rows: List[Tuple[str, bool, bool]] = []
    for model in Corpus.models():
        if op not in _spec_ops(model):
            continue
        text = _modeling_text(model)
        rows.append((model.model_id, bool(named.search(text)),
                     bool(free.search(text))))
    print(f"{len(rows)} corpus models whose SPEC walks it:")
    for model_id, has_named, has_free in rows:
        print(f"  {'self.<name>(' if has_named else '            '}"
              f"  {'free fn(' if has_free else '        '}  {model_id}")
    print(f"  written as a named submodule somewhere in the modeling "
          f"source: {sum(1 for _, has_named, _ in rows if has_named)}"
          f"/{len(rows)}")
    return 0


#: What the fold-law probe walks. A deferred reduction can only show up
#: where the layout reduces across ranks in more than one place, so: dense
#: TP, MLA + EP, a linear-attention mixer, and a small MoE.
_FOLD_CASES: Tuple[Tuple[str, Dict[str, int]], ...] = (
    ("meta-llama__Llama-3.2-3B", dict(tp_attention=8, tp_dense_ffn=8)),
    ("deepseek-ai__DeepSeek-V4-Flash", dict(tp_attention=8, ep_moe=8)),
    ("Qwen__Qwen3.8-Flash-Next", dict(tp_attention=8, ep_moe=8)),
    ("zai-org__GLM-5.3-Flash", dict(tp_attention=8, ep_moe=8)),
    ("stepfun-ai__Step-3.7-Flash", dict(tp_attention=8, tp_dense_ffn=8)),
    ("openai__gpt-oss-20b", dict(tp_attention=4, tp_dense_ffn=4)),
)


def _redistributions() -> Dict[str, List[Tuple[str, ...]]]:
    """`{model:phase: [one row per redistribution]}` — where a Partial met a
    requirement it could not satisfy, and which collectives paid for it.

    This is the only place a passthrough law can show: a law that holds lets
    the Partial travel further, so a row moves to a later node or disappears.
    """
    from backend.inference.parallel_config import ParallelConfig
    from backend.inference.step_eval import evaluate_step

    out: Dict[str, List[Tuple[str, ...]]] = {}
    for stem, parallel in _FOLD_CASES:
        model = CorpusModel(stem)
        if not model.path.exists():
            out[stem] = [("absent",)]
            continue
        resolved = model.resolved(shared_loader())
        for phase in ("prefill", "decode"):
            step = evaluate_step(resolved, ParallelConfig(**parallel),
                                 phase=phase, batch=1, input_tokens=1024,
                                 output_tokens=0)
            out[f"{stem}:{phase}"] = sorted(
                (str(row.node), str(row.input_index), str(row.site),
                 str(row.arrived), str(row.required),
                 str(list(row.collectives or ())))
                for row in (step.analysis.redistributes or ()))
    return out


def fold_laws(derive: bool, within_bound: bool) -> int:
    """Every redistribution the corpus slice performs — with the laws as
    shipped, with one given to every view op (`--derive`), or to every view
    the registry's upper bound would admit (`--derive --within-bound`: not
    a copier, not a cache-stream marker).

    `HOMOMORPHISM_REGISTRY` names five views, one at a time. Deriving the
    set from `is_view_op` instead would add seven more, and two of those
    (`shift`, `pad_rows`) write a value their input never supplied, which is
    exactly where `Σ_r f(x_r) = f(Σ_r x_r)` breaks.

    Run it BOTH WAYS, each in its own process, and diff the output:

        for d in "" --derive; do
          uv run --no-sync python -m tools.op_declaration_probes \\
            fold-laws $d > /tmp/fold$d.json; done
        diff /tmp/fold.json /tmp/fold--derive.json

    Two processes, not one with the registry mutated in between, because a
    walk is memoized per resolution: the second pass inside one process can
    read the first pass's answer and show no change for that reason alone.
    This is the concrete form of "running the first route a second time is
    not an oracle" — the in-process version LOOKS like two measurements and
    is one, and its failure mode is the answer you were hoping for. Hence
    the flag plus a diff of two files, rather than a function that returns
    `before, after`.

    An identical diff means the seven laws are UNOBSERVABLE on this corpus,
    which is a reason not to add them rather than evidence that adding them
    is safe.
    """
    from backend.arch.layout import foldlaw
    from backend.arch.ops import OP_REGISTRY

    extra = sorted(
        name for name, spec in OP_REGISTRY.items()
        if spec.is_view_op and name not in foldlaw.HOMOMORPHISM_REGISTRY
        and not (within_bound
                 and (spec.repeats_input or spec.kv_stream_marker)))
    if derive:
        for name in extra:
            foldlaw.HOMOMORPHISM_REGISTRY[name] = foldlaw._view_law(name)
    print(json.dumps({
        "views with a law": sorted(
            name for name in foldlaw.HOMOMORPHISM_REGISTRY
            if OP_REGISTRY[name].is_view_op),
        "views a derived form adds": extra,
        "derived": derive,
        "within bound": within_bound,
        "redistributions": _redistributions(),
    }, indent=1, default=str, sort_keys=True))
    return 0


def structural_warnings() -> int:
    """The structural comparator's forward-source warnings over every frozen
    snapshot — what an `inline_in_forward` correction moves.

    A value that wrongly says "inline" CLOSES the comparison on those nodes
    instead of opening a wrong one, so correcting it to "named submodule"
    can only add warnings. It adds none over this corpus, which is why the
    conv1d fix is reported as a gate that was shut rather than a number that
    was wrong.
    """
    from backend.arch.validate._structural import _run_structural_checks

    total = 0
    walked = 0
    per_model: Dict[str, int] = {}
    for model in Corpus.models():
        warnings = _run_structural_checks(
            model.model_id, model.resolved(shared_loader())) or ()
        per_model[model.stem] = len(warnings)
        total += len(warnings)
        walked += 1
    for stem, count in sorted(per_model.items()):
        if count:
            print(f"  {count:3d}  {stem}")
    print(f"{total} structural warnings over {walked} snapshots")
    return 0


def main(argv: List[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    name, rest = argv[0], argv[1:]
    if name == "forward-form":
        if not rest:
            print("forward-form needs an op name")
            return 2
        return forward_form(rest[0])
    if name == "fold-laws":
        return fold_laws("--derive" in rest, "--within-bound" in rest)
    if name == "structural-warnings":
        return structural_warnings()
    print(f"unknown probe {name!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
