"""A spec declares the dim symbols it introduces (`dim_symbols:`).

The rows have dims.yaml's fields and pass the constructor dims.yaml is loaded
with. Local symbols are never installed into process-global state: they are
validated on load and bound only to the current thread/task via
`dims.local_symbols_context` / `dims.spec_scope` while that spec resolves,
walks, or projects per-rank geometry.
"""
from __future__ import annotations

import gc
import json
import threading
from pathlib import Path

import pytest

from backend.arch import dims
from backend.arch import loader as loader_mod
from backend.arch.eval.transforms import tp_divides
from backend.arch.layout.persistent import physical_weight_leaves
from backend.arch.loader import SpecLoader
from backend.fingerprint import spec_fingerprint
from backend.inference.parallel_config import ParallelConfig
from backend.inference.step_eval import evaluate_step

ARCH = Path(__file__).resolve().parents[3] / "backend" / "arch"
CONFIG = json.loads(
    (ARCH / "snapshots" / "meta-llama__Llama-3.2-1B.json").read_text())["config"]

ROWS = {
    "n_test_rows": {"kind": "vocab", "shardable_by": ["attention"],
                    "group": "per_arch_one_offs",
                    "meaning": "Rows of a test lookup table."},
    "d_test_width": {"kind": "whole", "group": "per_arch_one_offs",
                     "meaning": "Width of one test table row."},
}

_DECLARATION = """
dim_symbols:
  n_test_rows:
    kind: {kind}
{shardable}    group: per_arch_one_offs
    meaning: {meaning}
  d_test_width:
    kind: whole
    group: per_arch_one_offs
    meaning: Width of one test table row.
"""


def _model(model_id: str, *, declare: bool = True, kind: str = "vocab",
           meaning: str = "Rows of a test lookup table.") -> str:
    text = (ARCH / "models" / "llama.yaml").read_text()
    shardable = "    shardable_by: [attention]\n" if kind != "whole" else ""
    head = f"match:\n  model_id: [{model_id}]\n"
    if declare:
        head += _DECLARATION.format(kind=kind, shardable=shardable,
                                    meaning=meaning)
    text = text.replace("match:\n  model_type: [llama]\n", head)
    text = text.replace(
        "  s_max: config.max_position_embeddings\n",
        "  s_max: config.max_position_embeddings\n"
        '  n_test_rows: "1024"\n  d_test_width: "64"\n')
    return text.replace(
        "  - { name: norm, op: rmsnorm,",
        "  - { name: test_table, op: embedding, inputs: [input_ids], dims: { n_vocab: n_test_rows, "
        "d_model: d_test_width }, weight_axes: [{ world: attention, parts: "
        "n_test_rows, fit: pad }, { replicated: true }] }\n"
        "  - { name: norm, op: rmsnorm,")


def _overlay(tmp_path: Path, **models: str) -> Path:
    root = tmp_path / "models"
    root.mkdir(parents=True, exist_ok=True)
    for stem, text in models.items():
        (root / f"{stem}.yaml").write_text(text)
    return root


@pytest.fixture(autouse=True)
def _no_leaked_layers():
    yield
    gc.collect()
    assert "n_test_rows" not in dims.symbols()


# -- the rows ----------------------------------------------------------------

def test_a_row_is_checked_by_the_registry_constructor():
    with pytest.raises(ValueError, match=r"dim_symbols\.n_x: .*worlds: \["):
        dims.local_symbols({"n_x": {"kind": "head_count",
                                    "shardable_by": ["nowhere"],
                                    "group": "per_arch_one_offs",
                                    "meaning": "x"}})
    with pytest.raises(ValueError, match=r"groups: \["):
        dims.local_symbols({"n_x": {"kind": "whole", "group": "nope",
                                    "meaning": "x"}})
    with pytest.raises(ValueError, match="kind 'count'"):
        dims.local_symbols({"n_x": {"kind": "count", "group": "per_arch_one_offs",
                                    "meaning": "x"}})


def test_a_registered_name_is_refused_with_its_meaning():
    with pytest.raises(ValueError, match=r"'n_vocab' is registered.*Vocab size"):
        dims.local_symbols({"n_vocab": dict(ROWS["d_test_width"])})


def test_rows_say_nothing_the_engine_or_promotion_writes():
    for field in ("used_by", "engine_supplied"):
        with pytest.raises(ValueError, match="remove"):
            dims.local_symbols({"n_x": {**ROWS["d_test_width"], field: "x"}})


def test_a_derivation_names_only_known_symbols():
    dims.local_symbols({"n_x": {**ROWS["d_test_width"],
                                "derived": "n_layers * d_test_width"},
                        "d_test_width": ROWS["d_test_width"]})
    with pytest.raises(ValueError, match=r"\['n_nowhere'\]"):
        dims.local_symbols({"n_x": {**ROWS["d_test_width"],
                                    "derived": "n_nowhere + 1"}})


def test_a_row_is_derived_or_defaulted_never_both():
    """`derived:` is a name no spec writes, derived again in every frame;
    `default:` fills a name a spec may write. A row saying both would leave
    the loader's refusal and the frame's re-derivation to disagree about it —
    in dims.yaml (the constructor) and in a spec's own rows alike."""
    with pytest.raises(ValueError, match="both `derived:` and `default:`"):
        dims.DimSymbol(name="n_x", kind="whole", group="per_arch_one_offs",
                       meaning="x", derived="n_layers", default="1")
    with pytest.raises(ValueError, match="both `derived:` and `default:`"):
        dims.local_symbols({"n_x": {**ROWS["d_test_width"],
                                    "derived": "n_layers", "default": "1"}})
    for field in ("derived", "default"):
        assert getattr(dims.local_symbols(
            {"n_x": {**ROWS["d_test_width"], field: "n_layers"}})["n_x"],
            field) == "n_layers"


def test_a_name_a_law_cannot_read_as_an_axis_is_refused():
    with pytest.raises(ValueError, match="not usable as an axis name"):
        dims.local_symbols({"beta": dict(ROWS["d_test_width"])})


# -- context-local scopes ----------------------------------------------------

def test_a_local_scope_is_context_local_and_leaves_the_base_alone():
    misses = dims._load_base.cache_info().misses
    labels = dims.world_by_label()
    with dims.local_symbols_context(ROWS, owner="a"):
        assert dims.get("n_test_rows").shardable_by == ("attention",)
        assert "n_test_rows" in tp_divides()   # read after import, sees it
        assert "n_test_rows" not in dims.registered_for(None)
        assert "n_test_rows" in dims.registered_for(ROWS)
        assert "n_test_rows" not in dims.meanings()
        assert "n_test_rows" not in dims.render_markdown()
        assert dims.world_by_label() is labels
    assert dims._load_base.cache_info().misses == misses
    assert dims.get("n_test_rows") is None


def test_conflicting_local_declarations_are_isolated_across_threads():
    """Two threads may bind the same local symbol name to different kinds
    concurrently without blocking, colliding, or leaking globally."""
    outcomes: list = []
    barrier = threading.Barrier(8)

    def run_thread(i: int) -> None:
        row = (ROWS["n_test_rows"] if i % 2 else
               {"kind": "whole", "group": "per_arch_one_offs", "meaning": "w"})
        with dims.local_symbols_context({"n_test_rows": row}, owner=str(i)):
            barrier.wait()
            seen = dims.get("n_test_rows")
            outcomes.append((row["kind"], seen.kind if seen else None))

    threads = [threading.Thread(target=run_thread, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(outcomes) == 8
    assert all(expected == actual for expected, actual in outcomes)
    assert dims.get("n_test_rows") is None


def test_nested_local_context_sees_only_its_own_layer():
    with dims.local_symbols_context(ROWS, owner="outer"):
        assert dims.get("n_test_rows") is not None
        with dims.local_symbols_context(
                {"n_context_isolated": dict(ROWS["d_test_width"])},
                owner="inner") as table:
            assert "n_test_rows" not in table
            assert "n_context_isolated" in table
            assert dims.get("n_context_isolated") is not None
            assert dims.get("n_test_rows") is None
        with dims.local_symbols_context({}, owner="empty") as table:
            assert "n_test_rows" not in table
            assert dims.get("n_test_rows") is None
        assert dims.get("n_test_rows") is not None
        assert dims.get("n_context_isolated") is None
    assert dims.get("n_test_rows") is None
    assert dims.get("n_context_isolated") is None


# -- through the loader -------------------------------------------------------

def test_a_declared_symbol_shards_as_its_row_says(tmp_path):
    root = _overlay(tmp_path, test__a=_model("test/a"))
    loader = SpecLoader(overlay_model_dirs=[str(root)])
    resolved = loader.resolve(loader.get("test__a"), CONFIG)

    def table_bytes(tp: int) -> int:
        analysis = evaluate_step(
            resolved, ParallelConfig(tp_attention=tp, tp_dense_ffn=tp,
                                     tp_moe_expert=tp),
            phase="prefill", batch=1, input_tokens=16, output_tokens=0).analysis
        leaves = physical_weight_leaves(analysis)
        uid = next(n.uid for n in analysis.program.nodes()
                   if n.name == "test_table")
        return leaves[uid].resident_data_bytes_per_rank

    assert table_bytes(1) == 1024 * 64 * 2
    assert table_bytes(2) == table_bytes(1) // 2


def test_a_spec_cannot_bind_another_specs_symbol(tmp_path):
    root = _overlay(tmp_path, test__a=_model("test/a"), test__b=_model("test/b", declare=False))
    loader = SpecLoader(overlay_model_dirs=[str(root)])
    loader.resolve(loader.get("test__a"), CONFIG)
    # test__b binds n_test_rows; only test__a's layer classifies it.
    with pytest.raises(ValueError, match=r"\['n_test_rows', 'd_test_width'\].*dim_symbols"):
        loader.resolve(loader.get("test__b"), CONFIG)
    del loader


def test_loading_a_spec_never_mutates_global_dims(tmp_path):
    """Loading two specs that classify the same local symbol differently
    succeeds in one loader without touching process-global `dims.symbols()`."""
    root = _overlay(
        tmp_path,
        test__a=_model("test/a", kind="vocab"),
        test__c=_model("test/c", kind="whole"),
    )
    loader = SpecLoader(overlay_model_dirs=[str(root)])
    assert loader.get("test__a") is not None
    assert loader.get("test__c") is not None
    assert dims.get("n_test_rows") is None

    res_a = loader.resolve(loader.get("test__a"), CONFIG)
    res_c = loader.resolve(loader.get("test__c"), CONFIG)
    assert dims.get("n_test_rows") is None

    # Spec A shards n_test_rows on TP=2; Spec C keeps n_test_rows whole (replicated).
    analysis_a = evaluate_step(
        res_a, ParallelConfig(tp_attention=2, tp_dense_ffn=2, tp_moe_expert=2),
        phase="prefill", batch=1, input_tokens=16, output_tokens=0).analysis
    leaves_a = physical_weight_leaves(analysis_a)
    uid_a = next(n.uid for n in analysis_a.program.nodes()
                 if n.name == "test_table")
    assert leaves_a[uid_a].resident_data_bytes_per_rank == 1024 * 64 * 2 // 2
    assert dims.get("n_test_rows") is None

    # Spec C's test_table declares world: attention on a whole symbol, which
    # refuses instead of inheriting Spec A's vocab classification.
    with pytest.raises(ValueError, match="n_test_rows"):
        _ = evaluate_step(
            res_c, ParallelConfig(tp_attention=2, tp_dense_ffn=2, tp_moe_expert=2),
            phase="prefill", batch=1, input_tokens=16, output_tokens=0).analysis
    assert dims.get("n_test_rows") is None


def test_concurrent_threads_isolate_conflicting_dim_symbols(tmp_path):
    """Two threads evaluating specs with conflicting `dim_symbols:` classifications
    in parallel never see each other's local symbols."""
    from concurrent.futures import ThreadPoolExecutor

    root = _overlay(
        tmp_path,
        test__a=_model("test/a", kind="vocab"),
        test__c=_model("test/c", kind="whole"),
    )
    loader = SpecLoader(overlay_model_dirs=[str(root)])
    res_a = loader.resolve(loader.get("test__a"), CONFIG)
    res_c = loader.resolve(loader.get("test__c"), CONFIG)
    pc = ParallelConfig(tp_attention=2, tp_dense_ffn=2, tp_moe_expert=2)

    def _run_a(_):
        analysis = evaluate_step(
            res_a, pc, phase="prefill", batch=1, input_tokens=16, output_tokens=0,
        ).analysis
        leaves = physical_weight_leaves(analysis)
        uid = next(n.uid for n in analysis.program.nodes() if n.name == "test_table")
        assert leaves[uid].resident_data_bytes_per_rank == 1024 * 64 * 2 // 2
        assert dims.get("n_test_rows") is None
        return True

    def _run_c(_):
        with pytest.raises(ValueError, match="n_test_rows"):
            _ = evaluate_step(
                res_c, pc, phase="prefill", batch=1, input_tokens=16, output_tokens=0,
            ).analysis
        assert dims.get("n_test_rows") is None
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_a if i % 2 == 0 else _run_c, i) for i in range(12)]
        assert all(f.result() for f in futs)
    assert dims.get("n_test_rows") is None


def test_a_rolled_back_overlay_takes_its_layer_back(tmp_path):
    overlay = tmp_path / "overlay"
    models = overlay / "models"
    models.mkdir(parents=True)
    (models / "test__a.yaml").write_text(_model("test/a"))
    (models / "test__z.yaml").write_text("match: {model_id: [test/z]}\nmodel: 3\n")
    loader = SpecLoader()
    assert loader.attach_overlay(str(overlay)) is False
    assert dims.get("n_test_rows") is None
    del loader


def test_a_library_model_declares_none(tmp_path, monkeypatch):
    root = _overlay(tmp_path, test__a=_model("test/a"))
    monkeypatch.setattr(loader_mod, "_LIBRARY_MODELS_DIR", str(root))
    loader = SpecLoader(overlay_model_dirs=[str(root)])
    assert loader.get("test__a") is None
    assert any("library model declares no `dim_symbols`" in f[-1]
               for f in loader._model_load_failures)


def test_an_unvalued_declaration_is_refused(tmp_path):
    text = _model("test/a").replace('  n_test_rows: "1024"\n', "")
    loader = SpecLoader(overlay_model_dirs=[str(_overlay(tmp_path, test__a=text))])
    assert loader.get("test__a") is None
    assert any("declared but never given a value" in f[-1]
               for f in loader._model_load_failures)


def test_the_fingerprint_covers_the_classification(tmp_path):
    one = _overlay(tmp_path / "1", test__a=_model("test/a"))
    two = _overlay(tmp_path / "2", test__a=_model(
        "test/a", meaning="Rows of a test lookup table, reworded."))
    first = spec_fingerprint(SpecLoader(overlay_model_dirs=[str(one)]).get("test__a"))
    gc.collect()
    second = spec_fingerprint(SpecLoader(overlay_model_dirs=[str(two)]).get("test__a"))
    assert first != second


# -- one spec's symbols never reach another's outputs -----------------------------

def test_a_derived_symbol_stays_in_the_spec_that_declares_it(tmp_path):
    derived = _model("test/a").replace(
        "    meaning: Width of one test table row.\n",
        "    meaning: Width of one test table row.\n"
        "  n_test_twice:\n"
        "    kind: whole\n"
        "    group: per_arch_one_offs\n"
        "    meaning: Twice the layer count.\n"
        "    derived: n_layers * 2\n", 1)
    root = _overlay(tmp_path, test__a=derived, test__b=_model("test/b"))
    loader = SpecLoader(overlay_model_dirs=[str(root)])
    a = loader.resolve(loader.get("test__a"), CONFIG)
    b = loader.resolve(loader.get("test__b"), CONFIG)
    assert a.dim_values["n_test_twice"] == 2 * a.dim_values["n_layers"]
    assert "n_test_twice" not in b.dim_values
    del loader, a, b


def test_a_custom_op_parameter_is_checked_against_its_own_specs_symbols():
    from backend.arch.ops_base import reject_divisible_parameter_names
    from backend.arch.schema.custom_ops import CustomOpSpec
    op = CustomOpSpec(signature={"x": ["B", "n_test_rows"]}, shape_kind="preserve",
                      couples_on=[], description="fixture")
    with dims.local_symbols_context(ROWS, owner="another spec"):
        reject_divisible_parameter_names("op", op)        # not this spec's
        with pytest.raises(ValueError, match="n_test_rows"):
            reject_divisible_parameter_names("op", op, local=ROWS)


def test_a_spec_that_fails_to_lower_holds_no_layer(tmp_path):
    broken = _model("test/a").replace("\ndim_symbols:\n",
                                      "\ndrafts: [no_such_draft]\ndim_symbols:\n", 1)
    loader = SpecLoader(overlay_model_dirs=[str(_overlay(tmp_path, test__a=broken))])
    assert loader.get("test__a") is None
    assert dims.get("n_test_rows") is None
    del loader
