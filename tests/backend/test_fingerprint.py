"""Which edits move which model's cached results (`result_version`).

A cached result for one model is keyed on the engine code, the data every
model shares, and the data that model can read (`ModelFootprint`): its spec
with the components it binds, the decode twin its spec names, the fusion
plans that can match its graph and the binding entries for them. These tests
make real edits on a copy of the engine tree and check that each moves
exactly the models that read it, and that what the footprint leaves out is
never read: every op of every program fusion is matched against is in the
footprint's vocabulary.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import backend.arch.eval.transforms as transforms
import backend.code_trace.engine_hash as engine_hash
import backend.fingerprint as fp
from backend.code_trace.source import normalized_py_source
from backend.fingerprint import engine_version
from backend.arch.loader import SpecLoader
from backend.inference.framework_bindings import FRAMEWORK_BINDINGS, ServingDeployment
from backend.inference.fusion_plans import _load_fusion_plans_dir
from backend.inference.gpu_specs import get_gpu
from backend.inference.parallel_config import ParallelConfig
from backend.inference.pipeline import analyze
from tests.snapshots import resolve_snapshot, shared_loader, snapshot_config

DEEPSEEK = "deepseek-ai/DeepSeek-V3"   # MLA with a decode twin, MoE router
KIMI = "moonshotai/Kimi-K2-Instruct"   # MLA, the same library component
QWEN = "Qwen/Qwen3-8B"                 # dense GQA
MODELS = (DEEPSEEK, KIMI, QWEN)


class _Engine:
    """A copy of `backend/{arch,inference}` the fingerprint reads instead of
    the checkout, with the loader and registries pointed at it."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch):
        self.root = root
        for sub in engine_hash.TREES:
            shutil.copytree(Path(engine_hash.ROOT) / sub, root / sub, ignore=shutil.ignore_patterns(
                "__pycache__", "snapshots"))
        self.monkeypatch = monkeypatch
        # The engine trees are named where the hash of them is produced
        # (`code_trace.engine_hash`), which both `fp` and the trace
        # provider read: patching anywhere else would leave the versions
        # reading the checkout while the edits land on the copy.
        monkeypatch.setattr(engine_hash, "ROOT", root)
        monkeypatch.setattr(fp, "_FRAMEWORK_BINDINGS_DIR",
                            str(root / "inference" / "framework_bindings"))
        self.reload()

    def reload(self) -> None:
        """Re-read the copy: the loader, the plans, every memo."""
        for cached in (engine_hash.engine_code_version,
                       engine_hash.code_chunks, fp.shared_data_version,
                       fp._binding_entries):
            cached.cache_clear()
        fp._FOOTPRINTS.clear()
        self.loader = SpecLoader(base_dir=str(self.root / "arch"))
        self.monkeypatch.setattr(transforms, "get_default_loader",
                                 lambda: self.loader)
        self.monkeypatch.setattr(fp, "FUSION_SCHEMES", _load_fusion_plans_dir(
            str(self.root / "inference" / "fusion_plans")))

    def edit(self, rel: str, old: str, new: str) -> None:
        path = self.root / rel
        text = path.read_text(encoding="utf-8")
        assert old in text, (rel, old)
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        self.reload()

    def versions(self) -> dict:
        out = {}
        for model in MODELS:
            resolved = self.loader.match(snapshot_config(model), model_id=model)
            out[model] = fp.result_version(resolved)
        return out


@pytest.fixture
def engine(tmp_path, monkeypatch):
    yield _Engine(tmp_path / "backend", monkeypatch)
    for cached in (engine_hash.engine_code_version,
                   engine_hash.code_chunks, fp.shared_data_version,
                   fp._binding_entries):
        cached.cache_clear()
    fp._FOOTPRINTS.clear()


def _moved(before: dict, after: dict) -> set:
    return {model for model in MODELS if before[model] != after[model]}


def test_a_component_edit_moves_only_the_models_that_bind_it(engine):
    before = engine.versions()
    engine.edit("arch/components/library/mla_attention.yaml",
                "description: \"Multi-head Latent Attention",
                "description: \"Multi-head latent attention")
    assert _moved(before, engine.versions()) == {DEEPSEEK, KIMI}


def test_a_comment_edit_moves_nothing(engine):
    before = engine.versions()
    engine.edit("arch/components/library/mla_attention.yaml",
                "description:", "# a note\ndescription:")
    engine.edit("inference/fusion_plans/moe_fused_gate.yaml",
                "fused_op:", "# a note\nfused_op:")
    assert _moved(before, engine.versions()) == set()


def test_a_decode_twin_edit_moves_the_models_whose_spec_names_it(engine):
    """The absorbed MLA is not among the components a spec binds: it is
    fetched from the library at decode, by the name the spec declares."""
    before = engine.versions()
    engine.edit("arch/components/library/mla_attention_absorbed.yaml",
                "description: \"MLA decode-time absorbed form.",
                "description: \"MLA absorbed form at decode.")
    assert _moved(before, engine.versions()) == {DEEPSEEK, KIMI}


def test_a_plan_only_a_router_matches_moves_only_routed_models(engine):
    before = engine.versions()
    engine.edit("inference/fusion_plans/moe_fused_gate.yaml",
                "    topk_scale:     { op: scale_const,       inputs: [topk_norm.out] }\n",
                "")
    engine.edit("inference/fusion_plans/moe_fused_gate.yaml",
                "output: topk_scale.out", "output: topk_norm.out")
    grouped = engine.versions()
    assert _moved(before, grouped) == {DEEPSEEK}
    # Kimi-K2 has one expert group, so `router_noaux_tc` prunes the group
    # stage and reads the ungrouped sigmoid plan. DeepSeek still holds every
    # op that plan names, so the conservative footprint admits it too; Qwen,
    # with no router, does not.
    engine.edit("inference/fusion_plans/moe_topk_sigmoid.yaml",
                "    scale:  { op: scale_const,       inputs: [norm.out], optional: true }\n",
                "")
    engine.edit("inference/fusion_plans/moe_topk_sigmoid.yaml",
                "output: scale.out", "output: norm.out")
    assert _moved(grouped, engine.versions()) == {DEEPSEEK, KIMI}


def test_a_binding_entry_edit_moves_only_the_models_its_plan_matches(engine):
    before = engine.versions()
    engine.edit("inference/framework_bindings/vllm.yaml",
                "source_anchor: \"vllm._custom_ops.grouped_topk",
                "source_anchor: \"vllm grouped_topk")
    grouped = engine.versions()
    assert _moved(before, grouped) == {DEEPSEEK}
    engine.edit("inference/framework_bindings/vllm.yaml",
                "source_anchor: \"vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router.fused_topk_bias",
                "source_anchor: \"vllm fused_topk_bias")
    assert _moved(grouped, engine.versions()) == {DEEPSEEK, KIMI}


def test_shared_data_and_code_edits_move_every_model(engine):
    before = engine.versions()
    engine.edit("arch/roles.yaml", "kind:", "kind: ")
    shared = engine.versions()
    assert _moved(before, shared) == set(MODELS)
    engine.edit("arch/eval/cache_view.py", "return n * self.scale",
                "return self.scale * n")
    assert _moved(shared, engine.versions()) == set(MODELS)


@pytest.mark.parametrize("model_id", [
    DEEPSEEK,
    "zai-org/GLM-5.2",                    # DSA, MTP
    "Qwen/Qwen3.5-35B-A3B",               # gated delta net + full attention, MTP
    "Qwen/Qwen3-VL-235B-A22B-Instruct",   # vision tower, deepstack
    # KDA, attention residuals; minutes-long
    pytest.param("moonshotai/Kimi-K3", marks=pytest.mark.regression),
    # compressed attention, HC streams; minutes-long
    pytest.param("deepseek-ai/DeepSeek-V4-Flash", marks=pytest.mark.regression),
    "openai/gpt-oss-20b",                 # sliding window with sinks
])
def test_every_op_fusion_meets_is_in_the_vocabulary(model_id):
    """Plans the footprint leaves out are plans none of whose node ops can
    appear. That holds only if the vocabulary covers every leaf of the program
    fusion is matched against, in both phases, unsharded and sharded."""
    resolved = resolve_snapshot(model_id, shared_loader())
    vocabulary = fp.ModelFootprint(resolved).ops
    binding = FRAMEWORK_BINDINGS["vllm"].deployed(
        ServingDeployment.at(activation_dtype="BF16"))
    gpu = get_gpu("H100-SXM")
    # Two structurally different shadings, each in both phases. TP8 creates
    # collectives and fused launches; DP+EP changes the MoE route's ownership.
    # Plain TP1 and PP2 repeat the vocabulary path without adding an op class.
    for parallel in ({"tp_attention": 8, "tp_dense_ffn": 8,
                      "tp_moe_expert": 8},
                     {"ep_moe": 8, "dp_attention": 8}):
        for phase in ("prefill", "decode"):
            result = analyze(resolved, parallel=ParallelConfig(**parallel),
                             framework_binding=binding, gpu=gpu, batch_size=2,
                             avg_input_tokens=64, avg_output_tokens=0, phase=phase, breakdown=True)
            seen = {node.op for node in result.pre_program.nodes()
                    if node.op and not node.children}
            assert seen <= vocabulary, (parallel, phase, seen - vocabulary)


def test_every_file_left_to_the_footprint_is_one_it_reads():
    """The data directories `ModelFootprint.DATA_DIRS` carves out of the
    shared hash hold only what the footprint hashes per model: specs,
    components and their claims, fusion plans, bindings. A registry file
    dropped among them would reach a model without moving its version.
    A component's claims are looked up by identity whether it is a library
    component, a draft (it reaches only a spec that lists it under
    `drafts:`, whose `ArchSpec` then carries it) or a block written inline
    in a model spec (`spec_parsing._attach_claims`); the spec carries each."""
    from backend.arch.loader import get_default_loader
    from backend.inference.fusion_plans import FUSION_SCHEMES
    loader = get_default_loader()
    components = (loader.component_names() | frozenset(loader._draft_lib)
                  | {name for spec in loader.all_specs().values()
                     for name in (spec.blocks or {})})
    for path in engine_hash.engine_files((".yaml", ".yml", ".csv")):
        rel = path.relative_to(engine_hash.ROOT)
        if rel.parts[1] not in fp.ModelFootprint.DATA_DIRS:
            continue
        where = rel.parts[1:-1]
        if where[0] in ("models", "snapshots"):
            assert path.suffix == ".yaml" and len(where) == 1, rel
        elif where[0] in ("components", "claims"):
            assert path.stem in components, rel
        elif where[0] == "fusion_plans":
            assert path.stem in FUSION_SCHEMES, rel
        else:
            assert path.stem in FRAMEWORK_BINDINGS, rel


# The version stamps every result cache's key folds (moved with the cache
# machinery to backend.measure.cache; the stamps stay here).
def test_engine_version_is_a_stable_hex():
    engine_version.cache_clear()
    v1 = engine_version()
    v2 = engine_version()
    assert v1 == v2 and len(v1) == 16 and int(v1, 16) >= 0


_SRC = '''"""Module docstring with a typo: teh engine."""


def f(x):
    """Compute the thing."""  # trailing comment
    # a comment with a tpyo
    y = x + 1  # inline comment
    return y
'''


def test_normalized_source_ignores_comments_docstrings_formatting():
    base = normalized_py_source(_SRC)
    # comment typo fix + trailing whitespace + extra blank lines
    cosmetic = _SRC.replace("tpyo", "typo").replace(
        "y = x + 1", "y = x + 1   \n\n")
    assert normalized_py_source(cosmetic) == base
    # docstring edit only
    docs = _SRC.replace("teh engine", "the engine").replace(
        "Compute the thing.", "Compute the thing, faster.")
    assert normalized_py_source(docs) == base


def test_normalized_source_moves_on_semantic_change():
    base = normalized_py_source(_SRC)
    assert normalized_py_source(_SRC.replace("x + 1", "x + 2")) != base
    assert normalized_py_source(_SRC.replace("def f(", "def g(")) != base
    # a string LITERAL is semantics, not a comment
    assert normalized_py_source(_SRC + "\nK = 'v'\n") != base


def test_normalized_source_falls_back_on_unparseable():
    broken = "def f(:\n"
    out = normalized_py_source(broken)
    assert out.startswith("\x00raw\x00") and broken in out


def test_normalized_source_preserves_multiline_string_content():
    """Lines inside a multi-line string literal are VALUE, not formatting —
    an interior blank line or trailing whitespace must move the hash
    (dual-review finding: the first version rstripped/dropped them, so a
    literal edit silently kept the old cache key)."""
    a = normalized_py_source('X = """a\n\nb"""\n')
    b = normalized_py_source('X = """a\nb"""\n')
    assert a != b                       # interior blank line is content
    c = normalized_py_source('X = """a\n\nc"""\n')
    assert a != c                       # interior text is content
    d = normalized_py_source('X = """a  \n\nb"""\n')
    assert a != d                       # trailing ws on a literal's first line
    # …while a SINGLE-line string's surroundings still normalize away
    e = normalized_py_source('X = "a"  # note\n')
    f = normalized_py_source('X = "a"\n')
    assert e == f


def test_normalized_source_finds_docstrings_however_deeply_nested():
    """A docstring is stripped wherever a def or class can appear — nested in
    another def, in a class, and inside an `if` / `try` / `with` / `match`
    body. `_docstring_spans` reaches them by walking STATEMENTS only (no
    statement lives inside an expression, so expression subtrees are skipped
    and can't hold one); this is the test that the statement walk reaches
    every holder the full node walk did."""
    nested = (
        'def outer():\n'
        '    """OUTER"""\n'
        '    def inner():\n'
        '        """INNER"""\n'
        '    class C:\n'
        '        """KLASS"""\n'
        '        async def m(self):\n'
        '            """METHOD"""\n'
        '    if flag:\n'
        '        def branch():\n'
        '            """BRANCH"""\n'
        '    try:\n'
        '        def tried():\n'
        '            """TRIED"""\n'
        '    except E:\n'
        '        def caught():\n'
        '            """CAUGHT"""\n'
        '    finally:\n'
        '        with open(p) as h:\n'
        '            def held():\n'
        '                """HELD"""\n'
        '    match flag:\n'
        '        case 1:\n'
        '            def cased():\n'
        '                """CASED"""\n'
        '    return inner\n'
    )
    out = normalized_py_source(nested)
    for word in ("OUTER", "INNER", "KLASS", "METHOD", "BRANCH", "TRIED",
                 "CAUGHT", "HELD", "CASED"):
        assert word not in out, f"{word} survived normalization"
    # …and the code around them did not get blanked with them.
    for kept in ("def outer():", "class C:", "return inner", "case 1:"):
        assert kept in out
    # A bare string expression that is NOT the first statement of its suite
    # is a value, not a docstring — and a string inside an expression is too.
    assert "KEPT" in normalized_py_source(
        'def f():\n    x = 1\n    "KEPT"\n    return x\n')
    assert "KEPT" in normalized_py_source('@d(lambda: "KEPT")\ndef f():\n    """D"""\n')


def test_normalized_source_non_ascii_docstring_keeps_neighbor_code():
    """ast col offsets are UTF-8 BYTE offsets; the blanking loop works in
    CHARS. Without the conversion, a non-ASCII docstring over-blanks and
    erases the semantic statement beside it from the hash."""
    base = normalized_py_source('def f():\n    """héllo"""\n    x = 1\n    return x\n')
    assert "x = 1" in base
    changed = normalized_py_source('def f():\n    """héllo"""\n    x = 2\n    return x\n')
    assert changed != base              # the code edit is visible in the hash
    # and the docstring edit still isn't
    docs = normalized_py_source('def f():\n    """héllo!"""\n    x = 1\n    return x\n')
    assert docs == base


def test_result_version_fast_memo_skips_reserialization_and_invalidates(
    tmp_path, monkeypatch
):
    """Repeated `result_version` calls for the same loader-owned spec and
    config skip decode-twin rebinding and spec serialization, while a real
    `attach_overlay` advances `loader.revision`, busts the fast memo, and
    surfaces updated spec/decode-twin digests; a failed/rolled-back overlay
    leaves `revision` and the memo clean (even under concurrency)."""
    import threading

    loader = SpecLoader()
    cfg = snapshot_config(DEEPSEEK)
    qwen_cfg = snapshot_config(QWEN)
    gqa_attn = (
        Path(engine_hash.ROOT)
        / "arch" / "components" / "library" / "gqa_attention.yaml"
    ).read_text(encoding="utf-8")
    fp._FOOTPRINTS.clear()
    rebind_calls = 0
    spec_fp_calls = 0
    real_rebind = fp.rebind_decode_variants
    real_spec_fp = fp.spec_fingerprint

    def counted_rebind(resolved, *args, **kwargs):
        nonlocal rebind_calls
        rebind_calls += 1
        return real_rebind(resolved, *args, **kwargs)

    def counted_spec_fp(spec):
        nonlocal spec_fp_calls
        spec_fp_calls += 1
        return real_spec_fp(spec)

    monkeypatch.setattr(fp, "rebind_decode_variants", counted_rebind)
    monkeypatch.setattr(fp, "spec_fingerprint", counted_spec_fp)

    def _write_overlay(name: str, *, attn_draft: str, attn_yaml: str,
                       broken: bool = False) -> Path:
        root = tmp_path / name
        (root / "models").mkdir(parents=True)
        (root / "components" / "drafts").mkdir(parents=True)
        (root / "components" / "drafts" / f"{attn_draft}.yaml").write_text(
            attn_yaml, encoding="utf-8")
        model_yaml = (
            "base: nonexistent_base_xyz\n"
            if broken else
            "base: qwen2\n"
            f"drafts:\n  - {attn_draft}\n"
            "match: {model_id: [my-org/overlay-fp-demo]}\n"
            "components:\n"
            f"  attention: {attn_draft}\n"
            "  ffn_dense: swiglu_ffn\n"
            "  norm: rmsnorm\n"
            "  block: pre_norm\n"
        )
        (root / "models" / "overlay-fp-demo.yaml").write_text(
            model_yaml, encoding="utf-8")
        return root

    try:
        # 1. Cold compute then fast-memo hit on the same loader-owned spec.
        v1 = fp.result_version(loader.match(cfg, model_id=DEEPSEEK))
        after_first = (rebind_calls, spec_fp_calls)
        assert after_first[0] > 0 and after_first[1] > 0

        v2 = fp.result_version(loader.match(cfg, model_id=DEEPSEEK))
        assert v2 == v1
        assert (rebind_calls, spec_fp_calls) == after_first

        # 2. A failed/rolled-back overlay does not advance revision or poison memo.
        rev_before = loader.revision
        bad_ov = _write_overlay(
            "bad_ov", attn_draft="bad_attn", attn_yaml=gqa_attn, broken=True)
        assert loader.attach_overlay(str(bad_ov)) is False
        assert loader.revision == rev_before
        assert fp.result_version(loader.match(cfg, model_id=DEEPSEEK)) == v1
        assert (rebind_calls, spec_fp_calls) == after_first

        # 3. A real committed attach_overlay advances revision and busts the fast memo.
        ov1 = _write_overlay(
            "ov1", attn_draft="fp_attn_v1", attn_yaml=gqa_attn)
        assert loader.attach_overlay(str(ov1)) is True
        assert loader.revision == rev_before + 1
        v3 = fp.result_version(loader.match(cfg, model_id=DEEPSEEK))
        assert v3 == v1
        assert rebind_calls > after_first[0] and spec_fp_calls > after_first[1]

        # 4. Updating an overlay spec via a second real attach_overlay produces
        # a genuinely new result_version.
        ov_v1 = fp.result_version(
            loader.match(qwen_cfg, model_id="my-org/overlay-fp-demo"))
        ov2 = _write_overlay(
            "ov2",
            attn_draft="fp_attn_v2",
            attn_yaml=gqa_attn.replace(
                "Plain Grouped-Query Attention", "Overlay v2 GQA Attention", 1),
        )
        assert loader.attach_overlay(str(ov2)) is True
        assert loader.revision == rev_before + 2
        ov_v2 = fp.result_version(
            loader.match(qwen_cfg, model_id="my-org/overlay-fp-demo"))
        assert ov_v2 != ov_v1

        # 5. Concurrency gate: a reader computing result_version while a failing
        # attach_overlay is mid-flight blocks on the loader's mutation lock
        # until rollback finishes and never sees transient draft state.
        fp._FOOTPRINTS.clear()
        entered = threading.Event()
        release = threading.Event()
        rebind_saw_midflight = []
        midflight = False
        real_scan = loader._scan_draft_dir

        def pausing_scan(drafts_dir):
            nonlocal midflight
            real_scan(drafts_dir)
            midflight = True
            entered.set()
            release.wait(timeout=5.0)
            midflight = False

        def check_rebind(resolved, *args, **kwargs):
            rebind_saw_midflight.append(midflight)
            return real_rebind(resolved, *args, **kwargs)

        monkeypatch.setattr(loader, "_scan_draft_dir", pausing_scan)
        monkeypatch.setattr(fp, "rebind_decode_variants", check_rebind)

        resolved_ds = loader.match(cfg, model_id=DEEPSEEK)
        reader_out = []
        attach_out = []

        def run_attach():
            attach_out.append(loader.attach_overlay(str(bad_ov)))

        def run_reader():
            entered.wait(timeout=5.0)
            reader_out.append(fp.result_version(resolved_ds))

        t_attach = threading.Thread(target=run_attach)
        t_reader = threading.Thread(target=run_reader)
        t_attach.start()
        t_reader.start()
        assert entered.wait(timeout=5.0)
        # Give reader a brief window to hit the lock while attach is paused.
        threading.Event().wait(0.05)
        assert reader_out == []
        release.set()
        t_attach.join(timeout=10.0)
        t_reader.join(timeout=10.0)
        assert attach_out == [False]
        assert reader_out == [v1]
        assert rebind_saw_midflight == [False]
    finally:
        fp._FOOTPRINTS.clear()
