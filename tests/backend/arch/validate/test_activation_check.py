"""Guard the activation soft-fidelity check's classification logic.

The FFN activation (silu / gelu / custom) is param-free and cost-negligible, so
no numeric anchor catches a wrong one. `config.hidden_act` is the author's
declared ground truth; the check compares the spec's expanded FFN gate op
against it. Kimi-K3 is the motivating miss: `hidden_act = "situ"` (a custom
`SituAndMul`) modeled as `silu`.
"""
from __future__ import annotations

import sys
import unittest
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))


class TestActivationClassification(unittest.TestCase):
    def _mod(self):
        from backend.arch.validate import _activation
        return _activation

    def test_config_names_resolve_to_the_op_that_computes_them(self):
        """A config's `hidden_act` names one function. transformers ACT2FN:
        `gelu` is the erf form, `gelu_pytorch_tanh` / `gelu_new` the tanh
        approximation (a different op), `swish` is silu, `relu2` squared
        ReLU. A name no op declares (a custom activation the spec can only
        approximate) resolves to nothing."""
        op_for = self._mod()._op_for_config_act
        self.assertEqual(op_for("silu"), "silu")
        self.assertEqual(op_for("swish"), "silu")
        self.assertEqual(op_for("gelu"), "gelu")
        self.assertEqual(op_for("gelu_pytorch_tanh"), "gelu_tanh")
        self.assertEqual(op_for("gelu_new"), "gelu_tanh")
        self.assertEqual(op_for("gelu_python"), "gelu")        # erf, in Python
        self.assertEqual(op_for("gelu_accurate"), "gelu_tanh")  # tanh form
        self.assertEqual(op_for("relu2"), "relu_squared")
        self.assertEqual(op_for("situ"), "situ")
        self.assertEqual(op_for("quick_gelu"), "quick_gelu")
        self.assertIsNone(op_for("xielu"))
        self.assertIsNone(op_for(None))

    def test_a_config_name_declared_by_two_ops_is_refused_at_registration(self):
        """The reverse map is built as ops register; a second op claiming
        `silu` is an error there, and the registry is left as it was."""
        import dataclasses
        from backend.arch.ops_base import OP_REGISTRY, register_op, op_for_config_name
        clash = dataclasses.replace(OP_REGISTRY["gelu"], name="clash_probe",
                                    config_names=("silu",))
        with self.assertRaisesRegex(ValueError, "already declares"):
            register_op(clash)
        self.assertNotIn("clash_probe", OP_REGISTRY)
        self.assertEqual(op_for_config_name("silu"), "silu")

    def test_the_language_config_is_where_the_spec_binds_d_model(self):
        """A multimodal config keeps the language model's fields in a sub
        config; the spec says which by binding `d_model` there, so a field
        stated at both levels is read where the backbone's is, not by a
        probe order."""
        from backend.arch.dim_resolution import language_config
        config = {"hidden_act": "gelu", "hidden_size": 16,
                  "text_config": {"hidden_act": "situ", "hidden_size": 8}}
        nested = {"d_model": "config.text_config.hidden_size"}
        self.assertEqual(language_config(nested, config),
                         ("text_config", config["text_config"]))
        self.assertEqual(language_config({"d_model": "config.hidden_size"}, config),
                         ("", config))
        # `??` is read in its own order, as dims resolve it.
        either = {"d_model": "config.hidden_size ?? config.text_config.hidden_size"}
        self.assertEqual(language_config(either, config["text_config"] | {}),
                         ("", config["text_config"]))
        self.assertEqual(language_config(either, {"text_config": {"hidden_size": 8}}),
                         ("text_config", {"hidden_size": 8}))
        m = self._mod()
        fields = language_config(nested, config)[1]
        self.assertEqual(m._config_hidden_act(fields), "situ")
        self.assertEqual(m._config_hidden_act({"hidden_activation": "gelu"}), "gelu")
        self.assertIsNone(m._config_hidden_act({"no_act_here": 1}))

    def test_a_d_model_reading_no_config_field_is_refused_with_the_fix(self):
        from backend.arch.dim_resolution import language_config
        with self.assertRaisesRegex(ValueError, "Bind d_model"):
            language_config({"d_model": '"4096"'}, {"hidden_size": 4096})

    def test_no_hidden_act_no_warning(self):
        """Without a declared activation there's nothing to check against."""
        import copy
        from tests.snapshots import shared_loader, snapshot_config
        config = copy.deepcopy(snapshot_config("Qwen/Qwen3-8B"))
        resolved = shared_loader().match(config, model_id="Qwen/Qwen3-8B")
        config.pop("hidden_act")
        self.assertEqual(self._mod().run_activation_check(resolved, config), [])

    def test_router_scoring_dig_and_map(self):
        m = self._mod()
        # the router scoring nonlinearity under its vendor spellings
        self.assertEqual(m._config_scoring_func({"scoring_func": "sigmoid"}), "sigmoid")
        self.assertEqual(
            m._config_scoring_func({"moe_router_activation": "sigmoid"}), "sigmoid")
        self.assertIsNone(m._config_scoring_func({"topk_method": "greedy"}))
        # config scoring string → expected spec op, through the ops' own
        # `config_names` (the same map the FFN half of the check reads, not
        # a second copy of it). Attention's `softmax` is NOT the router op:
        # `softmax_act` is the one that declares the config spelling.
        from backend.arch.ops import op_for_config_name
        self.assertEqual(op_for_config_name("softmax"), "softmax_act")
        self.assertEqual(op_for_config_name("sigmoid"), "sigmoid")
        self.assertEqual(op_for_config_name("sqrtsoftplus"), "softplus")
        # And which of them a router may BE is the ops' own declaration:
        # an FFN gate that a config can also name is not a score normalizer.
        self.assertEqual(m._SCORING_OPS,
                         frozenset({"sigmoid", "softmax_act", "softplus"}))
        self.assertEqual(op_for_config_name("silu"), "silu")
        self.assertNotIn("silu", m._SCORING_OPS)


if __name__ == "__main__":
    unittest.main()


class TestGdnGateActFollowsConfig(unittest.TestCase):
    """vLLM and sglang build the GDN RMSNormGated with
    `activation = config.output_gate_type` (silu when absent, `swish` = silu).
    The library GDN components take it as `gate_act` and declare the field
    (`config: [output_gate_type]`), so a config naming a different gate than
    the bound one is a refusal that names the binding to write."""

    MODEL = "Qwen/Qwen3.5-35B-A3B"

    def _check(self, gate):
        import copy
        from tests.snapshots import shared_loader, snapshot_config
        from backend.arch.validate._activation import run_param_config_check
        config = copy.deepcopy(snapshot_config(self.MODEL))
        if gate is not None:
            config.setdefault("text_config", config)["output_gate_type"] = gate
        resolved = shared_loader().match(config, model_id=self.MODEL)
        return run_param_config_check(resolved, config)

    def test_a_config_without_the_field_binds_the_default(self):
        self.assertEqual(self._check(None), [])

    def test_swish_is_silu(self):
        self.assertEqual(self._check("swish"), [])

    def test_a_sigmoid_gate_left_at_silu_is_refused_with_the_fix(self):
        findings = self._check("sigmoid")
        self.assertTrue(findings)
        for f in findings:
            self.assertEqual(f.kind, "param_config_mismatch")
            self.assertEqual(f.extra["bound"], ["silu"])
            self.assertIn("params: { gate_act: sigmoid }", f.detail)


def test_a_declared_key_that_lands_on_a_non_op_value_is_ignored():
    """A path reaching a dict / list / number / bool / blank string states no
    activation. Reading it as one would compare `str(value)` against
    `config_names` and falsely report an unmodelled activation."""
    from backend.arch.validate._activation import _declared_field
    config = {"vision_config": {"hidden_act": "quick_gelu", "rope": {"a": 1},
                                "sizes": [1, 2], "eps": 1e-5, "flag": True,
                                "empty": "", "blank": "   "}}
    assert _declared_field(["vision_config.hidden_act"], {}, config) == (
        "vision_config.hidden_act", "quick_gelu")
    for key in ("vision_config.rope", "vision_config.sizes", "vision_config.eps",
                "vision_config.flag", "vision_config.empty",
                "vision_config.blank", "vision_config"):
        assert _declared_field([key], {}, config) == (None, None), key


def test_invalid_param_config_keys_are_refused_at_load_time():
    """`dims:` and `view:` write `config.x.y` and strip the prefix; this field
    does not. Blank keys and `quantization_config.*` (owned by `quant_context`)
    are also refused at load time rather than silently turning off or
    overreaching the gate."""
    from backend.arch.schema.graph import ParamSpec
    assert ParamSpec(config=["vision_config.hidden_act"]).config == [
        "vision_config.hidden_act"]
    with pytest.raises(Exception) as caught:
        ParamSpec(config=["config.vision_config.hidden_act"])
    assert "must not start with 'config.'" in str(caught.value)
    with pytest.raises(Exception) as caught:
        ParamSpec(config=["   "])
    assert "must not be blank" in str(caught.value)
    for bad in ("quantization_config", "quantization_config.quant_method"):
        with pytest.raises(Exception) as caught:
            ParamSpec(config=[bad])
        assert "quantization_config" in str(caught.value)


class TestEveryDeclaredConfigKeyIsPublishedSomewhere(unittest.TestCase):
    """A slot's `config:` keys have to name fields checkpoints really carry.

    The param-config gate only fires on a checkpoint that publishes one of the
    keys a slot declares. So a typo, a vendor spelling that never shipped, or
    a key that moved leaves the slot looking guarded while no model can ever
    reach the comparison — a door with nothing behind it. This walks the whole
    snapshot corpus using production `language_config(spec.dims, config)` and
    `_declared_field` so a key cannot pass under a test-only lookup that
    production cannot reach.
    """

    def _slots_declaring_config(self):
        from tests.snapshots import shared_loader
        loader = shared_loader()
        out = {}
        for name in sorted(loader.component_names()):
            graph = loader.component(name)
            for pname, pspec in (graph.params or {}).items():
                if pspec.config:
                    out[(name, pname)] = tuple(pspec.config)
        return out

    def test_at_least_one_corpus_checkpoint_publishes_each(self):
        import json
        from backend.arch.dim_resolution import language_config
        from backend.arch.validate._activation import _declared_field
        from tests.snapshots import SNAPSHOT_DIR, shared_loader

        loader = shared_loader()
        corpus = []
        for p in sorted(SNAPSHOT_DIR.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            model_id = data["model_id"]
            cfg = data["config"]
            resolved = loader.match(cfg, model_id=model_id)
            _, fields = language_config(resolved.spec.dims, cfg)
            corpus.append((fields, cfg))
        self.assertTrue(corpus)
        slots = self._slots_declaring_config()
        self.assertTrue(slots, "no slot declares config keys — did the field move?")

        unpublished = {}
        for (component, pname), keys in sorted(slots.items()):
            publishers = [
                cfg for fields, cfg in corpus
                if _declared_field(keys, fields, cfg)[1] is not None]
            if not publishers:
                unpublished[f"{component}.{pname}"] = keys
        self.assertEqual(unpublished, {},
                         "slots whose declared config keys no corpus checkpoint "
                         "publishes — the gate can never fire on them")


def _load_synthetic_spec(tmp_path: Path, components: dict[str, str],
                         model_yaml: str):
    """Load a self-contained spec tree for testing `run_param_config_check`
    through the real `SpecLoader` + `_BlockSynthesis` + `Program` pipeline."""
    from backend.arch.loader import SpecLoader
    (tmp_path / "components" / "library").mkdir(parents=True)
    (tmp_path / "components" / "adapters").mkdir()
    (tmp_path / "components" / "drafts").mkdir()
    (tmp_path / "models").mkdir()
    for stem, body in components.items():
        (tmp_path / "components" / "library" / f"{stem}.yaml").write_text(
            body, encoding="utf-8")
    (tmp_path / "models" / "probe_model.yaml").write_text(
        model_yaml, encoding="utf-8")
    return SpecLoader(base_dir=str(tmp_path))


def test_top_level_block_stage_in_encoder_stack_is_gated(tmp_path):
    """Blind spot A: a block run directly as a stack's `BlockStage` (such as
    vision encoder blocks without an enclosing wrapper node) has no
    `is_component=True` node in `Program.nodes()`, and encoder stacks sit
    outside `program.walk_stacks`. The gate must still inspect it — both when
    unsynthesized (default binding) and when synthesized via `params:`."""
    import textwrap
    from backend.arch.validate._activation import run_param_config_check

    comp_yaml = textwrap.dedent("""\
        role: aux_block
        params:
          act: { kind: component, default: silu, config: [vision_config.hidden_act] }
        input_kinds: [activation]
        graph:
          mlp_act: { op: <act>, in: x, dim: d_model }
        outputs: [mlp_act]
    """)
    base_model = textwrap.dedent("""\
        match: { model_id: [probe/stage] }
        dims:
          d_model: config.hidden_size
          n_vocab: config.vocab_size
        model_inputs:
          input_ids: { kind: tokens }
          images: { kind: image, axes: [n_images, img_h, img_w] }
        model:
          - { name: embed, op: embedding, inputs: [input_ids],
              boundary_role: input_embedding,
              dims: { n_vocab: n_vocab, d_model: d_model } }
          - name: vision
            group: true
            aux_kind: vision
            checkpoint: { prefix: vision, index: local }
            layers:
              - { name: patchify, op: patchify, inputs: [images],
                  dims: { patch: "14", temporal: "1", channels: "3", align: "14" },
                  segment: temporal_patch, source_anchor: "synthetic test" }
              - { name: blocks, repeat: "2", streams: {hidden: { edge_kind: activation, carries: true } },
                  template: top_vit_block, __PARAMS__inputs: [patchify] }
          - name: embed_merge
            op: scatter_rows_replace
            inputs: [embed, blocks]
            prompt_slots:
              blocks: { domain: images, defines: true, source_anchor: "synthetic test" }
          - { name: head, op: linear, boundary_role: output_head,
              dims: { in: d_model, out: n_vocab }, inputs: [embed_merge] }
    """)

    # 1. Unsynthesized top-level BlockStage (default binding `silu`).
    loader_def = _load_synthetic_spec(
        tmp_path / "unsynth", {"top_vit_block": comp_yaml},
        base_model.replace("__PARAMS__", ""))
    cfg_ok = {"model_type": "probe_stage", "hidden_size": 16, "vocab_size": 32,
              "vision_config": {"hidden_act": "silu"}}
    res_def = loader_def.match(cfg_ok, model_id="probe/stage")
    assert run_param_config_check(res_def, cfg_ok) == []
    cfg_bad = {**cfg_ok, "vision_config": {"hidden_act": "quick_gelu"}}
    findings = run_param_config_check(res_def, cfg_bad)
    assert len(findings) == 1
    assert findings[0].kind == "param_config_mismatch"
    assert findings[0].extra["bound"] == ["silu"]
    assert "params: { act: quick_gelu }" in findings[0].detail

    # 2. Synthesized top-level BlockStage (`template + params`, which clears
    # `graph.params` to `{}` and rewrites `<act>` -> `gelu`).
    loader_syn = _load_synthetic_spec(
        tmp_path / "synth", {"top_vit_block": comp_yaml},
        base_model.replace("__PARAMS__", "params: { act: gelu }, "))
    cfg_gelu = {**cfg_ok, "vision_config": {"hidden_act": "gelu"}}
    res_syn = loader_syn.match(cfg_gelu, model_id="probe/stage")
    vision_group = next(l for l in res_syn.spec.model if l.name == "vision")
    syn_tpl = next(l for l in vision_group.layers if l.name == "blocks").template
    assert syn_tpl == "top_vit_block__act-gelu"
    assert res_syn.spec.get_block(syn_tpl).params == {}
    assert run_param_config_check(res_syn, cfg_gelu) == []
    findings_syn = run_param_config_check(res_syn, cfg_bad)
    assert len(findings_syn) == 1
    assert findings_syn[0].kind == "param_config_mismatch"
    assert findings_syn[0].extra["bound"] == ["gelu"]
    assert "params: { act: quick_gelu }" in findings_syn[0].detail


def test_synthesized_nested_component_keeps_param_config_gate_alive(tmp_path):
    """Blind spot B: `_BlockSynthesis.synthesize` clears `params: {}` on
    synthesized blocks (e.g. nested dict `params` or `BlockAssignment`). The
    gate must still check `ParamSpec.config` slots both when the config-bound
    slot was passed explicitly AND when an unrelated slot triggered synthesis
    while the config-bound slot stayed at its default."""
    import textwrap
    from backend.arch.validate._activation import run_param_config_check

    wrapper_yaml = textwrap.dedent("""\
        role: block
        params:
          inner: { kind: component }
        input_kinds: [activation]
        graph:
          sub: { op: <inner>, in: x }
        outputs: [sub]
    """)
    inner_yaml = textwrap.dedent("""\
        role: ffn_dense
        params:
          norm: { kind: component, default: rmsnorm }
          act: { kind: component, default: silu, config: [vision_config.hidden_act] }
        input_kinds: [activation]
        graph:
          n: { op: <norm>, in: x, dim: d_model }
          a: { op: <act>, in: n, dim: d_model }
        outputs: [a]
    """)
    model_tpl = textwrap.dedent("""\
        match: { model_id: [probe/synth] }
        dims:
          d_model: config.hidden_size
          n_vocab: config.vocab_size
        model_inputs:
          input_ids: { kind: tokens }
        model:
          - { name: embed, op: embedding, inputs: [input_ids],
              boundary_role: input_embedding,
              dims: { n_vocab: n_vocab, d_model: d_model } }
          - name: layers
            repeat: "1"
            streams: {hidden: { edge_kind: activation, carries: true } }
            template: outer_wrapper
            params:
              inner:
                template: inner_mlp
                params: __INNER_PARAMS__
            inputs: [embed]
          - { name: head, op: linear, boundary_role: output_head,
              dims: { in: d_model, out: n_vocab }, inputs: [layers] }
    """)

    # Case B1: nested synthesis explicitly binds `act: gelu`.
    loader_b1 = _load_synthetic_spec(
        tmp_path / "b1",
        {"outer_wrapper": wrapper_yaml, "inner_mlp": inner_yaml},
        model_tpl.replace("__INNER_PARAMS__", "{ act: gelu }"))
    cfg_gelu = {"model_type": "probe_synth", "hidden_size": 16, "vocab_size": 32,
                "vision_config": {"hidden_act": "gelu"}}
    res_b1 = loader_b1.match(cfg_gelu, model_id="probe/synth")
    syn_b1 = res_b1.spec.get_block("inner_mlp__act-gelu")
    assert syn_b1.params == {}
    assert run_param_config_check(res_b1, cfg_gelu) == []
    cfg_qg = {**cfg_gelu, "vision_config": {"hidden_act": "quick_gelu"}}
    f_b1 = run_param_config_check(res_b1, cfg_qg)
    assert len(f_b1) == 1
    assert f_b1[0].kind == "param_config_mismatch"
    assert f_b1[0].extra["bound"] == ["gelu"]
    assert "params: { act: quick_gelu }" in f_b1[0].detail

    # Case B2: nested synthesis binds an UNRELATED slot (`norm: layernorm`),
    # leaving `act` at its default `silu` (`act` is absent from `synth_params`).
    loader_b2 = _load_synthetic_spec(
        tmp_path / "b2",
        {"outer_wrapper": wrapper_yaml, "inner_mlp": inner_yaml},
        model_tpl.replace("__INNER_PARAMS__", "{ norm: layernorm }"))
    cfg_silu = {**cfg_gelu, "vision_config": {"hidden_act": "silu"}}
    res_b2 = loader_b2.match(cfg_silu, model_id="probe/synth")
    syn_b2 = res_b2.spec.get_block("inner_mlp__norm-layernorm")
    assert syn_b2.params == {}
    assert "act" not in syn_b2.synth_params
    assert run_param_config_check(res_b2, cfg_silu) == []
    f_b2 = run_param_config_check(res_b2, cfg_qg)
    assert len(f_b2) == 1
    assert f_b2[0].kind == "param_config_mismatch"
    assert f_b2[0].extra["bound"] == ["silu"]
    assert "params: { act: quick_gelu }" in f_b2[0].detail


# A vision tower's activation lives in the vision sub-config, which the
# text-scoped lookup cannot reach — so a slot declaring
# `vision_config.hidden_act` is read as a path from the config root.
#
# The motivating miss: both Step towers publish `hidden_act: quick_gelu` and
# Step-3.7-Flash was modeled with the exact (erf) GELU, because WHICH GELU a
# tower applies was expressed by picking one of two MLP components rather than
# by a declaration anyone could check. The two routes compared here are
# independent: the spec's `params: { act: … }` binding on one side, the
# checkpoint's own config field on the other.
#
# Step-3.7-Flash is FIRST: it is the model the defect was found on, so it is
# the case the default suite runs and the one that goes red on a regression.
PE_TOWERS = ("stepfun-ai/Step-3.7-Flash", "stepfun-ai/Step-5-Preview")
PE_MLP = "perception_encoder_mlp"


def _pe_resolved(model_id, config):
    from tests.snapshots import shared_loader
    return shared_loader().match(config, model_id=model_id)


def _pe_act_nodes(model_id, config):
    from backend.arch.eval.program import Program
    from backend.arch.ops import OP_REGISTRY
    program = Program.of(_pe_resolved(model_id, config))
    return [n for n in program.nodes()
            if n.name == "act" and OP_REGISTRY[n.op].is_activation
            and n.display_path.endswith(f"__{PE_MLP}")]


@pytest.mark.parametrize("model_id", PE_TOWERS)
def test_the_tower_applies_the_op_its_config_names(model_id):
    from tests.snapshots import snapshot_config
    from backend.arch.ops import op_for_config_name
    config = snapshot_config(model_id)
    want = op_for_config_name(config["vision_config"]["hidden_act"])
    assert want == "quick_gelu"            # x·sigmoid(1.702x)
    nodes = _pe_act_nodes(model_id, config)
    assert nodes
    assert {n.op for n in nodes} == {want}


@pytest.mark.parametrize("model_id", PE_TOWERS)
def test_an_unchanged_checkpoint_passes_the_gate(model_id):
    from tests.snapshots import snapshot_config
    from backend.arch.validate._activation import run_param_config_check
    config = snapshot_config(model_id)
    assert run_param_config_check(_pe_resolved(model_id, config), config) == []


def test_a_config_the_binding_contradicts_is_a_publish_gate_error():
    import copy
    from tests.snapshots import snapshot_config
    from backend.arch.validate._activation import run_param_config_check
    model_id = PE_TOWERS[0]
    config = copy.deepcopy(snapshot_config(model_id))
    config["vision_config"]["hidden_act"] = "gelu_pytorch_tanh"
    findings = run_param_config_check(_pe_resolved(model_id, config), config)
    assert findings
    for f in findings:
        assert f.kind == "param_config_mismatch"
        assert f.extra["config_field"] == "vision_config.hidden_act"
        assert f.extra["bound"] == ["quick_gelu"]
        assert "params: { act: gelu_tanh }" in f.detail


def test_an_activation_no_op_computes_warns_and_does_not_gate():
    """A checkpoint naming an activation this repo has no op for is a gap in
    OUR vocabulary, not a wrong binding: no binding could clear it, so gating
    would refuse to publish a faithful spec over something unmodelled. The
    finding carries the non-gating kind, which is what the orchestrator routes
    to the Layer 2 warnings (see test_validate_contract)."""
    import copy
    from tests.snapshots import snapshot_config
    from backend.arch.validate._activation import run_param_config_check
    model_id = PE_TOWERS[0]
    config = copy.deepcopy(snapshot_config(model_id))
    config["vision_config"]["hidden_act"] = "xielu"
    findings = run_param_config_check(_pe_resolved(model_id, config), config)
    assert findings
    for f in findings:
        assert f.kind == "param_config_unmodelled"
        assert f.extra["config_value"] == "xielu"
        assert "approximates it with ['quick_gelu']" in f.detail


def test_step5_view_hidden_act_does_not_leak_vision_activation():
    """Step-5-Preview's `text_config` publishes no `hidden_act`, and its spec
    used to bind `view.hidden_act` to `config.vision_config.hidden_act`,
    showing the ViT's `quick_gelu` on the language FFN badge. Absent is the
    honest state."""
    from tests.snapshots import snapshot_config
    model_id = PE_TOWERS[1]
    config = snapshot_config(model_id)
    assert "hidden_act" not in (config.get("text_config") or {})
    resolved = _pe_resolved(model_id, config)
    assert resolved.view_values.get("hidden_act") is None


# The MoonViT pair: K3 publishes `vision_config.activation_func`, K2.5
# publishes nothing, and both must pass the gate — with K3 FIRST because it is
# the checkpoint that exercises the vision-scope config field directly.
MOONVIT_MODELS = ("moonshotai/Kimi-K3", "moonshotai/Kimi-K2.5")


def _moonvit_check(model_id, config):
    from tests.snapshots import shared_loader
    from backend.arch.validate._activation import run_param_config_check
    return run_param_config_check(
        shared_loader().match(config, model_id=model_id), config)


@pytest.mark.parametrize("model_id", MOONVIT_MODELS)
def test_both_moonvit_checkpoints_pass_the_gate(model_id):
    from tests.snapshots import snapshot_config
    config = snapshot_config(model_id)
    assert _moonvit_check(model_id, config) == []


def test_a_k3_config_naming_another_activation_is_refused():
    import copy
    from tests.snapshots import snapshot_config
    model_id = MOONVIT_MODELS[0]
    config = copy.deepcopy(snapshot_config(model_id))
    assert config["vision_config"]["activation_func"] == "gelu_pytorch_tanh"
    config["vision_config"]["activation_func"] = "silu"
    findings = _moonvit_check(model_id, config)
    assert findings
    for f in findings:
        assert f.kind == "param_config_mismatch"
        assert f.extra["config_field"] == "vision_config.activation_func"
        assert f.extra["bound"] == ["gelu_tanh"]
        assert "params: { act: silu }" in f.detail
