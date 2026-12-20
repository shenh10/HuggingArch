"""Tests for the /inference/compute-graph endpoint — the final
post-passes IR (parallelism comm injection + kernel fusion) serialized
for the inference page's ELK visualization.

Covers:
  * Endpoint shape: {model, framework, parallel, graph:{nodes:[...]}}.
  * Node kinds: compute / fused / comm, with fused_op on fused nodes.
  * TP=1 vs TP=8 graph difference: comm nodes appear at TP>1, while the
    norm launch is phase-bound — prefill keeps the all-reduce outside
    `fused_add_rmsnorm`, decode takes the whole chain as
    `allreduce_fused_rmsnorm`.
  * Error paths: missing model, bad framework, invalid parallel config.
"""
from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from fastapi.testclient import TestClient

from backend.api import app
from backend import operands

# -- the endpoint's answer, once per distinct request ----------------------
#
# This file asked /inference/compute-graph 57 times for 31 distinct requests:
# a dozen tests each check one thing about the same TP=8 Llama graph, and
# building one costs seconds (the walk, the comm graft, the fusion rewrite
# and the serialization). The answer is a pure function of the query — the
# handler reads nothing else — and a response is read-only to a test:
# `.json()` parses the body afresh on every call, so no test can hand
# another a document it edited. So the module keeps each distinct answer and
# this file's tests share it.
#
# The memo lives exactly as long as this module and is reachable only from
# it; no other file sees a shared object.

_CLIENT: Optional[TestClient] = None
_ANSWERS: Dict[Tuple[Tuple[str, Any], ...], Any] = {}


def compute_graph(**params) -> Any:
    """The endpoint's answer to this request, built once per distinct one."""
    global _CLIENT
    params.setdefault("model_id", "meta-llama/Llama-2-7b-hf")
    # The card is required: the graph a framework runs depends on the device
    # and the compute capability its `when:` conditions read.
    params.setdefault("gpu_sku", "H100-SXM")
    key = tuple(sorted(params.items()))
    if key not in _ANSWERS:
        if _CLIENT is None:
            _CLIENT = TestClient(app)
        _ANSWERS[key] = _CLIENT.get("/inference/compute-graph", params=params)
    return _ANSWERS[key]


@pytest.fixture(scope="module", autouse=True)
def _forget_answers():
    """Bound the memo to this module: a module-level dict would
    otherwise hold the answers it kept for the rest of the session,
    and one file's worth resident at a time is the point."""
    global _CLIENT
    yield
    _ANSWERS.clear()
    _CLIENT = None


class TestComputeGraphEndpoint(unittest.TestCase):
    def _graph(self, **params):
        return compute_graph(**params)

    @staticmethod
    def _flatten(nodes):
        """Depth-first flatten of nested compound nodes."""
        out = []
        for n in nodes:
            out.append(n)
            out.extend(TestComputeGraphEndpoint._flatten(n.get("children", [])))
        return out

    @staticmethod
    def _all_nodes(data):
        """Every node in the whole-model graph, flattened through compounds."""
        return TestComputeGraphEndpoint._flatten(data["graph"]["nodes"])

    def test_payload_carries_no_transport_keys(self):
        """The keys `_node_build.strip_transport_keys` removes are read
        between passes and stripped once the edges are built; at TP=2 the
        graph also holds grafted comm nodes and fused expansions, which must
        be stripped the same."""
        TRANSPORT_KEYS = ("port_kinds", "output_kind", "identity_source")
        r = self._graph(tp_attention=2, tp_dense_ffn=2)
        self.assertEqual(r.status_code, 200, r.text[:300])
        found = []

        # A declaration card is wire format (`views.diff.declared`), even
        # where one of its facts spells the same as a transport key. Only
        # renderer-node keys are transport; the card's contents are payload.
        found.extend((n["id"], key)
                     for n in self._all_nodes(r.json())
                     for key in TRANSPORT_KEYS if key in n)
        self.assertEqual(found, [])

    def test_returns_whole_model_backbone(self):
        r = self._graph(tp_attention=1, tp_dense_ffn=1)
        self.assertEqual(r.status_code, 200, r.text[:300])
        data = r.json()
        self.assertEqual(data["model"], "meta-llama/Llama-2-7b-hf")
        top = data["graph"]["nodes"]
        ids = {n["id"] for n in top}
        by_id = {n["id"]: n for n in top}
        # Whole-model backbone present at the top level.
        self.assertIn("embed_tokens", ids)
        self.assertIn("lm_head", ids)
        # At least one collapsed block stack.
        block_nodes = [n for n in top if n["op"] == "block_stack"]
        self.assertTrue(block_nodes, "no block-stack compound emitted")
        for b in block_nodes:
            self.assertTrue(b["expandable"])
            self.assertTrue(b["children"])
            self.assertIn("count", b)
        # The final norm may be replaced by the launch across the last
        # layer seam (`norm__seam@...`), so its node is the producer the
        # head names — not necessarily the spine's bare spelling.
        norm_ids = {pid for pid in operands.producers(next(
            n for n in top if n["id"] == "lm_head")) if pid in ids}
        self.assertTrue(norm_ids, "lm_head names no top-level norm producer")
        norm = next(by_id[pid] for pid in norm_ids)
        self.assertTrue(operands.producers(norm),
                        "norm has no backbone input edge")

    @staticmethod
    def _all_edges(data):
        """Every edge of the graph, at every depth (a compound carries the
        edges of its own scope in `child_edges`)."""
        out = list(data["graph"].get("edges") or ())
        for n in TestComputeGraphEndpoint._all_nodes(data):
            out.extend(n.get("child_edges") or ())
        return out

    def test_an_edge_is_labelled_with_the_part_it_feeds(self):
        """An incoming edge says what the operand IS to the reader — the
        part the declaration names (`OpSpec.input_roles`: q, k, v, …) —
        beside the shape it carries. Nothing derives a label from a shape
        template: a dim name next to the shape says nothing about which
        input the arrow feeds."""
        from backend.arch.ops_base import INPUT_ROLE_VOCABULARY

        data = self._graph(tp_attention=1, tp_dense_ffn=1).json()
        edges = self._all_edges(data)
        labelled = {e["port_label"] for e in edges if e.get("port_label")}
        self.assertTrue(labelled, "no edge says what it feeds")
        self.assertLessEqual(labelled, set(INPUT_ROLE_VOCABULARY),
                             f"labels outside the declared vocabulary: {labelled}")
        # Llama's attention kernel reads a query, keys and values, and each
        # of its three incoming edges says which it is.
        kernels = [n for n in self._all_nodes(data)
                   if {op.get("role") for op in operands.of(n)}
                   >= {"q", "k", "v"}]
        self.assertTrue(kernels, "no node declares q / k / v operands")
        into = {e["port_label"] for e in edges if e["dst"] == kernels[0]["id"]}
        self.assertEqual(into, {"q", "k", "v"})

    def test_emits_top_level_edges_for_renderer(self):
        # dag.js consumes `graph.edges[]` as the authoritative root-edge
        # source — re-deriving from `inputs[]` in the renderer was
        # removed as part of the single-source-of-truth refactor.
        # Regression guard: without this list the whole-model overview
        # rendered every top-level node disconnected (embed_tokens /
        # layer-stacks / norm / lm_head floating with no arrows).
        data = self._graph(tp_attention=1, tp_dense_ffn=1).json()
        edges = data["graph"].get("edges")
        self.assertIsInstance(edges, list, "graph.edges[] missing")
        self.assertTrue(edges, "no top-level edges emitted")
        for e in edges:
            self.assertIn("src", e)
            self.assertIn("dst", e)
            self.assertIn("id", e)
        ids = {n["id"] for n in data["graph"]["nodes"]}
        # Every edge endpoint must reference an existing top-level node.
        for e in edges:
            self.assertIn(e["src"], ids, f"dangling src {e['src']!r}")
            self.assertIn(e["dst"], ids, f"dangling dst {e['dst']!r}")
        # Backbone chain present: embed_tokens → block_stack → final norm
        # launch → lm_head.
        edge_pairs = {(e["src"], e["dst"]) for e in edges}
        block_id = next(n["id"] for n in data["graph"]["nodes"]
                        if n["op"] == "block_stack")
        lm_head = next(n for n in data["graph"]["nodes"]
                       if n["id"] == "lm_head")
        norm_id = next(pid for pid in operands.producers(lm_head) if pid in ids)
        self.assertIn(("embed_tokens", block_id), edge_pairs)
        self.assertIn((block_id, norm_id), edge_pairs)
        self.assertIn((norm_id, "lm_head"), edge_pairs)

    def test_nodes_use_inspector_format(self):
        # Reuse contract: nodes arrive in the Inspector's dag.js dict
        # shape (`style`, not a bespoke `kind`), produced by the shared
        # NodeBuilder. A regression to a parallel format breaks this.
        data = self._graph(tp_attention=8, tp_dense_ffn=8).json()
        for n in self._all_nodes(data):
            self.assertIn("style", n)
            self.assertIn("id", n)
            self.assertIn("op", n)
            self.assertNotIn("kind", n)  # the old bespoke field is gone

    def test_node_ids_globally_unique(self):
        # DSv3 puts dense / MoE / MTP blocks in ONE graph; each block
        # repeats self_attn / mlp / input_layernorm with the same
        # spec_id. Block-internal ids MUST be namespaced so dag.js's
        # id-keyed maps don't collapse the duplicates (which broke
        # expand-clicks and tangled edges). Lock global uniqueness.
        data = self._graph(model_id="deepseek-ai/DeepSeek-V3",
                            tp_attention=8, tp_dense_ffn=8).json()
        ids = [n["id"] for n in self._all_nodes(data)]
        dupes = [i for i, cnt in Counter(ids).items() if cnt > 1]
        self.assertEqual(dupes, [], f"duplicate node ids: {dupes[:5]}")

    def test_dsv3_dense_then_moe_then_mtp_branch(self):
        # DSv3's `layers` stack splits into dense (×3) + MoE (×58)
        # blocks, chained dense → MoE; the MTP head branches off the
        # backbone, at the point its spec declares.
        data = self._graph(model_id="deepseek-ai/DeepSeek-V3",
                            tp_attention=8, tp_dense_ffn=8).json()
        top = data["graph"]["nodes"]
        blocks = [n for n in top if n["op"] == "block_stack"]
        # 3 block stacks: dense, MoE, MTP.
        self.assertGreaterEqual(len(blocks), 3)
        aux = [n for n in blocks if n.get("aux_kind")]
        self.assertTrue(aux, "MTP aux block missing")
        # Where the MTP reads is the spec's `inputs:` to state, not this
        # test's to guess: DSv3 declares `inputs: [norm]`, and that is what
        # both frameworks do — vLLM and sglang each return the post-`norm`
        # hidden state from the backbone and hand THAT to the MTP module as
        # `previous_hidden_states` (which applies its own `hnorm` on top).
        # The assertion is therefore that the edge is the declared one, not
        # that it lands on a `__block__` id; an earlier version required the
        # last main block, which was the pre-`aux_kind` heuristic and drew a
        # tensor nobody passes.
        # Formal 0 is that hidden state; the head's other formal is the token
        # ids it embeds (`inputs: [norm, input_ids]` on its layer), one input
        # per formal in formal order, each bound to its own input node. The
        # drawn name of that final norm can be its seam launch (`norm__seam…`)
        # when fusion replaced the model-level op.
        mtp = aux[0]
        final_norm = operands.producers(
            next(n for n in top if n["id"] == "lm_head"))[0]
        self.assertEqual([final_norm, "input_ids"], operands.producers(mtp))
        bound = {c["formal"]: c["id"].rsplit("/", 1)[-1]
                 for c in mtp["children"] if "formal" in c}
        self.assertEqual({0: "x", 1: "input_ids"}, bound)
        # And the declared edge has to LAND: every input the aux block names
        # must be a node the top-level graph published, or the renderer draws
        # an arrow from nothing.
        top_ids = {n["id"] for n in top}
        for pid in operands.producers(mtp):
            self.assertIn(pid, top_ids)

    def test_tp1_has_fused_no_comm(self):
        data = self._graph(tp_attention=1, tp_dense_ffn=1).json()
        nodes = self._all_nodes(data)
        styles = {n.get("style") for n in nodes}
        self.assertIn("fused", styles)
        self.assertNotIn("comm", styles)
        fused_ops = {n["op"] for n in nodes if n.get("style") == "fused"}
        self.assertIn("fused_add_rmsnorm", fused_ops)
        self.assertNotIn("allreduce_fused_rmsnorm", fused_ops)

    def test_tp8_introduces_comm_and_switches_norm_fusion(self):
        prefill = self._graph(tp_attention=8, tp_dense_ffn=8,
                              phase="prefill").json()
        decode = self._graph(tp_attention=8, tp_dense_ffn=8,
                             phase="decode").json()
        nodes = self._all_nodes(prefill)
        styles = {n.get("style") for n in nodes}
        self.assertIn("comm", styles)
        comm_ops = {n["op"] for n in nodes if n.get("style") == "comm"}
        self.assertTrue(comm_ops <= {
            "all_reduce", "reduce_scatter", "all_gather", "all_to_all",
        })
        prefill_ops = {n["op"] for n in self._all_nodes(prefill)
                       if n.get("style") == "fused"}
        decode_ops = {n["op"] for n in self._all_nodes(decode)
                      if n.get("style") == "fused"}
        # The all-reduce fusion is phase-bound: a prefill chunk is past the
        # workspace's token bound, while a decode batch takes the whole chain.
        self.assertIn("fused_add_rmsnorm", prefill_ops)
        self.assertNotIn("allreduce_fused_rmsnorm", prefill_ops)
        self.assertIn("allreduce_fused_rmsnorm", decode_ops)
        self.assertNotIn("fused_add_rmsnorm", decode_ops)

    def test_fused_ops_are_compounds_of_their_subgraph(self):
        # A fused op is modeled as a compound that REPLACED its subgraph:
        # collapsed it's the fused kernel, expanded it reveals the
        # pre-fusion nodes it absorbed. Lock the headline cases.
        data = self._graph(tp_attention=8, tp_dense_ffn=8,
                           phase="decode").json()
        fused = {
            n["op"]: n for n in self._all_nodes(data)
            if n.get("style") == "fused"
        }
        # flash_attention expands to score → softmax → apply.
        fa = fused.get("flash_attention")
        self.assertIsNotNone(fa)
        self.assertTrue(fa.get("fused"))
        self.assertTrue(fa.get("expandable"))
        child_ops = {c["op"] for c in fa["children"]}
        self.assertEqual(
            child_ops, {"attention_score", "softmax", "attention_apply"},
        )
        # allreduce_fused_rmsnorm expands to all_reduce → add → rmsnorm —
        # the injected all_reduce MUST appear (resolved via comm_tree,
        # not the raw spec pre_tree which lacks comm nodes).
        # Several seam launches share this op; the model-final one contains
        # only the norm it took; choose a complete chain to pin its body.
        ar = next((
            n for n in self._all_nodes(data)
            if n.get("op") == "allreduce_fused_rmsnorm"
            and {"all_reduce", "add", "rmsnorm"} <= {
                c["op"] for c in n.get("children", ())
            }
        ), None)
        self.assertIsNotNone(ar)
        ar_ops = {c["op"] for c in ar["children"]}
        self.assertEqual(ar_ops, {"all_reduce", "add", "rmsnorm"})

    def test_block_input_reaches_fused_residual_add(self):
        # Regression: the post-attention residual `add` consumes the block
        # input residual `x`. Under TP>1 it fuses into
        # allreduce_fused_rmsnorm (all_reduce → add → rmsnorm), so the add
        # gains an in-scope producer (the all_reduce) and is no longer a
        # scope entry — without an explicit producer for `x`, its residual
        # input dangled (the "add has only one input" bug). Every
        # block_stack must expose a resolvable `x` input node, and that
        # node must feed the fused post_attention_layernorm compound so the
        # frontend can fan the residual into the nested add.
        data = self._graph(model_id="deepseek-ai/DeepSeek-V3",
                           tp_attention=8, tp_dense_ffn=8,
                           phase="decode").json()
        stacks = [n for n in data["graph"]["nodes"]
                  if n.get("op") == "block_stack"]
        self.assertTrue(stacks)
        checked_compound = False
        for bs in stacks:
            xs = [c for c in bs["children"] if c.get("op") == "input"]
            self.assertTrue(
                xs, f"block {bs['id']!r} has no block-input node")
            # Input nodes must be shaped (build_edges refuses shapeless
            # arrows).
            for x in xs:
                self.assertTrue(
                    x.get("tensor_out"),
                    f"block-input {x['id']!r} unshaped")
            x_ids = {x["id"] for x in xs}
            # The residual must produce a real edge into the fused
            # post_attention_layernorm compound (whichever child_edge src
            # is a block-input node).
            comp = next(
                (c for c in bs["children"]
                 if c.get("op") == "allreduce_fused_rmsnorm"), None)
            if comp is None or not any(c.get("op") == "add"
                                       for c in comp.get("children", ())):
                continue
            checked_compound = True
            srcs_into_comp = {
                e["src"] for e in (bs.get("child_edges") or [])
                if e["dst"] == comp["id"]
            }
            self.assertTrue(
                x_ids & srcs_into_comp,
                f"residual x does not feed fused compound {comp['id']!r} "
                f"in block {bs['id']!r}; add would render input-starved",
            )
            # And the absorbed add still declares two inputs (residual +
            # all_reduce) — the connectivity we're protecting.
            add = next(c for c in comp["children"] if c["op"] == "add")
            self.assertEqual(
                len(operands.of(add)), 2,
                "fused residual add lost an input",
            )
        self.assertTrue(checked_compound,
                        "no allreduce_fused_rmsnorm compound exercised")

    def _assert_no_dangling(self, data):
        """Every node input ref must resolve to a real producer id
        somewhere in the graph (exact id, or the `.name` suffix form
        `build_edges` accepts). A dangling ref renders as a missing edge
        or, worse, silently drops a data dependency."""
        nodes = self._all_nodes(data)
        ids = {n["id"] for n in nodes}

        def resolvable(ref, port):
            base = ref[: -(len(port) + 1)] if port and ref.endswith("." + port) else ref
            if base in ids or ref in ids:
                return True
            return any(i.endswith("." + base) for i in ids)

        dangling = []
        for n in nodes:
            for operand in operands.of(n):
                producer = operand["producer"]
                if not resolvable(producer, operands.port_of(operand)):
                    dangling.append((n["op"], n["id"].split("/")[-1],
                                     producer.split("/")[-1]))
        self.assertEqual(dangling, [], f"dangling input refs: {dangling}")

    def test_no_dangling_refs_across_architectures(self):
        # Whole-graph connectivity guard. Covers the three fusion/render
        # ref-rewrite regressions:
        #   A. fused_qk_rope named ports — `attention_score` reading the
        #      pre-fusion `q_rope`/`k_rope` (GQA/MHA models).
        #   B. `repeat: 0` shared_expert — `moe_out` reading a dropped node
        #      (Qwen3 has no shared expert).
        #   C. router primary-fold — `softmax_scores` reading `gate.linear`
        #      after the wrapper absorbed the primary linear.
        # One discriminative deployment per structure: TP8 exercises the
        # collectives and fusions; the other TP/phase cells repeat this
        # resolver path on the same graph shapes.
        for model in ("deepseek-ai/DeepSeek-V3", "Qwen/Qwen3-30B-A3B",
                      "meta-llama/Llama-2-7b-hf"):
            data = self._graph(model_id=model, tp_attention=8,
                               tp_dense_ffn=8, ep_moe=8,
                               phase="prefill").json()
            with self.subTest(model=model):
                self._assert_no_dangling(data)

    def test_collision_victim_block_renders_fused(self):
        # DSv3 dense + MoE blocks share the template-local spec_id
        # `self_attn.attn_apply`; the framework rewrite changes only
        # one (cost is still correct — count_per_step aggregates across
        # both). The graph must still render the MoE block's attention as
        # the fused compound, NOT leave qk_score/softmax as standalone
        # siblings duplicated alongside the fused node.
        data = self._graph(model_id="deepseek-ai/DeepSeek-V3",
                            tp_attention=8, tp_dense_ffn=8).json()
        # No standalone attention_score / softmax anywhere — every
        # attention is collapsed into a flash_attention compound.
        def unfused_attention(nodes, inside_fused=False):
            bare = []
            for node in nodes:
                nested = inside_fused or node.get("style") == "fused"
                if node["op"] in ("attention_score", "softmax") and not nested:
                    bare.append(node)
                bare.extend(unfused_attention(
                    node.get("children", []), nested,
                ))
            return bare

        bare = unfused_attention(data["graph"]["nodes"])
        self.assertEqual(bare, [])
        # The only legitimate occurrences are inside fused compounds'
        # children; assert none appear as a fused-sibling duplicate by
        # checking no attention_score is both present as a node AND has a
        # fused flash_attention sibling sharing its parent. Simplest:
        # count standalone (non-child-of-fused) score nodes is 0 at the
        # block level — verified structurally below.
        fused_attn = [n for n in self._all_nodes(data)
                      if n.get("style") == "fused" and n["op"] == "flash_attention"]
        self.assertTrue(fused_attn)
        for fa in fused_attn:
            child_ops = {c["op"] for c in fa.get("children", [])}
            self.assertEqual(
                child_ops, {"attention_score", "softmax", "attention_apply"},
            )

    def test_view_ops_absorbed_into_elementwise_not_attention(self):
        # vLLM convention: a zero-cost view op is absorbed into the
        # adjacent elementwise/materialize op that executes it (rope /
        # norm / concat), NOT into a GEMM or the attention kernel. So
        # the head-split feeding rope is absorbed by its rope host
        # (standalone `rope`, or the `fused_qk_rope` / `fused_qk_norm_rope`
        # compound that wraps it when the framework binding fuses Q/K
        # rope into one kernel). The head-reshape feeding/following
        # attention/o_proj stays a standalone view node (a free
        # reinterpret in the model forward).
        data = self._graph(tp_attention=8, tp_dense_ffn=8).json()  # llama
        nodes = self._all_nodes(data)
        by_op = {}
        for n in nodes:
            by_op.setdefault(n["op"], []).append(n)
        # On Llama under the vLLM binding, fused_qk_rope fires and wraps both
        # rope nodes; the head_split feeders are absorbed into the
        # fused compound. (For a model/framework combo without the
        # fusion, the absorption would land on the standalone rope.)
        rope_host_ops = ("rope", "fused_qk_rope", "fused_qk_norm_rope")
        hosts_with_absorbed_split = [
            n for n in nodes
            if n["op"] in rope_host_ops
            and any(c["op"] == "head_split" for c in (n.get("children") or []))
        ]
        self.assertTrue(
            hosts_with_absorbed_split,
            "a rope-family host should absorb the head-split feeding it",
        )
        # The head_merge feeding o_proj (a GEMM) is NOT absorbed — it
        # remains a standalone node, not a child of o_proj.
        for op in ("linear", "qkv_parallel_linear"):
            for n in by_op.get(op, []):
                child_ops = {c["op"] for c in n.get("children", [])}
                self.assertNotIn("head_merge", child_ops)
                self.assertNotIn("head_split", child_ops)

    def test_view_absorption_keeps_the_port_an_operand_reads(self):
        # An operand names the producer and which of its outputs it reads
        # (`backend.operands`). When `_absorb_view_ops` rewrites a host
        # to read the absorbed views' own producers, it moves the operands,
        # so the port rides along. It used to rebuild two parallel arrays,
        # and the port on the absorbed view's source — e.g.
        # `kv_a_proj_with_mqa` port `output_0` feeding `kv_latent_slice`
        # which feeds `kv_a_layernorm` — was silently downgraded to '',
        # leaving the frontend's `expandDst` unable to route the
        # cross-scope edge to the right multi-output port.
        data = self._graph(model_id="deepseek-ai/DeepSeek-V3",
                            tp_attention=8, tp_dense_ffn=8).json()
        ports_published = {
            n["id"]: set((n.get("tensor_outs") or {}).keys())
            for n in self._all_nodes(data)}
        for n in self._all_nodes(data):
            self.assertIsInstance(n.get(operands.KEY), list,
                                  f"node {n['id']!r} says nothing about what it reads")
            for operand in operands.of(n):
                self.assertIn("producer", operand, f"{n['id']}: {operand!r}")
                port = operands.port_of(operand)
                if not port:
                    continue
                # A port an operand reads is one its producer publishes —
                # the invariant the dropped port broke.
                published = ports_published.get(operand["producer"])
                if published:
                    self.assertIn(
                        port, published,
                        f"node {n['id']!r} reads port {port!r} of "
                        f"{operand['producer']!r}, which publishes {sorted(published)}")
        # And concretely: the kv_a_layernorm consumes
        # kv_a_proj_with_mqa.output_0 after kv_latent_slice absorption.
        kv_a_ln = next(
            (n for n in self._all_nodes(data)
             if n["id"].endswith("self_attn.kv_a_layernorm")),
            None,
        )
        self.assertIsNotNone(kv_a_ln, "kv_a_layernorm missing from DSv3 graph")
        self.assertEqual(len(operands.of(kv_a_ln)), 1)
        (read,) = operands.of(kv_a_ln)
        self.assertEqual(
            (read["producer"].rsplit(".", 1)[-1], operands.port_of(read)),
            ("kv_a_proj_with_mqa", "output_0"),
            f"kv_a_layernorm must read kv_a_proj_with_mqa port output_0 "
            f"through view absorption; got {read!r}",
        )

    def test_an_operand_says_what_its_reader_declared_for_that_slot(self):
        """Second route onto the stamp: take the drawn operands and ask the
        registry what the node's op declares at that position. The parts
        (q / k / select / routing …), the edge kinds, and the usages
        (value / shape) must be the declaration's,
        since the renderer is only projecting it. A node that absorbed
        something is excluded: its operands' answers come from the
        absorption rule, which is what `test_compute_graph_absorption.py`
        pins."""
        import backend.arch.ops_registry  # noqa: F401
        from backend.arch.ops_base import OP_REGISTRY

        data = self._graph(model_id="deepseek-ai/DeepSeek-V3",
                           tp_attention=8, tp_dense_ffn=8).json()
        checked = {"role": 0, "kind": 0, "usage": 0}
        for n in self._all_nodes(data):
            spec = OP_REGISTRY.get(n["op"])
            if spec is None or n.get("children"):
                continue
            for operand in operands.of(n):
                at = operand["position"]
                for field, declared, default in (
                        ("role", spec.input_roles, None),
                        ("kind", spec.input_kinds, "activation"),
                        ("usage", spec.input_usages, "value")):
                    says = declared[at] if at < len(declared) else None
                    says = None if says in (None, default) else says
                    self.assertEqual(
                        operand.get(field), says,
                        f"{n['id']}: operand {at} {field} is "
                        f"{operand.get(field)!r}, {n['op']} declares {says!r}")
                    checked[field] += says is not None
        # The route is only a route if the graph exercises it: DSv3 reads
        # keys and values against a query, and its router gathers by a mask.
        self.assertGreater(checked["role"], 0, "no operand played a declared part")
        self.assertGreater(checked["kind"], 0, "no operand carried a declared kind")

    def test_a_custom_op_operand_says_its_usage(self):
        """A spec-scoped custom op's operands carry its declared usages.

        The registry route above covers only primitives; a custom
        unpad-like op owes the same value / shape answer to the renderer,
        because view absorption asks the operand which tensor it reads."""
        from backend.arch.spec_tree import iter_tree
        from backend.rendering._consts import STYLE_BY_OP, STYLE_BY_ROLE
        from backend.rendering._node_build import NodeBuilder
        from tests.snapshots import resolve_snapshot

        resolved = resolve_snapshot("openai/gpt-oss-20b")
        declared = resolved.spec.custom_ops["mxfp4_fused_linear"]
        counterfactual = declared.model_copy(update={
            "input_usages": ("value", "shape"),
            "input_kinds": ("tokens", "activation"),
            "output_kind": "mask",
        })
        resolved.spec.custom_ops["mxfp4_fused_linear"] = counterfactual
        try:
            tree = iter_tree(resolved)

            def walk(nodes):
                for node in nodes:
                    yield node
                    yield from walk(node.children or [])

            node = next(
                ir
                for _meta, roots in tree.blocks
                for ir in walk(roots)
                if ir.op == "mxfp4_fused_linear")
            drawn = NodeBuilder(
                resolved, STYLE_BY_OP, STYLE_BY_ROLE).build_roots([node])[0]
            read = operands.of(drawn)
            self.assertEqual(len(read), 2)
            self.assertNotIn("usage", read[0])
            self.assertEqual(read[1].get("usage"), "shape")
            self.assertEqual(read[0].get("kind"), "tokens")
            self.assertNotIn("kind", read[1])
            self.assertEqual(drawn.get("output_kind"), "mask")
        finally:
            resolved.spec.custom_ops["mxfp4_fused_linear"] = declared

    def test_broadcast_absorbed_into_concat(self):
        # DSv3 MLA: the k_pe head-broadcast (GQA-MQA KV expansion) is
        # absorbed into the K-reconstruction concat — matching vLLM's
        # `k = k.new_empty(); k[.., nope:] = k_pe` in-place broadcast
        # write into the materialized K buffer.
        data = self._graph(model_id="deepseek-ai/DeepSeek-V3",
                            tp_attention=8, tp_dense_ffn=8).json()
        concats = [n for n in self._all_nodes(data) if n["op"] == "concat"]
        # At least one concat absorbed a head_broadcast.
        absorbed_broadcast = any(
            any(c["op"] == "head_broadcast" for c in n.get("children", []))
            for n in concats
        )
        self.assertTrue(
            absorbed_broadcast,
            "k_pe head_broadcast should be absorbed into the K concat",
        )

    def test_components_are_expandable_compounds(self):
        # Inside a block compound, nested components (self_attn / mlp)
        # must themselves be expandable compounds — the recursive
        # collapse the Inspector provides.
        data = self._graph(tp_attention=1, tp_dense_ffn=1).json()
        compounds = [
            n for n in self._all_nodes(data)
            if n.get("expandable") and n.get("children")
        ]
        # At least the block stack + inner components.
        self.assertGreaterEqual(len(compounds), 2)

    def test_every_operand_names_a_producer(self):
        data = self._graph(tp_attention=8, tp_dense_ffn=8).json()
        for n in self._all_nodes(data):
            self.assertIsInstance(n[operands.KEY], list)
            for operand in operands.of(n):
                self.assertIsInstance(operand["producer"], str)
                self.assertIsInstance(operands.port_of(operand), str)

    def test_missing_model_is_400(self):
        r = compute_graph(model_id="")
        self.assertEqual(r.status_code, 400)

    def test_unknown_framework_is_404(self):
        r = self._graph(framework="noframework")
        self.assertEqual(r.status_code, 404)

    def test_invalid_parallel_config_is_400(self):
        # tp_attention × cp × dp must equal per-stage; a lone mismatched
        # knob combination triggers ParallelConfig.validate errors.
        # tp_attention=3 with tp_dense_ffn=2 → group mismatch.
        r = self._graph(tp_attention=3, tp_dense_ffn=2)
        self.assertEqual(r.status_code, 400, r.text[:200])

    def test_phase_defaults_to_prefill(self):
        # Backward compat: existing callers don't pass `phase`, so the
        # default response must carry "prefill" and match the explicit
        # `?phase=prefill` topology.
        r = self._graph(tp_attention=1, tp_dense_ffn=1)
        self.assertEqual(r.status_code, 200, r.text[:200])
        self.assertEqual(r.json()["phase"], "prefill")

    def test_invalid_phase_is_400(self):
        r = self._graph(phase="midfill")
        self.assertEqual(r.status_code, 400, r.text[:200])

    # -- the workload the graph is analysed at ---------------------------

    def _kv_nodes(self, data):
        return [n for n in self._all_nodes(data) if n.get("kv")]

    def test_request_without_workload_is_one_token_at_batch_one(self):
        """A request that names no workload is the one-token, batch-one step
        it always was: the same response as naming those defaults."""
        for phase in ("prefill", "decode"):
            bare = self._graph(phase=phase)
            named = self._graph(
                phase=phase, avg_input_tokens=1, avg_output_tokens=0,
                prefix_cached_tokens=0, speculative_draft_tokens=0, batch_size=1)
            self.assertEqual(bare.status_code, 200, bare.text[:200])
            self.assertEqual(bare.json(), named.json())
            kv = self._kv_nodes(bare.json())
            self.assertTrue(kv)
            self.assertEqual({(n["kv"]["cache_len"], n["kv"]["batch"]) for n in kv},
                             {(1, 1)})

    def test_kv_amounts_follow_the_requested_step(self):
        """Prefill of N tokens writes N positions per request; decode reads
        the estimate's average cache (input + output/2) for every request of
        the batch."""
        one = self._kv_nodes(self._graph().json())[0]["kv"]
        pre = self._graph(avg_input_tokens=1024, batch_size=4)
        self.assertEqual(pre.status_code, 200, pre.text[:200])
        kv = self._kv_nodes(pre.json())[0]["kv"]
        self.assertEqual((kv["cache_len"], kv["batch"]), (1024, 4))
        for w1, w in zip(one["writes"], kv["writes"], strict=True):
            self.assertEqual(w["bytes_per_request"], 1024 * w1["bytes_per_request"])
        self.assertEqual(kv["read_bytes_per_step"], 4 * 1024 * one["read_bytes_per_step"])

        dec = self._graph(phase="decode", avg_input_tokens=1024,
                          avg_output_tokens=1024, batch_size=8)
        self.assertEqual(dec.status_code, 200, dec.text[:200])
        kv = self._kv_nodes(dec.json())[0]["kv"]
        self.assertEqual((kv["cache_len"], kv["batch"]), (1536, 8))
        self.assertEqual(kv["read_bytes_per_step"], 8 * 1536 * one["read_bytes_per_step"])

    def test_cp_prefill_draws_at_a_length_cp_divides(self):
        r = self._graph(cp=2, avg_input_tokens=1024)
        self.assertEqual(r.status_code, 200, r.text[:200])
        self.assertEqual(r.json()["phase"], "prefill")
        kv = self._kv_nodes(r.json())
        self.assertTrue(kv)
        self.assertEqual(kv[0]["kv"]["cache_len"], 1024)

    def test_cp_prefill_at_a_length_cp_cannot_split_names_the_reason(self):
        """The failure is a 400 whose body says, as a code, that the length
        does not split over the sequence world, and `detail` names the model
        input whose rows do not split."""
        for tokens in (1, 1023):
            params = {"cp": 2} if tokens == 1 else {"cp": 2, "avg_input_tokens": tokens}
            r = self._graph(**params)
            self.assertEqual(r.status_code, 400, r.text[:200])
            body = r.json()
            self.assertEqual(body["reason"], "sequence_not_divisible")
            self.assertEqual((body["extent"], body["world"], body["degree"]),
                             (tokens, "cp", 2))
            self.assertEqual(
                body["detail"],
                f"input_ids: token extent {tokens} does not divide the "
                f"sequence world degree 2")

    def test_other_failures_carry_no_reason(self):
        r = self._graph(tp_attention=3, tp_dense_ffn=2)
        self.assertEqual(r.status_code, 400, r.text[:200])
        self.assertNotIn("reason", r.json())

    def test_mla_decode_swaps_to_absorbed_topology(self):
        # Decode-time serving stacks (vLLM / SGLang / TRT-LLM) bind the
        # absorbed MLA component so kv_b_proj is folded into per-head
        # Q/O matmuls and KV cache stays in the latent (R+P) space.
        # Prefill keeps the decompressed form (explicit kv_b_proj
        # linear). DSv3 is the canonical MLA-using model.
        pre = self._graph(
            model_id="deepseek-ai/DeepSeek-V3",
            tp_attention=8, tp_dense_ffn=8, phase="prefill",
        ).json()
        dec = self._graph(
            model_id="deepseek-ai/DeepSeek-V3",
            tp_attention=8, tp_dense_ffn=8, phase="decode",
        ).json()
        self.assertEqual(pre["phase"], "prefill")
        self.assertEqual(dec["phase"], "decode")

        def _ops(data):
            return {n["op"] for n in self._all_nodes(data)}

        def _spec_ids(data):
            return {n.get("id", "") for n in self._all_nodes(data)}

        pre_ids = _spec_ids(pre)
        dec_ids = _spec_ids(dec)

        def _kv_b_linears(data):
            return [n for n in self._all_nodes(data)
                    if "kv_b_proj" in n.get("id", "") and n["op"] == "linear"]

        # Prefill runs kv_b_proj as a linear; decode keeps the stored
        # kv_b_proj and runs it as the q_absorbed_nope + v_absorbed
        # per-head matmuls instead (`module: kv_b_proj`).
        self.assertTrue(_kv_b_linears(pre),
                        "prefill MLA graph should run kv_b_proj as a linear")
        self.assertFalse(_kv_b_linears(dec),
                         "decode MLA graph should not run kv_b_proj as a linear")
        # Absorbed form's signature ops only appear in decode.
        self.assertTrue(
            any("q_absorbed_nope" in sid for sid in dec_ids),
            "decode MLA graph should contain q_absorbed_nope",
        )
        self.assertTrue(
            any("v_absorbed" in sid for sid in dec_ids),
            "decode MLA graph should contain v_absorbed",
        )
        # And prefill must NOT carry those absorbed-only leaves.
        self.assertFalse(
            any("q_absorbed_nope" in sid for sid in pre_ids),
        )

    def test_non_mla_model_unchanged_across_phases(self):
        # Llama-style attention has no decode-time topology swap. Its graph
        # still changes where the phase-bound all-reduce/RMSNorm launch sits;
        # outside that launch family the two phases must have the same nodes
        # (sanity that the MLA swap is gated on MLA presence).
        pre = self._graph(tp_attention=8, tp_dense_ffn=8, phase="prefill").json()
        dec = self._graph(tp_attention=8, tp_dense_ffn=8, phase="decode").json()
        norm_launch_ops = {
            "fused_add_rmsnorm", "allreduce_fused_rmsnorm", "all_reduce",
        }

        def structural_ids(data):
            return sorted(
                n.get("id", "") for n in self._all_nodes(data)
                if n.get("op") not in norm_launch_ops
            )

        pre_ids = structural_ids(pre)
        dec_ids = structural_ids(dec)
        self.assertEqual(pre_ids, dec_ids)

        pre_ops = {n.get("op") for n in self._all_nodes(pre)}
        dec_ops = {n.get("op") for n in self._all_nodes(dec)}
        self.assertIn("fused_add_rmsnorm", pre_ops)
        self.assertNotIn("allreduce_fused_rmsnorm", pre_ops)
        self.assertIn("allreduce_fused_rmsnorm", dec_ops)
        self.assertNotIn("fused_add_rmsnorm", dec_ops)

    def test_nodes_carry_tensor_shapes_for_edge_labels(self):
        # The frontend ELK renderer derives each edge's `dim:` label from
        # the SOURCE node's `tensor_out` (dag.js:749). Without this field
        # on the wire the graph draws naked arrows. Regression: backend
        # used to call NodeBuilder.build_roots without splatting engine
        # shapes onto the resulting dicts, so every edge label was blank.
        data = self._graph(tp_attention=1, tp_dense_ffn=1).json()
        flat = self._all_nodes(data)
        # Compute leaves should carry shape — pick concrete attention/MLP
        # operands so a regression to "no shapes anywhere" trips here.
        kinds_with_shape = {"linear", "rmsnorm", "embedding",
                             "silu_and_mul", "activation"}
        leaves_with_shape = [
            n for n in flat
            if n.get("op") in kinds_with_shape and n.get("tensor_out")
        ]
        self.assertGreater(
            len(leaves_with_shape), 5,
            "expected several leaf compute nodes to carry tensor_out; got "
            f"{len(leaves_with_shape)}. Sample missing: "
            + repr([
                n["id"] for n in flat
                if n.get("op") in kinds_with_shape and not n.get("tensor_out")
            ][:5]),
        )
        # embed_tokens is always at the top of the backbone; its tensor_out
        # is the residual stream width — a stable anchor.
        embed = next((n for n in flat if n.get("id") == "embed_tokens"), None)
        self.assertIsNotNone(embed)
        self.assertTrue(embed.get("tensor_out"))
        self.assertTrue(embed["tensor_out"].startswith("["))

    def test_multi_output_fused_leaves_emit_tensor_outs(self):
        # vLLM-fused merged_column_parallel_linear has multiple output
        # ports (kv_a / q_a stacked) — its main shape_out is None but
        # `shape_outs[port]` carries the per-port shapes the frontend
        # needs for edges that consume a specific port. Make sure the
        # multi-output channel survives serialization.
        data = self._graph(
            model_id="deepseek-ai/DeepSeek-V3",
            tp_attention=8, tp_dense_ffn=8, ep_moe=8,
        ).json()
        flat = self._all_nodes(data)
        mcpl = [n for n in flat if n.get("op") == "merged_column_parallel_linear"]
        self.assertTrue(mcpl, "expected merged_column_parallel_linear nodes")
        with_ports = [n for n in mcpl if n.get("tensor_outs")]
        self.assertTrue(
            with_ports,
            "merged_column_parallel_linear should carry tensor_outs per port",
        )
        sample = with_ports[0]["tensor_outs"]
        self.assertTrue(all(v.startswith("[") for v in sample.values()))

    def test_a_compound_and_the_nodes_it_absorbed_carry_their_own_shapes(self):
        data = self._graph(model_id="google/gemma-4-12B-it").json()
        compounds = [n for n in self._all_nodes(data)
                     if n.get("op") == "fused_qk_rope"]
        self.assertTrue(compounds, "gemma-4 should fuse q/k rope at vLLM")
        for c in compounds:
            self.assertIsNone(
                c.get("tensor_out"),
                f"{c['id']} publishes only {sorted(c.get('tensor_outs') or ())}"
                f" — it has no main output to report",
            )
            self.assertEqual(
                sorted(c.get("tensor_outs") or ()), ["k_out", "q_out"])
            absorbed = c.get("children") or []
            self.assertTrue(absorbed, f"{c['id']} absorbed nothing")
            for child in absorbed:
                self.assertTrue(
                    child.get("tensor_out"),
                    f"absorbed {child['id']} lost its pre-fusion shape",
                )
            self.assertEqual(
                {child["tensor_out"] for child in absorbed},
                set(c["tensor_outs"].values()),
                "the compound's ports are exactly what its members produce",
            )

    def test_parallel_fused_linears_expand_with_per_rank_weight_dims(self):
        data = self._graph(
            model_id="meta-llama/Llama-2-7b-hf",
            tp_attention=8, tp_dense_ffn=8,
        ).json()
        qkvs = [n for n in self._all_nodes(data)
                if n.get("op") == "qkv_parallel_linear"]
        self.assertTrue(qkvs, "llama-2-7b should fuse qkv at vLLM")
        self.assertTrue(all(n.get("style") == "fused" for n in qkvs), qkvs)
        kids = [
            c for n in qkvs for c in (n.get("children") or [])
            if c.get("op") == "linear" and str(c.get("id") or "").endswith("q_proj")
        ]
        self.assertTrue(kids, "fused qkv absorbed no q_proj")
        for kid in kids:
            self.assertTrue((kid.get("detail") or "").startswith("W:"), kid)
            self.assertNotIn(
                "→4,096", kid.get("detail") or "",
                f"absorbed {kid['id']} still shows the unsharded out dim",
            )

    def test_tp_linears_show_per_rank_weight_dims(self):
        # Overlay is keyed by uid from the walk's per-rank shapes.
        # o_proj is row-parallel: TP=8 shards the 4,096 input, not the
        # output. The unsharded label would be W:4,096→4,096.
        data = self._graph(
            model_id="meta-llama/Llama-2-7b-hf",
            tp_attention=8, tp_dense_ffn=8,
        ).json()
        o_proj = [
            n for n in self._all_nodes(data)
            if n.get("op") == "linear" and str(n.get("id")).endswith("o_proj")
        ]
        self.assertTrue(o_proj, "llama-2-7b block has no o_proj")
        for n in o_proj:
            self.assertEqual(
                n.get("detail"), "W:512→4,096",
                f"{n['id']} is not showing the TP=8 weight",
            )

    def test_a_graph_is_refused_without_a_card_the_sheet_carries(self):
        """A card nobody can resolve, no graph. A kernel the framework
        dispatches only on a device or a capability is not claimed for a
        deployment nobody described, so such a request would answer with a
        graph no card runs — silently, and only in the regions that card
        decides.

        Three ways to name no card, and the empty string comes first
        because it is the one a caller reaches by accident: a page that
        forgot to fill the field in, or a sink that wrote the key with
        nothing behind it. A missing parameter at least looks missing; `""`
        and a typo (`H100` for `H100-SXM`) are what resolve to a card-free
        deployment without looking like anything.
        """
        global _CLIENT
        if _CLIENT is None:
            _CLIENT = TestClient(app)
        for sku in ("", "H100", None):
            with self.subTest(gpu_sku=sku):
                params = {"model_id": "meta-llama/Llama-2-7b-hf"}
                if sku is not None:
                    params["gpu_sku"] = sku
                r = _CLIENT.get("/inference/compute-graph", params=params)
                self.assertEqual(r.status_code, 422, r.text[:300])
                # Either the parameter or the sheet, by name.
                self.assertRegex(r.text, r"gpu_sku|GPU SKU")

    def test_the_card_reaches_the_fusion_rewrite(self):
        """The drawn graph is the one THAT CARD runs: a card-gated plan
        fires only because the request named a card.

        The premise is read off the binding tables, not asserted here. A
        dispatch's card half is a predicate over the card's variables
        (`DispatchCondition.card_predicate`, asked through `Answers` as a
        build asks it), so the op below is checked to be one whose
        predicate holds on this card and fails on the card nobody
        described. This case therefore cannot pass by the gate
        disappearing: drop the `when:` and the premise fails, and the case
        is re-read rather than silently satisfied.

        Llama and Qwen3 cannot stand in — their fused sets are identical
        with and without a card, which is why every other case in this file
        was blind to a card-free graph.
        """
        from backend.arch.eval.domain import Answers
        from backend.inference.framework_bindings import (CardEnvironment,
                                                          UNKNOWN_CARD,
                                                          get_binding)
        from backend.inference.gpu_specs import get_gpu

        held = CardEnvironment.of(get_gpu("H100-SXM"))

        def gated(op_name):
            """Whether this op runs on the card and not on no card."""
            for name, impl in get_binding("vllm").op_implementations:
                if name != op_name:
                    continue
                for when in impl.whens:
                    predicate = when.card_predicate()
                    if (Answers(held).decide(predicate)
                            and not Answers(UNKNOWN_CARD).decide(predicate)):
                        return True
            return False

        self.assertTrue(gated("mla_q_concat_kv_insert"),
                        "premise: vLLM gates this launch on the card")

        data = compute_graph(model_id="deepseek-ai/DeepSeek-V3",
                             phase="decode", gpu_sku="H100-SXM").json()
        drawn = {n["op"] for n in self._all_nodes(data)
                 if n.get("style") == "fused"}
        self.assertIn("mla_q_concat_kv_insert", drawn)

    def test_the_draft_forward_is_drawn_at_its_own_width(self):
        """A speculative decode step runs two forwards, and `forward` picks
        which one the graph is. The draft forward is one token per sequence
        through the MTP stack whatever K the step verifies
        (`SpeculativeDraft.tokens_per_forward`), so its MTP launches are
        drawn a factor of K + 1 narrower than the verify forward's — which
        is exactly what the draft's own per-op table
        (`per_op_timing_draft`) priced them at.

        Asserted on the MTP block, because the request names K = 3 and the
        two answers differ on nothing else: same card, same mesh, same
        batch. Both answers carry the whole program — a draft answer is the
        STEP that forward runs on, as `capacity` walks it, with
        `forward_stacks` naming what runs in it — so this compares the same
        nodes under the two widths. The backbone nodes of a draft answer
        are therefore drawn at a width no forward runs; that is the
        endpoint's documented shape, not something this case asserts is
        right.
        """
        shapes = {}
        for forward in ("step", "draft"):
            # One rank: the widths this case compares are the workload's,
            # not the mesh's, and a 64-rank walk costs an order more.
            data = compute_graph(model_id="deepseek-ai/DeepSeek-V3",
                                 phase="decode", gpu_sku="H100-SXM",
                                 speculative_draft_tokens=3, batch_size=8,
                                 forward=forward).json()
            self.assertEqual(data["forward"], forward)
            shapes[forward] = {
                n["uid"]: n.get("tensor_out") for n in self._all_nodes(data)
                if n.get("uid") is not None and "@mtp" in (n.get("id") or "")}
        self.assertEqual(data["forward_stacks"], ["mtp"])
        self.assertTrue(shapes["draft"], "premise: the MTP stack is drawn")
        self.assertEqual(set(shapes["step"]), set(shapes["draft"]),
                         "the same launches, at two widths")
        narrower = [u for u in shapes["draft"]
                    if shapes["draft"][u] != shapes["step"][u]]
        self.assertTrue(narrower,
                        "the draft forward is drawn at the verify width")
        # One of them, spelled out: the hidden state of a one-token forward.
        self.assertIn("[8,1,7168]", set(shapes["draft"].values()))
        self.assertIn("[8,4,7168]", set(shapes["step"].values()))

    def test_the_draft_forward_runs_on_the_stage_its_graph_is_placed_on(self):
        """A draft forward is the walk `SpeculativeDraft.walk` states, and
        that statement includes the pipeline stage: the MTP stack is placed
        after its latest computed input, so it lives on the LAST stage and
        no other stage runs a draft forward.

        Asked for that stage the graph is drawn; asked for another it is
        refused, naming the stage that runs it. Both answers come from the
        stage the walk names, so a reader that stopped asking for it — and
        built the draft forward with the step's own stage, or none — fails
        here: stage 0 would answer 200 with a picture of a pipeline stage
        where nothing drafts.
        """
        elsewhere = compute_graph(
            model_id="deepseek-ai/DeepSeek-V3", phase="decode", pp=2,
            pp_rank=0, speculative_draft_tokens=3, forward="draft")
        self.assertEqual(elsewhere.status_code, 400, elsewhere.text[:300])
        detail = elsewhere.json()["detail"]
        self.assertIn("stage 1", detail)
        self.assertIn("stage 0 runs none of it", detail)

        there = compute_graph(
            model_id="deepseek-ai/DeepSeek-V3", phase="decode", pp=2,
            pp_rank=1, speculative_draft_tokens=3, forward="draft")
        self.assertEqual(there.status_code, 200, there.text[:300])
        answer = there.json()
        self.assertEqual(answer["stage"]["rank"], 1)
        self.assertTrue([n for n in self._all_nodes(answer)
                         if "@mtp" in (n.get("id") or "")],
                        "the stage that drafts draws the draft graph")

        # Naming no rank asks for the forward, and the forward runs on one
        # stage: the answer is that stage's, and says which. The whole
        # pipeline is a picture of no forward — the stages that run none of
        # it are in it — and publishing one with `stage: null` would not
        # even say which build it was.
        unnamed = compute_graph(
            model_id="deepseek-ai/DeepSeek-V3", phase="decode", pp=2,
            speculative_draft_tokens=3, forward="draft")
        self.assertEqual(unnamed.status_code, 200, unnamed.text[:300])
        self.assertEqual(unnamed.json()["stage"]["rank"], 1)
        self.assertEqual(unnamed.json()["graph"], answer["graph"])

    def test_a_forward_no_step_runs_is_refused(self):
        """Three ways to ask for a forward that does not exist. A graph
        drawn for the wrong forward is a picture of the wrong step, and the
        rows beside it would say so in shapes only — so the endpoint
        refuses rather than falling back on the step's own forward."""
        for params, expect in (
            # A model with no MTP stack drafts nothing: the refusal is
            # `SpeculativeDraft`'s own, the one the estimate gives.
            ({"model_id": "Qwen/Qwen3-8B", "phase": "decode",
              "forward": "draft"}, "MTP"),
            ({"model_id": "deepseek-ai/DeepSeek-V3", "phase": "prefill",
              "forward": "draft"}, "decode"),
            ({"phase": "decode", "forward": "verify"}, "forward"),
        ):
            with self.subTest(**params):
                r = compute_graph(**params)
                self.assertEqual(r.status_code, 400, r.text[:300])
                self.assertIn(expect, r.json()["detail"])

    def test_serialize_post_tree_requires_the_pre_fusion_walk(self):
        from backend.rendering._compute_graph import serialize_post_tree
        with self.assertRaises(TypeError):
            serialize_post_tree(object(), object())


class TestAbsorbHostDeclaration(unittest.TestCase):
    def test_view_hosts_follow_the_declarations(self):
        """`ops.hosts_views` derives which kernels take an adjacent view
        into their prologue/epilogue. It still answers yes for every op and
        fused op the hand-kept lists it replaced named, and no for a GEMM,
        the attention kernel and a fused op built around either."""
        from backend.arch.ops import OP_REGISTRY, hosts_views
        from backend.inference.fusion_plans import FUSION_SCHEMES

        rotations = [name for name, spec in OP_REGISTRY.items()
                     if spec.rotary_position_axes]
        for op in ("rmsnorm", "layernorm", "silu", "gelu", "gelu_tanh",
                   "mul", "add", "sigmoid", "concat", *rotations):
            self.assertTrue(hosts_views((op,)), op)
        for op in ("linear", "attention_score", "attention_apply",
                   "transpose", "all_reduce"):
            self.assertFalse(hosts_views((op,)), op)
        for fused in ("silu_and_mul", "gelu_and_mul", "fused_qk_rope",
                      "fused_qk_norm_rope", "fused_add_rmsnorm",
                      "allreduce_fused_rmsnorm"):
            self.assertTrue(
                hosts_views(FUSION_SCHEMES[fused].naive_pattern.ops()), fused)
        for fused in ("flash_attention", "fused_moe", "gated_act_ffn"):
            self.assertFalse(
                hosts_views(FUSION_SCHEMES[fused].naive_pattern.ops()), fused)


if __name__ == "__main__":
    unittest.main()


class TestEveryRefNamesItsProducer(unittest.TestCase):
    """A ref resolves by identity — the fused node's port, a stack's last
    block group, a stage across a pipeline cut — or the graph refuses to
    build. Nothing is dropped and nothing falls back to the backbone."""

    def _graph(self, model_id, **params):
        r = compute_graph(model_id=model_id, **params)
        self.assertEqual(r.status_code, 200, r.text[:300])
        return r.json()["graph"]

    @staticmethod
    def _flat(nodes):
        return TestComputeGraphEndpoint._flatten(nodes)

    def test_swiglu_reads_both_ports_of_the_merged_projection(self):
        for model in ("zai-org/GLM-5", "meta-llama/Llama-3.2-3B"):
            nodes = self._flat(self._graph(model)["nodes"])
            merged = {n["id"] for n in nodes
                      if n.get("op") == "merged_column_parallel_linear"}
            gated = [n for n in nodes if n.get("op") == "silu_and_mul"]
            self.assertTrue(gated, model)
            for fused in gated:
                ports = {}
                for child in fused["children"]:
                    for operand in operands.of(child):
                        if operand["producer"] in merged:
                            ports[child["op"]] = operands.port_of(operand)
                with self.subTest(model=model, node=fused["id"]):
                    self.assertEqual(ports, {"silu": "output_0",
                                             "mul": "output_1"})

    def test_the_step_receives_what_the_vision_encoder_hands_over(self):
        """The vision tower runs in its own encode walk; the step reads its
        merger output as a shaped boundary input."""
        graph = self._graph("Qwen/Qwen3.8-27B")
        nodes = self._flat(graph["nodes"])
        handed = next(n for n in nodes
                      if n["id"] == "model.visual")
        self.assertEqual(handed["op"], "input")
        self.assertTrue(handed.get("tensor_out"))
        self.assertFalse([n for n in nodes if n.get("aux_kind") == "vision"])
        self.assertTrue([e for e in graph["edges"]
                         if e["src"] == handed["id"] and e.get("shape")])

    def test_a_stack_is_read_at_its_last_block_group(self):
        graph = self._graph("deepseek-ai/DeepSeek-V4-Flash")
        stacks = [n["id"] for n in graph["nodes"]
                  if n.get("op") == "block_stack" and not n.get("aux_kind")]
        self.assertGreater(len(stacks), 1)
        readers = [n for n in self._flat(graph["nodes"])
                   if n["id"].startswith("hc_head")
                   and any(ref in stacks for ref in operands.producers(n))]
        self.assertTrue(readers)
        for n in readers:
            self.assertEqual(
                [ref for ref in operands.producers(n) if ref in stacks],
                [stacks[-1]], n["id"])

    def test_a_later_stage_receives_what_an_earlier_one_sent(self):
        graph = self._graph("meta-llama/Llama-3.2-3B", pp=2, pp_rank=1)
        recv = [n for n in graph["nodes"] if n.get("op") == "recv"]
        self.assertEqual([n["label"] for n in recv], ["recv from stage 0"])
        ids = {n["id"] for n in graph["nodes"]}
        for n in graph["nodes"]:
            for producer in operands.producers(n):
                self.assertIn(producer, ids, n["id"])


class TestAFusedModelLevelSpanReadsItsInputs(unittest.TestCase):
    """Qwen3.8-Flash-Next's final hyper-connection mixer is written on the
    model spine, and vLLM's `hc_silu` absorbs two of its ops. The fused node
    reads what the first absorbed op read; no ref names the absorbed one."""

    def test_the_final_mixer_kernel_reads_the_down_projection(self):
        r = compute_graph(model_id="Qwen/Qwen3.8-Flash-Next",
                          framework="vllm")
        self.assertEqual(r.status_code, 200, r.text[:300])
        nodes = TestComputeGraphEndpoint._flatten(r.json()["graph"]["nodes"])
        prefix = "model.language_model.hyper_connection_mixer."
        kernel = [n for n in nodes if n.get("op") == "hc_silu"
                  and n["id"].startswith(prefix)]
        self.assertEqual(len(kernel), 1, [n["id"] for n in kernel])
        self.assertEqual(operands.producers(kernel[0]),
                         [prefix + "input_mix_weight_down"])
        for n in nodes:
            self.assertNotIn(prefix + "mix_scale", operands.producers(n))
