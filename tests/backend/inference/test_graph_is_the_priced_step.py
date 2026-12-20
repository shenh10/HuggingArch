"""The compute graph the inference page draws is the step its table prices.

The page shows one step twice: `/inference/compute-graph` draws it, and
`/inference/estimate`'s `per_op_timing*` rows price it, launch by launch. They
are two answers from two routes, each resolving its own deployment from the
request, so nothing but a test makes them the same step — and when they drift
the page does not break, it just shows a picture of one deployment beside the
numbers of another.

The law: the FUSED launches the graph draws are exactly the fused launches the
table prices. A fused node is unambiguously one launch on both sides — the
graph draws it in place of the subgraph it replaced, and the table bills it in
place of those rows — so the two sets are comparable with nothing to map.
Counts are not compared (the graph collapses a layer stack into one `×N`
compound while the rows are per template), only WHICH fused launches each side
says the step runs.

That set is where a dropped deployment fact shows up: a fused launch the
framework claims only on some card is one node in the graph and one row in the
table, so a side that did not hear which card this is reports the naive chain
instead. This is the check the compute graph lacked while the page drew
DeepSeek-V3's decode without `mla_q_concat_kv_insert` — the rows had it, the
picture did not.

The free layout ops are presented differently by the two sides rather than
disagreeing: the table lists a view (`transpose`, `view_split`, `permute`) as
its own row at `t_sol_s == 0`, while the graph folds it into the neighbour that
executes it (`ops.hosts_views`). That difference is asserted here rather than
excluded — an op only one side names has to be free on the side that names it,
so nothing that carries cost can hide in the gap. Excluding it would have left
"no launch-bearing op is in there" as a sentence somebody measured once.

The two sides share no arithmetic: the rows come from the serving pipeline's
per-op timing, the picture from the post-pass tree serialized for the renderer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import dataclasses
from typing import Any, Callable, Dict, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from fastapi.testclient import TestClient

from backend.api import app
from backend.inference.framework_bindings import get_binding


#: (model, mesh) per case. DeepSeek-V3 comes first because it is the case that
#: goes red when a deployment fact goes missing: its decode graph is card-gated
#: (`mla_q_concat_kv_insert`), while Qwen3-8B draws the same launches on every
#: card and so can only catch a coarser drift. Each mesh is one the model
#: actually opens at: DeepSeek-V3 over 64 ranks (attention DP=8 × TP=8, experts
#: spanning the whole stage), Qwen3-8B on a 2-rank TP pair.
CASES = [
    ("deepseek-ai/DeepSeek-V3",
     {"pp": 1, "tp_attention": 8, "tp_dense_ffn": 8, "tp_moe_expert": 1,
      "ep_moe": 64, "cp": 1, "dp_attention": 8, "dp_replicas": 1}),
    ("Qwen/Qwen3-8B",
     {"pp": 1, "tp_attention": 2, "tp_dense_ffn": 2, "tp_moe_expert": 1,
      "ep_moe": 1, "cp": 1, "dp_attention": 1, "dp_replicas": 1}),
]


def _fused_drawn(nodes) -> Set[str]:
    """The ops of every fused launch the graph draws, through the compounds. A
    fused node IS the launch — its children are the subgraph it replaced,
    which the framework does not run, so the walk does not descend into it."""
    out: Set[str] = set()
    for node in nodes:
        if node.get("style") == "fused":
            out.add(node["op"])
            continue
        out |= _fused_drawn(node.get("children") or ())
    return out


def _leaf_ops_drawn(nodes) -> Dict[str, Set[str]]:
    """Every leaf op the graph draws, to the styles it was drawn with. A
    fused node is a leaf here too (its children are the subgraph it
    replaced). The styles are the renderer's own statement of what a node
    is: `view` is a free reinterpret folded into its host, `io` the step's
    own input."""
    out: Dict[str, Set[str]] = {}
    for node in nodes:
        children = node.get("children") or []
        if node.get("style") == "fused" or not children:
            out.setdefault(node["op"], set()).add(node.get("style") or "")
            continue
        for op, styles in _leaf_ops_drawn(children).items():
            out.setdefault(op, set()).update(styles)
    return out


#: Draft tokens the speculative case asks for. Any K > 0 makes the point: the
#: draft forward is one token per sequence whatever K is, so K + 1 is the
#: factor between the two forwards' widths.
SPEC_DRAFT_TOKENS = 3


#: The server options the step is priced with. A dispatch reads an option's
#: VALUE (vLLM's `moe_backend` picks between MoE kernels), and the graph query
#: carries them as the estimate body does (`framework_options`), so a route
#: that dropped them would be answering about the framework's defaults.
FRAMEWORK_OPTIONS = {"moe_backend": "deep_gemm"}


def _estimate_body(model_id: str, parallel: Dict[str, int], *,
                   draft_tokens: int = 0) -> Dict[str, Any]:
    """The estimate request the law prices its step with — every deployment
    fact it can state, stated (`test_the_law_states_every_fact_that_shapes_the
    _step` holds this to the request model's own field list, and the mesh to
    `ParallelConfig`'s). Nothing here is an endpoint default: a fact both
    routes would default the same way is a fact this law cannot see being
    dropped."""
    body: Dict[str, Any] = {
        "model_id": model_id, "gpu_sku": "H100-SXM", "framework": "vllm",
        "framework_options": dict(FRAMEWORK_OPTIONS),
        "precision": {"preset": "kv_fp8"},
        "parallel": {
            **parallel,
            "ep_load_factor": 1.3,
            # The mesh fields the axes above do not name, stated so the two
            # routes cannot default them apart. Both are at their identity
            # on purpose: `dcp=2` wants a cache long enough to split (the
            # engine refuses it at this workload) and Megatron-SP is refused
            # on MLA's cached latent, so a non-default here would refuse the
            # estimate rather than exercise the law.
            "dcp": 1,
            "sequence_parallel": False,
            "cp_scheme": "pcp",
            "dsa_indexer_cache": "sharded",
        },
        "avg_input_tokens": 1024, "avg_output_tokens": 128,
        "prefix_cached_tokens": 256,
        "decode_batch_size": 64,
    }
    if draft_tokens:
        body["speculative_draft_tokens"] = draft_tokens
        body["speculative_draft"] = "recursive"
    return body


#: How each fact the body states is written onto the graph query: the one
#: mapping both routes are asked through, so a fact stated for one of them
#: cannot fail to reach the other. The gate below holds its keys against the
#: body's, which is what the hand-copied query it replaced could not do — add
#: a fact to the body, forget it here, and the law would have compared two
#: deployments while reporting one.
def _nest(axis: str):
    return lambda value, query: query.update({axis: value})


BODY_TO_QUERY: Dict[str, Any] = {
    "model_id": _nest("model_id"),
    "gpu_sku": _nest("gpu_sku"),
    "framework": _nest("framework"),
    "framework_options": lambda v, q: q.update(
        {"framework_options": json.dumps(v)}),
    "precision": lambda v, q: q.update({"precision": json.dumps(v)}),
    "avg_input_tokens": _nest("avg_input_tokens"),
    "avg_output_tokens": _nest("avg_output_tokens"),
    "prefix_cached_tokens": _nest("prefix_cached_tokens"),
    "speculative_draft_tokens": _nest("speculative_draft_tokens"),
    # The mesh is flat on the query, one parameter per axis, with ρ beside it
    # (a workload input the request carries in the same block).
    "parallel": lambda v, q: q.update(v),
}

#: Facts the body states that the query states ANOTHER way, each with how.
#: Not "no query form": a fact in here is carried, by the named parameter.
STATED_OTHERWISE = {
    "speculative_draft": (
        "`forward=draft` is this route's statement that the step drafts: it "
        "asks for the draft forward's graph, and is refused exactly where "
        "the estimate refuses to price one"),
    "decode_batch_size": (
        "`batch_size` carries the batch the estimate REPORTS, which is the "
        "one the step ran — a deployment may admit fewer requests than the "
        "body asks for"),
}


def _step(client: TestClient, model_id: str, parallel: Dict[str, int],
          *, draft_tokens: int = 0,
          ) -> Tuple[Dict[str, Any], Callable[..., Dict[str, Any]]]:
    """One decode step as the page reads it: the estimate, then the graph for
    the deployment and the batch that estimate ran. `draft_tokens` asks for
    the speculative draft beside the verify forward (MTP models only)."""
    body = _estimate_body(model_id, parallel, draft_tokens=draft_tokens)
    estimate = client.post("/inference/estimate", json=body)
    assert estimate.status_code == 200, estimate.text[:400]
    priced = estimate.json()
    decode = priced["phases"]["decode"]
    assert not decode.get("time_unpublished_reason"), decode

    def graph_for(forward: str = "step") -> Dict[str, Any]:
        """The graph of one forward of that step, written from the one body
        above through `BODY_TO_QUERY` — so a fact that reaches only one of
        the two routes cannot hide here."""
        query: Dict[str, Any] = {"phase": "decode", "forward": forward,
                                 "batch_size": decode["batch"]}
        for name, value in body.items():
            write = BODY_TO_QUERY.get(name)
            if write is not None:
                write(value, query)
        answer = client.get("/inference/compute-graph", params=query)
        assert answer.status_code == 200, answer.text[:400]
        return answer.json()

    return priced, graph_for


def _out_shapes_of_row(row) -> list:
    """A row's output shapes in the graph's `[a,b,c]` spelling — one, or one
    per port for a multi-output launch."""
    if row.get("shape_out"):
        return ["[" + ",".join(str(x) for x in row["shape_out"]) + "]"]
    return ["[" + ",".join(str(x) for x in shape) + "]"
            for shape in (row.get("shape_outs") or [])]


def _out_shapes_of_node(node) -> list:
    if node.get("tensor_out"):
        return [node["tensor_out"]]
    return list((node.get("tensor_outs") or {}).values())


def _fused_by_uid(nodes, out=None) -> Dict[int, Any]:
    """Every fused launch the graph draws, by the uid it carries — the
    identity it shares with the row that priced it."""
    out = {} if out is None else out
    for node in nodes:
        if node.get("style") == "fused":
            if node.get("uid") is not None:
                out[node["uid"]] = node
            continue
        _fused_by_uid(node.get("children") or (), out)
    return out


@pytest.mark.regression  # one estimate and two graphs
def test_a_fused_row_and_its_drawn_launch_are_one_node():
    """Each fused row's launch is drawn, at the row's own shapes, in the
    graph of the step THAT TABLE was timed on.

    The law above compares which fused launches each side says the step
    runs. This one is per launch, because a step runs the same fused op
    many times and a reader has to be able to tell a row's launch from its
    namesakes: DeepSeek-V3's decode draws `allreduce_fused_rmsnorm` in the
    3 dense layers, the 58 MoE layers and the MTP block, and the popover
    that opens a row's absorbed subgraph used to find them by op name and
    show whichever was drawn first. `uid` is the identity both sides carry
    (the node of the walk), so the join needs no name matching at all; the
    shapes are then the check that the two sides walked the same step.

    The draft table is the case that shows why the step matters. A
    speculative decode step runs two forwards: the verify forward over
    K + 1 positions, and K draft forwards of one token per sequence through
    the MTP stack. Both are in the one decode graph, so a draft row's uid
    resolves against the verify forward's picture too — and silently, with
    the right op, the right absorbed ops and `[B, K+1, …]` where the row
    beside it says `[B, 1, …]`.
    """
    client = TestClient(app)
    model_id, parallel = CASES[0]
    priced, graph_for = _step(client, model_id, parallel,
                              draft_tokens=SPEC_DRAFT_TOKENS)
    draft = priced["phases"]["decode"]["speculative_draft"]
    assert draft, (
        f"premise: {model_id} prices a draft forward beside the verify one")
    # Which forward the draft's rows are is read off the wire, as the page
    # reads it (`SpeculativeDraft.FORWARD`): a producer that stopped
    # publishing it would take this law's draft half with it instead of
    # leaving the page silently opening the verify forward's picture.
    assert draft["forward"] == "draft", draft.get("forward")

    for rows_key, forward in (("per_op_timing_draft", draft["forward"]),
                              ("per_op_timing_decode", "step")):
        drawn = _fused_by_uid(graph_for(forward)["graph"]["nodes"])
        rows = [row for row in priced[rows_key]
                if row.get("source") == "theoretical_fused"]
        assert rows, f"premise: {rows_key} prices fused launches"
        for row in rows:
            node = drawn.get(row["uid"])
            assert node is not None, (
                f"{rows_key}: the table prices launch uid {row['uid']} "
                f"({row['op']}) the graph draws no fused node for")
            assert node["op"] == row["op"], (
                f"{rows_key}: uid {row['uid']} is {row['op']} in the table "
                f"and {node['op']} in the graph")
            assert _out_shapes_of_node(node) == _out_shapes_of_row(row), (
                f"{rows_key}: {row['op']} (uid {row['uid']}) is drawn at "
                f"{_out_shapes_of_node(node)} and priced at "
                f"{_out_shapes_of_row(row)} — the two sides walked "
                f"different steps")


@pytest.mark.regression  # one estimate and one graph per case
@pytest.mark.parametrize("model_id,parallel", CASES,
                         ids=[model for model, _ in CASES])
def test_the_graph_draws_the_fused_launches_the_table_prices(model_id, parallel):
    priced, graph_for = _step(TestClient(app), model_id, parallel)
    drawn = graph_for()
    row_ops = [row for row in priced["per_op_timing_decode"]]
    # Which ops are fusions at all is the registry's answer, not a list here.
    fusions = set(get_binding("vllm").fused_ops())
    rows = {row["op"] for row in row_ops} & fusions
    launches = _fused_drawn(drawn["graph"]["nodes"])
    assert rows, f"{model_id}: the table prices no fused launch at all"
    assert rows - launches == set(), (
        f"{model_id}: the table prices fused launches the graph does not "
        f"draw: {sorted(rows - launches)}")
    assert launches - rows == set(), (
        f"{model_id}: the graph draws fused launches the table does not "
        f"price: {sorted(launches - rows)}")

    # And nothing that carries cost is named by one side only.
    drawn_ops = _leaf_ops_drawn(drawn["graph"]["nodes"])
    priced_ops = {row["op"] for row in row_ops}
    for op in sorted(priced_ops - set(drawn_ops)):
        costs = [row["op"] for row in row_ops
                 if row["op"] == op and float(row.get("t_sol_s") or 0.0) > 0.0]
        assert not costs, (
            f"{model_id}: the table prices {op} at a cost the graph draws no "
            f"launch for")
    for op, styles in sorted(drawn_ops.items()):
        if op in priced_ops:
            continue
        assert styles <= {"view", "io"}, (
            f"{model_id}: the graph draws {op} as {sorted(styles)}, which is "
            f"a launch, and the table prices no row for it")


#: Why each estimate-request field is NOT in the body the law prices its step
#: with. A field that shapes the step has to be stated there — the law compares
#: two routes under the facts it states, and a fact it states nowhere is a fact
#: it cannot see one route dropping (the card and ρ were exactly that: the
#: graph query carried neither, and nothing was red).
#:
#: Grouped by the reason, because the reason is the content. Nothing derivable
#: is listed: the measurement knobs are declared on the fields themselves
#: (`measurement_only`, and `exclude` for the scope) and are read off that
#: declaration below, not named here.
from backend.inference.pricing_policy import PricingPolicy

PRICES_ONLY = {
    "a budget or an accounting choice: it moves the numbers a step costs. "
    "Each reaches the KV headroom and so the batch a step is ADMITTED at, "
    "which is every shape's first axis — inert here only because the body "
    "pins `decode_batch_size` (`capacity`'s `eff_decode_batch` takes the "
    "override over the headroom rung). Unpin the batch and this group has "
    "to be re-read": (
        "weight_bytes_total", "gpu_memory_fraction", "num_gpus",
        "include_aux_weights", "host_offload", "kv_transfer_bw_gbps",
        "acceptance_rate",
    ),
    "a roofline floor: it sets what a launch's time is compared against, "
    "not that the launch is there (owned by RooflineFloors)":
        PricingPolicy.floor_field_names(),
    "communication-overlap scheduling over already-built launches: changes "
    "how compute and collective times hide behind one another on the "
    "critical path, not which launches exist or their shapes (owned by "
    "OverlapPolicy)":
        PricingPolicy.overlap_field_names(),
    "a deployment choice that reaches only the kernel IDENTITY a row is "
    "looked up by (`kernel_dispatches`' `when: kv_block_size`), which is a "
    "measured fact; the launches and their shapes are the same": (
        "kv_block_size",
    ),
    "the prefill step's scheduler: how much prefill a step admits and what "
    "the encoder cache may hold. This law walks the decode step, so it is "
    "out of range here rather than inert": (
        "prefill_chunk_size",
    ),
    "a communication/compute overlap plan: it changes only the critical "
    "path the SOL projection reports, not which launches the graph draws, "
    "their shapes, FLOPs, bytes, or wire volume": (
        "overlap_mode", "overlap_features",
    ),
}

#: Fields that DO shape a step — just not the one this law walks. Named, not
#: dropped: each is a case this file does not cover yet.
SHAPES_ANOTHER_STEP = {
    "media": "the encode step's items; this law walks the decode step",
    "encode_batch_size": "the encode step's requests",
    "prefill_batch_size": "the prefill step's requests",
    "decode": "a disaggregated pair's decode side is its own deployment",
}

#: Mesh fields the body does not state, with why. `world_degrees` is the
#: RESOLVED world table (`Deployment.world_degrees`, filled from the dim
#: registry), not a fact a request states — the law would be stating an
#: answer, and the graph query has no parameter for it by the same reasoning.
MESH_NOT_STATED = {
    "world_degrees": "the resolved world table, derived from the mesh above",
}


def _measurement_only(field) -> bool:
    """Whether the request itself declares this field a measured-track knob
    (`_models.measurement_only`, or the scope, which is excluded from the
    body it keys)."""
    return bool((field.json_schema_extra or {}).get("measurement_only")
                or field.exclude)


def test_the_law_states_every_fact_that_shapes_the_step():
    """Every field of the estimate request is either stated in the body the
    law prices with, declared a measured-track knob, or classified above. No
    field falls through — and every fact the body states is written onto the
    graph query by `BODY_TO_QUERY` or carried another way by name.

    This is the parity gate the original defect needed: a deployment fact can
    be honoured by `/inference/estimate` and not reach
    `/inference/compute-graph` (the card, ρ, the server options until
    `framework_options` replaced a list of flag names, `dcp` until this
    change), and the two answers then describe different steps with nothing
    going red. Whoever adds a field to the request has to say which it is;
    whoever states one in the body cannot forget to send it.
    """
    from backend.inference.parallel_config import ParallelConfig
    from backend.api._models import InferenceEstimateRequest

    body = _estimate_body("deepseek-ai/DeepSeek-V3", CASES[0][1],
                          draft_tokens=SPEC_DRAFT_TOKENS)
    stated = set(body)
    priced_only = {name for names in PRICES_ONLY.values() for name in names}
    measured_only = {name for name, field
                     in InferenceEstimateRequest.model_fields.items()
                     if _measurement_only(field)}
    classified = (stated | priced_only | measured_only
                  | set(SHAPES_ANOTHER_STEP))
    declared = set(InferenceEstimateRequest.model_fields)

    assert declared - classified == set(), (
        "estimate request fields neither stated by the law nor classified: "
        f"{sorted(declared - classified)} — state it in `_estimate_body` if "
        "it can change which launches a step runs or their shapes, else say "
        "why not in `PRICES_ONLY` / `SHAPES_ANOTHER_STEP`")
    assert classified - declared == set(), (
        "classified fields the request no longer has: "
        f"{sorted(classified - declared)}")
    assert measured_only, "premise: the request declares its measured knobs"
    # The groups are disjoint: a field is stated, priced-only, measured-only,
    # or another step's — not two of those.
    for a, b in ((stated, priced_only), (stated, measured_only),
                 (stated, set(SHAPES_ANOTHER_STEP)),
                 (priced_only, measured_only),
                 (priced_only, set(SHAPES_ANOTHER_STEP)),
                 (measured_only, set(SHAPES_ANOTHER_STEP))):
        assert not (a & b), sorted(a & b)

    # The mesh, by the same rule: `parallel` is one body field but several
    # declared facts, and ρ rides in the same block (`split_load_factor`
    # takes it out). ρ was half the original defect, so a gate that let one
    # `parallel` key stand for the whole mesh would have missed it.
    mesh = set(body["parallel"]) - {"ep_load_factor"}
    mesh_declared = {f.name for f in dataclasses.fields(ParallelConfig)}
    assert mesh_declared - mesh - set(MESH_NOT_STATED) == set(), (
        "mesh fields the law does not state: "
        f"{sorted(mesh_declared - mesh - set(MESH_NOT_STATED))}")
    assert mesh - mesh_declared == set(), sorted(mesh - mesh_declared)
    assert set(MESH_NOT_STATED) <= mesh_declared

    # And every stated fact reaches the graph query.
    assert stated - set(BODY_TO_QUERY) - set(STATED_OTHERWISE) == set(), (
        "facts the body states that the graph query does not carry: "
        f"{sorted(stated - set(BODY_TO_QUERY) - set(STATED_OTHERWISE))} — "
        "write it in `BODY_TO_QUERY`, or say in `STATED_OTHERWISE` which "
        "parameter carries it instead")
    assert set(BODY_TO_QUERY) - stated == set(), (
        "mapped facts the body no longer states: "
        f"{sorted(set(BODY_TO_QUERY) - stated)}")
    assert not (set(STATED_OTHERWISE) & set(BODY_TO_QUERY))

    # And every key the mapping writes is a parameter the endpoint READS.
    # FastAPI ignores a query key it does not declare, so "the body states it
    # and the query carries it" is not yet parity: that is how `dcp` reached
    # the estimate's mesh and nothing else — the mapping spread the mesh with
    # `update`, so a new axis would have ridden along to an endpoint with no
    # parameter for it, silently.
    import inspect

    from backend.api.routes.inference import inference_compute_graph

    query: Dict[str, Any] = {}
    for name, value in body.items():
        write = BODY_TO_QUERY.get(name)
        if write is not None:
            write(value, query)
    reads = set(inspect.signature(inference_compute_graph).parameters)
    assert set(query) <= reads, (
        "the graph query writes parameters `/inference/compute-graph` does "
        f"not read: {sorted(set(query) - reads)} — an undeclared query key "
        "is dropped in silence, so the two routes would describe different "
        "deployments")


@pytest.mark.regression  # one estimate and one graph
def test_a_pipelined_step_prices_and_draws_two_different_builds():
    """At pp > 1 the two routes do NOT build one walk, so the per-launch law
    above cannot be stated there — and the page's popover says so instead of
    opening the launch next to the row's (`fusedSubgraphRefusal`).

    Why they differ: the rows are priced on ONE stage (`memory.pp_stage`,
    the stage the memory account binds), while the graph is built for the
    whole pipeline and sliced afterwards (`pp_rank`). The stage decides
    which cross-stage hops are grafted, the grafted comm nodes take uids,
    and every fused uid shifts behind them.

    This case pins the gap rather than hiding it: it goes RED the day the
    stage travels with the rows the way the forward now does (the fact is
    already published — `memory.pp_stage` — and `pipeline.analyze` already
    takes `stage=`), and the reader is then to delete the popover's pp > 1
    refusal along with this test.
    """
    client = TestClient(app)
    mesh = {"pp": 2, "tp_attention": 1, "tp_dense_ffn": 1, "tp_moe_expert": 1,
            "ep_moe": 1, "cp": 1, "dp_attention": 1, "dp_replicas": 1}
    priced, graph_for = _step(client, "Qwen/Qwen3-8B", mesh)
    assert priced["memory"]["pp_stage"] is not None, (
        "premise: the rows are priced on one named stage")
    rows = {row["uid"] for row in priced["per_op_timing_decode"]
            if row.get("source") == "theoretical_fused"}
    drawn = set(_fused_by_uid(graph_for()["graph"]["nodes"]))
    assert rows, "premise: the step runs fused launches"
    assert rows - drawn, (
        "the pipelined step's rows and graph now agree on launch uids: the "
        "stage has started travelling, so state the per-launch law here too "
        "and drop `fusedSubgraphRefusal`'s pp > 1 case")
