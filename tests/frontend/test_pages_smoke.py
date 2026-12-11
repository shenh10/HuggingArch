"""Headless smoke + regression tests for the main React pages.

Same harness as `test_playground_frontend.py`: serve the built `web/dist` from
a throwaway HTTP server with SPA fallback and drive it in headless chromium.
Every backend call is answered from canned payloads (trimmed real responses
under `fixtures/`, or small literals); a request the stubs do not know fails
the test, so the page's backend surface is explicit here.

Each page must load without a page error or console error. The targeted tests
pin fixed bugs: a share link's inputs reaching the estimate, the drill-downs
reading the estimate's own deployment, the Scaling panel not re-posting on a
metric switch or stalling on a trailing space, the Gallery not reporting a
superseded request as a failure, the Inspector re-reading the hash on each
visit, the Kernel Bench hash carrying its workload filters, the
Providers tab joining the live catalog to measured coverage, and a
still-computing frontier or sweep drawing a progress bar while the page
retries.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import pytest

from backend.arch.eval.precision import presets as precision_presets
from backend.inference.defaults import COMM_LATENCY_US_DEFAULT, LAUNCH_FLOOR_US_DEFAULT
from backend.inference.sweep_grid import (GALLERY_SEQ_LENS,
                                          SPEC_ACCEPTANCE_DEFAULT,
                                          SPEC_ACCEPTANCE_RATES,
                                          SPEC_DRAFT_TOKENS, SCALING_CONTEXTS,
                                          SCALING_DEGREES)
from tests.frontend.test_playground_frontend import (
    _DIST, _ensure_built, _serve_dist, AGENTS)

_FIXTURES = Path(__file__).resolve().parent / "fixtures"

_SITE_CONFIG = "window.SITE_CONFIG = { authEnabled: false, supabase: { url: '', anon_key: '' } };"
_GPUS = {"items": [{"sku": "B200", "gpus_per_node": 8}, {"sku": "H100-SXM", "gpus_per_node": 8},
                   {"sku": "A100-40G-PCIe", "gpus_per_node": 4}]}
_MODELS = {"model_ids": ["deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-V3.2"]}
_PRESETS = {"presets": precision_presets()}
_RETIRED_PRECISION_FIELDS = {
    "act_dtype_bytes", "act_dtype_per_role", "kv_dtype", "kv_quant_granularity",
    "kv_scale_dtype", "weight_dtype_bytes", "weight_quant_granularity",
    "weight_scale_dtype", "weight_dtype_per_role", "compute_dtype_bytes",
}
# The public sweep grid, as `compare.ts`'s `SWEEP_SEQ_LENS` states it —
# read from the declaration `tests/backend/inference/test_sweep_grid.py`
# pins that constant to, not copied. A copy of it is what went stale when
# the grid shrank from nine contexts to six.
_SEQ_LENS = len(GALLERY_SEQ_LENS)
_SWEEP_EST = {
    "max_batch_per_gpu": 128,
    "kv_cache": {"per_request_kv_bytes": 7e7},
    "memory": {
        "total_bytes": 180e9, "weight_bytes_per_gpu": 80e9,
        "kv_budget_bytes": 82e9, "fits": True,
    },
    "phases": {
        "prefill": {"t_sol_s": 0.1, "flops_per_step": 1e12, "throughput": {"sol": {"per_gpu": 9000}}},
        "decode": {"t_sol_s": 0.01, "flops_per_step": 1e10, "throughput": {"sol": {"per_gpu": 900}}},
    },
}
_SWEEP = {
    "results_by_batch": {k: [_SWEEP_EST] * _SEQ_LENS for k in ("b1", "b16", "b64", "max")},
    "results": [_SWEEP_EST] * _SEQ_LENS,
}
# `/inference/estimate-parallel-sweep`: the model-level answer — the panel's
# default card priced at every GPU count of the ladder, each point carrying
# the max `sol` row KV storage slices locally.
_PAR_POINTS = [{"x": x, "context": 4096, "feasible": True,
                "parallel": {"tp_attention": x}, "sol": _SWEEP_EST}
               for x in (1, 2, 4, 8, 16, 32, 64, 128)]
_PAR_SWEEP = {"by_mode": {m: {"moe_enabled": True, "series": [
    {"gpu_sku": "B200", "points": _PAR_POINTS}]} for m in ("dp_ep", "cp_ep", "tp_ep", "tp_tp")}}
# `/inference/estimate-sweep/frontier`: two compared rows at the trade-off
# chart's default context, each a line over two batch points; row 1's
# batch-1 point is on the envelope and on the max-batch front.
# The default is the MIDDLE of the public grid (`CompareTradeoff.DEFAULT_SEQ`),
# derived the same way here: the chart draws nothing at a context nobody
# priced, so a fixture pinned to a number drifts into an empty chart the
# day the grid changes — which is how it last broke.
_TRADEOFF_SEQ = list(GALLERY_SEQ_LENS)[len(GALLERY_SEQ_LENS) // 2]
_COMPARE_PT = {"context": _TRADEOFF_SEQ, "batch_key": "max", "batch": 64, "tpot_s": 0.02,
               "tok_s_per_gpu": 1000.0, "tok_s_per_user": 50.0}
_COMPARE_POINTS = [
    {**_COMPARE_PT, "row": 0},
    {**_COMPARE_PT, "row": 0, "batch_key": "b1", "batch": 1, "tpot_s": 0.012,
     "tok_s_per_gpu": 80.0},
    {**_COMPARE_PT, "row": 1, "tpot_s": 0.01, "tok_s_per_user": 100.0},
    {**_COMPARE_PT, "row": 1, "batch_key": "b1", "batch": 1, "tpot_s": 0.005,
     "tok_s_per_gpu": 200.0},
]
_COMPARE_FRONTS = {
    "points": _COMPARE_POINTS,
    "fronts": {
        "sol": {
            "by_batch": [{"group": {"context": _TRADEOFF_SEQ, "batch_key": "max"},
                          "frontier": [_COMPARE_POINTS[2]]}],
            "by_row": [{"group": {"context": _TRADEOFF_SEQ, "row": r},
                        "frontier": [p for p in _COMPARE_POINTS if p["row"] == r]}
                       for r in (0, 1)],
            "envelope": [{"group": {"context": _TRADEOFF_SEQ},
                          "frontier": [_COMPARE_POINTS[3], _COMPARE_POINTS[2]]}],
        },
        "measured": {"by_batch": [], "by_row": [], "envelope": []},
    },
}
# `/inference/parallel-sweep/frontier`: one card's line through two points
# of its throughput cloud, and the values each hold control offers. A point
# carries BOTH phases — the decode rung it is and the prefill of the same
# deployment, which runs one request whatever the rung.
_FRONTIER_VIEW_PT = {"tok_s_per_user": 50.0, "tok_s_per_gpu": 4000.0, "tpot_s": 0.02,
                     "batch": 64, "layout": "EP8·DP8", "num_gpus": 8,
                     "gpu_sku": "B200", "mode": "dp_ep", "x": 8, "concurrent_requests": 512,
                     "batch_key": "b64", "context": 4096,
                     "prefill_tok_s_per_user": 120000.0,
                     "prefill_tok_s_per_gpu": 15000.0,
                     "prefill_batch": 1, "prefill_t_s": 0.034,
                     "decode_coverage": None, "prefill_coverage": None,
                     "parallel": {"dp_attention": 8, "ep_moe": 8}}
# One card's dp_ep line through two points (a front, or a line along X: the
# stub answers every form with both). Prefill is the same on both rungs,
# which is the fact the cloud derives "vs batch is no view of it" from.
_FRONTIER_LINE = [
    _FRONTIER_VIEW_PT,
    {**_FRONTIER_VIEW_PT, "tok_s_per_user": 90.0, "tok_s_per_gpu": 900.0,
     "batch": 8, "concurrent_requests": 64, "batch_key": "b8"}]
#: What `frontier.view_forms` answers for a cloud like this one: every form
#: of decode, and of prefill every form but the decode batch.
_FRONTIER_FORMS = {
    "decode": {"frontier": None, "num_gpus": None, "batch": None, "context": None},
    "prefill": {"frontier": None, "num_gpus": None, "context": None,
                "batch": "prefill does not move with batch here: every point "
                         "of it is the same at every batch"},
}
_FRONTIER_AXES = {
    "decode": {"sol": ["tok_s_per_user", "tok_s_per_gpu"],
               "measured": ["tok_s_per_user_measured", "tok_s_per_gpu_measured"],
               "partial": ["tok_s_per_user_partial", "tok_s_per_gpu_partial"],
               "coverage": "decode_coverage"},
    "prefill": {"sol": ["prefill_tok_s_per_user", "prefill_tok_s_per_gpu"],
                "measured": ["prefill_tok_s_per_user_measured",
                             "prefill_tok_s_per_gpu_measured"],
                "partial": ["prefill_tok_s_per_user_partial",
                            "prefill_tok_s_per_gpu_partial"],
                "coverage": "prefill_coverage"},
}


def _frontier_view(phase: str = "decode", points=None) -> dict:
    """The view the server would answer for `phase`: the same series and
    controls, the phase's own axis fields, and what the cloud can answer."""
    line = _FRONTIER_LINE if points is None else points
    return {
        "series": [{"group": {"gpu_sku": "B200", "mode": "dp_ep"},
                    "frontier": line, "points": line}],
        "values": {"gpu_sku": ["B200"], "mode": ["dp_ep", "tp_tp"],
                   "num_gpus": [8], "layout": ["EP8·DP8", "TP8"],
                   "context": [4096], "batch_key": ["b8", "b64"],
                   "draft_tokens": [0], "acceptance": [1.0], "ep_load_factor": [1.0]},
        "dims": ["mode", "num_gpus", "layout", "gpu_sku", "context", "batch_key",
                 "draft_tokens", "acceptance", "ep_load_factor"],
        "fixes": {"layout": ["mode", "num_gpus"]},
        "phase": phase,
        "axes": _FRONTIER_AXES[phase],
        "forms": _FRONTIER_FORMS,
    }


_FRONTIER_VIEW = _frontier_view()
_GALLERY_MODEL = {
    "family": "deepseek-ai", "total_params": 671e9, "active_params": 37e9,
    "release_date": "2024-12-26",
    "kv_per_request": {
        "as_shipped": {"262144": {"result_bytes": 7e7}, "1048576": {"result_bytes": 2.8e8}},
        "kv_fp8": {"262144": {"result_bytes": 3.5e7}, "1048576": {"result_bytes": 1.4e8}}},
}
# `/gallery/models`: each model's own facts, and the KV leaderboard's title
# and precisions.
_GALLERY = {
    "models": [
        {**_GALLERY_MODEL, "model_id": "deepseek-ai/DeepSeek-V3"},
        {**_GALLERY_MODEL, "model_id": "deepseek-ai/DeepSeek-V3.2", "release_date": "2025-09-29"},
    ],
    "kv_title": "Per-request KV cache",
    "kv_precisions": [{"id": "as_shipped", "label": "As shipped"},
                      {"id": "kv_fp8", "label": "KV FP8"}],
}
_FRONTIER_PT = {"tok_s_per_user": 50.0, "tok_s_per_gpu": 4000.0, "tpot_s": 0.02,
                "batch": 64, "layout": "EP8·DP8", "num_gpus": 8}
# The layout table every entry carries: the label a point names, and the
# deployment behind it (`gallery_frontier._fold`). The label is one-way, so
# this is where a page reads a point's layout from.
_FRONTIER_LAYOUTS = [
    {"layout": "TP8", "points": 1,
     "parallel": {"tp_attention": 8, "tp_dense_ffn": 8, "tp_moe_expert": 8,
                  "ep_moe": 1, "cp": 1, "pp": 1, "dp_attention": 1, "dp_replicas": 1}},
    {"layout": "EP8·DP8", "points": 1,
     "parallel": {"tp_attention": 1, "tp_dense_ffn": 1, "tp_moe_expert": 1,
                  "ep_moe": 8, "cp": 1, "pp": 1, "dp_attention": 8, "dp_replicas": 1}},
]
_FRONTIER = {
    "seq_lens": [1024],
    # The landing card, because that is the card a page asks for first and
    # the page refuses an answer that names another one.
    "config": {"gpu_sku": "H100-SXM", "max_gpus": 8, "output_tokens": 256},
    "models": [{"model_id": "deepseek-ai/DeepSeek-V3", "error": None,
                "layouts": _FRONTIER_LAYOUTS,
                "frontier": {"1024": [
                    {**_FRONTIER_PT, "tok_s_per_user": 300.0, "tok_s_per_gpu": 300.0,
                     "batch": 1, "layout": "TP8", "num_gpus": 8},
                    _FRONTIER_PT]}},
               {"model_id": "deepseek-ai/DeepSeek-V3.2", "error": None, "layouts": [],
                "frontier": {"1024": []}}],
}
def _frontier_for(body: dict):
    """`/gallery/frontier` prices ONE card a call and says in `config`
    which card it priced; the page checks that against the card it asked
    for and refuses a mismatch, so a stub answers the card it was asked
    about rather than always the same one."""
    def answer(query: dict) -> dict:
        return {**body, "config": {**body["config"],
                                   "gpu_sku": query.get("gpu_sku")
                                   or body["config"]["gpu_sku"]}}
    return answer


_CORPUS_ROW = {
    "op": "rmsnorm", "signature": "rmsnorm", "framework": "flashinfer", "framework_version": "0.6.16",
    "kernel_impl": "flashinfer_rmsnorm", "gpu": "B200", "phase": "prefill", "parallel": "tp=1",
    "dtype_env_json": "{\"activation\":\"bf16\"}", "model": "deepseek-ai/DeepSeek-V3",
    "latency_us": 40.0, "achieved_tflops": 0.5, "achieved_bw_gbps": 800.0,
    "peak_tflops_at_test": 2250.0, "peak_bw_at_test": 8000.0, "samples": 60, "date": "2026-08-01",
}
_CORPUS = {"rows": [
    {**_CORPUS_ROW, "shape_json": json.dumps({"B": b, "s_query": s, "d_model": 7168})}
    for b in (1, 16) for s in (1024, 4096)
] + [
    {**_CORPUS_ROW, "op": "gqa_attention", "signature": "gqa_attention",
     "framework": "fa2", "kernel_impl": "flash_attention_v2_kvcache",
     "phase": "decode", "shape_json": json.dumps({"B": 1, "s_query": 1, "s_kv": 4096, "d_head": 128})},
    # A second model + GPU, only under gqa_attention: lets the dropdown test
    # prove options follow the active filters instead of listing the corpus.
    {**_CORPUS_ROW, "op": "gqa_attention", "signature": "gqa_attention",
     "framework": "fa3", "kernel_impl": "flash_attention_v3",
     "gpu": "H100-SXM", "model": "deepseek-ai/DeepSeek-V3.2",
     "phase": "decode", "shape_json": json.dumps({"B": 1, "s_query": 1, "s_kv": 4096, "d_head": 128})},
]}
_PROVIDERS = {
    "kernel_count": 6,
    "declared_count": 5,
    "libraries": [
        {
            "library": "fa2",
            "import_names": ["flash_attn"],
            "provisioning": "pip",
            "pip": "flash-attn>=2.6,<3",
            "build_hint": "",
            "kernels": [
                {
                    "kernel_impl": "flash_attention_v2",
                    "signature": "gqa_attention",
                    "fused_op": "",
                    "min_sm": None,
                    "capabilities": {
                        "signature": "gqa_attention",
                        "weight_dtypes": ["bf16"],
                        "activation_dtypes": ["bf16"],
                        "phases": ["prefill"],
                        "shape_constraints": ["d_head <= 256"],
                    },
                },
                {
                    "kernel_impl": "flash_attention_v2_kvcache",
                    "signature": "gqa_attention",
                    "fused_op": "",
                    "min_sm": None,
                    "capabilities": {
                        "signature": "gqa_attention",
                        "weight_dtypes": ["bf16"],
                        "activation_dtypes": ["bf16"],
                        "phases": ["decode"],
                        "shape_constraints": ["d_head <= 256"],
                    },
                },
            ],
        },
        {
            "library": "flashinfer",
            "import_names": ["flashinfer"],
            "provisioning": "pip",
            "pip": "flashinfer-python>=0.2",
            "build_hint": "",
            "kernels": [
                {
                    "kernel_impl": "flashinfer_rmsnorm",
                    "signature": "rmsnorm",
                    "fused_op": "",
                    "min_sm": None,
                    "capabilities": {
                        "signature": "rmsnorm",
                        "weight_dtypes": ["bf16"],
                        "activation_dtypes": ["bf16"],
                        "phases": [],
                        "shape_constraints": [],
                    },
                },
                {
                    "kernel_impl": "flashinfer_ragged_prefill",
                    "signature": "gqa_attention",
                    "fused_op": "",
                    "min_sm": None,
                    "capabilities": {
                        "signature": "gqa_attention",
                        "weight_dtypes": ["bf16", "fp16"],
                        "activation_dtypes": ["bf16", "fp16"],
                        "phases": ["prefill"],
                        "shape_constraints": ["d_head % 8 == 0"],
                    },
                },
            ],
        },
        {
            "library": "cutlass_mla",
            "import_names": ["sgl_kernel"],
            "provisioning": "source_build",
            "pip": "",
            "build_hint": "Blackwell-only; build sgl-kernel from source",
            "kernels": [
                {
                    "kernel_impl": "cutlass_mla_decode",
                    "signature": "mla_attention",
                    "fused_op": "",
                    "min_sm": 100,
                    "capabilities": {
                        "signature": "mla_attention",
                        "weight_dtypes": ["fp8_e4m3"],
                        "activation_dtypes": ["fp8_e4m3"],
                        "phases": ["decode"],
                        "shape_constraints": [],
                    },
                },
            ],
        },
        {
            "library": "torch",
            "import_names": ["torch"],
            "provisioning": "pip",
            "pip": "torch>=2.5",
            "build_hint": "",
            "kernels": [
                {
                    "kernel_impl": "torch_cublas_linear",
                    "signature": "gemm",
                    "fused_op": "",
                    "min_sm": None,
                    "capabilities": None,
                },
            ],
        },
    ],
}
_GRAPH = {
    "model": "deepseek-ai/DeepSeek-V3", "framework": "vllm", "framework_audited_at": "v0.32.0",
    "phase": "prefill", "parallel": {"tp_attention": 1, "tp_dense_ffn": 1, "ep_moe": 8},
    "graph": {"nodes": [{"id": "x", "op": "input", "label": "x"},
                        {"id": "lm_head", "op": "linear", "label": "lm_head",
                         "operands": [{"producer": "x", "position": 0}]}],
              "edges": [{"src": "x", "dst": "lm_head"}]},
}


def _fixture(name: str) -> dict:
    return json.loads((_FIXTURES / name).read_text())


def _fake_browse(q: dict) -> dict:
    """/api/bench/browse over the canned corpus, by its contract: filters,
    each dropdown's values under the other filters, one page of the view.
    (The SQL itself is tested in tests/backend/service/test_bench_browse.py.)"""
    from backend.inference.benchmark_identity import workload_coordinates
    names = sorted({k["kernel_impl"] for lib in _PROVIDERS["libraries"] for k in lib["kernels"]},
                   key=lambda n: (-len(n), n))
    library = {k["kernel_impl"]: lib["library"] for lib in _PROVIDERS["libraries"] for k in lib["kernels"]}

    def catalog_kernel(kernel_impl: str) -> str | None:
        return next((n for n in names if kernel_impl.startswith(n)), None)

    rows = []
    for i, r in enumerate(_CORPUS["rows"]):
        shape = json.loads(r["shape_json"])
        b, c = workload_coordinates(r["phase"], shape)
        rows.append({**r, "id": f"r{i}", "origin": "shared", "roof_status": "ok", "shape_json": shape,
                     "dtype_env_json": json.loads(r["dtype_env_json"]),
                     "catalog_kernel": catalog_kernel(r["kernel_impl"]),
                     "workload_batch": b, "workload_context": c})
    value = {"model": lambda r: r["model"], "signature": lambda r: r["signature"],
             "gpu": lambda r: r["gpu"], "framework": lambda r: r["framework"],
             "dtype": lambda r: r["dtype_env_json"].get("activation"),
             "phase": lambda r: r["phase"], "kernel": lambda r: r["catalog_kernel"]}

    def match(r: dict, skip: str = "") -> bool:
        return not any(q.get(d) and d != skip and value[d](r) != q[d] for d in value)

    view = q.get("view", "envelope")
    out: dict = {"facets": {d: sorted({value[d](r) for r in rows if match(r, d)} - {None}) for d in value}}
    hit = sorted((r for r in rows if match(r)), key=lambda r: r["latency_us"])
    if view == "rows":
        return {**out, "total": len(hit), "items": hit[:50]}
    if view == "envelope":
        groups: dict = {}
        for r in hit:
            groups.setdefault((r["signature"], json.dumps(r["shape_json"], sort_keys=True), r["gpu"], r["phase"]), []).append(r)
        items = [{"winner": g[0], "n_candidates": len(g), "gain": None, "models": [g[0]["model"]],
                  "kernels": sorted({c["catalog_kernel"] for c in g if c["catalog_kernel"]}),
                  "key": {"signature": g[0]["signature"], "physical_shape": json.dumps(g[0]["shape_json"]),
                          "dtype_env_json": g[0]["dtype_env_json"], "gpu": g[0]["gpu"],
                          "phase": g[0]["phase"], "parallel": g[0]["parallel"]},
                  "candidates": [{k: c[k] for k in ("id", "framework", "kernel_impl", "catalog_kernel",
                                                    "latency_us", "model")} for c in g]}
                 for g in groups.values()]
        return {**out, "total": len(items), "items": items}
    if view == "workload":
        base = [r for r in rows if match(r)]
        out = {**out, "batches": sorted({r["workload_batch"] for r in base if r["workload_batch"] is not None}),
               "unplaced": sum(r["workload_batch"] is None for r in base)}
        if not q.get("batch"):
            return {**out, "contexts": []}
        at = [r for r in base if r["workload_batch"] == int(q["batch"])]
        out["contexts"] = sorted({r["workload_context"] for r in at}, key=lambda c: (c == 0, c))
        if not q.get("context"):
            return out
        cand = [r for r in at if r["workload_context"] in (int(q["context"]), 0)]
        pick: dict = {}
        for r in sorted(cand, key=lambda r: r["latency_us"]):
            pick.setdefault((r.get("node_spec_id"), r["op"]), r)
        items = sorted(pick.values(), key=lambda r: -r["latency_us"])
        return {**out, "candidates": len(cand), "total": len(items),
                "total_latency_us": sum(r["latency_us"] for r in items), "items": items[:50]}
    if view == "coverage":
        libraries: dict = {lib["library"]: {k["kernel_impl"]: 0 for k in lib["kernels"]}
                           for lib in _PROVIDERS["libraries"]}
        unclassified: dict = {}
        for r in rows:
            if any(q.get(d) and value[d](r) != q[d] for d in ("gpu", "dtype", "phase")):
                continue
            k = r["catalog_kernel"]
            if k:
                libraries[library[k]][k] += 1
            else:
                unclassified[r["framework"]] = unclassified.get(r["framework"], 0) + 1
        return {**out, "libraries": libraries, "unclassified": unclassified}
    # curves: per op, the envelopes with the curve axis taken out of the shape.
    from backend.inference.op_calibration import measured_utilization
    from backend.service.bench.browse import _lines, _Placement, _saturation, call_tokens
    tokens = call_tokens()
    place = _Placement(tokens["runs"], tokens["total"], tokens["factor"])
    best: dict = {}
    for r in hit:
        best.setdefault((r["signature"], json.dumps(r["shape_json"], sort_keys=True), r["gpu"], r["phase"]), r)
    ops: dict = {}
    for r in best.values():
        op = ops.setdefault(r["signature"], {"signature": r["signature"], "points": 0, "unplaced": 0, "curves": {}})
        at = place.place(r["signature"], json.dumps(r["shape_json"]))
        if at is None:
            op["unplaced"] += 1
            continue
        axis, x, rest, *_ = at
        c = op["curves"].setdefault((r["gpu"], axis, json.dumps(rest, sort_keys=True)), {
            "gpu": r["gpu"], "axis": axis,
            "dtype_env_json": r["dtype_env_json"], "shape": rest, "points": []})
        c["points"].append({"x": x, "shape": json.dumps(r["shape_json"]),
                            "phase": r["phase"], "framework": r["framework"], "kernel": r["catalog_kernel"], "model": r["model"],
                            "latency_us": r["latency_us"], "tflops": r["achieved_tflops"],
                            "gbps": r["achieved_bw_gbps"],
                            **{k: measured_utilization(r)[k] for k in ("mfu", "mbu")}})
        op["points"] += 1
    for op in ops.values():
        op["curves"] = sorted(op["curves"].values(), key=lambda c: -len(c["points"]))
        op["curves_total"] = len(op["curves"])
        for c in op["curves"]:
            c["points"].sort(key=lambda pt: pt["x"])
            c["saturation"] = _saturation(c["points"])
            c["lines"] = _lines([(pt["phase"], tuple(json.loads(pt["shape"])[a] for a in c["axis"].split("×")))
                                 for pt in c["points"]])
    # The list names the ops; an op's curves are asked by its signature.
    if not q.get("signature"):
        return {"ops": [{"signature": k} for k in sorted(ops)]}
    return {"ops": [ops[k] for k in sorted(ops) if k == q["signature"]]}


class Refusal:
    """A stub the backend answers with an error status and a JSON body."""

    def __init__(self, status: int, body: dict):
        self.status = status
        self.body = body


class Session:
    """One headless page with every backend path stubbed. Records the request
    bodies / queries per path, console errors, page errors and any path the
    stubs do not answer."""

    def __init__(self, browser, base: str, overrides: dict | None = None):
        self.base = base
        self.requests: dict[str, list] = {}
        self.errors: list[str] = []
        self.unstubbed: list[str] = []
        self.held: dict[str, list] = {}
        self.hold: set[str] = set()
        estimate = _fixture("estimate_deepseek_v3_b200.json")
        self.stubs = {
            "/site-config.js": ("application/javascript", _SITE_CONFIG),
            "/inference/gpus": _GPUS,
            "/supported-models": _MODELS,
            "/inference/defaults": {"scaling_contexts": SCALING_CONTEXTS,
                                    "scaling_degrees": SCALING_DEGREES,
                                    "comm_latency_us": COMM_LATENCY_US_DEFAULT,
                                    "launch_floor_us": LAUNCH_FLOOR_US_DEFAULT},
            "/api/bench/browse": _fake_browse,
            "/precision/presets": _PRESETS,
            "/inference/legal-cp": {"legal_cp_degrees": [1, 2, 4, 8, 16, 32, 64, 128]},
            "/inference/speculative-draft": {
                "available": True, "unavailable_reason": None,
                "draft_stacks": ["mtp"]},
            "/inference/estimate": estimate,
            "/inference/parallel-shape": {"cluster_size": 8, "per_stage_size": 8, "errors": []},
            # The deployment a link that states none opens at: one GPU, as
            # the form starts — a test that wants a seed stubs its own.
            "/inference/default-deployment": {"parallel": {}, "moe": False,
                                              "start_degree": 1, "fits": True},
            # A text-only model: no media inputs, no encoder.
            "/inference/media-inputs": {"model": "deepseek-ai/DeepSeek-V3",
                                        "inputs": [], "encoders": []},
            "/inference/estimate-sweep": _SWEEP,
            "/inference/estimate-parallel-sweep": _PAR_SWEEP,
            "/inference/parallel-sweep/frontier": _FRONTIER_VIEW,
            "/inference/estimate-sweep/frontier": _COMPARE_FRONTS,
            "/inference/compute-graph": _GRAPH,
            "/gallery/models": _GALLERY,
            "/gallery/frontier": _frontier_for(_FRONTIER),
            "/fusion/registry": _fixture("fusion_registry.json"),
            "/dim-glossary": {"items": {}},
            "/inspector/examples": {"examples": ["deepseek-ai/DeepSeek-V3"]},
            "/analyze": {"success": False, "message": "stub: analysis unavailable"},
            "/analytics/event": {},
            # Cookie-auth probes the chrome fires on every page (TopNav's
            # loadAuth → /api/auth/me; Inference, signed in → its calibration
            # corpus). Anonymous with auth off, matching _SITE_CONFIG;
            # signed-in tests override /api/auth/me. Kernel Bench Providers
            # reads /api/bench/providers.
            "/api/auth/me": {"authEnabled": False, "user": None, "profile": None, "isAdmin": False},
            "/api/bench/calibration": {"rows_used": 0, "rows_rejected": 0, "first_rejected": [],
                                       "rejected_reasons": [], "snapshot": 1,
                                       "measurement_scope": "0" * 16},
            "/api/bench/providers": _PROVIDERS,
            # The coding agents' names (Inspector, account pages).
            "/api/agents": AGENTS,
            # The nav's API status asks this on load and every so often.
            "/health": {"status": "ok", "spec_jobs_running": 0},
            **(overrides or {}),
        }
        self.page = browser.new_page()
        self.page.on("console", lambda m: m.type == "error" and self.errors.append(f"console: {m.text}"))
        self.page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))
        self.page.route("**/*", self._route)

    def _route(self, route):
        url = urlparse(route.request.url)
        path = url.path
        if path in self.stubs:
            req = route.request
            body = None
            if req.method == "POST" and req.post_data:
                try:
                    body = json.loads(req.post_data)
                except ValueError:
                    body = req.post_data
            self.requests.setdefault(path, []).append(
                {"query": {k: v[0] for k, v in parse_qs(url.query).items()}, "body": body})
            if path in self.hold:
                self.held.setdefault(path, []).append(route)
                return
            self.fulfill(route, path)
            return
        rel = path.lstrip("/")
        if path == "/" or path.endswith(".html") or (_DIST / rel).is_file():
            route.continue_()  # an SPA page or a built asset
            return
        self.unstubbed.append(path)
        route.fulfill(status=404, content_type="application/json", body='{"detail":"unstubbed"}')

    def fulfill(self, route, path):
        stub = self.stubs[path]
        if callable(stub):  # answered from the query, like the real endpoint
            query = {k: v[0] for k, v in parse_qs(urlparse(route.request.url).query).items()}
            route.fulfill(status=200, content_type="application/json", body=json.dumps(stub(query)))
        elif isinstance(stub, Refusal):
            route.fulfill(status=stub.status, content_type="application/json",
                          body=json.dumps(stub.body))
        elif isinstance(stub, tuple):
            route.fulfill(status=200, content_type=stub[0], body=stub[1])
        else:
            route.fulfill(status=200, content_type="application/json", body=json.dumps(stub))

    def goto(self, path: str):
        self.page.goto(f"{self.base}{path}")

    def count(self, path: str) -> int:
        return len(self.requests.get(path, []))

    def wait_for(self, predicate, timeout_ms: int = 10000):
        step = 100
        for _ in range(timeout_ms // step):
            if predicate():
                return True
            self.page.wait_for_timeout(step)
        return predicate()

    def assert_clean(self):
        assert not self.unstubbed, f"requests with no stub: {self.unstubbed}"
        assert not self.errors, "page/console errors:\n" + "\n".join(self.errors)


@pytest.fixture(scope="module")
def browser_base():
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    _ensure_built()
    if not (_DIST / "index.html").exists():
        pytest.skip("web/dist not built (run `npm run build` in web/)")
    httpd = _serve_dist()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch()
            except Exception as exc:  # chromium not installed
                pytest.skip(f"chromium unavailable: {exc}")
            yield browser, base
            browser.close()
    finally:
        httpd.shutdown()


@pytest.mark.parametrize("path, ready", [
    ("/inference.html", "#infer-scaling"),
    ("/", "#model-id"),
    ("/gallery.html", "#g-status"),
    ("/kernel-corpus.html", "#f-source"),
    ("/fusion.html", "main"),
])
def test_page_loads_without_errors(browser_base, path, ready):
    browser, base = browser_base
    s = Session(browser, base)
    s.goto(path)
    s.page.wait_for_selector(ready, timeout=15000)
    s.page.wait_for_timeout(1500)  # let the load-time fetches settle
    s.assert_clean()


def test_inference_cp_picker_lists_backend_legal_degrees(browser_base):
    """The CP control is a select of the legal degrees the backend sent."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html")
    assert s.wait_for(lambda: s.count("/inference/legal-cp") >= 1)
    s.page.wait_for_function(
        "() => document.querySelector('#infer-par-cp')?.tagName === 'SELECT'",
        timeout=15000,
    )
    tag = s.page.eval_on_selector("#infer-par-cp", "el => el.tagName")
    assert tag == "SELECT"
    opts = s.page.eval_on_selector_all(
        "#infer-par-cp option", "els => els.map(e => e.value)")
    assert opts == ["1", "2", "4", "8", "16", "32", "64", "128"]
    s.assert_clean()


def test_inference_cp_with_no_legal_degree_is_unavailable_with_the_reason(browser_base):
    """When the backend offers no legal CP degree (layersplit over a cache
    that mixes growth laws), the control is disabled and says why in the
    backend's words; it is not a free field."""
    reason = ("This model mixes more than one KV cache type, so layersplit "
              "cannot say how much cache each GPU holds. Use ulysses or pcp, "
              "or a model with a single cache type.")
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/inference/legal-cp": {"legal_cp_degrees": [], "unavailable_reason": reason}})
    s.goto("/inference.html")
    s.page.wait_for_selector("#infer-par-cp-scheme", timeout=15000)
    s.page.select_option("#infer-par-cp-scheme", "layersplit")
    assert s.wait_for(lambda: any(
        r["query"].get("cp_scheme") == "layersplit"
        for r in s.requests.get("/inference/legal-cp", [])))
    s.page.wait_for_function(
        "() => document.querySelector('#infer-par-cp')?.disabled === true",
        timeout=15000,
    )
    assert s.page.eval_on_selector("#infer-par-cp", "el => el.tagName") == "SELECT"
    assert s.page.eval_on_selector("#infer-par-cp", "el => el.title") == reason
    shown = s.page.eval_on_selector(
        "#infer-par-cp ~ [data-unavailable-reason]", "el => el.textContent")
    assert shown == reason
    # CP was already 1: nothing was reset, so nothing is announced.
    assert s.page.locator("#infer-par-cp-reset").count() == 0
    s.assert_clean()


def test_inference_cp_reset_to_one_is_announced_with_the_reason(browser_base):
    """A CP > 1 the scheme cannot run on this model is reset to 1, and the
    page says so in the backend's words."""
    reason = ("This model mixes more than one KV cache type, so layersplit "
              "cannot say how much cache each GPU holds. Use ulysses or pcp, "
              "or a model with a single cache type.")
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/inference/legal-cp": {"legal_cp_degrees": [], "unavailable_reason": reason}})
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3.2&gpu=B200&cp=4&cp_scheme=layersplit")
    s.page.wait_for_selector("#infer-par-cp-reset", timeout=15000)
    notice = s.page.text_content("#infer-par-cp-reset")
    assert notice == (
        f"CP reset to 1: layersplit doesn't support CP>1 for this model — {reason}"), notice
    assert s.wait_for(lambda: "cp=1&" in s.page.evaluate("location.hash"))
    s.assert_clean()


def test_inference_draft_count_is_unavailable_with_the_reason(browser_base):
    """A model with no draft graph speculates with the target's verify
    alone: "Draft + target" is disabled and says why in the backend's
    words, and the estimate counts no draft."""
    reason = ("this model declares no MTP stack (`aux_kind: mtp`), so there "
              "is no draft graph to price")
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/inference/speculative-draft": {
            "available": False, "unavailable_reason": reason,
            "draft_stacks": []}})
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200"
           "&spec_mode=eagle&spec_drafts=3&spec_draft=recursive")
    assert s.wait_for(lambda: s.count("/inference/speculative-draft") >= 1)
    s.page.wait_for_selector("#infer-spec-reason", state="attached", timeout=15000)
    assert s.page.eval_on_selector("#infer-spec-on", "el => el.disabled") is False
    assert s.page.eval_on_selector(
        "#infer-spec-count option[value=draft]", "el => el.disabled") is True
    assert s.page.eval_on_selector("#infer-spec-count", "el => el.value") == "target"
    shown = s.page.eval_on_selector("#infer-spec-reason", "el => el.textContent")
    assert reason in shown
    before = s.count("/inference/estimate")
    s.page.click("[data-action=run-estimate]")
    assert s.wait_for(lambda: s.count("/inference/estimate") > before)
    body = s.requests["/inference/estimate"][-1]["body"]
    assert body["speculative_draft_tokens"] == 3, body
    assert "speculative_draft" not in body, body
    s.assert_clean()


def test_inference_speculation_reaches_estimate_and_shows_the_draft(browser_base):
    """Speculative decoding is the one EAGLE form: turning it on sends K and
    α, the target's verify alone; "Draft + target" sends the draft too, and
    the decode tab shows the draft's own term from the response."""
    estimate = _fixture("estimate_deepseek_v3_b200.json")
    decode = estimate["phases"]["decode"]
    draft_rows = estimate["per_op_timing_decode"][:3]
    draft = {
        "stacks": ["mtp"], "draft_tokens": 3, "forwards": 3,
        "tokens_per_forward": 1, "flops_per_step": 1e9, "total_bytes": 1e8,
        "t_sol_s": 0.001, "t_measured_s": 0.001, "t_sol_share": 0.042,
        "formula": {"symbolic": "K draft forwards × 1 token/seq, each through the MTP stack",
                    "substituted": "3 × 3.333e-04 s = 1.000e-03 s"},
    }
    estimate = {**estimate, "per_op_timing_draft": draft_rows,
                "phases": {**estimate["phases"],
                           "decode": {**decode, "speculative_draft": draft}}}
    browser, base = browser_base
    s = Session(browser, base, overrides={"/inference/estimate": estimate})
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&spec_drafts=3")
    # The Scaling panel asks too, at its own K: the plan card's ask is the one at 3.
    assert s.wait_for(lambda: any(
        r["query"].get("speculative_draft_tokens") == "3"
        for r in s.requests.get("/inference/speculative-draft", [])))
    s.page.click("summary:has-text('Workload')")
    s.page.wait_for_selector("#infer-spec-on:not([disabled])", timeout=15000)
    s.page.check("#infer-spec-on")
    s.page.fill("#infer-spec-alpha", "0.7")
    before = s.count("/inference/estimate")
    s.page.click("[data-action=run-estimate]")
    assert s.wait_for(lambda: s.count("/inference/estimate") > before)
    body = s.requests["/inference/estimate"][-1]["body"]
    assert body["speculative_draft_tokens"] == 3 and "speculative_draft" not in body, body
    s.page.select_option("#infer-spec-count", "draft")
    before = s.count("/inference/estimate")
    s.page.click("[data-action=run-estimate]")
    assert s.wait_for(lambda: s.count("/inference/estimate") > before)
    body = s.requests["/inference/estimate"][-1]["body"]
    assert body["speculative_draft"] == "recursive", body
    assert body["speculative_draft_tokens"] == 3 and body["acceptance_rate"] == 0.7, body
    s.page.wait_for_selector("#infer-phase-draft", timeout=15000)
    row = s.page.text_content("#infer-phase-draft")
    assert "EAGLE" in row and "3 × 1 tok/seq" in row and "4.2% of step" in row
    assert s.page.locator("#infer-phase-draft-breakdown").count() == 1
    s.assert_clean()


def test_inference_old_links_load_in_their_saved_meaning(browser_base):
    """A link saved when K was the verify window (`spec_k`, draft tokens + 1)
    prices the step it did: `spec_k=4` loads as 3 draft tokens, and the next
    write replaces the retired key with `spec_drafts`. A retired preset name
    (`spec_mode=medusa`) is the one form, on, at the K and α saved beside it,
    and — no `spec_draft` — the target's verify alone, as it priced."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&spec_mode=medusa&spec_k=4&spec_alpha=0.6")
    # The Scaling panel asks too, at its own K: the plan card's ask is the one at 3.
    assert s.wait_for(lambda: any(
        r["query"].get("speculative_draft_tokens") == "3"
        for r in s.requests.get("/inference/speculative-draft", [])))
    s.page.click("summary:has-text('Workload')")
    s.page.wait_for_selector("#infer-spec-K", timeout=15000)
    assert s.page.input_value("#infer-spec-K") == "3"
    assert s.wait_for(lambda: "spec_drafts=3" in s.page.evaluate("location.hash"))
    assert "spec_k=" not in s.page.evaluate("location.hash")
    assert "spec_mode=eagle" in s.page.evaluate("location.hash")
    before = s.count("/inference/estimate")
    s.page.click("[data-action=run-estimate]")
    assert s.wait_for(lambda: s.count("/inference/estimate") > before)
    body = s.requests["/inference/estimate"][-1]["body"]
    assert body["speculative_draft_tokens"] == 3 and body["acceptance_rate"] == 0.6, body
    assert "speculative_draft" not in body, body
    assert "speculative_window" not in body
    s.assert_clean()


def test_inference_chunked_prefill_size_reaches_estimate(browser_base):
    """Workload's chunked-prefill size is posted as `prefill_chunk_size`
    so the activation-bound max prefill batch uses min(input, chunk)."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200")
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    assert s.requests["/inference/estimate"][0]["body"]["prefill_chunk_size"] == 8192
    s.page.click("summary:has-text('Workload')")
    s.page.fill("#infer-prefill-chunk", "2048")
    assert s.wait_for(lambda: "prefill_chunk=2048" in s.page.evaluate("location.hash"))
    before = s.count("/inference/estimate")
    s.page.click("[data-action=run-estimate]")
    assert s.wait_for(lambda: s.count("/inference/estimate") > before)
    assert s.requests["/inference/estimate"][-1]["body"]["prefill_chunk_size"] == 2048
    s.assert_clean()


def test_inference_routing_imbalance_input_reaches_estimate_and_sweep(browser_base):
    """ρ = `ep_load_factor` is a Parallelism input shown only when this
    model's estimate says it routes; a link's value reaches the estimate, an
    edit reaches the next estimate and the Scaling sweep, and the backend's
    balanced-routing assumption is a chip beside it whose hover shows the
    sentence as the backend wrote it.
    The Scaling sweep waits for the estimate instead of posting a balanced
    sweep first: every parallel sweep it posts carries the link's ρ."""
    browser, base = browser_base
    estimate = {**_fixture("estimate_deepseek_v3_b200.json"), "moe_enabled": True}
    note = estimate["assumptions"][0]["text"]
    s = Session(browser, base, overrides={"/inference/estimate": estimate})
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8&ep_load=1.3")
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    assert s.requests["/inference/estimate"][0]["body"]["parallel"]["ep_load_factor"] == 1.3
    s.page.wait_for_selector("#infer-par-ep-load-factor", timeout=15000)
    assert "max/mean expert tokens" in s.page.inner_text("#infer-par-ep-load")
    assert s.page.input_value("#infer-par-ep-load-factor") == "1.3"
    chip = s.page.locator(".infer-par-ep-load-assumption")
    assert chip.get_attribute("aria-label") == note
    chip.hover()
    s.page.wait_for_selector("#ha-tip:not(.hidden)", timeout=5000)
    assert s.page.inner_text("#ha-tip") == note
    assert s.wait_for(lambda: s.count("/inference/estimate-parallel-sweep") >= 1)
    s.page.wait_for_timeout(500)
    assert all((r["body"] or {}).get("ep_load_factor") == 1.3
               for r in s.requests["/inference/estimate-parallel-sweep"])

    s.page.fill("#infer-par-ep-load-factor", "1.5")
    assert s.wait_for(lambda: "ep_load=1.5" in s.page.evaluate("location.hash"))
    before = s.count("/inference/estimate")
    s.page.click("[data-action=run-estimate]")
    assert s.wait_for(lambda: s.count("/inference/estimate") > before)
    assert s.requests["/inference/estimate"][-1]["body"]["parallel"]["ep_load_factor"] == 1.5
    assert s.wait_for(lambda: any(
        (r["body"] or {}).get("ep_load_factor") == 1.5
        for r in s.requests.get("/inference/estimate-parallel-sweep", [])))
    s.assert_clean()

    dense = {**estimate, "moe_enabled": False, "assumptions": []}
    d = Session(browser, base, overrides={"/inference/estimate": dense})
    d.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200")
    assert d.wait_for(lambda: d.count("/inference/estimate") >= 1)
    d.page.wait_for_timeout(500)
    assert d.page.query_selector("#infer-par-ep-load-factor") is None
    d.assert_clean()


def test_inference_routing_imbalance_is_this_models_answer(browser_base):
    """The MoE answer belongs to the model it was estimated for. Switching
    from a routed model to another hides ρ and its note until that model's
    own estimate answers, and no Scaling sweep goes out with ρ meanwhile; a
    dense answer keeps ρ out of every request the panel sends."""
    browser, base = browser_base
    estimate = {**_fixture("estimate_deepseek_v3_b200.json"), "moe_enabled": True}
    s = Session(browser, base, overrides={"/inference/estimate": estimate})
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8&ep_load=1.5")
    s.page.wait_for_selector("#infer-par-ep-load-factor", timeout=15000)

    s.stubs["/inference/estimate"] = {**estimate, "moe_enabled": False, "assumptions": []}
    s.page.fill("#infer-model", "deepseek-ai/DeepSeek-V3.2")
    s.page.wait_for_selector("#infer-par-ep-load-factor", state="detached", timeout=5000)
    assert s.page.query_selector(".infer-par-ep-load-assumption") is None
    swept = s.count("/inference/estimate-parallel-sweep")
    s.page.wait_for_timeout(1500)
    assert s.count("/inference/estimate-parallel-sweep") == swept, \
        "Scaling posted for the new model before its estimate answered"

    s.page.click("[data-action=run-estimate]")
    assert s.wait_for(lambda: s.count("/inference/estimate-parallel-sweep") > swept)
    s.page.wait_for_timeout(500)
    assert s.page.query_selector("#infer-par-ep-load-factor") is None
    for r in s.requests["/inference/estimate-parallel-sweep"][swept:]:
        assert "ep_load_factor" not in (r["body"] or {})
    s.assert_clean()


@pytest.mark.parametrize("raw", ["0.4", "abc"])
def test_inference_invalid_routing_imbalance_is_an_error_not_one(browser_base, raw):
    """A ρ that is not a number ≥ 1 is never read as 1: the link's value stays
    in the URL, the input and a visible error say what is wrong, and neither
    the estimate nor a Scaling sweep is sent until it is fixed."""
    browser, base = browser_base
    estimate = {**_fixture("estimate_deepseek_v3_b200.json"), "moe_enabled": True}
    s = Session(browser, base, overrides={"/inference/estimate": estimate})
    s.goto(f"/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8&ep_load={raw}")
    s.page.wait_for_selector("#infer-par-ep-load-error", timeout=15000)
    assert raw in s.page.inner_text("#infer-par-ep-load-error")
    assert raw in s.page.inner_text("#infer-status")
    s.page.wait_for_timeout(1500)
    assert s.count("/inference/estimate") == 0
    assert s.count("/inference/estimate-parallel-sweep") == 0
    assert f"ep_load={raw}" in s.page.evaluate("location.hash")

    s.page.click("[data-action=run-estimate]")
    s.page.wait_for_timeout(500)
    assert s.count("/inference/estimate") == 0

    s.page.fill("#infer-par-ep-load-factor", "1.2")
    s.page.wait_for_selector("#infer-par-ep-load-error", state="detached", timeout=5000)
    s.page.click("[data-action=run-estimate]")
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    assert s.requests["/inference/estimate"][-1]["body"]["parallel"]["ep_load_factor"] == 1.2
    s.assert_clean()


def test_inference_model_seed_waits_for_complete_debounced_id(browser_base):
    """Typing does not fan legal-cp requests out per keystroke, and a
    truncated owner-only id never reaches the backend."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html")
    assert s.wait_for(lambda: s.count("/inference/legal-cp") >= 1)
    initial_cp = s.count("/inference/legal-cp")

    model = s.page.locator("#infer-model")
    model.fill("")
    model.press_sequentially("glm-", delay=40)
    s.page.wait_for_timeout(600)
    assert s.count("/inference/legal-cp") == initial_cp

    model.fill("")
    model.press_sequentially("deepseek-ai/DeepSeek-V3.2", delay=20)
    s.page.wait_for_timeout(100)
    assert s.count("/inference/legal-cp") == initial_cp
    assert s.wait_for(lambda: s.count("/inference/legal-cp") == initial_cp + 1)
    assert s.requests["/inference/legal-cp"][-1]["query"]["model_id"] == "deepseek-ai/DeepSeek-V3.2"
    s.assert_clean()


def test_inference_signed_in_asks_the_server_to_calibrate_with_ones_rows(browser_base):
    """Signed in, the page never downloads the caller's rows: the estimate
    asks the server to calibrate with them (`calibrate_with_mine`), and the
    page says how many of them calibrate it and how many were rejected, why."""
    browser, base = browser_base
    s = Session(browser, base, {
        "/api/auth/me": {"authEnabled": True, "user": {"id": "u1", "email": "a@example.com",
                                                       "user_metadata": {}},
                         "profile": {"username": "a"}, "isAdmin": False},
        "/api/bench/calibration": {
            "rows_used": 71174, "rows_rejected": 9882,
            "first_rejected": [{"id": "r1", "reason": "unknown symbol 'H'"}],
            "rejected_reasons": [{"reason": "column `shape_json` has unknown symbol 'H'",
                                  "rows": 1584}],
            "snapshot": 7, "measurement_scope": "a" * 16},
    })
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200")
    note = s.page.locator("#infer-calibration")
    assert s.wait_for(lambda: "71,174 of your rows" in note.inner_text()), note.inner_text()
    assert "9,882 rejected" in note.inner_text()
    s.page.click("#infer-calibration summary")
    assert "unknown symbol 'H'" in note.inner_text() and "1,584" in note.inner_text()
    # The link's estimate ran once the calibration was known.
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    body = s.requests["/inference/estimate"][0]["body"]
    assert body["calibrate_with_mine"] is True and "calibration_rows" not in body, body
    assert s.count("/api/bench/rows") == 0
    s.assert_clean()


_SIGNED_IN = {
    "/api/auth/me": {"authEnabled": True, "user": {"id": "u1", "email": "a@example.com",
                                                   "user_metadata": {}},
                     "profile": {"username": "a"}, "isAdmin": False},
    "/api/bench/calibration": {
        "rows_used": 12, "rows_rejected": 0, "first_rejected": [], "rejected_reasons": [],
        "snapshot": 7, "measurement_scope": "b" * 16},
}


def _sweep_link() -> str:
    import base64
    state = {"template": {"gpu_sku": "B200"}, "cfgs": [{"gpu_sku": "B200"}, {"gpu_sku": "B200"}]}
    enc = base64.urlsafe_b64encode(json.dumps(state).encode()).decode().rstrip("=")
    return ("/inference.html#sub=sweep&m=deepseek-ai%2FDeepSeek-V3%7Cdeepseek-ai%2FDeepSeek-V3.2"
            f"&s={enc}")


def open_pick(s: Session, control: str) -> None:
    """Open one of the Decode section's multi-selects (`MultiPick`).

    Its rows live in a popover, so they exist only while it is open; the
    trigger is clicked at its top-left corner because the middle of it
    carries the held values' chips, each with a × that removes one."""
    if not s.page.is_visible(f"#{control} [data-pick-panel]"):
        s.page.click(f"#{control} summary", position={"x": 10, "y": 8})
    s.page.wait_for_selector(f"#{control} [data-pick-panel]", timeout=10000)


def test_throughput_charts_are_views_the_backend_draws_of_one_cloud(browser_base):
    """The Scaling panel's Throughput section asks the backend for views of
    the parallel sweep it shows (the same SOL body, every context, so the
    same cache entry). It first asks what the cloud serves (max-batch lines
    per card × mode), once and holding no context — that probe is a function
    of the sweep alone; each form's default holds and lines are read off it
    — Pareto (the form it opens on) the default context, which the cloud's
    own values decide, and Plan's card, a line per mode; vs GPUs the context
    at the max batch in the first mode that serves, a line per card; vs
    batch a card, mode and GPU count that serve, a line per context — and a
    hold the reader ticks survives a form switch. Each switch asks one view:
    no request depends on its own answer. The page draws what comes back and
    computes no line or front."""
    browser, base = browser_base
    s = Session(browser, base)
    view = "/inference/parallel-sweep/frontier"

    def answer(route) -> None:
        # Like the server, the answer's values follow the request's holds —
        # here so that a default read off them would flip on every answer
        # (a held 8 GPUs offers 4, a held 4 offers 8) and never settle —
        # and its axes follow the phase asked for.
        body = json.loads(route.request.post_data or "{}")
        s.requests.setdefault(view, []).append({"body": body})
        held = (body.get("fix") or {}).get("num_gpus")
        answered = _frontier_view(body.get("phase") or "decode")
        values = {**answered["values"],
                  "num_gpus": [4] if held == [8] else [8]}
        route.fulfill(status=200, content_type="application/json",
                      body=json.dumps({**answered, "values": values}))

    s.page.route(f"**{view}", answer)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8")
    assert s.wait_for(lambda: s.count(view) >= 2)
    probe, first = s.requests[view][0]["body"], s.requests[view][1]["body"]
    # The panel's SOL sweep body: every context of the public grid.
    posted = s.requests["/inference/estimate-parallel-sweep"][-1]["body"]
    assert {**first["sweep"], "sol_only": True} == {**posted, "sol_only": True}
    assert posted["contexts"] == list(GALLERY_SEQ_LENS), posted["contexts"]
    # The context the panel opens on is the cloud's own: the Throughput
    # section's Context hold is the panel's one context control, and the
    # default it takes is read off what the cloud priced.
    ctx = _frontier_view()["values"]["context"][0]
    assert probe == {**probe, "fix": {"batch_key": ["max"]},
                     "group_by": ["gpu_sku", "mode"], "form": "line", "x": "num_gpus"}
    # It opens on Pareto, holding Plan's card: one line per deployment
    # through its batches, with the card's envelope over them.
    assert first["form"] == "frontier" and "x" not in first
    assert first["fix"] == {"context": [ctx], "gpu_sku": ["B200"]}
    assert first["group_by"] == ["gpu_sku", "layout"]
    assert first["envelope_by"] == ["gpu_sku"]
    s.page.wait_for_timeout(1500)
    assert s.count(view) == 2, "a view re-asked because of its own answer"

    def last() -> dict:
        return s.requests[view][-1]["body"]

    def click(selector: str) -> None:
        before = s.count(view)
        s.page.click(selector)
        assert s.wait_for(lambda: s.count(view) > before)
        s.page.wait_for_timeout(1000)
        assert s.count(view) - before <= 2, s.requests[view][before:]

    def switch(form: str) -> None:
        click(f"#infer-throughput-form-{form}")

    switch("num_gpus")
    assert last().get("x") == "num_gpus" and last()["form"] == "line"
    assert last()["fix"] == {"context": [ctx], "batch_key": ["max"], "mode": ["dp_ep"]}
    assert last()["group_by"] == ["gpu_sku"]

    switch("batch")
    assert last().get("x") == "batch" and last()["form"] == "line"
    # What the cloud serves (`_frontier_view`), whatever card KV storage shows.
    assert last()["fix"] == {"gpu_sku": ["B200"], "mode": ["dp_ep"], "num_gpus": [8]}
    assert last()["group_by"] == ["gpu_sku", "context"]

    switch("context")
    assert last().get("x") == "context" and last()["form"] == "line"
    # The X is the context, so the context is not held; the rung is.
    assert last()["fix"] == {"gpu_sku": ["B200"], "mode": ["dp_ep"],
                             "num_gpus": [8], "batch_key": ["max"]}

    switch("frontier")
    assert last()["form"] == "frontier"
    assert "x" not in last()
    assert last()["fix"] == {"context": [ctx], "gpu_sku": ["B200"]}
    # Back on Pareto: one line per deployment again.
    assert last()["group_by"] == ["gpu_sku", "layout"]
    assert last()["phase"] == "decode"

    # The other phase of the same cloud: one view asked, the same holds, and
    # the form the cloud cannot answer for it is disabled with its reason —
    # the page keeps no rule about which phase moves with what.
    click("#infer-throughput-phase-prefill")
    assert last()["phase"] == "prefill"
    assert last()["form"] == "frontier"
    assert last()["fix"] == {"context": [ctx], "gpu_sku": ["B200"]}
    # Prefill does not move with the batch: a deployment is one point, so
    # the lines are the modes' ladders.
    assert last()["group_by"] == ["gpu_sku", "mode"]
    assert s.page.is_disabled("#infer-throughput-form-batch")
    assert "does not move with batch" in (
        s.page.get_attribute("#infer-throughput-form-batch", "title") or "")
    assert not s.page.is_disabled("#infer-throughput-form-context")
    switch("context")
    assert last() == {**last(), "phase": "prefill", "form": "line", "x": "context"}
    click("#infer-throughput-phase-decode")
    assert last()["phase"] == "decode" and last().get("x") == "context"

    switch("frontier")
    assert last()["form"] == "frontier"

    def tick(control: str, value: str) -> None:
        open_pick(s, control)
        s.page.check(f"#{control} input[value='{value}']")

    # Every dimension the cloud gives a CHOICE on is a control of the row,
    # held or not — nothing a reader can change sits behind a disclosure.
    # A dimension the cloud answers with ONE value is no control at all:
    # it is said in the quiet line under the row, not drawn as a dead
    # "any" box. Which is which is the cloud's `values`, not a list this
    # page keeps: here the mode and the batch are the two with a choice.
    assert s.page.query_selector("#infer-throughput-fix-mode") is not None
    assert s.page.query_selector("#infer-throughput-fix-batch_key") is not None
    assert s.page.query_selector("#infer-throughput-fix-draft_tokens") is None
    fixed = s.page.inner_text("#infer-throughput [data-fixed-note]")
    assert "Draft tokens 0" in fixed and "GPU B200" in fixed
    open_pick(s, "infer-throughput-fix-mode")
    s.page.wait_for_function(
        'document.querySelectorAll("#infer-throughput-fix-mode input[type=checkbox]")'
        ".length >= 2", timeout=10000)
    modes = s.page.eval_on_selector_all("#infer-throughput-fix-mode input[type=checkbox]",
                                        "els => els.map(e => e.value)")
    tick("infer-throughput-fix-mode", modes[1])
    assert s.wait_for(lambda: last()["fix"] == {"context": [ctx], "gpu_sku": ["B200"],
                                                "mode": modes[1:2]})
    tick("infer-throughput-lines", "batch_key")
    assert s.wait_for(lambda: last()["group_by"] == ["gpu_sku", "layout", "batch_key"])
    # The reader's hold and lines survive a switch; the rest are the form's
    # — Pareto's card was a default, so vs GPUs draws every card again.
    switch("num_gpus")
    assert last().get("x") == "num_gpus"
    assert last()["fix"] == {"context": [ctx], "batch_key": ["max"], "mode": modes[1:2]}
    # A deployment fixes its GPU count: along the GPU count it is no line.
    assert last()["group_by"] == ["gpu_sku", "batch_key"]
    s.assert_clean()


def test_throughput_a_hold_of_several_values_draws_a_line_apiece(browser_base):
    """Holding SEVERAL values of a dimension is asking to see several. A line
    view keeps one point per X — the best — so on a line form every held
    value of another dimension lands on the same X, and all but one would
    be dropped from the chart with nothing saying so. Each held value is
    its own line instead. The X itself is never a line of itself (a
    deployment along its GPU count is one point), and is not offered as
    one; a dimension that fixes the X is not either."""
    browser, base = browser_base
    s = Session(browser, base)
    view = "/inference/parallel-sweep/frontier"
    # Two GPU counts, so the X of this form is a dimension the Lines
    # control would otherwise offer; and a view that says it kept the best
    # of several layouts at one X (`frontier.line_view`'s `merged`).
    answered = {**_FRONTIER_VIEW, "merged": ["layout"],
                "values": {**_FRONTIER_VIEW["values"], "num_gpus": [4, 8]}}

    def answer(route) -> None:
        s.requests.setdefault(view, []).append(
            {"body": json.loads(route.request.post_data or "{}")})
        route.fulfill(status=200, content_type="application/json",
                      body=json.dumps(answered))

    s.page.route(f"**{view}", answer)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8")
    assert s.wait_for(lambda: s.count(view) >= 2)
    s.page.wait_for_timeout(1200)  # the view the section opens on has settled

    def last() -> dict:
        return s.requests[view][-1]["body"]

    s.page.click("#infer-throughput-form-num_gpus")
    assert s.wait_for(lambda: last().get("x") == "num_gpus")
    s.page.wait_for_timeout(1000)
    # One batch held: one line per card, as before.
    assert last()["fix"]["batch_key"] == ["max"]
    assert last()["group_by"] == ["gpu_sku"]

    # A second batch held: a line apiece, and the Lines control says which
    # dimension the chart is split by.
    open_pick(s, "infer-throughput-fix-batch_key")
    s.page.check("#infer-throughput-fix-batch_key input[value='b8']")
    assert s.wait_for(lambda: last()["group_by"] == ["gpu_sku", "batch_key"])
    assert last()["fix"]["batch_key"] == ["max", "b8"]
    s.page.keyboard.press("Escape")
    assert "Batch" in s.page.inner_text("#infer-throughput-lines summary")

    # What the chart cost to be a line, in the reader's own words: the
    # view says which dimensions it kept the best of, and the page says so
    # rather than drawing one of them and calling it the chart of all.
    note = s.page.inner_text("#infer-throughput [data-subtitle]")
    assert "best of the Layout" in note and "meet at one X" in note

    # What this form can draw a line of: not its own X, and not a
    # deployment (a layout fixes the GPU count it is drawn along).
    open_pick(s, "infer-throughput-lines")
    offered = s.page.eval_on_selector_all(
        "#infer-throughput-lines input[type=checkbox]", "els => els.map(e => e.value)")
    assert "num_gpus" not in offered and "layout" not in offered
    assert "batch_key" in offered and "mode" in offered
    s.assert_clean()


def test_throughput_absent_note_renders_empty_and_half_lines_by_group_dims(browser_base):
    """The Throughput panel's absence note (`[data-absent-lines]` /
    `[data-absent-reason]`) renders refusals on both empty and half-drawn
    series, names each series from the active `group_by` dimensions without
    dropping non-layout splits (`context`, `num_gpus`, `batch_key`) or
    repeating `_fixed_by` coordinates implied by `layout`, does not silently
    merge distinct series under a bare card name, and handles empty reasons
    and identical wording across distinct `refused` owners cleanly."""
    browser, base = browser_base
    s = Session(browser, base)
    view = "/inference/parallel-sweep/frontier"
    base_values = {
        **_FRONTIER_VIEW["values"],
        "context": [4096, 131072],
        "num_gpus": [4, 8],
        "batch_key": ["b8", "max"],
    }

    def answer(route) -> None:
        body = json.loads(route.request.post_data or "{}")
        s.requests.setdefault(view, []).append({"body": body})
        form = body.get("form")
        x = body.get("x")
        group_by = body.get("group_by") or []
        if form == "frontier":
            series = [
                # Empty line (all points refused); `_fixed_by` carries mode
                # and num_gpus, which must NOT be repeated beside `layout`.
                {"group": {"gpu_sku": "B200", "layout": "EP32·DP32",
                           "mode": "dp_ep", "num_gpus": 32},
                 "frontier": [],
                 "absent": [{"refused": "capacity",
                             "reason": "weights exceed usable HBM",
                             "points": 2}]},
                # Half-drawn line (drawn points + refused point).
                {"group": {"gpu_sku": "B200", "layout": "EP8·DP8",
                           "mode": "dp_ep", "num_gpus": 8},
                 "frontier": _FRONTIER_LINE,
                 "absent": [{"refused": "card",
                             "reason": "exceeds card domain",
                             "points": 1}]},
                # Clean line: omitted from the absence note.
                {"group": {"gpu_sku": "B200", "layout": "EP16·DP16",
                           "mode": "dp_ep", "num_gpus": 16},
                 "frontier": _FRONTIER_LINE},
            ]
        elif x == "batch":
            # Default `vs batch` groups by ["gpu_sku", "context"]: two
            # distinct context series sharing one weight-overflow reason
            # (one half-drawn, one empty) plus a 128K-only KV refusal.
            series = [
                {"group": {"gpu_sku": "B200", "context": 4096},
                 "points": _FRONTIER_LINE,
                 "absent": [{"refused": "capacity",
                             "reason": "weights exceed usable HBM",
                             "points": 1}]},
                {"group": {"gpu_sku": "B200", "context": 131072},
                 "points": [],
                 "absent": [
                     {"refused": "capacity",
                      "reason": "weights exceed usable HBM",
                      "points": 1},
                     {"refused": "capacity",
                      "reason": "KV budget is too small",
                      "points": 1},
                 ]},
            ]
        elif x == "context" and group_by == ["gpu_sku", "num_gpus"]:
            # Multi-selected `num_gpus` plus empty-reason & same-wording
            # different-`refused` edge cases.
            series = [
                {"group": {"gpu_sku": "B200", "num_gpus": 4},
                 "points": [],
                 "absent": [{"refused": "card", "reason": "", "points": 1}]},
                {"group": {"gpu_sku": "B200", "num_gpus": 8},
                 "points": _FRONTIER_LINE,
                 "absent": [
                     {"refused": "card", "reason": "same wording", "points": 1},
                     {"refused": "layout", "reason": "same wording", "points": 2},
                 ]},
            ]
        elif x == "num_gpus" and group_by == ["gpu_sku", "batch_key"]:
            series = [
                {"group": {"gpu_sku": "B200", "batch_key": "max"},
                 "points": _FRONTIER_LINE,
                 "absent": [{"refused": "card",
                             "reason": "exceeds card domain",
                             "points": 3}]},
                {"group": {"gpu_sku": "B200", "batch_key": "b8"},
                 "points": _FRONTIER_LINE,
                 "absent": [{"refused": "card",
                             "reason": "exceeds card domain",
                             "points": 2}]},
            ]
        else:
            # Probe (`x=num_gpus`, `group_by=["gpu_sku", "mode"]`) and
            # default `vs context` (`group_by=["gpu_sku"]`): clean, no absent.
            series = [{"group": {"gpu_sku": "B200", "mode": "dp_ep"},
                       "frontier": _FRONTIER_LINE, "points": _FRONTIER_LINE}]
        route.fulfill(status=200, content_type="application/json",
                      body=json.dumps({**_FRONTIER_VIEW,
                                       "values": base_values,
                                       "series": series}))

    def absent_rows() -> list[str]:
        return s.page.eval_on_selector_all(
            "#infer-throughput [data-absent-lines] [data-absent-reason]",
            "els => els.map(e => e.textContent.trim())",
        )

    def last() -> dict:
        return s.requests[view][-1]["body"]

    s.page.route(f"**{view}", answer)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8")
    assert s.wait_for(lambda: s.count(view) >= 2)
    s.page.wait_for_selector("#infer-throughput [data-absent-lines]", timeout=10000)

    # 1. Pareto (`group_by = ["gpu_sku", "layout"]`): empty + half-drawn lines
    # render their counts and reasons without repeating `_fixed_by` dims.
    assert last()["group_by"] == ["gpu_sku", "layout"]
    assert absent_rows() == [
        "B200 · EP32·DP32: 2 points not drawn — weights exceed usable HBM",
        "B200 · EP8·DP8: 1 point not drawn — exceeds card domain",
    ]

    # 2. Default `vs batch` (`group_by = ["gpu_sku", "context"]`): preserves
    # `context` in each line name and keeps distinct context series apart
    # rather than silently collapsing them into bare "B200".
    s.page.click("#infer-throughput-form-batch")
    assert s.wait_for(lambda: last().get("x") == "batch")
    assert last()["group_by"] == ["gpu_sku", "context"]
    assert s.wait_for(lambda: any("ctx 128K" in r for r in absent_rows()))
    assert absent_rows() == [
        "B200 · ctx 4K, B200 · ctx 128K: 2 points not drawn — weights exceed usable HBM",
        "B200 · ctx 128K: 1 point not drawn — KV budget is too small",
    ]

    # 3. `vs context`: clean response omits `[data-absent-lines]`; multi-select
    # `num_gpus` preserves GPU counts, avoids a trailing dash on empty reason,
    # and keeps same-text refusals from different `refused` owners separate.
    s.page.click("#infer-throughput-form-context")
    assert s.wait_for(lambda: last().get("x") == "context")
    assert s.wait_for(
        lambda: s.page.locator("#infer-throughput [data-absent-lines]").count() == 0
    )
    open_pick(s, "infer-throughput-fix-num_gpus")
    s.page.check("#infer-throughput-fix-num_gpus input[value='4']")
    assert s.wait_for(lambda: last()["group_by"] == ["gpu_sku", "num_gpus"])
    s.page.keyboard.press("Escape")
    s.page.wait_for_selector("#infer-throughput [data-absent-lines]", timeout=10000)
    assert absent_rows() == [
        "B200 · 4 GPUs: 1 point not drawn — card",
        "B200 · 8 GPUs: 1 point not drawn — card: same wording",
        "B200 · 8 GPUs: 2 points not drawn — layout: same wording",
    ]
    assert not any(r.endswith(("—", "— ")) for r in absent_rows())

    # 4. `vs GPUs` with multi-selected `batch_key` (`group_by = ["gpu_sku",
    # "batch_key"]`): preserves batch labels and sums points across both lines.
    s.page.click("#infer-throughput-form-num_gpus")
    assert s.wait_for(lambda: last().get("x") == "num_gpus")
    assert s.wait_for(
        lambda: s.page.locator("#infer-throughput [data-absent-lines]").count() == 0
    )
    open_pick(s, "infer-throughput-fix-batch_key")
    s.page.check("#infer-throughput-fix-batch_key input[value='b8']")
    assert s.wait_for(lambda: last()["group_by"] == ["gpu_sku", "batch_key"])
    s.page.keyboard.press("Escape")
    s.page.wait_for_selector("#infer-throughput [data-absent-lines]", timeout=10000)
    assert absent_rows() == [
        "B200 · max batch, B200 · batch 8: 5 points not drawn — exceeds card domain",
    ]
    s.assert_clean()


def test_throughput_holds_are_multi_selects_a_reader_can_see_are_multi(browser_base):
    """Every hold of the Throughput section is a multi-select, and says so: the
    trigger carries the held values as chips (a × apiece, two of them and
    then a count), the popover filters when the dimension has many values
    (every GPU), ticking a second value holds both and asks exactly one
    view for the change, and Escape closes the popover. An empty hold is
    "any" — the dimension is not held at all."""
    browser, base = browser_base
    s = Session(browser, base)
    view = "/inference/parallel-sweep/frontier"
    # Every card the sweep could serve, so the picker is a long list (its
    # filter box appears past eight values); the cloud's values do not
    # follow this request's holds, which is what the real view answers for
    # the dimension it is asked about.
    cards = ["A100-40G-SXM", "A100-40G-PCIe", "A100-80G-SXM", "A100-80G-PCIe",
             "A800-80G-SXM", "H100-PCIe", "H100-SXM", "H200", "H20", "B100",
             "B200", "B300", "GB200", "GB300", "RTX-4090"]

    def answer(route) -> None:
        s.requests.setdefault(view, []).append(
            {"body": json.loads(route.request.post_data or "{}")})
        route.fulfill(status=200, content_type="application/json", body=json.dumps(
            {**_FRONTIER_VIEW,
             "values": {**_FRONTIER_VIEW["values"], "gpu_sku": cards}}))

    s.page.route(f"**{view}", answer)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8")
    assert s.wait_for(lambda: s.count(view) >= 2)
    s.page.wait_for_timeout(1200)  # the view the section opens on has settled

    gpu = "infer-throughput-fix-gpu_sku"
    rows = f"#{gpu} input[type=checkbox]"
    # Closed, the control is one trigger: no row is in the page.
    assert s.page.locator(rows).count() == 0
    assert s.page.get_attribute(f"#{gpu} summary", "aria-expanded") == "false"
    open_pick(s, gpu)
    assert s.page.get_attribute(f"#{gpu} summary", "aria-expanded") == "true"
    assert s.page.locator(rows).count() == len(cards)
    s.page.fill(f"#{gpu} input[type=text]", "h1")
    assert s.wait_for(lambda: s.page.locator(rows).count() == 2)
    assert s.page.eval_on_selector_all(
        rows, "els => els.map(e => e.value)") == ["H100-PCIe", "H100-SXM"]
    s.page.fill(f"#{gpu} input[type=text]", "")
    assert s.wait_for(lambda: s.page.locator(rows).count() == len(cards))

    def held() -> list | None:
        return (s.requests[view][-1]["body"].get("fix") or {}).get("gpu_sku")

    # Pareto opens holding Plan's card; ticking two more holds all three,
    # one view asked per tick, and the popover stays open for the next.
    before = s.count(view)
    s.page.check(f"#{gpu} input[value='H100-SXM']")
    assert s.wait_for(lambda: held() == ["B200", "H100-SXM"])
    s.page.check(f"#{gpu} input[value='H200']")
    assert s.wait_for(lambda: held() == ["B200", "H100-SXM", "H200"])
    s.page.wait_for_timeout(1200)
    assert s.count(view) - before == 2, s.requests[view][before:]
    assert s.page.is_visible(f"#{gpu} [data-pick-panel]")
    trigger = s.page.inner_text(f"#{gpu} summary")
    assert "B200" in trigger and "H100-SXM" in trigger and "+1" in trigger
    s.page.keyboard.press("Escape")
    assert s.wait_for(lambda: not s.page.is_visible(f"#{gpu} [data-pick-panel]"))

    # A chip's × drops that card — one more view, and the click does not
    # open the popover it sits in.
    at = s.count(view)
    s.page.click(f"#{gpu} summary button[aria-label='Remove H100-SXM']")
    assert s.wait_for(lambda: held() == ["B200", "H200"])
    s.page.wait_for_timeout(1000)
    assert s.count(view) - at == 1, s.requests[view][at:]
    assert not s.page.is_visible(f"#{gpu} [data-pick-panel]")

    # Cleared, the dimension is not held: every card the cloud serves.
    open_pick(s, gpu)
    s.page.click(f"#{gpu} [data-pick-clear]")
    assert s.wait_for(lambda: held() is None)
    s.assert_clean()


def test_a_dimension_the_cloud_gives_a_choice_on_is_a_control(browser_base):
    """Whether a cloud dimension gets a picker is read off the cloud's own
    `values`, not a list this page keeps: one value is nothing to pick and
    is stated in the line under the row; two or more make it a control of
    the row itself, held or not.

    The speculative knobs are the case that matters — a plain decode sweep
    answers one draft-token count, so eight "any" boxes used to sit in the
    row with nothing behind them. Here the same cloud answers two, and the
    picker is back."""
    browser, base = browser_base
    s = Session(browser, base)
    view = "/inference/parallel-sweep/frontier"
    drafted = _frontier_view()
    drafted = {**drafted,
               "values": {**drafted["values"], "draft_tokens": [0, 4]}}

    def answer(route) -> None:
        s.requests.setdefault(view, []).append(
            {"body": json.loads(route.request.post_data or "{}")})
        route.fulfill(status=200, content_type="application/json",
                      body=json.dumps(drafted))

    s.page.route(f"**{view}", answer)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8")
    assert s.wait_for(lambda: s.count(view) >= 2)
    # Three dimensions with a choice and none of them held: mode, batch and
    # now the draft tokens — all three controls of the row, none of them
    # behind a disclosure.
    s.page.wait_for_selector("#infer-throughput-fix-draft_tokens", timeout=15000)
    assert s.page.query_selector("#infer-throughput-fix-mode") is not None
    assert s.page.query_selector("#infer-throughput-fix-batch_key") is not None
    fixed = s.page.inner_text("#infer-throughput [data-fixed-note]")
    assert "Draft tokens" not in fixed and "Acceptance 1" in fixed
    # Holding one asks for that view, and the control stays where it was:
    # nothing moves under the click that set it.
    open_pick(s, "infer-throughput-fix-draft_tokens")
    s.page.check("#infer-throughput-fix-draft_tokens input[value='4']")
    assert s.wait_for(lambda: (s.requests[view][-1]["body"].get("fix") or {})
                      .get("draft_tokens") == [4])
    s.page.keyboard.press("Escape")
    assert s.wait_for(lambda: s.page.query_selector(
        "#infer-throughput-fix-draft_tokens") is not None)
    s.assert_clean()


@pytest.mark.parametrize("signed_in", [True, False])
def test_scaling_and_compare_sweeps_calibrate_like_the_estimate(browser_base, signed_in):
    """The Scaling panels' sweeps and the Compare sweep ask the server to
    calibrate with the caller's rows exactly when the estimate does: signed
    in, every body carries `calibrate_with_mine`; signed out, none does."""
    browser, base = browser_base
    s = Session(browser, base, _SIGNED_IN if signed_in else None)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8")
    assert s.wait_for(lambda: s.count("/inference/estimate-parallel-sweep") >= 1)
    for path in ("/inference/estimate", "/inference/estimate-parallel-sweep"):
        for r in s.requests[path]:
            assert r["body"].get("calibrate_with_mine") is (True if signed_in else None), \
                (path, r["body"])
            assert "calibration_rows" not in r["body"], (path, r["body"])
    s.assert_clean()
    s.page.close()

    s = Session(browser, base, _SIGNED_IN if signed_in else None)
    s.goto(_sweep_link())
    if signed_in:
        assert s.wait_for(lambda: s.count("/api/bench/calibration") >= 1)
        s.page.wait_for_timeout(300)
    s.page.click("#ic-run", timeout=15000)
    assert s.wait_for(lambda: s.count("/inference/estimate-sweep") >= 2)
    for r in s.requests["/inference/estimate-sweep"]:
        assert r["body"].get("calibrate_with_mine") is (True if signed_in else None), r["body"]
    # The trade-off's fronts read the rows' sweeps as they were posted.
    assert s.wait_for(lambda: s.count("/inference/estimate-sweep/frontier") >= 1)
    assert s.requests["/inference/estimate-sweep/frontier"][-1]["body"]["sweeps"] == [
        r["body"] for r in s.requests["/inference/estimate-sweep"]]
    # A chart draws once it is near the viewport (`useNearViewport`).
    s.page.locator("#ic-chart-scatter").scroll_into_view_if_needed()
    s.page.wait_for_selector("#ic-chart-scatter canvas", timeout=10000)
    # One line per row over its batch points by default; a batch point
    # draws the rows there, with the baseline control.
    assert s.page.input_value("#ic-scatter-batch") == "all"
    assert s.page.locator("#ic-scatter-baseline").count() == 0
    s.page.select_option("#ic-scatter-batch", "max")
    s.page.wait_for_selector("#ic-scatter-baseline", timeout=5000)
    s.page.wait_for_selector("#ic-chart-scatter canvas", timeout=5000)
    s.assert_clean()


def test_inference_signed_out_sends_no_calibration(browser_base):
    """Signed out: no corpus to read, nothing asked of the server; the page
    says signing in would calibrate with one's own rows."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200")
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    body = s.requests["/inference/estimate"][-1]["body"]
    assert "calibrate_with_mine" not in body and "calibration_rows" not in body, body
    assert s.count("/api/bench/calibration") == 0 and s.count("/api/bench/rows") == 0
    assert "Sign in to calibrate" in s.page.locator("#infer-calibration").inner_text()
    s.assert_clean()


def test_inference_share_link_reaches_estimate_and_drilldowns(browser_base):
    """The link's calibration inputs reach the estimate; the compute graph is
    drawn for the estimate's deployment and framework, not the live form. The
    link is an old one: its `framework_version` (bindings are not versioned
    any more) is read and ignored, its `selection=framework_version` is the
    framework's measured kernels, `latest`, and its precision keys predate
    precision profiles — they leave the URL unapplied, the page says so, and
    the estimate is as shipped."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8"
           "&w_dtype=1&w_gran=per-channel&compute_dtype=1&kv_dtype=fp8&selection=framework_version"
           "&framework=vllm&framework_version=0.21.0")
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1), "link did not auto-run the estimate"
    body = s.requests["/inference/estimate"][0]["body"]
    assert not _RETIRED_PRECISION_FIELDS & set(body), body
    assert "precision" not in body, body
    assert body["selection_mode"] == "latest"
    assert body["framework"] == "vllm" and "framework_version" not in body
    assert body["parallel"]["ep_moe"] == 8

    notice = s.page.locator("#infer-precision [data-precision-notice]")
    notice.wait_for(timeout=10000)
    assert "predate precision profiles" in notice.inner_text()
    h = parse_qs(urlparse(s.page.url).fragment)
    for k in ("w_dtype", "w_gran", "compute_dtype", "kv_dtype", "prec"):
        assert k not in h, h
    assert h.get("framework") == ["vllm"] and h.get("selection") == ["latest"], h
    assert "framework_version" not in h, h

    # Change EP in the live form without re-estimating: the graph still draws
    # the deployment the numbers on screen were computed for.
    s.page.wait_for_selector("#infer-graph-refresh", state="attached", timeout=15000)
    s.page.evaluate("document.querySelectorAll('#infer-results details').forEach(d => d.open = true)")
    s.page.click("#infer-graph-refresh")
    assert s.wait_for(lambda: s.count("/inference/compute-graph") >= 1)
    q = s.requests["/inference/compute-graph"][-1]["query"]
    assert q["framework"] == "vllm" and "framework_version" not in q, q
    assert q["ep_moe"] == "8", q
    s.assert_clean()


def test_inference_precision_preset_reaches_every_request(browser_base):
    """A `prec=` link's preset is the page's profile: the estimate, the
    model-level Scaling sweep and the compute graph carry it, and the response's label
    is shown. Picking As shipped drops it from the URL and the requests."""
    browser, base = browser_base
    estimate = {**_fixture("estimate_deepseek_v3_b200.json"), "precision": {
        "profile_key": "k", "label": "KV FP8", "preset": "kv_fp8", "canonical": {},
        "overridden": True, "inapplicable": [],
        "effective": [
            {"category": "cache", "selector": "latent", "as_shipped": "BF16",
             "effective": "FP8 E4M3 · per-tensor F32", "source": "profile", "changed": True},
            {"category": "weights", "selector": "weight_class", "as_shipped": "FP8 block128",
             "effective": "FP8 block128", "source": "as shipped", "changed": False},
        ]}}
    s = Session(browser, base, overrides={"/inference/estimate": estimate})
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8&prec=kv_fp8")
    want = {"preset": "kv_fp8"}
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    assert s.requests["/inference/estimate"][0]["body"]["precision"] == want
    assert s.wait_for(lambda: s.count("/inference/estimate-parallel-sweep") >= 1)
    for path in ("/inference/estimate-parallel-sweep",):
        for r in s.requests[path]:
            assert r["body"]["precision"] == want, (path, r["body"])
            assert not _RETIRED_PRECISION_FIELDS & set(r["body"]), (path, r["body"])
    applied = s.page.locator("#infer-precision-applied")
    applied.wait_for(timeout=10000)
    text = applied.inner_text()
    assert "KV FP8" in text and "latent: BF16 → FP8 E4M3 · per-tensor F32" in text, text
    assert "weight_class" not in text, text
    assert s.page.get_attribute("#infer-precision [data-preset=kv_fp8]", "aria-pressed") == "true"

    s.page.evaluate("document.querySelectorAll('#infer-results details').forEach(d => d.open = true)")
    s.page.click("#infer-graph-refresh")
    assert s.wait_for(lambda: s.count("/inference/compute-graph") >= 1)
    assert json.loads(s.requests["/inference/compute-graph"][-1]["query"]["precision"]) == want

    s.page.click("#infer-precision [data-preset=as_shipped]")
    assert s.wait_for(lambda: "prec=" not in s.page.evaluate("location.hash"))
    s.page.click("[data-action=run-estimate]")
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 2)
    assert "precision" not in s.requests["/inference/estimate"][-1]["body"]
    s.assert_clean()


def test_inference_refused_preset_shows_the_reason_instead_of_numbers(browser_base):
    """A profile the GPU cannot run is refused by the backend; its reason
    stands where the estimate's numbers would be."""
    browser, base = browser_base
    why = "H100-SXM has no peak-FLOPs column for FP4_E2M1"
    s = Session(browser, base, overrides={
        "/inference/estimate": Refusal(422, {"detail": why}),
    })
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=H100-SXM&prec=w_nvfp4_w4a4_kv_fp8")
    refused = s.page.locator("#infer-estimate-refused")
    refused.wait_for(timeout=15000)
    assert why in refused.inner_text()
    assert s.page.locator("#infer-results").is_hidden()
    s.errors = [e for e in s.errors if "422" not in e]  # the refusal itself
    s.assert_clean()


def test_inference_graph_is_analysed_at_the_estimates_step(browser_base):
    """The compute graph query carries the step of the estimate on screen —
    its input / output length and each phase's batch as the estimate
    reports them — not the live form's length."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8"
           "&framework=vllm&selection=latest")
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    est = _fixture("estimate_deepseek_v3_b200.json")
    s.page.wait_for_selector("#infer-graph-refresh", state="attached", timeout=15000)
    s.page.evaluate("document.querySelectorAll('#infer-results details').forEach(d => d.open = true)")
    s.page.fill("#infer-avg-in", "4096")  # live form only; the estimate stays
    s.page.click("#infer-graph-refresh")
    assert s.wait_for(lambda: s.count("/inference/compute-graph") >= 1)
    q = s.requests["/inference/compute-graph"][-1]["query"]
    assert q["phase"] == "prefill", q
    assert q["avg_input_tokens"] == str(est["avg_input_tokens"]), q
    assert q["avg_output_tokens"] == str(est["avg_output_tokens"]), q
    assert q["batch_size"] == str(est["phases"]["prefill"]["batch"]), q
    assert q["prefix_cached_tokens"] == "0" and q["speculative_draft_tokens"] == "0", q
    assert q["cp_scheme"] == "pcp", q

    s.page.click("#infer-graph-phase-decode")
    s.page.click("#infer-graph-refresh")
    assert s.wait_for(lambda: s.requests["/inference/compute-graph"][-1]["query"]["phase"] == "decode")
    q = s.requests["/inference/compute-graph"][-1]["query"]
    assert q["batch_size"] == str(est["phases"]["decode"]["batch"]), q
    assert q["avg_input_tokens"] == str(est["avg_input_tokens"]), q
    s.assert_clean()


def test_inference_scaling_ngpu_dropdown_slices_one_answer(browser_base):
    """KV storage's GPU-count is a dropdown, but changing it is a local slice
    of the one model-level answer: no second POST. Default stays 8
    (AUDIT_PARALLEL)."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html")
    assert s.wait_for(lambda: s.count("/inference/estimate-parallel-sweep") >= 1), "Scaling sweep never fired"
    s.page.wait_for_selector("#infer-scaling-ngpu", timeout=15000)
    opts = s.page.eval_on_selector_all(
        "#infer-scaling-ngpu option", "els => els.map(e => e.value)")
    assert opts == ["1", "2", "4", "8", "16", "32", "64", "128"]
    assert s.page.input_value("#infer-scaling-ngpu") == "8"
    first = s.requests["/inference/estimate-parallel-sweep"][-1]["body"] or {}
    assert first.get("model_id") == "deepseek-ai/DeepSeek-V3", first
    assert "gpu_skus" not in first, first
    s.page.select_option("#infer-scaling-ngpu", "16")
    s.page.wait_for_timeout(300)
    assert s.count("/inference/estimate-parallel-sweep") == 1
    assert s.count("/inference/estimate-sweep") == 0
    s.assert_clean()


def test_inference_scaling_ngpu_hides_infeasible_degrees(browser_base):
    """Once the parallel sweep lands, GPU-count options are the feasible
    degrees on that SKU — infeasible rungs drop off the dropdown."""
    feasible = {4, 8, 16}
    points = [
        {"x": x, "context": 4096, "feasible": x in feasible,}
        for x in (2, 4, 8, 16, 32, 64, 128)
    ]
    blob = {"moe_enabled": True, "series": [{"gpu_sku": "B200", "points": points}]}
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/inference/estimate-parallel-sweep": {
            "by_mode": {m: blob for m in ("dp_ep", "cp_ep", "tp_ep", "tp_tp")},
        },
    })
    s.goto("/inference.html")
    s.page.wait_for_selector("#infer-scaling-ngpu", timeout=15000)
    assert s.wait_for(lambda: s.count("/inference/estimate-parallel-sweep") >= 1)
    assert s.wait_for(lambda: s.page.eval_on_selector_all(
        "#infer-scaling-ngpu option", "els => els.map(e => e.value)") == ["4", "8", "16"]), (
        s.page.eval_on_selector_all("#infer-scaling-ngpu option", "els => els.map(e => e.value)"))
    assert s.page.input_value("#infer-scaling-ngpu") == "8"
    s.assert_clean()


def test_inference_scaling_ngpu_says_why_no_degree_fits(browser_base):
    """A swept SKU with no feasible degree offers no GPU count and says the
    backend's reason, instead of offering a default rung that does not fit."""
    reason = "weights (900.00 GiB) exceed usable HBM."
    points = [{"x": x, "context": 4096, "feasible": False, "reason": reason}
              for x in (2, 4, 8, 16)]
    blob = {"moe_enabled": True, "series": [{"gpu_sku": "B200", "points": points}]}
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/inference/estimate-parallel-sweep": {
            "by_mode": {m: blob for m in ("dp_ep", "cp_ep", "tp_ep", "tp_tp")},
        },
    })
    s.goto("/inference.html")
    s.page.wait_for_selector("#infer-scaling-ngpu", timeout=15000)
    assert s.wait_for(lambda: s.count("/inference/estimate-parallel-sweep") >= 1)
    # No count to offer is a dash, not an empty box over a value nobody
    # chose: the select is disabled and carries why.
    assert s.wait_for(lambda: s.page.eval_on_selector_all(
        "#infer-scaling-ngpu option", "els => els.map(e => e.textContent)") == ["—"])
    assert s.wait_for(lambda: s.page.is_disabled("#infer-scaling-ngpu"))
    assert s.page.input_value("#infer-scaling-ngpu") == ""
    assert s.wait_for(lambda: reason in s.page.inner_text("#infer-scaling"))
    s.assert_clean()


def test_inference_scaling_while_it_computes_keeps_its_shape_and_says_so_once(browser_base):
    """A cold panel — no sweep of it has answered — is not a void with a
    sentence in it: the Throughput section's title, switches and controls'
    row stand (greyed), both chart areas are skeletons of the size their
    charts will be, and the status is said ONCE, naming what is computed and
    that a first visit has nothing cached. The GPU-count select shows a dash
    rather than an empty box."""
    browser, base = browser_base
    s = Session(browser, base)
    # Neither the model-level sweep nor a view of it ever answers.
    for path in ("/inference/estimate-parallel-sweep",
                 "/inference/parallel-sweep/frontier"):
        s.hold.add(path)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8")
    s.page.wait_for_selector("#infer-throughput", timeout=15000)
    # The shape the answer will have: the section's header and controls, and
    # a skeleton where each chart goes (the throughput chart, and KV
    # storage's pair).
    assert s.page.inner_text("#infer-throughput-phase-decode") == "Decode"
    assert s.page.is_disabled("#infer-throughput-phase-decode")
    assert s.page.is_disabled("#infer-throughput-form-frontier")
    assert s.page.locator("#infer-throughput [data-controls-skeleton]").count() == 1
    assert s.wait_for(lambda: s.page.locator("[data-chart-skeleton]").count() == 3), (
        s.page.locator("[data-chart-skeleton]").count())
    assert s.page.locator("#infer-throughput [data-chart-skeleton]").count() == 1
    # One status line for the panel, saying what is being computed and why a
    # first visit is slow — and only one, whatever is still pending.
    assert s.page.locator("#infer-scaling [data-panel-status]").count() == 1
    said = s.page.inner_text("[data-panel-status]")
    assert "Computing the deployment sweep" in said, said
    assert "nothing is cached" in said, said
    assert s.page.inner_text("#infer-scaling").count("Computing the deployment sweep") == 1
    # The GPU count has no answer yet: a dash, disabled — never an empty box.
    assert s.page.eval_on_selector_all(
        "#infer-scaling-ngpu option", "els => els.map(e => e.textContent)") == ["—"]
    assert s.page.is_disabled("#infer-scaling-ngpu")
    assert s.page.inner_text("#infer-scaling-ngpu") == "—"
    s.assert_clean()


def test_inference_scaling_says_a_hold_once(browser_base):
    """The panel's one sweep waits on the caller's calibration rows, still
    being read, and says that once."""
    browser, base = browser_base
    s = Session(browser, base, overrides={"/api/auth/me": {
        "authEnabled": True, "user": {"id": "u1", "email": "a@b.c"},
        "profile": {"display_name": "A"}, "isAdmin": False}})
    s.hold.add("/api/bench/calibration")
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8")
    s.page.wait_for_selector("[data-panel-status]", timeout=15000)
    assert s.wait_for(
        lambda: "calibration rows" in s.page.inner_text("[data-panel-status]")), (
        s.page.inner_text("[data-panel-status]"))
    panel = s.page.inner_text("#infer-scaling")
    assert panel.count("Reading your calibration rows") == 1, panel
    # Nothing was asked while the rows are unknown: an uncalibrated sweep
    # would have to be thrown away and asked again.
    assert s.count("/inference/estimate-parallel-sweep") == 0
    s.assert_clean()


def test_inference_scaling_context_is_held_once_in_the_throughput_row(browser_base):
    """The panel has ONE context control — the Throughput section's Context
    hold, offering the contexts the cloud priced. There is no second context
    picker above it, and the panel opens holding one context (so the
    measured answer has a context to be read at)."""
    view = "/inference/parallel-sweep/frontier"
    answered = _frontier_view()
    contexts = [1024, 4096, 131072]
    browser, base = browser_base
    s = Session(browser, base, overrides={
        view: {**answered, "values": {**answered["values"], "context": contexts}}})
    s.goto("/inference.html")
    s.page.wait_for_selector("#infer-throughput-fix-context", timeout=15000)
    assert s.page.query_selector("#infer-scaling-ctx") is None
    open_pick(s, "infer-throughput-fix-context")
    offered = s.page.eval_on_selector_all(
        "#infer-throughput-fix-context [data-pick-panel] input[type=checkbox]",
        "els => els.map(e => Number(e.value))")
    assert offered == contexts, offered
    ticked = s.page.eval_on_selector_all(
        "#infer-throughput-fix-context [data-pick-panel] input:checked",
        "els => els.map(e => Number(e.value))")
    assert ticked == [4096], ticked
    assert not s.page.is_disabled("#infer-throughput-measured")
    s.assert_clean()


def prefill_measured_session(browser, base, points):
    """The Scaling panel showing Prefill vs GPUs with Measured ticked, over
    canned cloud points: prefill is a value ON the throughput cloud's
    points, so its measured track rides beside SOL there and nowhere else."""
    view = "/inference/parallel-sweep/frontier"
    s = Session(browser, base, overrides={view: _frontier_view("prefill", points)})
    s.goto("/inference.html")
    s.page.wait_for_selector("#infer-throughput-measured", timeout=15000)
    s.page.check("#infer-throughput-measured")
    s.page.click("#infer-throughput-phase-prefill")
    s.page.click("#infer-throughput-form-num_gpus")
    s.page.wait_for_selector("#infer-throughput canvas", timeout=15000)
    s.page.wait_for_selector("#infer-scaling [data-measured-rule]", timeout=5000)
    s.page.wait_for_timeout(600)
    return s


def prefill_point(n, meas, cov):
    """One cloud point at `n` GPUs: its SOL prefill rate, the measured one
    the fold may have written beside it, and the step's coverage."""
    return {**_FRONTIER_VIEW_PT, "num_gpus": n, "x": n,
            "prefill_tok_s_per_gpu": 1000.0, "prefill_tok_s_per_user": 1000.0 * n,
            "prefill_tok_s_per_gpu_measured": meas,
            "prefill_t_measured_s": None if meas is None else 0.04,
            "prefill_coverage": cov}


def prefill_tooltip(s, i, of):
    """The hover over the i-th of `of` GPU counts on the prefill line."""
    canvas = s.page.query_selector_all("#infer-throughput canvas")[0]
    # The chart sits below the fold on this page: a mouse move is in
    # viewport coordinates, so it must be on screen to land on the plot.
    canvas.scroll_into_view_if_needed()
    s.page.wait_for_timeout(200)
    box = canvas.bounding_box()
    x = box["x"] + 56 + (box["width"] - 76) * i / (of - 1)
    s.page.mouse.move(x, box["y"] + box["height"] / 2)
    assert s.wait_for(lambda: s.page.evaluate(
        "() => [...document.querySelectorAll('#infer-throughput div')].some(d => "
        "d.style && d.style.position === 'absolute' && /GPUs = /.test(d.innerText))"))
    return s.page.evaluate(
        "() => [...document.querySelectorAll('#infer-throughput div')]"
        ".filter(d => d.style && d.style.position === 'absolute' && /GPUs = /.test(d.innerText))"
        ".map(d => d.innerText).join('\\n')")


def test_inference_scaling_measured_line_breaks_where_unmeasured(browser_base):
    """The measured track never borrows the SOL value: at a GPU count with
    no measured rate the hover lists the SOL line only."""
    full = {"measured": 10, "total": 10}
    none = {"measured": 0, "total": 10}
    browser, base = browser_base
    s = prefill_measured_session(browser, base, [
        prefill_point(2, 80, full), prefill_point(4, None, none),
        prefill_point(8, 60, full)])
    at2 = prefill_tooltip(s, 0, 3)
    assert "· measured" in at2, at2
    at4 = prefill_tooltip(s, 1, 3)
    assert "GPUs = 4" in at4, at4
    assert "· measured" not in at4, at4
    s.assert_clean()


def test_inference_scaling_dropdown_roundtrip_needs_no_request(browser_base):
    """Switching KV storage's nGPU away and back is two slices of the one
    model-level answer already on screen; neither direction asks anything."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html#selection=theoretical_only")
    assert s.wait_for(lambda: s.count("/inference/estimate-parallel-sweep") >= 1), "Scaling sweep never fired"
    s.page.wait_for_selector("#infer-scaling-ngpu", timeout=15000)
    s.page.select_option("#infer-scaling-ngpu", "16")
    before = s.count("/inference/estimate-parallel-sweep")
    s.page.select_option("#infer-scaling-ngpu", "8")
    s.page.wait_for_timeout(800)
    assert s.count("/inference/estimate-parallel-sweep") == before
    assert s.count("/inference/estimate-sweep") == 0
    s.assert_clean()


def test_inference_scaling_measured_toggle_asks_only_the_measured_answer(browser_base):
    """A sweep's SOL answer is drawn first (`sol_only`); ticking Measured asks
    the parallel sweep's measured answer once — the same body without
    `sol_only`, for the context on screen alone: its SOL answer prices every
    context, a measured one is read live — and re-posts no SOL body (the tab
    holds it). KV storage is a capacity fact inside that SOL answer, so it is
    never asked for a measured answer at all.
    Unticking asks nothing."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html")
    assert s.wait_for(lambda: s.count("/inference/estimate-parallel-sweep") >= 1), "Scaling sweep never fired"
    s.page.wait_for_selector("#infer-throughput-measured", timeout=15000)
    s.page.wait_for_timeout(800)
    par = "/inference/estimate-parallel-sweep"
    bodies = lambda p: [r["body"] for r in s.requests.get(p, [])]
    assert bodies(par) and all(b.get("sol_only") is True for b in bodies(par))
    before = {par: s.count(par)}
    s.page.check("#infer-throughput-measured")
    s.page.wait_for_timeout(1000)
    fresh = bodies(par)[before[par]:]
    assert len(fresh) == 1 and "sol_only" not in fresh[0], fresh
    sol = bodies(par)[before[par] - 1]
    # The context the measured answer is read at is the one the Throughput
    # section holds — one of the contexts the SOL answer priced, and exactly
    # one (several held would mix measurements of different lengths).
    assert len(fresh[0]["contexts"]) == 1, fresh[0]["contexts"]
    ctx = fresh[0]["contexts"][0]
    assert ctx in sol["contexts"]
    assert {**fresh[0], "sol_only": True} == {**sol, "contexts": [ctx]}
    assert s.count("/inference/estimate-sweep") == 0, "KV storage asked for a measured answer"
    after = {par: s.count(par)}
    s.page.uncheck("#infer-throughput-measured")
    s.page.wait_for_timeout(1000)
    assert {par: s.count(par)} == after, "unticking asked again"
    s.assert_clean()


def test_inference_scaling_kv_storage_slices_one_model_post(browser_base):
    """KV storage has no own POST; its GPU / parallel / nGPU controls slice
    the model-level parallel answer already on screen."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html")
    s.page.wait_for_selector("#infer-scaling-kv", timeout=15000)
    s.page.wait_for_selector("#infer-frac", timeout=15000)
    assert s.page.eval_on_selector_all(
        "#infer-frac option", "els => els.map(e => e.value)") == [
        "0.95", "0.9", "0.85", "0.8", "0.7", "0.6", "0.5"]
    assert s.page.query_selector("#infer-scaling-frac") is None
    assert s.page.query_selector("#infer-scaling-kv-gpu") is None
    assert s.page.query_selector("#infer-scaling-kv-ngpu") is None
    assert s.page.query_selector("#infer-scaling-kv-par") is None
    assert s.wait_for(lambda: s.count("/inference/estimate-parallel-sweep") >= 1)
    assert s.count("/inference/estimate-sweep") == 0
    for r in s.requests["/inference/estimate-parallel-sweep"]:
        body = r.get("body") or {}
        if isinstance(body, dict):
            assert "batch_grid" not in body, body
            assert "parallel_preset" not in body, body
    s.assert_clean()


def test_inference_scaling_fires_for_model_with_trailing_space(browser_base):
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html")
    assert s.wait_for(lambda: s.count("/inference/estimate-parallel-sweep") >= 1)
    s.page.fill("#infer-model", "deepseek-ai/DeepSeek-V3.2 ")
    assert s.wait_for(lambda: any(
        (r["body"] or {}).get("model_id") == "deepseek-ai/DeepSeek-V3.2"
        for r in s.requests["/inference/estimate-parallel-sweep"])), "Scaling stayed gated on the untrimmed id"
    s.assert_clean()


def test_gallery_superseded_request_is_not_a_failure(browser_base):
    """A card dropped while its frontier is still computing: the ask is
    abandoned, which is not a failure to report — and the card waiting
    behind it (the asks go out one at a time) goes next rather than
    waiting on an answer nobody wants."""
    browser, base = browser_base
    s = Session(browser, base)
    s.hold = {"/gallery/frontier"}
    s.goto("/gallery.html")
    assert s.wait_for(lambda: s.count("/gallery/frontier") >= 1)
    held = s.page.inner_text("#g-gpu summary")
    open_pick(s, "g-gpu")
    rows = s.page.eval_on_selector_all(
        "#g-gpu input[type=checkbox]", "els => els.map(e => e.value)")
    landing = next(v for v in rows if v in held)
    other = next(v for v in rows if v not in held)
    # Holding a second card does not ask for it yet: the first card's ask
    # is still out, and a cold card is a full-corpus sweep.
    s.page.check(f"#g-gpu input[value='{other}']")
    s.page.wait_for_timeout(500)
    assert s.count("/gallery/frontier") == 1, s.requests["/gallery/frontier"]
    # Dropping the card that is computing supersedes its ask, and the one
    # behind it goes out at once.
    s.page.uncheck(f"#g-gpu input[value='{landing}']")
    s.page.keyboard.press("Escape")
    assert s.wait_for(lambda: s.count("/gallery/frontier") >= 2), \
        s.requests["/gallery/frontier"]
    assert s.requests["/gallery/frontier"][-1]["query"]["gpu_sku"] == other
    status = s.page.inner_text("#g-status")
    assert "Failed" not in status, status
    s.hold = set()
    for route in s.held.pop("/gallery/frontier"):
        try:
            s.fulfill(route, "/gallery/frontier")
        except Exception:  # the superseded request was aborted by the page
            pass
    assert s.wait_for(lambda: "models" in s.page.inner_text("#g-status"))
    assert "Per-request KV cache" in s.page.inner_text("main")
    # The KV leaderboard switches between the cache-only presets.
    assert "bg-gray-900" in s.page.get_attribute("#g-kv-prec-as_shipped", "class")
    s.page.click("#g-kv-prec-kv_fp8")
    assert "bg-gray-900" in s.page.get_attribute("#g-kv-prec-kv_fp8", "class")
    s.assert_clean()


def test_a_gallery_link_from_before_the_inspector_took_root_lands_on_the_gallery(browser_base):
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/#gpu=H100-SXM&ctx=4096")
    s.page.wait_for_selector("#g-status", timeout=15000)
    assert s.page.evaluate("location.pathname") == "/gallery.html"
    assert "gpu=H100-SXM" in s.page.evaluate("location.hash")


def test_gallery_draws_several_cards_in_one_set_of_axes(browser_base):
    """Holding a second card asks for that card alone — the first card's
    curves stay on the chart, they are not re-asked — and every drawn curve
    says which card priced it."""
    browser, base = browser_base
    s = Session(browser, base, overrides={
        # The route prices one card a call; the stub answers as it does.
        "/gallery/frontier": _frontier_for(_FRONTIER),
    })
    s.goto("/gallery.html")
    assert s.wait_for(lambda: s.count("/gallery/frontier") >= 1)

    def asked() -> list:
        return [r["query"].get("gpu_sku") for r in s.requests["/gallery/frontier"]]

    assert s.wait_for(lambda: asked() == ["H100-SXM"]), asked()
    s.page.wait_for_selector("#g-coverage .g-cov-row", timeout=15000)
    open_pick(s, "g-gpu")
    s.page.check("#g-gpu input[value='B200']")
    s.page.keyboard.press("Escape")
    # One more ask, for the card that joined — and only for it.
    assert s.wait_for(lambda: asked() == ["H100-SXM", "B200"]), asked()
    s.page.wait_for_timeout(500)
    assert asked() == ["H100-SXM", "B200"], asked()
    # One curve per (model, card), each naming its card.
    rows = "#g-coverage .g-cov-row[data-model='deepseek-ai/DeepSeek-V3']"
    assert s.wait_for(lambda: s.page.locator(rows).count() == 2)
    assert sorted(s.page.eval_on_selector_all(
        rows, "els => els.map(e => e.dataset.gpu)")) == ["B200", "H100-SXM"]
    assert "H100-SXM" in s.page.inner_text("#g-status")
    assert "B200" in s.page.inner_text("#g-status")
    s.assert_clean()


def test_a_gallery_link_holds_its_cards_in_the_pickers_order(browser_base):
    """A link names its cards in whatever order it likes; the page holds
    them in the one order it deals line forms in (`axes.gpus`), so the
    reader's first touch of the picker does not swap two curves' dashes
    under a chart they are already reading."""
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/gallery/frontier": _frontier_for(_FRONTIER),
    })
    def forms() -> str:
        """The chart's own sentence about which form each card got —
        what a reader would see move if the order moved."""
        text = s.page.inner_text("main")
        said = re.search(r"Each card is one line form \(([^)]*)\)", text)
        return said.group(1) if said else ""

    # Named B200 first; the axes list H100-SXM first.
    s.goto("/gallery.html#gpu=B200,H100-SXM")
    assert s.wait_for(lambda: forms() != "")
    named_backwards = forms()
    # The cards are named in the axes' order, whatever the link's was.
    assert named_backwards.index("H100-SXM") < named_backwards.index("B200"), \
        named_backwards
    # The asks go out one at a time, the card on screen first: every held
    # card at once would leave all but one waiting out its own quiet
    # window behind the compute pool.
    def asked() -> list:
        return [r["query"].get("gpu_sku") for r in s.requests["/gallery/frontier"]]
    # Serial, so the second only goes out once the first has landed.
    assert s.wait_for(lambda: len(asked()) == 2), asked()
    assert asked() == ["H100-SXM", "B200"], asked()

    # The other order is the same chart: a form belongs to its card, not
    # to where the link happened to mention it.
    s.goto("/gallery.html#gpu=H100-SXM,B200")
    assert s.wait_for(lambda: forms() != "")
    assert forms() == named_backwards, (forms(), named_backwards)
    s.assert_clean()


def _decode_frontier_plot(browser_base):
    """The Gallery's decode frontier, drawn and scrolled into view, with a
    function from a point's VALUES to its pixel on screen. Two tests read
    the same plot: one for the gesture that opens a point, one for the
    gesture that only holds its curve."""
    browser, base = browser_base
    s = Session(browser, base)
    # Tall enough for the whole plot to sit below the nav once centred.
    s.page.set_viewport_size({"width": 1400, "height": 1000})
    s.goto("/gallery.html")
    s.page.wait_for_selector("#g-coverage .g-cov-row", timeout=20000)
    # The chart draws itself once it is near the viewport, so the card has
    # to come into view before its canvas exists to be clicked.
    s.page.locator("#g-coverage").scroll_into_view_if_needed()
    plot = s.page.locator("xpath=//*[@id='g-coverage']/ancestor::*"
                          "[contains(@class,'card')][1]//*[@data-plot-inset]").first
    plot.wait_for(timeout=15000)
    plot.evaluate("el => el.scrollIntoView({ block: 'center' })")
    s.page.wait_for_timeout(400)
    canvas = plot.locator("canvas").first
    box = canvas.bounding_box()
    left, right, top, bottom = [
        float(v) for v in plot.get_attribute("data-plot-inset").split(",")]
    plot_w = box["width"] - left - right
    plot_h = box["height"] - top - bottom

    # The fixture's points are on axes that run from zero to 1.05× the
    # largest value drawn.
    def at(xv: float, yv: float) -> tuple[float, float]:
        return (box["x"] + left + plot_w * (xv / (300.0 * 1.05)),
                box["y"] + top + plot_h * (1 - yv / (4000.0 * 1.05)))

    return s, at


def test_gallery_point_opens_that_deployment_in_inference(browser_base):
    """Clicking a point on the decode frontier opens the Inference page on
    THAT deployment, priced the way the clicked LINE is priced: the card
    the curve was on, the context tab, the point's own batch, its layout,
    the Gallery's floors and output length, and the roofline-only mode for
    a point read off the solid line. What is asserted is the estimate the
    plan then asks for — the link is the means, the request is the thing
    that has to be the point.

    ECharts draws to a canvas, so a point is not an element to click: the
    spot is arithmetic over the chart's box and the inset the chart itself
    publishes (`data-plot-inset`), with the fixture's own point values and
    the axes' documented span (linear from zero to 1.05× the maximum).
    The click lands a few pixels OFF the point, not dead centre on it:
    aiming at a five-pixel symbol is not something a reader can do, so
    what opens is the point the click was nearest. Landing further out,
    on the bare line between two points, is a different gesture —
    `test_gallery_a_click_on_the_line_only_holds_the_curve`.
    """
    s, at = _decode_frontier_plot(browser_base)
    at_x, at_y = at(50.0, 4000.0)
    far_x, far_y = at(300.0, 300.0)
    # Six pixels off the point, towards the next one.
    span = ((far_x - at_x) ** 2 + (far_y - at_y) ** 2) ** 0.5
    s.page.mouse.click(at_x + (far_x - at_x) / span * 6,
                       at_y + (far_y - at_y) / span * 6)
    assert s.wait_for(lambda: "inference.html" in s.page.url), \
        "a click on the point opened nothing"

    # The estimate the plan asks for IS the point that was clicked.
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    body = s.requests["/inference/estimate"][-1]["body"]
    assert body["model_id"] == "deepseek-ai/DeepSeek-V3", body
    assert body["gpu_sku"] == "H100-SXM", body
    assert body["avg_input_tokens"] == 1024, body
    assert body["avg_output_tokens"] == 256, body
    assert body["decode_batch_size"] == 64, body
    # Its layout, every axis of it — read off the entry's layout table,
    # never parsed back out of the label.
    assert body["parallel"]["ep_moe"] == 8, body["parallel"]
    assert body["parallel"]["dp_attention"] == 8, body["parallel"]
    assert body["parallel"]["tp_attention"] == 1, body["parallel"]
    assert body["parallel"]["cp"] == 1, body["parallel"]
    # The solid line is the roofline, so the plan prices the roofline: in
    # the measured mode the number would not be the one just looked at.
    assert body["selection_mode"] == "theoretical_only", body
    assert float(body["comm_latency_us"]) == COMM_LATENCY_US_DEFAULT, body
    assert float(body["launch_floor_us"]) == LAUNCH_FLOOR_US_DEFAULT, body
    assert s.wait_for(
        lambda: s.page.input_value("#infer-model") == "deepseek-ai/DeepSeek-V3")
    s.assert_clean()


def test_gallery_a_click_on_the_line_only_holds_the_curve(browser_base):
    """A click out on the bare line between two points is about the CURVE,
    not about a point: it holds the curve in front (the others fade) and
    opens nothing. Opening a plan is an act on one deployment, so it asks
    to be aimed at the point itself; a reader following a line across the
    plot must not be navigated away from the page they are reading."""
    s, at = _decode_frontier_plot(browser_base)
    at_x, at_y = at(50.0, 4000.0)
    far_x, far_y = at(300.0, 300.0)
    # A fifth of the way along the segment: on the line, far from either
    # end of it.
    s.page.mouse.click(at_x + (far_x - at_x) * 0.2, at_y + (far_y - at_y) * 0.2)
    s.page.wait_for_timeout(600)
    assert "gallery.html" in s.page.url, s.page.url
    assert s.count("/inference/estimate") == 0, s.page.url
    s.assert_clean()


def test_gallery_says_which_points_have_no_plan_to_open(browser_base):
    """A point this link cannot state cannot be opened as a plan, and the
    page says so — opening some OTHER deployment under that point's name
    is the failure this refusal exists to avoid. Two ways to be
    unstatable: a layout the entry never described, and a layout whose
    deployment has an axis the link has no key for."""
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/gallery/frontier": _frontier_for({
            **_FRONTIER,
            "models": [{**_FRONTIER["models"][0],
                        # Named, but not described.
                        "layouts": [{"layout": "TP8", "points": 1},
                                    {"layout": "EP8·DP8", "points": 1}]},
                       _FRONTIER["models"][1]],
        }),
    })
    s.goto("/gallery.html")
    assert s.wait_for(lambda: s.page.query_selector("#g-no-plan") is not None)
    note = s.page.inner_text("#g-no-plan")
    assert "TP8" in note and "EP8·DP8" in note, note
    s.assert_clean()


def test_gallery_refuses_a_layout_the_link_cannot_state(browser_base):
    """`ParallelConfig` has axes the Inference page's hash has no key for
    (`dcp`, `sequence_parallel`, `world_degrees` — its own docstring says
    new kinds of splitting arrive without new fields). The frontier does
    not produce them today; the day it does, the link must refuse rather
    than drop them and open a deployment that is not the point."""
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/gallery/frontier": _frontier_for({
            **_FRONTIER,
            "models": [{**_FRONTIER["models"][0], "layouts": [
                # Fully described, and with a decode context-parallel
                # split the link has no key for.
                {**_FRONTIER_LAYOUTS[0],
                 "parallel": {**_FRONTIER_LAYOUTS[0]["parallel"], "dcp": 2}},
                _FRONTIER_LAYOUTS[1],
            ]}, _FRONTIER["models"][1]],
        }),
    })
    s.goto("/gallery.html")
    assert s.wait_for(lambda: s.page.query_selector("#g-no-plan") is not None)
    note = s.page.inner_text("#g-no-plan")
    assert "TP8" in note, note
    # The other layout says nothing the link cannot carry, so it is not
    # refused with it.
    assert "EP8·DP8" not in note, note
    s.assert_clean()


def test_gallery_refuses_a_frontier_for_another_card(browser_base):
    """A card's curves under another card's name is the one failure this
    page cannot be looked at to find, so the answer's own `config.gpu_sku`
    is checked against the card asked for and a mismatch is an error, not
    a curve."""
    browser, base = browser_base
    s = Session(browser, base, overrides={
        # Always answers B200, whatever it was asked.
        "/gallery/frontier": {**_FRONTIER,
                              "config": {**_FRONTIER["config"], "gpu_sku": "B200"}},
    })
    s.goto("/gallery.html")
    assert s.wait_for(lambda: "Failed" in s.page.inner_text("#g-status"))
    assert s.wait_for(lambda: "asked H100-SXM, the frontier answered B200"
                      in s.page.inner_text("main")), s.page.inner_text("main")[:400]
    # And nothing of the wrong card is drawn.
    assert s.page.locator("#g-coverage .g-cov-row").count() == 0
    s.assert_clean()


def test_gallery_opens_on_the_declared_vendors(browser_base):
    """The vendor hold starts at the backend's declaration, so a model
    from another vendor is in the list but not in the charts until the
    reader holds its vendor."""
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/gallery/models": {
            **_GALLERY,
            "models": [
                *_GALLERY["models"],
                {**_GALLERY_MODEL, "model_id": "someone-else/Big-1T",
                 "family": "someone-else", "arch_identity": "zzzz"},
            ],
        },
    })
    s.goto("/gallery.html")
    assert s.wait_for(lambda: "models offered" in s.page.inner_text("#g-f-count"))
    # Three models on record; the vendor hold leaves two.
    assert s.page.inner_text("#g-f-count").startswith("2 / 3"), \
        s.page.inner_text("#g-f-count")
    assert s.page.locator(
        ".g-pick-chip input[value='someone-else/Big-1T']").count() == 0
    # Holding its vendor brings it in — the corpus is one tick away, not gone.
    open_pick(s, "g-f-vendor")
    s.page.check("#g-f-vendor input[value='someone-else']")
    s.page.keyboard.press("Escape")
    assert s.wait_for(lambda: s.page.locator(
        ".g-pick-chip input[value='someone-else/Big-1T']").count() == 1)
    s.assert_clean()


def test_gallery_checks_one_checkpoint_per_architecture(browser_base):
    """Checkpoints that share an architecture at one set of sizes draw the
    same curve, so the default selection checks the newest of them once —
    the others stay in the list, one click away."""
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/gallery/models": {
            **_GALLERY,
            "models": [
                {**_GALLERY_MODEL, "model_id": "deepseek-ai/DeepSeek-V3",
                 "arch_identity": "aaaa", "release_date": "2024-12-26"},
                {**_GALLERY_MODEL, "model_id": "deepseek-ai/DeepSeek-R1",
                 "arch_identity": "aaaa", "release_date": "2025-01-20"},
                {**_GALLERY_MODEL, "model_id": "deepseek-ai/DeepSeek-V3.2",
                 "arch_identity": "bbbb", "release_date": "2025-09-29"},
            ],
        },
    })
    s.goto("/gallery.html")
    assert s.wait_for(lambda: "in the charts" in s.page.inner_text("#g-pick-count"))
    # Three checkpoints, two architectures, two lines.
    assert s.page.inner_text("#g-pick-count").startswith("2 / 3"), \
        s.page.inner_text("#g-pick-count")
    # The newest of the two stands for the architecture.
    checked = s.page.eval_on_selector_all(
        ".g-pick-chip input:checked", "els => els.map(e => e.value)")
    assert sorted(checked) == [
        "deepseek-ai/DeepSeek-R1", "deepseek-ai/DeepSeek-V3.2"], checked
    # Unfolding is one click: the chip of the one not checked is still there.
    assert s.page.locator(
        ".g-pick-chip input[value='deepseek-ai/DeepSeek-V3']").count() == 1
    s.assert_clean()


def test_gallery_gpu_picker_lists_the_gallery_series_only(browser_base):
    """The picker offers `axes.json`'s GPUs, not the whole spec table: the
    frontier route refuses another SKU."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/gallery.html")
    s.page.wait_for_selector("#g-gpu summary", timeout=15000)
    open_pick(s, "g-gpu")
    def skus():
        return s.page.eval_on_selector_all(
            "#g-gpu input[type=checkbox]", "els => els.map(e => e.value)")
    # In the axes' order, which is the order the line forms are dealt in.
    assert s.wait_for(lambda: skus() == ["H100-SXM", "B200"]), skus()
    # One card has to stay held: a frontier is priced on a card, so the one
    # held card cannot be unticked and nothing offers to clear the control.
    assert s.page.locator("#g-gpu input[value='H100-SXM']").is_disabled()
    assert s.page.locator("#g-gpu [data-pick-clear]").count() == 0
    s.assert_clean()


def test_inference_floors_seed_from_defaults_and_a_link_sets_its_own(browser_base):
    """The two time floors start at the server's defaults and reach the
    estimate; a link that states its own sends those."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200")
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    body = s.requests["/inference/estimate"][-1]["body"]
    assert body["comm_latency_us"] == COMM_LATENCY_US_DEFAULT
    assert body["launch_floor_us"] == LAUNCH_FLOOR_US_DEFAULT
    s.assert_clean()
    s = Session(browser, base)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&comm_lat=5&launch_floor=0.5")
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    body = s.requests["/inference/estimate"][-1]["body"]
    assert (body["comm_latency_us"], body["launch_floor_us"]) == (5, 0.5)
    s.assert_clean()


def test_gallery_frontier_is_asked_under_the_floors_and_an_edit_reasks(browser_base):
    """The frontier is asked under the defaults' floors; an edit applies on
    Enter and asks again under the new one."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/gallery.html")
    assert s.wait_for(lambda: s.count("/gallery/frontier") >= 1)
    q = s.requests["/gallery/frontier"][-1]["query"]
    assert (float(q["comm_latency_us"]), float(q["launch_floor_us"])) == (
        COMM_LATENCY_US_DEFAULT, LAUNCH_FLOOR_US_DEFAULT)
    before = s.count("/gallery/frontier")
    s.page.fill("#g-comm-latency", "5")
    s.page.press("#g-comm-latency", "Enter")
    assert s.wait_for(lambda: s.count("/gallery/frontier") > before)
    assert float(s.requests["/gallery/frontier"][-1]["query"]["comm_latency_us"]) == 5
    s.assert_clean()


def test_gallery_speculative_switch_reasks_the_frontier_under_its_draft(browser_base):
    """The speculative switch asks the frontier again with the draft length
    and acceptance, the target's verify alone by default — every model
    drawn; "Draft + target" asks with the draft, and a model with no MTP
    draft is then named under the chart, not drawn; another K asks again;
    switched off, none is sent. A layout whose speculative step failed is
    named with why."""
    browser, base = browser_base
    no_draft = {**_FRONTIER, "models": [
        {**_FRONTIER["models"][0], "draft_errors": [
            {"layout": "TP8", "draft_tokens": 1, "error": "verify refused"}]},
        {**_FRONTIER["models"][1], "draft_unavailable": "no MTP stack"}]}
    s = Session(browser, base, overrides={"/gallery/frontier": _frontier_for(no_draft)})
    s.goto("/gallery.html")
    assert s.wait_for(lambda: s.count("/gallery/frontier") >= 1)
    s.page.wait_for_selector("#g-dec-tab-1024", timeout=15000)
    assert s.page.query_selector("#g-spec-k") is None
    before = s.count("/gallery/frontier")
    s.page.check("#g-spec-on")
    assert s.wait_for(lambda: s.count("/gallery/frontier") > before)
    q = s.requests["/gallery/frontier"][-1]["query"]
    assert int(q["draft_tokens"]) == SPEC_DRAFT_TOKENS[0]
    assert float(q["acceptance_rate"]) == SPEC_ACCEPTANCE_DEFAULT
    assert "speculative_draft" not in q
    s.page.wait_for_selector("#g-front-draft-errors", timeout=15000)
    assert s.page.query_selector("#g-front-no-draft") is None
    before = s.count("/gallery/frontier")
    s.page.select_option("#g-spec-count", "draft")
    assert s.wait_for(lambda: s.count("/gallery/frontier") > before)
    assert s.requests["/gallery/frontier"][-1]["query"][
        "speculative_draft"] == "recursive"
    s.page.wait_for_selector("#g-front-no-draft", timeout=15000)
    assert "DeepSeek-V3.2" in s.page.inner_text("#g-front-no-draft")
    errors = s.page.inner_text("#g-front-draft-errors")
    assert "TP8" in errors and "verify refused" in errors
    assert "RDMA hop latency" in s.page.inner_text("#g-front-footnote")
    before = s.count("/gallery/frontier")
    s.page.select_option("#g-spec-k", str(SPEC_DRAFT_TOKENS[-1]))
    assert s.wait_for(lambda: s.count("/gallery/frontier") > before)
    assert int(s.requests["/gallery/frontier"][-1]["query"]["draft_tokens"]) == (
        SPEC_DRAFT_TOKENS[-1])
    before = s.count("/gallery/frontier")
    s.page.select_option("#g-spec-alpha", str(SPEC_ACCEPTANCE_RATES[0]))
    assert s.wait_for(lambda: s.count("/gallery/frontier") > before)
    assert float(s.requests["/gallery/frontier"][-1]["query"]["acceptance_rate"]) == (
        SPEC_ACCEPTANCE_RATES[0])
    before = s.count("/gallery/frontier")
    s.page.uncheck("#g-spec-on")
    assert s.wait_for(lambda: s.count("/gallery/frontier") > before)
    # The plain view again: no draft in its identity (what the page holds and
    # wants first ride along and are not part of it).
    assert set(s.requests["/gallery/frontier"][-1]["query"]) - {
        "priority", "have_tag", "have"} == {
        "gpu_sku", "comm_latency_us", "launch_floor_us"}
    # Once the plain frontier is in, every model draws again.
    assert s.wait_for(lambda: s.page.query_selector("#g-front-no-draft") is None)
    assert s.page.query_selector("#g-front-draft-errors") is None
    s.assert_clean()


def test_inspector_nav_restores_the_last_visit_without_reanalysis(browser_base):
    """The Inspector nav returns to its model and inner view. Its expensive
    result remains in memory across a top-level client-side route change.

    The analysis is answered with a real `/analyze` payload, not the
    module's refusal stub: a result is the thing being kept, so a visit
    that never got one cannot show that it was kept — the tabs are part of
    the result (they are inside `#results`), and a failed analysis is
    legitimately re-asked on the way back, there being nothing to restore.
    """
    model = "deepseek-ai/DeepSeek-V4.1-Flash"
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/analyze": _fixture("analyze_deepseek_v41_arch.json"),
        "/supported-models": {"model_ids": [model]},
    })
    s.goto(f"/inspector.html#model={quote(model, safe='')}")
    assert s.wait_for(lambda: s.count("/analyze") >= 1)
    assert s.requests["/analyze"][0]["body"]["model_id"] == model
    s.page.wait_for_selector("#tab-diagram", timeout=20000)
    s.page.click("#tab-diagram")
    assert "tab-active" in (s.page.get_attribute("#tab-diagram", "class") or "")
    s.page.click("a[data-tab='fusion']")
    s.page.wait_for_selector("main", timeout=10000)
    s.page.click("a[data-tab='inspector']")
    s.page.wait_for_selector("#model-id", timeout=10000)
    s.page.wait_for_timeout(1000)
    assert s.count("/analyze") == 1, [r["body"] for r in s.requests["/analyze"]]
    hash_now = s.page.evaluate("window.location.hash")
    assert f"model={quote(model, safe='')}" in hash_now
    assert "view=diagram" in hash_now
    assert "tab-active" in (s.page.get_attribute("#tab-diagram", "class") or "")
    s.assert_clean()


_PRIVATE_ENGINE_FAILURE = {
    "success": False, "served_from": "user_generation", "record_status": "generated",
    "error_kind": "blocked_by_engine", "message": "cannot close the gather",
    "engine_gap": {"capability": "gather extent", "node": "layers.0.lm_head"},
}


@pytest.mark.parametrize("analyze, generates", [
    # the caller's own spec hit an engine gap: shown, never regenerated
    (_PRIVATE_ENGINE_FAILURE, False),
    # the caller's own spec failed on a spec refusal: shown, never regenerated
    ({**_PRIVATE_ENGINE_FAILURE, "error_kind": "spec_invalid",
      "errors": ["Fix `dims`: declare d_model."]}, False),
    # no spec at all: the one case the page generates one by itself
    ({"success": False, "no_spec": True, "message": "No spec matches 'acme/Foo'."}, True),
])
def test_inspector_generates_only_when_the_model_has_no_spec(browser_base, analyze, generates):
    """An engine regression must not turn every open of a private record
    into a paid spec-generation run."""
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/analyze": analyze,
        "/spec-status": {"state": "idle"},
        "/generate-spec": {"status": "started", "success": True},
        "/stop-spec": {"success": True},
    })
    s.goto("/inspector.html#model=acme%2FFoo")
    assert s.wait_for(lambda: s.count("/analyze") >= 1)
    s.page.wait_for_timeout(1500)
    assert (s.count("/generate-spec") > 0) is generates, s.requests
    if not generates:
        banner = ("[data-engine-blocked-banner]" if analyze["error_kind"] == "blocked_by_engine"
                  else "[data-record-failed]")
        assert s.page.locator(banner).count() == 1
    s.assert_clean()


def test_kernel_bench_label_on_nav_page_and_fusion_link(browser_base):
    """The product name is Kernel Bench: top-nav tab, page heading, and the
    Fusion deep-link into envelope timings. The /kernel-corpus.html URL stays."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/kernel-corpus.html")
    s.page.wait_for_selector("#f-source", timeout=15000)
    tab = s.page.locator("nav a[data-tab='corpus']").first
    assert tab.inner_text().strip() == "Kernel Bench"
    assert s.page.locator("h1").inner_text().strip() == "Kernel Bench"
    s.goto("/fusion.html")
    s.page.wait_for_selector("#fusion-plan-detail", timeout=15000)
    link = s.page.get_by_role("link", name="Kernel Bench ↗")
    assert s.wait_for(lambda: link.count() > 0)
    assert s.page.get_by_text("在 Corpus 查看测速").count() == 0
    link.first.click()
    s.page.wait_for_selector("#f-source", timeout=15000)
    assert "/kernel-corpus.html" in s.page.url
    h = parse_qs(urlparse(s.page.url).fragment)
    assert h.get("view") == ["envelope"]
    assert s.page.locator("h1").inner_text().strip() == "Kernel Bench"
    s.assert_clean()


def test_fusion_provider_link_carries_kernel_context(browser_base):
    """Clicking a provider's kernel_impl lands on Kernel Bench with the row's
    own filters filled: signature + framework + kernel ride in the hash."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/fusion.html")
    s.page.wait_for_selector("#fusion-plan-detail", timeout=15000)
    link = s.page.get_by_role("link", name="torch_nccl_allreduce_rmsnorm")
    assert s.wait_for(lambda: link.count() > 0)
    link.first.click()
    s.page.wait_for_selector("#f-source", timeout=15000)
    h = parse_qs(urlparse(s.page.url).fragment)
    assert h.get("view") == ["envelope"]
    assert h.get("signature") == ["allreduce_fused_rmsnorm"]
    assert h.get("framework") == ["torch"]
    assert h.get("kernel") == ["torch_nccl_allreduce_rmsnorm"]
    assert s.page.locator("#f-framework").input_value() == "torch"
    assert s.page.locator("#f-kernel-clear").inner_text().startswith("torch_nccl_allreduce_rmsnorm")
    s.assert_clean()


def test_kernel_bench_dropdowns_follow_active_filters(browser_base):
    """Each filter dropdown lists the values that actually occur under the
    other active filters, not the whole corpus."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/kernel-corpus.html#view=envelope&signature=rmsnorm")
    s.page.wait_for_selector("#f-source", timeout=15000)
    # the options are the server's answer (its facets), so they arrive with it
    assert s.wait_for(lambda: s.page.locator("#f-model option").count() > 1)
    models = s.page.locator("#f-model option").all_inner_texts()
    assert models == ["All models", "deepseek-ai/DeepSeek-V3"]
    gpus = s.page.locator("#f-gpu option").all_inner_texts()
    assert gpus == ["All GPUs", "B200"]
    s.goto("/kernel-corpus.html#view=envelope")
    s.page.wait_for_selector("#f-signature", timeout=15000)
    assert s.wait_for(lambda: s.page.locator("#f-signature option").count() > 2)
    ops = s.page.locator("#f-signature option").all_inner_texts()
    assert ops[0] == "All ops"
    assert set(ops[1:]) == {"rmsnorm", "gqa_attention"}
    s.assert_clean()


def test_kernel_bench_providers_catalog_and_coverage(browser_base):
    """Providers tab is the live catalog joined to measured rows.

    flashinfer_rmsnorm is in the canned corpus (4 cells); ragged prefill is
    declared and unmeasured; torch_cublas_linear is still on a hand-written
    gate; cutlass_mla is source-build. Clicking a kernel lands on envelope
    with signature/framework/kernel filters. The cover hash is restored."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/kernel-corpus.html#view=providers")
    s.page.wait_for_selector("#providers-section", timeout=15000)
    assert s.wait_for(lambda: s.count("/api/bench/providers") >= 1)
    assert s.page.locator("#tab-providers").inner_text().strip() == "Providers"
    rms = s.page.locator("#kernel-flashinfer-flashinfer_rmsnorm")
    assert s.wait_for(lambda: rms.count() > 0)
    assert s.wait_for(lambda: "4 rows" in rms.inner_text())   # coverage arrives with its own answer
    ragged = s.page.locator("#kernel-flashinfer-flashinfer_ragged_prefill")
    assert "unmeasured" in ragged.inner_text()
    torch_row = s.page.locator("#kernel-torch-torch_cublas_linear")
    assert "undeclared" in torch_row.inner_text()
    cutlass = s.page.locator("#kernel-cutlass_mla-cutlass_mla_decode")
    assert "100" in cutlass.inner_text()
    assert s.page.get_by_text("source-build").count() > 0
    v2 = s.page.locator("#kernel-fa2-flash_attention_v2")
    kv = s.page.locator("#kernel-fa2-flash_attention_v2_kvcache")
    assert "unmeasured" in v2.inner_text()
    assert "measured" in kv.inner_text()
    assert "1 rows" in kv.inner_text()
    s.page.select_option("#f-cover", "unmeasured")
    assert s.wait_for(lambda: s.page.locator("#kernel-flashinfer-flashinfer_rmsnorm").count() == 0)
    assert s.page.locator("#kernel-flashinfer-flashinfer_ragged_prefill").count() == 1
    h = parse_qs(urlparse(s.page.url).fragment)
    assert h.get("view") == ["providers"] and h.get("cover") == ["unmeasured"], h
    s.page.select_option("#f-cover", label="All coverage")
    assert s.wait_for(lambda: s.page.locator("#kernel-flashinfer-flashinfer_rmsnorm").count() == 1)
    s.page.locator("#kernel-flashinfer-flashinfer_rmsnorm button").click()
    s.page.wait_for_selector("#table-section", timeout=15000)
    h = parse_qs(urlparse(s.page.url).fragment)
    assert h.get("view") == ["envelope"]
    assert h.get("signature") == ["rmsnorm"]
    assert h.get("framework") == ["flashinfer"]
    assert h.get("kernel") == ["flashinfer_rmsnorm"]
    assert s.page.locator("#f-kernel-clear").inner_text().strip().startswith("flashinfer_rmsnorm")
    s.assert_clean()


def test_kernel_bench_providers_hash_restores_cover(browser_base):
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/kernel-corpus.html#view=providers&cover=undeclared")
    s.page.wait_for_selector("#f-cover", timeout=15000)
    assert s.wait_for(lambda: s.page.input_value("#f-cover") == "undeclared")
    # The select hydrates from the hash before the catalog/coverage joins
    # finish; both assertions are about that join, not about the local hash.
    assert s.wait_for(
        lambda: s.page.locator("#kernel-torch-torch_cublas_linear").count() == 1)
    assert s.wait_for(
        lambda: s.page.locator("#kernel-flashinfer-flashinfer_rmsnorm").count() == 0)
    s.assert_clean()


def test_corpus_hash_keeps_workload_filters(browser_base):
    """A workload restored from the hash stays chosen; a new batch starts at
    its smallest context; a model + phase without a batch starts at the
    smallest batch."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/kernel-corpus.html#view=workload&model=deepseek-ai%2FDeepSeek-V3&phase=prefill&batch=16&context=4096")
    s.page.wait_for_selector("#f-batch", timeout=15000)
    assert s.wait_for(lambda: s.page.input_value("#f-batch") == "16")
    assert s.page.input_value("#f-context") == "4096"
    assert s.wait_for(lambda: "op shapes measured at this workload" in s.page.inner_text("#count"))
    asked = [r["query"] for r in s.requests["/api/bench/browse"] if r["query"].get("view") == "workload"]
    assert asked[-1].get("batch") == "16" and asked[-1].get("context") == "4096"
    s.page.select_option("#f-batch", "1")
    assert s.wait_for(lambda: s.page.input_value("#f-context") == "1024")
    h = parse_qs(urlparse(s.page.url).fragment)
    assert h.get("batch") == ["1"] and h.get("context") == ["1024"], h
    s.goto("/kernel-corpus.html#view=workload&model=deepseek-ai%2FDeepSeek-V3&phase=decode")
    s.page.reload()   # only the hash changed: the page reads it on load
    assert s.wait_for(lambda: s.page.input_value("#f-batch") == "1")
    assert s.wait_for(lambda: s.page.input_value("#f-context") == "4096")
    s.assert_clean()


_OPENING = {"parallel": {"ep_moe": 8, "dp_attention": 8}, "moe": True,
            "start_degree": 8, "fits": True}


def test_inference_opens_at_the_backend_s_deployment(browser_base):
    """A link that states no deployment asks the backend which one the model
    opens at on the card before it estimates, and the first estimate is
    priced there (no estimate at one GPU first); a link that states one GPU
    (every axis 1) is an answer, estimated as given, and asks nothing."""
    browser, base = browser_base
    s = Session(browser, base, overrides={"/inference/default-deployment": _OPENING})
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=H100-SXM")
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    assert s.count("/inference/default-deployment") >= 1
    assert s.requests["/inference/default-deployment"][-1]["body"]["model_id"] == "deepseek-ai/DeepSeek-V3"
    s.page.wait_for_timeout(1500)
    bodies = [r["body"]["parallel"] for r in s.requests["/inference/estimate"]]
    assert all((b["ep_moe"], b["dp_attention"]) == (8, 8) for b in bodies), bodies
    s.assert_clean()

    s = Session(browser, base, overrides={"/inference/default-deployment": _OPENING})
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=H100-SXM&ep=1&dp_attn=1")
    assert s.wait_for(lambda: s.count("/inference/estimate") >= 1)
    s.page.wait_for_timeout(1500)
    bodies = [r["body"]["parallel"] for r in s.requests["/inference/estimate"]]
    assert all((b["ep_moe"], b["dp_attention"]) == (1, 1) for b in bodies), bodies
    assert s.count("/inference/default-deployment") == 0
    s.assert_clean()


def test_inference_unfit_result_is_not_a_success(browser_base):
    """An estimate whose weights do not fit says so in the status line
    instead of a green "Done."; zero output tokens show no decode TPOT."""
    browser, base = browser_base
    est = _fixture("estimate_deepseek_v3_b200.json")
    est = {**est, "avg_output_tokens": 0, "max_batch_per_gpu": 0,
           "infeasibility_reason": "weights need 650 GiB per GPU, 160 GiB usable",
           "memory": {**est["memory"], "fits": False, "weight_deficit_bytes": 1e9}}
    s = Session(browser, base, overrides={"/inference/estimate": est})
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8&out_tok=0")
    s.page.wait_for_function(
        "() => /Does not fit/.test(document.querySelector('#infer-status')?.textContent || '')",
        timeout=15000)
    assert "650 GiB" in s.page.inner_text("#infer-status")
    assert "green" not in (s.page.get_attribute("#infer-status", "class") or "")
    assert "no output tokens" in s.page.inner_text("#infer-tpot-none")
    s.assert_clean()


def test_inference_results_are_marked_stale_after_an_edit(browser_base):
    """Editing an input the estimate reads marks the numbers on screen as
    the previous inputs' until Estimate runs again."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8")
    s.page.wait_for_function(
        "() => /Done/.test(document.querySelector('#infer-status')?.textContent || '')",
        timeout=15000)
    assert s.page.query_selector("#infer-results-stale") is None
    s.page.fill("#infer-avg-in", "4096")
    s.page.wait_for_selector("#infer-results-stale", timeout=5000)
    s.page.click("[data-action=run-estimate]")
    s.page.wait_for_selector("#infer-results-stale", state="detached", timeout=15000)
    s.assert_clean()


def test_fusion_follows_the_hash_and_history(browser_base):
    """`#op=` names the plan shown: an edited hash selects its plan, a click
    is a history entry, and Back returns to the plan before it."""
    browser, base = browser_base
    s = Session(browser, base)
    plans = [p["fused_op"] for p in s.stubs["/fusion/registry"]["plans"]]
    s.goto("/fusion.html")
    s.page.wait_for_selector("#fusion-plan-detail", timeout=15000)
    detail = s.page.locator("#fusion-plan-detail")
    assert s.wait_for(lambda: f"op={plans[0]}" in s.page.url)
    s.page.get_by_role("button", name=plans[1], exact=False).first.click()
    assert s.wait_for(lambda: f"op={plans[1]}" in s.page.url)
    assert s.wait_for(lambda: plans[1] in detail.inner_text())
    s.page.go_back()
    assert s.wait_for(lambda: f"op={plans[0]}" in s.page.url)
    assert s.wait_for(lambda: plans[0] in detail.inner_text()
                      and plans[1] not in detail.inner_text())
    s.page.evaluate(f"location.hash = 'op={plans[1]}'")
    assert s.wait_for(lambda: plans[1] in detail.inner_text())
    s.assert_clean()


def test_verify_without_a_token_says_so(browser_base):
    """The sign-in completion page opened with no token in its address
    explains that at once and links back to sign in — no endless spinner."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/auth/verify.html")
    s.page.get_by_text("carries no sign-in token").wait_for(timeout=4000)
    assert s.page.get_by_role("link", name="Back to sign in").count() == 1
    s.errors = [e for e in s.errors if "401" not in e]
    s.assert_clean()


def test_inspector_without_a_spec_shows_only_its_banner(browser_base):
    """A model with no spec has no dashboard: the no-spec banner is the
    answer, and no empty metric cards (NaN %, 0 B) render under it."""
    browser, base = browser_base
    s = Session(browser, base, overrides={
        "/analyze": {"success": False, "no_spec": True,
                     "message": "No spec matches 'acme/Foo'."},
        "/spec-status": {"state": "idle"},
        "/generate-spec": {"status": "started", "success": True},
        "/stop-spec": {"success": True},
    })
    s.goto("/inspector.html#model=acme%2FFoo")
    assert s.wait_for(lambda: s.count("/analyze") >= 1)
    s.page.wait_for_selector("#no-spec-banner", timeout=15000)
    assert s.page.locator("#results").is_hidden()
    assert "NaN" not in s.page.inner_text("main")
    s.assert_clean()


def test_api_status_follows_health(browser_base):
    """The nav says "API Ready" only while /health answers, and says so
    when it does not."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/fusion.html")
    s.page.wait_for_selector("#api-status[data-api-up='true']", timeout=15000)
    assert "API Ready" in s.page.inner_text("#api-status")
    s.assert_clean()

    down = Session(browser, base, {"/health": Refusal(503, {"detail": "down"})})
    down.goto("/fusion.html")
    down.page.wait_for_selector("#api-status[data-api-up='false']", timeout=15000)
    assert "API unavailable" in down.page.inner_text("#api-status")


def test_unknown_page_says_not_found(browser_base):
    """A URL no page answers shows "Page not found" in the site chrome with
    a way back, instead of silently landing on the Gallery."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/no-such-page.html")
    s.page.wait_for_selector("[data-not-found]", timeout=15000)
    assert "Page not found" in s.page.inner_text("[data-not-found]")
    assert s.page.url.endswith("/no-such-page.html")
    assert s.page.title().startswith("Page not found")
    s.assert_clean()


def test_fusion_notes_read_as_text_and_counts_agree(browser_base):
    """A plan's notes render as paragraphs (inline `code` drawn as code, not
    backticks), the provider count agrees in number, and a long plan name
    in the list carries its full name as a tooltip."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/fusion.html#op=allreduce_fused_rmsnorm")
    s.page.wait_for_selector("#fusion-plan-detail summary", timeout=15000)
    s.page.click("#fusion-plan-detail summary")
    notes = s.page.locator(".plan-notes")
    assert notes.locator("p").count() > 1
    assert notes.locator("p code").count() > 0
    assert "`" not in " ".join(notes.locator("p").all_inner_texts())
    detail = s.page.inner_text("#fusion-plan-detail")
    assert "1 library," in detail and "1 libraries" not in detail
    assert s.page.locator("#fusion-plan-list span[title='allreduce_fused_rmsnorm']").count() == 1
    assert s.page.title().startswith("Fusion")
    s.assert_clean()


def test_kernel_bench_draws_one_utilization_chart_per_op(browser_base):
    """Below the envelope table: one chart per op in view, asked as the
    curves view under the page's filters."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/kernel-corpus.html#view=envelope")
    s.page.wait_for_selector("#curve-charts", timeout=15000)
    assert s.wait_for(lambda: s.page.locator("#curve-charts canvas").count() >= 1)
    asked = [r["query"] for r in s.requests["/api/bench/browse"] if r["query"].get("view") == "curves"]
    assert asked
    ops = s.page.locator("#curve-charts > [data-op]")
    assert {ops.nth(i).get_attribute("data-op") for i in range(ops.count())} == {"rmsnorm", "gqa_attention"}
    # Each op draws a row per GPU · dtype; the first is open, with MFU and
    # MBU on charts of their own; the others open on a click.
    def metrics_of(facet):
        m = facet.locator("[data-metric]")
        return [m.nth(j).get_attribute("data-metric") for j in range(m.count())]
    for i in range(ops.count()):
        facets = ops.nth(i).locator("[data-facet]")
        assert facets.count() >= 1
        assert facets.first.get_attribute("data-open") == "1" and metrics_of(facets.first) == ["mfu", "mbu"]
        for k in range(1, facets.count()):
            closed = facets.nth(k)
            assert closed.get_attribute("data-open") == "0" and metrics_of(closed) == []
            closed.locator(".curve-facet-toggle").click()
            assert s.wait_for(lambda closed=closed: metrics_of(closed) == ["mfu", "mbu"])
    s.page.select_option("#f-signature", "rmsnorm")
    assert s.wait_for(lambda: s.page.locator("#curve-charts > [data-op]").count() == 1)
    assert s.page.locator("#curve-charts > [data-op]").get_attribute("data-op") == "rmsnorm"
    s.assert_clean()


@pytest.mark.parametrize("selection, ticked", [("latest", True), ("theoretical_only", True),
                                               ("latest", False)])
def test_scaling_tab_cache_holds_sol_answers_only(browser_base, selection, ticked):
    """Holding another context in the Throughput row — the panel's one
    context control: the SOL answer prices every context, so it is never
    asked again whatever the mode (it reads no measurements); the measured
    answer, while Measured is ticked and the mode reads measurements, is
    asked of the server for the context held — what Kernel Bench holds may
    have changed since (docs/auto_sweep.md §7.5)."""
    browser, base = browser_base
    view = "/inference/parallel-sweep/frontier"
    answered = _frontier_view()
    a, b = 4096, 131072
    s = Session(browser, base, overrides={
        view: {**answered, "values": {**answered["values"], "context": [a, b]}}})
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200&ep=8&dp_attn=8"
           f"&selection={selection}")
    path = "/inference/estimate-parallel-sweep"
    assert s.wait_for(lambda: s.count(path) >= 1)
    s.page.wait_for_selector("#infer-throughput-fix-context", timeout=15000)
    if ticked:
        s.page.check("#infer-throughput-measured")
    s.page.wait_for_timeout(800)
    first = s.requests[path][-1]["body"]
    assert first["selection_mode"] == selection
    bodies = lambda: [r["body"] for r in s.requests[path]]
    measured = selection != "theoretical_only" and ticked

    def hold_context(ctx: int) -> None:
        """Hold exactly that context: tick it, untick whatever else is held."""
        open_pick(s, "infer-throughput-fix-context")
        s.page.check(f"#infer-throughput-fix-context input[value='{ctx}']")
        for other in (a, b):
            if other != ctx:
                s.page.uncheck(f"#infer-throughput-fix-context input[value='{other}']")

    n = s.count(path)
    hold_context(b)
    if measured:
        assert s.wait_for(lambda: s.count(path) == n + 1)
        assert s.requests[path][-1]["body"]["contexts"] == [b]
    else:
        s.page.wait_for_timeout(1000)
        assert s.count(path) == n, "the SOL answer was asked again for a context it has"
    n = s.count(path)
    hold_context(a)
    s.page.wait_for_timeout(1000)
    back = bodies()[n:]
    assert not any(x.get("sol_only") for x in back), "the SOL answer was asked again"
    assert len(back) == (1 if measured else 0), back
    if measured:
        assert back[0]["contexts"] == [a]
    s.assert_clean()


def test_kernel_bench_pins_a_curve_and_steps_its_points(browser_base):
    """A click on a curve pins it and lists its points; ←/→ move the
    selected point; Esc unpins."""
    browser, base = browser_base
    s = Session(browser, base)
    s.page.set_viewport_size({"width": 1400, "height": 1000})
    s.goto("/kernel-corpus.html#view=envelope&signature=rmsnorm")
    s.page.wait_for_selector("#curve-charts canvas", timeout=15000)
    s.page.wait_for_timeout(1500)
    canvas = s.page.locator("#curve-charts [data-metric=mbu] canvas").first
    box = canvas.bounding_box()
    pinned = False
    for dx in range(50, int(box["width"]) - 16, 4):
        for dy in range(30, int(box["height"]) - 64, 4):
            s.page.mouse.click(box["x"] + dx, box["y"] + dy)
            if s.page.locator(".curve-pin").count():
                pinned = True
                break
        if pinned:
            break
    assert pinned, "no click on the MBU chart pinned a curve"
    rows = s.page.locator(".curve-pin tbody tr")
    assert rows.count() >= 2
    selected = lambda: [i for i in range(rows.count()) if "bg-blue-100" in (rows.nth(i).get_attribute("class") or "")]
    first = selected()
    assert len(first) == 1
    s.page.keyboard.press("ArrowRight" if first[0] < rows.count() - 1 else "ArrowLeft")
    assert s.wait_for(lambda: selected() != first and len(selected()) == 1)
    rows.nth(0).click()
    assert s.wait_for(lambda: selected() == [0])
    s.page.locator(".curve-pin").focus()
    s.page.keyboard.press("Escape")
    assert s.wait_for(lambda: s.page.locator(".curve-pin").count() == 0)
    s.assert_clean()


def test_kernel_bench_curve_charts_grow_with_the_legend_they_fit(browser_base):
    """The room under the axis follows the width the chart is drawn at: one
    op whose points eight kernels won wraps its legend into more rows when
    narrow, and the chart is taller for them, so the axis name is never
    under the legend."""
    browser, base = browser_base
    kernels = ["flashinfer_paged_decode", "flash_attention_v3_kvcache", "flash_attention_v2_kvcache",
               "flashinfer_ragged_prefill", "flash_attention_v3", "flash_attention_v2",
               "torch_sdpa", "flash_attention_v4"]
    curves = {"ops": [{"signature": "gqa_attention", "points": len(kernels), "curves_total": 1,
                       "unplaced": 0, "curves": [{
                           "gpu": "H100-SXM", "dtype_env_json": {"activation": "bf16"},
                           "axis": "B×s_kv", "shape": {"d_head": 128},
                           "saturation": {"state": "memory", "tokens": 2 ** (len(kernels) + 1)},
                           "points": [{"x": 2 ** (i + 1), "shape": '{"B":1}', "phase": "decode",
                                       "framework": "x", "kernel": k, "model": "m/m",
                                       "latency_us": 10.0, "tflops": 1.0, "gbps": 100.0,
                                       "mfu": 0.1, "mbu": 0.5} for i, k in enumerate(kernels)],
                           "lines": [list(range(len(kernels)))]}]}]}
    s = Session(browser, base, overrides={
        "/api/bench/browse": lambda q: curves if q.get("view") == "curves" else _fake_browse(q)})
    s.goto("/kernel-corpus.html#view=envelope")
    s.page.wait_for_selector("#curve-charts canvas", timeout=15000)

    def chart_height(w):
        s.page.set_viewport_size({"width": w, "height": 900})
        s.page.wait_for_timeout(1200)
        return s.page.locator("#curve-charts [data-metric=mbu] canvas").first.bounding_box()["height"]
    wide = chart_height(1400)
    narrow = chart_height(390)
    assert narrow > wide, f"narrow {narrow} should reserve more legend rows than wide {wide}"
    s.assert_clean()


def test_gallery_decode_frontier_follows_the_gpu_and_names_its_misses(browser_base):
    """The decode chart is the Pareto frontier: fetched per GPU, titled by
    its context tab, and a checked model with no frontier at that context is
    named under it. The page asks for no per-preset overview."""
    browser, base = browser_base
    s = Session(browser, base)
    s.goto("/gallery.html")
    assert s.wait_for(lambda: s.count("/gallery/frontier") >= 1)
    s.page.wait_for_selector("#g-dec-tab-1024", timeout=15000)
    assert "Decode Pareto frontier — 1K context" in s.page.inner_text("main")
    s.page.wait_for_selector("#g-front-missing", timeout=15000)
    assert "DeepSeek-V3.2" in s.page.inner_text("#g-front-missing")
    # The view, plus what a cold view's retries carry: the models wanted
    # first and what the page already holds (not part of the view).
    query = set(s.requests["/gallery/frontier"][0]["query"])
    assert {"gpu_sku", "comm_latency_us", "launch_floor_us"} <= query
    assert query <= {"gpu_sku", "comm_latency_us", "launch_floor_us",
                     "priority", "have_tag", "have"}
    assert s.count("/gallery/overview") == 0
    s.assert_clean()


def test_gallery_coverage_panel_draws_the_servers_coverage(browser_base):
    """Under the frontier, each drawn model's Kernel Bench coverage at the
    context tab, as the server states it: the median share, the best
    point's ops, the fully measured points, and — expanded — the unmeasured
    keys by state with a link to the model's decode rows on that GPU. An
    unreadable lake says so instead of showing zeros."""
    browser, base = browser_base
    track = {"state": "reads", "coverage": {"1024": {
        "points": 2, "complete": 1, "best": {"measured": 75, "total": 75},
        "median": 0.66,
        "states": {"missing": {"keys": 12, "top": [
            {"key": 'grouped_gemm {"n_experts":256}', "points": 1}]},
            "unplaced": {"keys": 1, "top": [{"key": "concat", "points": 2}]}}}}}
    read = {**_FRONTIER, "models": [
        {**_FRONTIER["models"][0], "measured_track": track}, _FRONTIER["models"][1]]}
    s = Session(browser, base, overrides={"/gallery/frontier": _frontier_for(read)})
    s.goto("/gallery.html")
    s.page.wait_for_selector("#g-coverage .g-cov-row", timeout=15000)
    row = s.page.locator('#g-coverage .g-cov-row[data-model="deepseek-ai/DeepSeek-V3"]')
    text = row.inner_text()
    assert "66%" in text and "best 75 / 75 ops" in text
    assert "1 / 2 points fully measured" in text
    row.locator("button").click()
    detail = row.locator(".g-cov-detail")
    assert "missing — 12 keys" in detail.inner_text()
    assert 'grouped_gemm {"n_experts":256}' in detail.inner_text()
    assert "unplaced — 1 key" in detail.inner_text()
    href = detail.locator("a").get_attribute("href")
    assert href.startswith("/kernel-corpus.html#")
    assert "model=deepseek-ai%2FDeepSeek-V3" in href and "phase=decode" in href
    s.assert_clean()

    lake_down = {**_FRONTIER, "models": [
        {**m, "measured_track": {"state": "unavailable"}} for m in _FRONTIER["models"]]}
    s2 = Session(browser, base, overrides={"/gallery/frontier": _frontier_for(lake_down)})
    s2.goto("/gallery.html")
    s2.page.wait_for_selector("#g-coverage-none", timeout=15000)
    assert "could not be read" in s2.page.inner_text("#g-coverage-none")
    s2.assert_clean()


def test_gallery_frontier_shows_a_progress_bar_while_computing(browser_base):
    """A cold decode frontier's 503s say how far the pricing got; while the
    page retries it draws a determinate progress bar (the done count as
    `aria-valuenow`) of models, says how many compute jobs have finished
    (they move between two models), and the chart renders when the payload
    lands."""
    browser, base = browser_base
    s = Session(browser, base)
    calls = []

    def frontier(route):
        calls.append(1)
        if len(calls) <= 2:
            route.fulfill(status=503, content_type="application/json",
                          body=json.dumps({"reason": "still_computing",
                                           "retry_after_s": 1,
                                           "progress": {"done": len(calls), "total": 4},
                                           "jobs_done": 1234}))
        else:
            route.fulfill(status=200, content_type="application/json",
                          body=json.dumps(_FRONTIER))

    # Registered after the session's catch-all, so it answers first.
    s.page.route("**/gallery/frontier*", frontier)
    s.goto("/gallery.html")
    s.page.wait_for_selector('[role="progressbar"]', timeout=15000)

    def valuemaxes():
        return s.page.eval_on_selector_all(
            '[role="progressbar"]', "els => els.map(e => e.getAttribute('aria-valuemax') || '')")

    assert s.wait_for(lambda: "4" in valuemaxes()), "no determinate progress bar while computing"
    # A small corner note, not a banner; the long explanation is its tooltip.
    text = s.page.inner_text("#g-computing")
    assert "/ 4 models" in text, text
    assert "1,234 compute jobs finished" in (s.page.get_attribute("#g-computing", "title") or "")
    box = s.page.eval_on_selector("#g-computing", "e => getComputedStyle(e).position")
    assert box == "fixed", box
    assert s.wait_for(lambda: len(calls) >= 3)
    s.page.wait_for_selector("#g-dec-tab-1024", timeout=15000)
    # The stubbed 503s the page retried through log as console resource errors.
    s.errors = [e for e in s.errors if "503" not in e]
    s.assert_clean()


def test_gallery_draws_each_model_as_it_lands_and_asks_for_the_shown_ones_first(browser_base):
    """While a cold frontier computes, each 503 carries the models finished
    since the page's cursor: the page draws them at once, sends the cursor
    back so they are not sent again, and names the models on its chart
    first (`priority`). A model not arrived yet is pending, not missing."""
    browser, base = browser_base
    s = Session(browser, base)
    calls = []
    head = {k: v for k, v in _FRONTIER.items() if k != "models"}
    first = _FRONTIER["models"][0]

    def frontier(route):
        calls.append(route.request.url)
        if len(calls) == 1:
            route.fulfill(status=503, content_type="application/json",
                          body=json.dumps({"reason": "still_computing", "retry_after_s": 1,
                                           "progress": {"done": 1, "total": 2},
                                           "partial": {"tag": 7, "count": 1, "head": head,
                                                       "items": [first]}}))
        elif len(calls) == 2:
            route.fulfill(status=503, content_type="application/json",
                          body=json.dumps({"reason": "still_computing", "retry_after_s": 1,
                                           "progress": {"done": 1, "total": 2},
                                           "partial": {"tag": 7, "count": 1, "head": head,
                                                       "items": []}}))
        else:
            route.fulfill(status=200, content_type="application/json",
                          body=json.dumps(_FRONTIER))

    s.page.route("**/gallery/frontier*", frontier)
    s.goto("/gallery.html")
    # The first model draws while the second computes ...
    s.page.wait_for_selector("#g-dec-tab-1024", timeout=15000)
    assert s.wait_for(lambda: len(calls) >= 2)
    assert s.page.query_selector("#g-front-missing") is None, "a pending model read as missing"
    # ... and the retry says what the page holds and what it wants first.
    from urllib.parse import parse_qs, urlparse
    retry = parse_qs(urlparse(calls[1]).query)
    assert retry.get("have_tag") == ["7"] and retry.get("have") == ["1"], retry
    assert "deepseek-ai/DeepSeek-V3" in (retry.get("priority") or [""])[0].split(","), retry
    # The whole answer lands: now a model with no frontier is named.
    s.page.wait_for_selector("#g-front-missing", timeout=15000)
    s.errors = [e for e in s.errors if "503" not in e]
    s.assert_clean()


def test_a_frontier_with_no_model_landed_yet_says_it_is_computing(browser_base):
    """A cold frontier's first answers carry the view's head and no model:
    the chart is waiting, not empty — "no model serves this context" is a
    claim about the whole answer for this view, said only once it landed."""
    browser, base = browser_base
    s = Session(browser, base)
    calls = []
    head = {k: v for k, v in _FRONTIER.items() if k != "models"}

    def frontier(route):
        calls.append(1)
        if len(calls) <= 3:
            route.fulfill(status=503, content_type="application/json",
                          body=json.dumps({"reason": "still_computing", "retry_after_s": 1,
                                           "progress": {"done": 0, "total": 2},
                                           "partial": {"tag": 3, "count": 0, "head": head,
                                                       "items": []}}))
        else:
            route.fulfill(status=200, content_type="application/json",
                          body=json.dumps(_FRONTIER))

    s.page.route("**/gallery/frontier*", frontier)
    s.goto("/gallery.html")
    assert s.wait_for(lambda: len(calls) >= 2)
    s.page.wait_for_selector("#g-front-waiting", timeout=15000)
    assert "no model serves this context" not in s.page.inner_text("body")
    s.page.wait_for_selector("#g-dec-tab-1024", timeout=15000)
    s.errors = [e for e in s.errors if "503" not in e]
    s.assert_clean()


def test_a_request_rides_out_a_kernel_bench_restart(browser_base):
    """While the Kernel Bench service restarts, an estimate answers 503
    `measurements_unavailable` and asks to be sent again; the page sends it
    again and draws the answer, instead of failing on the first 503 and
    leaving everything below it empty."""
    browser, base = browser_base
    s = Session(browser, base)
    calls = []

    def frontier(route):
        calls.append(1)
        if len(calls) <= 2:
            route.fulfill(status=503, content_type="application/json",
                          body=json.dumps({"reason": "measurements_unavailable",
                                           "retry_after_s": 1,
                                           "detail": "measurements unavailable: the "
                                                     "Kernel Bench store is starting"}))
        else:
            route.fulfill(status=200, content_type="application/json",
                          body=json.dumps(_FRONTIER))

    s.page.route("**/gallery/frontier*", frontier)
    s.goto("/gallery.html")
    s.page.wait_for_selector("#g-dec-tab-1024", timeout=15000)
    assert len(calls) >= 3
    s.errors = [e for e in s.errors if "503" not in e]
    s.assert_clean()


def test_scaling_sweep_shows_a_progress_bar_while_computing(browser_base):
    """Same on the Inference page's one model-level sweep: a cold sweep's
    503s carry the cells' count and the waiting slot draws the bar; the
    curves render when the payload lands."""
    browser, base = browser_base
    s = Session(browser, base)
    calls = []

    def sweep(route):
        calls.append(1)
        if len(calls) <= 2:
            route.fulfill(status=503, content_type="application/json",
                          body=json.dumps({"reason": "still_computing",
                                           "retry_after_s": 1,
                                           "progress": {"done": len(calls), "total": 9}}))
        else:
            route.fulfill(status=200, content_type="application/json",
                          body=json.dumps(_PAR_SWEEP))

    s.page.route("**/inference/estimate-parallel-sweep*", sweep)
    s.goto("/inference.html#model=deepseek-ai%2FDeepSeek-V3&gpu=B200")

    def valuemaxes():
        return s.page.eval_on_selector_all(
            '#infer-scaling [role="progressbar"]',
            "els => els.map(e => e.getAttribute('aria-valuemax') || '')")

    assert s.wait_for(lambda: "9" in valuemaxes(), timeout_ms=20000), \
        "no determinate progress bar while the sweep computes"
    assert s.wait_for(lambda: len(calls) >= 3)
    s.page.wait_for_selector("#infer-scaling canvas", timeout=20000)
    # The stubbed 503s the page retried through log as console resource errors.
    s.errors = [e for e in s.errors if "503" not in e]
    s.assert_clean()
