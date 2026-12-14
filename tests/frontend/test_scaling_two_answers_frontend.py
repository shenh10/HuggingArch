"""The Scaling panel's two answers per sweep (docs/auto_sweep.md §7.5).

The panel asks for a sweep's SOL answer first (`sol_only`) and draws it; it
asks for the live measured answer, narrowed to the held context, only while
Measured is ticked,
and a measured answer that fails leaves the SOL curves on screen with a note
beside the checkbox — never the whole chart's "sweep load failed".

Same harness as `test_pages_smoke.py` (built `web/dist`, canned payloads).
"""
from __future__ import annotations

import json

from tests.frontend.test_pages_smoke import Session, browser_base  # noqa: F401

_SWEEP_SEQ_LENS = [1024, 4096, 16384, 131072, 262144, 1048576]

_PATH = "/inference/estimate-parallel-sweep"


def _blob() -> dict:
    point = {"x": 2, "context": 4096, "feasible": True}
    blob = {"moe_enabled": True, "series": [{"gpu_sku": "B200", "points": [point]}]}
    return {"by_mode": {m: blob for m in ("dp_ep", "cp_ep", "tp_ep", "tp_tp")}}


def _sol_blob() -> dict:
    """The full-context SOL answer KV storage slices."""
    points = [{
        "x": 8, "context": context, "feasible": True,
        "sol": {"max_batch_per_gpu": 8},
    } for context in _SWEEP_SEQ_LENS]
    blob = {"moe_enabled": True, "series": [{"gpu_sku": "B200", "points": points}]}
    return {"by_mode": {m: blob for m in ("dp_ep", "cp_ep", "tp_ep", "tp_tp")}}


def _measured_blob() -> dict:
    """The live measured answer: one context, never a KV source."""
    points = [{
        "x": 8, "context": 4096, "feasible": True,
        "sol": {"max_batch_per_gpu": 8},
    }]
    blob = {"moe_enabled": True, "series": [{"gpu_sku": "B200", "points": points}]}
    return {"by_mode": {m: blob for m in ("dp_ep", "cp_ep", "tp_ep", "tp_tp")}}


def test_sol_first_and_a_failed_measured_answer_keeps_the_curves(browser_base):  # noqa: F811
    browser, base = browser_base
    s = Session(browser, base, overrides={_PATH: _blob()})
    bodies: list = []

    def answer(route):
        body = json.loads(route.request.post_data or "{}")
        bodies.append(body)
        if body.get("sol_only"):
            route.fulfill(status=200, content_type="application/json", body=json.dumps(_blob()))
        else:
            route.fulfill(status=500, content_type="application/json",
                          body=json.dumps({"detail": "lookup broke"}))

    # Registered after the session's catch-all, so it answers this path.
    s.page.route(f"**{_PATH}", answer)
    s.goto("/inference.html")
    s.page.wait_for_selector("#infer-throughput canvas", timeout=15000)
    assert bodies and all(b.get("sol_only") is True for b in bodies), bodies
    assert bodies and all(b.get("framework") == "best_fusion" for b in bodies)
    assert bodies and all(b.get("selection_mode") == "envelope" for b in bodies)
    s.page.wait_for_timeout(500)
    assert all(b.get("sol_only") is True for b in bodies), "measured asked while unticked"
    assert s.count("/inference/estimate-sweep") == 0

    s.page.check("#infer-throughput-measured")
    assert s.wait_for(lambda: any(not b.get("sol_only") for b in bodies))
    note = s.page.wait_for_selector("#infer-scaling [data-measured-note]", timeout=5000)
    assert s.wait_for(lambda: "lookup broke" in (note.inner_text() or ""))
    assert "measured unavailable" in note.inner_text()
    # The SOL curves stay; the panel does not fail.
    assert s.page.query_selector("#infer-throughput canvas") is not None
    assert "sweep load failed" not in s.page.inner_text("#infer-scaling")


def test_a_successful_measured_answer_keeps_the_full_sol_kv_slice(browser_base):  # noqa: F811
    """Measured is live and one-context; KV storage keeps slicing the full SOL
    model-level answer, so no context disappears or moves to another X."""
    browser, base = browser_base
    s = Session(browser, base)
    bodies: list = []

    def answer(route):
        body = json.loads(route.request.post_data or "{}")
        bodies.append(body)
        payload = _sol_blob() if body.get("sol_only") else _measured_blob()
        route.fulfill(status=200, content_type="application/json",
                      body=json.dumps(payload))

    s.page.route(f"**{_PATH}", answer)
    s.goto("/inference.html")
    s.page.wait_for_selector("#infer-scaling-kv", timeout=15000)
    s.page.wait_for_selector("#infer-throughput-measured:not([disabled])", timeout=15000)
    want = ",".join(str(context) for context in _SWEEP_SEQ_LENS)
    assert s.wait_for(lambda: (
        s.page.get_attribute("#infer-scaling-kv", "data-kv-contexts") == want))

    s.page.check("#infer-throughput-measured")
    assert s.wait_for(lambda: any(not b.get("sol_only") for b in bodies))
    measured = [b for b in bodies if not b.get("sol_only")]
    assert measured and len(measured[-1]["contexts"]) == 1, measured[-1]
    assert s.wait_for(lambda: (
        s.page.get_attribute("#infer-scaling-kv", "data-kv-contexts") == want))
    assert s.count("/inference/estimate-sweep") == 0


def test_plan_gpu_change_does_not_repost_the_sol_answer(browser_base):  # noqa: F811
    """Plan's GPU is not a model-level axis: the answer already prices every
    card, so changing it slices locally rather than re-POSTing the SOL body."""
    browser, base = browser_base
    s = Session(browser, base)

    def answer(route):
        route.fulfill(status=200, content_type="application/json",
                      body=json.dumps(_sol_blob()))

    s.page.route(f"**{_PATH}", answer)
    s.goto("/inference.html")
    s.page.wait_for_selector("#infer-scaling-kv", timeout=15000)
    before = s.count(_PATH)
    other = s.page.eval_on_selector(
        "#infer-gpu", "el => [...el.options].map(o => o.value).find(v => v !== el.value)")
    s.page.select_option("#infer-gpu", other)
    s.page.wait_for_timeout(500)
    assert s.count(_PATH) == before


def test_plan_kernel_times_toggle_does_not_repost_the_sol_answer(browser_base):  # noqa: F811
    """Selection mode is measurement-only: the tab's SOL key drops it just as
    the server's theory identity does, so toggling Plan's Kernel times cannot
    re-POST the model-level SOL body."""
    browser, base = browser_base
    s = Session(browser, base)

    def answer(route):
        route.fulfill(status=200, content_type="application/json",
                      body=json.dumps(_sol_blob()))

    s.page.route(f"**{_PATH}", answer)
    s.goto("/inference.html")
    s.page.wait_for_selector("#infer-scaling-kv", timeout=15000)
    before = s.count(_PATH)

    for value in ("sol", "measured"):
        s.page.select_option("#infer-kernel-times", value)
        s.page.wait_for_timeout(500)
        assert s.count(_PATH) == before, value
