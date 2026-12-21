"""The canonical SOL layer keeps laws, not expanded page points."""
from __future__ import annotations

import json

import pytest

from backend.api._models import InferenceEstimateRequest
from backend.api.estimate_env import resolve_estimate_environment
from backend.arch.eval.precision import AS_SHIPPED
from backend.inference.capacity import (
    CapacityKnobs,
    _capacity_pending,
    _capacity_preparation,
    finish_estimates,
)
from backend.inference.card import Card
from backend.inference.defaults import (
    COMM_LATENCY_US_DEFAULT,
    LAUNCH_FLOOR_US_DEFAULT,
)
from backend.inference.parallel_config import ParallelConfig
from backend.inference.row_roofline import FloorForm
from backend.inference.speculative_draft import SpeculativeDraft
from backend.inference.sol_law import (
    FloorCard,
    LawGraph,
    cardBinding,
    servingLawPoints,
    servingLawPoint,
    servingLawRecord,
    _checkPoint,
    _measurePointTables,
)
from tests.snapshots import snapshot_config


MODEL = "meta-llama/Llama-3.2-3B"
DRAFT_MODEL = "deepseek-ai/DeepSeek-V3"
NESTED_EXTREMUM_MODEL = "Qwen/Qwen3.8-Flash-Next"


def _environment(gpu: str = "H100-SXM", **speculation):
    """A walk's environment; `speculation` (`speculative_draft_tokens`, …)
    walks it at a speculative verify width."""
    snapshot_config(MODEL)
    request = InferenceEstimateRequest(
        model_id=MODEL,
        gpu_sku=gpu,
        parallel=ParallelConfig(
            tp_attention=2, tp_dense_ffn=2, tp_moe_expert=2).to_dict(),
        precision={"canonical": AS_SHIPPED.canonical()},
        avg_input_tokens=4096,
        avg_output_tokens=256,
        selection_mode="envelope",
        **speculation,
    )
    return resolve_estimate_environment(request)


def _direct(environment, *, context: int, batch: int):
    knobs = CapacityKnobs.from_kwargs(environment, envelope=frozenset({
        "config", "gpu_sku", "avg_output_tokens", "prefill_batch_size",
        "decode_batch_size", "prefill_chunk_size"}))
    preparation = _capacity_preparation(
        config=environment["config"], gpu_sku=environment["gpu_sku"],
        knobs=knobs)
    pending = _capacity_pending(
        preparation, avg_input_tokens=context, avg_output_tokens=256,
        prefill_batch_override=1, decode_batch_override=batch,
        breakdown=False, fold_prefill_chunks=False)
    return finish_estimates([pending])[0]


def test_one_law_substitutes_every_point_without_breakdown():
    environment = _environment()
    parallel = ParallelConfig(tp_attention=2, tp_dense_ffn=2,
                              tp_moe_expert=2)
    record = servingLawRecord(
        environment, gpu_sku="H100-SXM", anchorContext=4096,
        outputTokens=256, parallel=parallel,
        capacityCards=("H100-SXM", "H200"), capacityContexts=(8192,))
    encoded = json.dumps(record, separators=(",", ":"))
    assert len(encoded) < 150_000
    assert "per_op_timing" not in record
    assert "flops_by_module" not in record
    assert "activation_peak" not in record
    assert "kv_cache" not in record

    graph = LawGraph.from_json(record["phases"]["decode"]["law"])
    binding = cardBinding(
        record, Card.of("H100-SXM"), comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    point = {**binding, "B": 8, "s_input": 8192, "s_output": 256,
             "s_prefix": 0, "s_verify": 1, "rho": 1}
    answer = graph.evaluate(point)
    direct = _direct(environment, context=8192, batch=8)
    assert answer["t_sol_s"] == pytest.approx(
        direct["phases"]["decode"]["t_sol_s"], rel=1e-12, abs=0.0)

    h200 = _environment("H200")
    onH200 = graph.evaluate({
        **cardBinding(record, Card.of("H200"),
                      comm_latency_us=COMM_LATENCY_US_DEFAULT,
                      launch_floor_us=LAUNCH_FLOOR_US_DEFAULT),
        "B": 8, "s_input": 8192, "s_output": 256, "s_prefix": 0,
        "s_verify": 1, "rho": 1,
    })
    assert onH200["t_sol_s"] == pytest.approx(
        _direct(h200, context=8192, batch=8)["phases"]["decode"]["t_sol_s"],
        rel=1e-12, abs=0.0)

    served = servingLawPoint(
        record, card=Card.of("H200"), context=8192, outputTokens=256,
        decodeBatch=8, comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    assert served["max_decode_batch_per_gpu"] == (
        _direct(h200, context=8192, batch=8)["max_decode_batch_per_gpu"])
    assert served["phases"]["decode"]["throughput"]["sol"]["per_gpu"] == (
        _direct(h200, context=8192, batch=8)["phases"]["decode"]["throughput"]["sol"]["per_gpu"])


def test_a_point_grid_is_the_same_point_projection_read_once():
    """The grid shares the card, capacity and prefill read, not a second law."""
    environment = _environment()
    parallel = ParallelConfig(tp_attention=2, tp_dense_ffn=2,
                              tp_moe_expert=2)
    record = servingLawRecord(
        environment, gpu_sku="H100-SXM", anchorContext=4096,
        outputTokens=256, parallel=parallel,
        capacityCards=("H100-SXM", "H200"), capacityContexts=(8192,))
    grid = servingLawPoints(
        record, card=Card.of("H200"), contexts=(8192,),
        decodeBatches=(1, 8, None), outputTokens=256,
        comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    oneAtATime = [
        servingLawPoint(
            record, card=Card.of("H200"), context=8192, outputTokens=256,
            decodeBatch=batch, comm_latency_us=COMM_LATENCY_US_DEFAULT,
            launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
        for batch in (1, 8, None)
    ]
    assert grid == [oneAtATime]


def test_a_decode_floor_form_is_the_law_at_every_floor():
    """A projected decode step's floor form (`floors`) substituted at any
    floors is the law evaluated with those floors bound into the card
    (`cardBinding`) — a second road through the graph, not through the
    form. Exercises the link-latency arms of a TP2 all-reduce ladder and
    the launch arms, across batches and verify widths — of a speculating
    walk, the width its symbol."""
    environment = _environment(speculative_draft_tokens=2)
    parallel = ParallelConfig(tp_attention=2, tp_dense_ffn=2,
                              tp_moe_expert=2)
    record = servingLawRecord(
        environment, gpu_sku="H100-SXM", anchorContext=4096,
        outputTokens=256, parallel=parallel,
        capacityCards=("H100-SXM",), capacityContexts=(8192,))
    card = Card.of("H100-SXM")
    law = LawGraph.from_json(record["phases"]["decode"]["law"])
    [row] = servingLawPoints(
        record, card=card, contexts=(8192,), decodeBatches=(1, 64),
        outputTokens=256, verifyWidth=3, draftTokens=2,
        comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT, floorForms=True)
    for point, batch in zip(row, (1, 64), strict=True):
        decodeBinding = point["phases"]["decode"]["binding"]
        assert decodeBinding["s_verify"] == 3
        assert decodeBinding["speculative_draft_tokens"] == 2
        form = FloorForm.from_json(point["phases"]["decode"]["floors"])
        assert form.terms
        for comm_us, launch_us in ((0.0, 0.0), (2.3, 3.7), (40.0, 0.1),
                                   (0.5, 25.0)):
            direct = float(law.evaluate({
                **cardBinding(record, card, comm_latency_us=comm_us,
                              launch_floor_us=launch_us),
                "B": batch, "s_input": 8192, "s_output": 256,
                "s_prefix": 0, "s_verify": 3, "rho": 1})["t_sol_s"])
            assert form.at(comm_us * 1e-6, launch_us * 1e-6) == pytest.approx(
                direct, rel=1e-12)
    # Without the flag a point publishes the time alone.
    [[plain, _]] = servingLawPoints(
        record, card=card, contexts=(8192,), decodeBatches=(1, 64),
        outputTokens=256, verifyWidth=3, draftTokens=2,
        comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    assert "floors" not in plain["phases"]["decode"]


def test_a_batched_floor_form_is_the_point_one():
    """The whole-grid form (`floorForm_batch`, the numpy program) is the
    one-point form (`floorForm`, the scalar program) at every point — a
    second compile of the same graph, read by the same reader. TP2 puts a
    collective's latency ladder (`Piecewise`) and `Max` arms in the law,
    the constructs a numpy program must print element-wise. A grid whose
    first batch is unserved checks each point gets its own form back."""
    environment = _environment()
    record = servingLawRecord(
        environment, gpu_sku="H100-SXM", anchorContext=4096,
        outputTokens=256,
        parallel=ParallelConfig(tp_attention=2, tp_dense_ffn=2,
                                tp_moe_expert=2),
        capacityCards=("H100-SXM",), capacityContexts=(8192,))
    card = Card.of("H100-SXM")
    floors = dict(comm_latency_us=COMM_LATENCY_US_DEFAULT,
                  launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    law = LawGraph.from_json(record["phases"]["decode"]["law"])
    floorCard = FloorCard.of(record, card, **floors)
    points = [{**cardBinding(record, card, **floors), "B": batch,
               "s_input": context, "s_output": 256, "s_prefix": 0,
               "s_verify": verify, "rho": 1}
              for batch in (1, 64, 4096) for context in (1024, 8192)
              for verify in (1, 3)]
    for point, batched in zip(
            points, law.floorForm_batch(points, floorCard), strict=True):
        scalar = law.floorForm(point, floorCard)
        assert (batched.index, batched.width) == (scalar.index, scalar.width)
        assert batched.constant == pytest.approx(scalar.constant, rel=1e-12)
        for ours, theirs in zip(batched.terms, scalar.terms, strict=True):
            assert ours.flat() == pytest.approx(theirs.flat(), rel=1e-12)

    [row] = servingLawPoints(
        record, card=card, contexts=(8192,), decodeBatches=(10**9, 1, 8),
        outputTokens=256, servedOnly=True, **floors)
    assert row[0] is None
    for point, batch in zip(row[1:], (1, 8), strict=True):
        assert point == servingLawPoint(
            record, card=card, context=8192, outputTokens=256,
            decodeBatch=batch, **floors)


def test_a_law_binds_only_a_card_its_record_is_right_on():
    """A law's terms are the rows of one walk and its tables name one set of
    providers; a card enters a record only where it answers every decision
    the record's walks and providers took alike (`recordOn`). Without the
    gate the symbols bind and the number looks right: DeepSeek-V4-Flash's
    H100 decode priced off a B300 walk carried four `quantise_activation`
    rows H100's own walk does not have (260 rows against 256, +2.0% t_sol).
    MiniMax-M2.7 ships FP8 weights: walked on H100 its matmuls run FP8
    because the card lists the column (`peak_fp8`); H200 reads the record,
    an A100 — a forged capacity fact or not — does not."""
    model = "MiniMaxAI/MiniMax-M2.7"
    snapshot_config(model)
    parallel = ParallelConfig(tp_attention=8, tp_dense_ffn=8, ep_moe=8)
    environment = resolve_estimate_environment(InferenceEstimateRequest(
        model_id=model, gpu_sku="H100-SXM", parallel=parallel.to_dict(),
        precision={"canonical": AS_SHIPPED.canonical()},
        avg_input_tokens=4096, avg_output_tokens=256,
        selection_mode="theoretical_only"))
    record = servingLawRecord(
        environment, gpu_sku="H100-SXM", anchorContext=4096,
        outputTokens=256, parallel=parallel,
        capacityCards=("H100-SXM", "H200"), capacityContexts=(8192,))
    cardBinding(record, Card.of("H200"),
                comm_latency_us=COMM_LATENCY_US_DEFAULT,
                launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    facts = record["cards"]["capacity"]
    forged = {**record, "cards": {**record["cards"], "capacity": [
        *facts, {**facts[0], "gpu_sku": "A100-80G-SXM"}]}}
    with pytest.raises(ValueError, match="answers otherwise"):
        cardBinding(forged, Card.of("A100-80G-SXM"),
                    comm_latency_us=COMM_LATENCY_US_DEFAULT,
                    launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    with pytest.raises(ValueError, match="answers otherwise"):
        servingLawPoint(forged, card=Card.of("A100-80G-SXM"), context=8192,
                        outputTokens=256, decodeBatch=8,
                        comm_latency_us=COMM_LATENCY_US_DEFAULT,
                        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)


def test_cse_keeps_an_as_written_extremum_over_cases():
    """A draft's roofline holds `Max` over `Cases`; CSE must not ask SymPy to
    order those arms while no workload value is bound."""
    snapshot_config(DRAFT_MODEL)
    request = InferenceEstimateRequest(
        model_id=DRAFT_MODEL,
        gpu_sku="RTX-4090",
        parallel=ParallelConfig(
            tp_attention=32, tp_dense_ffn=32, tp_moe_expert=32).to_dict(),
        precision={"canonical": AS_SHIPPED.canonical()},
        avg_input_tokens=1024,
        avg_output_tokens=256,
        speculative_draft="recursive",
        speculative_draft_tokens=2,
        acceptance_rate=0.8,
        selection_mode="theoretical_only",
    )
    environment = resolve_estimate_environment(request)
    parallel = ParallelConfig.from_dict(request.parallel)
    record = servingLawRecord(
        environment, gpu_sku="RTX-4090", anchorContext=1024,
        outputTokens=256, parallel=parallel,
        capacityCards=("RTX-4090",), capacityContexts=(1024,))
    law = record["phases"]["decode"]["law"]
    assert "draft_forwards" in law["inputs"]
    assert law["definitions"]
    assert "program" not in law
    encoded = json.dumps(record, separators=(",", ":"))
    assert "law_inert_extremum" not in encoded
    with pytest.raises(ValueError, match="law text only"):
        LawGraph.from_json({**law, "program": "def forbidden(): pass"})

    graph = LawGraph.from_json(law)
    binding = cardBinding(
        record, Card.of("RTX-4090"), comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    answer = graph.evaluate({**binding, "B": 1, "s_input": 1024,
                             "s_output": 256, "s_prefix": 0, "s_verify": 2,
                             "draft_forwards": 1, "rho": 0.8})
    assert 0 < answer["t_sol_s"] < 1
    for batch in (1, None):
        expected = servingLawPoint(
                record, card=Card.of("RTX-4090"), context=1024,
                outputTokens=256, decodeBatch=batch, prefillBatch=1,
                verifyWidth=2, draftTokens=1, countDraft=True,
                acceptanceRate=.8,
                comm_latency_us=COMM_LATENCY_US_DEFAULT,
                launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
        other = servingLawPoint(
                record, card=Card.of("RTX-4090"), context=1024,
                outputTokens=256, decodeBatch=batch, prefillBatch=1,
                verifyWidth=2, draftTokens=1, countDraft=True,
                acceptanceRate=.6,
                comm_latency_us=COMM_LATENCY_US_DEFAULT,
                launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
        assert (other["phases"]["decode"]["t_sol_s"]
                == expected["phases"]["decode"]["t_sol_s"])
        assert (other["phases"]["decode"]["throughput"]["sol"]["per_gpu"]
                != expected["phases"]["decode"]["throughput"]["sol"]["per_gpu"])
    # The same walk read the other way: the target's verify alone, the
    # draft's forwards bound to none.
    verifyOnly = servingLawPoint(
        record, card=Card.of("RTX-4090"), context=1024, outputTokens=256,
        decodeBatch=1, prefillBatch=1, verifyWidth=2, draftTokens=1,
        acceptanceRate=.8, comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    drafted = servingLawPoint(
        record, card=Card.of("RTX-4090"), context=1024, outputTokens=256,
        decodeBatch=1, prefillBatch=1, verifyWidth=2, draftTokens=1,
        countDraft=True, acceptanceRate=.8,
        comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    assert (0 < verifyOnly["phases"]["decode"]["t_sol_s"]
            < drafted["phases"]["decode"]["t_sol_s"])
    # Omitting verifyWidth derives K + 1 from Speculation(draftTokens).s_verify.
    derivedPoint = servingLawPoint(
        record, card=Card.of("RTX-4090"), context=1024, outputTokens=256,
        decodeBatch=1, prefillBatch=1, draftTokens=1, countDraft=True,
        acceptanceRate=.8, comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    assert derivedPoint == drafted
    [[derivedGridPoint]] = servingLawPoints(
        record, card=Card.of("RTX-4090"), contexts=(1024,), decodeBatches=(1,),
        outputTokens=256, prefillBatches=1, draftTokens=1, countDraft=True,
        acceptanceRate=.8, comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    assert derivedGridPoint == drafted

    # Contradictory (verifyWidth, draftTokens) must raise ValueError at entry.
    with pytest.raises(ValueError, match="contradicts"):
        servingLawPoint(
            record, card=Card.of("RTX-4090"), context=1024, outputTokens=256,
            decodeBatch=1, prefillBatch=1, verifyWidth=1, draftTokens=3,
            acceptanceRate=.8, comm_latency_us=COMM_LATENCY_US_DEFAULT,
            launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    with pytest.raises(ValueError, match="contradicts"):
        servingLawPoint(
            record, card=Card.of("RTX-4090"), context=1024, outputTokens=256,
            decodeBatch=1, prefillBatch=1, verifyWidth=3, draftTokens=0,
            acceptanceRate=.8, comm_latency_us=COMM_LATENCY_US_DEFAULT,
            launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    with pytest.raises(ValueError, match="contradicts"):
        servingLawPoints(
            record, card=Card.of("RTX-4090"), contexts=(1024, 1024),
            decodeBatches=(1,), outputTokens=256, prefillBatches=1,
            verifyWidth=(2, 3), draftTokens=1, acceptanceRate=.8,
            comm_latency_us=COMM_LATENCY_US_DEFAULT,
            launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)

    # Passing only verifyWidth > 1 derives draftTokens via Speculation.verifying
    # and keeps effective_tokens_per_step (with acceptanceRate != 1) & formula consistent.
    fromVerifyOnly = servingLawPoint(
        record, card=Card.of("RTX-4090"), context=1024, outputTokens=256,
        decodeBatch=4, prefillBatch=1, verifyWidth=3, acceptanceRate=.8,
        comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    fromDraftOnly = servingLawPoint(
        record, card=Card.of("RTX-4090"), context=1024, outputTokens=256,
        decodeBatch=4, prefillBatch=1, draftTokens=2, acceptanceRate=.8,
        comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    assert fromVerifyOnly == fromDraftOnly
    binding = fromVerifyOnly["phases"]["decode"]["binding"]
    assert binding["s_verify"] == 3
    assert binding["speculative_draft_tokens"] == 2
    assert binding["acceptance_rate"] == pytest.approx(0.8)
    assert binding["effective_tokens_per_step"] == pytest.approx(4 * (1.0 + 0.8 * 2))
    assert binding["effective_tokens_formula"]["symbolic"] == "B × (1 + α·K)"

    # Per-context verifyWidth sequence derives matching per-context Speculation.
    [[plainCtx], [specCtx]] = servingLawPoints(
        record, card=Card.of("RTX-4090"), contexts=(1024, 1024),
        decodeBatches=(4,), outputTokens=256, prefillBatches=1,
        verifyWidth=(1, 3), acceptanceRate=.8,
        comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    assert plainCtx["phases"]["decode"]["binding"]["speculative_draft_tokens"] == 0
    assert plainCtx["phases"]["decode"]["binding"]["effective_tokens_per_step"] == pytest.approx(4.0)
    assert plainCtx["phases"]["decode"]["binding"]["effective_tokens_formula"]["symbolic"] == "B × 1"
    assert specCtx == fromDraftOnly


def test_draft_rows_enter_the_collective_sidecar(monkeypatch):
    """A draft term's collectives are facts of the phase it was summed into."""
    import types
    import backend.inference.sol_law as sol_law

    main = {"main": True}
    draft = {"draft": True}
    seen = []

    class Step:
        terms = ()

        def law(self, _name):
            return 0

        def term_laws(self, _name):
            return []

    monkeypatch.setattr(
        sol_law.StepSum, "of",
        lambda *rows, **_kwargs: Step())
    monkeypatch.setattr(
        sol_law.LawGraph, "of",
        lambda *_exprs: types.SimpleNamespace(to_json=dict))
    monkeypatch.setattr(
        sol_law, "_collectives",
        lambda rows: seen.append(tuple(rows)) or ())

    phase = sol_law._phase([main], draft_rows=[draft])
    assert phase["collectives"] == []
    assert seen == [(main, draft)]


@pytest.mark.parametrize("mode, forwards, width", [
    ("per_token", 3, 1),
    ("block_parallel", 1, 4),
])
def test_measure_point_tables_use_the_draft_mode(monkeypatch, mode, forwards, width):
    """A draft point and its public phase view follow the draft's mode."""
    import types
    from dataclasses import dataclass
    import backend.inference.sol_law as sol_law

    @dataclass
    class Preparation:
        draft: SpeculativeDraft
        s_verify: object

    draft = SpeculativeDraft(3, ("draft",), mode)
    preparation = Preparation(draft, draft.tokens_per_forward)
    base = {"phases": {"decode": {"speculative_draft": draft.to_wire()}}}
    seen_point = []

    class Domain:
        def refusals(self, point):
            seen_point.append(point)
            return []

    pending = types.SimpleNamespace(walk_of_rows={
        "per_op_timing_decode": types.SimpleNamespace(
            analysis=types.SimpleNamespace(domain=Domain()))})
    seen_phase = []

    fact = {"gpu_sku": "H100-SXM", "context": 1024,
            "max_decode_batch": 8, "beyond_max_context": False}
    monkeypatch.setattr(sol_law.Workload, "walked_as_number",
                        lambda *_args, **_kwargs: False)
    monkeypatch.setattr(sol_law, "_draftDomain", lambda _pending: Domain())
    monkeypatch.setattr(sol_law, "servedCapacity",
                        lambda *_args, **_kwargs: [fact])
    monkeypatch.setattr(sol_law, "max_batch_rung", lambda _value: 8)
    monkeypatch.setattr(sol_law, "point_served", lambda **_kwargs: True)
    monkeypatch.setattr(sol_law, "_point_rows",
                        lambda *_args, **_kwargs: {})
    monkeypatch.setattr(sol_law, "point_keys",
                        lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        sol_law, "point_measures",
        lambda _pending, _rows, _keyed, phase, **_kwargs:
            seen_phase.append(phase) or {"decode": {"measure": object()}})
    monkeypatch.setattr(sol_law.WalkDomain, "of",
                        lambda _dependencies: object())
    monkeypatch.setattr(sol_law, "_measurePointsToJson",
                        lambda _items: {})

    _measurePointTables(
        pending, preparation, base, [fact], None,
        outputTokens=256, cards=("H100-SXM",), contexts=(1024,),
        batchGrid=({"decode_batch_size": 8},))

    drafted = [phase for phase in seen_phase
               if "speculative_draft" in phase.get("decode", {})
               and phase["decode"]["speculative_draft"]["draft_tokens"] == 3]
    assert drafted
    view = drafted[-1]["decode"]["speculative_draft"]
    assert view["mode"] == mode
    assert view["forwards"] == forwards
    assert view["tokens_per_forward"] == width

    points = [point for point in seen_point
              if point.get("s_verify") == width]
    assert points

    seen_modes = []
    record = {"phases": {"decode": {
        "domain": {}, "draftDomain": {},
        "speculative_draft": {"mode": mode}}}}

    class DomainForCheck:
        def admit(self, _point):
            return None

    monkeypatch.setattr(sol_law.WalkDomain, "from_json",
                        lambda _value: DomainForCheck())
    monkeypatch.setattr(
        SpeculativeDraft, "forward_point",
        classmethod(lambda _cls, point, mode="per_token":
                    seen_modes.append(mode) or dict(point)))
    _checkPoint(record, "decode", {"s_verify": width}, countDraft=True)
    assert seen_modes == [mode]


def test_lifting_substitutes_card_symbols_without_ordering_extremum_arms():
    """A prefix law can hold nested `Max`/`Min` arms over `Cases`; replacing
    only its card symbols must not ask SymPy to order those arms."""
    snapshot_config(NESTED_EXTREMUM_MODEL)
    request = InferenceEstimateRequest(
        model_id=NESTED_EXTREMUM_MODEL,
        gpu_sku="H100-SXM",
        parallel=ParallelConfig(
            tp_attention=4, tp_dense_ffn=4, tp_moe_expert=4).to_dict(),
        precision={"canonical": AS_SHIPPED.canonical()},
        avg_input_tokens=1024,
        avg_output_tokens=256,
        selection_mode="theoretical_only",
    )
    record = servingLawRecord(
        resolve_estimate_environment(request), gpu_sku="H100-SXM",
        anchorContext=1024, outputTokens=256,
        parallel=ParallelConfig(
            tp_attention=4, tp_dense_ffn=4, tp_moe_expert=4),
        capacityCards=("H100-SXM",), capacityContexts=(1024,))
    graph = LawGraph.from_json(record["phases"]["prefill"]["law"])
    binding = cardBinding(
        record, Card.of("H100-SXM"), comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    answer = graph.evaluate({**binding, "B": 1, "s_input": 1024,
                             "s_output": 256, "s_prefix": 0, "s_verify": 1,
                             "rho": 1})
    assert 0 < answer["t_sol_s"] < 1


def test_measure_point_tables_skip_draft_rows_when_count_draft_is_false(
        monkeypatch):
    """When `countDraft` is False (target verify alone), `_measurePointTables`
    must not move or key `per_op_timing_draft` — `draftDomain` is only checked
    when `countDraft` is True, so moving draft rows on a target-only view
    crashes when the draft domain refuses that point (e.g. `Eq(B, 1)` on
    Qwen3.8-Flash-Next)."""
    from types import SimpleNamespace
    import backend.inference.sol_law as sol_law
    from backend.arch.eval.domain import Dependency, WalkDomain

    seen_bases = []
    seen_batches = []
    seen_keyed = []

    class _FakeWalk:
        def __init__(self, domain):
            self.analysis = SimpleNamespace(domain=domain)
            self.workload = None
            self.deployment = SimpleNamespace(gpu_sku="H100-SXM")
            self.model_id = "m"
            self.spec_hash = "h"

    decode_walk = _FakeWalk(WalkDomain())
    # Draft domain refuses B=1, s_verify=1 (the target-only point!).
    draft_walk = _FakeWalk(WalkDomain.of([Dependency("Eq(B, 1)", False)]))
    pending = SimpleNamespace(walk_of_rows={
        "per_op_timing_decode": decode_walk,
        "per_op_timing_draft": draft_walk,
    })
    prep = SimpleNamespace(
        draft=SimpleNamespace(stacks=("mtp",), mode="per_token"),
        s_verify=2,
    )
    base = {
        "phases": {"decode": {"speculative_draft": {"mode": "per_token"}}},
        "per_op_timing_decode": [{"uid": 1}],
        "per_op_timing_draft": [{"uid": 2}],
    }
    plain_cap = [{"gpu_sku": "H100-SXM", "context": 1024,
                  "max_decode_batch": 8, "beyond_max_context": False}]
    draft_cap = plain_cap

    monkeypatch.setattr(sol_law, "SPEC_DRAFT_TOKENS", (1,))
    monkeypatch.setattr(sol_law, "replace",
                        lambda obj, **kw: SimpleNamespace(**{**vars(obj), **kw}))

    def fake_point_rows(point_base, _prep, batches, _pending, _pt, **_kw):
        seen_bases.append(sorted(point_base))
        seen_batches.append(sorted(batches))
        if "per_op_timing_draft" in point_base and batches.get("per_op_timing_draft") == 1:
            raise AssertionError("draft rows touched at refused B=1")
        return {k: list(v) for k, v in point_base.items()}

    monkeypatch.setattr(sol_law, "_point_rows", fake_point_rows)
    monkeypatch.setattr(
        sol_law, "point_keys",
        lambda _a, rows, *_rest, **_kw: (
            seen_keyed.append(len(rows))
            or [SimpleNamespace(dispatch_domain=WalkDomain()) for _ in rows]))
    monkeypatch.setattr(
        sol_law, "point_measures",
        lambda *_a, **_kw: {})

    _tables, outside, _dom = sol_law._measurePointTables(
        pending, prep, base, plain_cap, draft_cap,
        outputTokens=256, cards=("H100-SXM",), contexts=(1024,),
        batchGrid=({"key": "b1", "decode_batch_size": 1},))
    # Target-only views (k=0 and k=1, countDraft=False) at both B=1 and B=8
    # ran without touching draft; drafted view (k=1, countDraft=True) skipped
    # B=1 into `outside` and ran B=8 with both decode and draft.
    assert seen_bases == [
        ["per_op_timing_decode"],
        ["per_op_timing_decode"],
        ["per_op_timing_decode"],
        ["per_op_timing_decode"],
        ["per_op_timing_decode", "per_op_timing_draft"],
    ]
    assert seen_batches == seen_bases
    # The drafted view (k=1, countDraft=True) was cleanly recorded in `outside`.
    assert any(entry[0] == sol_law.measureView(1, True) and entry[2] == 1
               for entry in outside)


def test_draft_forwards_uses_one_forward_for_block_parallel_and_k_for_per_token():
    """A `block_parallel` draft runs 1 wide forward (internal `step_loop`
    rows scale by `s_verify - 1`), whereas `per_token` runs `K` forwards."""
    import backend.inference.sol_law as sol_law
    from backend.inference.phases import Speculation

    per_token = {"speculative": True,
                 "phases": {"decode": {"draftMode": "per_token"}}}
    block_parallel = {"speculative": True,
                      "phases": {"decode": {"draftMode": "block_parallel"}}}
    spec_k7 = Speculation(7, count_draft=True)
    spec_plain = Speculation(7, count_draft=False)
    assert sol_law._draftForwards(per_token, spec_k7) == 7
    assert sol_law._draftForwards(block_parallel, spec_k7) == 1
    assert sol_law._draftForwards(block_parallel, spec_plain) == 0


def test_draft_mode_is_fail_closed_for_unknown_and_missing_modes():
    """A serialized serving-law record that claims a speculative draft must
    state one of the two execution shapes. An unknown mode, or no mode at all,
    is refused instead of silently falling back to per-token."""
    import backend.inference.sol_law as sol_law
    from backend.inference.phases import Speculation

    speculation = Speculation(7, count_draft=True)
    unknown = {
        "speculative": True,
        "phases": {"decode": {"draftMode": "block-parallel"}},
    }
    missing = {
        "speculative": True,
        "phases": {"decode": {}},
    }
    with pytest.raises(ValueError, match="unknown draft mode"):
        sol_law._draftForwards(unknown, speculation)
    with pytest.raises(ValueError, match="states no draft mode"):
        sol_law._draftForwards(missing, speculation)


def test_serving_law_record_schema_names_the_new_draft_and_step_repeat_contract():
    """`draftMode` and dynamic step repeats are record vocabulary, not an
    incidental payload field: the record schema moves with them so an old
    artifact cannot be read as if it had stated the new contract."""
    from backend.inference.sol_data import walkRecordSchema

    assert walkRecordSchema == "serving-law-v19"
