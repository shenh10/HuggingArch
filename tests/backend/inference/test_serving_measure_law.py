"""A serving-law record owns the measured row keys, not just SOL times."""
from __future__ import annotations

import copy
import json
import math
import time
import zlib
from typing import Any

import pytest
from dataclasses import replace

from backend.api._models import InferenceEstimateRequest
from backend.api.estimate_env import resolve_estimate_environment
from backend.api.gallery_frontier import (
    _GALLERY_PRECISION, _layout_law,
)
import backend.api.gallery_frontier as gallery
from backend.inference.batch_sweep import _measured_formula_weight, measure_points
from backend.inference.capacity import estimate_pending
from backend.inference.card import Card
from backend.inference.parallel_config import ParallelConfig
from backend.inference.parallel_sweep import environment_cards
from backend.inference.sweep_grid import (
    FRONTIER_BATCH_GRID,
    SPEC_DRAFT_TOKENS,
    GALLERY_SEQ_LENS,
)
from backend.inference.serving_view import servingLawPointView
from backend.measure.measured import (
    blend,
    Folded, MEASURED, MISSING, PointMeasure, key_label,
)
from backend.inference.defaults import (COMM_LATENCY_US_DEFAULT,
                                       LAUNCH_FLOOR_US_DEFAULT)
from backend.inference.capacity import max_batch_rung
from backend.inference.sol_law import (
    FloorCard,
    LawGraph,
    cardBinding,
    measureView,
    servingMeasureMatrix,
    servingMeasurePoint,
    servingLawPoint,
    servingLawRecord,
)
from tests.snapshots import snapshot_config
from tests.sweep_parity import FixtureBench

MODEL = "Qwen/Qwen3-30B-A3B"
PARALLEL = ParallelConfig(tp_attention=2, tp_dense_ffn=2, ep_moe=2)
LONG_CASES = [
    (MODEL, PARALLEL),
    ("deepseek-ai/DeepSeek-V4.1-Flash",
     ParallelConfig(ep_moe=8, dp_attention=8)),
]


def request(gpu: str) -> InferenceEstimateRequest:
    return InferenceEstimateRequest(
        model_id=MODEL, gpu_sku=gpu, avg_input_tokens=1024,
        avg_output_tokens=256, parallel=PARALLEL.to_dict(),
        framework="vllm", selection_mode="theoretical_only")


def same(got, want, path="point"):
    """Whole public shape: same keys, non-numbers equal, numbers to 1e-12."""
    if isinstance(got, dict):
        assert set(got) == set(want), f"{path}: {sorted(got)} != {sorted(want)}"
        for key in got:
            same(got[key], want[key], f"{path}.{key}")
        return
    if isinstance(got, (int, float)) and not isinstance(got, bool):
        assert math.isclose(got, want, rel_tol=1e-12, abs_tol=0), path
    else:
        assert got == want, path


def without_anomaly_numbers(measure: dict[str, Any]) -> dict[str, Any]:
    """The pool's lookup semantics: anomaly numerators are not selection facts."""
    point = PointMeasure.from_json(measure["measure"])
    point = replace(point, inputs=tuple(
        None if value is None else {
            "anchor": value.get("anchor"),
            "dispatch": value.get("dispatch"),
        } for value in point.inputs), aggregation_ids=(), sol=())
    return {**measure, "measure": point.to_json(),
            **({"terms": []} if "terms" in measure else {})}


def _reference_fold(measure: PointMeasure, select):
    """The former product fold, kept only as this file's oracle."""
    rows = []
    times = []
    for i, key in enumerate(measure.keys):
        if measure.formula.zero_cost[i]:
            rows.append((MEASURED, 0.0, measure.labels[i], measure.reasons[i]))
            times.append(0.0)
            continue
        if key is None:
            rows.append((measure.unkeyed[i], None, measure.labels[i],
                         measure.reasons[i] or None))
            times.append(None)
            continue
        context = (measure.contexts[i] if measure.contexts
                   else measure.context)
        t, state, detail = select(
            key, context, measure.labels[i],
            measure.inputs[i] if measure.inputs else None)
        if t is None:
            rows.append((state, None, key_label(key), None))
            times.append(None)
            continue
        rows.append((MEASURED, float(t) * measure.launches[i],
                     key_label(key), detail))
        times.append(float(t))
    return Folded(measure, tuple(rows), tuple(times))


def _oracle_select(key, _context, label, _read):
    checksum = zlib.crc32(key.signature.encode()) + len(label)
    if checksum % 3:
        return checksum % 97 / 1e6 + 0.0001, MEASURED, {
            "source": "oracle", "source_badge": {"cross_check": "passed"},
            "utilization": {}}
    return None, MISSING, None


_STRUCTURAL_TERMS = {}


def _structural_terms(measure: PointMeasure) -> tuple[int, ...]:
    """The formula's weighted terms, including a draft's forwards share."""
    key = (measure.formula.text, len(measure.formula.zero_cost))
    if key not in _STRUCTURAL_TERMS:
        _STRUCTURAL_TERMS[key] = tuple(
            term for term, zero in enumerate(measure.formula.zero_cost)
            if not zero and float(_measured_formula_weight(
                measure.formula, term, len(measure.formula.zero_cost))) != 1.0)
    return _STRUCTURAL_TERMS[key]


def oracle(gpu: str):
    snapshot_config(MODEL)
    environment = resolve_estimate_environment(request(gpu))
    record = servingLawRecord(
        environment, gpu_sku=gpu, anchorContext=1024, outputTokens=256,
        parallel=PARALLEL, capacityCards=(gpu,), capacityContexts=(1024,))
    pool = servingLawPointView(servingLawPoint(
        record, card=Card.of(gpu), context=1024, outputTokens=256,
        decodeBatch=16, prefillBatch=1, comm_latency_us=2,
        launch_floor_us=1))
    poolMeasure = servingMeasurePoint(
        record, card=Card.of(gpu), context=1024, batch=16)

    pending = estimate_pending(**resolve_estimate_environment(
        request(gpu).model_copy(update={"decode_batch_size": 16})))
    direct = pending.finish()
    directMeasures = pending.measures(direct)

    # Before the fold, the PointMeasure itself is byte-for-byte the same fact.
    assert without_anomaly_numbers(poolMeasure) == without_anomaly_numbers(
        directMeasures["decode"])
    poolItem = {"sol": copy.deepcopy(pool), "measures": {"decode": poolMeasure}}
    directItem = {"sol": servingLawPointView(direct),
                  "measures": {"decode": directMeasures["decode"]}}
    with FixtureBench() as bench:
        measure_points(
            [poolItem, directItem], selection_mode="latest",
            measurement_scope=bench.scope)
    # The partial track is the one fact the two read differently: the
    # direct walk blends its rows' SOL, the pool point leaves it to a
    # reader's floors (`test_pool_partial_is_a_direct_walk_s_at_every_k`).
    for item in (poolItem, directItem):
        decode = item["sol"]["phases"]["decode"]
        decode.pop("t_partial_s")
        decode.pop("partial_measured_share")
        decode["throughput"].pop("partial")
    same(poolItem["sol"], directItem["sol"])
    return record


def test_pool_measured_points_match_a_direct_walk_on_two_card_environments():
    for gpu in ("H100-SXM", "B200"):
        record = oracle(gpu)
        assert record["schema"] == gallery.walkRecordSchema
        assert "measurePoints" in record["phases"]["decode"]


def _point_request(model: str, gpu: str, parallel: ParallelConfig,
                    batch: int, *, draft_tokens: int = 0,
                    count_draft: bool = True) -> InferenceEstimateRequest:
    return InferenceEstimateRequest(
        model_id=model, gpu_sku=gpu, avg_input_tokens=1024,
        avg_output_tokens=256, parallel=parallel.to_dict(),
        decode_batch_size=batch, framework="vllm",
        speculative_draft_tokens=draft_tokens,
        speculative_draft=("recursive" if draft_tokens and count_draft
                           else None),
        selection_mode="theoretical_only")


def _direct_measure(model: str, gpu: str, parallel: ParallelConfig,
                    batch: int, *, draft_tokens: int = 0,
                    count_draft: bool = True) -> dict[str, Any]:
    pending = estimate_pending(**resolve_estimate_environment(
        _point_request(model, gpu, parallel, batch,
                       draft_tokens=draft_tokens, count_draft=count_draft)))
    result = pending.finish()
    return pending.measures(result)["decode"]


def test_a_stored_k1_measure_is_the_direct_speculative_walk():
    """One public K=1 point, both ways it is counted: the record table and a
    direct estimate state the same verify + draft `PointMeasure`, and the
    same verify-alone one, not two key derivations."""
    model = "Qwen/Qwen3.5-35B-A3B"
    parallel = ParallelConfig()
    snapshot_config(model)
    request = _point_request(model, "H100-SXM", parallel, 1,
                             draft_tokens=1)
    record = servingLawRecord(
        resolve_estimate_environment(request), gpu_sku="H100-SXM",
        anchorContext=1024, outputTokens=256, parallel=parallel,
        capacityCards=("H100-SXM",), capacityContexts=(1024,),
        measureContexts=(1024,), measureBatchGrid=[{"decode_batch_size": 1}])
    through_json = json.loads(json.dumps(record))
    assert through_json["schema"] == gallery.walkRecordSchema
    assert through_json["phases"]["decode"]["draftMode"] == "per_token"
    from backend.inference.phases import Speculation
    import backend.inference.sol_law as sol_law
    assert sol_law._draftForwards(
        through_json, Speculation(1, count_draft=True)) == 1
    old_schema = {**through_json, "schema": "serving-law-v18"}
    assert not gallery._speculates(old_schema)
    # A speculating walk: plain decode (no dispatch question of Qwen3.5 on
    # vLLM holds there) and every K both ways — one table per view.
    tables = record["phases"]["decode"]["measurePoints"]["views"]
    assert set(tables) == {measureView(0, False)} | {
        measureView(k, count) for k in SPEC_DRAFT_TOKENS
        for count in (False, True)}
    for view, table in tables.items():
        assert table["schema"] == "measure-points-v9"
        assert {measureView(point["draftTokens"], point["countDraft"])
                for point in table["points"]} == {view}
    for count_draft in (True, False):
        stored = servingMeasurePoint(
            record, card=Card.of("H100-SXM"), context=1024, batch=1,
            draft_tokens=1, count_draft=count_draft)
        direct = _direct_measure(model, "H100-SXM", parallel, 1,
                                 draft_tokens=1, count_draft=count_draft)
        assert (PointMeasure.from_json(stored["measure"])
                == PointMeasure.from_json(
                    without_anomaly_numbers(direct)["measure"])), count_draft


def test_a_stored_measure_point_survives_json_and_the_matrix_fold():
    """The PR gate's one representative: a record's concrete measure point
    survives JSON, folds through the matrix road, restamps, and equals the
    direct estimate's `PointMeasure` at that point."""
    model, parallel = LONG_CASES[0]
    gpu = "H100-SXM"
    snapshot_config(model)
    request = _point_request(model, gpu, parallel, 1)
    record = servingLawRecord(
        resolve_estimate_environment(request), gpu_sku=gpu,
        anchorContext=1024, outputTokens=256, parallel=parallel,
        capacityCards=(gpu,), capacityContexts=(1024,),
        measureContexts=(1024,), measureBatchGrid=[{"decode_batch_size": 1}])
    throughJson = json.loads(json.dumps(record))
    tables = throughJson["phases"]["decode"]["measurePoints"]["views"]
    # A walk's table names no card; a reader stamps its own.
    assert all("gpu" not in point for table in tables.values()
               for point in table["points"])
    assert gpu not in json.dumps(tables)
    # A plain walk is read at plain decode alone; a drafted one at K both
    # ways too.
    views = [(0, False)] + (
        [(1, False), (1, True)] if record.get("speculative") else [])
    wanted = [(1024, 1, k, count) for k, count in views]
    assert set(wanted) <= {
        (int(point["context"]), int(point["batch"]),
         int(point["draftTokens"]), bool(point["countDraft"]))
        for table in tables.values() for point in table["points"]}

    rows = []
    for want in wanted:
        matrix = servingMeasureMatrix(throughJson, card=Card.of(gpu),
                                      points=[want])
        rows += [(key, matrix.fold(_oracle_select)[row])
                 for key, row in matrix.point_rows.items()]
    for point_key, got in rows:
        measure = PointMeasure.from_json(servingMeasurePoint(
            throughJson, card=Card.of(gpu), context=point_key[0],
            batch=point_key[1], draft_tokens=point_key[2],
            count_draft=point_key[3])["measure"])
        reference = _reference_fold(measure, _oracle_select)
        assert reference.track == got.track, point_key
        assert reference.rows == got.rows, point_key
    assert "error" not in gallery._restamp_layout(throughJson, gpu, parallel)
    for k, count in views:
        stored = servingMeasurePoint(throughJson, card=Card.of(gpu),
                                     context=1024, batch=1,
                                     draft_tokens=k, count_draft=count)
        direct = _direct_measure(model, gpu, parallel, 1, draft_tokens=k,
                                 count_draft=count)
        assert (PointMeasure.from_json(stored["measure"])
                == PointMeasure.from_json(
                    without_anomaly_numbers(direct)["measure"])), (k, count)


@pytest.mark.regression
def test_stored_measure_points_are_point_keys_after_json():
    """A v6 record's concrete keys survive JSON and equal the plan road.

    The record is walked for the cards of H100-SXM's environment
    (`environment_cards`) and names none of them; the checked point is read
    on one, so this also pins the GPU field of every stored physical key. The direct side is an estimate's own
    `PendingEstimate.measures`, which asks `point_keys` at that point.
    """
    for model, parallel in LONG_CASES:
        snapshot_config(model)
        cards = environment_cards("H100-SXM")
        record = gallery._layout_laws(
            (model, cards, 0.9, _GALLERY_PRECISION.canonical(),
             parallel.to_dict()))
        assert record.get("schema") == gallery.walkRecordSchema, (model, record)
        throughJson = json.loads(json.dumps(record))
        # One law at a speculative width, or plain decode at width 1 with
        # the speculating walk beside it (`_layout_laws`).
        speculating = throughJson.get("speculating", throughJson)
        assert speculating.get("schema") == gallery.walkRecordSchema, (
            model, speculating)
        for law in {id(throughJson): throughJson,
                    id(speculating): speculating}.values():
            _check_stored_points(model, cards, record, law)
        for sku in cards:
            priced = gallery._restamp_layout(throughJson, sku, parallel)
            assert "error" not in priced, (model, sku, priced)
            assert not priced["draft_errors"], (model, sku, priced)
        gpu = cards[0]
        started = time.monotonic()
        stored = servingMeasurePoint(
            throughJson, card=Card.of(gpu), context=1024, batch=1)
        elapsed = time.monotonic() - started
        matrix = servingMeasureMatrix(
            throughJson, card=Card.of(gpu), points=[(1024, 1, 0, False)])
        assert matrix.point_rows[(1024, 1, 0, False)] == 0
        direct = _direct_measure(model, gpu, parallel, 1)
        assert (PointMeasure.from_json(stored["measure"])
                == PointMeasure.from_json(
                    without_anomaly_numbers(direct)["measure"])), model
        assert stored["terms"] == []
        assert elapsed < 0.05, (model, elapsed)
        for count in (False, True) if speculating["speculative"] else (False,):
            stored = servingMeasurePoint(
                speculating, card=Card.of(gpu), context=1024, batch=1,
                draft_tokens=1, count_draft=count)
            direct = _direct_measure(model, gpu, parallel, 1,
                                     draft_tokens=1, count_draft=count)
            assert (PointMeasure.from_json(stored["measure"])
                    == PointMeasure.from_json(
                        without_anomaly_numbers(direct)["measure"])), (
                model, count)


def _check_stored_points(model, cards, record, law):
    """One walk's measure tables: every public point it answers is stored
    (plain decode; at a speculative width every K both ways too, each but
    where the walk's domain leaves the point out), names no
    card, and folds on every card it was walked for as its own stored
    `PointMeasure` does."""
    from backend.arch.eval.domain import WalkDomain
    plain = int(law["verifyWidth"]) == 1
    domain = WalkDomain.from_json(law["phases"]["decode"]["domain"])
    drafted = domain.meet(
        WalkDomain.from_json(law["phases"]["decode"]["draftDomain"]))
    tables = law["phases"]["decode"]["measurePoints"]["views"]
    assert all("gpu" not in point for table in tables.values()
               for point in table["points"])
    assert not any(card in json.dumps(tables) for card in cards)
    publicPoints = {(int(point["context"]), int(point["batch"]),
                     int(point["draftTokens"]), bool(point["countDraft"]))
                    for table in tables.values() for point in table["points"]}
    views = [(0, False)] + ([] if plain else
                            [(k, False) for k in SPEC_DRAFT_TOKENS]
                            + ([(k, True) for k in SPEC_DRAFT_TOKENS]
                               if law["speculative"] else []))
    assert {(k, c) for _ctx, _b, k, c in publicPoints} == set(views), model
    for fact in record["cards"]["capacity"]:
        if int(fact["context"]) not in GALLERY_SEQ_LENS:
            continue
        expected = set()
        for k, count in views:
            facts = ((law["cards"].get("draft_capacity") or []) if count
                     else [fact])
            ceiling = next(
                (int(item.get("max_decode_batch") or 0) for item in facts
                 if item["gpu_sku"] == fact["gpu_sku"]
                 and int(item["context"]) == int(fact["context"])
                 and not item.get("infeasibility_reason")
                 and not item.get("beyond_max_context")), 0)
            if ceiling <= 0:
                continue
            # The `max` public point is the rung (`max_batch_rung`,
            # docs/sweep_card_class.md §2.C): the stored table's max point is
            # the rung the panels draw, the exact ceiling a capacity fact.
            batches = {int(item["decode_batch_size"])
                       for item in FRONTIER_BATCH_GRID
                       if item["decode_batch_size"] is not None
                       and int(item["decode_batch_size"]) <= ceiling}
            batches.add(max_batch_rung(ceiling))
            expected |= {
                (int(fact["context"]), batch, k, count) for batch in batches
                if (drafted if count else domain).admits({
                    "B": batch, "s_input": int(fact["context"]),
                    "s_output": 256, "s_prefix": 0, "s_verify": k + 1,
                    "rho": 1})}
        missing = expected - publicPoints
        assert not missing, (model, fact["gpu_sku"], fact["context"],
                             sorted(missing))
    byView: dict = {}
    for point in sorted(publicPoints):
        byView.setdefault(point[2:], []).append(point)
    for sku, points in ((sku, points) for sku in cards
                        for points in byView.values()):
        matrix = servingMeasureMatrix(law, card=Card.of(sku), points=points)
        matrixFolds = matrix.fold(_oracle_select)
        for (context, batch, draft_tokens, count_draft), row in (
                matrix.point_rows.items()):
            measure = PointMeasure.from_json(servingMeasurePoint(
                law, card=Card.of(sku), context=context, batch=batch,
                draft_tokens=draft_tokens, count_draft=count_draft)["measure"])
            reference = _reference_fold(measure, _oracle_select)
            got = matrixFolds[row]
            where = (model, sku, context, batch, draft_tokens, count_draft)
            assert reference.track == got.track, where
            assert reference.rows == got.rows, where
            if reference.track.total_s is None:
                assert got.total != got.total
            else:
                assert math.isclose(
                    got.total, reference.track.total_s, rel_tol=1e-12), where
            structural = _structural_terms(measure)
            want = reference.subtotal(structural)
            gotShare = got.subtotal(structural)
            if want is None or gotShare is None:
                assert want is None and gotShare is None
            else:
                assert math.isclose(
                    gotShare, want, rel_tol=1e-12), (*where, structural)


def test_offline_serving_projection_never_asks_point_keys(monkeypatch):
    """Drawing SOL from a v6 record is offline: it reads no measurement key."""
    import backend.api.gallery_frontier as gallery
    import backend.inference.calibration_overlay as overlay
    import backend.inference.sol_law as law

    snapshot_config(MODEL)
    record = _layout_law((MODEL, ["H100-SXM"], 0.9,
                          _GALLERY_PRECISION.canonical(),
                          PARALLEL.to_dict()))
    assert record.get("schema") == gallery.walkRecordSchema, record
    for module, name in ((law, "point_keys"), (overlay, "point_keys")):
        monkeypatch.setattr(
            module, name,
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("point_keys called")))
    out = gallery._restamp_layout(
        json.loads(json.dumps(record)), "H100-SXM", PARALLEL)
    assert out["theory"]


MTP_MODEL = "XiaomiMiMo/MiMo-7B-RL"
MTP_PARALLEL = ParallelConfig(tp_attention=2, tp_dense_ffn=2)


def _gemmMissing(key):
    return "missing" if key.signature == "gemm" else "measured"


@pytest.mark.parametrize("draftTokens,walk,countDraft", [
    (3, "draft", True), (3, "draft", False), (3, "verify", False),
    (0, "plain", False)])
def test_pool_partial_is_a_direct_walk_s_at_every_k(draftTokens, walk,
                                                    countDraft):
    """The partial track by two roads at one point: the pool's (the record's
    stored lookups at K, folded, then the measured terms priced off the
    step's per-term floor form, `FloorForm.terms_at`, and blended,
    `auto_sweep.blend`) and a direct estimate's (its own walk at K, the
    measure's per-term SOL, `MatrixFold.partial`). Only gemm is missing, so
    the blend is genuinely mixed. The record is walked as the Gallery walks
    it — plain decode at width 1 (`plain`), or speculating, with the MTP
    draft (`draft`) or without (`verify`); a K step is read with the draft
    counted or the verify alone, a draft record's draft terms then weighted
    0."""
    gpu, context, batch = "H100-SXM", 1024, 8
    snapshot_config(MTP_MODEL)
    spec = {
        "plain": {},
        "verify": {"speculative_draft_tokens": 1, "acceptance_rate": 0.7},
        "draft": {"speculative_draft_tokens": 1,
                  "speculative_draft": "recursive", "acceptance_rate": 0.7},
    }[walk]
    base = InferenceEstimateRequest(
        model_id=MTP_MODEL, gpu_sku=gpu, avg_input_tokens=context,
        avg_output_tokens=256, parallel=MTP_PARALLEL.to_dict(),
        framework="vllm", selection_mode="theoretical_only")
    record = servingLawRecord(
        resolve_estimate_environment(base.model_copy(update=spec)),
        gpu_sku=gpu, anchorContext=context, outputTokens=256,
        parallel=MTP_PARALLEL, capacityCards=(gpu,),
        capacityContexts=(context,), measureContexts=(context,),
        measureBatchGrid=[{"decode_batch_size": batch}])
    pool = servingLawPointView(servingLawPoint(
        record, card=Card.of(gpu), context=context, outputTokens=256,
        decodeBatch=batch, prefillBatch=1, verifyWidth=draftTokens + 1,
        draftTokens=draftTokens, countDraft=countDraft, acceptanceRate=0.7,
        comm_latency_us=COMM_LATENCY_US_DEFAULT,
        launch_floor_us=LAUNCH_FLOOR_US_DEFAULT))
    poolMeasure = servingMeasurePoint(
        record, card=Card.of(gpu), context=context, batch=batch,
        draft_tokens=draftTokens, count_draft=countDraft)
    pending = estimate_pending(**resolve_estimate_environment(
        base.model_copy(update={
            "decode_batch_size": batch,
            **({"speculative_draft_tokens": draftTokens,
                "acceptance_rate": 0.7} if draftTokens else {}),
            **({"speculative_draft": "recursive"} if countDraft else {})})))
    direct = pending.finish()
    poolItem = {"sol": copy.deepcopy(pool), "measures": {"decode": poolMeasure}}
    directItem = {"sol": servingLawPointView(direct),
                  "measures": {"decode": pending.measures(direct)["decode"]}}
    with FixtureBench(_gemmMissing) as bench:
        measure_points([poolItem, directItem], selection_mode="envelope",
                       measurement_scope=bench.scope, blend_terms=True)
    poolDecode = poolItem["sol"]["phases"]["decode"]
    directDecode = directItem["sol"]["phases"]["decode"]
    assert poolDecode["t_partial_s"] is None  # the pool blends at the reader
    assert poolDecode["measured_terms"] == directDecode["measured_terms"]
    assert poolDecode["measured_part_s"] == pytest.approx(
        directDecode["measured_part_s"], rel=1e-12)

    graph = LawGraph.from_json(record["phases"]["decode"]["law"])
    floorCard = FloorCard.of(record, Card.of(gpu),
                             comm_latency_us=COMM_LATENCY_US_DEFAULT,
                             launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)
    point = {**cardBinding(record, Card.of(gpu),
                           comm_latency_us=COMM_LATENCY_US_DEFAULT,
                           launch_floor_us=LAUNCH_FLOOR_US_DEFAULT),
             "B": batch, "s_input": context, "s_output": 256, "s_prefix": 0,
             "s_verify": draftTokens + 1,
             "draft_forwards": draftTokens if countDraft else 0, "rho": 1}
    form = graph.floorForm(point, floorCard)
    assert form.at(*floorCard.floors_s) == pytest.approx(
        directDecode["t_sol_s"], rel=1e-9)
    blended = blend(
        form.at(*floorCard.floors_s),
        form.terms_at(*floorCard.floors_s, poolDecode["measured_terms"]),
        poolDecode["measured_part_s"])
    assert 0 < directDecode["partial_measured_share"] < 1
    assert blended["t_s"] == pytest.approx(directDecode["t_partial_s"], rel=1e-9)
    assert blended["measured_share"] == pytest.approx(
        directDecode["partial_measured_share"], rel=1e-9)


def test_a_law_is_read_only_at_the_points_its_walk_answers():
    """A walk at verify width 1 took the width as the number: no law of it
    reads another width. A walk at a speculative width reads plain decode
    too, where no dispatch question it could not decide holds there (MiMo
    on vLLM asks none) — the questions are the gate, not the width."""
    gpu, context = "H100-SXM", 1024
    snapshot_config(MTP_MODEL)
    base = InferenceEstimateRequest(
        model_id=MTP_MODEL, gpu_sku=gpu, avg_input_tokens=context,
        avg_output_tokens=256, parallel=MTP_PARALLEL.to_dict(),
        framework="vllm", selection_mode="theoretical_only")

    def law(update):
        return servingLawRecord(
            resolve_estimate_environment(base.model_copy(update=update)),
            gpu_sku=gpu, anchorContext=context, outputTokens=256,
            parallel=MTP_PARALLEL, capacityCards=(gpu,),
            capacityContexts=(context,), measureContexts=(context,),
            measureBatchGrid=[{"decode_batch_size": 1}])

    def at(record, width):
        return servingLawPoint(
            record, card=Card.of(gpu), context=context, outputTokens=256,
            decodeBatch=1, verifyWidth=width, draftTokens=width - 1,
            comm_latency_us=COMM_LATENCY_US_DEFAULT,
            launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)

    plain = law({})
    with pytest.raises(ValueError, match="another walk"):
        at(plain, 2)
    speculating = law({"speculative_draft_tokens": 1, "acceptance_rate": 0.7})
    assert speculating["phases"]["decode"]["domain"] == []
    assert (at(speculating, 1)["phases"]["decode"]["t_sol_s"]
            == pytest.approx(at(plain, 1)["phases"]["decode"]["t_sol_s"],
                             rel=1e-12))


def test_a_gallery_layout_is_one_walk_unless_its_questions_ask_another():
    """A Gallery layout is one walk at a speculative width (the symbol),
    plain decode and every K read off it, when no dispatch question it left
    leaves out a plain-decode point — Qwen3-30B-A3B on vLLM asks
    none, so no second walk."""
    snapshot_config(MODEL)
    record = gallery._layout_laws((MODEL, ["H100-SXM"], 0.9,
                                   _GALLERY_PRECISION.canonical(),
                                   PARALLEL.to_dict()))
    assert record["verifyWidth"] == 2
    assert "speculating" not in record
    assert record["phases"]["decode"]["domain"] == []
    assert not record["speculative"]  # no MTP stack


KDA_MODEL = "moonshotai/Kimi-K3"
KDA_PARALLEL = ParallelConfig(tp_attention=8, tp_dense_ffn=8, ep_moe=64,
                              dp_attention=8)


@pytest.mark.regression          # two Kimi-K3 walks and a direct one, ~6 min
def test_gallery_plain_decode_keeps_the_kernels_bound_at_width_one():
    """vLLM runs Kimi-K3's whole-mixer decode kernel (`fused_kda_decode`,
    `dims: {n_verify: [1]}`) only without speculation. Its speculating walk
    takes `s_verify = 1` as false, so the Gallery walks plain
    decode at width 1 beside it: that point states the same `PointMeasure`
    as a direct estimate at width 1 — the kernel included — and the
    speculating walk does not have it."""
    gpu = "H100-SXM"
    snapshot_config(KDA_MODEL)
    record = json.loads(json.dumps(gallery._layout_laws(
        (KDA_MODEL, [gpu], 0.9, _GALLERY_PRECISION.canonical(),
         KDA_PARALLEL.to_dict()))))

    def signatures(law, k):
        measure = PointMeasure.from_json(servingMeasurePoint(
            law, card=Card.of(gpu), context=1024, batch=1,
            draft_tokens=k)["measure"])
        return measure, {key.signature for key in measure.keys
                         if key is not None}

    assert record["speculating"]["phases"]["decode"]["domain"] == [
        ["Eq(s_verify, 1)", False]]
    plain, plainOps = signatures(record, 0)
    assert "fused_kda_decode" in plainOps
    _spec, specOps = signatures(record["speculating"], 1)
    assert "fused_kda_decode" not in specOps
    direct = _direct_measure(KDA_MODEL, gpu, KDA_PARALLEL, 1)
    assert plain == PointMeasure.from_json(
        without_anomaly_numbers(direct)["measure"])


#: Gallery models whose speculating walk answers plain decode itself (its
#: domain leaves no plain point out). First: a KDA model whose
#: `n_verify`-gated kernels this deployment does not dispatch — the main
#: road, where a missed dependency would show.
_ONE_WALK_CASES = [
    ("zai-org/GLM-5.3-Flash",
     ParallelConfig(tp_attention=8, tp_dense_ffn=8, tp_moe_expert=8)),
    ("meta-llama/Llama-3.2-3B", ParallelConfig()),
    ("XiaomiMiMo/MiMo-7B-RL", ParallelConfig()),
    ("Qwen/Qwen3.5-35B-A3B", ParallelConfig()),
    ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", ParallelConfig()),
    ("Qwen/Qwen3-30B-A3B", ParallelConfig(tp_attention=2, tp_dense_ffn=2,
                                          ep_moe=2)),
]


@pytest.mark.regression          # two walks per model
@pytest.mark.parametrize("model,parallel", _ONE_WALK_CASES)
def test_a_speculating_walk_read_at_width_one_is_the_width_one_walk(
        model, parallel):
    """Plain decode read off the Gallery's speculating walk (`_layout_laws`)
    and a walk at verify width 1 (`_layout_law`) are the same step: the same
    stored `PointMeasure` — every keyed op in order, its shape and dtype, the
    Kernel Bench key — and the same SOL time, at every public plain point
    the speculating walk's domain admits."""
    gpu = "H100-SXM"
    snapshot_config(model)
    item = (model, [gpu], 0.9, _GALLERY_PRECISION.canonical(),
            parallel.to_dict())
    speculating = gallery._layout_laws(item)
    assert "speculating" not in speculating, model   # one walk answers it
    assert int(speculating["verifyWidth"]) > 1
    plain = _layout_law(item)
    assert int(plain["verifyWidth"]) == 1
    compared = 0
    for point in plain["phases"]["decode"]["measurePoints"]["views"][
            measureView(0, False)]["points"]:
        context, batch = int(point["context"]), int(point["batch"])
        a = servingMeasurePoint(speculating, card=Card.of(gpu),
                                context=context, batch=batch)
        b = servingMeasurePoint(plain, card=Card.of(gpu), context=context,
                                batch=batch)
        assert (PointMeasure.from_json(a["measure"])
                == PointMeasure.from_json(b["measure"])), (model, point)
        timed = [servingLawPoint(
            law, card=Card.of(gpu), context=context, outputTokens=256,
            decodeBatch=batch, prefillBatch=1,
            comm_latency_us=COMM_LATENCY_US_DEFAULT,
            launch_floor_us=LAUNCH_FLOOR_US_DEFAULT)["phases"]["decode"][
                "t_sol_s"] for law in (speculating, plain)]
        assert timed[0] == pytest.approx(timed[1], rel=1e-9), (model, point)
        compared += 1
    assert compared, model
