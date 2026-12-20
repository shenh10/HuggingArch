"""Cohesive step-pricing policy value objects (`PricingPolicy`, `RooflineFloors`,
`OverlapPolicy`) and end-to-end propagation across API and inference layers.
"""
from __future__ import annotations

import pytest

from backend.api._models import InferenceEstimateRequest
from backend.api.gallery_frontier import FrontierView
from backend.inference.assumptions import deployment_assumptions
from backend.inference.capacity import CapacityKnobs
from backend.inference.card import Card
from backend.inference.defaults import (
    COMM_LATENCY_US_DEFAULT,
    LAUNCH_FLOOR_US_DEFAULT,
)
from backend.inference.overlap import (
    DEFAULT_OVERLAP_FEATURES,
    OverlapPolicy,
    PUBLIC_OVERLAP_FEATURES,
    PUBLIC_OVERLAP_MODE,
    overlap_time,
)
from backend.inference.parallel_config import ParallelConfig
from backend.inference.phases import PhaseInputs
from backend.inference.pricing_policy import PricingPolicy, RooflineFloors
from backend.inference.serving_projection import PublicServingLawRequest
from backend.inference.sol_data import ServingWalkKey


def test_roofline_floors_validation_and_conversions():
    floors = RooflineFloors(comm_latency_us=2.5, launch_floor_us=4.0)
    assert floors.comm_latency_s == pytest.approx(2.5e-6)
    assert floors.launch_floor_s == pytest.approx(4.0e-6)
    assert floors.as_seconds == (pytest.approx(2.5e-6), pytest.approx(4.0e-6))
    assert floors.to_environment() == {
        "comm_latency_us": 2.5,
        "launch_floor_us": 4.0,
    }
    assert RooflineFloors.from_mapping({"comm_latency_us": 3.0}) == RooflineFloors(
        comm_latency_us=3.0, launch_floor_us=LAUNCH_FLOOR_US_DEFAULT
    )
    assert RooflineFloors.from_mapping({"floors": floors}) == floors
    with pytest.raises(ValueError, match="comm_latency_us"):
        RooflineFloors(comm_latency_us=-0.1)
    with pytest.raises(ValueError, match="launch_floor_us"):
        RooflineFloors(launch_floor_us=-1.0)
    with pytest.raises(TypeError, match="not both"):
        RooflineFloors.from_mapping({"floors": floors, "comm_latency_us": 1.0})


def test_overlap_policy_canonicalization_and_apply_parity():
    policy = OverlapPolicy(mode="sbo", features=["cp_ulysses", "tp_allreduce", "cp_ulysses"])
    assert policy.mode == "sbo"
    assert policy.features == ("tp_allreduce", "cp_ulysses")
    assert policy.has_routed_overlap is True
    assert policy.is_serial is False
    assert policy.has_feature("tp_allreduce") is True

    serial = OverlapPolicy.serial()
    assert serial.is_serial is True
    assert serial.has_routed_overlap is False
    assert serial.features == ()

    stages = {
        "attention": 1.0,
        "dense_ffn": 0.5,
        "shared_expert": 0.4,
        "routed_expert": 1.2,
        "routed_expert_down_gemm": 0.6,
        "routed_dispatch": 0.3,
        "routed_combine": 0.4,
        "tp_all_reduce": 0.2,
        "other": 0.1,
    }
    direct = overlap_time(
        4.7, 0.7, policy.mode, combine=0.4, stages=stages,
        cp_comm=0.1, features=policy.features)
    via_policy = policy.apply(
        4.7, 0.7, combine=0.4, stages=stages, cp_comm=0.1)
    assert via_policy == direct
    assert OverlapPolicy.from_phase({"overlap": via_policy}) == policy
    assert OverlapPolicy.from_phase({}) == OverlapPolicy.serial()

    with pytest.raises(ValueError, match="overlap_mode"):
        OverlapPolicy(mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not both"):
        OverlapPolicy.from_mapping({"overlap": policy, "overlap_mode": "tbo"})


def test_pricing_policy_round_trips_and_refuses_contradictory_kwargs():
    custom = PricingPolicy.of(
        comm_latency_us=3.5,
        launch_floor_us=6.0,
        overlap_mode="tbo",
        overlap_features=("tp_allreduce",),
    )
    assert custom.comm_latency_us == 3.5
    assert custom.launch_floor_us == 6.0
    assert custom.overlap_mode == "tbo"
    assert custom.overlap_features == ("tp_allreduce",)
    assert PricingPolicy.from_mapping(custom.to_environment()) == custom
    assert PricingPolicy.from_mapping({"pricing": custom}) == custom
    assert PricingPolicy.flat_field_names() == (
        "comm_latency_us", "launch_floor_us", "overlap_mode", "overlap_features"
    )

    resolved, rest = PricingPolicy.resolve_from_kwargs(
        {"pricing": custom, "gpu_memory_fraction": 0.8}
    )
    assert resolved == custom
    assert rest == {"gpu_memory_fraction": 0.8}

    flat_resolved, flat_rest = PricingPolicy.resolve_from_kwargs(
        {"comm_latency_us": 3.5, "launch_floor_us": 6.0,
         "overlap_mode": "tbo", "overlap_features": ["tp_allreduce"],
         "other": 1}
    )
    assert flat_resolved == custom
    assert flat_rest == {"other": 1}

    with pytest.raises(TypeError, match="not both"):
        PricingPolicy.resolve_from_kwargs(
            {"pricing": custom, "comm_latency_us": 1.0}
        )
    with pytest.raises(TypeError, match="not both"):
        custom.replace(floors=RooflineFloors.zero(), comm_latency_us=1.0)
    with pytest.raises(TypeError, match="not both"):
        custom.replace(overlap=OverlapPolicy.serial(), overlap_mode="sbo")


def test_request_knobs_phase_inputs_and_assumptions_share_pricing_policy():
    req = InferenceEstimateRequest(
        model_id="meta-llama/Llama-3.2-1B",
        gpu_sku="H100-SXM",
        comm_latency_us=4.0,
        launch_floor_us=5.0,
        overlap_mode="sbo",
        overlap_features=["cp_ulysses"],
    )
    policy = req.pricing_policy()
    assert policy == PricingPolicy.of(
        comm_latency_us=4.0,
        launch_floor_us=5.0,
        overlap_mode="sbo",
        overlap_features=("cp_ulysses",),
    )

    knobs_via_obj = CapacityKnobs.from_kwargs({"pricing": policy})
    knobs_via_flat = CapacityKnobs.from_kwargs(policy.to_environment())
    assert knobs_via_obj == knobs_via_flat
    assert knobs_via_obj.comm_latency_us == 4.0
    assert knobs_via_obj.launch_floor_us == 5.0
    assert knobs_via_obj.overlap_mode == "sbo"
    assert knobs_via_obj.overlap_features == ("cp_ulysses",)
    assert knobs_via_obj.as_flat()["overlap_mode"] == "sbo"
    assert knobs_via_obj.as_flat()["comm_latency_us"] == 4.0

    with pytest.raises(TypeError, match="not both"):
        CapacityKnobs.from_kwargs({"pricing": policy, "overlap_mode": "tbo"})

    phase_inputs = PhaseInputs(
        avg_input_tokens=1024,
        avg_output_tokens=256,
        weight_bytes_per_rank=1.0,
        per_token_kv_bytes_per_rank=1.0,
        static_kv_bytes_per_rank=0.0,
        overlap=policy.overlap,
    )
    assert phase_inputs.overlap_mode == "sbo"
    assert phase_inputs.overlap_features == ("cp_ulysses",)

    assumptions = deployment_assumptions(
        ParallelConfig(),
        overlap=policy.overlap,
        overlap_bites=True,
        overlap_feature_bites=True,
    )
    ids = {entry["id"]: entry["value"] for entry in assumptions}
    assert ids == {
        "routed_moe_overlap": "sbo",
        "communication_overlap_features": ["cp_ulysses"],
    }


def test_frontier_view_and_serving_projection_preserve_pricing_identity():
    default_view = FrontierView("B200")
    assert default_view.pricing == PricingPolicy.public()
    assert default_view.overlap_mode == PUBLIC_OVERLAP_MODE
    assert default_view.overlap_features == PUBLIC_OVERLAP_FEATURES
    assert default_view.comm_latency_us == COMM_LATENCY_US_DEFAULT
    assert default_view.launch_floor_us == LAUNCH_FLOOR_US_DEFAULT

    custom = PricingPolicy.of(
        comm_latency_us=7.0,
        launch_floor_us=2.0,
        overlap_mode="tbo",
        overlap_features=(),
    )
    v_obj = FrontierView("B200", pricing=custom)
    v_flat = FrontierView(
        "B200",
        comm_latency_us=7.0,
        launch_floor_us=2.0,
        overlap_mode="tbo",
        overlap_features=(),
    )
    v_rep = default_view._replace(
        comm_latency_us=7.0,
        launch_floor_us=2.0,
        overlap_mode="tbo",
        overlap_features=(),
    )
    assert v_obj == v_flat == v_rep
    assert hash(v_obj) == hash(v_flat) == hash(v_rep)
    assert v_obj.key_parts() == v_flat.key_parts()
    assert v_obj.floors_s() == (pytest.approx(7.0e-6), pytest.approx(2.0e-6))

    with pytest.raises(TypeError, match="not both"):
        FrontierView("B200", pricing=custom, overlap_mode="none")

    walk = ServingWalkKey.of_card(
        "rv", model="meta-llama/Llama-3.2-3B", card=Card.of("H100-SXM"))
    req_via_obj = PublicServingLawRequest(
        walk=walk, card="H100-SXM", layout={},
        environment={"avg_output_tokens": 256, "pricing": custom},
        contexts=(4096,), decode_batches=(1,), prefill_batches=(1,),
        prefix_tokens=(0,), verify_widths=(1,),
    )
    req_via_flat = PublicServingLawRequest(
        walk=walk, card="H100-SXM", layout={},
        environment={"avg_output_tokens": 256, **custom.to_environment()},
        contexts=(4096,), decode_batches=(1,), prefill_batches=(1,),
        prefix_tokens=(0,), verify_widths=(1,),
    )
    assert (req_via_obj.projection_identity(recordDigest="r").key
            == req_via_flat.projection_identity(recordDigest="r").key)
    assert req_via_obj.pricing_policy() == custom
    assert PricingPolicy.default().overlap.features == DEFAULT_OVERLAP_FEATURES
