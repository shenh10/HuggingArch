"""Pure response-builder package.

Public API (consumed by api, inference.activation_peak, arch.validate):

    build_block_graph_data    — block DAG view JSON for the frontend
    build_architecture_view   — top-level architecture summary JSON
    build_model_config        — model-config panel JSON

Internal layout (not re-exported, but importable directly when useful):

    _consts        — style maps, dtype tables, label tables
    _quant         — the precision string, from the analysis' weight formats
    _periodic      — periodic-span detection on layer-template sequences
    projection     — the explicit frontend wire schemas and validators
    builders       — orchestrator: builds the three frontend dicts
"""
from .projection import (
    ProjectionContractError,
    validate_architecture_view,
    validate_block_graph,
    validate_model_config,
    validate_serving_graph,
)
from .builders import (
    build_block_graph_data,
    build_architecture_view,
    build_model_config,
    model_name,
)

__all__ = [
    "ProjectionContractError",
    "build_architecture_view",
    "build_block_graph_data",
    "build_model_config",
    "model_name",
    "validate_architecture_view",
    "validate_block_graph",
    "validate_model_config",
    "validate_serving_graph",
]
