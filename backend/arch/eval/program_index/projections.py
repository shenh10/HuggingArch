"""Compatibility re-exports of the structure-owned projection contracts.

The projection values are authored by `program_structure`; each domain index
receives only those named values, never the program or resolved spec.
"""
from __future__ import annotations

from ..program_structure import (
    AxisValue, BlockProjection, ComponentInputsProjection,
    EncoderEdgeProjection, GraphProjection, LazyProjection,
    ProgramProjectionBuilder, ScheduleProjection, StackProjection,
    StageProjection, StreamProjection, SurfaceProjection, WalkProjection,
)

__all__ = [
    "AxisValue",
    "BlockProjection",
    "ComponentInputsProjection",
    "EncoderEdgeProjection",
    "GraphProjection",
    "LazyProjection",
    "ProgramProjectionBuilder",
    "ScheduleProjection",
    "StackProjection",
    "StageProjection",
    "StreamProjection",
    "SurfaceProjection",
    "WalkProjection",
]
