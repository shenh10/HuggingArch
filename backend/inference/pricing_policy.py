"""Cohesive step-pricing policy value objects.

Floors (`RooflineFloors`) and communication/compute overlap (`OverlapPolicy`)
are pure projection / critical-path pricing choices: they never change which
launches a walked step runs or their shapes, only how those launches are timed
and scheduled on a card.

Packaging them into `PricingPolicy` lets API routes, capacity preparation,
phase evaluation, serving-law projection, and the Gallery frontier pass one
immutable, self-validating object end to end rather than unpacking and
copying individual pricing knobs across every intermediate boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields as dataclass_fields
from typing import Any, Mapping, Optional, Sequence

from .defaults import COMM_LATENCY_US_DEFAULT, LAUNCH_FLOOR_US_DEFAULT
from .overlap import (
    DEFAULT_OVERLAP_FEATURES,
    DEFAULT_OVERLAP_MODE,
    OverlapMode,
    OverlapPolicy,
    PUBLIC_OVERLAP_FEATURES,
    PUBLIC_OVERLAP_MODE,
)

_UNSET = object()


@dataclass(frozen=True)
class RooflineFloors:
    """The two microsecond time floors every small launch or collective pays.

    - ``comm_latency_us``: one link traversal's latency (µs).
    - ``launch_floor_us``: shortest time one kernel launch takes (µs).
    """

    comm_latency_us: float = COMM_LATENCY_US_DEFAULT
    launch_floor_us: float = LAUNCH_FLOOR_US_DEFAULT

    def __post_init__(self) -> None:
        comm = float(self.comm_latency_us)
        launch = float(self.launch_floor_us)
        if comm < 0.0:
            raise ValueError(
                f"comm_latency_us must be >= 0.0, got {self.comm_latency_us!r}")
        if launch < 0.0:
            raise ValueError(
                f"launch_floor_us must be >= 0.0, got {self.launch_floor_us!r}")
        object.__setattr__(self, "comm_latency_us", comm)
        object.__setattr__(self, "launch_floor_us", launch)

    @classmethod
    def zero(cls) -> "RooflineFloors":
        return cls(comm_latency_us=0.0, launch_floor_us=0.0)

    @classmethod
    def flat_field_names(cls) -> tuple[str, ...]:
        """Request/environment field names owned by this value object."""
        return tuple(f.name for f in dataclass_fields(cls))

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any],
        *,
        default_comm_latency_us: float = COMM_LATENCY_US_DEFAULT,
        default_launch_floor_us: float = LAUNCH_FLOOR_US_DEFAULT,
    ) -> "RooflineFloors":
        explicit = mapping.get("floors")
        has_flat = any(
            key in mapping and mapping[key] is not None
            for key in cls.flat_field_names()
        )
        if isinstance(explicit, cls):
            if has_flat:
                raise TypeError(
                    "pass RooflineFloors or comm_latency_us/launch_floor_us, "
                    "not both")
            return explicit
        comm = mapping.get("comm_latency_us")
        launch = mapping.get("launch_floor_us")
        return cls(
            comm_latency_us=(default_comm_latency_us if comm is None else comm),
            launch_floor_us=(default_launch_floor_us if launch is None else launch),
        )

    @property
    def comm_latency_s(self) -> float:
        return self.comm_latency_us * 1e-6

    @property
    def launch_floor_s(self) -> float:
        return self.launch_floor_us * 1e-6

    @property
    def as_seconds(self) -> tuple[float, float]:
        return (self.comm_latency_s, self.launch_floor_s)

    def to_environment(self) -> dict[str, float]:
        return {
            "comm_latency_us": self.comm_latency_us,
            "launch_floor_us": self.launch_floor_us,
        }

    def to_identity_fields(self) -> dict[str, float]:
        return self.to_environment()

    def cache_key_parts(self) -> tuple[float, float]:
        return (self.comm_latency_us, self.launch_floor_us)

    def replace(
        self,
        *,
        comm_latency_us: Any = _UNSET,
        launch_floor_us: Any = _UNSET,
    ) -> "RooflineFloors":
        return RooflineFloors(
            comm_latency_us=(self.comm_latency_us
                             if comm_latency_us is _UNSET else comm_latency_us),
            launch_floor_us=(self.launch_floor_us
                             if launch_floor_us is _UNSET else launch_floor_us),
        )


@dataclass(frozen=True)
class PricingPolicy:
    """Complete step-pricing and communication-overlap policy.

    Composes ``RooflineFloors`` and ``OverlapPolicy`` into one immutable value
    object passed across API, capacity preparation, phase evaluation, serving
    law projection, and frontier views.
    """

    floors: RooflineFloors = field(default_factory=RooflineFloors)
    overlap: OverlapPolicy = field(default_factory=OverlapPolicy)

    def __post_init__(self) -> None:
        if not isinstance(self.floors, RooflineFloors):
            raise TypeError(
                f"PricingPolicy.floors must be RooflineFloors, got "
                f"{type(self.floors).__name__}")
        if not isinstance(self.overlap, OverlapPolicy):
            raise TypeError(
                f"PricingPolicy.overlap must be OverlapPolicy, got "
                f"{type(self.overlap).__name__}")

    @classmethod
    def default(cls) -> "PricingPolicy":
        """Estimator default: default floors, serial routed overlap."""
        return cls(floors=RooflineFloors(), overlap=OverlapPolicy.default())

    @classmethod
    def public(cls) -> "PricingPolicy":
        """Public frontier default: default floors, public SBO overlap."""
        return cls(floors=RooflineFloors(), overlap=OverlapPolicy.public())

    @classmethod
    def of(
        cls,
        *,
        comm_latency_us: float = COMM_LATENCY_US_DEFAULT,
        launch_floor_us: float = LAUNCH_FLOOR_US_DEFAULT,
        overlap_mode: OverlapMode = DEFAULT_OVERLAP_MODE,
        overlap_features: Optional[Sequence[str]] = None,
    ) -> "PricingPolicy":
        return cls(
            floors=RooflineFloors(
                comm_latency_us=comm_latency_us,
                launch_floor_us=launch_floor_us,
            ),
            overlap=OverlapPolicy(
                mode=overlap_mode,
                features=(DEFAULT_OVERLAP_FEATURES
                          if overlap_features is None else overlap_features),
            ),
        )

    @classmethod
    def floor_field_names(cls) -> tuple[str, ...]:
        """Flat request/environment names owned by ``RooflineFloors``."""
        return RooflineFloors.flat_field_names()

    @classmethod
    def overlap_field_names(cls) -> tuple[str, ...]:
        """Flat request/environment names owned by ``OverlapPolicy``."""
        return OverlapPolicy.flat_field_names()

    @classmethod
    def flat_field_names(cls) -> tuple[str, ...]:
        """All flat request/environment names owned by ``PricingPolicy``."""
        return (*cls.floor_field_names(), *cls.overlap_field_names())

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any],
        *,
        default_comm_latency_us: float = COMM_LATENCY_US_DEFAULT,
        default_launch_floor_us: float = LAUNCH_FLOOR_US_DEFAULT,
        default_overlap_mode: OverlapMode = DEFAULT_OVERLAP_MODE,
        default_overlap_features: Optional[Sequence[str]] = None,
    ) -> "PricingPolicy":
        """Hydrate from a mapping carrying either ``pricing`` or flat pricing
        keys; refuses mixing both at once."""
        explicit = mapping.get("pricing")
        flat_present = [
            key for key in cls.flat_field_names()
            if key in mapping and mapping[key] is not None
        ]
        if isinstance(explicit, cls):
            if flat_present:
                raise TypeError(
                    "pass PricingPolicy or flat pricing fields "
                    f"({', '.join(flat_present)}), not both")
            return explicit
        return cls(
            floors=RooflineFloors.from_mapping(
                mapping,
                default_comm_latency_us=default_comm_latency_us,
                default_launch_floor_us=default_launch_floor_us,
            ),
            overlap=OverlapPolicy.from_mapping(
                mapping,
                default_mode=default_overlap_mode,
                default_features=default_overlap_features,
            ),
        )

    @classmethod
    def resolve_from_kwargs(
        cls,
        ns: Mapping[str, Any],
        *,
        base: Optional["PricingPolicy"] = None,
    ) -> tuple["PricingPolicy", dict[str, Any]]:
        """Extract pricing from ``ns`` (either ``pricing=`` or any subset of
        flat pricing fields, never both) and return ``(policy, rest)``."""
        flat_keys = set(cls.flat_field_names())
        has_pricing = "pricing" in ns and ns["pricing"] is not None
        present_flat = sorted(k for k in flat_keys if k in ns)
        if has_pricing and present_flat:
            raise TypeError(
                "pass pricing=PricingPolicy(...) or flat pricing arguments "
                f"({', '.join(present_flat)}), not both")
        rest = {k: v for k, v in ns.items()
                if k != "pricing" and k not in flat_keys}
        if has_pricing:
            policy = ns["pricing"]
            if not isinstance(policy, cls):
                raise TypeError(
                    f"pricing must be PricingPolicy, got "
                    f"{type(policy).__name__}")
            return policy, rest
        seed = cls.default() if base is None else base
        if not present_flat:
            return seed, rest
        return seed.replace(**{k: ns[k] for k in present_flat}), rest

    @property
    def comm_latency_us(self) -> float:
        return self.floors.comm_latency_us

    @property
    def launch_floor_us(self) -> float:
        return self.floors.launch_floor_us

    @property
    def comm_latency_s(self) -> float:
        return self.floors.comm_latency_s

    @property
    def launch_floor_s(self) -> float:
        return self.floors.launch_floor_s

    @property
    def floors_s(self) -> tuple[float, float]:
        return self.floors.as_seconds

    @property
    def overlap_mode(self) -> OverlapMode:
        return self.overlap.mode

    @property
    def overlap_features(self) -> tuple[str, ...]:
        return self.overlap.features

    def with_floors(
        self,
        *,
        comm_latency_us: Any = _UNSET,
        launch_floor_us: Any = _UNSET,
    ) -> "PricingPolicy":
        return PricingPolicy(
            floors=self.floors.replace(
                comm_latency_us=comm_latency_us,
                launch_floor_us=launch_floor_us,
            ),
            overlap=self.overlap,
        )

    def with_overlap(
        self,
        *,
        mode: Any = None,
        features: Any = None,
    ) -> "PricingPolicy":
        return PricingPolicy(
            floors=self.floors,
            overlap=self.overlap.replace(mode=mode, features=features),
        )

    def replace(
        self,
        *,
        floors: Any = _UNSET,
        overlap: Any = _UNSET,
        comm_latency_us: Any = _UNSET,
        launch_floor_us: Any = _UNSET,
        overlap_mode: Any = _UNSET,
        overlap_features: Any = _UNSET,
    ) -> "PricingPolicy":
        if floors is not _UNSET and (
            comm_latency_us is not _UNSET or launch_floor_us is not _UNSET
        ):
            raise TypeError(
                "pass floors or comm_latency_us/launch_floor_us, not both")
        if overlap is not _UNSET and (
            overlap_mode is not _UNSET or overlap_features is not _UNSET
        ):
            raise TypeError(
                "pass overlap or overlap_mode/overlap_features, not both")
        next_floors = (
            floors if floors is not _UNSET
            else self.floors.replace(
                comm_latency_us=comm_latency_us,
                launch_floor_us=launch_floor_us,
            )
        )
        next_overlap = (
            overlap if overlap is not _UNSET
            else self.overlap.replace(
                mode=None if overlap_mode is _UNSET else overlap_mode,
                features=(None if overlap_features is _UNSET
                          else overlap_features),
            )
        )
        return PricingPolicy(floors=next_floors, overlap=next_overlap)

    def to_environment(self) -> dict[str, Any]:
        return {
            **self.floors.to_environment(),
            **self.overlap.to_environment(),
        }

    def to_identity_fields(self) -> dict[str, Any]:
        return {
            **self.floors.to_identity_fields(),
            **self.overlap.to_identity_fields(),
        }

    def to_response_fields(self) -> dict[str, Any]:
        return self.overlap.to_response_fields()

    def cache_key_parts(self) -> tuple[Any, ...]:
        return (
            *self.floors.cache_key_parts(),
            *self.overlap.cache_key_parts(),
        )


__all__ = [
    "PUBLIC_OVERLAP_FEATURES",
    "PUBLIC_OVERLAP_MODE",
    "OverlapPolicy",
    "PricingPolicy",
    "RooflineFloors",
]
