"""Shared value contracts for the program indexes."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    Any, Dict, Iterator, Mapping, Optional, Protocol, Tuple,
)

from ...spec_tree.nodes import BlockMeta
from ...spec_tree import SpecIRNode


class BlockTemplateLike(Protocol):
    """The block-template facts a stream query is given by its caller."""

    @property
    def meta(self) -> BlockMeta: ...

    @property
    def layer_indices(self) -> Tuple[int, ...]: ...

    def nodes(self) -> Iterator[SpecIRNode]: ...


@dataclass(frozen=True)
class ModelInput:
    """A model input as the walk seeds it (`Evaluator._model_input`).

    The spec's declaration (`ModelInputSpec`) is joined with the encoder stack
    that reads it.  An isolated component's stage receives what its call in the
    model hands it (`CallSite.formals`): `shape` is that tensor, every axis an
    expression in the frame's dims, and `kind` and `width` say nothing.
    """

    name: str
    kind: Optional[str]
    width: Optional[str]
    shape: Optional[Tuple[Any, ...]] = None
    #: A media input's axes: items per request, then one item's extents.
    axes: Tuple[str, ...] = ()
    #: The axes the config fixes (`ModelInputSpec.fixed`), each resolved once
    #: against the config's dims: axis -> number.
    fixed: Mapping[str, Any] = MappingProxyType({})
    per_item_of: Optional[str] = None
    stack: Optional[str] = None
    #: The least extent one item's axis takes: one resize factor of the
    # image's `patchify` (`align`) per side, one frame of an audio clip.
    least: Mapping[str, Any] = MappingProxyType({})
    #: Why no walk reads this input (`ModelInputSpec.unmodeled`); a request
    # states its item count, and any item is refused.
    unmodeled: Optional[str] = None

    @property
    def encoder(self) -> bool:
        return self.stack is not None

    def media_values(self, media: Mapping[str, Mapping[str, Any]]
                     ) -> Dict[str, Any]:
        """This input's axes as the workload gives them (`Workload.media`):
        exactly its axes the config does not fix, each a whole number; the
        fixed ones from the config.  An input the workload does not name sends
        no item this step — its item count is 0.
        """
        fixed = dict(self.fixed)
        given = media.get(self.name)
        if given is None:
            # No item: its extents are the least an item takes, which the
            # zero count multiplies away (only an item-free fact — a weight,
            # an output's width — survives).
            return {axis: (fixed[axis] if axis in fixed
                           else 0 if axis == self.axes[0]
                           else self.least[axis])
                    for axis in self.axes}
        if not isinstance(given, Mapping):
            raise ValueError(
                f"media[{self.name!r}] is {given!r}; give one value per axis "
                f"of {list(self.axes)}, e.g. "
                f"{ {a: '<n>' for a in self.axes if a not in fixed} }")
        free = [axis for axis in self.axes if axis not in fixed]
        named_fixed = sorted(set(given) & set(fixed))
        if named_fixed:
            raise ValueError(
                f"media[{self.name!r}] gives {named_fixed}, which the config "
                f"fixes ({ {a: fixed[a] for a in named_fixed} }); leave them "
                "out")
        unknown = sorted(set(given) - set(self.axes))
        missing = [axis for axis in free if axis not in given]
        if unknown or missing:
            raise ValueError(
                f"media[{self.name!r}] gives {sorted(given)}; this input's "
                f"axes are {free}"
                + (f" (missing {missing})" if missing else "")
                + (f" (unknown {unknown})" if unknown else ""))
        out: Dict[str, Any] = {}
        for axis in self.axes:
            if axis in fixed:
                out[axis] = fixed[axis]
                continue
            value = given[axis]
            if isinstance(value, (list, tuple)):
                raise ValueError(
                    f"media[{self.name!r}][{axis!r}] is a list; one input "
                    "takes one size per step (items of different sizes are "
                    "not modelled yet)")
            if isinstance(value, bool) or not isinstance(value, int) \
                    or value < 0:
                raise ValueError(
                    f"media[{self.name!r}][{axis!r}] = {value!r}; give a "
                    "whole number")
            out[axis] = value
        return out


@dataclass(frozen=True)
class Handoff:
    """An encoder output the language model reads, as the spec declares it.

    The stage or appended stream `name` of encoder stack `stack` fills
    (`defines`) or adds onto the prompt positions of media input `domain`.  A
    stream hands over one tensor per element.
    """

    name: str
    stack: str
    domain: str
    defines: bool
    stream: bool
