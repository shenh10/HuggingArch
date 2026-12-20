"""Model-layer lookup shared by construction stages and the stream owner."""
from __future__ import annotations

from typing import Tuple


def named_earlier(layers, name: str) -> int:
    """The index of the last of `layers` called `name`.

    The schema has already checked that one exists.
    """
    return max(index for index, layer in enumerate(layers)
               if layer.name == name)


def layer_at(spec, path: Tuple[int, ...]):
    """The `ModelLayer` a `layer_path` locates. Construction pointer, not order."""
    layer = spec.model[path[0]]
    for index in path[1:]:
        layer = layer.layers[index]
    return layer
