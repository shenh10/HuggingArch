"""The Scaling sweep's model-level answer cache as a release artifact.

A finished model-level parallel sweep (`backend.api.sweep_runtime._SWEEP`) is
a deterministic view of the canonical walks: one POST per model, every card,
mode, degree, context and public batch inside, plus the max rows the panel
slices locally. It is stored with the trace of the code that computed it and
shareable across machines (it is also the entry the remote tier holds). A
cold one takes minutes; publishing a warm machine's answers lets a fresh
volume serve them at once.

Shareable: only the model-level parallel answers (``*.json.gz`` at the top of
the directory, selected by their value's shape). The ``steps/`` and
``projection/`` beside them are one machine's local work and never ship; a
Compare row answer in the same runtime cache is likewise outside this release
artifact. The mechanism is
`backend.release_artifacts.JsonCacheArtifact`.

    python -m backend.sweep_cache_artifact pull
    python -m backend.sweep_cache_artifact publish --cache-dir DIR
"""
from __future__ import annotations

from backend.measure.cache import env_bytes
from backend.release_artifacts import CacheTier, JsonCacheArtifact


def _isModelLevelParallelAnswer(value: object) -> bool:
    """Whether a top-level sweep entry is the Scaling artifact's contract.

    Compare rows and direct `/inference/estimate-sweep` answers may share the
    runtime cache, but they are a user's explicit row request, not a warmed
    panel answer. Publishing is filtered by the value's shape, not by whoever
    happened to write beside it.
    """
    return (isinstance(value, dict)
            and {"by_mode", "contexts", "modes", "throughput_cloud"}
            <= set(value))


def sweep_disk_bytes() -> int:
    """The one byte budget of the sweep cache directory."""
    return env_bytes("HA_SWEEP_CACHE_BYTES", 4 << 30)


SWEEP_CACHE = JsonCacheArtifact(
    name="sweep",
    prefix="sweep-cache-v2",
    dir_env="HA_SWEEP_CACHE_DIR",
    default_dir="sweep",
    pin_env="HA_SWEEP_CACHE_ARTIFACT",
    entries=(CacheTier(compress=True),),
    entry_filter=_isModelLevelParallelAnswer,
    # The shared projected rows behind Gallery and Scaling answers. They are
    # a machine-local acceleration of the same canonical laws, not a release
    # artifact: their keys already carry the record and substitution axes, and
    # publishing them would duplicate the pool's derivable content.
machine_local=(CacheTier("projection", compress=True),),
)

pull = SWEEP_CACHE.pull
VOLUME_DIRS = SWEEP_CACHE.volume_dirs


if __name__ == "__main__":
    raise SystemExit(SWEEP_CACHE.main())
