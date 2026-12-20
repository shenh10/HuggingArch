"""Own writes to the primitive registry and its config-name projection.

`ops_base` owns the primitive declaration type and table; this module owns
normal registration writes and the `hidden_act` config-name projection.
Snapshot installation and environment stripping remain explicit, separate
registry operations. Keeping this projection here makes the normal mutation
surface auditable and keeps declaration modules importable without registry
policy.
"""
from __future__ import annotations

from typing import Dict, Optional

from .ops_base import OP_REGISTRY, OpSpec
from .registry_lock import REGISTRY_LOCK


#: Hugging Face `hidden_act` string → the activation op that computes it,
#: built from every op's `config_names` as the op registers. One config name
#: names one function, so two ops declaring the same name is a registry error
#: raised at import, not a lookup that quietly takes whichever came first.
CONFIG_NAME_TO_OP: Dict[str, str] = {}


def register_op(spec: OpSpec) -> None:
    """Add one primitive row and its config-name projection atomically.

    Registration is the normal writer to the process-global table. Pending
    experiments load through `registry_context`, so a failure or context exit
    restores a complete snapshot rather than undoing only the names this
    function remembers.
    """
    with REGISTRY_LOCK:
        previous = OP_REGISTRY.get(spec.name)
        if previous is not None:
            for name in previous.config_names:
                CONFIG_NAME_TO_OP.pop(name, None)
        for name in spec.config_names:
            owner = CONFIG_NAME_TO_OP.get(name)
            if owner is not None and owner != spec.name:
                raise ValueError(
                    f"op {spec.name!r} declares config name {name!r}, which op "
                    f"{owner!r} already declares; a config activation name names "
                    f"exactly one function")
            if name != name.lower():
                raise ValueError(
                    f"op {spec.name!r}: config name {name!r} must be lower-case "
                    f"(config strings are matched lower-cased)")
        OP_REGISTRY[spec.name] = spec
        for name in spec.config_names:
            CONFIG_NAME_TO_OP[name] = spec.name


def op_for_config_name(name: Optional[str]) -> Optional[str]:
    """The registered op a config's activation string names (`gelu` → the
    erf form, `gelu_pytorch_tanh` → `gelu_tanh`); None when no op declares
    it — a custom activation the spec can only approximate."""
    if not name:
        return None
    return CONFIG_NAME_TO_OP.get(str(name).lower())
