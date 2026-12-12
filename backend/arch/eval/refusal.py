"""What an analysis refusal is about: its graph node, and whose fix it is.

A refusal raised while the analysis handles one node — the walk placing it,
the comm lowering of its redistribute, the endpoints of its stored weight —
carries that node in a structured attribute, `analysis_node` (the node's
display path). The per-node loop sets it around whatever it calls
(`node_context`); the exception keeps its type, so a caller that catches a
specific refusal class is unchanged, and a reader takes the node from the
attribute, never from the message. The step of the analysis it was raised
in — the capacity entry point running, `stage_context` — is stamped the same
way (`analysis_stage`), and read back by `refusal_stage`.

Not every site is a graph node: the analysis also handles things a node does
not name — a model input as it arrives (`Evaluator._arrival`), an
aggregation of rows — and each of those names itself here too, in this same
attribute. A site is what a reader has to be told to act on the refusal,
and they are all one vocabulary.

A refusal the node's handling only STATES — a condition on the point, which
the walk records and a reader refuses at the point it reads
(`dim.require`, `Analysis.admit`) — is raised long after that loop has
moved on, so the node is read off the loop when the condition is stated
(`current_node`) and named on the refusal replayed. Nobody restates it: the
same attribute, stamped by the same `node_context`.

A refusal whose cause is a declaration the spec writer can change is raised
as a `SpecRefusal`: it names the declaration and the fix. A refusal the engine
raises because it lacks a capability is an `EngineGap`: it names the
capability. A refusal whose cause is the deployment — a combination of
parallel knobs the walk does not run, whatever the model — is a
`DeploymentRefusal`: it names the knobs. A refusal raised as none of these
states no owner, and is not claimed for any side.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional, Tuple

NODE_ATTR = "analysis_node"
STAGE_ATTR = "analysis_stage"

#: The node the analysis is handling, for a refusal raised once the per-node
#: loop has gone — a condition on the point (`dim.require`), replayed by
#: whoever reads the walk there (`Analysis.admit`).
_NODE: ContextVar[Optional[str]] = ContextVar("analysis_node", default=None)


class LayoutRefusal(ValueError):
    """The base of refusals a caller may classify as 'this layout does not
    deploy'. Plain ValueError is an engine bug: it must stay loud instead of
    being downgraded to an unavailable sweep/Gallery degree."""


class SpecRefusal(LayoutRefusal):
    """An analysis refusal the spec resolves: `declaration` names the spec
    field at fault, `fix` says what to write. The message is the refusal as
    the engine states it."""

    def __init__(self, message: str, *, declaration: str, fix: str,
                 node: Optional[str] = None) -> None:
        super().__init__(message)
        self.declaration = declaration
        self.fix = fix
        if node is not None:
            vars(self)[NODE_ATTR] = node


class EngineGap(LayoutRefusal):
    """An analysis refusal the engine resolves: a construct the spec states
    correctly that the engine cannot yet evaluate. `capability` names what is
    missing, so the refusal reads as a known limit, not a spec error."""

    def __init__(self, message: str, *, capability: str,
                 node: Optional[str] = None) -> None:
        super().__init__(message)
        self.capability = capability
        if node is not None:
            vars(self)[NODE_ATTR] = node


class DeploymentRefusal(LayoutRefusal):
    """An analysis refusal the deployment resolves: the walk does not run
    this combination of parallel knobs (`knobs`, the `ParallelConfig` fields
    at fault) in this phase, whatever the model. Stated once, as a rule on
    the deployment, so the gate every request passes (`validate`) reports
    the refusal the walk raises rather than a copy of it."""

    def __init__(self, message: str, *, knobs: Tuple[str, ...],
                 phase: Optional[str] = None) -> None:
        super().__init__(message)
        self.knobs = tuple(knobs)
        self.phase = phase


class IndivisibleSplitFactor(DeploymentRefusal):
    """A sharded axis's shard degree on `world` does not divide the outermost
    remaining output factor of a split index map (for example, a tensor-parallel
    degree that does not divide a layer's group count).

    The model and spec are valid; the deployment's shard degree on `world` is
    incompatible with `factor`. `reason` is the stable code; `world` /
    `degree` / `factor` carry the structured facts.
    """

    reason = "split_factor_not_divisible"

    def __init__(
        self,
        message: str,
        *,
        world: str,
        degree: int,
        factor: Any,
        where: Optional[str] = None,
        what: Optional[str] = None,
    ) -> None:
        self.where = where
        self.what = what
        self.world = world
        self.degree = degree
        self.factor = factor
        super().__init__(message, knobs=(world,))


@contextmanager
def node_context(display_path: str) -> Iterator[None]:
    """Name `display_path` on any refusal raised inside, unless a deeper
    per-node loop already named one — on it, or on a refusal it wraps.

    It is also the node whatever runs inside is handling (`current_node`),
    which a refusal raised LATER has to be told: a condition on the point
    is recorded here and refused after this scope has gone."""
    token = _NODE.set(display_path)
    try:
        yield
    except ValueError as exc:
        if refusal_node(exc) is None:
            vars(exc)[NODE_ATTR] = display_path
        raise
    finally:
        _NODE.reset(token)


def current_node() -> Optional[str]:
    """The node of the innermost per-node loop running (`node_context`), or
    None outside one.

    For a refusal that cannot be raised inside that scope: a walk over the
    workload's symbols records a condition and the point refuses it
    (`dim.require`, `Analysis.admit`), by which time no node is being
    handled, so the node is taken here when the condition is stated and
    named on the refusal replayed."""
    return _NODE.get()


def refusal_node(exc: Optional[BaseException]) -> Optional[str]:
    """The node a refusal names, following its cause chain."""
    while exc is not None:
        node = vars(exc).get(NODE_ATTR)
        if node is not None:
            return node
        exc = exc.__cause__ or exc.__context__
    return None


@contextmanager
def stage_context(stage: str) -> Iterator[None]:
    """Name `stage` on any exception raised inside, unless an inner stage
    already named it. Usable as a decorator on a stage's entry point."""
    try:
        yield
    except Exception as exc:
        if refusal_stage(exc) is None:
            vars(exc)[STAGE_ATTR] = stage
        raise


def refusal_stage(exc: BaseException) -> Optional[str]:
    """The analysis stage a refusal was raised in: the innermost
    `stage_context` it left. The exception's own, not its cause's — a
    refusal re-raised in a later stage was raised there."""
    return vars(exc).get(STAGE_ATTR)


def spec_refusal(exc: Optional[BaseException]) -> Optional[SpecRefusal]:
    """The `SpecRefusal` in a refusal's cause chain, if any."""
    while exc is not None:
        if isinstance(exc, SpecRefusal):
            return exc
        exc = exc.__cause__ or exc.__context__
    return None


def engine_gap(exc: Optional[BaseException]) -> Optional[EngineGap]:
    """The `EngineGap` in a refusal's cause chain, if any."""
    while exc is not None:
        if isinstance(exc, EngineGap):
            return exc
        exc = exc.__cause__ or exc.__context__
    return None


def deployment_refusal(exc: Optional[BaseException]) -> Optional[DeploymentRefusal]:
    """The `DeploymentRefusal` in a refusal's cause chain, if any."""
    while exc is not None:
        if isinstance(exc, DeploymentRefusal):
            return exc
        exc = exc.__cause__ or exc.__context__
    return None
