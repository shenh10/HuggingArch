"""Shared evaluation context for one ``validate()`` run.

A single validation pass previously built ``Program.of(resolved)`` and ran
``Deployment(...).analyze()`` / ``.checkpoint()`` independently inside each
check module (11+ full symbolic walks per model). Because ``Deployment`` walks
symbolically over workload counts and reads concrete points via
``Analysis.at(Point(...))``, checks sharing the same ``(phase, checkpoint)``
surface share one symbolic walk and materialize only the points they need.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from backend.arch.eval.analysis import Analysis, Point
from backend.arch.eval.fusion import FusedProgram
from backend.arch.eval.program import Program
from backend.arch.eval.projection.result import (
    BlockReport,
    ModelReport,
    project_analysis,
)
from backend.arch.eval.transforms import (
    Deployment,
    Workload,
    rebind_decode_variants,
)

_SYMBOLIC_WORKLOAD, _ = Workload().symbolic()


class EvalContext:
    """Lazy, per-run owner of shared ``Program`` and symbolic ``Analysis``
    walks across the check modules invoked by ``validate()``.

    - Constructs ``Program.of(resolved)`` once.
    - Runs at most one symbolic walk per ``(phase, effective_checkpoint)``
      pair (at most 2 for text-only models; at most 4 when encoder stacks are
      present), caching both the symbolic ``Analysis`` and any raised
      exception so later checks see the same outcome without re-walking.
    - Materializes concrete ``(batch, input_tokens)`` readings via
      ``Analysis.at(Point(...))`` and caches them by key.
    """

    def __init__(self, resolved: Any) -> None:
        self.resolved = resolved
        self._program: Optional[Program] = None
        self._rebound_specs: Dict[str, Any] = {}
        self._rebound_programs: Dict[str, Optional[Program]] = {}
        self._symbolic_walks: Dict[Tuple[str, bool], Analysis] = {}
        self._walk_errors: Dict[Tuple[str, bool], Exception] = {}
        self._points: Dict[Tuple[str, bool, int, int], Analysis] = {}
        self._model_report: Optional[ModelReport] = None
        self._block_reports: Dict[
            Tuple[str, bool, int, int], Dict[str, BlockReport]
        ] = {}

    @property
    def program(self) -> Program:
        if self._program is None:
            self._program = Program.of(self.resolved)
        return self._program

    @property
    def has_encoders(self) -> bool:
        return bool(self.program.encoder_uids)

    def _effective_checkpoint(self, checkpoint: bool) -> bool:
        return bool(checkpoint and self.has_encoders)

    def rebound_spec(self, phase: str) -> Any:
        if phase not in self._rebound_specs:
            self._rebound_specs[phase] = rebind_decode_variants(
                self.resolved, phase)
        return self._rebound_specs[phase]

    def rebound_program(self, phase: str) -> Optional[Program]:
        if phase not in self._rebound_programs:
            rebound = self.rebound_spec(phase)
            self._rebound_programs[phase] = (
                None if rebound is None else Program.of(rebound))
        return self._rebound_programs[phase]

    def symbolic_analysis(
        self, phase: str = "prefill", *, checkpoint: bool = False,
    ) -> Analysis:
        effective = self._effective_checkpoint(checkpoint)
        key = (phase, effective)
        if key in self._walk_errors:
            raise self._walk_errors[key]
        cached = self._symbolic_walks.get(key)
        if cached is not None:
            return cached
        deployment = Deployment(
            self.program,
            workload=_SYMBOLIC_WORKLOAD,
        ).with_dims(dp_attention=1)
        if phase != "prefill":
            deployment = deployment.during(phase)
        try:
            walked = (deployment.checkpoint() if effective
                      else deployment.analyze())
        except Exception as exc:
            self._walk_errors[key] = exc
            raise
        self._symbolic_walks[key] = walked
        return walked

    def analysis(
        self,
        phase: str = "prefill",
        *,
        checkpoint: bool = False,
        batch: int = 1,
        input_tokens: int = 1,
    ) -> Analysis:
        effective = self._effective_checkpoint(checkpoint)
        point_key = (phase, effective, batch, input_tokens)
        cached = self._points.get(point_key)
        if cached is not None:
            return cached
        symbolic = self.symbolic_analysis(phase, checkpoint=checkpoint)
        _, point = Workload(
            batch=batch, input_tokens=input_tokens).symbolic()
        materialized = symbolic.at(Point(point), structure=(FusedProgram,))
        self._points[point_key] = materialized
        return materialized

    def model_report(self) -> ModelReport:
        if self._model_report is None:
            self._model_report = project_analysis(
                self.analysis("prefill", checkpoint=True,
                              batch=1, input_tokens=1))
        return self._model_report

    def project_blocks(
        self,
        *,
        batch: int = 1,
        input_tokens: int = 1,
        phase: str = "prefill",
    ) -> Dict[str, BlockReport]:
        key = (phase, False, batch, input_tokens)
        cached = self._block_reports.get(key)
        if cached is not None:
            return cached
        result = project_analysis(
            self.analysis(phase, checkpoint=False,
                          batch=batch, input_tokens=input_tokens))
        blocks = {
            template: block
            for template, _count, block in result.block_results
        }
        self._block_reports[key] = blocks
        return blocks
