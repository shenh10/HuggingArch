"""The draft half of a speculative-decode step.

Speculative decoding runs two forwards per step: a draft proposes K tokens and
the target verifies them. The decode phase prices the target's verify forward
over K + 1 positions — the last accepted token plus the K drafts
(`phases.Speculation`, `phases.phase_binding`) — and amortises it by the
acceptance rate: `(1 + α·K) × B` accepted tokens per step.

This module prices the draft forwards, when the request asks for them. The
draft graph is the model's own MTP stack (`aux_kind: mtp`) or a declared
speculative stack, priced by the same per-op machinery as the verify rows
(`pipeline.analyze` with `timed_stacks`), so its weight reads, KV/state reads
and activations come from the same leaves the rest of the estimate uses.

Two execution shapes are declared, not inferred from a vendor name. A
per-token draft (EAGLE and vLLM's MTP proposer) runs one forward per draft
token, each over 1 token per sequence — K forwards. A block-parallel draft
runs one forward over the whole verify width — n_verify tokens — and does its
correction steps inside that forward.

The draft's time is added to the verify step's. The accepted tokens per step
do not change, so every rate the decode phase publishes is the same tokens
over a step that now includes the draft: the draft is amortised per accepted
token exactly as the verify forward is.

A draft request also keeps the draft stack's cache beside the backbone's
(`cache_scope`): the MTP layers attend over the same positions, so their cache
grows with the request's, on the pipeline stage their stack is placed on.

A block-parallel draft that owns no persistent cache slots adds no second
cache scope. A split-stage draft is refused by `stage`, which prices the
forward on the one stage that runs the whole graph.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    ClassVar,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Tuple,
)

from .phase_formulas import table_total
from .row_roofline import RowRoofline, StepSum
from .step_eval import evaluate_step
from backend.arch.eval.dim import value_of
from backend.arch.eval.transforms import Workload
from backend.arch.layout.stages import StagePlacement


#: The phase's own forward — prefill's, and a decode step's verify forward
#: — named for a reader that must say WHICH forward of the step it means.
#: Both names live here because the distinction exists only when a step
#: drafts: without a draft a step runs this one forward and nothing has to
#: be named (`SpeculativeDraft.FORWARD` is the other).
STEP_FORWARD = "step"

#: The time and traffic columns a draft forward folds, as `(wire key, row key)`.
#: The wire keys are `PhaseMetrics`' own names, so the decode phase adds the
#: draft into each field it already publishes.
_FOLDED = (
    ("flops_per_step", "flops_per_rank"),
    ("total_bytes", "access_bytes_per_rank"),
    ("mem_write_bytes", "act_out_bytes_per_rank"),
    ("t_compute_s", "t_compute_s"),
    ("t_memory_s", "t_memory_s"),
    ("t_comm_s", "t_comm_s"),
    ("t_launch_s", "t_launch_s"),
    ("t_sol_s", "t_op_s"),
)


@dataclass(frozen=True)
class SpeculativeDraft:
    """Which draft a speculative-decode step runs: the number of tokens it
    drafts (K), and the MTP stacks that are its graph."""

    #: The execution shapes a draft may declare. The record reader and the
    #: live object both go through this one vocabulary, so an unknown mode is
    #: refused rather than silently read as the default.
    MODES: ClassVar[Tuple[str, ...]] = ("per_token", "block_parallel")

    draft_tokens: int
    stacks: Tuple[str, ...]
    mode: str = "per_token"

    def __post_init__(self) -> None:
        # Every constructor (`of`, `from_wire`, a direct call) passes
        # through here, so the declaration `refusal` states holds for each
        # draft that exists, not only for the ones `of` built.
        if self.mode not in self.MODES:
            raise ValueError(
                f"cannot count the speculative draft: unknown mode "
                f"{self.mode!r}")
        reason = self._refusal(self.stacks, self.draft_tokens)
        if reason is not None:
            raise ValueError(f"cannot count the speculative draft: {reason}")

    @staticmethod
    def stacks_of(program: Any) -> Tuple[str, ...]:
        """The model's draft graph: its declared draft stacks.

        MTP is the per-token form the corpus already names. A `speculative`
        stack is a draft only when its group declares which of the two
        execution shapes it runs.
        """
        return tuple(
            s.name for s in program.stacks
            if s.aux_kind == "mtp"
            or (s.aux_kind == "speculative"
                and s.speculative_mode in ("per_token", "block_parallel")))

    @staticmethod
    def _refusal(stacks: Tuple[str, ...], draft_tokens: Optional[int]
                 ) -> Optional[str]:
        """Why a draft over `stacks` drafting `draft_tokens` tokens cannot
        be counted, or None when it can — the one statement of the rule."""
        if not stacks:
            return ("this model declares no MTP/draft stack (`aux_kind: "
                    "mtp`, or `aux_kind: speculative` with "
                    "`speculative_mode:`), so "
                    "there is no draft graph to price")
        if draft_tokens is not None and int(draft_tokens) < 1:
            return ("0 draft tokens is plain autoregressive decode: "
                    "nothing is drafted")
        return None

    @classmethod
    def refusal(cls, program: Any, *, draft_tokens: Optional[int] = None
                ) -> Optional[str]:
        """Why this deployment cannot count a draft, or None when it can.
        `draft_tokens` None asks about the model alone (the page asks before
        K is chosen)."""
        return cls._refusal(cls.stacks_of(program), draft_tokens)

    @classmethod
    def of(cls, program: Any, *, draft_tokens: int) -> "SpeculativeDraft":
        stacks = cls.stacks_of(program)
        reason = cls._refusal(stacks, draft_tokens)
        if reason is not None:
            raise ValueError(f"cannot count the speculative draft: {reason}")
        modes = {s.speculative_mode or "per_token"
                 for s in program.stacks if s.name in stacks}
        if len(modes) > 1:
            raise ValueError(
                "cannot count the speculative draft: its stacks declare "
                f"more than one execution mode ({sorted(modes)})")
        return cls(int(draft_tokens), stacks, next(iter(modes)))

    @classmethod
    def drafted_by(cls, program: Any, *, draft_tokens: int
                   ) -> Optional["SpeculativeDraft"]:
        """The draft a step of this model drafting `draft_tokens` tokens
        runs — or None when it runs none, because this model declares no
        draft graph or because nothing is drafted (`refusal`).

        The two callers ask different questions of the same statement. A
        REQUEST that names a draft asks `of`, and a deployment that cannot
        run one is refused with the reason. A caller that only states a
        verify width — a step may verify K + 1 positions against an
        external drafter or an n-gram proposer, neither of them this
        model's graph — asks here, and gets the forwards there are to
        price: the verify forward alone when the model has no draft graph.
        Asking `of` for that was the plan's bug: it read a verify width as
        a declaration that this model drafts, and crashed on every model
        without an MTP stack."""
        if cls.refusal(program, draft_tokens=draft_tokens) is not None:
            return None
        return cls.of(program, draft_tokens=draft_tokens)

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> "SpeculativeDraft":
        return cls(int(wire["draft_tokens"]), tuple(wire["stacks"]),
                   wire.get("mode", "per_token"))

    #: Which forward of the step the draft's own per-op rows
    #: (`per_op_timing_draft`) were timed on, named as every reader of that
    #: table asks for it — `/inference/compute-graph?forward=draft` draws
    #: this one. Published here because this module is where that forward is
    #: defined: a reader that worked the name out for itself (from the table
    #: it happens to be rendering, say) would be the second place that says
    #: which walk those rows came from.
    FORWARD = "draft"

    def to_wire(self) -> Dict[str, Any]:
        """Which draft this is, as a decode phase states it (`from_wire`
        reads it back), with the forwards it runs."""
        return {"stacks": list(self.stacks), "mode": self.mode,
                "draft_tokens": self.draft_tokens, "forwards": self.forwards,
                "tokens_per_forward": self.tokens_per_forward,
                "forward": self.FORWARD}

    def cache_scope(self, program: Any) -> FrozenSet[str]:
        """The stacks whose cache a request running this draft keeps: the
        backbone's and the draft's own, where the draft owns persistent slots.
        A block-parallel drafter may own none; then it must not add a second
        cache scope to the budget."""
        from backend.arch.eval.cache import cached_node_uids
        cached = cached_node_uids(program)
        owners = {program.stack_of(program.by_uid(uid)) for uid in cached}
        return (program.included_stack_names()
                | (frozenset(self.stacks) & owners))

    @property
    def forwards(self) -> int:
        """Draft forwards per step: K per-token forwards, or one block forward."""
        return self.forwards_of(self.mode, self.draft_tokens)

    @classmethod
    def forwards_of(cls, mode: str, draft_tokens: int, *,
                    count_draft: bool = True) -> int:
        """Draft forwards a step runs for `mode` drafting `draft_tokens`
        tokens — the one statement of the rule, for the live object and the
        serialized record reader alike. `count_draft` off is the target-only
        view: no draft forward is priced, whatever shape the draft would run.
        """
        if mode not in cls.MODES:
            raise ValueError(
                f"cannot count the speculative draft: unknown mode "
                f"{mode!r}")
        if not count_draft:
            return 0
        return int(draft_tokens) if mode == "per_token" else 1

    @property
    def tokens_per_forward(self) -> int:
        """Tokens per sequence each draft forward runs over.

        A per-token draft's own walk is one token at every K. A
        block-parallel draft's one forward runs the whole verify width,
        K + 1.
        """
        return 1 if self.mode == "per_token" else self.draft_tokens + 1

    @classmethod
    def forward_point(cls, point: Mapping[str, Any],
                      mode: str = "per_token") -> Dict[str, Any]:
        """A step's point (`{symbol name: number}`) as its draft forwards'
        walk reads it: the step's counts, at the draft's own verify width
        (`tokens_per_forward`) — where a reader of that walk asks it."""
        width = (int(point[Workload.symbols()["s_verify"].name])
                 if mode == "block_parallel" else 1)
        return {**point,
                Workload.symbols()["s_verify"].name: width}

    def walk(self, resolved: Any, parallel: Any, *,
             batch: int, avg_input_tokens: int, avg_output_tokens: int,
             ep_load_factor: Any = 1,
             precision: Any = None, cells: Any = None) -> Dict[str, Any]:
        """How the draft forward's walk is built, as `pipeline.analyze`
        keywords — THE statement of it, and the only one.

        A draft forward is a walk of its own, not the step's: the step
        verifies K + 1 positions and this forward runs over one
        (`tokens_per_forward`), and `s_verify` is a binding of the walk, so
        no single walk holds both widths. Three facts make it that walk, and
        a reader that has one needs all three:

          `step_eval` / `s_verify`  one token per sequence, over the verify
              step's cache and batch — the cache the drafted positions are
              appended to.
          `timed_stacks`  the model's MTP stacks alone: the forward runs the
              draft graph, and the backbone leaves of the same walk belong
              to the verify forward, at a width this walk does not hold.
          `stage`  the pipeline stage the draft graph is placed on, which is
              not the stage the memory account binds. On any other stage its
              rows come out empty and the draft silently drops out of the
              step. WHICH stage that is belongs to the layout
              (`StagePlacement.stack_stage`): an aux stack is placed whole,
              after its latest computed input. `pp - 1` answers the same for
              every draft graph that reads the backbone's last hidden state
              — which is every one in the corpus today — and silently
              wrongly for one that reads an earlier layer.

        Both readers ask here: the estimate that PRICES this forward
        (`capacity`, whose rows are `per_op_timing_draft`) and the one that
        DRAWS it (`/inference/compute-graph?forward=draft`). Either of them
        naming a width or a stack itself would be the second place that says
        what this walk is, free to drift from this one with nothing to go
        red."""
        step_eval = evaluate_step(
            resolved, parallel, phase="decode",
            batch=max(1, int(batch or 1)),
            input_tokens=avg_input_tokens,
            output_tokens=avg_output_tokens,
            s_verify=self.tokens_per_forward,
            ep_load_factor=ep_load_factor,
            precision=precision, cells=cells)
        return {
            "step_eval": step_eval,
            "s_verify": self.tokens_per_forward,
            "timed_stacks": frozenset(self.stacks),
            "stage": self.stage(step_eval, parallel),
        }

    def stage(self, step_eval: Any, parallel: Any) -> Optional[int]:
        """The pipeline stage a draft forward runs on — the one its draft
        graph is placed on, asked of the layout that places it
        (`StagePlacement.stack_stage`); None at pp = 1, where there is one
        stage and naming it says nothing.

        A draft graph of several stacks that the layout splits across
        stages is one forward that no single stage runs, which this cannot
        answer: it raises rather than pick one and price a forward that is
        half missing."""
        if int(parallel.pp) <= 1:
            return None
        placement = StagePlacement.of(step_eval.analysis, int(parallel.pp))
        stages = {stack: placement.stack_stage(stack) for stack in self.stacks}
        if len(set(stages.values())) != 1:
            raise ValueError(
                f"this model's draft graph is split across pipeline stages "
                f"({stages}), so no one stage runs a draft forward; a draft "
                f"forward's walk is read on the stage that runs it")
        return next(iter(stages.values()))

    def forward_flops_law(self, step_eval: Any, book: Any) -> Any:
        """One draft forward's unsharded FLOPs — one data-parallel
        replica's, as the module table's column is (`Analysis.replica_cost`)
        — as a law in the workload's counts, off the walk of the step it was
        priced on, written into `book` (`row_roofline.LawBook`)."""
        by_stack = step_eval.walk.by_stack(replica=True)
        return book.write(sum((value_of(by_stack[s].flops)
                               for s in self.stacks if s in by_stack), 0))

    def price(self, rows: List[Dict[str, Any]], *,
              forward_full: Optional["ForwardFull"] = None) -> "DraftCost":
        """The draft's cost per step from ONE forward's per-op rows: their
        sum (`StepSum`), which the step runs `forwards` times;
        `forward_full` is one forward's unsharded FLOPs, its law at a
        point."""
        forward = StepSum.of(rows)
        per_forward: Dict[str, Optional[float]] = {
            wire: float(forward.total(lambda t, key=key: t.row[key]))
            for wire, key in _FOLDED}
        # The draft's measured share is the step's measured formula's
        # (`batch_sweep.apply_measured`); nothing is measured here.
        per_forward["t_measured_s"] = None
        for bound, t in RowRoofline.by_bound(rows).items():
            per_forward[f"t_sol_{bound}_s"] = t
        forward_table = table_total(rows)
        # The forward's collective bytes as its table states them: None when
        # a row does not publish its own, never a sum that skips it.
        per_forward["comm_bytes_per_rank"] = forward_table["comm_bytes_per_rank"]
        return DraftCost(self, per_forward, forward_full, tuple(rows),
                         forward_table=forward_table)


@dataclass(frozen=True)
class ForwardFull:
    """One draft forward's unsharded FLOPs: its law (`law`, in the workload's
    counts), the point it is read at and its value there."""
    law: Any
    point: Mapping[str, int]
    value: float


@dataclass(frozen=True)
class DraftCost:
    """A draft priced: one forward's folded rows, and the step's `forwards`
    of them."""

    draft: SpeculativeDraft
    per_forward: Mapping[str, Optional[float]]
    forward_full: Optional[ForwardFull] = None
    #: The one forward's per-op rows: the step's sum adds them `forwards`
    #: times (`StepSum.of(draft_rows=...)`).
    rows: Tuple[Mapping[str, Any], ...] = ()
    #: The Total row of one forward's per-op table (`phase_formulas.table_total`
    #: over the rows priced above) — what the draft's own table sums to.
    forward_table: Mapping[str, Any] = field(default_factory=dict)

    def step(self, key: str) -> Optional[float]:
        """The draft's share of the step for one folded column. Its measured
        time is the step's measured fold's to state
        (`batch_sweep.apply_measured`): None here."""
        if key == "t_measured_s":
            return None
        value = self.per_forward[key]
        # A column the forward does not publish stays unpublished per step.
        return None if value is None else self.draft.forwards * value

    def module_row(self) -> Dict[str, Any]:
        """The draft as one depth-0 row of the phase's FLOPs table, so the
        table still sums to the headline it sits under. Carries the draft's
        step timing too: without it the table's Total row would count the
        draft's FLOPs but not its time."""
        d = self.draft
        return {
            "name": f"speculative draft ({', '.join(d.stacks)}) × {d.forwards}",
            "op": "<speculative_draft>",
            "role": "speculative_draft",
            "aggregation_id": "speculative_draft",
            "template_name": "",
            "layer_count": d.forwards,
            "depth": 0,
            **({"flops_full": round(self.forward_full.value * d.forwards),
                "flops_law": {"full": self.forward_full.law,
                              "calls": d.forwards,
                              "point": dict(self.forward_full.point)}}
               if self.forward_full is not None else {"flops_full": 0}),
            "flops_per_rank": round(self.step("flops_per_step")),
            "access_bytes_per_rank": self.step("total_bytes"),
            "comm_bytes_per_rank": self.step("comm_bytes_per_rank"),
            "t_compute_s": self.step("t_compute_s"),
            "t_memory_s": self.step("t_memory_s"),
            "t_comm_s": self.step("t_comm_s"),
            "t_launch_s": self.step("t_launch_s"),
            "t_op_s": self.step("t_sol_s") or 0.0,
            "t_sol_s": self.step("t_sol_s"),
            # A whole forward's rows: no single term set its time.
            "bound": None,
            "t_measured_s": self.step("t_measured_s"),
        }

    def wire(self, *, step_t_sol: Optional[float],
             times_published: bool = True) -> Dict[str, Any]:
        """The draft as its own term of the decode phase. `step_t_sol` is the
        whole step's (verify + draft), for the draft's share of it."""
        d = self.draft
        step = {wire: self.step(wire) for wire, _ in _FOLDED}
        step["t_measured_s"] = self.step("t_measured_s")
        step["mem_read_bytes"] = step["total_bytes"] - step["mem_write_bytes"]
        per_forward = dict(self.per_forward)
        per_forward["mem_read_bytes"] = (
            per_forward["total_bytes"] - per_forward["mem_write_bytes"])
        if not times_published:
            for k in ("t_compute_s", "t_memory_s", "t_comm_s", "t_launch_s",
                      "t_sol_s", "t_measured_s"):
                step[k] = per_forward[k] = None
        share = (step["t_sol_s"] / step_t_sol
                 if step["t_sol_s"] is not None and step_t_sol else None)
        symbolic = (
            "1 block-parallel draft forward × n_verify tokens/seq"
            if d.mode == "block_parallel"
            else "K draft forwards × 1 token/seq, each through the draft stack")
        t_fwd = per_forward["t_sol_s"]
        substituted = (
            f"{d.forwards} × {t_fwd:.3e} s = {step['t_sol_s']:.3e} s"
            if t_fwd is not None else f"{d.forwards} forward(s); no step time")
        return {
            **d.to_wire(),
            "per_forward": per_forward,
            # The Total row of the draft's own per-op table (one forward's
            # rows, `per_op_timing_draft`).
            "op_table_total": dict(self.forward_table),
            **step,
            "t_sol_share": share,
            "formula": {"symbolic": symbolic, "substituted": substituted},
        }
