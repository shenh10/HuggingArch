"""Agent FIX runner — repair the SPECIFIC defects a NO_PASS review named, editing
only this record's own draft, then update the record in place.

Writable twin of `reviewer.py`: same job/stream/env plumbing (`stream_agent_core`,
the run overlay, the staged snapshot), but the agent EDITS the seeded draft under
the writable allowlist (`models/**` + `components/drafts/**` only — never shared
repo components), the deterministic `validate()` gate + repair loop are enabled
(exactly as generate/refine), and on a clean pass the fixed bundle is harvested
and written back to the record through `records.update_spec` — whichever backend
holds it (Supabase, or the host-local store of an offline run).

Re-verification (does the fix flip NO_PASS→PASS) is NOT done here — the caller
chains the existing read-only review afterward, so each job stays single-purpose.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Generator, Optional

from backend._agent_runner import stream_agent_core
from backend.agents.base import host_agent_credentials
from backend.arch.loader import SpecLoadError

from . import records
from .runtime import (
    _LOG_DIR, _locks_lock, _model_procs, bind_job_log, get_agent_cli, owns, release,
)
from ._ground_truth import assemble_task_prompt
from ._prompts.tasks import _build_prompt_context, _stage_source
from ._prompts.fix import build_fix_task_body
from .limits import (
    FIX_AGENT_SEC, FIX_TIMEOUT_KNOB, ROUND_BUDGET_SEC, ROUND_TIMEOUT_KNOB,
)
from .overlay import seed_fix_overlay, _safe
from .bundle import BlockedBundle, NormalizedBundle, SpecBundleError
from .describe_target import DescribeTarget
from .review_evidence import SnapshotFacts
from .work_order import Answers, WorkOrder
from .outcome import PENDING, RecordOutcome
from .worker import (
    _offers_component,
    Downgrade,
    _bundle_failure,
    _code_revision,
    validate_report,
    _load_failure,
    _normalize_overlay_bundle,
    _max_repair_rounds,
    _run_agent_model,
    _run_snapshot_json,
    _repair_prompt_fn,
    _stage_snapshot,
    _upload_run_log,
    _verify_spec_output,
    note_downgrade,
)

logger = logging.getLogger(__name__)


def prepare_fix(model_id: str, *, record_id: str, fixer_id: str,
                bundle: NormalizedBundle | BlockedBundle,
                order: WorkOrder, target: DescribeTarget) -> dict:
    """Build the fix prep dict (mirror `prepare_review`, but WRITABLE). Seeds the
    record's draft into a record-scoped writable overlay, runs the deterministic
    validator against it, and assembles the fix prompt from `order` — what
    this run was asked to repair (`work_order.WorkOrder`): a re-check's
    validation errors, a NO_PASS review's report (whose findings the prompt
    builder checks against this run's snapshot — only verified ones are work
    orders, unverified ones are leads, contradicted ones are withheld), the
    PR's unresolved change requests, and the author's own note.

    The refusals of a `BlockedBundle` are this run's own and are added here
    (`plus_refusals`): the run holds the bundle it seeded, so the prompt
    cannot show one set of refusals and validate another. A caller resolving
    the order earlier passes none of them.

    An order that is empty once they are added is a refusal, not a prompt:
    it means every defect anyone named has gone away between the caller's
    read and this run (a library component was promoted, say), and a fix
    run with nothing named would be an agent rewriting a spec on its own
    initiative. Runs at prep time (network OK); only the agent subprocess is
    sandboxed.

    `target` is what the record offers (`DescribeTarget`, built by the
    caller from its row) and has no default: it is what the prompt says
    this run is working on (`DescribeTarget.working_rule`), and what the
    harvest is judged against before anything is written
    (`_harvest_fixed_bundle`). A fix used to be built from a bare model id,
    with nothing on either side able to tell a module's component from its
    probe host — which is why the service doors refused a fix on a module
    record rather than running one."""
    target_root = seed_fix_overlay(
        fixer_id, record_id, model_id, bundle)
    system, ground_truth, meta = _build_prompt_context(model_id)
    source_files = _stage_source(target_root, model_id, meta)
    revision = _code_revision()
    # The overlay validate reads config + metadata from the staged snapshot,
    # exactly as the agent's own validate will. Unstaged, it fell back to a
    # live config fetch, which fails for a model_type the installed
    # transformers does not know (Qwen3-VL-MoE), and reported a load failure
    # the spec did not have.
    _stage_snapshot(model_id, meta.get("_snapshot_data"), target_root, None)
    validate_result = None
    try:
        validate_result = validate_report(model_id, None, target_root)
    except Exception as e:  # deterministic validator is best-effort evidence
        logger.warning(f"fix: validate CLI failed for {model_id}: {e}")
    vllm_status = meta.get("_vllm_source_result")
    facts = SnapshotFacts.from_run(
        meta.get("_snapshot_data"), source_files, vllm_status=vllm_status)
    order = order.plus_refusals(
        bundle.errors if isinstance(bundle, BlockedBundle) else ())
    if not order:
        raise SpecBundleError(
            "nothing names a defect in this spec any more — the errors it was "
            "sent to repair are gone. Re-check or review it again.")
    task_body = build_fix_task_body(
        model_id, bundle.spec_yaml, bundle.record_files(), validate_result,
        facts=facts, order=order, target_root=target_root,
        source_files=source_files)
    return {
        "prompt": assemble_task_prompt(system, ground_truth, task_body,
                                       target=target),
        # The order the prompt actually showed, refusals and all. The run's
        # answers are read against THIS order (`Answers.read`), so a caller
        # cannot audit the run against a different list than the agent saw.
        "order": order,
        # What this record offers, as the prompt was built from it: the run's
        # verdict gate and its write-back read this one producer
        # (`worker._offers_component`), rather than a caller stamping it on
        # the prep afterwards and the prompt never hearing of it.
        "target": target,
        "snapshot_data": meta.get("_snapshot_data"),
        "target_root": target_root,
        "vllm_source_status": vllm_status,
        # The overlay is seeded, so a correct no-edit run judges the existing
        # spec rather than reporting "nothing produced" (see _verify_spec_output).
        "seeded_spec": True,
        "seed_bundle": bundle,
        "code_revision": revision,
    }


def _harvest_fixed_bundle(
        target_root: str,
        seed_bundle: NormalizedBundle | BlockedBundle,
        target: DescribeTarget) -> Optional[NormalizedBundle]:
    """Read the fixed identity and normalize it with this run's overlays —
    and refuse a bundle that no longer serves what the record offers.

    The refusal belongs here because this is where the bundle that will be
    WRITTEN comes into being: the run's verdict judged the overlay, and
    `served_drafts` is decided by this normalization, so a draft the fixed
    spec stopped listing falls out exactly here and nowhere earlier. It is
    the same question the hand-save and restore door asks of its own
    normalized bundle, asked of the same authority
    (`DescribeTarget.offered_by`), so the two doors cannot answer it
    differently.

    A `SpecBundleError` because that is what an incomplete bundle is: the
    caller already turns one into a repairable `validation` downgrade, so
    the agent is told which file to put back and nothing is written."""
    harvested = _normalize_overlay_bundle(
        seed_bundle.model_id, target_root, seed_bundle=seed_bundle)
    if harvested is not None and not target.offered_by(harvested):
        raise SpecBundleError(target.dropped_why())
    return harvested


def _persist_fix(*, record_id: str, model_id: str, target_root: str,
                 seed_bundle: NormalizedBundle | BlockedBundle,
                 owner_scope: Optional[str],
                 target: DescribeTarget,
                 pending: Optional[dict] = None,
                 ) -> tuple[bool, Optional[Downgrade], Optional[dict]]:
    """Harvest the fixed bundle and write it back to the record in place. A
    pending record (`pending`: its read `revision` and the fix run's
    `run_started_at`) is promoted with the fixed bundle instead — the same
    conditional promotion a passing re-check makes — and the third value is
    that write's outcome. `records` decides which backend holds the record,
    so a fix lands on a local run's record as it does on a hosted one.

    `target` is what the record offers: neither write names that column
    (`records.update_spec` writes the bundle alone, and the column stands
    by migration 0029's sticky rule), so the bundle has to answer for it
    here, before either write (`_harvest_fixed_bundle`)."""
    try:
        harvested = _harvest_fixed_bundle(target_root, seed_bundle, target)
        if harvested is None:
            return False, None, None
    except SpecBundleError as exc:
        return False, _bundle_failure(exc), None
    except SpecLoadError as exc:
        return False, _load_failure(exc), None
    try:
        if pending is not None:
            written = records.promote_pending(
                record_id, expected_revision=pending["revision"],
                spec_yaml=harvested.spec_yaml,
                new_component_yamls=harvested.record_files(),
                agent_cli=pending.get("agent_cli"),
                agent_model=pending.get("agent_model"),
                run_started_at=pending.get("run_started_at"))
            return (written.get("outcome") == RecordOutcome.RECORDED.value,
                    None, written)
        recorded = records.update_spec(
            record_id, spec_yaml=harvested.spec_yaml,
            new_component_yamls=harvested.record_files(),
            user_id=owner_scope,
            snapshot_json=_run_snapshot_json(model_id, target_root))
        return recorded, None, None
    except Exception:  # a storage outage must not surface to the fix run
        logger.warning("spec_generations write-back failed", exc_info=True)
        return False, None, None


def stream_fix(model_id: str, prep_result: dict, *,
               run_key: Optional[str] = None) -> Generator[str, None, None]:
    """Run the fix agent (writable) and stream normalized SSE events. On a clean
    validate the fixed bundle is written back to the record. Mirror of
    `worker.stream_agent`, scoped to this record's draft. `prep_result` carries
    `record_id` + `fixer_id`/`owner_scope` + BYOK config (`agent_cli`/`agent_env`),
    stamped by the route's run_fn, and the `order` the prompt was built from
    (`prepare_fix`) — the run's answers are read against it, so a prep
    without one would run an agent whose answers nobody could match to
    anything, and that is a programming error, not a state to tolerate. The
    record's `target` is required on the same terms: the prompt was written
    from it and the write-back is judged against it, so a prep without one
    would run an agent and then write a bundle nothing had checked."""
    order = prep_result.get("order")
    if order is None:
        raise SpecBundleError(
            f"a fix run on {model_id} was prepared without its work order; "
            "build the prep with `prepare_fix`")
    if prep_result.get("target") is None:
        raise SpecBundleError(
            f"a fix run on {model_id} was prepared without what its record "
            "offers; build the prep with `prepare_fix`")
    run_key = run_key or model_id
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_id = _safe(model_id)
    log_path = os.path.join(_LOG_DIR, f"fix_{safe_id}_{ts}.log")

    agent_cli = prep_result.get("agent_cli") or get_agent_cli()
    agent_env = prep_result.get("agent_env")
    target_root = prep_result.get("target_root")
    if target_root:
        if agent_env is not None:
            agent_env = {**agent_env, "HA_SPEC_OVERLAY_DIR": target_root}
        else:
            agent_env = {**host_agent_credentials(agent_cli),
                         "HA_SPEC_OVERLAY_DIR": target_root}

    _stage_snapshot(model_id, prep_result.get("snapshot_data"), target_root, log_path)
    revision = prep_result.get("code_revision") or _code_revision()
    prep_result["code_revision"] = revision
    prep_result.setdefault(
        "run_started_at", datetime.now(timezone.utc).isoformat())
    bind_job_log(
        run_key, log_path,
        user_id=prep_result.get("user_id") or prep_result.get("fixer_id"),
        model_id=model_id)

    record_id = prep_result.get("record_id")
    owner_scope = prep_result.get("owner_scope")
    # Only the agent's own prose can answer the work order; tool echoes and
    # runner notes are the run log. Same split the reviewer makes for its
    # report — a work order item is answered by the run, not by its shell.
    said: list[str] = []

    def _on_success(_key, log_file, started_at, pr) -> Optional[str]:
        # Deterministic gate + repair loop, identical to generate/refine: a fix
        # that leaves validate() with errors is downgraded and re-attempted.
        # An engine-blocked verdict ends the fix with its gaps on the `done`
        # event and the run's log row; the record is left as it was.
        pr.pop("terminal", None)
        downgrade, _vr = _verify_spec_output(
            model_id, log_file, started_at, root=target_root, seeded=True,
            code_revision=pr.get("code_revision") or prep_result.get("code_revision"),
            offers_component=_offers_component(prep_result))
        if downgrade:
            note_downgrade(pr, downgrade)  # `downgrade` read by _repair_prompt_fn
            return downgrade.reason
        pending = ({"revision": prep_result.get("record_revision"),
                    "agent_cli": agent_cli,
                    "agent_model": _run_agent_model(prep_result, agent_cli),
                    "run_started_at": prep_result.get("run_started_at")}
                   if prep_result.get("record_status") in PENDING else None)
        recorded, bundle_downgrade, written = _persist_fix(
            record_id=record_id, model_id=model_id, target_root=target_root,
            seed_bundle=prep_result["seed_bundle"], owner_scope=owner_scope,
            target=prep_result["target"], pending=pending)
        if written is not None:
            pr.setdefault("terminal", {})["record"] = written
        if bundle_downgrade is not None:
            note_downgrade(pr, bundle_downgrade)
            return bundle_downgrade.reason
        if written is not None and not recorded:
            pr.pop("downgrade", None)
            log_file.write(f"[fix] pending promotion: {written}\n")
            log_file.flush()
            return ("fix validated, but the record "
                    + ("changed during the fix; reload it and run the fix again"
                       if written.get("outcome") == RecordOutcome.CONFLICT.value
                       else "was dropped: a newer valid spec of this model stands"
                       if written.get("outcome") == RecordOutcome.SUPERSEDED.value
                       else f"could not be written back ({written.get('reason')})"))
        if not recorded:
            # Not a validation failure — drop any stale validation Downgrade from
            # an earlier repair round so the repair hook doesn't re-issue an
            # expired work order (it would burn a round, then still end failed).
            pr.pop("downgrade", None)
            # The spec validated but the fixed bundle did NOT durably reach the
            # record (harvest produced nothing, or the write-back failed / matched
            # no owned row). Report FAILURE — a "done" here would tell the user
            # the fix landed when it did not. No repair: the agent cannot fix a
            # storage/write-back problem (not a `validation` downgrade), so the
            # repair hook returns None and the job ends failed.
            log_file.write("[fix] write-back FAILED — reporting failure\n")
            log_file.flush()
            return ("fix validated but could not be written back to the record "
                    "(harvest or storage failure — see log)")
        return None

    # `_max_repair_rounds()` is evaluated as a kwarg here, before the core's own
    # finally can run; a malformed knob would otherwise leak the caller-held lock
    # (start_job never releases). Mirror stream_agent: release on any exit. release
    # is idempotent, so the core's own release_fn on the normal path is a no-op.
    final_success = None
    try:
        for frame in stream_agent_core(
            key=run_key,
            prep_result=prep_result,
            agent_cli=agent_cli,
            log_path=log_path,
            log_header=f"=== fix {model_id} @ {ts} sha={revision} ===",
            launch_banner="Fixing spec...",
            procs_dict=_model_procs,
            owns=owns,
            locks_lock=_locks_lock,
            release_fn=release,
            on_success=_on_success,
            env=agent_env,
            hard_cap_sec=FIX_AGENT_SEC,
            round_budget_sec=ROUND_BUDGET_SEC,
            timeout_hint=FIX_TIMEOUT_KNOB,
            round_timeout_hint=ROUND_TIMEOUT_KNOB,
            repair_prompt_fn=_repair_prompt_fn(model_id),
            max_repair_rounds=_max_repair_rounds(),
        ):
            if frame.startswith("data: "):
                try:
                    evt = json.loads(frame[len("data: "):].strip())
                except (ValueError, json.JSONDecodeError):
                    evt = None
                if (evt and evt.get("type") == "log" and evt.get("text")
                        and evt.get("author") == "agent"):
                    said.append(str(evt["text"]))
                if final_success is None and evt and evt.get("type") == "done":
                    final_success = bool(evt.get("success"))
            yield frame
    finally:
        # What this run did with each item it was given. Read from the run's
        # own words against the order the prompt showed: an item it applied
        # or declined is settled, one it never mentioned is still
        # outstanding (`work_order.Answers`), which is how a repair loop
        # tells a round that moved from a round that did not.
        prep_result["answers"] = Answers.read("\n\n".join(said), order)
        release(run_key)
        stamp = {**prep_result, "user_id": (
            prep_result.get("user_id")
            or prep_result.get("fixer_id")
            or prep_result.get("owner_scope"))}
        if final_success is None:
            final_success = False
        _upload_run_log(model_id, stamp, run_key, log_path, final_success)
