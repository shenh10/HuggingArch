"""Per-user spec-generation records (Phase 1).

Wraps public.spec_generations. The three writes that decide on the rows
already there run as one locked transaction each, in SQL
(supabase/init.sql; added by migration 0002, since folded):
    record             — a successful run's spec becomes the working candidate
                         (`record_generation`)
    record_pending     — an engine-blocked run's spec becomes the pending record
                         (`record_pending_generation`)
    transition_pending — a re-check or a Fix moves the pending record on
                         (`transition_pending_generation`)
Statuses and their sets come from `backend.spec_worker.outcome`.
    (admin reads go through the get_spec_generations* RPCs, called from
     backend/service/routes/admin.py — same pattern as cached_specs)

Service-layer module: the OSS core (`backend.spec_worker.worker`) calls
`record` through a lazy import guarded by `supabase_env.configured()`, exactly
like `backend.service.shared_spec_cache`. That keeps the core↔service boundary
test (tests/meta/test_service_layout.py) happy — nothing here is imported at
core module top level.

The writes never raise: a records outage comes back as the `failed` record
outcome, which the run reports beside its verdict.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import NamedTuple, Optional, Sequence

import httpx

from backend import supabase_env, supabase_rest
from backend.service import github as _github
from backend.spec_worker.outcome import (
    PENDING,
    SERVABLE,
    GenerationStatus,
    RecordOutcome,
)


logger = logging.getLogger(__name__)


class SpecGenerationsUnavailable(Exception):
    """Supabase did not answer a spec_generations read.

    A miss is `None`. This is an outage: callers must not report it as
    "no such generation". The app turns it into one 503 in one place
    (`service/ha_api.py`), reading the two fields below.

    It stays an EXCEPTION for as long as it crosses a job boundary. A door
    that runs the read itself may answer it in that door's language, but work
    that is memoised cannot: `api.offload` keys a job by its arguments and
    holds a result whose caller gave up for `_HOLD_S` (ten minutes), so an
    outage turned into a value there would answer the next ten minutes of
    requests for a database that came back in one second. A task that RAISED
    is dropped instead (`offload._settle`), and the next request asks the
    records again.
    """

    def __init__(self, *args, subject: str = "your saved specs",
                 by_operator: bool = False):
        super().__init__(*args)
        #: what the caller could not be told about, in that one sentence —
        #: said by the read that failed, because only it knows whose records
        #: it was reading: an admin opening a contributor's record is not
        #: told about "your saved specs"
        self.subject = subject
        #: True when no retry can help — this deployment cannot serve
        #: records at all (no store configured, or a schema this build is
        #: ahead of), so the move is the operator's and not the user's
        self.by_operator = by_operator


#: The record fields every full read returns: the bundle, where the record
#: stands, and — for a pending record — why (0003 `pending_detail`).
#: What the account and "my models" lists are drawn from: a record without
#: its bundle, and without the fields only a whole read needs. One
#: declaration, because the lists are two readers of it.
_SUMMARY_COLUMNS = ("id,model_id,agent_cli,status,pr_url,created_at,"
                    "pending_detail,blocked_engine_version,offers_component")

#: A whole record: the summary, the bundle a version keeps, and the fields a
#: writer needs. Derived from the summary so a column that belongs to both —
#: `offers_component` is one — is declared once; the two are not one set
#: because the lists deliberately leave the heavy columns behind.
_RECORD_COLUMNS = (f"{_SUMMARY_COLUMNS},user_id,revision,run_started_at,"
                   "spec_yaml,snapshot_json,new_component_yamls")

#: A whole record bundle — identity, components, and the snapshot the fix was
#: judged against — is hundreds of kilobytes. The service's 10-second default
#: is for metadata-shaped writes; a bundle write can legitimately still be in
#: flight then, and Agent Fix would throw away a validated repair as a storage
#: failure.
_BUNDLE_WRITE_TIMEOUT = 60.0


def _project_pending(row: dict) -> dict:
    """Split `pending_detail` into the names callers already use. Storage
    is one jsonb; blocked vs repair is `status`. A payload that never went
    through this column (tests, pre-0003 rows) is left as it arrived."""
    if "pending_detail" not in row:
        return row
    detail = row.pop("pending_detail")
    status = row.get("status")
    if status == GenerationStatus.BLOCKED_BY_ENGINE.value:
        row["engine_gaps"] = detail or []
        row["repairable_errors"] = None
    elif status == GenerationStatus.NEEDS_REPAIR.value:
        row["repairable_errors"] = detail or []
        row["engine_gaps"] = None
    else:
        row["engine_gaps"] = None
        row["repairable_errors"] = None
    return row


def _write_rpc(fn: str, body: dict) -> dict:
    """Call one of the conditional write RPCs (migration 0002) as the
    service role. Each decides and writes inside one locked transaction and
    answers `{"outcome": ...}`; any storage failure comes back as the
    `failed` outcome with its reason, never as an exception."""
    url, key = supabase_env.service_role()
    try:
        with httpx.Client(timeout=_BUNDLE_WRITE_TIMEOUT) as client:
            r = client.post(f"{url}/rest/v1/rpc/{fn}", json=body,
                            headers=supabase_rest.service_headers(key))
    except httpx.RequestError as e:
        logger.warning(f"{fn} errored: {e}")
        return {"outcome": RecordOutcome.FAILED.value, "reason": str(e)[:200]}
    if r.status_code >= 400:
        logger.warning(f"{fn} failed: {r.status_code} {r.text[:200]}")
        return {"outcome": RecordOutcome.FAILED.value,
                "reason": f"{r.status_code} {r.text[:200]}"}
    try:
        out = r.json()
    except ValueError:
        out = None
    if not isinstance(out, dict) or "outcome" not in out:
        logger.warning(f"{fn} answered without an outcome: {r.text[:200]}")
        return {"outcome": RecordOutcome.FAILED.value,
                "reason": f"{fn} answered without an outcome"}
    return out


def record(
    *,
    model_id: str,
    user_id: str,
    spec_yaml: str,
    snapshot_json: Optional[dict] = None,
    new_component_yamls: Optional[list[dict]] = None,
    agent_cli: Optional[str] = None,
    agent_model: Optional[str] = None,
    run_started_at: Optional[str] = None,
    offers_component: Optional[str] = None,
) -> dict:
    """Record a successful run's spec as the (user, model)'s working
    candidate (`record_generation`): the newest `MUTABLE` row is overwritten
    in place, else a `generated` row is inserted beside any frozen ones; a
    pending record from a run that began earlier is dropped, one from a run
    that began later stays. Returns the record outcome (`done.record`):
    `recorded` with the id, `failed` with the reason, or `none` when there
    is no user or no Supabase.

    Called from the spec-worker post-success hook with `user_id` = the
    triggering user's auth.users.id (JWT `sub`). Anonymous / single-user
    runs pass no user.

    `offers_component` names the component this bundle offers as a module of
    its own, when it does. It is sticky: a write that names none leaves the
    standing value alone (migration 0029), so only a turn that writes a
    module declares it, and no later write has to remember to."""
    if not supabase_env.configured() or not user_id:
        return {"outcome": RecordOutcome.NONE.value}
    return _write_rpc("record_generation", {
        "p_user_id": user_id,
        "p_model_id": model_id,
        "p_spec_yaml": spec_yaml,
        "p_snapshot_json": snapshot_json or {},
        "p_new_component_yamls": new_component_yamls or [],
        "p_agent_cli": agent_cli,
        "p_agent_model": agent_model,
        "p_run_started_at": run_started_at or _now(),
        "p_offers_component": offers_component,
    })


def record_pending(
    *,
    model_id: str,
    user_id: str,
    spec_yaml: str,
    engine_gaps: list,
    engine_version: str,
    snapshot_json: Optional[dict] = None,
    new_component_yamls: Optional[list[dict]] = None,
    agent_cli: Optional[str] = None,
    agent_model: Optional[str] = None,
    run_started_at: Optional[str] = None,
    offers_component: Optional[str] = None,
) -> dict:
    """Record an engine-blocked run's spec as the (user, model)'s pending
    record (`record_pending_generation`), beside — never over — its valid
    records. `stale` when a record of this (user, model) holds a bundle from
    a run that began later; else the pending record is inserted or
    overwritten. Same outcome shape as `record`.

    It carries `offers_component` for the same reason `record` does, and it
    is the write that gives a module blocked on its first turn its kind: a
    record born without it would be read as a plain model by the next turn."""
    if not supabase_env.configured() or not user_id:
        return {"outcome": RecordOutcome.NONE.value}
    return _write_rpc("record_pending_generation", {
        "p_user_id": user_id,
        "p_model_id": model_id,
        "p_spec_yaml": spec_yaml,
        "p_snapshot_json": snapshot_json or {},
        "p_new_component_yamls": new_component_yamls or [],
        "p_agent_cli": agent_cli,
        "p_agent_model": agent_model,
        "p_engine_gaps": engine_gaps,
        "p_engine_version": engine_version,
        "p_run_started_at": run_started_at or _now(),
        "p_offers_component": offers_component,
    })


def transition_pending(
    record_id: str,
    *,
    expected_revision: int,
    to: GenerationStatus,
    engine_gaps: Optional[list] = None,
    repairable_errors: Optional[list] = None,
    engine_version: Optional[str] = None,
) -> dict:
    """Refresh a pending record in place as `to` (`blocked_by_engine` with
    its gaps and the engine version, or `needs_repair` with the errors the
    writer resolves), if it is still the record read at `expected_revision`;
    `conflict` otherwise (`transition_pending_generation`)."""
    return _transition(record_id, expected_revision, to.value, {
        "p_engine_gaps": engine_gaps,
        "p_repairable_errors": repairable_errors,
        "p_engine_version": engine_version,
    })


def promote_pending(
    record_id: str,
    *,
    expected_revision: int,
    spec_yaml: Optional[str] = None,
    new_component_yamls: Optional[list] = None,
    agent_cli: Optional[str] = None,
    agent_model: Optional[str] = None,
    run_started_at: Optional[str] = None,
) -> dict:
    """Make a pending record the working candidate, if it is still the
    record read at `expected_revision` (`conflict` otherwise) — with the
    bundle given here (a Fix's result, from the run that began at
    `run_started_at`), else its own. The same lock and the same overwrite
    as a successful generation: the newest `MUTABLE` record takes the bundle
    and the pending record is dropped; with none, the pending record itself
    becomes `generated`. When a valid record from a later run stands, the
    pending record is dropped instead (`superseded`)."""
    return _transition(record_id, expected_revision, PROMOTE, {
        "p_spec_yaml": spec_yaml,
        "p_new_component_yamls": new_component_yamls,
        "p_agent_cli": agent_cli,
        "p_agent_model": agent_model,
        "p_run_started_at": run_started_at,
    })


#: `transition_pending_generation`'s `p_to` for a promotion; every other
#: value it takes is a pending status.
PROMOTE = "promote"


def _transition(record_id: str, expected_revision: int, to: str,
                fields: dict) -> dict:
    if not supabase_env.configured():
        return {"outcome": RecordOutcome.NONE.value}
    return _write_rpc("transition_pending_generation", {
        "p_id": record_id, "p_expected_revision": expected_revision,
        "p_to": to, **fields})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get(client, base, params, headers, select: str,
         ahead_ok: str) -> httpx.Response:
    """GET `select` plus `ahead_ok`, the one column this read may be ahead of
    the schema on; the same read without it when the answer says this
    database has not got THAT column.

    Two questions, each asked of its owner: whether the answer means "the
    schema has not got what this build named" is
    `supabase_rest.is_schema_behind`, said in one place for every reader of a
    PostgREST failure; WHICH column it was about is the answer's own, and it
    is matched against the one this read declared it can live without. Any
    other column raises instead, with `by_operator` (`_read`): dropping
    `offers_component` from a read would answer a question about somebody's
    module with silence, and silence is what this whole entry exists to
    stop."""
    if ahead_ok:
        r = client.get(base, params={**params, "select": f"{select},{ahead_ok}"},
                       headers=headers)
        if not (supabase_rest.is_schema_behind(r.status_code, r.text)
                and ahead_ok in (r.text or "")):
            return r
    return client.get(base, params={**params, "select": select}, headers=headers)


#: PostgREST filters on a record's status against the pending set: the
#: plain writes below never touch a pending record (it moves on only through
#: `transition_pending` / `promote_pending`, or is discarded whole).
_NOT_PENDING = f"not.in.({','.join(sorted(s.value for s in PENDING))})"
_IS_PENDING = f"in.({','.join(sorted(s.value for s in PENDING))})"


class _Rows(NamedTuple):
    """A table a read below answers from: its name, and the one column this
    build may be ahead of the schema on (`_get`).

    One value and not two arguments, because the pair belongs together: a
    reader that passed a table with another table's droppable column would
    spend a round trip per read discovering that, or drop a column the
    schema does have."""
    table: str
    ahead_ok: str = ""


#: A record is overwritten in place by every turn, hand edit and fix;
#: `change`-keyed copies of every content it has held are rows of the second
#: table (migration 0028). Both are read through `_read`, so what a read
#: that could not be made IS has one decider, said once.
_RECORDS = _Rows("spec_generations", ahead_ok="agent_model")
_VERSIONS = _Rows("spec_generation_versions")


def _svc(table: str = _RECORDS.table) -> tuple[str, dict]:
    """(rest_base_url, service-role headers)."""
    url, key = supabase_env.service_role()
    return f"{url}/rest/v1/{table}", supabase_rest.service_headers(key)


def _read(what: str, params: dict, columns: str,
          subject: str = "your saved specs",
          rows: _Rows = _RECORDS) -> list[dict]:
    """The rows a read of this table answers, or
    `SpecGenerationsUnavailable` — never an empty answer standing in for a
    read that did not happen.

    A miss here is a 200 with no rows: PostgREST says so, and it is the only
    thing that means "there is no such record". Anything else — a transport
    error, a 5xx, a rotated key's 401/403, a gateway's 429, a column this
    deployment selects and the database has not got (42703) — is the table
    not answering, and the four readers below returned the SAME SHAPE for it
    as for a true miss: `None`, or `[]`.

    WHOSE move it then is comes off the answer too, and that is the half this
    read used to leave unsaid: a schema behind this build
    (`supabase_rest.is_schema_behind`) is the operator's to fix and nobody
    else's, so it does not reach a person as "try again in a moment" about a
    database that is perfectly well. Here, because the column lists above are
    declared HERE: this module is what names a column the database may not
    have got yet.

    Which is why this is not a flag. The readers used to take `strict`,
    default off, and a caller got the truth by remembering to ask for it:
    "could not ask" reached the account page as "you have written no specs",
    reached `/repair` as "No such generation", and reached a PR run as "the
    record is gone". Every caller that ever passed the flag passed it TRUE,
    because every one of them goes on to tell a person something definite —
    so the tolerant default served nobody and cost whoever forgot it. The
    rule has one home now, and a caller that means to carry on through an
    outage says so where a reader can see it, by catching the exception.

    A deployment with no store raises too, rather than reporting an empty
    table. Nobody reaches here that way by design — `records._hosted()`
    gates on this same predicate and serves files instead — so the one way
    to arrive is a deployment that is half configured, and that case used to
    be the whole bug over again: `jwt_verification_available()` needs only
    the URL, so a server whose service key went missing still logged people
    in and still told them they had written no specs."""
    if not supabase_env.configured():
        raise SpecGenerationsUnavailable(
            f"{rows.table} {what}: no records store is configured",
            subject=subject, by_operator=True)
    base, headers = _svc(rows.table)
    try:
        with httpx.Client(timeout=10.0) as client:
            r = _get(client, base, params, headers, columns, rows.ahead_ok)
    except httpx.RequestError as e:
        logger.warning(f"{rows.table} {what} errored: {e}")
        raise SpecGenerationsUnavailable(f"{rows.table} {what}: {e}",
                                         subject=subject) from e
    if r.status_code >= 400:
        logger.warning(
            f"{rows.table} {what} failed: {r.status_code} {r.text[:200]}")
        raise SpecGenerationsUnavailable(
            f"{rows.table} {what} {r.status_code}", subject=subject,
            by_operator=supabase_rest.is_schema_behind(r.status_code, r.text))
    return [_project_pending(row) for row in (r.json() or [])]


def list_for_user(user_id: str) -> list[dict]:
    """Summary of a user's own generation records (newest first) for the
    account 'My spec generations' view. Omits the heavy spec_yaml payload.

    Empty means the user owns none; a table that could not be read raises
    (`_read`), because this list IS the page and an empty one is a sentence
    about the user's work."""
    return _read("list", {"user_id": f"eq.{user_id}",
                          "order": "created_at.desc"}, _SUMMARY_COLUMNS)


def _by_id(what: str, record_id: str, scope: dict,
           subject: str) -> Optional[dict]:
    """The one row of this table with that id (within `scope`), or None.

    `spec_generations.id` is a uuid (`supabase/init.sql`), so a value that is
    not one names no row, and that is decided from the column's declared type
    instead of by asking: PostgREST answers `id=eq.undefined` with
    400 / 22P02 `invalid input syntax for type uuid`, which is the table
    saying "that is not an id" — a miss, not an outage. Reading it as an
    outage is what sent a stale bookmark to "the database could not be read,
    retry in a moment", about a database that was perfectly well and a
    retry that could never succeed. Deciding it here also leaves `_read`
    with ONE meaning for a 400, rather than a second table of error codes
    inside it."""
    try:
        rid = uuid.UUID(str(record_id))
    except ValueError:
        return None
    # The PARSED value, not the text: `uuid.UUID` is a strict superset of
    # what Postgres accepts — it strips a `urn:uuid:` prefix and surrounding
    # braces, which PG rejects — so passing the text on would let
    # `urn:uuid:<valid>` through this gate and straight back into the 400
    # it exists to prevent. Sending `rid` closes both sides at once: what
    # this function accepts is exactly what the column accepts.
    rows = _read(what, {"id": f"eq.{rid}", **scope}, _RECORD_COLUMNS, subject)
    return rows[0] if rows else None


def get(record_id: str) -> Optional[dict]:
    """Fetch one generation record (full payload incl. spec_yaml / components /
    snapshot) by id. `None` is a record that is not there; a read that could
    not be made raises (`_read`)."""
    # Unscoped: its callers are the admin routes and a PR run, acting on
    # somebody else's record as often as their own.
    return _by_id("get", record_id, {}, "this record")


def get_for_user(record_id: str, user_id: str) -> Optional[dict]:
    """Fetch one of the caller's OWN generation records (full payload incl.
    spec_yaml / components / snapshot), scoped by user_id. `None` covers both
    a miss and a record owned by somebody else, so the account detail route
    answers one 404 for the two and never leaks a record's existence to a
    non-owner. A read that could not be made raises (`_read`). Mirrors
    get()'s columns with an owner filter."""
    return _by_id("get_for_user", record_id, {"user_id": f"eq.{user_id}"},
                  "this spec of yours")


#: The records the Inspector analyses and a Refine starts from.
SERVED = SERVABLE | {GenerationStatus.BLOCKED_BY_ENGINE}


def served_row(rows: Sequence[dict]) -> Optional[dict]:
    """Which of one (user, model)'s records is the one that serves, given
    them newest first; None when the pair has no record at all.

    A valid record always wins: the newest `SERVABLE` one — `closed`
    included, since a PR closed unmerged says nothing about the spec. With
    no valid record, the `blocked_by_engine` record: its spec is right and
    analyses on every deployment the engine supports. With neither, the
    newest other record (`needs_repair`, `rejected`) — the caller does not
    analyse or seed from it (`SERVED`), but the user does have a spec of the
    model, so it is not a missing spec either: nothing generates one by
    itself.

    The ranking alone, with no read of its own, because more than one
    reader has to agree on it: a list read returns EVERY row of a pair, and
    a consumer that folds those rows to "my record of this model"
    (`routes/modules._own_graph_modules`) must land on the row the serving
    read would, since that is the only one whose overlay is ever built.
    `serving_generation` is this rule plus the read."""
    for rank in (SERVABLE, {GenerationStatus.BLOCKED_BY_ENGINE}):
        row = next((row for row in rows if row.get("status") in rank), None)
        if row is not None:
            return row
    return rows[0] if rows else None


def serving_generation(user_id: str, model_id: str) -> Optional[dict]:
    """The user's record the Inspector answers `model_id` with (full
    payload), or None when the user has no record of the model at all. Which
    row that is, is `served_row`'s rule.

    A read that fails raises SpecGenerationsUnavailable (`_read`, like every
    read of this table): an outage is not "no record", which would start a
    paid generation."""
    return served_row(_read("serving", {"user_id": f"eq.{user_id}",
                                        "model_id": f"eq.{model_id}",
                                        "order": "created_at.desc"},
                            _RECORD_COLUMNS))


def set_status(
    record_id: str,
    status: str,
    *,
    user_id: Optional[str] = None,
    pr_url: Optional[str] = None,
    contributed_at: Optional[str] = None,
) -> bool:
    """Transition a record's status (service-role PATCH). When `user_id` is
    given the update is scoped to that owner (so a user can only move their own
    row) — used by the user-facing create-pr action; admin actions omit it.
    A pending record is never matched (`discard_pending` removes one): it
    leaves pending only by promotion, which the database enforces too."""
    if not supabase_env.configured():
        return False
    base, headers = _svc()
    params = {"id": f"eq.{record_id}", "status": _NOT_PENDING}
    if user_id:
        params["user_id"] = f"eq.{user_id}"
    patch: dict = {"status": status}
    if pr_url is not None:
        patch["pr_url"] = pr_url
    if contributed_at is not None:
        patch["contributed_at"] = contributed_at
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.patch(base, params=params,
                             headers={**headers, "Prefer": "return=representation"},
                             json=patch)
        if r.status_code >= 400:
            logger.warning(f"spec_generations patch failed: {r.status_code} {r.text[:200]}")
            return False
        # return=representation → the updated rows. Empty when the (owner-)scoped
        # filter matched nothing — a wrong owner or missing record — so callers
        # (create-pr / admin-reject / sync_pr_status) can tell a real transition
        # from a silent no-op instead of always reporting success on a 204.
        return bool(r.json())
    except httpx.RequestError as e:
        logger.warning(f"spec_generations patch errored: {e}")
        return False


def update_spec(
    record_id: str,
    *,
    spec_yaml: str,
    new_component_yamls: list,
    user_id: Optional[str] = None,
    snapshot_json: Optional[dict] = None,
) -> bool:
    """Replace a record's spec bundle IN PLACE (service-role PATCH). Used by the
    agent-fix flow: a scoped repair rewrites the record's own draft rather than
    appending a new generation row. `snapshot_json`, when given, replaces the
    record's snapshot with the one the fix ran against, so the checkpoint
    facts a PR ships are the ones the spec was last judged on. When `user_id` is given the update is scoped
    to that owner. `return=representation` so a wrong-owner / missing-record
    no-op is distinguishable from a real update (empty list vs non-empty).
    A pending record is never matched: its fix lands by `promote_pending`."""
    if not supabase_env.configured():
        return False
    base, headers = _svc()
    params = {"id": f"eq.{record_id}", "status": _NOT_PENDING}
    if user_id:
        params["user_id"] = f"eq.{user_id}"
    patch = {
        "spec_yaml": spec_yaml,
        "new_component_yamls": new_component_yamls or [],
    }
    if snapshot_json:
        patch["snapshot_json"] = snapshot_json
    try:
        with httpx.Client(timeout=_BUNDLE_WRITE_TIMEOUT) as client:
            r = client.patch(base, params=params,
                             headers={**headers, "Prefer": "return=representation"},
                             json=patch)
        if r.status_code >= 400:
            logger.warning(f"spec_generations spec update failed: {r.status_code} {r.text[:200]}")
            return False
        return bool(r.json())
    except httpx.RequestError as e:
        logger.warning(f"spec_generations spec update errored: {e}")
        return False


def discard_pending(record_id: str) -> bool:
    """An admin's rejection of a pending record: the record is deleted (its
    reviews cascade), never turned `rejected` — a rejected row is a working
    candidate, and a pending record must not become a second one. True only
    when a pending row was deleted."""
    if not supabase_env.configured():
        return False
    base, headers = _svc()
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.delete(base, params={"id": f"eq.{record_id}", "status": _IS_PENDING},
                              headers={**headers, "Prefer": "return=representation"})
        if r.status_code >= 400:
            logger.warning(f"spec_generations discard failed: {r.status_code} {r.text[:200]}")
            return False
        return bool(r.json())
    except httpx.RequestError as e:
        logger.warning(f"spec_generations discard errored: {e}")
        return False


def delete_for_user(record_id: str, user_id: str) -> bool:
    """Delete one of the caller's OWN generation records (service-role DELETE
    scoped by user_id). `merged` records and `contributed` records with an open
    PR are NOT deletable — dropping one would orphan the PR reconciliation. A
    `contributed` record whose PR was never opened (`pr_url` null) is. Reviews of the record
    cascade (0030). Returns True only when a row was actually deleted — an
    empty result means wrong owner / protected status / missing record, so the
    route can answer 404 instead of claiming success on a no-op."""
    if not supabase_env.configured():
        return False
    base, headers = _svc()
    params = {
        "id": f"eq.{record_id}",
        "user_id": f"eq.{user_id}",
        "or": "(status.not.in.(contributed,merged),and(status.eq.contributed,pr_url.is.null))",
    }
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.delete(base, params=params,
                              headers={**headers, "Prefer": "return=representation"})
        if r.status_code >= 400:
            logger.warning(f"spec_generations delete failed: {r.status_code} {r.text[:200]}")
            return False
        return bool(r.json())
    except httpx.RequestError as e:
        logger.warning(f"spec_generations delete errored: {e}")
        return False


#: What the versions of one spec are read for: the subject that read names
#: when it could not be made (`SpecGenerationsUnavailable.subject`). The
#: person who asked for the history of one spec is not told about all of
#: their saved specs.
_VERSIONS_SUBJECT = "the versions of this spec of yours"


def versions(user_id: str, model_id: str) -> list[dict]:
    """The user's versions of a model, newest first, without their content.

    The same read entry as the records themselves (`_read`), because "could
    this read be made" is one question: a version read of its own answered a
    transport failure and an unconfigured deployment by letting whatever it
    hit out raw, and `/api/spec/describe/versions` was a bare 500 instead of
    the one sentence."""
    return _read("versions", {
        "user_id": f"eq.{user_id}", "model_id": f"eq.{model_id}",
        "order": "id.desc"}, "id,created_at,change",
        _VERSIONS_SUBJECT, _VERSIONS)


def version(user_id: str, model_id: str, version_id: int) -> Optional[dict]:
    """One of the user's versions of a model with its content, or None."""
    rows = _read("version", {
        "id": f"eq.{int(version_id)}",
        "user_id": f"eq.{user_id}", "model_id": f"eq.{model_id}"},
        "id,created_at,change,spec_yaml,snapshot_json,new_component_yamls",
        _VERSIONS_SUBJECT, _VERSIONS)
    return rows[0] if rows else None


def sync_pr_status(record: dict) -> Optional[str]:
    """Reconcile a record's status against its PR, best-effort. Returns the new
    status if it changed (and was persisted), else None.

    There is no webhook infra: PR state is reconciled lazily when a record is
    viewed (poll-on-view). Only a record that carries a `pr_url` and has not
    already `merged` is checked; a still-open PR is left untouched. A PR that
    merged flips to `merged`; a PR closed without merging flips to `closed` —
    distinct from `rejected`, which is an admin's decision made *before* a PR
    ever existed. Guarding on `!= "merged"` keeps merged terminal even if a
    previously-closed PR is reopened and later lands. `rejected` is likewise
    terminal — an admin's decision the PR reconciler must never override.
    """
    pr_url = record.get("pr_url")
    if not pr_url or record.get("status") in ("merged", "rejected"):
        return None
    state = _github.pr_merged_state(pr_url)
    new = "merged" if state == "merged" else ("closed" if state == "closed" else None)
    if not new or new == record.get("status"):
        return None
    if set_status(record["id"], new):
        return new
    return None
