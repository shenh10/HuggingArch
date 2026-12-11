#!/usr/bin/env bash
# What each gate runs — the tests, and the checks beside them. One
# definition; the workflows and a person before pushing both call it.
#
# Why this file exists. "The set the gate runs" used to be stated only inside
# the workflow that ran it: `.github/workflows/test.yml` for the push / PR
# gate, `regression.yml` for its other half, `deploy.yml` for the release's
# own subset, `pins.yml` for the pinned measurements. A person who wanted to
# run the gate before pushing had to read a workflow and retype the command,
# so the question "did the gate pass on the merge result?" had no answer
# anyone could produce. On 2026-12-10, 26 commits each reviewed twice and
# each run with `-m regression` went to main together; nothing had run the
# push gate's own set on the merge result, three reds nobody had seen landed,
# and the release gate stopped the deploy. The two roots-and-exclusions
# spellings (test.yml and regression.yml) were also already a pair that
# nothing compared: a third network-hitting test file had to be remembered
# in both.
#
# Usage:
#   scripts/ci_gates.sh <gate> [extra pytest args…]
#   scripts/ci_gates.sh list                # the gate names
#   GATE_JOBS=8 scripts/ci_gates.sh full    # fewer workers than the default
#
# Each gate answers a different question, and says which one above its own
# `gate_*` function below. They are named once each, not merged: a release
# asks something the push gate does not.
set -euo pipefail
cd "$(dirname "$0")/.."

# Workers are a property of the machine, not of the gate: `-n` changes how
# fast the same tests run, never which ones. Under CI the machine is the
# runner and `auto` is right. Locally `auto` counts the host's visible CPUs,
# which on a cgroup-limited box overshoots badly (112 visible, 12 allowed),
# so a local run budgets from the quota instead, less two so a 12-CPU
# budget runs ~10 workers and leaves the box responsive. Lower it further
# with GATE_JOBS when something else is using the machine.
#
# Both cgroup generations are read, because a box that reports neither gets
# `auto` — and `auto` on a limited box is the overshoot this exists to
# avoid, so "I could not find the quota" must not look like "there is no
# quota". The two answers leave by different exits: 1 says the box told us
# it has no limit, 2 says it would not tell us, and the second one says so
# on stderr. v2 states quota and period on one line in `cpu.max` (`max`
# when unlimited); v1 states them in two files, with `-1` for unlimited.
cpu_quota() {
  local quota period
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r quota period < /sys/fs/cgroup/cpu.max
  elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ] \
    && [ -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]; then
    read -r quota < /sys/fs/cgroup/cpu/cpu.cfs_quota_us
    read -r period < /sys/fs/cgroup/cpu/cpu.cfs_period_us
    [ "$quota" = -1 ] && quota=max
  else
    return 2
  fi
  [ "$quota" = max ] && return 1
  echo $(( quota / period ))
}

default_jobs() {
  local allowed status=0
  if [ -n "${CI:-}" ]; then
    echo auto
    return
  fi
  allowed="$(cpu_quota)" || status=$?
  if [ "$status" = 2 ]; then
    echo "ci_gates: no cgroup cpu quota readable, so workers fall back to" \
      "-n auto, which counts every visible CPU. On a limited box that" \
      "overshoots; set GATE_JOBS to what this machine can spare." >&2
  fi
  if [ "$status" != 0 ]; then
    echo auto
    return
  fi
  echo $(( allowed > 3 ? allowed - 2 : 1 ))
}

# The suite, minus two files. `full` and `regression` are the two halves of
# one partition over these roots, so the roots and the exclusions are
# written here once.
#
# tests/backend/hf/test_hf_models.py reaches outside the repository: it takes
# the Hugging Face token out of the repo `.env` and analyzes six live hub ids
# with `trust_remote_code=True`, so it needs the network and a credential.
#
# tests/backend/spec_worker/test_spec_worker.py has no reason that holds
# today. The reason written here until this commit — "drives a live
# coding-agent CLI" — is false: the file is 22 unit tests over the prompt
# builder, `get_agent_cli()`, the Codex event parser and `_verify_spec_output`
# with the writes patched, it starts no subprocess, and it passes in 4.6 s
# offline. Its ~30 sibling files in the same directory all run in `full`; the
# name of this one matches the package, which is the likeliest way it was
# picked. Removing the exclusion changes what `full` collects (+22), which is
# a decision with its own oracle, so it is left here and named for what it
# is rather than given a reason that reading the file disproves.
SUITE=(
  tests/
  --ignore=tests/backend/hf/test_hf_models.py
  --ignore=tests/backend/spec_worker/test_spec_worker.py
)

# `--dist loadfile` hands out a file at a time, so a module-scoped fixture is
# built on one worker rather than on each. `--timeout` fails a stuck test by
# name instead of letting the job timeout kill everything silently, and
# `--durations` names what to make faster next.
#
# `--no-sync`: running the gate must not change the environment it is
# measuring. Every workflow that calls this entry has already run
# `uv sync --frozen`, so in CI there is nothing left to sync; locally the
# repository's worktrees symlink one shared `.venv`, and `uv run` syncs
# through the symlink — a `uv run` from a worktree whose lock differs
# installs or removes packages in the venv every other worktree is using.
run() {
  exec uv run --no-sync pytest "$@" ${EXTRA[@]+"${EXTRA[@]}"}
}

# A gate is not only pytest, so neither is its set. These two used to be
# steps in `test.yml` and `deploy.yml` beside the pytest step, which left
# "the set the gate runs" true of the pytest part and false of the gate: a
# person who ran the entry and went green could still be stopped by ruff or
# by a corpus pin. They run before pytest, so a failure surfaces in seconds
# rather than after the suite.
#
# `.` — the whole repository, not `backend/`. The gate used to measure one
# package of it, so every finding in `kernel_bench/` (production code: the
# measured-kernel producer), `tools/`, `scripts/` and `tests/` was invisible:
# 18 of them had accumulated unseen, including a duplicate `rms_normalise`
# and two dict keys declared twice in `kernel_bench/`. Whole-repo is 1,215
# files and still ~60 ms. It catches the class pytest does not: a missing
# `from collections import Counter` in backend/arch/validate/_matching.py sat
# in the codebase from the first commit, with five sibling F821s hidden under
# `from __future__ import annotations` (PEP 563 keeps annotations as strings,
# so an undefined name is never resolved at runtime).
lint() {
  uv run --no-sync ruff check .
}

# Every snapshot has its key in every required corpus pin, no pin keeps a key
# for a snapshot that is gone, and the README counts are stated once each and
# match the repository.
pin_keys() {
  uv run --no-sync python -m tools.corpus_admit verify
}

# Is this commit green? The push / PR gate — the authority for "the tests
# pass". Everything except what `regression` marks (pyproject's addopts
# deselects that mark).
gate_full() {
  lint
  pin_keys
  run "${SUITE[@]}" \
    -n "$JOBS" --dist loadfile --timeout=600 --durations=30 -q --tb=short
}

# Do the every-model and minutes-long checks pass? `full`'s other half over
# the same roots. Run by hand before a release or after an engine change
# (regression.yml, manual trigger).
gate_regression() {
  run "${SUITE[@]}" -m regression \
    -n "$JOBS" --dist loadfile --timeout=900 --durations=30 -q --tb=short
}

# Can this build serve on its own, in a few minutes? Run after `full` has
# already passed on the commit, so the 90-minute suite is not run twice, and
# in the deploy job's own freshly installed environment. It is also the only
# gate a deploy has when the emergency path (`skip_tests` /
# `[emergency-deploy]` in deploy.yml) skips waiting for `full`.
#
# What a release must do on its own: the web app builds, the shared web/src
# modules still behave as their contract tests say, the service layer stays
# out of the core, and the app answers its root, health, cache-header,
# estimate, model-list and agent endpoints. The model-list entry
# (`test_supported_models_api.py`) used to collect nothing here — its one
# test walked every model through `/analyze` and was `regression`-marked — so
# this sentence named an endpoint the gate never asked about; the file now
# also holds the one request that asks it. test_web_unit_tests.py is in this
# list and not only in `full` because it fails rather than skips when the
# Node toolchain is missing under CI, so a release cannot go out with the
# shared modules unchecked.
gate_release() {
  lint
  run \
    tests/frontend/test_web_build.py \
    tests/frontend/test_web_unit_tests.py \
    tests/meta/test_service_layout.py \
    tests/backend/api/test_react_root.py \
    tests/backend/api/test_health_drain.py \
    tests/backend/api/test_cache_headers.py \
    tests/backend/api/test_inference_api.py \
    tests/backend/api/test_supported_models_api.py \
    tests/backend/api/test_agent_backends.py \
    -n "$JOBS" --dist loadfile --timeout=600 -q --tb=short
}

# Do the measurements written down in the repository still match what the code
# produces? Nightly (pins.yml). The targets are derived from the pin registry,
# which already declares who compares each pinned file.
#
# `-m ""` is required: the default addopts is `-m 'not regression'`, and the
# pinned goldens are exactly what that deselects. An empty lane would be a
# green run that compared nothing, which is the failure this lane exists to
# prevent, so it is an error — and so is a lane that printed some targets and
# then died, which is the same green over fewer comparisons. Command
# substitution is what makes the second one visible: `mapfile < <(…)` reports
# the status of `mapfile`, so a lane that exited 3 after printing 2 of 25
# targets ran those 2 and the gate passed.
gate_pins() {
  local lane=() printed
  printed="$(uv run --no-sync python -m tools.corpus_pins.lane)" || exit
  if [ -z "$printed" ]; then
    echo "the pin registry named no targets; nothing would be compared" >&2
    exit 1
  fi
  mapfile -t lane <<< "$printed"
  echo "comparing ${#lane[@]} pinned targets:"
  printf '  %s\n' "${lane[@]}"
  run "${lane[@]}" -m "" -q
}

# Same question as one file inside `full`, asked again as its own step so
# "the service layer leaked into core" is legible in the PR check list
# (test.yml).
gate_boundary() {
  run tests/meta/test_service_layout.py -q
}

# Do the checkpoint names and the storage surface still match the two pinned
# surfaces? The gate on a dependency bump: update-transformers.yml commits
# straight to main, so a transformers release that moves what the analyzer
# says is on disk must not auto-ship. `scripts/gate.sh` asks the same thing
# in the inner loop.
#
# This is the owner test of pins P9 / P10, not a dump-and-diff: the pin
# measures the rows, `scripts/dump_tensor_names.py` and
# `dump_storage_surface.py` print those same rows to regenerate the files,
# and this file compares them. A second comparison written in shell (two
# dumps piped into `diff`) is what both the workflow and gate.sh used to
# spell out — the same question answered twice, with nothing comparing the
# two spellings. `-m ""` because walking every snapshot is `regression`.
gate_golden() {
  run tests/backend/arch/test_gate_surfaces_golden.py -m "" -n "$JOBS" -q --tb=short
}

names() { compgen -A function gate_ | sed 's/^gate_//'; }

gate="${1:-}"
shift || true
EXTRA=("$@")

if [ "$gate" = list ]; then
  names
  exit 0
fi
if ! declare -F "gate_$gate" > /dev/null; then
  echo "usage: scripts/ci_gates.sh <gate> [extra pytest args…]" >&2
  echo "gates: $(names | tr '\n' ' ')" >&2
  exit 2
fi
# After `list`, so naming the gates never depends on reading the machine.
JOBS="${GATE_JOBS:-$(default_jobs)}"
"gate_$gate"
