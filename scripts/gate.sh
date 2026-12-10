#!/usr/bin/env bash
# Fast gate for spec / naming / IR refactors — the loop you run per change.
#
# Covers the two things a naming or IR change can break: the checkpoint names
# every weight resolves to, and the layers that read them. The full suite is
# ~32 minutes and is a pre-push check, not an inner loop.
#
# Two halves, and only one of them is a gate. The pinned surfaces below are
# `ci_gates.sh golden`, the same gate update-transformers.yml must pass before
# it commits a dependency bump to main — called here, not spelled out again.
# The targeted tests after it are a subset of `ci_gates.sh full` chosen for
# this kind of change: an inner loop, not a gate. The sets CI gates on all
# live in `scripts/ci_gates.sh` (`ci_gates.sh full` is the one a push must
# pass).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
fail=0

echo "── the two pinned surfaces: checkpoint names + storage surface ──"
# Names, shapes, dtypes and bytes have one join; a second dump that
# recomputed them would drift. An intended correction still belongs in its
# own commit, with the evidence, before a surface moves — regenerate with
# the two dump_*.py scripts named in the test's docstring.
scripts/ci_gates.sh golden || fail=1

echo "── targeted tests ──"
$PY -m pytest -q -p no:randomly --tb=line -rf \
  tests/backend/arch/test_spec_tree.py tests/backend/arch/test_spec_id_compose.py tests/backend/inference/test_fusion_registry.py \
  tests/backend/arch/test_op_names.py tests/backend/arch/validate/test_activation_check.py tests/backend/hf/test_forward_source_incomplete.py \
  tests/backend/arch/validate/test_validate_contract.py tests/backend/rendering/test_compute_graph_api.py \
  tests/backend/rendering/test_compute_graph_renderable.py \
  tests/backend/inference/test_sharded_shapes.py tests/backend/arch/eval/test_eval_checkpoint.py \
  || fail=1

exit $fail
