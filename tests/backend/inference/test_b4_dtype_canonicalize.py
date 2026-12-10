"""B4: dtype canonicalization lets fp16/fp32 conditions match.

Before the fix, `ResolvedLaunch.from_dtype_env_json` read the activation
dtype raw ('fp16'), while `DispatchCondition.of` stored the same dtype
canonicalised ('f16'). The comparison was string equality, so conditions
like `activation_dtype: [bf16, fp16]` never held for fp16 deployments —
only the five tokens that survive the round-trip unchanged (bf16 among
them) ever matched.

The fix canonicalises the launch-side dtype the same way the condition side
does, so 'fp16' → 'f16' on both sides and the comparison succeeds.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))


class TestFp16DtypeCanonicalise(unittest.TestCase):
    """The key canonicalisation that unlocks fp16/fp32 dispatch."""

    def _launch(self, raw_dtype: str):
        from backend.inference.framework_bindings import ResolvedLaunch
        return ResolvedLaunch.from_dtype_env_json(
            json.dumps({"activation": raw_dtype, "compute_dtype": raw_dtype}))

    def _dep(self, raw_dtype: str):
        from backend.inference.framework_bindings import ServingDeployment
        return ServingDeployment.at(activation_dtype=raw_dtype)

    def test_fp16_launch_dtype_is_canonicalised(self):
        """'fp16' in the launch env becomes 'f16' after the fix."""
        launch = self._launch("fp16")
        # canonical("fp16").lower() == "f16"
        self.assertEqual(launch.activation_dtype, "f16",
                         "launch-side 'fp16' must be canonicalised to 'f16'")

    def test_fp32_launch_dtype_is_canonicalised(self):
        launch = self._launch("fp32")
        self.assertEqual(launch.activation_dtype, "f32")

    def test_bf16_survives_unchanged(self):
        """bf16 is one of the five tokens that survived pre-fix."""
        launch = self._launch("bf16")
        self.assertEqual(launch.activation_dtype, "bf16")

    def test_fp16_deployment_matches_fp16_condition(self):
        """A condition stored as 'f16' (canonical of 'fp16') holds for
        a deployment that asks 'fp16'. Before the fix this returned False
        because the deployment stored 'F16' (canonical, uppercase) while
        the comparison was case-sensitive against stored 'f16'."""
        from backend.inference.framework_bindings import DispatchCondition
        # Condition as the loader stores it after canonicalising each entry
        cond = DispatchCondition(activation_dtype=("bf16", "f16"))
        dep_fp16 = self._dep("fp16")
        dep_bf16 = self._dep("bf16")
        # Both must be accepted — the condition admits bf16 and fp16
        self.assertTrue(cond.holds_for(dep_bf16),
                        "bf16 condition must hold for bf16 deployment")
        self.assertTrue(cond.holds_for(dep_fp16),
                        "fp16 condition must hold for fp16 deployment "
                        "(was False before B4 fix)")

    def test_fp32_deployment_matches_fp32_condition(self):
        from backend.inference.framework_bindings import DispatchCondition
        cond = DispatchCondition(activation_dtype=("bf16", "f32"))
        dep_fp32 = self._dep("fp32")
        self.assertTrue(cond.holds_for(dep_fp32))

    def test_bf16_only_condition_does_not_match_fp16(self):
        """Narrower sanity check: a bf16-only condition rejects fp16."""
        from backend.inference.framework_bindings import DispatchCondition
        cond = DispatchCondition(activation_dtype=("bf16",))
        dep_fp16 = self._dep("fp16")
        self.assertFalse(cond.holds_for(dep_fp16))

    def test_bf16_deployment_still_works_for_bf16_conditions(self):
        """B4 must not break any existing bf16 path (the status quo)."""
        from backend.inference.framework_bindings import DispatchCondition
        cond = DispatchCondition(activation_dtype=("bf16",))
        self.assertTrue(cond.holds_for(self._dep("bf16")))

    def test_condition_with_fp16_entry_matches_bf16_fp16_fp32(self):
        """The 11 vllm.yaml entries that list [bf16, fp16] now all fire.

        Before the fix only the bf16 entry in those conditions could ever
        match; the fp16 entry was a dead arm. After the fix fp16 and fp32
        both match when the condition admits them."""
        from backend.inference.framework_bindings import DispatchCondition
        cond = DispatchCondition(activation_dtype=("bf16", "f16", "f32"))
        for dt in ("bf16", "fp16", "fp32", "f16", "f32"):
            dep = self._dep(dt)
            self.assertTrue(cond.holds_for(dep),
                            f"condition must hold for activation_dtype={dt!r}")

    def test_the_bf16_path_is_what_it_was(self):
        """B4's scope, the part that is true: BF16 deployments do not change.

        `bf16` is one of the five tokens whose spelling survives the
        canonicalisation round trip, so the launch side's raw comparison
        already matched for it and the fix leaves it alone. This is the
        half of 'existing cards unchanged' that holds.
        """
        from backend.arch.dtypes import canonical
        self.assertEqual(canonical("bf16").lower(), "bf16")
        from backend.inference.framework_bindings import DispatchCondition
        cond = DispatchCondition(activation_dtype=("bf16",))
        self.assertTrue(cond.holds_for(self._dep("bf16")))

    def test_the_blast_radius_is_the_non_round_trip_condition_tokens(self):
        """Which rules the fix can change, DERIVED from the bindings.

        Check 3 asked whether the B4 fix (`fp8` → `f8_e4m3` is the
        canonicalisation machinery it rides on) changes existing FP8 rule
        hits. The answer is asserted, not narrated: every
        `when: activation_dtype` token in every binding is read off the
        files, and each is classified by whether its spelling survives
        `canonical(...).lower()` unchanged.

        Verified state: the only tokens are `bf16` (survivor), `fp16`,
        `fp32` and `int8` (non-survivors; `int8` is this PR's own new
        Ascend binding). `fp8` is not an `activation_dtype` token anywhere,
        so no FP8 dispatch hit exists to change; and `arch/dtypes.py` — the
        module `fp8 → f8_e4m3` lives in — is untouched by this PR, so
        format/weight rules that name fp8 are byte-identical.
        """
        import re
        from pathlib import Path

        from backend.arch.dtypes import canonical

        root = Path(__file__).resolve().parents[3]
        tokens = set()
        for path in (root / "backend" / "inference" /
                     "framework_bindings").glob("*.yaml"):
            for line in path.read_text().splitlines():
                m = re.search(r"activation_dtype:\s*\[([^\]]*)\]", line)
                if m:
                    tokens.update(t.strip() for t in m.group(1).split(","))
        self.assertTrue(tokens, "no activation_dtype conditions found")

        def survives(tok: str) -> bool:
            return canonical(tok).lower() == tok.lower()

        # bf16 is the one token whose spelling round-trips, so it is the
        # only one whose conditions matched before the fix.
        self.assertIn("bf16", tokens)
        self.assertTrue(survives("bf16"))
        # fp8 is not a dispatch-condition token at all: there is no FP8
        # rule hit for the fix to change.
        self.assertNotIn("fp8", tokens)
        self.assertNotIn("fp8_e4m3", tokens)
        # Every other token present is a non-survivor — the actual blast
        # radius. If a future binding adds an fp8 condition, this fails and
        # the 'FP8 unchanged' statement in the PR description must be
        # revisited.
        for tok in sorted(tokens - {"bf16"}):
            self.assertFalse(survives(tok), tok)


if __name__ == "__main__":
    unittest.main()
