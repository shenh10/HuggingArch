"""Single-source contract for the op-proposal artifact directory.

Every proposal under `backend/arch/ops_proposals/<op_name>/` follows this
ordered file contract. The reviewer's `build_artifact_listing` consumes
`PROPOSAL_ARTIFACTS` directly instead of keeping a second handwritten list
that can drift (as happened when `glossary.md` retired into `dims.yaml`).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProposalArtifact:
    """One file in the op-proposal artifact directory contract."""

    filename: str
    required: bool
    promoted: bool
    summary: str


PROPOSAL_ARTIFACTS: tuple[ProposalArtifact, ...] = (
    ProposalArtifact(
        filename="gap.json",
        required=True,
        promoted=False,
        summary="verbatim copy of the input gap statement",
    ),
    ProposalArtifact(
        filename="patch.py",
        required=True,
        promoted=True,
        summary="structured DIM_SECTION_COMMENT / NEW_DIM_SYMBOLS / OP_REGISTRATIONS module",
    ),
    ProposalArtifact(
        filename="dims.yaml",
        required=False,
        promoted=True,
        summary="dim-registry entries for new symbols (omitted when reusing existing symbols)",
    ),
    ProposalArtifact(
        filename="tests.py",
        required=False,
        promoted=True,
        summary="pytest test methods for registration, shape, and FLOPs scaling",
    ),
    ProposalArtifact(
        filename="worked_example.yaml",
        required=True,
        promoted=False,
        summary="component yaml composing the blocking model's kernel with the new primitive",
    ),
    ProposalArtifact(
        filename="rationale.md",
        required=True,
        promoted=False,
        summary="narrative justification, kernel citation, shape_kind choice, and cost derivation",
    ),
)


__all__ = ["PROPOSAL_ARTIFACTS", "ProposalArtifact"]
