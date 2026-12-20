# HuggingArch engineering workflow rules

## Git workflow

- Run each independent development line in its own Git worktree.
- Integrate completed branches with squash-and-merge semantics into local `main`.
- Do not push to any remote unless the user explicitly asks for a push in the
  current task.
- Do not mix concurrent lanes in one checkout.

## Architecture hygiene

- Close real semantic contract holes at the single owner, then reduce blast
  radius.
- Do not split modules by line count only to reattach methods at module bottom
  (`Cls._x = _x` / `setattr(Cls, ...)`).
- Do not add single-implementer private dispatch `Protocol`s merely to silence
  import cycles or `Any` counts. Real decomposition produces collaborators that
  own explicit data, or stateless functions over explicit inputs.
- Prefer changes that reduce the number of owners and contracts, not just file
  length.
- Do not add `getattr`-based declaration access in `backend/arch/op_contract.py`;
  consume explicit sub-contracts (`OpSpec.edge`, etc.) instead.
