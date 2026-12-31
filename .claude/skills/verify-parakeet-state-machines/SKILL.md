---
name: verify-parakeet-state-machines
description: Verify DictationFsm (src/dictation_fsm.rs) and PermissionMachine (src/permissions.rs) invariants using Hegel stateful PBT, everystate TLA+ model checking, and trace conformance. Use whenever editing src/dictation_fsm.rs, src/permissions.rs, src/app.rs session wiring, or docs/tla/*.tla.
---

# Verify Parakeet State Machines

- **Sync commit:** `33c465ca1aed5ca456954efcc6e157466a2084eb`
- **Artifacts:** `src/state_machine_pbt.rs`, `docs/tla/{DictationLifecycle,PermissionLifecycle}.{tla,cfg}`

If `git diff <sync-commit>..HEAD -- src/dictation_fsm.rs src/permissions.rs docs/tla` is non-empty, confirm the TLA+ specs and Hegel models still match the code before advancing the sync commit.

## Run

```bash
cargo test --locked --lib state_machine_pbt && \
  everystate -workers 4 docs/tla/DictationLifecycle.tla -config docs/tla/DictationLifecycle.cfg && \
  everystate -workers 4 docs/tla/PermissionLifecycle.tla -config docs/tla/PermissionLifecycle.cfg
```

Use `/statechart` against `docs/tla/*.{tla,cfg}` (outputting to an external scratch dir) to inspect state graphs or shortest counterexamples.

## Bounds & outside scope

- Hegel PBT: 256 cases (`steps = 36` Permission, `steps = 32` Dictation) with `FakePlatformPermissions` and `Session::test_stub()`.
- `everystate`: bounded BFS (`Tokens = {1, 2}`; `Identities = {1, 2}`, `MaxGen = 2`) + 16 seeded traces per machine via `everystate conform`.
- Outside scope: live macOS TCC persistence, `CGEventTap` secure-input delivery, CoreAudio callbacks, `NSAlert` layout.

## Failure handling

- Never weaken assertions or `tc.assume` preconditions to pass.
- Reproduce shrunk `Step 1: ...` traces deterministically before fixing `src/` or updating a spec + sync commit together (re-proving a broken variant still fails).
