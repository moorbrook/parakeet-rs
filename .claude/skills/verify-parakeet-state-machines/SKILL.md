---
name: verify-parakeet-state-machines
description: Verify DictationFsm (src/dictation_fsm.rs) and PermissionMachine (src/permissions.rs) invariants using Hegel stateful PBT, everystate TLA+ model checking, and trace conformance. Use whenever editing src/dictation_fsm.rs, src/permissions.rs, src/app.rs session wiring, or docs/tla/*.tla.
---

# Verify Parakeet State Machines

Checks the concurrency and lifecycle invariants of `DictationFsm` and `PermissionMachine` against both the compiled Rust code (via `hegeltest` stateful property-based testing) and finite-state TLA+ specifications (via `everystate` + `everystate conform`).

## Covered Code & Sync Commit

- **Sync commit:** `33c465ca1aed5ca456954efcc6e157466a2084eb`
- **Rust implementation:**
  - `src/dictation_fsm.rs`: `DictationFsm`, `DictationState`, `TapPressOutcome`, `HoldPressOutcome`, `HoldReleaseOutcome`, `InstallOutcome`, `TerminateKind`, `on_press_tap`, `on_press_hold`, `on_release_hold`, `install_session`, `abort_starter`, `finish_session`, `recover`, `claim_model_reload_or_defer`, `take_deferred_reload`
  - `src/permissions.rs`: `PermissionMachine`, `PlatformPermissions`, `PermissionEvent`, `PermissionEffect`, `DashboardScope`, `PermissionAction`, `InputMonitoringRecheckOutcome`, `PermissionMachine::step`, `run_permission_event`, `primary_action`, `input_monitoring_recheck_outcome`, `install`, `application_did_become_active`, `ensure_dictation_ready`, `show_dashboard`, `present_dashboard`, `perform_action`, `handle_input_monitoring_request`, `perform_input_monitoring_recheck`
- **Verification artifacts:**
  - `src/state_machine_pbt.rs`
  - `docs/tla/DictationLifecycle.tla` and `docs/tla/DictationLifecycle.cfg`
  - `docs/tla/PermissionLifecycle.tla` and `docs/tla/PermissionLifecycle.cfg`

If `git diff <sync-commit>..HEAD -- src/dictation_fsm.rs src/permissions.rs docs/tla` is non-empty, inspect the diff first and confirm the TLA+ specs and Hegel rules still match the code before advancing the sync commit.

## Run the Check

Run one command from the repository root:

```bash
cargo test --locked --lib state_machine_pbt && \
  everystate -workers 4 docs/tla/DictationLifecycle.tla -config docs/tla/DictationLifecycle.cfg && \
  everystate -workers 4 docs/tla/PermissionLifecycle.tla -config docs/tla/PermissionLifecycle.cfg
```

To visualize state graphs or inspect shortest counterexample paths on either TLA+ spec, run the `/statechart` skill against `docs/tla/DictationLifecycle.{tla,cfg}` or `docs/tla/PermissionLifecycle.{tla,cfg}` writing charts to a scratch directory outside the checkout.

## Scope & Bounds

- **Hegel stateful PBT (`src/state_machine_pbt.rs`):** 256 test cases per state machine (`steps = 36` for `PermissionModel`, `steps = 32` for `DictationModel`). Drives real `PermissionMachine` and `DictationFsm` with `FakePlatformPermissions` and `Session::test_stub()`, without AppKit modals, CoreGraphics prompts, or CoreAudio streams.
- **`everystate` & `everystate conform`:** Exhaustive BFS over bounded models (`Tokens = {1, 2}` for `DictationLifecycle`; `Identities = {1, 2}` and `MaxGen = 2` for `PermissionLifecycle`) plus 16 seeded randomized traces per machine replayed against the real Rust state machines.
- **Outside scope:** Live macOS TCC daemon persistence, `CGEventTap` secure-input delivery, CoreAudio callbacks, and `NSAlert` visual layout.

## Interpreting Failures

1. **Hegel PBT shrinks to a `Step 1: ...` sequence:** Follow `tc.note` lines from top to bottom. Do not weaken assertions or `tc.assume` preconditions just to pass. Reproduce the exact sequence in a deterministic `#[test]` first, decide whether the product code or a new invariant contract changed intentionally, and fix real code bugs on `src/`.
2. **Real code vs. model mismatch:** When `everystate` or `everystate conform` fails after an intentional state-machine change, inspect whether the real code broke an existing invariant (fix the code) or whether an intentional UI/transition change needs the TLA+ spec and trace generator updated together (update spec + test + sync commit only after re-proving that a broken variant fails).
