# Testing and formal verification

Parakeet verifies its unit, state-machine, and protocol behavior locally with Cargo tests, Hegel stateful property-based tests, and `everystate` TLA+ model checking + trace conformance. None of these suites invoke real macOS TCC prompts, `NSAlert` modals, or CoreAudio hardware capture.

## Run

```bash
cargo test --locked
cargo test --locked --lib state_machine_pbt
```

Model-check the TLA+ specs directly (optional when `everystate` is installed):

```bash
everystate -workers 4 docs/tla/DictationLifecycle.tla -config docs/tla/DictationLifecycle.cfg
everystate -workers 4 docs/tla/PermissionLifecycle.tla -config docs/tla/PermissionLifecycle.cfg
```

## Dictation state machine (`src/dictation_fsm.rs`)

`DictationFsm` coordinates `(DictationState, Option<Session>, Option<TerminateKind>, reload_deferred)` under one lock so starter workers, hotkey edges, watchers, and background reload requests cannot race.

- **Stateful PBT (`dictation_state_machine_pbt`, 256 cases, 32 steps)** drives `on_press_tap`, `on_press_hold`, `on_release_hold`, `install_session`, `abort_starter`, `finish_session`, `recover`, `claim_model_reload_or_defer`, `take_deferred_reload`, and intermediate `Transcribing` / `Rewriting` transitions with `Session::test_stub()`:
  - Initial `DictationFsm::new()` starts in `ModelLoading` with no live session.
  - Every `on_press_tap`, `on_press_hold`, `on_release_hold`, and `install_session` outcome matches the exact expected transition across all 5 states (`ModelLoading`, `Idle`, `Listening`, `Transcribing`, `Rewriting`).
  - At most one active starter or live session exists at any step; duplicate or late `install_session` calls return `InstallOutcome::Rejected(current_state)` and immediately send `Cancel` without disturbing any active session.
  - `has_live_session()` implies `state() == DictationState::Listening`.
  - Cold-start `pending_terminate` (`Cancel` or `Finalize`) drains on install and is cleared on `abort_starter` and `recover` so a subsequent session never inherits a stale signal.
  - `primes_engine()` holds only for acting outcomes (`ClaimedListening`, `CancelledLive`, `QueuedCancel`) and never for `Ignored(_)` across all states.
  - An `Ignored(_)` hotkey edge leaves `state()` and `has_live_session()` unchanged.
  - A deferred model reload claimed while busy is observed once on the next `Idle`, and claiming at `Idle` clears any prior deferral.
- **TLA+ & trace conformance (`docs/tla/DictationLifecycle.tla`)**: `everystate` checks 80 reachable states for `SessionOnlyWhileListening`, `NoConcurrentSessionOverwrite`, `BackgroundPanicPreservesDictation`, and `NoDeadlock` (`Tokens = {1, 2}`). `dictation_randomized_traces_conform_to_tla_spec` replays 16 seeded randomized runs against `everystate conform -trace`.

## Permission dashboard state machine (`src/permissions.rs`)

`PlatformPermissions` isolates OS TCC state queries, consent requests, focus checks, and System Settings deep links from the pure Sans-IO `PermissionMachine` reducer (`PermissionMachine::step` / `run_permission_event`).

- **Stateful PBT (`permission_state_machine_pbt`, 256 cases, 36 steps)** draws arbitrary initial TCC states (all 4 Microphone states including `Restricted`, plus binary Input Monitoring and Accessibility states) and models a per-signing-identity simulated TCC table across `install`, `show_dashboard`, `dismiss_dashboard`, `click_grant`, `click_open_settings`, `user_grants_in_settings`, `user_denies`, `user_grants_active_prompt`, `tccutil_reset`, `rebuild_new_identity`, `rebuild_same_identity`, `app_deactivates`, `app_reactivates`, `fire_input_recheck`, `complete_microphone_prompt`, and `ensure_dictation_ready`:
  - Launch onboarding presents `DashboardScope::Startup` iff Input Monitoring is missing; `EnsureDictationReady` schedules `DashboardScope::Dictation` iff Microphone or Accessibility is missing (independent of Input Monitoring).
  - Primary actions match the 4-state Microphone policy (`NotDetermined => Request`, `Granted | Denied | Restricted => OpenSettings`) and binary Input Monitoring / Accessibility policy (`NotGranted => Request`, `Granted => OpenSettings`).
  - Reactivation detects granted-to-missing revocations (`DashboardScope::All`) vs armed refresh (`return_scope`), and clears `refresh_when_active`.
  - Input Monitoring re-checks resolve to `ScheduleDashboard` when granted, no-op when `!app_active || activation_observed`, and `OpenSettings` fallback only when `!granted && app_active && !activation_observed` for the current generation.
  - System Settings is never opened while an OS consent prompt is live (`consent_prompt_showing.is_some()`).
  - Clicking a dashboard action never turns into a silent no-op (always requests, opens Settings, or refreshes the dashboard).
  - After `tccutil reset`, clicking Grant for Input Monitoring issues a fresh `RequestInputMonitoring` (never trapped by a stale persisted marker).
  - Superseded Input Monitoring re-check generations are ignored and never open System Settings.
  - Dismissing the dashboard leaves `ShowDashboard` able to present again.
- **Planted negative checks (`Database::Disabled`)**: `planted_marker_file_bug_fails_permission_pbt_with_reset_then_click` verifies that persisting a "requested" marker across `tccutil reset` fails with a shrunk trace containing `tccutil_reset` followed by `click_grant`. `planted_out_of_spec_traces_fail_everystate_conform` proves broken execution traces fail `everystate conform`.
- **TLA+ & trace conformance (`docs/tla/PermissionLifecycle.tla`)**: `everystate` checks 1,073 reachable states (`MaxGen = 2`, `Identities = {1, 2}`) for `NeverOpenSettingsWhilePromptShowing`, `PromptTakesFocus`, `PendingRecheckBounded`, `ResetClearsSuppressedState`, and `NoDeadlock`. `permission_randomized_traces_conform_to_tla_spec` replays 16 seeded randomized runs against `everystate conform -trace`.

## Reading counterexamples

Every Hegel rule calls `tc.note(...)` before checking postconditions, and `#[hegel::test]` shrinks failures to the minimal event sequence (`Step 1: ...`, `Step 2: ...`). Fix the bug, verify the shrunk sequence fails without the fix, and strengthen the stateful model invariants if the failing condition was missing — add a separate unit test only when a contract lies outside the state machine (copy, URLs, FFI boundaries).
