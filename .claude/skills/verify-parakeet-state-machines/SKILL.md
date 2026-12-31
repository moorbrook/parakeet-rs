---
name: verify-parakeet-state-machines
description: Verify all Parakeet explicit state machines using Hegel stateful PBT, everystate TLA+ model checking, and trace conformance. Use whenever editing any FSM module or docs/tla/*.tla.
---

# Verify Parakeet State Machines

- **Artifacts:** `src/state_machine_pbt.rs`, `docs/tla/*.{tla,cfg}`:
  - `DictationLifecycle.{tla,cfg}` → `src/dictation_fsm.rs`, `src/app.rs`
  - `PermissionLifecycle.{tla,cfg}` → `src/permissions.rs`
  - `RecognizerLifecycle.{tla,cfg}` → `src/recognizer_fsm.rs`, `src/app.rs`
  - `WorkerIpcLifecycle.{tla,cfg}` → `src/coreml_worker.rs`, `src/vad.rs`, `Worker.swift`
  - `StreamerLifecycle.{tla,cfg}` → `src/streamer.rs`, `src/vad.rs`, `src/endpointing.rs`
  - `AudioCaptureCutoff.{tla,cfg}` → `src/audio.rs`
  - `HotkeySettingsLifecycle.{tla,cfg}` → `src/hotkey.rs`, `src/settings_ui.rs`
  - `RnntThreadPool.{tla,cfg}` → `native/ParakeetCoreMLWorker/Sources/ParakeetRnntKernels/kernels.c`

Whenever any listed source file or `docs/tla/*.tla` changes, confirm the TLA+ specs, Hegel models, and `everystate conform` trace harnesses still match the code.

## Run

```bash
everystate test --format human docs/tla/ && \
  cargo test --locked --lib state_machine_pbt
```

Use `/statechart` against `docs/tla/*.{tla,cfg}` (outputting to an external scratch dir) to inspect state graphs or shortest counterexamples.

## Bounds & outside scope

- `everystate test docs/tla/`: exhaustive bounded BFS + liveness checks across all 8 TLA+ specs (plus broken-Dekker mutation check on `RnntThreadPool.tla`) and 16 seeded traces per Rust FSM via `everystate conform`.
- Hegel PBT: 256 cases (`steps = 36` Permission, `steps = 32` Dictation) with `FakePlatformPermissions` and `Session::test_stub()`.
- Outside scope: live macOS TCC persistence, `CGEventTap` secure-input delivery, CoreAudio realtime callbacks, `NSAlert` layout.

## Failure handling

- Never weaken assertions, invariants, or `tc.assume` preconditions to pass.
- Reproduce shrunk `Step 1: ...` or `everystate conform` counterexamples deterministically before fixing `src/` or updating a spec (re-proving a broken variant still fails).
