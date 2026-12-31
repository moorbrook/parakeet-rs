# Testing and formal verification

Unit, hygiene, protocol, Hegel stateful PBT, and `everystate` TLA+ trace conformance suites run locally without invoking macOS TCC prompts, `NSAlert` modals, or live audio capture.

## Run

```bash
cargo test --locked
cargo test --locked --lib state_machine_pbt
scripts/test-coreml-worker.sh
```

Model-check the TLA+ specs directly (requires `everystate`):

```bash
everystate -workers 4 docs/tla/DictationLifecycle.tla -config docs/tla/DictationLifecycle.cfg
everystate -workers 4 docs/tla/PermissionLifecycle.tla -config docs/tla/PermissionLifecycle.cfg
```

## Suites

- **State-machine PBT & TLA+ conformance** (`src/state_machine_pbt.rs`, `docs/tla/{DictationLifecycle,PermissionLifecycle}.{tla,cfg}`): drives `DictationFsm` (`src/dictation_fsm.rs`) and `PermissionMachine` (`src/permissions.rs`) across 256 Hegel cases + 16 seeded `everystate conform` traces each, plus permanent planted-bug negative tests (`Database::Disabled`).
- **Repository hygiene & structural contracts** (`tests/repo_hygiene.rs`): enforces public-repo path/email/cert hygiene, FluidAudio revision pin (ADR-0038), PEP 723 script metadata, zero `serde(alias)` shims, and valid internal markdown links.
- **Core ML worker tests** (`native/ParakeetCoreMLWorker/Tests/`): Core ML RNNT parity, Accelerate mel parity, iOS 18 MIL cache, bucket routing, and context biasing.

## Reading Hegel counterexamples

`#[hegel::test]` shrinks failures to `Step 1: ...` traces via `tc.note`. Fix the bug, verify the shrunk sequence fails without the fix, and encode missing invariants in the stateful model (add point-example tests only for external contracts such as copy, URLs, or FFI boundaries).
