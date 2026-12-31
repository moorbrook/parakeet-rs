# macOS permissions

State transitions, prompt gating, revocation detection, and deep-link fallbacks are implemented in `src/permissions.rs` and verified by `src/state_machine_pbt.rs` + `docs/tla/PermissionLifecycle.tla`.

## Visual preview & clean-state reset

Preview dashboard scopes without mutating TCC state:

```bash
PARAKEET_PERMISSIONS_PREVIEW=startup \
  target/release/bundle/osx/Parakeet.app/Contents/MacOS/parakeet-rs
```
(`startup`, `dictation`, or `all`.)

Reset local grants before clean-state QA (destructive to local permissions):

```bash
tccutil reset ListenEvent com.parakeet.rs
tccutil reset Microphone com.parakeet.rs
tccutil reset Accessibility com.parakeet.rs
```

## Signed-build QA matrix

`scripts/make-app.sh` signs with the login keychain's `Parakeet Local Dev` identity (ADR-0035) so TCC grants survive rebuilds. Verify with:

```bash
scripts/make-app.sh
codesign --verify --deep --strict target/release/bundle/osx/Parakeet.app
open -a Parakeet
```

| Case | Expected result | 2026-08-11 signed build |
|---|---|---|
| Clean launch | Dialog offers Input Monitoring only; no Mic/AX prompt; menu stays alive | **Pass** |
| Input Monitoring grant | Status refreshes; explains one quit/reopen for global hotkey | **Pass** |
| Contextual dictation grants | Start Dictation offers only missing Mic/AX; no premature recording | **Pass** (automated + user-assisted) |
| Microphone denied / restricted | Opens Microphone settings rather than repeating prompt | **Deferred to #23** (policy tested) |
| Live revocation (AX / Mic / Input Monitoring) | Reactivation surfaces dashboard; new dictation gated; Stop/Cancel works | **Deferred to #23** (policy tested) |
| Deep-link fallback | Opens service pane or falls back to generic Privacy & Security | **Pass** |
| Fully granted relaunch | No onboarding dialog; global hotkey and menu dictation work | **Pass** |
