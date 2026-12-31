# Agent contract

Rules not derivable from code or enforced by `tests/repo_hygiene.rs`. `README.md` owns install, layout, and verification commands.

## Tracker

- Kata project `moorbrook/parakeet-rs`; pass `--project moorbrook/parakeet-rs` on every command (cwd does not bind).
- Claim before editing; post assignment tuple (`kata`, `agent`, `branch`, `worktree`) as the first comment.
- Close only with commit SHA, test command/result, and observed behavior. Never `kata delete` or `kata purge`.

## Commits and review

- Push small green slices directly on `main`; name the Kata ref in commit messages, e.g. `(kata 0bb3)`.
- Run `roborev show <sha>` ~3 min after pushing; fix every High/Medium before building on the same code (<=3 follow-ups naming the same Kata ref) or close wrong findings with evidence.
- No new top-level files or rewrites outside an issue's named files without a Kata comment first.

## Tests

- Test observable behavior; never weaken assertions to hide a bug (explain intentional spec updates in the commit message).
- Bug-fix DoD: close message includes the bug-reintroduction command (revert/stash of the fix hunk) and failing test output.
- When retiring tests covered by Hegel PBT (`src/state_machine_pbt.rs`), verify PBT catches each fault mode first, keep exact boundary/contract tests, and list deleted tests in the commit message as `superseded by <pbt>`, `obsolete`, or `reinstated`.
- Changes affecting recognition output must pass `asr_diff` and (for encoder/feature changes) `scripts/bench-gold.sh`.

## Benchmarks and hardware

- ANE, mic, and BlackHole loopback are one shared resource: run one benchmark at a time, check/record `top` load, and rebuild `bench_asr` + worker before measuring.
- Documented numbers carry fixture, commit SHA, and load conditions; do not generalize a single run.

## Policy and macOS

- Do not move the pinned FluidAudio revision in `Package.swift` without an ADR (ADR-0038).
- Single-user app: no backwards-compatibility shims or migration paths.
- Record decisions in `docs/ADR.md` (conclusions only, no history narration).
- Launch privacy tests via `open -a Parakeet` (shell launch attributes TCC checks to the terminal); reset stale grants with `tccutil reset ListenEvent com.parakeet.rs`.
