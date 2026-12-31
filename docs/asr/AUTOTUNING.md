# Apple Silicon ASR runtime-plan tuning

`tune_asr` benchmarks bounded Core ML execution plans (`cpu-and-neural-engine`, `all`, `cpu-and-gpu`, `cpu-only`) plus encoder buckets and Hold windows for the current Mac, macOS version, and pinned model manifest, gating every candidate on the human-speech gold corpus. Selection rules, thresholds, and cache-key invariants live in `src/asr_tuning.rs`.

## Usage

```bash
scripts/build-coreml-worker.sh
cargo run --release --locked --bin tune_asr -- --repetitions 10 --load-repetitions 3
cargo run --release --locked --bin tune_asr -- --show-profile
cargo run --release --locked --bin tune_asr -- --remove-profile
```

- Profile path: `~/Library/Application Support/com.parakeet.rs/asr-tuning-profile.json`
- Diagnostic bypass: `PARAKEET_ASR_TUNING=off` (unset or `auto` restores profile selection).
- Missing, unreadable, or stale profiles fall back to CPU+ANE.
- Historical measurements and rejected candidates live in [PERF.md](PERF.md) and [NEGATIVE_EVIDENCE.md](NEGATIVE_EVIDENCE.md).
