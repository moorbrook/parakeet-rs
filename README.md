<p align="center">
  <img src="assets/icon-readme.png" width="160" alt="Parakeet Dictation icon" />
</p>

# Parakeet Dictation

A native menu-bar app for English dictation on Apple Silicon Macs running
macOS 14 or later. Press a global shortcut, speak, and Parakeet inserts the
transcript at your cursor with a synthetic Unicode keystroke.

Recognition runs locally with Parakeet Unified EN 0.6B int8 and Silero VAD
through native Core ML workers. No API key or telemetry is required. Model
setup downloads verified artifacts. An optional OpenCode rewrite can send
transcripts to your configured model provider. See [privacy](PRIVACY.md).

The app is **Parakeet**. The Cargo package is `parakeet-dictation`, the library
is `parakeet_dictation`, and the app executable is `parakeet-rs`.

## Build and install

Install Xcode Command Line Tools, a Swift 6 toolchain, Rust with Cargo, and
`cargo-bundle`. The package declares Rust 1.77 as its minimum. Use a current
stable toolchain for the locked dependency set. Python-based verification
scripts require `uv` and declare their dependencies with PEP 723.

Clone `https://github.com/moorbrook/parakeet-rs` and run from its root:

```bash
scripts/make-app.sh
```

This builds the resident Swift worker from the revision-pinned
[moorbrook FluidAudio fork](native/ParakeetCoreMLWorker/Package.swift), builds
the Rust app, bundles notices, signs the app, and verifies its signature.
The output is `target/release/bundle/osx/Parakeet.app`. Models download
separately. The bundle contains no inference-runtime dylibs.

Before local builds, create a self-signed Code Signing certificate named
`Parakeet Local Dev` in Keychain Access. Use Certificate Assistant, Create
Certificate, Self Signed Root, and Code Signing. The build script selects
this identity automatically so privacy grants survive rebuilds. Without it,
the script falls back to ad hoc signing and warns that grants will not
survive. See [ADR-0035](docs/ADR.md#0035--self-signed-local-identity-so-tcc-grants-survive-rebuilds).

Copy the app into Applications with Finder, then launch it there. macOS may
require approval in Privacy & Security because a local certificate is not a
notarized Developer ID signature. Installation, Gatekeeper approval, and
permission prompts require an interactive desktop and are not covered by
headless build checks. See [distribution](docs/notarized-distribution.md).

## Start dictation

On first launch, Parakeet explains **Input Monitoring** for the global
shortcut. You can defer it and use **Start Dictation** from the menu.
**Microphone** and **Accessibility** are requested when you first try to
dictate. **Check Permissions…** shows their current state and recovery
steps. Granting Input Monitoring after the event tap was created requires
one quit and reopen. See [permission setup and recovery](docs/macos-permissions.md).

The stock ASR pack is about 595 MB. Silero uses a separate Core ML bundle.
Downloads are pinned to immutable revisions and verified by length and
SHA-256. Verified files are reused. Setup progress appears in the menu bar.

The default shortcut is `⌘⇧Space`. Settings offers these modes:

- **Tap** waits for a 750 ms silence confirmation window before stopping.
  Speculative ASR starts during the pause and is discarded if speech resumes.
- **Tap Fast** uses a 90 ms confirmation window for short commands. It is
  more likely to stop at a pause inside a sentence.
- **Hold** records until release. It decodes overlapping windows during
  recording, decodes the remaining tail on release, and merges the words.
  The default window is 6 seconds. VAD helps cut windows but never stops a
  Hold recording. If VAD or window decoding fails, Parakeet decodes the full
  recording instead. VAD process cleanup stays off the release-to-text path.

Silero processes 512-sample frames at 16 kHz in dedicated workers, separate
from the resident ASR worker. In Tap modes, the confirming detector owns the
stop decision. A candidate detector can start recognition but cannot stop
capture.

Settings applies shortcut, trigger, and rewrite changes without restarting.
Caps Lock uses tap-to-start and tap-to-finish semantics and locks the trigger
selector. The listening HUD shows a waveform over glass, using
`NSGlassEffectView` on macOS 26 or later and `NSVisualEffectView` on older
supported systems.

Normal insertion preserves your clipboard. If Parakeet detects a delivery
failure, it copies the transcript to the clipboard and reports that in the
menu bar. macOS provides no keystroke delivery receipt, so an app that
silently discards synthetic input cannot trigger this rescue. Password
fields and apps that filter synthetic input may reject insertion. See
[clipboard behavior](PRIVACY.md#clipboard).

## Add custom vocabulary

In Settings, choose **Edit Vocabulary…**. Put one term or phrase per line in
the text file, save it in your editor, then click **Save** in Settings:

```text
Kubernetes
Ghostty
New York
```

The recognizer reloads in the background when idle, or after the current
dictation. It keeps the previous recognizer if the reload fails. The worker
splits terms with the model's piece inventory and boosts matching decoder
paths. Rejected terms appear in the log. Acceptance does not guarantee that
a term's segmentation matches what the model emits.

An empty vocabulary adds no biasing. `hotword_score` in `settings.json`
defaults to 2.0. Check transcript quality before changing it. See
[domain adaptation](docs/asr/DOMAIN_ADAPTATION.md).

## Configure optional rewrite

Rewrite is off by default. Enable it in Settings to use an OpenCode service
already running on the Mac. Parakeet does not start it or read provider API
keys. It reads the owner-only loopback registration at
`~/.local/state/opencode/service.json`,
checks the registered process, and sends one stateless generation request
with the transcript and vocabulary. Choose a `provider/model` and optional
variant. A reasoning model may need a low-reasoning variant to meet the
five-second deadline.

If the service is unavailable, times out, or returns an error, Parakeet
inserts the local transcript unchanged. OpenCode can send that request to
its configured provider. See [rewrite privacy](PRIVACY.md#the-opencode-rewrite).

## Encoder buckets and runtime tuning

The stock encoder has a 15-second window. Parakeet provisions verified 2-,
5-, and 8-second encoders in the background and routes each request to the
smallest loaded encoder that fits, falling back to the stock encoder.
Dictation remains available on the 15-second encoder while buckets download
and prewarm. Failed downloads or warmup leave the stock path usable.
Provisioning and removal share a process lock to protect concurrent launches.

Without a valid tuning profile, Parakeet uses CPU+ANE, all hosted buckets
that are available, and 6-second Hold windows. The explicit `tune_asr` tool
can select compute units, a bucket subset within a disk budget, and a Hold
window using measured costs and the checked-in gold quality gate. The app
reads that profile once at launch and applies the choices together. It
removes unchosen buckets and uses the tuned window only with the complete
selected bucket set. Otherwise Hold uses 6 seconds.

Profiles bind hardware, macOS, model identities, and recomputed evidence.
Window choices also bind the VAD manifest. Missing or stale evidence uses
the safe defaults. See [runtime tuning](docs/asr/AUTOTUNING.md) for the full
procedure. Inspect the current profile without running a benchmark:

```bash
cargo run --release --locked --bin tune_asr -- --show-profile
```

Settings, vocabulary, models, and `asr-tuning-profile.json` live under
`~/Library/Application Support/com.parakeet.rs/`. See [files on disk](PRIVACY.md#files-on-disk)
for privacy details.

Development overrides include:

| Variable | Effect |
|---|---|
| `PARAKEET_ASR_TUNING=off` | Bypass a valid tuning profile. |
| `PARAKEET_COREML_WORKER` | Path to a development worker. |
| `PARAKEET_COREML_MODEL_DIR` | Model directory for headless worker discovery. The app uses its managed model directory. |
| `PARAKEET_HUD_PREVIEW=1` | Show the listening HUD at launch. |
| `PARAKEET_PERMISSIONS_PREVIEW=startup\|dictation\|all` | Show a permission-dashboard scope using real permission state. |

GUI previews require a desktop session. Launch the app through LaunchServices
for privacy checks so macOS attributes permissions to Parakeet.

## Source layout

| Path | Responsibility |
|---|---|
| `src/app.rs`, `src/dictation_fsm.rs` | Session orchestration, state transitions, model setup, and recovery. |
| `src/audio.rs`, `src/resample.rs`, `native/resample/` | Capture and the statically linked Kaldi resampler. |
| `src/streamer.rs`, `src/endpointing.rs`, `src/vad.rs`, `src/windows.rs` | Tap endpointing, Core ML VAD, Hold window decoding, and word merging. |
| `src/asr.rs`, `src/coreml_worker.rs` | Recognition facade and framed worker IPC. |
| `src/model_fetch.rs`, `src/asr_tuning.rs`, `src/vocabulary.rs` | Verified artifacts, runtime profiles, and vocabulary. |
| `src/rewrite.rs`, `src/paste.rs`, `src/ax_paste.rs`, `src/clipboard.rs` | Optional rewrite, keystroke insertion, and clipboard rescue. |
| `src/hotkey.rs`, `src/permissions.rs`, `src/hud.rs`, `src/menubar.rs`, `src/settings_ui.rs` | Native macOS interface and permissions. |
| `native/ParakeetCoreMLWorker/` | Swift Core ML worker, native RNNT decoder, diagnostics, and Swift tests. |
| `src/bin/` | `bench_asr`, `bench_e2e`, `asr_diff`, `tune_asr`, and `provision_models`. |

[Architectural decisions](docs/ADR.md) explain the design.
[Benchmark instructions and evidence](bench/README.md) describe latency and
quality checks. Historical measurements are not current latency guarantees.

## Verify changes

Run from the repository root on an Apple Silicon Mac:

```bash
scripts/make-app.sh
scripts/test-coreml-worker.sh
cargo test --locked
cargo test --locked --lib state_machine_pbt
cargo clippy --locked --all-targets --no-deps
cargo run --release --locked --bin bench_asr -- --help
```

[Testing and formal verification](docs/testing.md) documents the Hegel stateful PBT suites (`src/state_machine_pbt.rs`), TLA+ specs (`docs/tla/`), and `everystate` trace conformance checks.

For changes that can affect recognized text, generate synthetic fixtures,
build the diff tool, record a baseline **before** the change, and compare
**after** it. These commands require downloaded models and the native worker,
but no microphone or Accessibility permission:

```bash
scripts/bench-latency.sh
cargo build --release --locked --bin asr_diff
./target/release/asr_diff --record
./target/release/asr_diff
```

A comparison exits nonzero on transcript drift. Do not overwrite the baseline
after a change to make it pass. Encoder or feature changes also require the
human-speech gold gate. Point it at the freshly built worker:

```bash
COREML_WORKER="$PWD/target/release/parakeet-coreml-worker" \
  REPETITIONS=10 scripts/bench-gold.sh
```

The gold manifest owns the WER and CER limits. Lexical scoring ignores case
and punctuation, while the report tracks exact formatting separately.
The script's exit status gates the shipping configuration. Vocabulary and
optional TDT-v3 evaluation runs write separate reports but do not determine
that exit status. Inspect those reports before relying on either result.

Endpoint and Hold fault checks require **BlackHole 2ch**, microphone
permission for the launching process, and exclusive use of the audio device.
The Hold fault check also needs the three-second synthetic fixture from
`scripts/bench-latency.sh`. Build the replay tool before either check:

```bash
cargo build --release --locked --bin bench_e2e
scripts/bench-endpoint-policy.sh
scripts/check-vad-failure.sh
```

Run only one ASR benchmark at a time. Check other machine load before
measuring and record fixture, commit, and load conditions with any published
numbers. Rebuild the worker and benchmark binaries before measuring.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your
option. Downloaded models have separate licenses. See
[third-party notices](THIRD_PARTY_NOTICES.md) for FluidAudio, Parakeet,
encoder buckets, Silero, and the resampler.
