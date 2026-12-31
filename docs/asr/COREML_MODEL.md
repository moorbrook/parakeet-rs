# Core ML model contract

Shipping recognizer: FluidInference's offline int8 Parakeet Unified EN 0.6B (`nvidia/parakeet-unified-en-0.6b`, FastConformer-RNNT, greedy decode, 1,024-piece `vocab.json`, punctuation and capitalization retained).

- **FluidAudio pin:** `native/ParakeetCoreMLWorker/Package.swift` (moorbrook fork revision, ADR-0038; enforced by `tests/repo_hygiene.rs`).
- **Model & VAD artifact pins (revisions, byte sizes, SHA-256 digests):** `src/model_fetch.rs` is the single source of truth; first-use downloads stream through SHA-256 verification and atomic publish before use (ADR-0024).

## Replacement bar

The compiled `.mlmodelc` pack is a reviewed upstream artifact without an in-repo exporter. Any replacement must ship its conversion code + toolchain lock, preserve the frontend/tokenizer/decoder seam, and pass the gold corpus (`scripts/bench-gold.sh`) before updating `src/model_fetch.rs`.

## Offline vs. streaming

FluidAudio's upstream benchmark records 2.15% WER / 123.3× RTFx for 15 s full-attention offline vs. 2.21% WER / 29.1× RTFx for 70/13/13 streaming (2.08 s baked right-context latency). Parakeet stays on offline + speculative/Hold windowing until a streaming backend beats the full production pipeline on latency, quality, and memory.

## Runtime & power notes

- Requires Apple Silicon + macOS 14+; worker/model failures surface as setup errors.
- `powermetrics` needs elevated privileges and samples coarser than sub-second decodes; energy claims require a controlled repeated workload.
