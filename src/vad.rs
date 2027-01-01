//! Session-local Silero VAD through a dedicated native Core ML worker.

use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{anyhow, Context, Result};

use crate::coreml_worker::{CoreMlWorkerConfig, WorkerProcess};
use crate::endpointing::SPECULATIVE_MIN_SILENCE_S;

pub const VAD_SAMPLE_RATE: i32 = 16_000;
pub const MIN_SPEECH_S: f32 = 0.200;
pub const CANDIDATE_MIN_SPEECH_S: f32 = SPECULATIVE_MIN_SILENCE_S;
pub const MAX_SPEECH_S: f32 = 30.0;
/// Capture, Core ML inference, and endpoint policy advance in 32 ms frames.
pub const WINDOW_SIZE: i32 = 512;

pub struct Vad {
    process: WorkerProcess,
    state: SpeechState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpeechPhase {
    Silence,
    PendingSpeech { start: u64 },
    Speaking,
    PendingSilence { end: u64 },
}

/// Duration confirmation stays independent of the inference implementation.
struct SpeechState {
    sample: u64,
    phase: SpeechPhase,
    last_positive: bool,
    /// Exact first positive sample of the first confirmed speech segment
    /// (frame 0 of a 7-frame confirmation streak, not confirming frame 6),
    /// ensuring Tap's 30 s speech cap starts at true acoustic onset (Finding H).
    first_speech_onset: Option<u64>,
    min_speech: u64,
    min_silence: u64,
}

impl SpeechState {
    fn new(min_speech: u64, min_silence: u64) -> Self {
        Self {
            sample: 0,
            phase: SpeechPhase::Silence,
            last_positive: false,
            first_speech_onset: None,
            min_speech,
            min_silence,
        }
    }

    fn detected(&self) -> bool {
        matches!(
            self.phase,
            SpeechPhase::Speaking | SpeechPhase::PendingSilence { .. }
        )
    }

    fn first_speech_onset_sample(&self) -> Option<u64> {
        self.first_speech_onset
    }

    fn observe(&mut self, probability: f32) {
        // Credit the full duration of the qualifying frame (starting at
        // `frame_start = self.sample` before advancing by `WINDOW_SIZE`) so
        // 7 frames (224 ms) meet the 200 ms speech gate and 3 quiet frames
        // (96 ms) satisfy Tap Fast's 90 ms confirmation window.
        let frame_start = self.sample;
        self.sample += WINDOW_SIZE as u64;
        self.last_positive = probability > 0.5;
        self.phase = if probability > 0.5 {
            match self.phase {
                SpeechPhase::Silence => {
                    if self.sample - frame_start >= self.min_speech {
                        self.first_speech_onset.get_or_insert(frame_start);
                        SpeechPhase::Speaking
                    } else {
                        SpeechPhase::PendingSpeech { start: frame_start }
                    }
                }
                SpeechPhase::PendingSpeech { start } => {
                    if self.sample - start >= self.min_speech {
                        self.first_speech_onset.get_or_insert(start);
                        SpeechPhase::Speaking
                    } else {
                        SpeechPhase::PendingSpeech { start }
                    }
                }
                SpeechPhase::Speaking | SpeechPhase::PendingSilence { .. } => SpeechPhase::Speaking,
            }
        } else if probability <= 0.35 {
            match self.phase {
                SpeechPhase::Silence | SpeechPhase::PendingSpeech { .. } => SpeechPhase::Silence,
                SpeechPhase::Speaking => {
                    if self.sample - frame_start >= self.min_silence {
                        SpeechPhase::Silence
                    } else {
                        SpeechPhase::PendingSilence { end: frame_start }
                    }
                }
                SpeechPhase::PendingSilence { end } => {
                    if self.sample - end >= self.min_silence {
                        SpeechPhase::Silence
                    } else {
                        SpeechPhase::PendingSilence { end }
                    }
                }
            }
        } else {
            // Hysteresis deadband (0.35, 0.5]: reset unconfirmed speech starts
            // (including exact 0.5), while holding confirmed speech states.
            match self.phase {
                SpeechPhase::Silence | SpeechPhase::PendingSpeech { .. } => SpeechPhase::Silence,
                SpeechPhase::Speaking => SpeechPhase::Speaking,
                SpeechPhase::PendingSilence { end } => SpeechPhase::PendingSilence { end },
            }
        };
    }
}

impl Vad {
    pub fn load_candidate(model: &Path) -> Result<Self> {
        Self::load_candidate_cancellable(model, None)
    }

    pub fn load_candidate_cancellable(model: &Path, cancel: Option<&AtomicBool>) -> Result<Self> {
        Self::load_with_durations(
            model,
            SPECULATIVE_MIN_SILENCE_S,
            CANDIDATE_MIN_SPEECH_S,
            cancel,
        )
    }

    pub fn load_confirming(model: &Path, confirmation_ms: u32) -> Result<Self> {
        Self::load_with_durations(model, confirmation_ms as f32 / 1_000.0, MIN_SPEECH_S, None)
    }

    fn load_with_durations(
        model: &Path,
        min_silence: f32,
        min_speech: f32,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self> {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(anyhow!("Core ML VAD startup cancelled"));
        }
        if !model.is_dir() {
            return Err(anyhow!(
                "Core ML Silero VAD model missing: {}",
                model.display()
            ));
        }
        let worker = CoreMlWorkerConfig::discover()?.worker_path;
        let mut child = Command::new(worker)
            .arg("--vad-model")
            .arg(model)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .context("starting Core ML VAD worker")?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("VAD worker stdin missing"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("VAD worker stdout missing"))?;
        let mut process = WorkerProcess::new(child, stdin, stdout)?;
        process.transaction(Duration::from_secs(60), |p, deadline| {
            p.read_ready_cancellable(deadline, cancel)
        })?;
        Ok(Self {
            process,
            state: SpeechState::new(
                (min_speech * VAD_SAMPLE_RATE as f32) as u64,
                (min_silence * VAD_SAMPLE_RATE as f32) as u64,
            ),
        })
    }

    pub fn accept_waveform(&mut self, samples: &[f32]) -> Result<()> {
        self.accept_waveform_cancellable(samples, None)
    }

    pub fn accept_waveform_cancellable(
        &mut self,
        samples: &[f32],
        cancel: Option<&AtomicBool>,
    ) -> Result<()> {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(anyhow!("Core ML VAD frame cancelled"));
        }
        if samples.len() != WINDOW_SIZE as usize {
            return Err(anyhow!("VAD expects a 512-sample capture frame"));
        }
        let probability = self
            .process
            .transaction(Duration::from_secs(2), |p, deadline| {
                p.vad_probability_cancellable(samples, deadline, cancel)
            })?;
        self.state.observe(probability);
        Ok(())
    }

    pub fn detected(&self) -> bool {
        self.state.detected()
    }

    /// True if the most recently observed frame crossed the speech threshold
    /// (`probability > 0.5`), even if a single frame did not yet flip `detected`.
    pub fn last_frame_positive(&self) -> bool {
        self.state.last_positive
    }

    /// Exact sample offset where the first confirmed speech segment began
    /// (frame 0 of a multi-frame speech confirmation streak, not the final
    /// confirming frame).
    pub fn speech_onset_sample(&self) -> Option<u64> {
        self.state.first_speech_onset_sample()
    }

    /// Stop inference now; Drop reaps the process after the tail ASR completes.
    pub(crate) fn request_shutdown(&mut self) {
        self.process.request_shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confirmation_rejects_a_click_and_waits_through_a_short_pause() {
        let mut state = SpeechState::new(3200, 8800);
        state.observe(0.9);
        assert!(!state.detected());
        assert!(state.last_positive);
        // Exact 0.5 boundary resets unconfirmed speech start cleanly.
        state.observe(0.5);
        assert!(!state.detected());
        assert!(!state.last_positive);
        assert_eq!(state.phase, SpeechPhase::Silence);
        // 6 frames = 3072 samples (< 3200): not yet detected.
        for _ in 0..6 {
            state.observe(0.9);
        }
        assert!(!state.detected());
        // 7th frame = 3584 samples (224 ms >= 200 ms): speech confirmed.
        state.observe(0.9);
        assert!(state.detected());
        // Exact onset was frame 2 (after 1 click + 1 deadband = 1024 samples),
        // NOT confirming frame 8 (4096 samples)!
        assert_eq!(state.first_speech_onset_sample(), Some(2 * WINDOW_SIZE as u64));
        state.observe(0.0);
        state.observe(0.0);
        assert!(state.detected());
        state.observe(0.9);
        assert!(state.detected());
        // 17 silent frames = 8704 samples (< 8800): still waiting.
        for _ in 0..17 {
            state.observe(0.0);
        }
        assert!(state.detected());
        // 18th silent frame = 9216 samples (576 ms >= 550 ms): silence confirmed.
        state.observe(0.0);
        assert!(!state.detected());
    }

    #[test]
    fn tap_fast_silence_confirms_in_three_frames_and_single_frame_candidate_works() {
        let mut fast = SpeechState::new(
            (MIN_SPEECH_S * VAD_SAMPLE_RATE as f32) as u64,
            (0.090 * VAD_SAMPLE_RATE as f32) as u64,
        );
        for _ in 0..7 {
            fast.observe(0.9);
        }
        assert!(fast.detected());
        fast.observe(0.0);
        fast.observe(0.0);
        assert!(fast.detected(), "2 quiet frames (64 ms) < 90 ms");
        fast.observe(0.0);
        assert!(!fast.detected(), "3 quiet frames (96 ms) >= 90 ms");
    }

    #[test]
    fn single_frame_candidate_onsets_and_releases_in_one_frame() {
        let mut candidate = SpeechState::new(
            (CANDIDATE_MIN_SPEECH_S * VAD_SAMPLE_RATE as f32) as u64,
            (SPECULATIVE_MIN_SILENCE_S * VAD_SAMPLE_RATE as f32) as u64,
        );
        assert!(!candidate.detected());
        // Single positive frame (32 ms >= CANDIDATE_MIN_SPEECH_S = 32 ms) turns detected ON.
        candidate.observe(0.9);
        assert!(candidate.detected());
        assert!(candidate.last_positive);
        // Deadband frame (0.4 in (0.35, 0.5]) holds Speaking.
        candidate.observe(0.4);
        assert!(candidate.detected());
        assert!(!candidate.last_positive);
        // Single quiet frame (<= 0.35, 32 ms >= SPECULATIVE_MIN_SILENCE_S) turns detected OFF.
        candidate.observe(0.0);
        assert!(!candidate.detected());
        assert!(!candidate.last_positive);
    }
}
