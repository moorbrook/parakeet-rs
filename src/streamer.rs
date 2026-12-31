//! Dictation-session driver. Two modes:
//!
//! - **`Mode::VadAutoStop`** (tap-once UX): runs Silero VAD on the capture
//!   stream and finishes the session when it detects end-of-speech.
//! - **`Mode::Manual`** (press-and-hold UX): no VAD — the caller decides
//!   when to stop by calling `Session::finalize()`. Used when the hotkey
//!   itself defines the speech window.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use parking_lot::{Condvar, Mutex};

use crate::asr::Asr;
use crate::audio::{AudioCapture, CaptureCutoffHandle, Recording};
use crate::ax_paste::FocusTarget;
use crate::endpointing::{
    confirmation_windows, EndpointEvent, EndpointPolicy, EndpointTracker, SAMPLE_RATE,
    WINDOW_SAMPLES,
};
use crate::performance::{next_session_id, PhaseTimer, PhaseTimerMode};
use crate::vad::Vad;
use crate::windows::{
    merge_words_at_cut, words_to_text, HoldWindowConfig, SeamCut, SeamOutcome, WindowPlanner, Word,
};

/// If the user starts dictation and says nothing within this window, give up.
const NO_SPEECH_TIMEOUT: Duration = Duration::from_secs(5);

/// Hold-mode safety cap: refuse to record longer than this even if the user
/// keeps the key held. Matches the VAD's `max_speech_duration` so both modes
/// have the same upper bound on a single utterance.
const MANUAL_MAX_RECORDING: Duration = Duration::from_secs(30);

/// How long the Hold loop blocks on the audio tap before re-checking the
/// hotkey signal. This is the floor on release-to-observed latency, so it is
/// deliberately shorter than a capture callback period rather than the 15 ms
/// sleep that used to cost 12-14 ms of the measured baseline.
const MANUAL_POLL: Duration = Duration::from_millis(3);

/// Failure stage reported by [`start`] so the app can give distinct notices
/// for microphone permission/device errors, Silero VAD load failures, and
/// watcher thread spawn failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartFailureStage {
    Microphone,
    Vad,
    WatcherSpawn,
}

#[derive(Debug)]
pub struct StartStageError {
    pub stage: StartFailureStage,
    pub source: anyhow::Error,
}

impl std::fmt::Display for StartStageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.source)
    }
}

impl std::error::Error for StartStageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.source.as_ref())
    }
}

/// How often active capture polls protection status (Carbon Secure Keyboard
/// Entry + `AXSecureTextField`) so a protected input field opening mid-session
/// cancels dictation even if macOS hides key-up.
const SECURE_POLL_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Silero VAD watches the stream and ends the session when speech stops.
    VadAutoStop,
    /// Caller drives stop explicitly via `Session::finalize()`.
    Manual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndpointStrategy {
    /// Previous behavior: wait for the full VAD confirmation, then decode.
    Serial,
    /// Decode after the first silent frame, but retain the full confirmation
    /// window before committing the recording.
    Speculative,
}

pub enum Outcome {
    /// End of speech reached. Carries mono samples already at
    /// [`SAMPLE_RATE`]; `AudioCapture` resampled them during the capture
    /// callbacks, so no conversion work remains on this path.
    /// `timer` already has `mark_capture_end` (and `mark_vad_endpoint` in
    /// VadAutoStop mode) populated; the consumer is responsible for the
    /// remaining `mark_asr_*` / `mark_paste_done` calls and the final
    /// `emit()`. See `docs/latency-plan.md` §1.
    Speech {
        samples: Vec<f32>,
        sample_rate: u32,
        /// Transcript decoded during the VAD confirmation window. `None`
        /// means the app must run the normal post-capture decode.
        early_transcript: Option<String>,
        /// Target foreground app / AX element / selection captured at the
        /// exact release, Stop, or VAD endpoint before blocking tail ASR.
        focus_target: Option<Box<FocusTarget>>,
        timer: Box<PhaseTimer>,
    },
    /// User aborted before any audio was eligible to commit.
    Cancelled,
    /// macOS Secure Keyboard Entry became active during capture.
    SecureInterrupted,
    /// VAD never saw speech in the timeout window (VadAutoStop mode only).
    NoSpeech,
    Error(anyhow::Error),
}

struct VadSet {
    /// The policy-configured detector is the only authority allowed to end a
    /// recording. Fast and Long-form modes share the same commit path.
    confirming: Vad,
    /// Optional low-latency detector that starts provisional ASR, but can never
    /// commit a recording by itself. Failure to load or infer degrades cleanly
    /// to serial mode using `confirming` alone instead of aborting dictation.
    candidate: Option<Vad>,
}

struct VadRun {
    capture: AudioCapture,
    vad: VadSet,
    asr: Arc<Asr>,
    endpoint_strategy: EndpointStrategy,
    confirmation_ms: u32,
    tap_rx: Receiver<Vec<f32>>,
    signal_rx: Receiver<Signal>,
    endpoint_target: Arc<EndpointTargetSlot>,
    timer: PhaseTimer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Signal {
    Cancel,
    Finalize,
}

/// Drain all queued control signals, giving `Cancel` precedence over `Finalize`
/// so a late cancel queued right behind finalize is never dropped.
fn poll_signal(signal_rx: &Receiver<Signal>) -> Option<Signal> {
    let mut observed: Option<Signal> = None;
    while let Ok(sig) = signal_rx.try_recv() {
        match sig {
            Signal::Cancel => return Some(Signal::Cancel),
            Signal::Finalize => observed = Some(Signal::Finalize),
        }
    }
    observed
}

enum EndpointTargetState {
    Unstarted,
    Capturing,
    Ready(Option<FocusTarget>),
}

/// Release/Stop-edge target snapshot slot. `trigger_async_capture()` fires on
/// a short-lived background thread so `Session::finalize()` never blocks the
/// CGEventTap callback or holds `DictationFsm`'s lock across AX IPC, while
/// still capturing the exact foreground app/element/selection at release even
/// if Hold VAD is still loading.
struct EndpointTargetSlot {
    state: Mutex<EndpointTargetState>,
    ready_cv: Condvar,
}

impl EndpointTargetSlot {
    fn new() -> Self {
        Self {
            state: Mutex::new(EndpointTargetState::Unstarted),
            ready_cv: Condvar::new(),
        }
    }

    fn trigger_async_capture(self: &Arc<Self>) {
        // Synchronously pin the frontmost app PID + bundle ID at the exact
        // release/Stop edge BEFORE spawning the async AX enrichment thread so
        // an app switch while the thread schedules can never bind to app B.
        let pinned = crate::ax_paste::frontmost_app();
        let mut state = self.state.lock();
        if !matches!(*state, EndpointTargetState::Unstarted) {
            return;
        }
        *state = EndpointTargetState::Capturing;
        drop(state);

        let slot = Arc::clone(self);
        let spawn = std::thread::Builder::new()
            .name("focus-snapshot".into())
            .spawn(move || {
                let target = pinned.map(|(pid, bundle_id)| {
                    crate::ax_paste::capture_focus_target_for_pinned(pid, bundle_id)
                });
                let mut state = slot.state.lock();
                *state = EndpointTargetState::Ready(target);
                slot.ready_cv.notify_all();
            });
        if spawn.is_err() {
            let mut state = self.state.lock();
            *state = EndpointTargetState::Ready(None);
            self.ready_cv.notify_all();
        }
    }

    fn wait_or_capture(&self) -> Option<FocusTarget> {
        let mut state = self.state.lock();
        match &*state {
            EndpointTargetState::Unstarted => {
                *state = EndpointTargetState::Capturing;
                drop(state);
                let target = crate::ax_paste::capture_focus_target();
                let mut state = self.state.lock();
                *state = EndpointTargetState::Ready(target.clone());
                self.ready_cv.notify_all();
                target
            }
            EndpointTargetState::Capturing => {
                let _ = self
                    .ready_cv
                    .wait_for(&mut state, Duration::from_millis(250));
                match &*state {
                    EndpointTargetState::Ready(target) => target.clone(),
                    _ => None,
                }
            }
            EndpointTargetState::Ready(target) => target.clone(),
        }
    }
}

pub struct Session {
    signal_tx: Sender<Signal>,
    cutoff: Option<CaptureCutoffHandle>,
    endpoint_target: Option<Arc<EndpointTargetSlot>>,
    join: Option<JoinHandle<()>>,
}

/// Outcome half — owned by the watcher thread. Cannot be `Send`-cloned
/// because `Receiver<T>` is single-consumer, so we split it out at
/// construction time and pass it directly to the watcher.
pub struct OutcomeRx(pub Receiver<Outcome>);

impl Session {
    /// Discard the in-flight recording. Produces `Outcome::Cancelled`.
    pub fn cancel(&self) {
        if let Some(cutoff) = &self.cutoff {
            let _ = cutoff.freeze_now();
        }
        let _ = self.signal_tx.send(Signal::Cancel);
    }

    /// Stop capture immediately at the current sample count (wait-free atomic
    /// freeze), kick off an off-tap snapshot of the focused destination before
    /// any tail ASR runs, and commit the audio collected up to this instant.
    pub fn finalize(&self) {
        if let Some(cutoff) = &self.cutoff {
            let _ = cutoff.freeze_now();
        }
        if let Some(slot) = &self.endpoint_target {
            slot.trigger_async_capture();
        }
        let _ = self.signal_tx.send(Signal::Finalize);
    }
    /// Freeze capture, send `Signal::Cancel`, and detach the watcher thread
    /// without blocking on `JoinHandle::join()`. Used on `applicationWillTerminate:`
    /// so the main thread never joins a background watcher during shutdown.
    pub fn cancel_detached(mut self) {
        self.cancel();
        let _ = self.join.take();
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.signal_tx.send(Signal::Cancel);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

/// Start a new dictation session in the given mode. `vad_model` is only
/// loaded for `Mode::VadAutoStop`; in `Mode::Manual` the path is ignored.
///
/// Returns the command half (kept by `App` so hotkey edges can reach it)
/// and the outcome half (passed directly to the watcher thread that
/// waits for the session to finish).
pub fn start(
    vad_model: &Path,
    mode: Mode,
    asr: Arc<Asr>,
    endpoint_policy: EndpointPolicy,
    hold_windows: HoldWindowConfig,
) -> Result<(Session, OutcomeRx)> {
    start_with_strategy_on_device(
        vad_model,
        mode,
        asr,
        EndpointStrategy::Speculative,
        endpoint_policy.confirmation_ms(),
        hold_windows,
        None,
    )
}

/// Benchmark seam: an explicit endpoint strategy, a silence window the
/// shipping policies need not name, and an explicit capture device for
/// deterministic loopback runs. Production goes through [`start`].
pub fn start_with_strategy_on_device(
    vad_model: &Path,
    mode: Mode,
    asr: Arc<Asr>,
    endpoint_strategy: EndpointStrategy,
    confirmation_ms: u32,
    hold_windows: HoldWindowConfig,
    input_device: Option<&str>,
) -> Result<(Session, OutcomeRx)> {
    let (tap_tx, tap_rx) = channel::<Vec<f32>>();
    let (signal_tx, signal_rx) = channel::<Signal>();
    let (outcome_tx, outcome_rx) = channel::<Outcome>();

    let capture = match input_device {
        Some(name) => AudioCapture::start_with_tap_on_device(tap_tx, Some(name)),
        None => AudioCapture::start_with_tap(tap_tx),
    }
    .context("starting capture")
    .map_err(|source| {
        anyhow::Error::new(StartStageError {
            stage: StartFailureStage::Microphone,
            source,
        })
    })?;
    let capture_started_at = Instant::now();
    let cutoff = capture.cutoff_handle();
    let endpoint_target = Arc::new(EndpointTargetSlot::new());

    // Anchor the audio timeline immediately after capture becomes live. VAD
    // construction happens while the microphone records leading silence, so
    // starting this clock after VAD load would shift every sample-derived
    // endpoint earlier than its matching wall-clock instant.
    let timer_mode = if input_device.is_some() {
        PhaseTimerMode::Bench
    } else {
        PhaseTimerMode::Real
    };
    let timer = PhaseTimer::start(timer_mode, next_session_id());

    let vad = if matches!(mode, Mode::VadAutoStop) {
        // Silero is a small RNN; two single-threaded states cost far less than
        // the ASR pass they allow us to hide behind endpoint confirmation.
        let confirming = Vad::load_confirming(vad_model, confirmation_ms)
            .context("loading confirming Silero VAD")
            .map_err(|source| {
                anyhow::Error::new(StartStageError {
                    stage: StartFailureStage::Vad,
                    source,
                })
            })?;
        let candidate = match Vad::load_candidate(vad_model) {
            Ok(vad) => Some(vad),
            Err(error) => {
                log::warn!(
                    "candidate Silero VAD failed to load; continuing in serial mode: {error:#}"
                );
                None
            }
        };
        Some(VadSet {
            confirming,
            candidate,
        })
    } else {
        None
    };

    // Hold's own Silero state is NOT loaded here. Tap pays that load before the
    // spawn because its VAD owns the endpoint and the session is meaningless
    // without it; Hold's only chooses window boundaries, and the first one
    // cannot arrive for seconds. Loading it on this side would put 100-300 ms
    // on the hotkey-down edge, the same edge that fires the engine prime, for
    // no benefit — so `run_manual` builds it as its first act instead, while
    // capture is already running and the tap is already buffering.
    let hold_vad_model = vad_model.to_path_buf();
    let hold_asr = Arc::clone(&asr);
    let endpoint_target_for_watcher = Arc::clone(&endpoint_target);

    let join = std::thread::Builder::new()
        .name(match mode {
            Mode::VadAutoStop => "vad-watcher".into(),
            Mode::Manual => "hold-watcher".into(),
        })
        .spawn(move || {
            let outcome = match mode {
                Mode::VadAutoStop => match vad {
                    Some(vad) => run_vad(VadRun {
                        capture,
                        vad,
                        asr,
                        endpoint_strategy,
                        confirmation_ms,
                        tap_rx,
                        signal_rx,
                        endpoint_target: endpoint_target_for_watcher,
                        timer,
                    }),
                    None => Outcome::Error(anyhow!("VadAutoStop spawned without a VAD model")),
                },
                Mode::Manual => {
                    // Check if Cancel or Finalize already arrived before paying
                    // Hold VAD load latency, and anchor the 30 s safety timer
                    // at audio capture readiness.
                    match poll_signal(&signal_rx) {
                        Some(Signal::Cancel) => finish(capture, Outcome::Cancelled),
                        Some(Signal::Finalize) => {
                            let mut timer = timer;
                            timer.mark_vad_endpoint();
                            finish_manual(capture, timer, None, &endpoint_target_for_watcher)
                        }
                        None => run_manual(
                            capture,
                            tap_rx,
                            signal_rx,
                            timer,
                            capture_started_at,
                            &endpoint_target_for_watcher,
                            build_hold_windowing(&hold_vad_model, &hold_asr, hold_windows),
                        ),
                    }
                }
            };
            let _ = outcome_tx.send(outcome);
        })
        .context("spawning session watcher")
        .map_err(|source| {
            anyhow::Error::new(StartStageError {
                stage: StartFailureStage::WatcherSpawn,
                source,
            })
        })?;

    Ok((
        Session {
            signal_tx,
            cutoff: Some(cutoff),
            endpoint_target: Some(endpoint_target),
            join: Some(join),
        },
        OutcomeRx(outcome_rx),
    ))
}

/// Decode a recording exactly as a Hold session would have, from a buffer
/// rather than a live microphone.
///
/// Quality harnesses need to compare a windowed transcript against the plain
/// single-pass one on the same audio, which the live path cannot give them
/// without a loopback device and a real hold. The VAD, the planner, and the
/// merge are the same code; only the audio source and the threading differ,
/// and the merge is order-deterministic so decoding the windows in sequence
/// here yields the transcript the session would have produced.
pub fn decode_hold_windowed(
    asr: &Asr,
    vad_model: &Path,
    samples: &[f32],
    config: HoldWindowConfig,
) -> Result<String> {
    config.validate().map_err(|reason| anyhow!(reason))?;
    if !asr.reports_token_spans() {
        bail!("this recognizer reports no word boundaries, so windows cannot be joined");
    }
    let mut vad = Vad::load_candidate(vad_model).context("loading Silero for windowed decode")?;
    let mut planner = WindowPlanner::new(config, u64::from(WINDOW_SAMPLES));
    let mut merged: Vec<Word> = Vec::new();

    let frames = samples.len() / WINDOW_SAMPLES as usize;
    let mut prev_cut: Option<SeamCut> = None;
    for index in 0..frames {
        let frame =
            &samples[index * WINDOW_SAMPLES as usize..(index + 1) * WINDOW_SAMPLES as usize];
        vad.accept_waveform(frame)?;
        let Some(cut) = planner.observe_frame(vad.detected()) else {
            continue;
        };
        let from = cut.start as usize;
        let to = (cut.end as usize).min(samples.len());
        if from >= to {
            continue;
        }
        let words = asr.recognize_window(&samples[from..to], SAMPLE_RATE, cut.start_seconds())?;
        let (next_merged, seam) = merge_words_at_cut(&merged, &words, cut.start_seconds(), prev_cut);
        merged = next_merged;
        prev_cut = Some(SeamCut {
            reason: cut.reason,
            left_end_s: to as f32 / SAMPLE_RATE as f32,
        });
        if seam.needs_full_redecode() {
            log::info!(
                "hold windowed decode hit an unresolved seam; falling back immediately to single-pass ASR"
            );
            return asr.recognize(samples, SAMPLE_RATE);
        }
    }

    let tail_start = (planner.open_window_start() as usize).min(samples.len());
    let tail_start_s = tail_start as f32 / SAMPLE_RATE as f32;
    let tail = asr.recognize_window(&samples[tail_start..], SAMPLE_RATE, tail_start_s)?;
    let (next_merged, seam) = merge_words_at_cut(&merged, &tail, tail_start_s, prev_cut);
    merged = next_merged;
    if seam.needs_full_redecode() {
        log::info!(
            "hold windowed decode hit an unresolved tail seam; falling back to single-pass ASR"
        );
        return asr.recognize(samples, SAMPLE_RATE);
    }
    let text = words_to_text(&merged);
    if text.trim().is_empty() && !samples.is_empty() {
        return asr.recognize(samples, SAMPLE_RATE);
    }
    Ok(text)
}

/// Build the Hold-mode window state, or `None` with a reason logged. Never an
/// error: dictation must still work when windowing cannot.
///
/// Called from the Hold watcher thread rather than from `start`, so the Silero
/// load stays off the hotkey-down edge. Audio captured while it runs is not
/// lost: `AudioCapture` is already accumulating the recording and the tap is an
/// unbounded channel, so the first loop iteration drains whatever queued up and
/// the planner sees every frame in order.
fn build_hold_windowing(
    vad_model: &Path,
    asr: &Arc<Asr>,
    config: HoldWindowConfig,
) -> Option<HoldWindowing> {
    if !config.enabled {
        log::debug!("hold windowing off by configuration");
        return None;
    }
    if !asr.reports_token_spans() {
        log::info!("hold windowing off: this recognizer reports no word boundaries");
        return None;
    }
    if let Err(reason) = config.validate() {
        log::warn!("hold windowing off: {reason}");
        return None;
    }
    let vad = match Vad::load_candidate(vad_model) {
        Ok(vad) => vad,
        Err(error) => {
            log::warn!("hold windowing off: loading Silero failed: {error:#}");
            return None;
        }
    };
    let decoder = match WindowDecoder::spawn(asr.clone()) {
        Ok(decoder) => decoder,
        Err(error) => {
            log::warn!("hold windowing off: {error:#}");
            return None;
        }
    };
    Some(HoldWindowing {
        vad,
        planner: WindowPlanner::new(config, u64::from(WINDOW_SAMPLES)),
        decoder,
    })
}

fn run_vad(run: VadRun) -> Outcome {
    let VadRun {
        capture,
        mut vad,
        asr,
        endpoint_strategy,
        confirmation_ms,
        tap_rx,
        signal_rx,
        endpoint_target,
        mut timer,
    } = run;

    let mut window_buf: Vec<f32> = Vec::with_capacity(WINDOW_SAMPLES as usize * 4);
    let mut window: Vec<f32> = Vec::with_capacity(WINDOW_SAMPLES as usize);
    let mut mono_audio: Vec<f32> = Vec::with_capacity(SAMPLE_RATE as usize * 5);
    let mut endpoint = EndpointTracker::new(confirmation_ms);
    let mut candidate_speech_end: Option<u64> = None;
    let mut processed_vad_samples: u64 = 0;
    let mut early_transcript: Option<String> = None;
    let session_start = Instant::now();
    let mut last_secure_check = Instant::now();
    let mut saw_speech = false;
    let mut speech_started_at: Option<Instant> = None;

    loop {
        match poll_signal(&signal_rx) {
            Some(Signal::Cancel) => return finish(capture, Outcome::Cancelled),
            Some(Signal::Finalize) => {
                let target = endpoint_target.wait_or_capture();
                return finish_at_vad_endpoint(capture, timer, None, target);
            }
            None => {}
        }

        if last_secure_check.elapsed() >= SECURE_POLL_INTERVAL {
            last_secure_check = Instant::now();
            if crate::ax_paste::is_protected_input_active() {
                log::warn!("run_vad: protected input became active; cancelling session");
                return finish(capture, Outcome::SecureInterrupted);
            }
        }

        if !saw_speech && session_start.elapsed() > NO_SPEECH_TIMEOUT {
            return finish(capture, Outcome::NoSpeech);
        }

        let chunk = match tap_rx.recv_timeout(Duration::from_millis(20)) {
            Ok(c) => c,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return Outcome::Error(anyhow!("audio tap closed before VAD finished"));
            }
        };

        window_buf.extend_from_slice(&chunk);
        mono_audio.extend(chunk);

        while window_buf.len() >= WINDOW_SAMPLES as usize {
            // Poll Cancel/Finalize between frames inside multi-frame callbacks
            // so a late Cancel is never delayed until after endpoint commit.
            match poll_signal(&signal_rx) {
                Some(Signal::Cancel) => return finish(capture, Outcome::Cancelled),
                Some(Signal::Finalize) => {
                    let target = endpoint_target.wait_or_capture();
                    return finish_at_vad_endpoint(capture, timer, None, target);
                }
                None => {}
            }

            window.clear();
            window.extend(window_buf.drain(..WINDOW_SAMPLES as usize));
            if let Err(error) = vad.confirming.accept_waveform(&window) {
                return Outcome::Error(error.context("confirming Core ML VAD inference failed"));
            }
            processed_vad_samples = processed_vad_samples.saturating_add(u64::from(WINDOW_SAMPLES));

            let detected_now = vad.confirming.detected();
            let confirming_positive = vad.confirming.last_frame_positive();
            let mut candidate_detected = None;
            let mut candidate_positive = false;
            if let Some(candidate) = vad.candidate.as_mut() {
                match candidate.accept_waveform(&window) {
                    Ok(()) => {
                        candidate_detected = Some(candidate.detected());
                        candidate_positive = candidate.last_frame_positive();
                    }
                    Err(error) => {
                        log::warn!(
                            "candidate Core ML VAD inference failed; degrading to serial mode: {error:#}"
                        );
                        vad.candidate = None;
                        early_transcript = None;
                        candidate_speech_end = None;
                    }
                }
            }
            if detected_now && !saw_speech {
                saw_speech = true;
                speech_started_at = Some(Instant::now());
            }

            // Invalidate any provisional speculative transcript immediately on
            // the first positive speech frame after the snapshot.
            if early_transcript.is_some() && (confirming_positive || candidate_positive) {
                early_transcript = None;
                candidate_speech_end = None;
                log::debug!(
                    "positive VAD frame at {:.3}s; invalidated speculative transcript",
                    processed_vad_samples as f32 / SAMPLE_RATE as f32
                );
            }

            let effective_strategy = if vad.candidate.is_some() {
                endpoint_strategy
            } else {
                EndpointStrategy::Serial
            };

            if effective_strategy == EndpointStrategy::Serial && !detected_now && saw_speech {
                match poll_signal(&signal_rx) {
                    Some(Signal::Cancel) => return finish(capture, Outcome::Cancelled),
                    Some(Signal::Finalize) => {
                        let target = endpoint_target.wait_or_capture();
                        return finish_at_vad_endpoint(capture, timer, None, target);
                    }
                    None => {}
                }
                let speech_end_sample = candidate_speech_end.unwrap_or_else(|| {
                    let confirmed_silence_samples =
                        u64::from(confirmation_windows(confirmation_ms))
                            * u64::from(WINDOW_SAMPLES);
                    processed_vad_samples.saturating_sub(confirmed_silence_samples)
                });
                timer
                    .mark_speech_end_at_audio_offset(speech_end_sample as f32 / SAMPLE_RATE as f32);
                let target = crate::ax_paste::capture_focus_target();
                return finish_at_vad_endpoint(capture, timer, None, target);
            }

            if let Some(cand_det) = candidate_detected {
                let endpoint_event = endpoint.observe(cand_det);
                match endpoint_event {
                    EndpointEvent::Candidate { speech_end_sample } => {
                        candidate_speech_end = Some(speech_end_sample);
                        log::debug!(
                            "endpoint candidate at {:.3}s",
                            speech_end_sample as f32 / SAMPLE_RATE as f32
                        );
                        // Require confirmed speech (`saw_speech`) before
                        // launching synchronous speculative ASR so isolated
                        // single-frame clicks never block the VAD loop.
                        if effective_strategy == EndpointStrategy::Speculative && saw_speech {
                            timer.mark_asr_start();
                            early_transcript = match asr.recognize(&mono_audio, SAMPLE_RATE) {
                                Ok(text) if !text.trim().is_empty() => Some(text),
                                Ok(_) => None,
                                Err(error) => {
                                    log::warn!(
                                        "speculative ASR failed; final decode will retry: {error:#}"
                                    );
                                    None
                                }
                            };
                            timer.mark_asr_done();
                            // Check immediately for Cancel or Finalize that
                            // arrived during the blocking speculative ASR call
                            // (never dropping a queued Finalize).
                            match poll_signal(&signal_rx) {
                                Some(Signal::Cancel) => {
                                    return finish(capture, Outcome::Cancelled);
                                }
                                Some(Signal::Finalize) => {
                                    let target = endpoint_target.wait_or_capture();
                                    return finish_at_vad_endpoint(capture, timer, None, target);
                                }
                                None => {}
                            }
                        }
                    }
                    EndpointEvent::SpeechResumed => {
                        log::debug!(
                            "speech resumed at {:.3}s; invalidating endpoint candidate",
                            processed_vad_samples as f32 / SAMPLE_RATE as f32
                        );
                        candidate_speech_end = None;
                        if early_transcript.take().is_some() {
                            log::debug!("speech resumed; discarded speculative transcript");
                        }
                    }
                    EndpointEvent::Confirmed { .. } => {}
                    EndpointEvent::None => {}
                }
            }

            if effective_strategy == EndpointStrategy::Speculative && !detected_now && saw_speech {
                match poll_signal(&signal_rx) {
                    Some(Signal::Cancel) => return finish(capture, Outcome::Cancelled),
                    Some(Signal::Finalize) => {
                        let target = endpoint_target.wait_or_capture();
                        return finish_at_vad_endpoint(capture, timer, None, target);
                    }
                    None => {}
                }
                let committed_early = if candidate_detected == Some(true) {
                    None
                } else {
                    early_transcript
                };
                let speech_end_sample = candidate_speech_end.unwrap_or_else(|| {
                    let confirmed_silence_samples =
                        u64::from(confirmation_windows(confirmation_ms))
                            * u64::from(WINDOW_SAMPLES);
                    processed_vad_samples.saturating_sub(confirmed_silence_samples)
                });
                timer
                    .mark_speech_end_at_audio_offset(speech_end_sample as f32 / SAMPLE_RATE as f32);
                let target = crate::ax_paste::capture_focus_target();
                return finish_at_vad_endpoint(capture, timer, committed_early, target);
            }

            if let Some(t) = speech_started_at {
                if t.elapsed() > Duration::from_secs(crate::vad::MAX_SPEECH_S as u64) {
                    let target = crate::ax_paste::capture_focus_target();
                    return finish_at_vad_endpoint(capture, timer, None, target);
                }
            }
        }
    }
}

fn finish_at_vad_endpoint(
    capture: AudioCapture,
    mut timer: PhaseTimer,
    early_transcript: Option<String>,
    focus_target: Option<FocusTarget>,
) -> Outcome {
    timer.mark_vad_endpoint();
    finish_with_recording(capture, timer, early_transcript, focus_target)
}

/// One window handed to the background decoder. `start_s` is where the window
/// begins in the recording, which is also where its overlap with the previous
/// window begins.
struct WindowJob {
    samples: Vec<f32>,
    start_s: f32,
    cut_after_this: Option<SeamCut>,
    queued_at: Instant,
    is_tail: bool,
}

/// Explicit execution status of the Hold background window decoder.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum DecoderStatus {
    #[default]
    Active,
    AbandonedOnSeam,
    Cancelled,
    Errored(String),
}

/// What the background decoder produced for a whole held recording.
#[derive(Default)]
struct WindowSummary {
    words: Vec<Word>,
    windows: usize,
    seams: Vec<SeamOutcome>,
    status: DecoderStatus,
    tail_queue_wait: Duration,
    tail_decode: Duration,
}

struct WindowDecoder {
    job_tx: Option<Sender<WindowJob>>,
    cancel: Arc<AtomicBool>,
    join: JoinHandle<WindowSummary>,
}

impl WindowDecoder {
    fn spawn(asr: Arc<Asr>) -> Result<Self> {
        let (job_tx, job_rx) = channel::<WindowJob>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let join = std::thread::Builder::new()
            .name("hold-windows".into())
            .spawn(move || {
                let mut summary = WindowSummary::default();
                let mut prev_cut: Option<SeamCut> = None;
                for job in job_rx {
                    if cancel_worker.load(Ordering::Acquire) {
                        if summary.status == DecoderStatus::Active {
                            summary.status = DecoderStatus::Cancelled;
                        }
                        continue;
                    }
                    let queued_for = job.queued_at.elapsed();
                    let started = Instant::now();
                    if summary.status == DecoderStatus::Active {
                        match asr.recognize_window(&job.samples, SAMPLE_RATE, job.start_s) {
                            Ok(next) => {
                                let (merged, seam) = merge_words_at_cut(
                                    &summary.words,
                                    &next,
                                    job.start_s,
                                    prev_cut,
                                );
                                summary.words = merged;
                                if seam.needs_full_redecode() {
                                    summary.status = DecoderStatus::AbandonedOnSeam;
                                }
                                summary.seams.push(seam);
                                prev_cut = job.cut_after_this;
                            }
                            Err(error) => {
                                summary.status = DecoderStatus::Errored(format!("{error:#}"));
                            }
                        }
                        summary.windows += 1;
                    }
                    if job.is_tail {
                        summary.tail_queue_wait = queued_for;
                        summary.tail_decode = started.elapsed();
                    }
                }
                summary
            })
            .context("spawning the Hold window decoder")?;
        Ok(Self {
            job_tx: Some(job_tx),
            cancel,
            join,
        })
    }

    fn submit(
        &self,
        samples: Vec<f32>,
        start_s: f32,
        cut_after_this: Option<SeamCut>,
        is_tail: bool,
    ) {
        if let Some(tx) = &self.job_tx {
            let _ = tx.send(WindowJob {
                samples,
                start_s,
                cut_after_this,
                queued_at: Instant::now(),
                is_tail,
            });
        }
    }

    /// Skip any remaining queued windows and wait for the worker thread to exit.
    fn cancel_and_finish(self) {
        self.cancel.store(true, Ordering::Release);
        let _ = self.finish();
    }

    /// Close the queue and wait for every submitted window.
    fn finish(mut self) -> WindowSummary {
        self.job_tx = None;
        self.join.join().unwrap_or_else(|_| WindowSummary {
            status: DecoderStatus::Errored("Hold window decoder panicked".to_string()),
            ..WindowSummary::default()
        })
    }
}

/// Silero state and the cut planner for one held recording.
struct HoldWindowing {
    vad: Vad,
    planner: WindowPlanner,
    decoder: WindowDecoder,
}

fn run_manual(
    capture: AudioCapture,
    tap_rx: Receiver<Vec<f32>>,
    signal_rx: Receiver<Signal>,
    mut timer: PhaseTimer,
    session_start: Instant,
    endpoint_target: &EndpointTargetSlot,
    mut windowing: Option<HoldWindowing>,
) -> Outcome {
    let mut last_secure_check = Instant::now();
    let mut window_buf: Vec<f32> = Vec::with_capacity(WINDOW_SAMPLES as usize * 4);
    let mut frame: Vec<f32> = Vec::with_capacity(WINDOW_SAMPLES as usize);
    let mut cut_audio: Vec<f32> = Vec::with_capacity(SAMPLE_RATE as usize * 8);
    let mut cut_audio_start: u64 = 0;

    loop {
        match poll_signal(&signal_rx) {
            Some(Signal::Cancel) => {
                if let Some(windowing) = windowing {
                    windowing.decoder.cancel_and_finish();
                }
                return finish(capture, Outcome::Cancelled);
            }
            Some(Signal::Finalize) => {
                timer.mark_vad_endpoint();
                return finish_manual(capture, timer, windowing, endpoint_target);
            }
            None => {}
        }

        if last_secure_check.elapsed() >= SECURE_POLL_INTERVAL {
            last_secure_check = Instant::now();
            if crate::ax_paste::is_protected_input_active() {
                log::warn!("run_manual: protected input became active; cancelling Hold");
                if let Some(windowing) = windowing {
                    windowing.decoder.cancel_and_finish();
                }
                return finish(capture, Outcome::SecureInterrupted);
            }
        }

        let mut chunk = match tap_rx.recv_timeout(MANUAL_POLL) {
            Ok(chunk) => Some(chunk),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                if let Some(windowing) = windowing.take() {
                    log::warn!("audio tap closed during hold; decoding the recording in one pass");
                    windowing.decoder.cancel_and_finish();
                }
                std::thread::sleep(MANUAL_POLL);
                None
            }
        };
        while let Some(samples) = chunk {
            match poll_signal(&signal_rx) {
                Some(Signal::Cancel) => {
                    if let Some(windowing) = windowing {
                        windowing.decoder.cancel_and_finish();
                    }
                    return finish(capture, Outcome::Cancelled);
                }
                Some(Signal::Finalize) => {
                    timer.mark_vad_endpoint();
                    return finish_manual(capture, timer, windowing, endpoint_target);
                }
                None => {}
            }
            let mut vad_failure = None;
            if let Some(state) = &mut windowing {
                window_buf.extend_from_slice(&samples);
                cut_audio.extend_from_slice(&samples);
                while window_buf.len() >= WINDOW_SAMPLES as usize {
                    frame.clear();
                    frame.extend(window_buf.drain(..WINDOW_SAMPLES as usize));
                    if let Err(error) = state.vad.accept_waveform(&frame) {
                        vad_failure = Some(error);
                        break;
                    }
                    let Some(cut) = state.planner.observe_frame(state.vad.detected()) else {
                        continue;
                    };
                    let from = (cut.start.saturating_sub(cut_audio_start)) as usize;
                    let to = (cut.end.saturating_sub(cut_audio_start)) as usize;
                    let to = to.min(cut_audio.len());
                    if from >= to {
                        log::warn!("hold window {from}..{to} is empty; skipping the cut");
                        continue;
                    }
                    let left_end_s = cut.end as f32 / SAMPLE_RATE as f32;
                    log::debug!(
                        "hold window {:.2}s..{left_end_s:.2}s ({:?}), next starts at {:.2}s",
                        cut.start_seconds(),
                        cut.reason,
                        cut.overlap_start_seconds(),
                    );
                    state.decoder.submit(
                        cut_audio[from..to].to_vec(),
                        cut.start_seconds(),
                        Some(SeamCut {
                            reason: cut.reason,
                            left_end_s,
                        }),
                        false,
                    );
                    let keep = (cut.next_start.saturating_sub(cut_audio_start)) as usize;
                    cut_audio.drain(..keep.min(cut_audio.len()));
                    cut_audio_start = cut.next_start;
                }
            }
            if let Some(error) = vad_failure {
                log::warn!(
                    "hold windowing off: VAD inference failed: {error:#}; decoding the recording in one pass"
                );
                if let Some(disabled) = windowing.take() {
                    disabled.decoder.cancel_and_finish();
                }
                window_buf.clear();
                cut_audio.clear();
            }
            chunk = tap_rx.try_recv().ok();
        }

        if session_start.elapsed() > MANUAL_MAX_RECORDING {
            timer.mark_vad_endpoint();
            return finish_manual(capture, timer, windowing, endpoint_target);
        }
    }
}

/// Stop capture, decode whatever tail is left, and merge it onto the windows
/// already decoded during the hold.
fn finish_manual(
    capture: AudioCapture,
    mut timer: PhaseTimer,
    windowing: Option<HoldWindowing>,
    endpoint_target: &EndpointTargetSlot,
) -> Outcome {
    if crate::ax_paste::is_protected_input_active() {
        log::warn!("finish_manual: protected input active at release; discarding Hold");
        if let Some(windowing) = windowing {
            windowing.decoder.cancel_and_finish();
        }
        return finish(capture, Outcome::SecureInterrupted);
    }
    let focus_target = endpoint_target.wait_or_capture();
    if focus_target
        .as_ref()
        .is_some_and(|t| t.protection == crate::ax_paste::ProtectionStatus::Protected)
    {
        log::warn!("finish_manual: endpoint focus target was protected; discarding Hold");
        if let Some(windowing) = windowing {
            windowing.decoder.cancel_and_finish();
        }
        return finish(capture, Outcome::SecureInterrupted);
    }
    let recording = match capture.stop() {
        Ok(recording) => recording,
        Err(error) => {
            if let Some(windowing) = windowing {
                windowing.decoder.cancel_and_finish();
            }
            return Outcome::Error(error);
        }
    };
    let Recording {
        samples,
        sample_rate,
    } = recording;
    if samples.is_empty() {
        if let Some(windowing) = windowing {
            windowing.decoder.cancel_and_finish();
        }
        return Outcome::Cancelled;
    }
    let audio_s = samples.len() as f32 / sample_rate as f32;
    timer.mark_capture_end(audio_s);

    let Some(HoldWindowing {
        mut vad,
        planner,
        decoder,
    }) = windowing
    else {
        return Outcome::Speech {
            samples,
            sample_rate,
            early_transcript: None,
            focus_target: focus_target.map(Box::new),
            timer: Box::new(timer),
        };
    };

    vad.request_shutdown();

    if sample_rate != SAMPLE_RATE {
        log::warn!(
            "hold windowing expected {SAMPLE_RATE} Hz capture, got {sample_rate}; \
             decoding the recording in one pass"
        );
        decoder.cancel_and_finish();
        return Outcome::Speech {
            samples,
            sample_rate,
            early_transcript: None,
            focus_target: focus_target.map(Box::new),
            timer: Box::new(timer),
        };
    }

    timer.mark_asr_start();
    let tail_start = (planner.open_window_start() as usize).min(samples.len());
    let tail_s = (samples.len() - tail_start) as f32 / SAMPLE_RATE as f32;
    decoder.submit(
        samples[tail_start..].to_vec(),
        tail_start as f32 / SAMPLE_RATE as f32,
        None,
        true,
    );
    let summary = decoder.finish();
    timer.mark_asr_done();

    let early_transcript = match summary.status {
        DecoderStatus::Errored(error) => {
            log::warn!("hold window decode failed ({error}); decoding the recording in one pass");
            None
        }
        DecoderStatus::AbandonedOnSeam | DecoderStatus::Cancelled => {
            log::info!(
                "hold windows={} seams={:?} status={:?}; decoding the recording in one pass",
                summary.windows,
                summary.seams,
                summary.status
            );
            None
        }
        DecoderStatus::Active => {
            let text = words_to_text(&summary.words);
            log::info!(
                "hold windows={} seams={:?} tail={tail_s:.2}s queued={:.1}ms decode={:.1}ms",
                summary.windows,
                summary.seams,
                summary.tail_queue_wait.as_secs_f32() * 1_000.0,
                summary.tail_decode.as_secs_f32() * 1_000.0,
            );
            if text.trim().is_empty() {
                None
            } else {
                Some(text)
            }
        }
    };
    Outcome::Speech {
        samples,
        sample_rate,
        early_transcript,
        focus_target: focus_target.map(Box::new),
        timer: Box::new(timer),
    }
}

fn finish_with_recording(
    capture: AudioCapture,
    mut timer: PhaseTimer,
    early_transcript: Option<String>,
    focus_target: Option<FocusTarget>,
) -> Outcome {
    match capture.stop() {
        Ok(rec) => {
            let Recording {
                samples,
                sample_rate,
            } = rec;
            if samples.is_empty() {
                return Outcome::Cancelled;
            }
            let audio_s = samples.len() as f32 / sample_rate as f32;
            timer.mark_capture_end(audio_s);
            Outcome::Speech {
                samples,
                sample_rate,
                early_transcript,
                focus_target: focus_target.map(Box::new),
                timer: Box::new(timer),
            }
        }
        Err(e) => Outcome::Error(e),
    }
}

fn finish(capture: AudioCapture, outcome: Outcome) -> Outcome {
    let _ = capture.stop();
    outcome
}

#[cfg(test)]
pub(crate) enum TestSessionSignal {
    Cancel,
    Finalize,
}

/// Pure, hardware-free model of the VAD + Speculative ASR + Hold WindowDecoder
/// session pipeline used to verify `docs/tla/StreamerLifecycle.tla` via
/// `everystate conform`.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StreamerPhase {
    AwaitingSpeech,
    Speaking,
    SpeculativeReady,
    DoneSpeech,
    DoneCancelled,
    DoneSecure,
    DoneNoSpeech,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TargetSlotPhase {
    Unstarted,
    Capturing,
    Ready,
}

#[cfg(test)]
pub(crate) struct StreamerPipelineModel {
    pub phase: StreamerPhase,
    pub saw_speech: bool,
    pub has_early: bool,
    pub candidate_degraded: bool,
    pub decoder_status: DecoderStatus,
    pub target_slot: TargetSlotPhase,
    pub committed_stale_early: bool,
    pub decoded_after_abandon: bool,
}

#[cfg(test)]
impl StreamerPipelineModel {
    pub(crate) fn new() -> Self {
        Self {
            phase: StreamerPhase::AwaitingSpeech,
            saw_speech: false,
            has_early: false,
            candidate_degraded: false,
            decoder_status: DecoderStatus::Active,
            target_slot: TargetSlotPhase::Unstarted,
            committed_stale_early: false,
            decoded_after_abandon: false,
        }
    }

    pub(crate) fn confirm_speech(&mut self) {
        if matches!(
            self.phase,
            StreamerPhase::AwaitingSpeech
                | StreamerPhase::Speaking
                | StreamerPhase::SpeculativeReady
        ) {
            self.saw_speech = true;
            self.has_early = false;
            self.phase = StreamerPhase::Speaking;
        }
    }

    pub(crate) fn speculative_decode_ok(&mut self) {
        if self.phase == StreamerPhase::Speaking && self.saw_speech && !self.candidate_degraded {
            self.has_early = true;
            self.phase = StreamerPhase::SpeculativeReady;
        }
    }

    pub(crate) fn positive_frame_invalidates(&mut self) {
        if self.phase == StreamerPhase::SpeculativeReady {
            self.has_early = false;
            self.phase = StreamerPhase::Speaking;
        }
    }

    pub(crate) fn degrade_candidate_vad(&mut self) {
        if matches!(
            self.phase,
            StreamerPhase::AwaitingSpeech
                | StreamerPhase::Speaking
                | StreamerPhase::SpeculativeReady
        ) {
            self.candidate_degraded = true;
            self.has_early = false;
            if self.phase == StreamerPhase::SpeculativeReady {
                self.phase = StreamerPhase::Speaking;
            }
        }
    }

    pub(crate) fn signal_cancel(&mut self) {
        if matches!(
            self.phase,
            StreamerPhase::AwaitingSpeech
                | StreamerPhase::Speaking
                | StreamerPhase::SpeculativeReady
        ) {
            self.has_early = false;
            if self.decoder_status == DecoderStatus::Active {
                self.decoder_status = DecoderStatus::Cancelled;
            }
            self.phase = StreamerPhase::DoneCancelled;
        }
    }

    pub(crate) fn secure_interrupt(&mut self) {
        if matches!(
            self.phase,
            StreamerPhase::AwaitingSpeech
                | StreamerPhase::Speaking
                | StreamerPhase::SpeculativeReady
        ) {
            self.has_early = false;
            if self.decoder_status == DecoderStatus::Active {
                self.decoder_status = DecoderStatus::Cancelled;
            }
            self.phase = StreamerPhase::DoneSecure;
        }
    }

    pub(crate) fn trigger_finalize(&mut self) {
        if matches!(
            self.phase,
            StreamerPhase::AwaitingSpeech
                | StreamerPhase::Speaking
                | StreamerPhase::SpeculativeReady
        ) {
            if self.target_slot == TargetSlotPhase::Unstarted {
                self.target_slot = TargetSlotPhase::Capturing;
            }
            self.has_early = false;
            self.target_slot = TargetSlotPhase::Ready;
            self.phase = StreamerPhase::DoneSpeech;
        }
    }

    pub(crate) fn commit_vad_endpoint(&mut self) {
        if matches!(
            self.phase,
            StreamerPhase::Speaking | StreamerPhase::SpeculativeReady
        ) && self.saw_speech
        {
            if self.has_early && self.candidate_degraded {
                self.committed_stale_early = true;
            }
            self.target_slot = TargetSlotPhase::Ready;
            self.phase = StreamerPhase::DoneSpeech;
        }
    }

    pub(crate) fn no_speech_timeout(&mut self) {
        if self.phase == StreamerPhase::AwaitingSpeech && !self.saw_speech {
            self.phase = StreamerPhase::DoneNoSpeech;
        }
    }

    pub(crate) fn hold_seam_disputed(&mut self) {
        if matches!(
            self.phase,
            StreamerPhase::AwaitingSpeech
                | StreamerPhase::Speaking
                | StreamerPhase::SpeculativeReady
        ) && self.decoder_status == DecoderStatus::Active
        {
            self.decoder_status = DecoderStatus::AbandonedOnSeam;
        }
    }

    pub(crate) fn hold_window_err(&mut self) {
        if matches!(
            self.phase,
            StreamerPhase::AwaitingSpeech
                | StreamerPhase::Speaking
                | StreamerPhase::SpeculativeReady
        ) && self.decoder_status == DecoderStatus::Active
        {
            self.decoder_status = DecoderStatus::Errored("window error".into());
        }
    }
}

#[cfg(test)]
impl Session {
    /// Construct an in-memory stub session without touching CoreAudio or worker threads.
    pub(crate) fn test_stub() -> (Self, Receiver<TestSessionSignal>) {
        let (signal_tx, signal_rx) = channel::<Signal>();
        let (test_tx, test_rx) = channel::<TestSessionSignal>();
        std::thread::spawn(move || {
            while let Ok(sig) = signal_rx.recv() {
                let mapped = match sig {
                    Signal::Cancel => TestSessionSignal::Cancel,
                    Signal::Finalize => TestSessionSignal::Finalize,
                };
                if test_tx.send(mapped).is_err() {
                    break;
                }
            }
        });
        (
            Self {
                signal_tx,
                cutoff: None,
                endpoint_target: None,
                join: None,
            },
            test_rx,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_signal_gives_cancel_precedence_and_preserves_finalize() {
        let (tx, rx) = channel();
        tx.send(Signal::Finalize).unwrap();
        assert_eq!(poll_signal(&rx), Some(Signal::Finalize));

        tx.send(Signal::Finalize).unwrap();
        tx.send(Signal::Cancel).unwrap();
        assert_eq!(poll_signal(&rx), Some(Signal::Cancel));
    }
}
