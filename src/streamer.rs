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

use anyhow::{anyhow, Context, Result};
use parking_lot::{Condvar, Mutex};

use crate::asr::Asr;
use crate::audio::{AudioCapture, CaptureCutoffHandle, Recording};
use crate::ax_paste::{FocusTarget, ObservedFieldSnapshot, ProtectionStatus};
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
const MAX_MANUAL_SAMPLES: usize = (MANUAL_MAX_RECORDING.as_secs() as usize) * (SAMPLE_RATE as usize);
/// Upper bound on Tap capture before speech onset is confirmed
/// (`NO_SPEECH_TIMEOUT + MAX_SPEECH_S`), preventing an unbounded startup
/// backlog from reaching CoreAudio/tap while VAD loads (Finding H).
const MAX_TAP_STARTUP_SAMPLES: usize =
    ((NO_SPEECH_TIMEOUT.as_secs() as usize) + (crate::vad::MAX_SPEECH_S as usize))
        * (SAMPLE_RATE as usize);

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
    cancel_flag: Arc<AtomicBool>,
    speculative_cancel: Arc<AtomicBool>,
    timer: PhaseTimer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Signal {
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
    Pinned(Option<(i32, Option<String>)>),
    Capturing,
    Ready(Option<FocusTarget>),
}

struct EndpointTargetInner {
    phase: EndpointTargetState,
    /// Owning `DictationFsm` session generation when bound to a live session.
    /// Generation-bound slots fail closed as `ProtectionStatus::Unknown` if no
    /// pre-release field+selection snapshot was verified for this session.
    session_gen: Option<u64>,
    /// Shared capture cutoff handle coupled to this session. The instant
    /// `cutoff.freeze_now()` flips `CUTOFF_FROZEN_BIT` (whether by release,
    /// cancel, VAD endpoint, or cap), no further monitor observation may
    /// overwrite `pre_release_field` (Findings F & G).
    cutoff: Option<CaptureCutoffHandle>,
    /// Explicit seal latched whenever capture freezes even on non-CoreAudio
    /// `CaptureStop` test harnesses.
    observations_sealed: bool,
    /// Latest verified `(owner_pid, AxElementHandle, SelectionRange)` observed
    /// during `Listening` before capture freeze so both automatic VAD endpoints
    /// and async pinned AX enrichment reject any field or selection switch.
    pre_release_field: Option<ObservedFieldSnapshot>,
}

/// Pure reconciliation between an endpoint capture snapshot and a pre-release
/// field+selection observation (Finding F).
fn reconcile_observed_target(
    raw: Option<FocusTarget>,
    expected: Option<&ObservedFieldSnapshot>,
    require_expected: bool,
) -> Option<FocusTarget> {
    let target = raw?;
    if target.protection == ProtectionStatus::Protected {
        return Some(target);
    }
    let matches = crate::ax_paste::matches_expected_field(
        target.pid,
        Some(target.pid),
        target.protection == ProtectionStatus::VerifiedOrdinary,
        target.ax_element.as_ref(),
        target.ax_owner_pid,
        target.selection,
        expected.map(|obs| (obs.owner_pid, &obs.element, obs.selection)),
        require_expected,
    );
    if matches {
        Some(target)
    } else {
        Some(FocusTarget {
            pid: target.pid,
            bundle_id: target.bundle_id,
            ax_element: None,
            ax_owner_pid: None,
            selection: None,
            protection: ProtectionStatus::Unknown,
        })
    }
}

/// Release/Stop-edge target snapshot slot. `pin_edge_synchronously()` pins the
/// frontmost app PID synchronously under `DictationFsm`'s lock at the exact
/// release/Stop edge, and `trigger_async_capture()` enriches AX details on a
/// short-lived background thread (verifying against the generation-bound
/// pre-release field+selection snapshot observed during `Listening`) so
/// `Session::finalize()` never blocks the CGEventTap callback or holds
/// `DictationFsm`'s lock across AX IPC.
pub(crate) struct EndpointTargetSlot {
    inner: Mutex<EndpointTargetInner>,
    ready_cv: Condvar,
    wait_timeout: Duration,
}

impl EndpointTargetSlot {
    pub(crate) fn new() -> Self {
        Self::with_options(None, None, Duration::from_millis(250))
    }

    pub(crate) fn for_session_with_cutoff(
        session_gen: u64,
        cutoff: CaptureCutoffHandle,
    ) -> Self {
        Self::with_options(Some(session_gen), Some(cutoff), Duration::from_millis(250))
    }

    #[cfg(test)]
    pub(crate) fn for_session(session_gen: u64) -> Self {
        Self::with_options(Some(session_gen), None, Duration::from_millis(250))
    }

    #[cfg(test)]
    pub(crate) fn with_wait_timeout(wait_timeout: Duration) -> Self {
        Self::with_options(None, None, wait_timeout)
    }

    fn with_options(
        session_gen: Option<u64>,
        cutoff: Option<CaptureCutoffHandle>,
        wait_timeout: Duration,
    ) -> Self {
        Self {
            inner: Mutex::new(EndpointTargetInner {
                phase: EndpointTargetState::Unstarted,
                session_gen,
                cutoff,
                observations_sealed: false,
                pre_release_field: None,
            }),
            ready_cv: Condvar::new(),
            wait_timeout,
        }
    }

    /// Seal `pre_release_field` against any subsequent `protection-monitor`
    /// update at the exact audio-freeze boundary (Findings F & G).
    pub(crate) fn seal_observations(&self) {
        self.inner.lock().observations_sealed = true;
    }

    fn observations_frozen(inner: &EndpointTargetInner) -> bool {
        inner.observations_sealed
            || inner
                .cutoff
                .as_ref()
                .is_some_and(CaptureCutoffHandle::is_frozen)
    }

    #[cfg(test)]
    pub(crate) fn phase_name(&self) -> &'static str {
        match self.inner.lock().phase {
            EndpointTargetState::Unstarted => "Unstarted",
            EndpointTargetState::Pinned(_) => "Pinned",
            EndpointTargetState::Capturing => "Capturing",
            EndpointTargetState::Ready(_) => "Ready",
        }
    }

    #[cfg(test)]
    pub(crate) fn begin_capturing_for_test(&self) -> bool {
        let mut inner = self.inner.lock();
        if matches!(
            inner.phase,
            EndpointTargetState::Unstarted | EndpointTargetState::Pinned(_)
        ) {
            inner.phase = EndpointTargetState::Capturing;
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub(crate) fn finish_capturing_for_test(&self, target: Option<FocusTarget>) -> bool {
        let mut inner = self.inner.lock();
        if matches!(inner.phase, EndpointTargetState::Capturing) {
            inner.phase = EndpointTargetState::Ready(target);
            self.ready_cv.notify_all();
            true
        } else {
            false
        }
    }

    /// Record the latest verified field+selection snapshot observed during
    /// `Listening` for `session_gen` (ignored if generation mismatches, once
    /// audio capture has frozen, or once the endpoint edge has been pinned).
    pub(crate) fn record_observed_field(
        &self,
        session_gen: u64,
        snapshot: ObservedFieldSnapshot,
    ) {
        let mut inner = self.inner.lock();
        if !Self::observations_frozen(&inner)
            && inner.session_gen.map_or(true, |g| g == session_gen)
            && matches!(inner.phase, EndpointTargetState::Unstarted)
        {
            inner.pre_release_field = Some(snapshot);
        }
    }

    /// Clear any cached pre-release field observation for `session_gen` when
    /// a subsequent monitor poll observes `ProtectionStatus::Unknown` or lacks
    /// a verified selection snapshot (ignored after audio capture has frozen).
    pub(crate) fn clear_observed_field(&self, session_gen: u64) {
        let mut inner = self.inner.lock();
        if !Self::observations_frozen(&inner)
            && inner.session_gen.map_or(true, |g| g == session_gen)
            && matches!(inner.phase, EndpointTargetState::Unstarted)
        {
            inner.pre_release_field = None;
        }
    }

    /// Synchronously pin `(frontmost_pid, bundle_id)` at the exact release /
    /// Stop edge while still inside `DictationFsm`'s finalization path.
    pub(crate) fn pin_edge_synchronously(&self) {
        let mut inner = self.inner.lock();
        if matches!(inner.phase, EndpointTargetState::Unstarted) {
            inner.phase = EndpointTargetState::Pinned(crate::ax_paste::frontmost_app());
        }
    }

    pub(crate) fn trigger_async_capture(self: &Arc<Self>) {
        let (pinned, expected_field) = {
            let mut inner = self.inner.lock();
            let pinned = match std::mem::replace(&mut inner.phase, EndpointTargetState::Capturing) {
                EndpointTargetState::Unstarted => crate::ax_paste::frontmost_app(),
                EndpointTargetState::Pinned(pinned) => pinned,
                other => {
                    inner.phase = other;
                    return;
                }
            };
            let expected_field = pinned.as_ref().and_then(|(pid, _)| {
                inner
                    .pre_release_field
                    .as_ref()
                    .filter(|obs| obs.owner_pid == *pid)
                    .cloned()
            });
            (pinned, expected_field)
        };

        let slot = Arc::clone(self);
        let spawn = std::thread::Builder::new()
            .name("focus-snapshot".into())
            .spawn(move || {
                let target = pinned.map(|(pid, bundle_id)| {
                    crate::ax_paste::capture_focus_target_for_pinned_with_expected(
                        pid,
                        bundle_id,
                        expected_field.as_ref(),
                    )
                });
                let mut inner = slot.inner.lock();
                inner.phase = EndpointTargetState::Ready(target);
                slot.ready_cv.notify_all();
            });
        if spawn.is_err() {
            let mut inner = self.inner.lock();
            inner.phase = EndpointTargetState::Ready(None);
            self.ready_cv.notify_all();
        }
    }

    pub(crate) fn wait_or_else(
        &self,
        fallback: impl FnOnce() -> Option<FocusTarget>,
    ) -> Option<FocusTarget> {
        let mut inner = self.inner.lock();
        match &inner.phase {
            EndpointTargetState::Unstarted => {
                let expected_field = inner.pre_release_field.clone();
                let require_expected = inner.session_gen.is_some();
                inner.phase = EndpointTargetState::Capturing;
                drop(inner);
                let raw_target = fallback();
                let target =
                    reconcile_observed_target(raw_target, expected_field.as_ref(), require_expected);
                let mut inner = self.inner.lock();
                inner.phase = EndpointTargetState::Ready(target.clone());
                self.ready_cv.notify_all();
                target
            }
            EndpointTargetState::Pinned(pinned) => {
                let pinned = pinned.clone();
                let expected_field = pinned.as_ref().and_then(|(pid, _)| {
                    inner
                        .pre_release_field
                        .as_ref()
                        .filter(|obs| obs.owner_pid == *pid)
                        .cloned()
                });
                inner.phase = EndpointTargetState::Capturing;
                drop(inner);
                let target = pinned.map(|(pid, bundle_id)| {
                    crate::ax_paste::capture_focus_target_for_pinned_with_expected(
                        pid,
                        bundle_id,
                        expected_field.as_ref(),
                    )
                });
                let mut inner = self.inner.lock();
                inner.phase = EndpointTargetState::Ready(target.clone());
                self.ready_cv.notify_all();
                target
            }
            EndpointTargetState::Capturing => {
                let _ = self.ready_cv.wait_for(&mut inner, self.wait_timeout);
                match &inner.phase {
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
    /// Set ONLY on `cancel()` / `drop()` — interrupts Hold `WindowDecoder` and
    /// full-session cancellation.
    cancel_flag: Arc<AtomicBool>,
    /// Set on BOTH `cancel()` and `finalize()` — interrupts speculative Tap ASR
    /// promptly when Stop arrives without cancelling a Hold tail decode (Finding Q).
    speculative_cancel: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

/// Outcome half — owned by the watcher thread. Cannot be `Send`-cloned
/// because `Receiver<T>` is single-consumer, so we split it out at
/// construction time and pass it directly to the watcher.
pub struct OutcomeRx(pub Receiver<Outcome>);

impl Session {
    /// Discard the in-flight recording. Interrupts any blocked speculative or
    /// Hold window decode promptly and produces `Outcome::Cancelled`.
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Release);
        self.speculative_cancel.store(true, Ordering::Release);
        if let Some(cutoff) = &self.cutoff {
            let _ = cutoff.freeze_now();
        }
        let _ = self.signal_tx.send(Signal::Cancel);
    }

    /// Stop capture immediately at the current sample count (wait-free atomic
    /// freeze), interrupt any in-flight speculative Tap ASR without cancelling
    /// Hold tail decoding, kick off an off-tap snapshot of the focused
    /// destination before any tail ASR runs, and commit the audio collected up
    /// to this instant.
    pub fn finalize(&self) {
        self.speculative_cancel.store(true, Ordering::Release);
        if let Some(cutoff) = &self.cutoff {
            let _ = cutoff.freeze_now();
        }
        if let Some(slot) = &self.endpoint_target {
            slot.pin_edge_synchronously();
            slot.trigger_async_capture();
        }
        let _ = self.signal_tx.send(Signal::Finalize);
    }
    /// Freeze capture, interrupt in-flight decode, send `Signal::Cancel`, and
    /// detach the watcher thread without blocking on `JoinHandle::join()`.
    /// Used on `applicationWillTerminate:` so the main thread never joins a
    /// background watcher during shutdown.
    pub fn cancel_detached(mut self) {
        self.cancel();
        let _ = self.join.take();
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.cancel_flag.store(true, Ordering::Release);
        self.speculative_cancel.store(true, Ordering::Release);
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
    start_with_handles(
        vad_model,
        mode,
        asr,
        endpoint_policy,
        hold_windows,
        CaptureCutoffHandle::new(),
        Arc::new(EndpointTargetSlot::new()),
    )
}

pub(crate) fn start_with_handles(
    vad_model: &Path,
    mode: Mode,
    asr: Arc<Asr>,
    endpoint_policy: EndpointPolicy,
    hold_windows: HoldWindowConfig,
    cutoff: CaptureCutoffHandle,
    endpoint_target: Arc<EndpointTargetSlot>,
) -> Result<(Session, OutcomeRx)> {
    start_with_strategy_on_device_and_handles(
        vad_model,
        mode,
        asr,
        EndpointStrategy::Speculative,
        endpoint_policy.confirmation_ms(),
        hold_windows,
        None,
        cutoff,
        endpoint_target,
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
    start_with_strategy_on_device_and_handles(
        vad_model,
        mode,
        asr,
        endpoint_strategy,
        confirmation_ms,
        hold_windows,
        input_device,
        CaptureCutoffHandle::new(),
        Arc::new(EndpointTargetSlot::new()),
    )
}

#[allow(clippy::too_many_arguments)]
fn start_with_strategy_on_device_and_handles(
    vad_model: &Path,
    mode: Mode,
    asr: Arc<Asr>,
    endpoint_strategy: EndpointStrategy,
    confirmation_ms: u32,
    hold_windows: HoldWindowConfig,
    input_device: Option<&str>,
    cutoff: CaptureCutoffHandle,
    endpoint_target: Arc<EndpointTargetSlot>,
) -> Result<(Session, OutcomeRx)> {
    let (tap_tx, tap_rx) = channel::<Vec<f32>>();
    let (signal_tx, signal_rx) = channel::<Signal>();
    let (outcome_tx, outcome_rx) = channel::<Outcome>();

    // Enforce Hold's 30 s sample deadline directly at CoreAudio acceptance
    // before capture starts so a stalled Hold VAD load can never over-record,
    // and bound Tap's pre-onset startup backlog so stalled VAD loads cannot
    // accumulate unbounded audio before speech onset publishes the tighter cap.
    match mode {
        Mode::Manual => cutoff.set_max_samples(MAX_MANUAL_SAMPLES),
        Mode::VadAutoStop => cutoff.set_max_samples(MAX_TAP_STARTUP_SAMPLES),
    }

    let capture = AudioCapture::start_with_tap_and_cutoff(tap_tx, input_device, cutoff.clone())
        .context("starting capture")
        .map_err(|source| {
            anyhow::Error::new(StartStageError {
                stage: StartFailureStage::Microphone,
                source,
            })
        })?;
    let capture_started_at = Instant::now();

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
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_flag_for_watcher = Arc::clone(&cancel_flag);
    let speculative_cancel = Arc::new(AtomicBool::new(false));
    let speculative_cancel_for_watcher = Arc::clone(&speculative_cancel);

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
                        cancel_flag: cancel_flag_for_watcher,
                        speculative_cancel: speculative_cancel_for_watcher,
                        timer,
                    }),
                    None => Outcome::Error(anyhow!("VadAutoStop spawned without a VAD model")),
                },
                Mode::Manual => {
                    // Check if Cancel, Finalize, or the 30 s safety cap already
                    // fired before paying Hold VAD load latency.
                    match poll_signal(&signal_rx) {
                        Some(Signal::Cancel) => finish(capture, Outcome::Cancelled),
                        Some(Signal::Finalize) => {
                            let mut timer = timer;
                            timer.mark_vad_endpoint();
                            finish_manual(
                                capture,
                                timer,
                                None,
                                &endpoint_target_for_watcher,
                            )
                        }
                        None if capture_started_at.elapsed() > MANUAL_MAX_RECORDING => {
                            let _ = capture.cutoff_handle().freeze_now();
                            endpoint_target_for_watcher.seal_observations();
                            let mut timer = timer;
                            timer.mark_vad_endpoint();
                            finish_manual(
                                capture,
                                timer,
                                None,
                                &endpoint_target_for_watcher,
                            )
                        }
                        None => {
                            let windowing = if capture.cutoff_handle().is_frozen() {
                                None
                            } else {
                                build_hold_windowing(
                                    &hold_vad_model,
                                    &hold_asr,
                                    hold_windows,
                                    Arc::clone(&cancel_flag_for_watcher),
                                )
                            };
                            run_manual(
                                capture,
                                tap_rx,
                                signal_rx,
                                timer,
                                capture_started_at,
                                &endpoint_target_for_watcher,
                                &cancel_flag_for_watcher,
                                windowing,
                            )
                        }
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
            cancel_flag,
            speculative_cancel,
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
    if !config.enabled {
        log::debug!("offline hold windowing off by configuration; using single-pass ASR");
        return asr.recognize(samples, SAMPLE_RATE);
    }
    config.validate().map_err(|reason| anyhow!(reason))?;
    if !asr.reports_token_spans() {
        log::info!(
            "offline hold windowing off: recognizer reports no word boundaries; using single-pass ASR"
        );
        return asr.recognize(samples, SAMPLE_RATE);
    }
    let mut vad = match Vad::load_candidate(vad_model) {
        Ok(vad) => vad,
        Err(error) => {
            log::warn!(
                "offline hold windowing: loading Silero failed ({error:#}); falling back to single-pass ASR"
            );
            return asr.recognize(samples, SAMPLE_RATE);
        }
    };
    decode_hold_windowed_with_vad(asr, &mut vad, samples, config)
}

fn decode_hold_windowed_with_vad<V: VadFeed>(
    asr: &Asr,
    vad: &mut V,
    samples: &[f32],
    config: HoldWindowConfig,
) -> Result<String> {
    let mut planner = WindowPlanner::new(config, u64::from(WINDOW_SAMPLES));
    let mut merged: Vec<Word> = Vec::new();

    let frames = samples.len() / WINDOW_SAMPLES as usize;
    let mut prev_cut: Option<SeamCut> = None;
    for index in 0..frames {
        let frame =
            &samples[index * WINDOW_SAMPLES as usize..(index + 1) * WINDOW_SAMPLES as usize];
        if let Err(error) = vad.accept_waveform(frame) {
            log::warn!(
                "offline hold windowing: VAD inference failed ({error:#}); falling back to single-pass ASR"
            );
            return asr.recognize(samples, SAMPLE_RATE);
        }
        let Some(cut) = planner.observe_frame(vad.detected()) else {
            continue;
        };
        let from = cut.start as usize;
        let to = (cut.end as usize).min(samples.len());
        if from >= to {
            continue;
        }
        let words = match asr.recognize_window(&samples[from..to], SAMPLE_RATE, cut.start_seconds())
        {
            Ok(words) => words,
            Err(error) => {
                log::warn!(
                    "offline hold windowing: window decode failed ({error:#}); falling back to single-pass ASR"
                );
                return asr.recognize(samples, SAMPLE_RATE);
            }
        };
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
    let tail = match asr.recognize_window(&samples[tail_start..], SAMPLE_RATE, tail_start_s) {
        Ok(tail) => tail,
        Err(error) => {
            log::warn!(
                "offline hold windowing: tail decode failed ({error:#}); falling back to single-pass ASR"
            );
            return asr.recognize(samples, SAMPLE_RATE);
        }
    };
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
    cancel: Arc<AtomicBool>,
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
    let vad = match Vad::load_candidate_cancellable(vad_model, Some(&cancel)) {
        Ok(vad) => vad,
        Err(error) => {
            log::warn!("hold windowing off: loading Silero failed: {error:#}");
            return None;
        }
    };
    let decoder = match WindowDecoder::spawn(asr.clone(), cancel) {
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

pub(crate) trait VadFeed {
    fn accept_waveform(&mut self, samples: &[f32]) -> Result<()>;
    fn accept_waveform_cancellable(
        &mut self,
        samples: &[f32],
        cancel: Option<&AtomicBool>,
    ) -> Result<()> {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(anyhow!("VAD frame cancelled"));
        }
        self.accept_waveform(samples)
    }
    fn detected(&self) -> bool;
    fn last_frame_positive(&self) -> bool;
    /// Exact first positive sample of the first confirmed speech streak when
    /// tracked internally by the VAD implementation.
    fn speech_onset_sample(&self) -> Option<u64> {
        None
    }
    fn request_shutdown(&mut self) {}
}

impl VadFeed for Vad {
    fn accept_waveform(&mut self, samples: &[f32]) -> Result<()> {
        Vad::accept_waveform(self, samples)
    }
    fn accept_waveform_cancellable(
        &mut self,
        samples: &[f32],
        cancel: Option<&AtomicBool>,
    ) -> Result<()> {
        Vad::accept_waveform_cancellable(self, samples, cancel)
    }
    fn detected(&self) -> bool {
        Vad::detected(self)
    }
    fn last_frame_positive(&self) -> bool {
        Vad::last_frame_positive(self)
    }
    fn speech_onset_sample(&self) -> Option<u64> {
        Vad::speech_onset_sample(self)
    }
    fn request_shutdown(&mut self) {
        Vad::request_shutdown(self);
    }
}

pub(crate) trait CaptureStop {
    fn freeze_capture(&self);
    fn set_max_samples(&self, _max_samples: usize) {}
    fn stop_capture(self) -> Result<Recording>;
}

impl CaptureStop for AudioCapture {
    fn freeze_capture(&self) {
        let _ = self.cutoff_handle().freeze_now();
    }
    fn set_max_samples(&self, max_samples: usize) {
        self.cutoff_handle().set_max_samples(max_samples);
    }
    fn stop_capture(self) -> Result<Recording> {
        self.stop()
    }
}

fn run_vad(run: VadRun) -> Outcome {
    let VadRun {
        capture,
        vad,
        asr,
        endpoint_strategy,
        confirmation_ms,
        tap_rx,
        signal_rx,
        endpoint_target,
        cancel_flag,
        speculative_cancel,
        timer,
    } = run;
    run_vad_core_cancellable(
        capture,
        vad.confirming,
        vad.candidate,
        asr,
        endpoint_strategy,
        confirmation_ms,
        tap_rx,
        signal_rx,
        &endpoint_target,
        &cancel_flag,
        &speculative_cancel,
        timer,
        crate::ax_paste::is_protected_input_active,
        crate::ax_paste::capture_focus_target,
    )
}

fn max_tap_endpoint_samples(speech_start_sample: Option<u64>) -> usize {
    (speech_start_sample.unwrap_or(0) as usize).saturating_add(MAX_MANUAL_SAMPLES)
}

/// Complete an explicit `Signal::Finalize` in Tap mode:
/// - Freeze capture, seal `endpoint_target` observations, and check protection first.
/// - Stop capture BEFORE resolving `endpoint_target` so an empty recording
///   returns `Outcome::Cancelled` while leaving `targetSlot` untouched.
/// - If `Finalize` arrived before VAD had observed speech onset and the
///   recording exceeds `MAX_MANUAL_SAMPLES`, scan unprocessed frames through
///   `confirming` using cooperative cancellation (`cancel_flag` + `signal_rx`)
///   to locate exact first-positive speech onset (Findings H & Q).
#[allow(clippy::too_many_arguments)]
fn finish_vad_finalize<C, Vc, P, F>(
    capture: C,
    confirming: &mut Vc,
    processed_vad_samples: u64,
    mut speech_start_sample: Option<u64>,
    mut pending_positive_onset: Option<u64>,
    mut timer: PhaseTimer,
    endpoint_target: &EndpointTargetSlot,
    signal_rx: &Receiver<Signal>,
    cancel_flag: &AtomicBool,
    is_protected: &mut P,
    capture_focus: &mut F,
) -> Outcome
where
    C: CaptureStop,
    Vc: VadFeed,
    P: FnMut() -> bool,
    F: FnMut() -> Option<FocusTarget>,
{
    capture.freeze_capture();
    endpoint_target.seal_observations();
    if cancel_flag.load(Ordering::Acquire) || matches!(poll_signal(signal_rx), Some(Signal::Cancel))
    {
        let _ = capture.stop_capture();
        return Outcome::Cancelled;
    }
    if is_protected() {
        let _ = capture.stop_capture();
        return Outcome::SecureInterrupted;
    }
    timer.mark_vad_endpoint();
    let Recording {
        mut samples,
        sample_rate,
    } = match capture.stop_capture() {
        Ok(rec) => rec,
        Err(e) => return Outcome::Error(e),
    };
    if samples.is_empty() {
        return Outcome::Cancelled;
    }
    if speech_start_sample.is_none() && samples.len() > MAX_MANUAL_SAMPLES {
        let win = WINDOW_SAMPLES as usize;
        let mut offset = (processed_vad_samples as usize).min(samples.len());
        while offset + win <= samples.len() {
            if cancel_flag.load(Ordering::Acquire)
                || matches!(poll_signal(signal_rx), Some(Signal::Cancel))
            {
                return Outcome::Cancelled;
            }
            if let Err(err) = confirming
                .accept_waveform_cancellable(&samples[offset..offset + win], Some(cancel_flag))
            {
                if cancel_flag.load(Ordering::Acquire)
                    || matches!(poll_signal(signal_rx), Some(Signal::Cancel))
                {
                    return Outcome::Cancelled;
                }
                log::warn!("onset scan during early Finalize failed ({err:#}); using 30s ceiling");
                break;
            }
            let detected = confirming.detected();
            if confirming.last_frame_positive() {
                pending_positive_onset.get_or_insert(offset as u64);
            } else if !detected {
                pending_positive_onset = None;
            }
            if detected {
                speech_start_sample = Some(
                    confirming
                        .speech_onset_sample()
                        .or(pending_positive_onset)
                        .unwrap_or(offset as u64),
                );
                break;
            }
            offset += win;
        }
    }
    if cancel_flag.load(Ordering::Acquire) || matches!(poll_signal(signal_rx), Some(Signal::Cancel))
    {
        return Outcome::Cancelled;
    }
    samples.truncate(max_tap_endpoint_samples(speech_start_sample));
    if samples.is_empty() {
        return Outcome::Cancelled;
    }
    let target = endpoint_target.wait_or_else(capture_focus);
    if target
        .as_ref()
        .is_some_and(|t| t.protection == ProtectionStatus::Protected)
    {
        return Outcome::SecureInterrupted;
    }
    let audio_s = samples.len() as f32 / sample_rate as f32;
    timer.mark_capture_end(audio_s);
    Outcome::Speech {
        samples,
        sample_rate,
        early_transcript: None,
        focus_target: target.map(Box::new),
        timer: Box::new(timer),
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn run_vad_core<C, Vc, Vk, P, F>(
    capture: C,
    confirming: Vc,
    candidate: Option<Vk>,
    asr: Arc<Asr>,
    endpoint_strategy: EndpointStrategy,
    confirmation_ms: u32,
    tap_rx: Receiver<Vec<f32>>,
    signal_rx: Receiver<Signal>,
    endpoint_target: &EndpointTargetSlot,
    speculative_cancel: &AtomicBool,
    timer: PhaseTimer,
    is_protected: P,
    capture_focus: F,
) -> Outcome
where
    C: CaptureStop,
    Vc: VadFeed,
    Vk: VadFeed,
    P: FnMut() -> bool,
    F: FnMut() -> Option<FocusTarget>,
{
    let cancel_flag = AtomicBool::new(false);
    run_vad_core_cancellable(
        capture,
        confirming,
        candidate,
        asr,
        endpoint_strategy,
        confirmation_ms,
        tap_rx,
        signal_rx,
        endpoint_target,
        &cancel_flag,
        speculative_cancel,
        timer,
        is_protected,
        capture_focus,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_vad_core_cancellable<C, Vc, Vk, P, F>(
    capture: C,
    mut confirming: Vc,
    mut candidate: Option<Vk>,
    asr: Arc<Asr>,
    endpoint_strategy: EndpointStrategy,
    confirmation_ms: u32,
    tap_rx: Receiver<Vec<f32>>,
    signal_rx: Receiver<Signal>,
    endpoint_target: &EndpointTargetSlot,
    cancel_flag: &AtomicBool,
    speculative_cancel: &AtomicBool,
    mut timer: PhaseTimer,
    mut is_protected: P,
    mut capture_focus: F,
) -> Outcome
where
    C: CaptureStop,
    Vc: VadFeed,
    Vk: VadFeed,
    P: FnMut() -> bool,
    F: FnMut() -> Option<FocusTarget>,
{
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
    let mut speech_start_sample: Option<u64> = None;
    let mut pending_positive_onset: Option<u64> = None;

    loop {
        if cancel_flag.load(Ordering::Acquire) {
            capture.freeze_capture();
            endpoint_target.seal_observations();
            let _ = capture.stop_capture();
            return Outcome::Cancelled;
        }
        match poll_signal(&signal_rx) {
            Some(Signal::Cancel) => {
                capture.freeze_capture();
                endpoint_target.seal_observations();
                let _ = capture.stop_capture();
                return Outcome::Cancelled;
            }
            Some(Signal::Finalize) => {
                return finish_vad_finalize(
                    capture,
                    &mut confirming,
                    processed_vad_samples,
                    speech_start_sample,
                    pending_positive_onset,
                    timer,
                    endpoint_target,
                    &signal_rx,
                    cancel_flag,
                    &mut is_protected,
                    &mut capture_focus,
                );
            }
            None => {}
        }

        if last_secure_check.elapsed() >= SECURE_POLL_INTERVAL {
            last_secure_check = Instant::now();
            if is_protected() {
                log::warn!("run_vad: protected input became active; cancelling session");
                capture.freeze_capture();
                endpoint_target.seal_observations();
                let _ = capture.stop_capture();
                return Outcome::SecureInterrupted;
            }
        }

        if !saw_speech && session_start.elapsed() > NO_SPEECH_TIMEOUT {
            capture.freeze_capture();
            endpoint_target.seal_observations();
            let _ = capture.stop_capture();
            return Outcome::NoSpeech;
        }

        // Enforce the 30 s max-speech deadline OUTSIDE the frame loop so a
        // stalled or frozen audio tap can never leave Tap hanging indefinitely,
        // measuring the 30 s cap from speech onset (not from sample 0) so
        // leading silence never truncates final speech.
        if let Some(t) = speech_started_at {
            if t.elapsed() > Duration::from_secs(crate::vad::MAX_SPEECH_S as u64) {
                capture.freeze_capture();
                endpoint_target.seal_observations();
                if cancel_flag.load(Ordering::Acquire)
                    || matches!(poll_signal(&signal_rx), Some(Signal::Cancel))
                {
                    let _ = capture.stop_capture();
                    return Outcome::Cancelled;
                }
                let target = endpoint_target.wait_or_else(&mut capture_focus);
                return finish_at_vad_endpoint_generic(
                    capture,
                    timer,
                    None,
                    target,
                    Some(max_tap_endpoint_samples(speech_start_sample)),
                );
            }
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
            if cancel_flag.load(Ordering::Acquire) {
                capture.freeze_capture();
                endpoint_target.seal_observations();
                let _ = capture.stop_capture();
                return Outcome::Cancelled;
            }
            match poll_signal(&signal_rx) {
                Some(Signal::Cancel) => {
                    capture.freeze_capture();
                    endpoint_target.seal_observations();
                    let _ = capture.stop_capture();
                    return Outcome::Cancelled;
                }
                Some(Signal::Finalize) => {
                    return finish_vad_finalize(
                        capture,
                        &mut confirming,
                        processed_vad_samples,
                        speech_start_sample,
                        pending_positive_onset,
                        timer,
                        endpoint_target,
                        &signal_rx,
                        cancel_flag,
                        &mut is_protected,
                        &mut capture_focus,
                    );
                }
                None => {}
            }

            let frame_start = processed_vad_samples;
            window.clear();
            window.extend(window_buf.drain(..WINDOW_SAMPLES as usize));
            if let Err(error) = confirming.accept_waveform_cancellable(&window, Some(cancel_flag)) {
                capture.freeze_capture();
                endpoint_target.seal_observations();
                let _ = capture.stop_capture();
                if cancel_flag.load(Ordering::Acquire)
                    || matches!(poll_signal(&signal_rx), Some(Signal::Cancel))
                {
                    return Outcome::Cancelled;
                }
                return Outcome::Error(error.context("confirming Core ML VAD inference failed"));
            }
            processed_vad_samples = processed_vad_samples.saturating_add(u64::from(WINDOW_SAMPLES));

            let detected_now = confirming.detected();
            let confirming_positive = confirming.last_frame_positive();
            if !saw_speech {
                if confirming_positive {
                    pending_positive_onset.get_or_insert(frame_start);
                } else if !detected_now {
                    pending_positive_onset = None;
                }
            }
            let mut candidate_detected = None;
            let mut candidate_positive = false;
            if let Some(cand) = candidate.as_mut() {
                match cand.accept_waveform_cancellable(&window, Some(cancel_flag)) {
                    Ok(()) => {
                        candidate_detected = Some(cand.detected());
                        candidate_positive = cand.last_frame_positive();
                    }
                    Err(error) => {
                        if cancel_flag.load(Ordering::Acquire)
                            || matches!(poll_signal(&signal_rx), Some(Signal::Cancel))
                        {
                            capture.freeze_capture();
                            endpoint_target.seal_observations();
                            let _ = capture.stop_capture();
                            return Outcome::Cancelled;
                        }
                        log::warn!(
                            "candidate Core ML VAD inference failed; degrading to serial mode: {error:#}"
                        );
                        candidate = None;
                        early_transcript = None;
                        candidate_speech_end = None;
                    }
                }
            }
            if detected_now && !saw_speech {
                saw_speech = true;
                speech_started_at = Some(Instant::now());
                speech_start_sample = Some(
                    confirming
                        .speech_onset_sample()
                        .or(pending_positive_onset)
                        .unwrap_or(frame_start),
                );
                capture.set_max_samples(max_tap_endpoint_samples(speech_start_sample));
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

            let tap_cap = max_tap_endpoint_samples(speech_start_sample);
            let effective_strategy = if candidate.is_some() {
                endpoint_strategy
            } else {
                EndpointStrategy::Serial
            };

            if effective_strategy == EndpointStrategy::Serial && !detected_now && saw_speech {
                capture.freeze_capture();
                endpoint_target.seal_observations();
                if cancel_flag.load(Ordering::Acquire) {
                    let _ = capture.stop_capture();
                    return Outcome::Cancelled;
                }
                match poll_signal(&signal_rx) {
                    Some(Signal::Cancel) => {
                        let _ = capture.stop_capture();
                        return Outcome::Cancelled;
                    }
                    Some(Signal::Finalize) => {
                        return finish_vad_finalize(
                            capture,
                            &mut confirming,
                            processed_vad_samples,
                            speech_start_sample,
                            pending_positive_onset,
                            timer,
                            endpoint_target,
                            &signal_rx,
                            cancel_flag,
                            &mut is_protected,
                            &mut capture_focus,
                        );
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
                let target = endpoint_target.wait_or_else(&mut capture_focus);
                return finish_at_vad_endpoint_generic(
                    capture,
                    timer,
                    None,
                    target,
                    Some((processed_vad_samples as usize).min(tap_cap)),
                );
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
                        // Snapshot ONLY the already-evaluated VAD prefix
                        // `[..min(processed_vad_samples, tap_cap)]` so 512- vs
                        // 2048-sample callbacks feed identical capped audio to
                        // speculative ASR, and allow both `Session::cancel` and
                        // `Session::finalize` to interrupt promptly.
                        if effective_strategy == EndpointStrategy::Speculative
                            && saw_speech
                            && (processed_vad_samples as usize) <= tap_cap
                        {
                            let prefix_len =
                                (processed_vad_samples as usize).min(mono_audio.len()).min(tap_cap);
                            timer.mark_asr_start();
                            early_transcript = match asr.recognize_cancellable(
                                &mono_audio[..prefix_len],
                                SAMPLE_RATE,
                                speculative_cancel,
                            ) {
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
                            if cancel_flag.load(Ordering::Acquire) {
                                capture.freeze_capture();
                                endpoint_target.seal_observations();
                                let _ = capture.stop_capture();
                                return Outcome::Cancelled;
                            }
                            match poll_signal(&signal_rx) {
                                Some(Signal::Cancel) => {
                                    capture.freeze_capture();
                                    endpoint_target.seal_observations();
                                    let _ = capture.stop_capture();
                                    return Outcome::Cancelled;
                                }
                                Some(Signal::Finalize) => {
                                    return finish_vad_finalize(
                                        capture,
                                        &mut confirming,
                                        processed_vad_samples,
                                        speech_start_sample,
                                        pending_positive_onset,
                                        timer,
                                        endpoint_target,
                                        &signal_rx,
                                        cancel_flag,
                                        &mut is_protected,
                                        &mut capture_focus,
                                    );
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
                capture.freeze_capture();
                endpoint_target.seal_observations();
                if cancel_flag.load(Ordering::Acquire) {
                    let _ = capture.stop_capture();
                    return Outcome::Cancelled;
                }
                match poll_signal(&signal_rx) {
                    Some(Signal::Cancel) => {
                        let _ = capture.stop_capture();
                        return Outcome::Cancelled;
                    }
                    Some(Signal::Finalize) => {
                        return finish_vad_finalize(
                            capture,
                            &mut confirming,
                            processed_vad_samples,
                            speech_start_sample,
                            pending_positive_onset,
                            timer,
                            endpoint_target,
                            &signal_rx,
                            cancel_flag,
                            &mut is_protected,
                            &mut capture_focus,
                        );
                    }
                    None => {}
                }
                let capped_end = (processed_vad_samples as usize).min(tap_cap);
                let committed_early = if candidate_detected == Some(true)
                    || (processed_vad_samples as usize) > tap_cap
                {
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
                let target = endpoint_target.wait_or_else(&mut capture_focus);
                return finish_at_vad_endpoint_generic(
                    capture,
                    timer,
                    committed_early,
                    target,
                    Some(capped_end),
                );
            }

            if let Some(t) = speech_started_at {
                if t.elapsed() > Duration::from_secs(crate::vad::MAX_SPEECH_S as u64)
                    || (processed_vad_samples as usize) >= tap_cap
                {
                    capture.freeze_capture();
                    endpoint_target.seal_observations();
                    if cancel_flag.load(Ordering::Acquire)
                        || matches!(poll_signal(&signal_rx), Some(Signal::Cancel))
                    {
                        let _ = capture.stop_capture();
                        return Outcome::Cancelled;
                    }
                    let target = endpoint_target.wait_or_else(&mut capture_focus);
                    return finish_at_vad_endpoint_generic(
                        capture,
                        timer,
                        None,
                        target,
                        Some(tap_cap),
                    );
                }
            }
        }
    }
}

fn finish_at_vad_endpoint_generic<C: CaptureStop>(
    capture: C,
    mut timer: PhaseTimer,
    early_transcript: Option<String>,
    focus_target: Option<FocusTarget>,
    max_samples: Option<usize>,
) -> Outcome {
    timer.mark_vad_endpoint();
    match capture.stop_capture() {
        Ok(rec) => {
            let Recording {
                mut samples,
                sample_rate,
            } = rec;
            if let Some(cap) = max_samples {
                samples.truncate(cap);
            }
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
pub(crate) struct WindowSummary {
    pub(crate) words: Vec<Word>,
    pub(crate) windows: usize,
    pub(crate) seams: Vec<SeamOutcome>,
    pub(crate) status: DecoderStatus,
    pub(crate) tail_queue_wait: Duration,
    pub(crate) tail_decode: Duration,
}

pub(crate) struct WindowDecoder {
    job_tx: Option<Sender<WindowJob>>,
    cancel: Arc<AtomicBool>,
    join: JoinHandle<WindowSummary>,
}

impl WindowDecoder {
    pub(crate) fn spawn(asr: Arc<Asr>, cancel: Arc<AtomicBool>) -> Result<Self> {
        let (job_tx, job_rx) = channel::<WindowJob>();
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
                        match asr.recognize_window_cancellable(
                            &job.samples,
                            SAMPLE_RATE,
                            job.start_s,
                            Some(&cancel_worker),
                        ) {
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

    pub(crate) fn submit(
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
    pub(crate) fn cancel_and_finish(self) {
        self.cancel.store(true, Ordering::Release);
        let _ = self.finish();
    }

    /// Close the queue and wait for every submitted window.
    pub(crate) fn finish(mut self) -> WindowSummary {
        self.job_tx = None;
        self.join.join().unwrap_or_else(|_| WindowSummary {
            status: DecoderStatus::Errored("Hold window decoder panicked".to_string()),
            ..WindowSummary::default()
        })
    }
}

/// Silero state and the cut planner for one held recording.
pub(crate) struct HoldWindowing<V = Vad> {
    pub(crate) vad: V,
    pub(crate) planner: WindowPlanner,
    pub(crate) decoder: WindowDecoder,
}

#[allow(clippy::too_many_arguments)]
fn run_manual(
    capture: AudioCapture,
    tap_rx: Receiver<Vec<f32>>,
    signal_rx: Receiver<Signal>,
    mut timer: PhaseTimer,
    session_start: Instant,
    endpoint_target: &EndpointTargetSlot,
    cancel_flag: &AtomicBool,
    mut windowing: Option<HoldWindowing>,
) -> Outcome {
    let mut last_secure_check = Instant::now();
    let mut window_buf: Vec<f32> = Vec::with_capacity(WINDOW_SAMPLES as usize * 4);
    let mut frame: Vec<f32> = Vec::with_capacity(WINDOW_SAMPLES as usize);
    let mut cut_audio: Vec<f32> = Vec::with_capacity(SAMPLE_RATE as usize * 8);
    let mut cut_audio_start: u64 = 0;
    let mut manual_samples_fed: usize = 0;

    loop {
        if cancel_flag.load(Ordering::Acquire) {
            endpoint_target.seal_observations();
            if let Some(windowing) = windowing {
                windowing.decoder.cancel_and_finish();
            }
            return finish(capture, Outcome::Cancelled);
        }
        match poll_signal(&signal_rx) {
            Some(Signal::Cancel) => {
                endpoint_target.seal_observations();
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

        if session_start.elapsed() > MANUAL_MAX_RECORDING
            || manual_samples_fed >= MAX_MANUAL_SAMPLES
        {
            let _ = capture.cutoff_handle().freeze_now();
            endpoint_target.seal_observations();
            timer.mark_vad_endpoint();
            return finish_manual(capture, timer, windowing, endpoint_target);
        }

        if last_secure_check.elapsed() >= SECURE_POLL_INTERVAL {
            last_secure_check = Instant::now();
            if crate::ax_paste::is_protected_input_active() {
                log::warn!("run_manual: protected input became active; cancelling Hold");
                endpoint_target.seal_observations();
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
            if cancel_flag.load(Ordering::Acquire) {
                endpoint_target.seal_observations();
                if let Some(windowing) = windowing {
                    windowing.decoder.cancel_and_finish();
                }
                return finish(capture, Outcome::Cancelled);
            }
            match poll_signal(&signal_rx) {
                Some(Signal::Cancel) => {
                    endpoint_target.seal_observations();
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
            if session_start.elapsed() > MANUAL_MAX_RECORDING
                || manual_samples_fed >= MAX_MANUAL_SAMPLES
            {
                let _ = capture.cutoff_handle().freeze_now();
                endpoint_target.seal_observations();
                timer.mark_vad_endpoint();
                return finish_manual(capture, timer, windowing, endpoint_target);
            }
            let remaining = MAX_MANUAL_SAMPLES.saturating_sub(manual_samples_fed);
            let bounded = &samples[..samples.len().min(remaining)];
            manual_samples_fed = manual_samples_fed.saturating_add(bounded.len());
            let mut vad_failure = None;
            if let Some(state) = &mut windowing {
                window_buf.extend_from_slice(bounded);
                cut_audio.extend_from_slice(bounded);
                while window_buf.len() >= WINDOW_SAMPLES as usize {
                    if cancel_flag.load(Ordering::Acquire) {
                        endpoint_target.seal_observations();
                        if let Some(windowing) = windowing {
                            windowing.decoder.cancel_and_finish();
                        }
                        return finish(capture, Outcome::Cancelled);
                    }
                    frame.clear();
                    frame.extend(window_buf.drain(..WINDOW_SAMPLES as usize));
                    if let Err(error) = state
                        .vad
                        .accept_waveform_cancellable(&frame, Some(cancel_flag))
                    {
                        if cancel_flag.load(Ordering::Acquire) {
                            endpoint_target.seal_observations();
                            if let Some(windowing) = windowing {
                                windowing.decoder.cancel_and_finish();
                            }
                            return finish(capture, Outcome::Cancelled);
                        }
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
            let _ = capture.cutoff_handle().freeze_now();
            endpoint_target.seal_observations();
            timer.mark_vad_endpoint();
            return finish_manual(capture, timer, windowing, endpoint_target);
        }
    }
}

/// Stop capture, enforce the 30-second [`MAX_MANUAL_SAMPLES`] ceiling across
/// explicit Finalize, automatic timeout, queued windows, tail, and fallback,
/// decode whatever tail is left, and merge it onto the windows already decoded
/// during the hold.
fn finish_manual(
    capture: AudioCapture,
    timer: PhaseTimer,
    windowing: Option<HoldWindowing>,
    endpoint_target: &EndpointTargetSlot,
) -> Outcome {
    finish_manual_generic(
        capture,
        timer,
        windowing,
        endpoint_target,
        crate::ax_paste::is_protected_input_active,
        crate::ax_paste::capture_focus_target,
    )
}

pub(crate) fn finish_manual_generic<C, V, P, F>(
    capture: C,
    mut timer: PhaseTimer,
    windowing: Option<HoldWindowing<V>>,
    endpoint_target: &EndpointTargetSlot,
    mut is_protected: P,
    mut capture_focus: F,
) -> Outcome
where
    C: CaptureStop,
    V: VadFeed,
    P: FnMut() -> bool,
    F: FnMut() -> Option<FocusTarget>,
{
    capture.freeze_capture();
    endpoint_target.seal_observations();
    if is_protected() {
        log::warn!("finish_manual: protected input active at release; discarding Hold");
        if let Some(windowing) = windowing {
            windowing.decoder.cancel_and_finish();
        }
        let _ = capture.stop_capture();
        return Outcome::SecureInterrupted;
    }
    let focus_target = endpoint_target.wait_or_else(&mut capture_focus);
    if focus_target
        .as_ref()
        .is_some_and(|t| t.protection == crate::ax_paste::ProtectionStatus::Protected)
    {
        log::warn!("finish_manual: endpoint focus target was protected; discarding Hold");
        if let Some(windowing) = windowing {
            windowing.decoder.cancel_and_finish();
        }
        let _ = capture.stop_capture();
        return Outcome::SecureInterrupted;
    }
    let recording = match capture.stop_capture() {
        Ok(recording) => recording,
        Err(error) => {
            if let Some(windowing) = windowing {
                windowing.decoder.cancel_and_finish();
            }
            return Outcome::Error(error);
        }
    };
    let Recording {
        mut samples,
        sample_rate,
    } = recording;
    samples.truncate(MAX_MANUAL_SAMPLES);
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

fn finish(capture: AudioCapture, outcome: Outcome) -> Outcome {
    let _ = capture.cutoff_handle().freeze_now();
    let _ = capture.stop();
    outcome
}

#[cfg(test)]
pub(crate) enum TestSessionSignal {
    Cancel,
    Finalize,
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
                cancel_flag: Arc::new(AtomicBool::new(false)),
                speculative_cancel: Arc::new(AtomicBool::new(false)),
                join: None,
            },
            test_rx,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::bail;
    use crate::asr::{AsrBackend, AsrBackendMetadata, Decoded};
    use crate::windows::TokenSpan;
    use std::collections::VecDeque;

    struct ScriptedVad {
        frames: VecDeque<Result<(bool, bool)>>,
        cur_det: bool,
        cur_pos: bool,
    }

    impl ScriptedVad {
        fn from_flags(flags: impl IntoIterator<Item = Result<(bool, bool)>>) -> Self {
            Self {
                frames: flags.into_iter().collect(),
                cur_det: false,
                cur_pos: false,
            }
        }
    }

    impl VadFeed for ScriptedVad {
        fn accept_waveform(&mut self, _samples: &[f32]) -> Result<()> {
            let (det, pos) = self.frames.pop_front().unwrap_or(Ok((false, false)))?;
            self.cur_det = det;
            self.cur_pos = pos;
            Ok(())
        }
        fn detected(&self) -> bool {
            self.cur_det
        }
        fn last_frame_positive(&self) -> bool {
            self.cur_pos
        }
    }

    struct MemCapture {
        samples: Vec<f32>,
        frozen: Arc<AtomicBool>,
    }

    impl CaptureStop for MemCapture {
        fn freeze_capture(&self) {
            self.frozen.store(true, Ordering::Release);
        }
        fn stop_capture(self) -> Result<Recording> {
            Ok(Recording {
                samples: self.samples,
                sample_rate: SAMPLE_RATE,
            })
        }
    }

    struct RecordingAsr {
        meta: AsrBackendMetadata,
        calls: Arc<Mutex<Vec<usize>>>,
        fail_first_window: bool,
        on_transcribe: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    }

    impl RecordingAsr {
        fn build(calls: Arc<Mutex<Vec<usize>>>, fail_first_window: bool) -> Arc<Asr> {
            Arc::new(Asr::from_backend(Arc::new(Self {
                meta: AsrBackendMetadata {
                    backend: "test".into(),
                    model: "test".into(),
                    quantization: "none".into(),
                    execution_provider: "cpu".into(),
                },
                calls,
                fail_first_window,
                on_transcribe: None,
            })))
        }

        fn with_hook(
            calls: Arc<Mutex<Vec<usize>>>,
            hook: Arc<dyn Fn(usize) + Send + Sync>,
        ) -> Arc<Asr> {
            Arc::new(Asr::from_backend(Arc::new(Self {
                meta: AsrBackendMetadata {
                    backend: "test".into(),
                    model: "test".into(),
                    quantization: "none".into(),
                    execution_provider: "cpu".into(),
                },
                calls,
                fail_first_window: false,
                on_transcribe: Some(hook),
            })))
        }
    }

    impl AsrBackend for RecordingAsr {
        fn metadata(&self) -> &AsrBackendMetadata {
            &self.meta
        }
        fn transcribe(&self, samples: &[f32], _sample_rate: u32) -> Result<Decoded> {
            self.calls.lock().push(samples.len());
            if let Some(h) = &self.on_transcribe {
                h(samples.len());
            }
            Ok(Decoded {
                text: format!("frames={}", samples.len() / WINDOW_SAMPLES as usize),
                audio_seconds: samples.len() as f32 / SAMPLE_RATE as f32,
                decode_seconds: 0.001,
            })
        }
        fn reports_token_spans(&self) -> bool {
            true
        }
        fn transcribe_with_token_spans(
            &self,
            samples: &[f32],
            _sample_rate: u32,
        ) -> Result<(Decoded, Vec<TokenSpan>)> {
            if self.fail_first_window {
                bail!("bad window 1");
            }
            Ok((
                Decoded {
                    text: "ok".into(),
                    audio_seconds: samples.len() as f32 / SAMPLE_RATE as f32,
                    decode_seconds: 0.001,
                },
                vec![TokenSpan {
                    text: " ok".into(),
                    start_s: 0.0,
                    end_s: 0.1,
                }],
            ))
        }
    }

    #[test]
    fn poll_signal_gives_cancel_precedence_and_preserves_finalize() {
        let (tx, rx) = channel();
        tx.send(Signal::Finalize).unwrap();
        assert_eq!(poll_signal(&rx), Some(Signal::Finalize));

        tx.send(Signal::Finalize).unwrap();
        tx.send(Signal::Cancel).unwrap();
        assert_eq!(poll_signal(&rx), Some(Signal::Cancel));
    }

    #[test]
    fn m12_speculative_and_final_prefixes_match_across_512_and_2048_callback_sizes() {
        // 8 high frames + 3 quiet frames + 1 high frame (12 total frames = 6,144 samples).
        // Confirmation at 90 ms (3 quiet frames = frame 11). Candidate fires at frame 9.
        let run_with_chunk_size = |chunk_size: usize| -> (Vec<usize>, Option<String>, usize) {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let asr = RecordingAsr::build(Arc::clone(&calls), false);
            let total_samples = 12 * WINDOW_SAMPLES as usize;
            let all_audio = vec![0.1_f32; total_samples];
            let (tap_tx, tap_rx) = channel();
            for chunk in all_audio.chunks(chunk_size) {
                tap_tx.send(chunk.to_vec()).unwrap();
            }
            let (_sig_tx, sig_rx) = channel();
            let slot = EndpointTargetSlot::new();
            let frozen = Arc::new(AtomicBool::new(false));
            // Confirming: 6 false, frames 7-8 true, frames 9-10 true (pending silence), frame 11 false!
            let confirming = ScriptedVad::from_flags([
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, false)),
                Ok((true, false)),
                Ok((false, false)),
                Ok((false, true)),
            ]);
            // Candidate: 8 true, 3 false, 1 true.
            let candidate = ScriptedVad::from_flags([
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((false, false)),
                Ok((false, false)),
                Ok((false, false)),
                Ok((true, true)),
            ]);
            let frozen_before_focus = Arc::new(AtomicBool::new(false));
            let frozen_for_cb = Arc::clone(&frozen);
            let seen_for_cb = Arc::clone(&frozen_before_focus);
            let outcome = run_vad_core(
                MemCapture {
                    samples: all_audio,
                    frozen: Arc::clone(&frozen),
                },
                confirming,
                Some(candidate),
                asr,
                EndpointStrategy::Speculative,
                90,
                tap_rx,
                sig_rx,
                &slot,
                &AtomicBool::new(false),
                PhaseTimer::start(PhaseTimerMode::Bench, "t1".into()),
                || false,
                move || {
                    seen_for_cb.store(frozen_for_cb.load(Ordering::Acquire), Ordering::Release);
                    None
                },
            );
            assert!(
                frozen_before_focus.load(Ordering::Acquire),
                "endpoint must freeze capture BEFORE invoking AX focus capture"
            );
            match outcome {
                Outcome::Speech {
                    samples,
                    early_transcript,
                    ..
                } => (calls.lock().clone(), early_transcript, samples.len()),
                _ => panic!("expected Outcome::Speech"),
            }
        };

        let (calls_512, early_512, len_512) = run_with_chunk_size(512);
        let (calls_2048, early_2048, len_2048) = run_with_chunk_size(2048);
        assert_eq!(calls_512, vec![9 * 512]);
        assert_eq!(calls_2048, vec![9 * 512]);
        assert_eq!(early_512, Some("frames=9".to_string()));
        assert_eq!(early_2048, Some("frames=9".to_string()));
        assert_eq!(len_512, 11 * 512);
        assert_eq!(len_2048, 11 * 512);
    }

    #[test]
    fn l8_scripted_watcher_handles_clicks_resumed_speech_candidate_failure_missing_and_stop() {
        // 1. Pre-speech click: candidate toggles on/off before confirming speech -> 0 speculative calls.
        {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let asr = RecordingAsr::build(Arc::clone(&calls), false);
            let (tap_tx, tap_rx) = channel();
            let total = 12 * 512;
            for _ in 0..12 {
                tap_tx.send(vec![0.1_f32; 512]).unwrap();
            }
            let (_sig_tx, sig_rx) = channel();
            let confirming = ScriptedVad::from_flags([
                Ok((false, true)),
                Ok((false, false)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((true, true)),
                Ok((true, false)),
                Ok((true, false)),
                Ok((false, false)),
            ]);
            let candidate = ScriptedVad::from_flags([
                Ok((true, true)),
                Ok((false, false)), // click ended before confirming speech -> MUST NOT call ASR!
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((false, false)), // frame 10: real candidate after confirmed speech
                Ok((false, false)),
                Ok((false, false)),
            ]);
            let outcome = run_vad_core(
                MemCapture {
                    samples: vec![0.1_f32; total],
                    frozen: Arc::new(AtomicBool::new(false)),
                },
                confirming,
                Some(candidate),
                asr,
                EndpointStrategy::Speculative,
                90,
                tap_rx,
                sig_rx,
                &EndpointTargetSlot::new(),
                &AtomicBool::new(false),
                PhaseTimer::start(PhaseTimerMode::Bench, "t2".into()),
                || false,
                || None,
            );
            assert_eq!(*calls.lock(), vec![10 * 512]);
            assert!(matches!(
                outcome,
                Outcome::Speech {
                    early_transcript: Some(ref t),
                    ..
                } if t == "frames=10"
            ));
        }

        // 2. Resumed speech invalidates provisional transcript (calls at 9 & 12, commits 12).
        {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let asr = RecordingAsr::build(Arc::clone(&calls), false);
            let (tap_tx, tap_rx) = channel();
            for _ in 0..14 {
                tap_tx.send(vec![0.1_f32; 512]).unwrap();
            }
            let (_sig_tx, sig_rx) = channel();
            let confirming = ScriptedVad::from_flags([
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, false)),
                Ok((true, true)),  // frame 10: resumed speech!
                Ok((true, true)),  // frame 11: speech
                Ok((true, false)), // frame 12: quiet
                Ok((true, false)), // frame 13: quiet
                Ok((false, false)), // frame 14: confirmed
            ]);
            let candidate = ScriptedVad::from_flags([
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((false, false)), // frame 9: candidate #1
                Ok((true, true)),   // frame 10: resumed!
                Ok((true, true)),
                Ok((false, false)), // frame 12: candidate #2
                Ok((false, false)),
                Ok((false, false)),
            ]);
            let outcome = run_vad_core(
                MemCapture {
                    samples: vec![0.1_f32; 14 * 512],
                    frozen: Arc::new(AtomicBool::new(false)),
                },
                confirming,
                Some(candidate),
                asr,
                EndpointStrategy::Speculative,
                90,
                tap_rx,
                sig_rx,
                &EndpointTargetSlot::new(),
                &AtomicBool::new(false),
                PhaseTimer::start(PhaseTimerMode::Bench, "t3".into()),
                || false,
                || None,
            );
            assert_eq!(*calls.lock(), vec![9 * 512, 12 * 512]);
            assert!(matches!(
                outcome,
                Outcome::Speech {
                    early_transcript: Some(ref t),
                    ..
                } if t == "frames=12"
            ));
        }

        // 3. Candidate VAD error degrades to serial mode and discards provisional transcript.
        {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let asr = RecordingAsr::build(Arc::clone(&calls), false);
            let (tap_tx, tap_rx) = channel();
            for _ in 0..11 {
                tap_tx.send(vec![0.1_f32; 512]).unwrap();
            }
            let (_sig_tx, sig_rx) = channel();
            let confirming = ScriptedVad::from_flags([
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, false)),
                Ok((true, false)),
                Ok((false, false)),
            ]);
            let candidate = ScriptedVad::from_flags([
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((false, false)), // frame 9: produces provisional
                Err(anyhow!("candidate failed at frame 10")),
                Ok((false, false)),
            ]);
            let outcome = run_vad_core(
                MemCapture {
                    samples: vec![0.1_f32; 11 * 512],
                    frozen: Arc::new(AtomicBool::new(false)),
                },
                confirming,
                Some(candidate),
                asr,
                EndpointStrategy::Speculative,
                90,
                tap_rx,
                sig_rx,
                &EndpointTargetSlot::new(),
                &AtomicBool::new(false),
                PhaseTimer::start(PhaseTimerMode::Bench, "t4".into()),
                || false,
                || None,
            );
            assert!(matches!(
                outcome,
                Outcome::Speech {
                    early_transcript: None,
                    ..
                }
            ));
        }

        // 4. Missing candidate VAD makes 0 speculative calls.
        {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let asr = RecordingAsr::build(Arc::clone(&calls), false);
            let (tap_tx, tap_rx) = channel();
            for _ in 0..9 {
                tap_tx.send(vec![0.1_f32; 512]).unwrap();
            }
            let (_sig_tx, sig_rx) = channel();
            let confirming = ScriptedVad::from_flags([
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((true, true)),
                Ok((true, false)),
                Ok((false, false)),
            ]);
            let outcome = run_vad_core(
                MemCapture {
                    samples: vec![0.1_f32; 9 * 512],
                    frozen: Arc::new(AtomicBool::new(false)),
                },
                confirming,
                Option::<ScriptedVad>::None,
                asr,
                EndpointStrategy::Speculative,
                90,
                tap_rx,
                sig_rx,
                &EndpointTargetSlot::new(),
                &AtomicBool::new(false),
                PhaseTimer::start(PhaseTimerMode::Bench, "t5".into()),
                || false,
                || None,
            );
            assert!(calls.lock().is_empty());
            assert!(matches!(
                outcome,
                Outcome::Speech {
                    early_transcript: None,
                    ..
                }
            ));
        }

        // 5. Stop (Finalize) sent during synchronous speculative ASR returns immediately (H1).
        {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let (sig_tx, sig_rx) = channel();
            let sig_tx_hook = sig_tx.clone();
            let asr = RecordingAsr::with_hook(
                Arc::clone(&calls),
                Arc::new(move |_| {
                    let _ = sig_tx_hook.send(Signal::Finalize);
                }),
            );
            let (tap_tx, tap_rx) = channel();
            for _ in 0..9 {
                tap_tx.send(vec![0.1_f32; 512]).unwrap();
            }
            let confirming = ScriptedVad::from_flags([
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((false, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, false)),
            ]);
            let candidate = ScriptedVad::from_flags([
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((true, true)),
                Ok((false, false)),
            ]);
            let outcome = run_vad_core(
                MemCapture {
                    samples: vec![0.1_f32; 9 * 512],
                    frozen: Arc::new(AtomicBool::new(false)),
                },
                confirming,
                Some(candidate),
                asr,
                EndpointStrategy::Speculative,
                90,
                tap_rx,
                sig_rx,
                &EndpointTargetSlot::new(),
                &AtomicBool::new(false),
                PhaseTimer::start(PhaseTimerMode::Bench, "t6".into()),
                || false,
                || None,
            );
            assert!(matches!(
                outcome,
                Outcome::Speech {
                    early_transcript: None,
                    ..
                }
            ));
        }
    }

    #[test]
    fn m11_offline_hold_falls_back_to_single_pass_asr_on_window_error() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let asr = RecordingAsr::build(Arc::clone(&calls), /* fail_first_window = */ true);
        let mut vad = ScriptedVad::from_flags((0..400).map(|_| Ok((true, true))));
        let samples = vec![0.1_f32; 192_000];
        let text =
            decode_hold_windowed_with_vad(&asr, &mut vad, &samples, HoldWindowConfig::default())
                .expect("window error must fall back to full ASR matching live Hold");
        assert_eq!(text, format!("frames={}", 192_000 / WINDOW_SAMPLES as usize));
        assert_eq!(*calls.lock(), vec![192_000]);
    }

    #[test]
    fn offline_hold_matches_live_eligibility_for_disabled_and_spanless_backends() {
        struct SpanlessAsr {
            meta: AsrBackendMetadata,
            calls: Arc<Mutex<Vec<usize>>>,
        }
        impl AsrBackend for SpanlessAsr {
            fn metadata(&self) -> &AsrBackendMetadata {
                &self.meta
            }
            fn transcribe(&self, samples: &[f32], _sample_rate: u32) -> Result<Decoded> {
                self.calls.lock().push(samples.len());
                Ok(Decoded {
                    text: "single-pass".into(),
                    audio_seconds: samples.len() as f32 / SAMPLE_RATE as f32,
                    decode_seconds: 0.001,
                })
            }
        }

        let calls = Arc::new(Mutex::new(Vec::new()));
        let span_asr = RecordingAsr::build(Arc::clone(&calls), false);
        let samples = vec![0.1_f32; 16_000];

        // 1. Disabled config falls back to single-pass ASR (never errors on VAD path).
        let disabled = HoldWindowConfig {
            enabled: false,
            min_seconds: 0.0,
            max_seconds: 0.0,
        };
        let text = decode_hold_windowed(&span_asr, Path::new("/nonexistent/vad"), &samples, disabled)
            .expect("disabled config must fall back to single-pass ASR");
        assert_eq!(text, format!("frames={}", 16_000 / WINDOW_SAMPLES as usize));

        // 2. Enabled invalid config remains an explicit error.
        let invalid = HoldWindowConfig {
            enabled: true,
            min_seconds: 12.0,
            max_seconds: 6.0,
        };
        assert!(decode_hold_windowed(&span_asr, Path::new("/nonexistent/vad"), &samples, invalid).is_err());

        // 3. Backend without token spans falls back cleanly to single-pass ASR.
        let spanless_calls = Arc::new(Mutex::new(Vec::new()));
        let spanless_asr = Asr::from_backend(Arc::new(SpanlessAsr {
            meta: AsrBackendMetadata {
                backend: "test".into(),
                model: "test".into(),
                quantization: "none".into(),
                execution_provider: "cpu".into(),
            },
            calls: Arc::clone(&spanless_calls),
        }));
        let text = decode_hold_windowed(
            &spanless_asr,
            Path::new("/nonexistent/vad"),
            &samples,
            HoldWindowConfig::default(),
        )
        .expect("spanless backend must fall back to single-pass ASR matching live Hold");
        assert_eq!(text, "single-pass");
        assert_eq!(*spanless_calls.lock(), vec![16_000]);
    }

    #[test]
    fn h_tap_serial_and_speculative_never_exceed_onset_plus_30s_cap() {
        // Reproduces Astra Finding H: 4 seconds of leading silence (131 frames = 67,072 samples)
        // followed by speech confirming endpoint at frame 1,069 (547,328 samples).
        // Both serial and speculative paths MUST clamp to 67,072 + 480,000 = 547,072 samples!
        let silence_frames = 131usize; // 67,072 samples (~4.19s)
        let speech_frames = 937usize; // frames 131..1068 detected=true -> frame 1069 (index 1068) ends
        let total_frames = silence_frames + speech_frames + 1; // 1,069 frames = 547,328 samples
        let expected_cap = silence_frames * WINDOW_SAMPLES as usize + MAX_MANUAL_SAMPLES; // 547,072

        for strategy in [EndpointStrategy::Serial, EndpointStrategy::Speculative] {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let asr = RecordingAsr::build(Arc::clone(&calls), false);
            let (tap_tx, tap_rx) = channel();
            let all_audio = vec![0.1_f32; total_frames * WINDOW_SAMPLES as usize];
            for chunk in all_audio.chunks(WINDOW_SAMPLES as usize) {
                tap_tx.send(chunk.to_vec()).unwrap();
            }
            let (_sig_tx, sig_rx) = channel();

            let mut conf_flags = Vec::with_capacity(total_frames);
            for _ in 0..silence_frames {
                conf_flags.push(Ok((false, false)));
            }
            for _ in 0..speech_frames {
                conf_flags.push(Ok((true, true)));
            }
            conf_flags.push(Ok((false, false))); // frame 1,069 endpoint!

            let cand = (strategy == EndpointStrategy::Speculative).then(|| {
                let mut cand_flags = Vec::with_capacity(total_frames);
                for _ in 0..silence_frames {
                    cand_flags.push(Ok((false, false)));
                }
                for _ in 0..(speech_frames - 2) {
                    cand_flags.push(Ok((true, true)));
                }
                cand_flags.push(Ok((false, false)));
                cand_flags.push(Ok((false, false)));
                cand_flags.push(Ok((false, false)));
                ScriptedVad::from_flags(cand_flags)
            });

            let outcome = run_vad_core(
                MemCapture {
                    samples: all_audio,
                    frozen: Arc::new(AtomicBool::new(false)),
                },
                ScriptedVad::from_flags(conf_flags),
                cand,
                asr,
                strategy,
                90,
                tap_rx,
                sig_rx,
                &EndpointTargetSlot::new(),
                &AtomicBool::new(false),
                PhaseTimer::start(PhaseTimerMode::Bench, "h-cap".into()),
                || false,
                || None,
            );
            match outcome {
                Outcome::Speech { samples, .. } => {
                    assert!(
                        samples.len() <= expected_cap,
                        "strategy {strategy:?} returned {} samples exceeding onset+30s cap {}",
                        samples.len(),
                        expected_cap
                    );
                    assert_eq!(samples.len(), expected_cap);
                }
                _ => panic!("expected Outcome::Speech for {strategy:?}"),
            }
        }
    }

    #[test]
    fn h_queued_finalize_before_vad_scans_onset_and_preserves_30s_speech_after_4s_silence() {
        // Reproduces Astra Finding H: 4 s leading silence (125 frames = 64,000 samples)
        // + 29.984 s speech (937 frames) = 543,744 samples. Signal::Finalize arrives BEFORE
        // VAD processes any frame -> onset scan finds sample 64,000 so all 543,744 samples survive!
        let silence_frames = 125usize; // 64,000 samples = 4.000s
        let total_samples = 543_744usize;
        let all_audio = vec![0.1_f32; total_samples];
        let (_tap_tx, tap_rx) = channel();
        let (sig_tx, sig_rx) = channel();
        sig_tx.send(Signal::Finalize).unwrap();

        let mut conf_flags = Vec::new();
        for _ in 0..silence_frames {
            conf_flags.push(Ok((false, false)));
        }
        conf_flags.push(Ok((true, true))); // speech starts right after 4s silence!

        let calls = Arc::new(Mutex::new(Vec::new()));
        let asr = RecordingAsr::build(calls, false);
        let outcome = run_vad_core(
            MemCapture {
                samples: all_audio,
                frozen: Arc::new(AtomicBool::new(false)),
            },
            ScriptedVad::from_flags(conf_flags),
            Option::<ScriptedVad>::None,
            asr,
            EndpointStrategy::Speculative,
            90,
            tap_rx,
            sig_rx,
            &EndpointTargetSlot::new(),
            &AtomicBool::new(false),
            PhaseTimer::start(PhaseTimerMode::Bench, "h-early-fin".into()),
            || false,
            || None,
        );
        match outcome {
            Outcome::Speech { samples, .. } => {
                assert_eq!(
                    samples.len(),
                    total_samples,
                    "early Finalize must scan onset and retain all 543,744 samples (not truncate to 480,000)"
                );
            }
            _ => panic!("expected Outcome::Speech"),
        }
    }

    #[test]
    fn q_and_t_session_cancel_and_finalize_interrupt_blocked_asr_via_live_session() {
        struct BlockingCancellableAsr {
            meta: AsrBackendMetadata,
            entered_tx: Mutex<Option<Sender<()>>>,
            saw_cancel: Arc<AtomicBool>,
        }
        impl AsrBackend for BlockingCancellableAsr {
            fn metadata(&self) -> &AsrBackendMetadata {
                &self.meta
            }
            fn transcribe(&self, _samples: &[f32], _sr: u32) -> Result<Decoded> {
                bail!("non-cancellable path should not be called")
            }
            fn transcribe_cancellable(
                &self,
                _samples: &[f32],
                _sr: u32,
                cancel: Option<&AtomicBool>,
            ) -> Result<Decoded> {
                if let Some(tx) = self.entered_tx.lock().take() {
                    let _ = tx.send(());
                }
                let flag = cancel.expect("cancellable flag required");
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    if flag.load(Ordering::Acquire) {
                        self.saw_cancel.store(true, Ordering::Release);
                        bail!("cancelled");
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                bail!("timed out waiting for cancellation")
            }
            fn reports_token_spans(&self) -> bool {
                true
            }
            fn transcribe_with_token_spans_cancellable(
                &self,
                samples: &[f32],
                sr: u32,
                cancel: Option<&AtomicBool>,
            ) -> Result<(Decoded, Vec<TokenSpan>)> {
                self.transcribe_cancellable(samples, sr, cancel)
                    .map(|d| (d, vec![]))
            }
        }

        let make_meta = || AsrBackendMetadata {
            backend: "blocking-test".into(),
            model: "test".into(),
            quantization: "none".into(),
            execution_provider: "cpu".into(),
        };

        // 1. Session::cancel() MUST set cancel_flag to interrupt a blocked Hold WindowDecoder
        //    (kills Surviving Mutation 1 removing `self.cancel_flag.store(true)` in Session::cancel).
        {
            let (entered_tx, entered_rx) = channel();
            let saw_cancel = Arc::new(AtomicBool::new(false));
            let asr = Arc::new(Asr::from_backend(Arc::new(BlockingCancellableAsr {
                meta: make_meta(),
                entered_tx: Mutex::new(Some(entered_tx)),
                saw_cancel: Arc::clone(&saw_cancel),
            })));
            let cancel_flag = Arc::new(AtomicBool::new(false));
            let speculative_cancel = Arc::new(AtomicBool::new(false));
            let (sig_tx, _sig_rx) = channel();
            let decoder = WindowDecoder::spawn(asr, Arc::clone(&cancel_flag)).unwrap();
            decoder.submit(vec![0.1; 512], 0.0, None, false);
            entered_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("window decoder must enter transcribe_with_token_spans_cancellable");

            let session = Session {
                signal_tx: sig_tx,
                cutoff: None,
                endpoint_target: None,
                cancel_flag,
                speculative_cancel,
                join: None,
            };
            let started = Instant::now();
            session.cancel();
            let summary = decoder.finish();
            assert!(
                started.elapsed() < Duration::from_millis(500),
                "Session::cancel() must interrupt blocked WindowDecoder promptly, took {:?}",
                started.elapsed()
            );
            assert!(
                saw_cancel.load(Ordering::Acquire),
                "Session::cancel() must publish cancel_flag=true to in-flight decode"
            );
            assert!(matches!(
                summary.status,
                DecoderStatus::Errored(_) | DecoderStatus::Cancelled
            ));
        }

        // 2. Session::finalize() MUST interrupt blocked speculative ASR via speculative_cancel
        //    WITHOUT setting cancel_flag, committing Outcome::Speech promptly (Finding Q).
        {
            let (entered_tx, entered_rx) = channel();
            let saw_cancel = Arc::new(AtomicBool::new(false));
            let asr = Arc::new(Asr::from_backend(Arc::new(BlockingCancellableAsr {
                meta: make_meta(),
                entered_tx: Mutex::new(Some(entered_tx)),
                saw_cancel: Arc::clone(&saw_cancel),
            })));
            let cancel_flag = Arc::new(AtomicBool::new(false));
            let speculative_cancel = Arc::new(AtomicBool::new(false));
            let (sig_tx, sig_rx) = channel();
            let (tap_tx, tap_rx) = channel();
            for _ in 0..3 {
                tap_tx.send(vec![0.1; 512]).unwrap();
            }
            let spec_for_thread = Arc::clone(&speculative_cancel);
            let (out_tx, out_rx) = channel();
            let join = std::thread::spawn(move || {
                let confirming = ScriptedVad::from_flags([
                    Ok((true, true)),
                    Ok((true, false)),
                    Ok((true, false)),
                ]);
                let candidate = ScriptedVad::from_flags([
                    Ok((true, true)),
                    Ok((false, false)),
                    Ok((false, false)),
                ]);
                let out = run_vad_core(
                    MemCapture {
                        samples: vec![0.1; 3 * 512],
                        frozen: Arc::new(AtomicBool::new(false)),
                    },
                    confirming,
                    Some(candidate),
                    asr,
                    EndpointStrategy::Speculative,
                    90,
                    tap_rx,
                    sig_rx,
                    &EndpointTargetSlot::new(),
                    &spec_for_thread,
                    PhaseTimer::start(PhaseTimerMode::Bench, "q-fin".into()),
                    || false,
                    || None,
                );
                let _ = out_tx.send(out);
            });
            entered_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("speculative ASR must start before finalize");
            let session = Session {
                signal_tx: sig_tx,
                cutoff: None,
                endpoint_target: None,
                cancel_flag: Arc::clone(&cancel_flag),
                speculative_cancel: Arc::clone(&speculative_cancel),
                join: Some(join),
            };
            let started = Instant::now();
            session.finalize();
            let out = out_rx
                .recv_timeout(Duration::from_millis(500))
                .expect("Session::finalize() must interrupt blocked speculative ASR promptly");
            assert!(started.elapsed() < Duration::from_millis(500));
            assert!(saw_cancel.load(Ordering::Acquire));
            assert!(
                !cancel_flag.load(Ordering::Acquire),
                "Session::finalize() must NOT set Hold's cancel_flag"
            );
            assert!(matches!(
                out,
                Outcome::Speech {
                    early_transcript: None,
                    ..
                }
            ));
        }
    }

    #[test]
    fn t_positive_frame_alone_invalidates_speculative_transcript_when_candidate_stays_false() {
        // Kills Surviving Mutation 2 (disabling positive-frame invalidation in run_vad_core):
        // Frame 1: confirming=(true,true), candidate=(true,true) -> speech confirmed.
        // Frame 2: confirming=(true,false), candidate=(false,false) -> speculative ASR produces early_transcript.
        // Frame 3: confirming=(true,true), candidate=(false,false) -> ONLY last_frame_positive is true!
        //          candidate.detected() stays false (no SpeechResumed, no candidate_detected==true).
        // Frame 4: confirming=(false,false), candidate=(false,false) -> commit!
        // Positive-frame invalidation is the SOLE path clearing early_transcript here.
        let calls = Arc::new(Mutex::new(Vec::new()));
        let asr = RecordingAsr::build(Arc::clone(&calls), false);
        let (tap_tx, tap_rx) = channel();
        for _ in 0..4 {
            tap_tx.send(vec![0.1; 512]).unwrap();
        }
        let (_sig_tx, sig_rx) = channel();
        let confirming = ScriptedVad::from_flags([
            Ok((true, true)),
            Ok((true, false)),
            Ok((true, true)),
            Ok((false, false)),
        ]);
        let candidate = ScriptedVad::from_flags([
            Ok((true, true)),
            Ok((false, false)),
            Ok((false, false)),
            Ok((false, false)),
        ]);
        let out = run_vad_core(
            MemCapture {
                samples: vec![0.1; 4 * 512],
                frozen: Arc::new(AtomicBool::new(false)),
            },
            confirming,
            Some(candidate),
            asr,
            EndpointStrategy::Speculative,
            90,
            tap_rx,
            sig_rx,
            &EndpointTargetSlot::new(),
            &AtomicBool::new(false),
            PhaseTimer::start(PhaseTimerMode::Bench, "t-pos-only".into()),
            || false,
            || None,
        );
        assert_eq!(*calls.lock(), vec![2 * 512]);
        match out {
            Outcome::Speech {
                early_transcript, ..
            } => {
                assert_eq!(
                    early_transcript, None,
                    "single positive confirming frame with candidate.detected()==false MUST invalidate early_transcript"
                );
            }
            _ => panic!("expected Outcome::Speech"),
        }
    }

    #[test]
    fn f_generation_bound_slot_fails_closed_on_unstarted_without_pre_release_snapshot() {
        let slot = EndpointTargetSlot::for_session(42);
        let simulated_ordinary = FocusTarget {
            pid: 100,
            bundle_id: Some("com.apple.Notes".into()),
            ax_element: None,
            ax_owner_pid: Some(100),
            selection: Some(crate::ax_paste::SelectionRange {
                location: 5,
                length: 0,
            }),
            protection: ProtectionStatus::VerifiedOrdinary,
        };
        let resolved = slot
            .wait_or_else(|| Some(simulated_ordinary))
            .expect("returns target");
        assert_eq!(
            resolved.protection,
            ProtectionStatus::Unknown,
            "generation-bound automatic endpoint without pre-release field+selection snapshot MUST fail closed as Unknown"
        );
        assert!(resolved.ax_element.is_none());
        assert!(resolved.selection.is_none());

        // Protected status is still preserved so protected captures are discarded!
        let slot2 = EndpointTargetSlot::for_session(43);
        let simulated_protected = FocusTarget {
            pid: 100,
            bundle_id: Some("com.apple.Notes".into()),
            ax_element: None,
            ax_owner_pid: None,
            selection: None,
            protection: ProtectionStatus::Protected,
        };
        let resolved2 = slot2
            .wait_or_else(|| Some(simulated_protected))
            .expect("returns protected target");
        assert_eq!(resolved2.protection, ProtectionStatus::Protected);
    }

    #[test]
    fn f_g_post_freeze_monitor_observations_cannot_overwrite_pre_freeze_field_or_unknown() {
        use crate::ax_paste::{AxElementHandle, SelectionRange};

        let elem_a = AxElementHandle::from_test_tag("field-A");
        let elem_b = AxElementHandle::from_test_tag("field-B");
        let sel_a = SelectionRange {
            location: 10,
            length: 0,
        };
        let sel_b = SelectionRange {
            location: 90,
            length: 0,
        };

        // Case 1 (kills `slot_selection` mutation & verifies F):
        // Record field A BEFORE freeze; matching field A succeeds as VerifiedOrdinary;
        // post-freeze attempt to overwrite with field B is rejected so live field B fails closed!
        let cutoff1 = CaptureCutoffHandle::new();
        let slot1 = EndpointTargetSlot::for_session_with_cutoff(10, cutoff1.clone());
        slot1.record_observed_field(
            10,
            ObservedFieldSnapshot {
                owner_pid: 100,
                element: elem_a.clone(),
                selection: sel_a,
            },
        );
        let _ = cutoff1.freeze_now();
        // Late monitor poll AFTER freeze tries to replace A with B -> MUST be ignored!
        slot1.record_observed_field(
            10,
            ObservedFieldSnapshot {
                owner_pid: 100,
                element: elem_b.clone(),
                selection: sel_b,
            },
        );
        let resolved_b = slot1
            .wait_or_else(|| {
                Some(FocusTarget {
                    pid: 100,
                    bundle_id: Some("com.apple.Notes".into()),
                    ax_element: Some(elem_b.clone()),
                    ax_owner_pid: Some(100),
                    selection: Some(sel_b),
                    protection: ProtectionStatus::VerifiedOrdinary,
                })
            })
            .expect("target");
        assert_eq!(
            resolved_b.protection,
            ProtectionStatus::Unknown,
            "post-freeze monitor write of field B must not authorize delivery to field B"
        );

        // Matching field A recorded pre-freeze MUST succeed as VerifiedOrdinary (kills `slot_selection`!).
        let cutoff_ok = CaptureCutoffHandle::new();
        let slot_ok = EndpointTargetSlot::for_session_with_cutoff(11, cutoff_ok.clone());
        slot_ok.record_observed_field(
            11,
            ObservedFieldSnapshot {
                owner_pid: 100,
                element: elem_a.clone(),
                selection: sel_a,
            },
        );
        let _ = cutoff_ok.freeze_now();
        let resolved_a = slot_ok
            .wait_or_else(|| {
                Some(FocusTarget {
                    pid: 100,
                    bundle_id: Some("com.apple.Notes".into()),
                    ax_element: Some(elem_a.clone()),
                    ax_owner_pid: Some(100),
                    selection: Some(sel_a),
                    protection: ProtectionStatus::VerifiedOrdinary,
                })
            })
            .expect("target");
        assert_eq!(resolved_a.protection, ProtectionStatus::VerifiedOrdinary);

        // Case 2 (Finding G): Unknown throughout capture -> freeze -> late ordinary
        // observation MUST NOT replace Unknown!
        let cutoff_unk = CaptureCutoffHandle::new();
        let slot_unk = EndpointTargetSlot::for_session_with_cutoff(12, cutoff_unk.clone());
        let _ = cutoff_unk.freeze_now();
        slot_unk.record_observed_field(
            12,
            ObservedFieldSnapshot {
                owner_pid: 100,
                element: elem_b.clone(),
                selection: sel_b,
            },
        );
        let resolved_unk = slot_unk
            .wait_or_else(|| {
                Some(FocusTarget {
                    pid: 100,
                    bundle_id: Some("com.apple.Notes".into()),
                    ax_element: Some(elem_b),
                    ax_owner_pid: Some(100),
                    selection: Some(sel_b),
                    protection: ProtectionStatus::VerifiedOrdinary,
                })
            })
            .expect("target");
        assert_eq!(resolved_unk.protection, ProtectionStatus::Unknown);
    }

    #[test]
    fn h_confirming_7_frame_onset_publishes_exact_30s_sample_cap_and_kills_samplecap_mutation() {
        struct CapRecordingCapture {
            samples: Vec<f32>,
            published_caps: Arc<Mutex<Vec<usize>>>,
        }
        impl CaptureStop for CapRecordingCapture {
            fn freeze_capture(&self) {}
            fn set_max_samples(&self, max_samples: usize) {
                self.published_caps.lock().push(max_samples);
            }
            fn stop_capture(self) -> Result<Recording> {
                Ok(Recording {
                    samples: self.samples,
                    sample_rate: SAMPLE_RATE,
                })
            }
        }
        // Emulates production `Vad::load_confirming` (7 positive frames confirm speech,
        // with true speech onset at frame 0 of the 7-frame streak, not frame 6).
        struct SevenFrameConfirmVad {
            positive_streak: usize,
            frame: usize,
            confirmed_at: Option<u64>,
            last_pos: bool,
            probs: Vec<f32>,
        }
        impl VadFeed for SevenFrameConfirmVad {
            fn accept_waveform(&mut self, _samples: &[f32]) -> Result<()> {
                let p = self.probs.get(self.frame).copied().unwrap_or(0.0);
                self.last_pos = p > 0.5;
                if self.last_pos {
                    self.positive_streak += 1;
                    if self.positive_streak == 7 && self.confirmed_at.is_none() {
                        let onset_frame = self.frame + 1 - 7;
                        self.confirmed_at = Some((onset_frame * WINDOW_SAMPLES as usize) as u64);
                    }
                } else {
                    self.positive_streak = 0;
                }
                self.frame += 1;
                Ok(())
            }
            fn detected(&self) -> bool {
                self.confirmed_at.is_some() && self.positive_streak > 0
            }
            fn last_frame_positive(&self) -> bool {
                self.last_pos
            }
            fn speech_onset_sample(&self) -> Option<u64> {
                self.confirmed_at
            }
        }

        // Case 1: speech starts at sample 0 -> cap MUST be exact 480_000 (not 483_072)!
        let (tap_tx, tap_rx) = channel();
        let (_sig_tx, sig_rx) = channel();
        // 7 positive + 1 silent -> triggers serial endpoint after publishing cap.
        let mut probs = vec![0.9; 7];
        probs.push(0.0);
        for _ in 0..probs.len() {
            tap_tx.send(vec![0.1; WINDOW_SAMPLES as usize]).unwrap();
        }
        let published = Arc::new(Mutex::new(Vec::new()));
        let asr = RecordingAsr::build(Arc::new(Mutex::new(Vec::new())), false);
        let out = run_vad_core(
            CapRecordingCapture {
                samples: vec![0.1; MAX_MANUAL_SAMPLES + 10_000],
                published_caps: Arc::clone(&published),
            },
            SevenFrameConfirmVad {
                positive_streak: 0,
                frame: 0,
                confirmed_at: None,
                last_pos: false,
                probs,
            },
            Option::<ScriptedVad>::None,
            asr,
            EndpointStrategy::Serial,
            90,
            tap_rx,
            sig_rx,
            &EndpointTargetSlot::new(),
            &AtomicBool::new(false),
            PhaseTimer::start(PhaseTimerMode::Bench, "t-h-cap".into()),
            || false,
            || None,
        );
        assert!(matches!(out, Outcome::Speech { .. }));
        assert_eq!(
            *published.lock(),
            vec![MAX_MANUAL_SAMPLES],
            "Tap must publish exact onset+30s sample cap (480_000, not 483_072 or omitted)"
        );
    }

    #[test]
    fn q_cancel_interrupts_speculative_asr_and_finalize_onset_scan_immediately() {
        // Part 1 (kills `cancel_spec` mutation at Session::cancel):
        // Session::cancel() MUST set speculative_cancel = true so blocked speculative ASR aborts.
        let (sig_tx, _sig_rx) = channel();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let spec_cancel = Arc::new(AtomicBool::new(false));
        let session = Session {
            signal_tx: sig_tx,
            cutoff: None,
            endpoint_target: None,
            cancel_flag: Arc::clone(&cancel_flag),
            speculative_cancel: Arc::clone(&spec_cancel),
            join: None,
        };
        session.cancel();
        assert!(cancel_flag.load(Ordering::Acquire));
        assert!(
            spec_cancel.load(Ordering::Acquire),
            "Session::cancel() MUST publish speculative_cancel so in-flight speculative ASR aborts"
        );

        // Part 2 (Finding Q): cancellation during the 1st frame of finish_vad_finalize's
        // onset scan must abort immediately without running the remaining frames.
        struct CancellingOnsetVad {
            calls: Arc<Mutex<usize>>,
            cancel: Arc<AtomicBool>,
        }
        impl VadFeed for CancellingOnsetVad {
            fn accept_waveform(&mut self, _samples: &[f32]) -> Result<()> {
                let mut n = self.calls.lock();
                *n += 1;
                // Cancel arrives during the very first onset-scan frame!
                self.cancel.store(true, Ordering::Release);
                Ok(())
            }
            fn detected(&self) -> bool {
                false
            }
            fn last_frame_positive(&self) -> bool {
                false
            }
        }
        struct StaticCapture(Vec<f32>);
        impl CaptureStop for StaticCapture {
            fn freeze_capture(&self) {}
            fn stop_capture(self) -> Result<Recording> {
                Ok(Recording {
                    samples: self.0,
                    sample_rate: SAMPLE_RATE,
                })
            }
        }

        let calls = Arc::new(Mutex::new(0usize));
        let scan_cancel = Arc::new(AtomicBool::new(false));
        let (_stx, srx) = channel();
        let mut vad = CancellingOnsetVad {
            calls: Arc::clone(&calls),
            cancel: Arc::clone(&scan_cancel),
        };
        let out = finish_vad_finalize(
            StaticCapture(vec![0.0; MAX_MANUAL_SAMPLES + 512 * 100]),
            &mut vad,
            0,
            None,
            None,
            PhaseTimer::start(PhaseTimerMode::Bench, "t-q-onset".into()),
            &EndpointTargetSlot::new(),
            &srx,
            &scan_cancel,
            &mut || false,
            &mut || None,
        );
        assert!(matches!(out, Outcome::Cancelled));
        assert_eq!(
            *calls.lock(),
            1,
            "cancel during frame 1 of onset scan must stop immediately rather than scanning all frames"
        );
    }

    #[test]
    fn t_finish_manual_discards_errored_and_disputed_hold_windows_and_keeps_active() {
        use crate::windows::{CutReason, HoldWindowConfig};

        struct DummyVad;
        impl VadFeed for DummyVad {
            fn accept_waveform(&mut self, _samples: &[f32]) -> Result<()> {
                Ok(())
            }
            fn detected(&self) -> bool {
                false
            }
            fn last_frame_positive(&self) -> bool {
                false
            }
        }
        struct StaticHoldCapture(Vec<f32>);
        impl CaptureStop for StaticHoldCapture {
            fn freeze_capture(&self) {}
            fn stop_capture(self) -> Result<Recording> {
                Ok(Recording {
                    samples: self.0,
                    sample_rate: SAMPLE_RATE,
                })
            }
        }

        let cfg = HoldWindowConfig {
            enabled: true,
            min_seconds: 6.0,
            max_seconds: 6.0,
        };
        let total_samples = 8 * SAMPLE_RATE as usize;

        struct ScriptedHoldBackend {
            meta: AsrBackendMetadata,
            replies: Mutex<VecDeque<Result<Vec<TokenSpan>>>>,
        }
        impl ScriptedHoldBackend {
            fn build(replies: Vec<Result<Vec<TokenSpan>>>) -> Arc<Asr> {
                Arc::new(Asr::from_backend(Arc::new(Self {
                    meta: AsrBackendMetadata {
                        backend: "test".into(),
                        model: "test".into(),
                        quantization: "none".into(),
                        execution_provider: "cpu".into(),
                    },
                    replies: Mutex::new(VecDeque::from(replies)),
                })))
            }
        }
        impl AsrBackend for ScriptedHoldBackend {
            fn metadata(&self) -> &AsrBackendMetadata {
                &self.meta
            }
            fn transcribe(&self, _samples: &[f32], _sr: u32) -> Result<Decoded> {
                Ok(Decoded {
                    text: "full".into(),
                    audio_seconds: 1.0,
                    decode_seconds: 0.01,
                })
            }
            fn reports_token_spans(&self) -> bool {
                true
            }
            fn transcribe_with_token_spans(
                &self,
                _samples: &[f32],
                _sr: u32,
            ) -> Result<(Decoded, Vec<TokenSpan>)> {
                let spans = self
                    .replies
                    .lock()
                    .pop_front()
                    .unwrap_or_else(|| Ok(Vec::new()))?;
                Ok((
                    Decoded {
                        text: String::new(),
                        audio_seconds: 1.0,
                        decode_seconds: 0.01,
                    },
                    spans,
                ))
            }
        }

        // 1. Kills `windowerror` mutation: DecoderStatus::Errored MUST return early_transcript = None!
        let asr_err = ScriptedHoldBackend::build(vec![
            Ok(vec![
                TokenSpan {
                    text: " do".into(),
                    start_s: 1.0,
                    end_s: 1.2,
                },
                TokenSpan {
                    text: " not".into(),
                    start_s: 1.3,
                    end_s: 1.5,
                },
            ]),
            Err(anyhow!("tail window decode error")),
        ]);
        let dec_err = WindowDecoder::spawn(asr_err, Arc::new(AtomicBool::new(false))).unwrap();
        dec_err.submit(
            vec![0.1; 6 * SAMPLE_RATE as usize],
            0.0,
            Some(SeamCut {
                reason: CutReason::Forced,
                left_end_s: 6.0,
            }),
            false,
        );
        let frames_for_cut = (6 * SAMPLE_RATE as usize).div_ceil(WINDOW_SAMPLES as usize);
        let mut planner_err = WindowPlanner::new(cfg, u64::from(WINDOW_SAMPLES));
        for _ in 0..frames_for_cut {
            let _ = planner_err.observe_frame(true);
        }
        let out_err = finish_manual_generic(
            StaticHoldCapture(vec![0.1; total_samples]),
            PhaseTimer::start(PhaseTimerMode::Bench, "t-hold-err".into()),
            Some(HoldWindowing {
                vad: DummyVad,
                planner: planner_err,
                decoder: dec_err,
            }),
            &EndpointTargetSlot::new(),
            || false,
            || None,
        );
        match out_err {
            Outcome::Speech {
                early_transcript, ..
            } => assert_eq!(
                early_transcript, None,
                "Errored Hold window decoder MUST force full redecode (early_transcript == None)"
            ),
            _ => panic!("expected Outcome::Speech"),
        }

        // 2. Kills `dispute` mutation: DecoderStatus::AbandonedOnSeam MUST return early_transcript = None!
        let asr_disp = ScriptedHoldBackend::build(vec![
            Ok(vec![
                TokenSpan {
                    text: " do".into(),
                    start_s: 5.1,
                    end_s: 5.2,
                },
                TokenSpan {
                    text: " not".into(),
                    start_s: 5.3,
                    end_s: 5.4,
                },
                TokenSpan {
                    text: " go".into(),
                    start_s: 5.5,
                    end_s: 5.6,
                },
            ]),
            // Disputed seam: right starts at 4.5s (overlap [4.5, 6.0]) and omits `not`!
            Ok(vec![
                TokenSpan {
                    text: " do".into(),
                    start_s: 0.6,
                    end_s: 0.7,
                },
                TokenSpan {
                    text: " go".into(),
                    start_s: 1.0,
                    end_s: 1.1,
                },
                TokenSpan {
                    text: " now".into(),
                    start_s: 1.7,
                    end_s: 1.8,
                },
            ]),
        ]);
        let dec_disp = WindowDecoder::spawn(asr_disp, Arc::new(AtomicBool::new(false))).unwrap();
        dec_disp.submit(
            vec![0.1; 6 * SAMPLE_RATE as usize],
            0.0,
            Some(SeamCut {
                reason: CutReason::Forced,
                left_end_s: 6.0,
            }),
            false,
        );
        let mut planner_disp = WindowPlanner::new(cfg, u64::from(WINDOW_SAMPLES));
        for _ in 0..frames_for_cut {
            let _ = planner_disp.observe_frame(true);
        }
        let out_disp = finish_manual_generic(
            StaticHoldCapture(vec![0.1; total_samples]),
            PhaseTimer::start(PhaseTimerMode::Bench, "t-hold-disp".into()),
            Some(HoldWindowing {
                vad: DummyVad,
                planner: planner_disp,
                decoder: dec_disp,
            }),
            &EndpointTargetSlot::new(),
            || false,
            || None,
        );
        match out_disp {
            Outcome::Speech {
                early_transcript, ..
            } => assert_eq!(
                early_transcript, None,
                "Disputed Hold seam MUST force full redecode (early_transcript == None)"
            ),
            _ => panic!("expected Outcome::Speech"),
        }

        // 3. Control: clean agreement returns Some("do not go now")!
        let asr_ok = ScriptedHoldBackend::build(vec![
            Ok(vec![
                TokenSpan {
                    text: " do".into(),
                    start_s: 5.1,
                    end_s: 5.2,
                },
                TokenSpan {
                    text: " not".into(),
                    start_s: 5.3,
                    end_s: 5.4,
                },
                TokenSpan {
                    text: " go".into(),
                    start_s: 5.5,
                    end_s: 5.6,
                },
            ]),
            Ok(vec![
                TokenSpan {
                    text: " do".into(),
                    start_s: 0.6,
                    end_s: 0.7,
                },
                TokenSpan {
                    text: " not".into(),
                    start_s: 0.8,
                    end_s: 0.9,
                },
                TokenSpan {
                    text: " go".into(),
                    start_s: 1.0,
                    end_s: 1.1,
                },
                TokenSpan {
                    text: " now".into(),
                    start_s: 1.7,
                    end_s: 1.8,
                },
            ]),
        ]);
        let dec_ok = WindowDecoder::spawn(asr_ok, Arc::new(AtomicBool::new(false))).unwrap();
        dec_ok.submit(
            vec![0.1; 6 * SAMPLE_RATE as usize],
            0.0,
            Some(SeamCut {
                reason: CutReason::Forced,
                left_end_s: 6.0,
            }),
            false,
        );
        let mut planner_ok = WindowPlanner::new(cfg, u64::from(WINDOW_SAMPLES));
        for _ in 0..frames_for_cut {
            let _ = planner_ok.observe_frame(true);
        }
        assert!(planner_ok.open_window_start() > 0, "forced cut must advance open_window_start");
        let out_ok = finish_manual_generic(
            StaticHoldCapture(vec![0.1; total_samples]),
            PhaseTimer::start(PhaseTimerMode::Bench, "t-hold-ok".into()),
            Some(HoldWindowing {
                vad: DummyVad,
                planner: planner_ok,
                decoder: dec_ok,
            }),
            &EndpointTargetSlot::new(),
            || false,
            || None,
        );
        match out_ok {
            Outcome::Speech {
                early_transcript, ..
            } => assert_eq!(early_transcript.as_deref(), Some("do not go now")),
            _ => panic!("expected Outcome::Speech"),
        }
    }
}
