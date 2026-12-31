//! Top-level coordinator. Owns the recogniser, the active dictation session,
//! the settings store, and the menubar/hotkey wiring. Talks to AppKit only
//! through `crate::menubar` and `crate::settings_ui`; everything else is
//! plain Rust.
//!
//! There is exactly one `App` per process. It lives behind an `Arc` inside
//! the `AppHandle` global so the AppKit menu-action selectors (which can't
//! carry Rust state through the Objective-C runtime) can reach back into it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::sync::OnceLock;

use parking_lot::Mutex;

use crate::asr::Asr;
use crate::asr_tuning::{TuningProfile, WindowPlan};
use crate::ax_paste::{DeliveryError, FocusTarget};
use crate::coreml_worker::{load_coreml_worker, CoreMlWorkerConfig};
use crate::dictation_fsm::{
    DictationFsm, HoldPressOutcome, InstallOutcome, SessionFinishVerdict, TapPressOutcome,
};
use crate::hotkey::HotkeyHandle;
use crate::hud;
use crate::menubar;
use crate::model_fetch::{self, Progress};
use crate::performance::PhaseTimer;
use crate::settings::{Settings, SettingsStore, TriggerMode};
use crate::streamer::{self, Mode as StreamerMode, Outcome, OutcomeRx};
use crate::{paste, rewrite, warmup};

pub use crate::dictation_fsm::DictationState;

pub struct App {
    /// State machine that owns the (state, session, pending_terminate)
    /// triple atomically. See `crate::dictation_fsm` for the lock-
    /// protocol rationale.
    pub fsm: DictationFsm,
    pub settings: SettingsStore,
    /// Set once the model is downloaded and the recogniser is warm.
    pub asr: Mutex<Option<Arc<Asr>>>,
    /// Lives for the program's lifetime; held here so the Settings UI can
    /// rebind it after the user records a new hotkey combo.
    pub hotkey: Mutex<Option<HotkeyHandle>>,
    /// What the **currently loaded** recogniser was actually built
    /// against. `None` until the first successful build.
    ///
    /// Recording what was loaded (rather than what settings said at
    /// Save time) is what makes staleness detection self-correcting: a
    /// failed or superseded build simply doesn't update this, so the
    /// next check still sees a mismatch and retries.
    loaded_inputs: Mutex<Option<BuildInputs>>,
    /// The last `(BuildInputs, save_generation)` whose reload failed. Tracking
    /// the Save generation ensures an explicit Save arriving during a failing
    /// reload still retries once even when the older failure completes later.
    failed_reload_inputs: Mutex<Option<(BuildInputs, u64)>>,
    /// Monotonic counter incremented on every explicit `apply_settings` call.
    save_generation: AtomicU64,
    /// Snapshot of custom vocabulary terms loaded by the currently active
    /// recogniser so OpenCode rewrites stay consistent with ASR biasing even
    /// if `vocabulary.txt` temporarily becomes unreadable on disk.
    loaded_vocabulary: Mutex<Vec<String>>,
    /// Unsent transcript retained in volatile memory when both synthetic
    /// insertion AND clipboard rescue fail, exposed via "Retry Copy Last
    /// Transcript" / "Discard Unsent Transcript" in the menu bar until copied,
    /// discarded, or superseded by a newer transcript.
    pending_rescue_text: Mutex<Option<String>>,
    /// The encoder buckets a recogniser may load. Empty at boot, so startup
    /// never waits on a bucket's plan compile: Core ML's plan cache is keyed
    /// by the worker's executable name and the model directory's path, so a
    /// first install or a moved model directory compiles cold (42.0 s with
    /// 2/5/8 against 12.0 s without, M5 Pro). It changes
    /// only once a pre-warm has compiled a set, so no load ever pays a cold
    /// compile for a bucket, whether it landed mid-download or was on disk.
    approved_encoder_buckets: Mutex<Vec<u32>>,
    /// The tuning profile read at launch, and the buckets to keep and the
    /// Hold window it chose (every bucket and 6 s without one; kata 4s2q).
    tuning: RuntimeTuning,
    /// Encoder buckets the resident Core ML recogniser actually loaded, or
    /// `None` while the recogniser is absent. The tuned Hold window
    /// was gated only together with its bucket set, so it applies only while
    /// exactly that set is loaded.
    loaded_encoder_buckets: Mutex<Option<Vec<u32>>>,
    /// Set when a rebuild was needed but the app was busy. Drained by
    /// `on_session_finished`. Without it a vocabulary edit saved during
    /// a dictation stayed unapplied until the *next* Settings Save.
    /// Wakes the Neural Engine at hotkey-down so the endpoint decode does not
    /// pay its idle re-wake. See `warmup::EnginePrimer`.
    engine_primer: warmup::EnginePrimer,
}

/// The inputs a recogniser was built from. Two recognisers with equal
/// `BuildInputs` decode identically, which is the whole point — it's the
/// comparison that decides whether a rebuild is needed.
#[derive(Clone, Debug, PartialEq)]
struct BuildInputs {
    /// (len, mtime) of `vocabulary.txt`, or `None` when absent.
    ///
    /// Not a content hash: the file is hand-edited in a text editor, so
    /// any real edit moves one of them. The residual blind spot is a
    /// same-length edit with a preserved mtime (`touch -r`), which no
    /// realistic editing workflow produces.
    vocab: Option<(u64, std::time::SystemTime)>,
    score: f32,
    /// `App::approved_encoder_buckets` when the build started; the build
    /// loads those of them that verify on disk.
    encoder_buckets: Vec<u32>,
}

impl BuildInputs {
    /// Sample the current on-disk vocabulary + configured score.
    ///
    /// Callers must sample this **before** building, never after: the
    /// user can edit `vocabulary.txt` while a build is in flight, and
    /// recording the post-build state would mark a newer vocabulary as
    /// loaded when it wasn't — permanently, since the mismatch that
    /// would have triggered a retry is exactly what got erased.
    fn sample(settings: &SettingsStore, encoder_buckets: Vec<u32>) -> Self {
        let vocab = std::fs::metadata(settings.vocabulary_path())
            .ok()
            .and_then(|m| Some((m.len(), m.modified().ok()?)));
        Self {
            vocab,
            score: settings.load().hotword_score,
            encoder_buckets,
        }
    }

    fn same_vocabulary(&self, other: &Self) -> bool {
        self.vocab == other.vocab && self.score == other.score
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkerPanicPolicy {
    /// Pipeline worker owning an active dictation or model reload transition:
    /// resetting the FSM to a resting state unblocks future hotkeys.
    ResetDictationFsm,
    /// Auxiliary background worker (e.g. encoder bucket prewarm): log the
    /// panic without disturbing an active dictation session or FSM state.
    BackgroundOnly,
}

impl App {
    pub fn new(settings: SettingsStore) -> Self {
        let tuning = RuntimeTuning::read(&settings);
        log::info!(
            "encoder buckets {:?}, Hold window {} s",
            tuning.window_plan.encoder_buckets,
            tuning.window_plan.hold_window_seconds
        );
        Self {
            fsm: DictationFsm::new(),
            tuning,
            settings,
            asr: Mutex::new(None),
            hotkey: Mutex::new(None),
            loaded_inputs: Mutex::new(None),
            failed_reload_inputs: Mutex::new(None),
            save_generation: AtomicU64::new(0),
            loaded_vocabulary: Mutex::new(Vec::new()),
            pending_rescue_text: Mutex::new(None),
            approved_encoder_buckets: Mutex::new(Vec::new()),
            loaded_encoder_buckets: Mutex::new(None),
            engine_primer: warmup::EnginePrimer::new(),
        }
    }

    /// Fire one throwaway dispatch so the Neural Engine is awake by the
    /// endpoint. Spawns; never blocks the caller.
    ///
    /// Call this only for a hotkey press the FSM acted on — see
    /// [`TapPressOutcome::primes_engine`]. On a press the FSM ignored there is
    /// a decode already running, and the Core ML worker's single pipe would
    /// put this dispatch in front of it.
    ///
    /// This runs on the main thread from the event-tap callback, which macOS
    /// disables if it takes longer than about 250 ms, so the dispatch itself
    /// must happen on `EnginePrimer`'s thread and not here.
    fn prime_engine(self: &Arc<Self>) {
        if !self.settings.load().prime_engine_on_keydown {
            return;
        }
        let Some(asr) = self.asr.lock().clone() else {
            return;
        };
        self.engine_primer.prime_in_background(asr);
    }

    /// Hotkey-press edge. Behaviour depends on the configured TriggerMode:
    /// - Tap mode: toggle (start a session, or cancel one in flight).
    /// - Hold mode: always start a session. Release is the commit edge.
    ///
    /// # Lock-discipline invariant
    ///
    /// This runs on the **main thread** when invoked from the NSEvent
    /// global-monitor block (`hotkey::install_media_key_monitor`), so
    /// any lock held here also blocks the AppKit run loop. Two locks are
    /// taken on this path, both briefly and never across I/O:
    ///
    /// - The FSM's internal mutex, for the read-modify-write of the
    ///   (state, session, pending_terminate) triple.
    /// - `self.asr`, for the duration of one `Arc` clone in
    ///   [`Self::prime_engine`].
    ///
    /// The `asr` lock is the sharper edge of the two, because what a writer
    /// does under it matters as much as how long it holds it: dropping the
    /// last `Arc<Asr>` runs `WorkerProcess::drop`, which kills and reaps the
    /// Core ML child. Both writers therefore swap under the guard and drop the
    /// old recognizer after releasing it. Keep it that way — an in-place
    /// assignment there puts a child reap in front of every hotkey press that
    /// lands during a reload.
    ///
    /// The mic open and Silero VAD load happen on a worker thread spawned by
    /// `start_session`, not under any lock, and the prime dispatch happens on
    /// `EnginePrimer`'s thread rather than here.
    ///
    /// Do not introduce blocking I/O, file reads, or network calls
    /// inside any lock acquired by this path — doing so freezes the
    /// menu bar.
    pub fn on_hotkey_press(self: &Arc<Self>) {
        // Reject starting a fresh dictation while macOS Secure Keyboard Entry
        // is active, while still allowing a live Listening session to stop or
        // cancel cleanly.
        if self.fsm.state() == DictationState::Idle
            && crate::ax_paste::is_secure_event_input_enabled()
        {
            log::warn!("hotkey start rejected: Secure Keyboard Entry is active");
            menubar::set_notice("Secure input active — dictation withheld");
            return;
        }

        let settings = self.settings.load();
        // Caps Lock only fires a single FlagsChanged event per physical tap,
        // so route it by actual FSM state: tap while Idle starts a Manual
        // session; tap while Listening finalizes it; busy states are ignored
        // without flipping any local toggle latch out of phase.
        if is_capslock_token(&settings.hotkey) {
            match self.fsm.state() {
                DictationState::Listening => {
                    let _ = self.fsm.on_release_hold();
                }
                DictationState::Idle => {
                    let outcome = self.fsm.on_press_hold();
                    if outcome.primes_engine() {
                        self.prime_engine();
                    }
                    if matches!(outcome, HoldPressOutcome::ClaimedListening) {
                        // Clear only transient dictation notice (keep any
                        // pending Retry Copy transcript until superseded or
                        // explicitly discarded).
                        if self.pending_rescue_text.lock().is_none() {
                            menubar::clear_notice();
                        }
                        self.announce_state(DictationState::Listening);
                        self.start_session(
                            StreamerMode::Manual,
                            TriggerMode::Hold.endpoint_policy(),
                        );
                    }
                }
                state => {
                    log::debug!("capslock press ignored from state {state:?}");
                }
            }
            return;
        }

        let mode = effective_trigger_mode(&settings);
        match mode {
            TriggerMode::Tap | TriggerMode::TapFast => {
                let outcome = self.fsm.on_press_tap();
                if outcome.primes_engine() {
                    self.prime_engine();
                }
                match outcome {
                    TapPressOutcome::ClaimedListening => {
                        if self.pending_rescue_text.lock().is_none() {
                            menubar::clear_notice();
                        }
                        self.announce_state(DictationState::Listening);
                        self.start_session(StreamerMode::VadAutoStop, mode.endpoint_policy());
                    }
                    TapPressOutcome::CancelledLive | TapPressOutcome::QueuedCancel => {}
                    TapPressOutcome::Ignored(state) => {
                        log::debug!("hotkey press ignored from state {state:?}");
                    }
                }
            }
            TriggerMode::Hold => {
                let outcome = self.fsm.on_press_hold();
                if outcome.primes_engine() {
                    self.prime_engine();
                }
                match outcome {
                    HoldPressOutcome::ClaimedListening => {
                        if self.pending_rescue_text.lock().is_none() {
                            menubar::clear_notice();
                        }
                        self.announce_state(DictationState::Listening);
                        self.start_session(StreamerMode::Manual, mode.endpoint_policy());
                    }
                    HoldPressOutcome::Ignored(state) => {
                        log::debug!("hotkey press ignored from state {state:?}");
                    }
                }
            }
        }
    }

    /// Hotkey-release edge. Finalizes ONLY if the currently listening session
    /// was started in Hold mode, immune to mid-session Settings trigger-mode
    /// changes (Hold -> Tap never drops release; Tap -> Hold never spuriously
    /// finalizes).
    pub fn on_hotkey_release(self: &Arc<Self>) {
        let _ = self.fsm.on_release_active_hold();
    }

    /// Menu-bar "Stop Dictation" action: finalize and transcribe captured
    /// speech in EVERY mode (Tap, Tap Fast, Hold, Caps Lock), rather than
    /// cancelling and discarding Tap audio.
    pub fn on_menu_stop(self: &Arc<Self>) {
        let _ = self.fsm.on_release_hold();
    }

    /// Retry writing the last unsent transcript to the clipboard after a
    /// previous clipboard write failed.
    pub fn retry_copy_pending_transcript(&self) {
        let Some(text) = self.pending_rescue_text.lock().clone() else {
            menubar::set_retry_copy_available(false);
            return;
        };
        if crate::ax_paste::is_secure_event_input_enabled() {
            menubar::set_notice("Secure input active — retry copy after leaving password field");
            return;
        }
        match crate::clipboard::put(&text) {
            Ok(()) => {
                self.clear_pending_rescue();
                menubar::set_notice("Transcript copied to clipboard (⌘V)");
            }
            Err(e) => {
                log::error!("retry clipboard copy failed: {e:#}");
                menubar::set_notice("Clipboard still unavailable — try Retry Copy again");
            }
        }
    }

    /// Explicitly discard a pending unsent transcript retained after clipboard
    /// rescue failure.
    pub fn discard_pending_rescue(&self) {
        self.clear_pending_rescue();
        menubar::clear_notice();
    }

    fn clear_pending_rescue(&self) {
        *self.pending_rescue_text.lock() = None;
        menubar::set_retry_copy_available(false);
    }

    fn handle_delivery_error(&self, err: DeliveryError) {
        log::error!("deliver failed: {err}");
        let Some(unsent) = err.unsent_for_clipboard() else {
            // Secure input: never write to clipboard automatically.
            menubar::set_notice(err.user_notice());
            return;
        };
        if unsent.is_empty() {
            return;
        }
        match crate::clipboard::put(unsent) {
            Ok(()) => {
                self.clear_pending_rescue();
                menubar::set_notice(err.user_notice());
            }
            Err(e) => {
                log::error!("clipboard rescue also failed: {e:#}");
                *self.pending_rescue_text.lock() = Some(unsent.to_string());
                menubar::set_retry_copy_available(true);
                menubar::set_notice("Paste & clipboard failed — use Retry Copy in menu");
            }
        }
    }

    /// Spawn a worker thread that opens the mic + loads Silero VAD and,
    /// once both are ready, populates `app.session` and starts the
    /// session-watcher. Assumes `try_claim_listening` has already
    /// transitioned state to Listening.
    ///
    /// The cold-start work (~100-300 ms for CPAL + Silero) runs on the
    /// worker, NOT on the caller's thread. This matters because the
    /// caller of `on_hotkey_press` is often the CGEventTap callback,
    /// which has a hard ~250 ms budget before macOS disables the tap
    /// (`kCGEventTapDisabledByTimeout`). Doing the load inline would
    /// kill all subsequent hotkey events until the app restarts.
    ///
    /// During the worker's setup window, a press/release edge may
    /// arrive (Tap-cancel or Hold-release). Those edges are queued in
    /// `pending_terminate` by `on_hotkey_press` / `on_hotkey_release`
    /// when the session slot is empty, and drained here as soon as
    /// the slot is populated.
    fn start_session(
        self: &Arc<Self>,
        mode: StreamerMode,
        endpoint_policy: crate::endpointing::EndpointPolicy,
    ) {
        let next = self.resting_state();
        if matches!(next, DictationState::ModelLoading) {
            // Defensive: a press got past `try_claim_listening` even
            // though the recogniser isn't loaded. Reachable only via a
            // race against the boot transition (asr is set before the
            // state goes Idle), so unlikely — but the wrong recovery
            // state would mislead the menubar.
            log::warn!("hotkey ignored: model still loading");
            self.fsm.abort_starter(next);
            self.announce_state(next);
            return;
        }
        let vad_path = self.settings.vad_path();
        let hold_windows = self.tuning.window_plan.hold_windows(
            self.loaded_encoder_buckets.lock().as_deref(),
            self.settings.load().hold_windows_enabled,
        );
        self.spawn_supervised(
            "session-starter",
            WorkerPanicPolicy::ResetDictationFsm,
            move |app| {
                app.start_session_blocking(mode, endpoint_policy, vad_path, hold_windows);
            },
        );
    }

    /// Synchronous body of `start_session`. Runs on the
    /// `session-starter` worker; never call from the AppKit main
    /// thread or the CGEventTap callback — `streamer::start` opens
    /// the mic and loads Silero VAD (~100-300 ms cold).
    fn start_session_blocking(
        self: Arc<Self>,
        mode: StreamerMode,
        endpoint_policy: crate::endpointing::EndpointPolicy,
        vad_path: std::path::PathBuf,
        hold_windows: crate::windows::HoldWindowConfig,
    ) {
        let Some(asr) = self.asr.lock().clone() else {
            log::error!("start session failed: recognizer unavailable");
            let next = self.resting_state();
            self.fsm.abort_starter(next);
            self.announce_state(next);
            return;
        };
        let (session, outcome_rx) =
            match streamer::start(&vad_path, mode, asr, endpoint_policy, hold_windows) {
                Ok(pair) => pair,
                Err(e) => {
                    log::error!("start session failed: {e:#}");
                    let next = self.resting_state();
                    self.fsm.abort_starter(next);
                    self.announce_state(next);
                    menubar::set_notice("Could not start microphone — check permissions");
                    return;
                }
            };

        // Install the freshly-built session and atomically drain any
        // press/release edge that arrived during the cold-start gap.
        // The FSM holds the (session, pending_terminate) pair behind
        // one lock so the drain can't slip past the install; the
        // drained edge is delivered through the freshly-installed
        // session under that same lock.
        match self.fsm.install_session(session) {
            InstallOutcome::Installed(_) => {}
            InstallOutcome::Rejected(state) => {
                log::warn!("dropping stale dictation session: FSM is {state:?}, not Listening");
                return;
            }
        }

        self.spawn_supervised(
            "session-watcher",
            WorkerPanicPolicy::ResetDictationFsm,
            move |app| {
                let OutcomeRx(rx) = outcome_rx;
                let outcome = rx.recv().ok();

                // FSM atomically transitions state out of Listening AND
                // clears the session slot. This closes two opposite TOCTOU
                // windows:
                //
                //   (a) `state=Listening` AND `session=None` (queue writes
                //       leak to next session).
                //   (b) `state=Idle/Transcribing` AND `session=Some`
                //       (hotkey claims a slot the old watcher is about to
                //       clear; the old watcher's drop then cancels the new
                //       session).
                let resting = app.resting_state();
                let speech_target = match &outcome {
                    Some(Outcome::Speech { .. }) => DictationState::Transcribing,
                    _ => resting,
                };
                let verdict = app.fsm.finish_session_checked(speech_target, resting);
                let final_state = match verdict {
                    SessionFinishVerdict::Accepted => speech_target,
                    SessionFinishVerdict::Cancelled | SessionFinishVerdict::SecureInterrupted => {
                        resting
                    }
                };
                app.announce_state(final_state);

                match verdict {
                    SessionFinishVerdict::Cancelled => {
                        log::info!("late cancel vetoed session outcome");
                        return;
                    }
                    SessionFinishVerdict::SecureInterrupted => {
                        log::warn!("secure input interrupted active dictation session");
                        menubar::set_notice("Secure input active — dictation withheld");
                        return;
                    }
                    SessionFinishVerdict::Accepted => {}
                }

                match outcome {
                    Some(Outcome::Speech {
                        samples,
                        sample_rate,
                        early_transcript,
                        focus_target,
                        timer,
                    }) => {
                        // Carry the exact endpoint-captured target without
                        // re-sampling after blocking ASR; `deliver_to_target`
                        // fails closed if the original target could not be captured.
                        app.transcribe_and_paste(
                            samples,
                            sample_rate,
                            early_transcript,
                            focus_target.map(|t| *t),
                            *timer,
                        );
                    }
                    Some(Outcome::Cancelled) => {}
                    Some(Outcome::SecureInterrupted) => {
                        log::warn!("capture interrupted by Secure Keyboard Entry");
                        menubar::set_notice("Secure input active — dictation withheld");
                    }
                    Some(Outcome::NoSpeech) => {
                        log::info!("VAD heard nothing; aborting session");
                    }
                    Some(Outcome::Error(e)) => {
                        log::error!("session error: {e:#}");
                        menubar::set_notice(&format!("Recording error: {e}"));
                    }
                    None => {}
                }
            },
        );
    }

    fn transcribe_and_paste(
        self: &Arc<Self>,
        samples: Vec<f32>,
        sample_rate: u32,
        early_transcript: Option<String>,
        focus_target: Option<FocusTarget>,
        mut timer: PhaseTimer,
    ) {
        self.spawn_supervised(
            "transcribe",
            WorkerPanicPolicy::ResetDictationFsm,
            move |app| {
                // Withhold transcription/rewrite/delivery if Secure Keyboard
                // Entry became active before post-processing began.
                if crate::ax_paste::is_secure_event_input_enabled() {
                    log::warn!("transcribe: Secure Keyboard Entry active; withholding");
                    menubar::set_notice("Secure input active — paste withheld");
                    app.on_session_finished();
                    return;
                }

                let raw = match early_transcript {
                    Some(text) => text,
                    None => {
                        let Some(asr) = app.asr.lock().clone() else {
                            log::error!("transcribe: model gone");
                            menubar::set_notice("Recognition unavailable — model not loaded");
                            app.on_session_finished();
                            return;
                        };
                        timer.mark_asr_start();
                        let text = match asr.recognize(&samples, sample_rate) {
                            Ok(text) => text,
                            Err(e) => {
                                log::error!("recognise failed: {e:#}");
                                menubar::set_notice("Recognition failed — try again");
                                app.on_session_finished();
                                return;
                            }
                        };
                        timer.mark_asr_done();
                        text
                    }
                };

                if raw.trim().is_empty() {
                    log::info!("transcribe: recognizer returned empty text");
                    menubar::set_notice("No text recognized");
                    app.on_session_finished();
                    return;
                }

                // Re-check Secure Keyboard Entry before sending text to an
                // external OpenCode rewrite process.
                if crate::ax_paste::is_secure_event_input_enabled() {
                    log::warn!("transcribe: Secure Keyboard Entry active before rewrite; withholding");
                    menubar::set_notice("Secure input active — paste withheld");
                    app.on_session_finished();
                    return;
                }

                let settings = app.settings.load();
                let (text, rewrite_fell_back) = if settings.rewrite_enabled {
                    app.set_state(DictationState::Rewriting);
                    let vocab = app.loaded_vocabulary.lock().clone();
                    rewrite_transcript(&raw, &settings, &vocab)
                } else {
                    (raw, false)
                };
                let result = paste::deliver_to_target(&text, focus_target.as_ref());
                timer.mark_paste_done();
                timer.emit();
                match result {
                    Ok(()) => {
                        app.clear_pending_rescue();
                        if rewrite_fell_back {
                            menubar::set_notice("Rewrite unavailable — pasted local transcript");
                        } else {
                            menubar::clear_notice();
                        }
                    }
                    Err(err) => {
                        app.handle_delivery_error(err);
                    }
                }
                app.on_session_finished();
            },
        );
    }

    fn on_session_finished(self: &Arc<Self>) {
        self.set_state(self.resting_state());
    }

    /// Force-recover after a worker thread panic. The three spawned
    /// worker threads (`session-starter`, `session-watcher`,
    /// `transcribe`) can panic at any FFI boundary (Core ML, cpal,
    /// the `CGEventPost` keystroke synthesis in `ax_paste`). Without
    /// this recovery, a panic in any of them would leave the app stuck
    /// in `Listening` / `Transcribing` / `Rewriting` forever — hotkey presses gated
    /// on `Idle` would be silently ignored and the user would have to
    /// quit.
    ///
    /// Called from `catch_unwind` handlers around each worker body.
    fn recover_from_panic(self: &Arc<Self>, source: &str, msg: &str) {
        log::warn!("recovering app state after {source} panic: {msg}");
        let next_state = self.resting_state();
        // Atomically clear session + pending_terminate + state under
        // the FSM lock so a concurrent hotkey press observes a clean
        // baseline.
        self.fsm.recover(next_state);
        self.announce_state(next_state);
        menubar::set_notice(&format!("{source} crashed — try again"));
    }

    pub fn set_state(self: &Arc<Self>, new_state: DictationState) {
        self.fsm.set_state(new_state);
        self.announce_state(new_state);
    }

    /// The post-session resting state: `Idle` if the recogniser is
    /// loaded, `ModelLoading` otherwise. Used by every code path that
    /// has to compute "where do we go after this session/transcribe/
    /// recovery completes" — extracted so the answer is consistent and
    /// the asr lock is taken exactly once per decision.
    fn resting_state(&self) -> DictationState {
        if self.asr.lock().is_some() {
            DictationState::Idle
        } else {
            DictationState::ModelLoading
        }
    }

    /// Push the given state to both the menu-bar refresh and the HUD.
    /// Every state transition that surfaces to the user wants both
    /// updates back-to-back; extracted to keep them in lock-step (the
    /// pre-refactor code had a real bug where panic recovery refreshed
    /// the menu but not the HUD, leaving the listening waveform on
    /// screen).
    ///
    /// Every return to `Idle` passes through here, so this is also where a
    /// reload deferred while busy (`DictationFsm::take_deferred_reload`) is
    /// drained: after a
    /// transcription, but equally after a cancelled, silent or failed
    /// session, a failed start, or panic recovery. Draining only after a
    /// transcription left a vocabulary edit or an encoder-bucket swap
    /// unapplied until some later dictation finished.
    fn announce_state(self: &Arc<Self>, state: DictationState) {
        self.refresh_menu();
        hud::show_state(state);
        if state == DictationState::Idle {
            if let Some(handle) = self.hotkey.lock().as_ref() {
                handle.clear_held_state();
            }
            if self.fsm.take_deferred_reload() {
                self.reload_asr_if_stale();
            }
        }
    }

    /// Spawn a named worker thread whose body runs inside a
    /// `catch_unwind` boundary. Depending on `policy`, panicking either
    /// resets the dictation FSM via `recover_from_panic(name, …)` so the
    /// hotkey pipeline unblocks, or logs without disturbing an active
    /// dictation session.
    fn spawn_supervised<F>(
        self: &Arc<Self>,
        name: &'static str,
        policy: WorkerPanicPolicy,
        body: F,
    ) -> std::thread::JoinHandle<()>
    where
        F: FnOnce(Arc<App>) + Send + 'static,
    {
        let app = Arc::clone(self);
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                let app_for_panic = Arc::clone(&app);
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    body(app);
                }));
                if let Err(payload) = result {
                    let msg = panic_message(&*payload);
                    match policy {
                        WorkerPanicPolicy::ResetDictationFsm => {
                            app_for_panic.recover_from_panic(name, &msg);
                        }
                        WorkerPanicPolicy::BackgroundOnly => {
                            log::error!(
                                "background worker {name} panicked (dictation FSM unaffected): {msg}"
                            );
                        }
                    }
                }
            })
            .unwrap_or_else(|e| panic!("spawn {name} thread: {e}"))
    }

    pub fn refresh_menu(&self) {
        let current = self.fsm.state();
        let asr_ready = self.asr.lock().is_some();
        let s = self.settings.load();
        let shortcut = glyphs_for_shortcut(&s.hotkey);
        let is_capslock = is_capslock_token(&s.hotkey);
        // Show what we'll actually do, not what the user requested. Caps
        // Lock forces Hold-mode semantics (tap-to-start, tap-to-finish)
        // because the OS doesn't surface true press/release events for it.
        let effective_mode = effective_trigger_mode(&s);
        menubar::refresh(current, asr_ready, &shortcut, effective_mode, is_capslock);
    }

    /// Persist new settings AND apply runtime side-effects (rebinding the
    /// global hotkey if it changed).
    pub fn apply_settings(self: &Arc<Self>, new: &Settings) -> anyhow::Result<()> {
        // Refuse to persist an empty / unparseable hotkey or malformed
        // rewrite model. The Settings UI validates too, and this chokepoint
        // prevents any caller from persisting invalid config.
        if new.hotkey.trim().is_empty() {
            anyhow::bail!("refusing to save an empty hotkey");
        }
        crate::hotkey::parse(&new.hotkey)
            .map_err(|e| anyhow::anyhow!("hotkey {:?} is not parseable: {e}", new.hotkey))?;
        validate_rewrite_settings(&new.rewrite_model, &new.rewrite_variant)
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let prev = self.settings.load();
        self.settings.save(new)?;
        if prev.hotkey != new.hotkey {
            if let Some(handle) = self.hotkey.lock().as_ref() {
                if let Err(e) = handle.rebind(&new.hotkey) {
                    // Roll back saved file on rebind failure so settings on
                    // disk and active binding stay aligned.
                    let _ = self.settings.save(&prev);
                    return Err(e);
                }
            }
        }
        // Advance Save generation so an explicit Save during a failing reload
        // always retries once even if the older failure finishes after Save.
        self.save_generation.fetch_add(1, Ordering::AcqRel);
        *self.failed_reload_inputs.lock() = None;
        let _ = prev;
        self.reload_asr_if_stale();
        self.refresh_menu();
        Ok(())
    }

    /// Rebuild the recogniser if the on-disk vocabulary, the configured
    /// score, or the installed encoder buckets differ from what the loaded
    /// one was built against.
    fn reload_asr_if_stale(self: &Arc<Self>) {
        let loaded = self.loaded_inputs.lock().clone();
        let Some(loaded) = loaded else {
            return;
        };
        let current = self.current_build_inputs();
        if loaded == current {
            return;
        }
        let current_gen = self.save_generation.load(Ordering::Acquire);
        if self
            .failed_reload_inputs
            .lock()
            .as_ref()
            .is_some_and(|(failed_inputs, failed_gen)| {
                *failed_inputs == current && *failed_gen == current_gen
            })
        {
            log::debug!("skipping reload for previously failed inputs until edited or saved");
            return;
        }
        let reason = if loaded.same_vocabulary(&current) {
            ReloadReason::EncoderBuckets
        } else {
            ReloadReason::Vocabulary
        };
        self.reload_asr(reason);
    }

    fn current_build_inputs(&self) -> BuildInputs {
        BuildInputs::sample(&self.settings, self.approved_encoder_buckets.lock().clone())
    }

    /// Rebuild the recogniser in the background so a vocabulary edit
    /// applies without relaunching.
    fn reload_asr(self: &Arc<Self>, reason: ReloadReason) {
        if self.asr.lock().is_none() {
            return;
        }
        if !self.fsm.claim_model_reload_or_defer() {
            log::info!(
                "{} changed but app is busy; reload deferred",
                reason.subject()
            );
            if reason == ReloadReason::Vocabulary {
                menubar::set_maintenance_notice("Vocabulary saved — applies after current dictation");
            }
            return;
        }
        let attempt_gen = self.save_generation.load(Ordering::Acquire);
        self.announce_state(DictationState::ModelLoading);
        self.spawn_supervised(
            "asr-reload",
            WorkerPanicPolicy::ResetDictationFsm,
            move |app| {
                let inputs = app.current_build_inputs();
                match load_asr_blocking(&app.settings, &app.tuning, inputs.clone(), true) {
                    Ok(loaded) => {
                        let previous = app.asr.lock().replace(loaded.asr);
                        drop(previous);
                        *app.loaded_encoder_buckets.lock() = loaded.buckets;
                        *app.loaded_inputs.lock() = Some(loaded.inputs);
                        *app.loaded_vocabulary.lock() = loaded.terms;
                        *app.failed_reload_inputs.lock() = None;
                        log::info!("recogniser reloaded: {}", reason.applied());
                        menubar::set_maintenance_notice(reason.applied());
                    }
                    Err(e) => {
                        // Record `(inputs, attempt_gen)` so an explicit Save
                        // that bumped `save_generation` mid-reload still retries
                        // once, while identical unedited revisions don't spin.
                        log::error!("recogniser reload failed, keeping the previous one: {e:#}");
                        *app.failed_reload_inputs.lock() = Some((inputs, attempt_gen));
                        menubar::set_maintenance_notice(reason.failed());
                    }
                }
                app.set_state(app.resting_state());
                app.reload_asr_if_stale();
            },
        );
    }

    /// After every boot: verify the encoder buckets and fetch missing ones,
    /// compile their plans in a throwaway worker, then mark the loaded
    /// recogniser stale so `reload_asr` swaps in one that uses them once the
    /// app is idle. With a warm plan cache the pre-warm loads in under a
    /// second; with a cold one (first install, moved model directory) it is
    /// the cold compile, off the dictation path. Dictation runs on the 15 s encoder throughout; a bucket that
    /// cannot be fetched only means it keeps doing so.
    fn spawn_encoder_bucket_upgrade(self: &Arc<Self>) {
        self.spawn_supervised(
            "encoder-buckets",
            WorkerPanicPolicy::BackgroundOnly,
            |app| {
                let directory = app.settings.coreml_model_dir();
                let runtime = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        log::warn!("cannot start the encoder-bucket fetch: {error}");
                        return;
                    }
                };
                // Within the profile's disk budget: a bucket it did not choose is
                // never loaded, so its bundle is removed rather than kept.
                let wanted = &app.tuning.window_plan.encoder_buckets;
                runtime.block_on(model_fetch::remove_encoder_buckets_except(
                    &directory, wanted,
                ));
                let approved = app.approved_encoder_buckets.lock().clone();
                if approved == *wanted {
                    return;
                }
                let installed = runtime.block_on(model_fetch::ensure_encoder_buckets(
                    &directory,
                    wanted,
                    model_fetch::BucketFetch::Download,
                    Arc::new(fetch_progress_to_menubar),
                ));
                let installed = app.tuning.window_plan.usable_buckets(&installed);
                if installed == approved {
                    if installed.is_empty() {
                        menubar::set_status_text(
                            "Short-utterance encoders unavailable — using 15 s encoder",
                        );
                    }
                    return;
                }
                menubar::set_status_text("Preparing short-utterance encoders…");
                if let Err(error) = prewarm_encoder_buckets(&app.settings, &app.tuning, &installed)
                {
                    log::warn!(
                        "encoder-bucket pre-warm failed; keeping the 15 s encoder: {error:#}"
                    );
                    menubar::set_status_text(
                        "Short-utterance encoders failed to load — using 15 s encoder",
                    );
                    return;
                }
                *app.approved_encoder_buckets.lock() = installed;
                app.reload_asr_if_stale();
            },
        );
    }

    /// Run the first-run model download, recogniser load, and
    /// dummy warmup decode on the tokio runtime. Transitions state from
    /// ModelLoading → Idle on success.
    pub async fn spawn_model_setup(self: Arc<Self>) {
        let on_progress: model_fetch::ProgressFn = Arc::new(fetch_progress_to_menubar);
        if let Err(error) =
            model_fetch::ensure_vad_model(&self.settings.data_dir().join("models"), on_progress)
                .await
        {
            menubar::set_status_text(&format!("VAD setup failed: {error}"));
            log::error!("VAD setup failed: {error:#}");
            return;
        }
        let settings = self.settings.clone();
        let tuning = self.tuning.clone();
        let inputs = self.current_build_inputs();
        let inputs_for_fallback = inputs.clone();
        let boot_gen = self.save_generation.load(Ordering::Acquire);
        let result = tokio::task::spawn_blocking(move || {
            load_asr_blocking(&settings, &tuning, inputs, false)
        })
        .await;

        match result {
            Ok(Ok(loaded)) => {
                // Same reason as the reload path: never drop the old
                // recognizer while the lock the press path takes is held.
                let previous = self.asr.lock().replace(loaded.asr);
                drop(previous);
                *self.loaded_encoder_buckets.lock() = loaded.buckets;
                *self.loaded_vocabulary.lock() = loaded.terms;
                if loaded.inputs.vocab != inputs_for_fallback.vocab {
                    // Vocabulary was unreadable or oversized at boot; suppress
                    // auto-spin on that exact revision until edited or saved.
                    *self.failed_reload_inputs.lock() = Some((inputs_for_fallback, boot_gen));
                }
                *self.loaded_inputs.lock() = Some(loaded.inputs);
                self.set_state(DictationState::Idle);
                // Pick up any vocabulary edit saved while the first load ran.
                self.reload_asr_if_stale();
                self.spawn_encoder_bucket_upgrade();
            }
            Ok(Err(e)) => {
                log::error!("model setup failed: {e:#}");
                menubar::set_status_text(&format!("Setup failed: {e}"));
            }
            Err(e) => {
                log::error!("setup task panicked: {e}");
                menubar::set_status_text(&format!("Setup panicked: {e}"));
            }
        }
    }
}

/// Build + warm the recogniser, applying the user's vocabulary as
/// contextual biasing. Shared by the boot path and the vocabulary
/// reload path so both can't drift on which decoding method or hotword
/// score they use.
///
/// A vocabulary that fails to translate is **not** fatal: we log and
/// fall back to unbiased greedy decoding, because a malformed
/// `vocabulary.txt` should cost the user their custom terms, not their
/// ability to dictate at all.
struct LoadedAsr {
    asr: Arc<Asr>,
    inputs: BuildInputs,
    buckets: Option<Vec<u32>>,
    terms: Vec<String>,
}

fn load_asr_blocking(
    settings: &SettingsStore,
    tuning: &RuntimeTuning,
    mut inputs: BuildInputs,
    is_reload: bool,
) -> anyhow::Result<LoadedAsr> {
    // During a reload (`is_reload == true`), an unreadable or oversized
    // vocabulary fails before spawning a worker so the previous working
    // recogniser keeps its working custom terms.
    // At startup (`is_reload == false`), fall back to unbiased decoding and
    // clear `inputs.vocab` so the rejected revision is marked failed and a
    // subsequent edit/Save recovers cleanly.
    let mut terms = match crate::vocabulary::terms(&settings.vocabulary_path()) {
        Ok(terms) => terms,
        Err(error) if is_reload => {
            return Err(error.context("vocabulary unreadable during reload"));
        }
        Err(error) => {
            log::error!("vocabulary unreadable at boot, decoding without biasing: {error:#}");
            menubar::set_maintenance_notice("Vocabulary unreadable — biasing off");
            inputs.vocab = None;
            Vec::new()
        }
    };

    if let Err(error) = crate::coreml_worker::validate_vocabulary_payload_size(&terms, inputs.score)
    {
        if is_reload {
            return Err(error.context("vocabulary exceeds worker limit during reload"));
        }
        log::error!("vocabulary exceeds limit at boot, decoding without biasing: {error:#}");
        menubar::set_maintenance_notice("Vocabulary exceeds 1 MiB limit — biasing off");
        inputs.vocab = None;
        terms.clear();
    }

    let (asr, buckets) = load_optimized_asr(
        settings,
        tuning,
        &terms,
        inputs.score,
        &inputs.encoder_buckets,
    )
    .map_err(|error| anyhow::anyhow!("Core ML setup failed: {error:#}"))?;
    Ok(LoadedAsr {
        asr: Arc::new(asr),
        inputs,
        buckets: Some(buckets),
        terms,
    })
}

/// The worker loads those `approved` encoder buckets that verify on disk;
/// returns the recogniser and the buckets it actually loaded.
fn load_optimized_asr(
    settings: &SettingsStore,
    tuning: &RuntimeTuning,
    vocabulary: &[String],
    vocabulary_score: f32,
    approved: &[u32],
) -> anyhow::Result<(Asr, Vec<u32>)> {
    use anyhow::Context as _;

    let app_model_directory = settings.coreml_model_dir();
    let on_progress: model_fetch::ProgressFn = Arc::new(fetch_progress_to_menubar);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("building optimized-model download runtime")?;
    runtime
        .block_on(model_fetch::ensure_coreml_model(
            &app_model_directory,
            on_progress.clone(),
        ))
        .with_context(|| {
            format!(
                "verifying or auto-downloading optimized model to {}",
                app_model_directory.display()
            )
        })?;
    // Only approved buckets that are already on disk and intact: a missing
    // bucket is fetched, and a new one compiled, after the recogniser is up
    // (`App::spawn_encoder_bucket_upgrade`), never before it. Boot approves
    // none, so it skips the check entirely.
    let buckets = if approved.is_empty() {
        Vec::new()
    } else {
        let verified = runtime.block_on(model_fetch::ensure_encoder_buckets(
            &app_model_directory,
            approved,
            model_fetch::BucketFetch::VerifyOnly,
            on_progress,
        ));
        tuning.window_plan.usable_buckets(&verified)
    };

    let (mut config, long_plan_warmup_seconds) =
        optimized_worker_config(tuning, &app_model_directory)?;
    config.set_vocabulary(vocabulary.to_vec(), vocabulary_score);

    start_resident(
        buckets,
        |buckets| {
            config.set_encoder_buckets(buckets.to_vec());
            menubar::set_status_text("Loading optimized recogniser…");
            let (asr, load_seconds) = load_coreml_worker(&config)?;
            log::info!(
                "optimized ASR ready in {load_seconds:.3}s with encoder buckets {buckets:?}: {:?}",
                asr.backend_metadata()
            );
            Ok(asr)
        },
        |asr, buckets| {
            // Every backend load starts a fresh resident worker process. Its
            // first prediction compiles the ANE plan, so even a
            // vocabulary-triggered reload needs this cheap warmup; Core ML's
            // cache is not shared with the old worker that will be dropped
            // after the swap.
            menubar::set_status_text("Pre-warming optimized graph…");
            if let Some(seconds) = long_plan_warmup_seconds {
                let samples = vec![0.0_f32; seconds as usize * 16_000];
                let _ = asr.recognize_silent_warmup(&samples, 16_000)?;
            }
            warmup::dummy_decode(asr)?;
            warmup::warm_encoder_buckets(asr, buckets)
        },
    )
}

/// Start the resident worker with `buckets` and warm it, as one attempt. If
/// either step fails with buckets loaded, start and warm again without them:
/// the buckets verified, so this is Core ML refusing one at load or at its
/// first prediction, and the 15 s encoder alone still serves every
/// utterance. A bucket failure must not disable the stock encoder.
/// Returns the warmed worker and the buckets it actually has.
fn start_resident<W>(
    buckets: Vec<u32>,
    mut start: impl FnMut(&[u32]) -> anyhow::Result<W>,
    mut warm: impl FnMut(&W, &[u32]) -> anyhow::Result<()>,
) -> anyhow::Result<(W, Vec<u32>)> {
    let mut attempt = |buckets: &[u32]| -> anyhow::Result<W> {
        let worker = start(buckets)?;
        warm(&worker, buckets)?;
        Ok(worker)
    };
    match attempt(&buckets) {
        Ok(worker) => Ok((worker, buckets)),
        Err(error) if !buckets.is_empty() => {
            log::warn!(
                "worker could not use encoder buckets {buckets:?}; using the 15 s encoder: \
                 {error:#}"
            );
            Ok((attempt(&[])?, Vec::new()))
        }
        Err(error) => Err(error),
    }
}

/// Worker configuration shared by the resident recogniser and the bucket
/// pre-warm. They must agree on compute units: Core ML's compiled-plan cache
/// is keyed by them, so a pre-warm under other units would compile plans the
/// recogniser never uses.
fn optimized_worker_config(
    tuning: &RuntimeTuning,
    model_directory: &std::path::Path,
) -> anyhow::Result<(CoreMlWorkerConfig, Option<u32>)> {
    let mut config = CoreMlWorkerConfig::discover()?;
    config.set_existing_model_directory(model_directory);
    let long_plan_warmup_seconds = configure_coreml_runtime_plan(tuning, &mut config)?;
    Ok((config, long_plan_warmup_seconds))
}

/// Compile the Core ML plans of newly installed encoder buckets in a
/// throwaway worker, off the dictation path (kata hrs0).
///
/// The first load of each bucket compiles a plan, about 6 s each, and Core ML
/// keeps compiled plans in an on-disk cache keyed by the worker's executable
/// name and the model directory's path, shared by every process with both. Paying that here lets the recogniser swapped in
/// next load the buckets warm, so the swap blocks dictation for a warm load
/// rather than a cold compile.
fn prewarm_encoder_buckets(
    settings: &SettingsStore,
    tuning: &RuntimeTuning,
    windows: &[u32],
) -> anyhow::Result<()> {
    let (mut config, _) = optimized_worker_config(tuning, &settings.coreml_model_dir())?;
    config.set_encoder_buckets(windows.to_vec());
    let started = std::time::Instant::now();
    let (asr, load_seconds) = load_coreml_worker(&config)?;
    warmup::warm_encoder_buckets(&asr, windows)?;
    log::info!(
        "compiled encoder buckets {windows:?} in a throwaway worker: load {load_seconds:.3}s, \
         total {:.3}s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Why the recogniser is being rebuilt; only the status text differs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReloadReason {
    Vocabulary,
    EncoderBuckets,
}

impl ReloadReason {
    fn subject(self) -> &'static str {
        match self {
            Self::Vocabulary => "biasing",
            Self::EncoderBuckets => "encoder bucket set",
        }
    }

    fn applied(self) -> &'static str {
        match self {
            Self::Vocabulary => "Vocabulary applied",
            Self::EncoderBuckets => "Short-utterance encoders ready",
        }
    }

    fn failed(self) -> &'static str {
        match self {
            Self::Vocabulary => "Vocabulary reload failed — previous model kept",
            Self::EncoderBuckets => "Short-utterance encoders failed to load — previous model kept",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AsrTuningOverride {
    Auto,
    Off,
}

fn parse_asr_tuning_override(value: Option<&str>) -> anyhow::Result<AsrTuningOverride> {
    match value {
        None | Some("") | Some("auto") => Ok(AsrTuningOverride::Auto),
        Some("off") => Ok(AsrTuningOverride::Off),
        Some(other) => {
            anyhow::bail!("invalid PARAKEET_ASR_TUNING={other:?}; expected auto or off")
        }
    }
}

fn configured_asr_tuning_override() -> anyhow::Result<AsrTuningOverride> {
    match std::env::var("PARAKEET_ASR_TUNING") {
        Ok(value) => parse_asr_tuning_override(Some(&value)),
        Err(std::env::VarError::NotPresent) => parse_asr_tuning_override(None),
        Err(error) => Err(error.into()),
    }
}

/// The tuning profile when its complete cache identity still matches this Mac.
/// Missing, unreadable, or stale profiles are `None`, with the reason logged;
/// only an invalid explicit environment override is an error.
fn validated_tuning_profile(settings: &SettingsStore) -> anyhow::Result<Option<TuningProfile>> {
    use crate::asr_tuning::{self, HardwareFingerprint};

    if configured_asr_tuning_override()? == AsrTuningOverride::Off {
        log::info!("PARAKEET_ASR_TUNING=off; using the untuned baseline");
        return Ok(None);
    }
    let profile_path = settings.asr_tuning_profile_path();
    let profile = match asr_tuning::load(&profile_path) {
        Ok(Some(profile)) => profile,
        Ok(None) => {
            log::info!(
                "no ASR tuning profile at {}; using the untuned baseline",
                profile_path.display()
            );
            return Ok(None);
        }
        Err(error) => {
            log::warn!("ASR tuning profile is unreadable; using the untuned baseline: {error:#}");
            return Ok(None);
        }
    };
    let hardware = match HardwareFingerprint::current() {
        Ok(hardware) => hardware,
        Err(error) => {
            log::warn!(
                "cannot fingerprint this Mac for ASR tuning; using the untuned baseline: \
                 {error:#}"
            );
            return Ok(None);
        }
    };
    let artifact_digest = model_fetch::coreml_artifact_digest();
    if let Err(error) = profile.validate_for(&hardware, &artifact_digest) {
        log::warn!("ASR tuning profile is stale or invalid; using the untuned baseline: {error:#}");
        return Ok(None);
    }
    Ok(Some(profile))
}

/// The tuning profile as read once at launch, and the bucket set and Hold
/// window it chose. Every recogniser the app builds, the bucket pre-warm and
/// every Hold session take their choices from this one read: a profile's
/// compute units, buckets and window passed the gold gate together, so a
/// profile replaced or removed while the app runs must not mix with them. A
/// new profile applies at the next launch.
#[derive(Clone, Debug)]
struct RuntimeTuning {
    /// `Err` is an invalid `PARAKEET_ASR_TUNING`, which fails every optimized
    /// load as it did before the read moved to launch.
    profile: Result<Option<TuningProfile>, String>,
    window_plan: WindowPlan,
}

impl RuntimeTuning {
    fn read(settings: &SettingsStore) -> Self {
        let profile = validated_tuning_profile(settings).map_err(|error| format!("{error:#}"));
        let manifest = model_fetch::ENCODER_BUCKETS;
        let window_plan = match &profile {
            Ok(Some(profile)) => WindowPlan::for_profile(profile, manifest),
            Ok(None) => WindowPlan::untuned(manifest),
            Err(error) => {
                log::warn!("{error}");
                WindowPlan::untuned(manifest)
            }
        };
        Self {
            profile,
            window_plan,
        }
    }
}

/// Apply an evidence-backed runtime plan when its complete cache identity still
/// matches this Mac. Missing, unreadable, or stale profiles stay on the safe
/// CPU+ANE baseline; only an invalid explicit environment override is fatal.
/// The returned duration requests one long-regime warmup when two plans load.
fn configure_coreml_runtime_plan(
    tuning: &RuntimeTuning,
    config: &mut CoreMlWorkerConfig,
) -> anyhow::Result<Option<u32>> {
    use crate::asr_tuning::BASELINE_COMPUTE_UNITS;

    config.set_compute_units(BASELINE_COMPUTE_UNITS);
    let profile = match &tuning.profile {
        Ok(Some(profile)) => profile,
        Ok(None) => return Ok(None),
        Err(error) => anyhow::bail!("{error}"),
    };
    let short = profile.selection.short.compute_units;
    let long = profile.selection.long.compute_units;
    config.set_regime_compute_units(short, long, profile.long_regime_seconds)?;
    log::info!(
        "using the ASR tuning profile read at launch: short={}, long={}, threshold={}s, \
         cache_key={}",
        short.as_str(),
        long.as_str(),
        profile.long_regime_seconds,
        profile.cache_key
    );
    Ok((short != long).then_some(profile.long_regime_seconds + 1))
}

/// Validate the OpenCode rewrite model (`provider/model` or blank) and
/// optional variant, rejecting line breaks and malformed identifiers before
/// settings are persisted.
pub fn validate_rewrite_settings(model: &str, variant: &str) -> Result<(String, String), String> {
    if model.contains(['\r', '\n']) {
        return Err("OpenCode model must be a single line (provider/model).".to_string());
    }
    if variant.contains(['\r', '\n']) {
        return Err("OpenCode variant must be a single line.".to_string());
    }
    let trimmed_model = model.trim();
    let trimmed_variant = variant.trim();
    if !trimmed_model.is_empty() {
        let Some((provider, id)) = trimmed_model.split_once('/') else {
            return Err(format!(
                "OpenCode model {trimmed_model:?} must be formatted as provider/model."
            ));
        };
        if provider.is_empty()
            || id.is_empty()
            || provider.chars().any(char::is_whitespace)
            || id.chars().any(char::is_whitespace)
        {
            return Err(format!(
                "OpenCode model {trimmed_model:?} must be formatted as provider/model without spaces."
            ));
        }
    }
    if trimmed_variant.chars().any(char::is_whitespace) {
        return Err(format!(
            "OpenCode variant {trimmed_variant:?} cannot contain spaces."
        ));
    }
    Ok((trimmed_model.to_string(), trimmed_variant.to_string()))
}

/// The OpenCode rewrite of `raw`, or `raw` unchanged when no service
/// answers in time or the answer is unusable. Returns `(text, fell_back)` so
/// the caller can prioritize delivery failures over rewrite notices.
fn rewrite_transcript(raw: &str, settings: &Settings, vocabulary: &[String]) -> (String, bool) {
    let started = std::time::Instant::now();
    let model = rewrite::ModelChoice {
        key: &settings.rewrite_model,
        variant: &settings.rewrite_variant,
    };
    let outcome = rewrite::rewrite(raw, model, vocabulary);
    let elapsed_ms = started.elapsed().as_millis();
    let fell_back = match &outcome {
        rewrite::Outcome::Rewritten(text) => {
            log::info!(
                "rewrite: OpenCode rewrote {} chars to {} chars in {elapsed_ms} ms",
                raw.len(),
                text.len()
            );
            false
        }
        rewrite::Outcome::Raw(reason) => {
            log::warn!("rewrite: pasting the raw transcript after {elapsed_ms} ms: {reason}");
            true
        }
    };
    (outcome.text(raw), fell_back)
}

/// Extract a printable message from a `catch_unwind` payload — handles
/// both `&'static str` and `String` panic types, returns a generic
/// label for anything else (rare).
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// Singleton accessor used by the AppKit menu-action selectors which can't
/// carry Rust state through the Objective-C runtime.
pub struct AppHandle;

static APP: OnceLock<Arc<App>> = OnceLock::new();

impl AppHandle {
    pub fn set(app: Arc<App>) -> Result<(), Arc<App>> {
        APP.set(app)
    }
    pub fn get() -> Option<Arc<App>> {
        APP.get().cloned()
    }
}

/// Render the stored shortcut token as a glyph string for the menu.
/// Examples:
///   `CmdOrCtrl+Shift+Space` → `⌘⇧Space`
///   `CapsLock`              → `⇪`
///   `Eject`                 → `⏏`
pub fn glyphs_for_shortcut(token: &str) -> String {
    let trimmed = token.trim();
    if !trimmed.contains('+') {
        match trimmed.to_ascii_lowercase().as_str() {
            "capslock" | "caps_lock" | "caps-lock" => return "⇪".to_string(),
            "eject" => return "⏏".to_string(),
            _ => {} // fall through to chord renderer
        }
    }

    // Collect modifier flags first so we can render in macOS HIG canonical
    // order (⌃ ⌥ ⇧ ⌘) regardless of which order the user typed them.
    let mut has_ctrl = false;
    let mut has_alt = false;
    let mut has_shift = false;
    let mut has_cmd = false;
    let mut key = String::new();
    for part in trimmed.split('+').map(str::trim) {
        match part.to_ascii_lowercase().as_str() {
            "cmd" | "command" | "cmdorctrl" | "commandorcontrol" | "super" | "meta" => {
                has_cmd = true;
            }
            "ctrl" | "control" => has_ctrl = true,
            "alt" | "option" => has_alt = true,
            "shift" => has_shift = true,
            other => {
                key = match other {
                    "space" => "Space".to_string(),
                    "enter" | "return" => "⏎".to_string(),
                    "tab" => "⇥".to_string(),
                    "esc" | "escape" => "⎋".to_string(),
                    other => other.to_uppercase(),
                };
            }
        }
    }
    let mut out = String::new();
    if has_ctrl {
        out.push('⌃');
    }
    if has_alt {
        out.push('⌥');
    }
    if has_shift {
        out.push('⇧');
    }
    if has_cmd {
        out.push('⌘');
    }
    out.push_str(&key);
    out
}

/// True if the hotkey token names Caps Lock. The CGEventTap surfaces only
/// one event per physical Caps Lock tap (the modifier toggle), so the
/// Tap/Hold trigger-mode distinction doesn't apply — `effective_trigger_mode`
/// forces Hold so the second tap can finalise the session.
pub fn is_capslock_token(token: &str) -> bool {
    matches!(
        token.trim().to_ascii_lowercase().as_str(),
        "capslock" | "caps_lock" | "caps-lock"
    )
}

/// The trigger mode we actually use, after applying the Caps-Lock override.
/// For every other binding this just returns the stored `trigger_mode`.
pub fn effective_trigger_mode(s: &Settings) -> TriggerMode {
    if is_capslock_token(&s.hotkey) {
        TriggerMode::Hold
    } else {
        s.trigger_mode
    }
}

/// Shared download-progress sink: routes `model_fetch::Progress` events
/// (the ASR first-run fetch) to the menubar
/// status text.
fn fetch_progress_to_menubar(p: Progress) {
    match p {
        Progress::Status(s) => menubar::set_status_text(&s),
        Progress::Chunk {
            file,
            bytes,
            total,
            fraction,
        } => {
            let pct = (fraction * 100.0) as u32;
            menubar::set_status_text(&format!(
                "{file}: {} / {} ({pct}%)",
                fmt_bytes(bytes),
                fmt_bytes(total)
            ));
        }
    }
}

fn fmt_bytes(n: u64) -> String {
    if n < 1024 {
        format!("{n} B")
    } else if n < 1024 * 1024 {
        format!("{:.0} KB", n as f64 / 1024.0)
    } else if n < 1024 * 1024 * 1024 {
        format!("{:.1} MB", n as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.2} GB", n as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::TriggerMode;

    #[test]
    fn asr_tuning_override_keeps_safe_baseline_one_setting_away() {
        assert_eq!(
            parse_asr_tuning_override(None).unwrap(),
            AsrTuningOverride::Auto
        );
        assert_eq!(
            parse_asr_tuning_override(Some("auto")).unwrap(),
            AsrTuningOverride::Auto
        );
        assert_eq!(
            parse_asr_tuning_override(Some("off")).unwrap(),
            AsrTuningOverride::Off
        );
        assert!(parse_asr_tuning_override(Some("force")).is_err());
    }

    #[test]
    fn panic_message_extracts_static_str_payload() {
        // `panic!("literal")` payload comes through as `&'static str`.
        let result: std::thread::Result<()> = std::panic::catch_unwind(|| {
            panic!("synthetic worker panic");
        });
        let payload = result.unwrap_err();
        // `&*payload` derefs the Box so `downcast_ref` sees the inner
        // type (`&'static str`) instead of the Box itself.
        assert_eq!(panic_message(&*payload), "synthetic worker panic");
    }

    #[test]
    fn panic_message_extracts_owned_string_payload() {
        // `panic!("{}", String::from(...))` payload comes through as
        // owned `String`. Both branches of `panic_message` must work.
        let result: std::thread::Result<()> = std::panic::catch_unwind(|| {
            let dynamic = String::from("dynamic worker error");
            panic!("{}", dynamic);
        });
        let payload = result.unwrap_err();
        assert_eq!(panic_message(&*payload), "dynamic worker error");
    }

    #[test]
    fn panic_message_handles_unknown_payload_type() {
        // `panic_any` with a custom type (rare in practice, but FFI
        // surfaces sometimes emit non-string panic payloads).
        let result: std::thread::Result<()> = std::panic::catch_unwind(|| {
            std::panic::panic_any(42i32);
        });
        let payload = result.unwrap_err();
        assert_eq!(panic_message(&*payload), "non-string panic payload");
    }

    #[test]
    fn glyphs_render_chord_modifiers_in_canonical_order() {
        // Token order is whatever the user typed; the glyph order is
        // always ⌃ ⌥ ⇧ ⌘ → key per macOS HIG, so two equivalent token
        // orderings render identically.
        assert_eq!(glyphs_for_shortcut("CmdOrCtrl+Shift+Space"), "⇧⌘Space");
        assert_eq!(glyphs_for_shortcut("Shift+CmdOrCtrl+Space"), "⇧⌘Space");
        assert_eq!(glyphs_for_shortcut("Alt+CmdOrCtrl+E"), "⌥⌘E");
        assert_eq!(glyphs_for_shortcut("Ctrl+Alt+Shift+Cmd+A"), "⌃⌥⇧⌘A");
    }

    #[test]
    fn glyphs_render_named_keys() {
        assert_eq!(glyphs_for_shortcut("F5"), "F5");
        assert_eq!(glyphs_for_shortcut("Enter"), "⏎");
        assert_eq!(glyphs_for_shortcut("Escape"), "⎋");
    }

    #[test]
    fn glyphs_render_special_bindings() {
        assert_eq!(glyphs_for_shortcut("CapsLock"), "⇪");
        assert_eq!(glyphs_for_shortcut("caps-lock"), "⇪");
        assert_eq!(glyphs_for_shortcut("Eject"), "⏏");
    }

    #[test]
    fn is_capslock_token_matches_aliases() {
        assert!(is_capslock_token("CapsLock"));
        assert!(is_capslock_token("caps_lock"));
        assert!(is_capslock_token("caps-lock"));
        assert!(is_capslock_token("  CAPSLOCK  "));
        assert!(!is_capslock_token("Eject"));
        assert!(!is_capslock_token("CmdOrCtrl+Shift+Space"));
    }

    #[test]
    fn effective_mode_forces_hold_for_capslock() {
        let s = Settings {
            hotkey: "CapsLock".into(),
            trigger_mode: TriggerMode::Tap,
            ..Settings::default()
        };
        assert_eq!(effective_trigger_mode(&s), TriggerMode::Hold);
        // Stored mode is untouched (the override is runtime-only).
        assert_eq!(s.trigger_mode, TriggerMode::Tap);
    }

    #[test]
    fn parse_rejects_empty_and_whitespace_hotkey() {
        // The validation that apply_settings runs lives on
        // `crate::hotkey::parse`. Pin both ends — empty rejected,
        // whitespace rejected — so a future refactor can't silently
        // re-open the "next launch bricks" footgun.
        assert!(crate::hotkey::parse("").is_err());
        assert!(crate::hotkey::parse("   ").is_err());
        // And the canonical happy paths still pass.
        assert!(crate::hotkey::parse("CmdOrCtrl+Shift+Space").is_ok());
        assert!(crate::hotkey::parse("F5").is_ok());
        assert!(crate::hotkey::parse("CapsLock").is_ok());
    }

    #[test]
    fn effective_mode_passes_through_for_other_bindings() {
        let mut s = Settings {
            hotkey: "F5".into(),
            trigger_mode: TriggerMode::Hold,
            ..Settings::default()
        };
        assert_eq!(effective_trigger_mode(&s), TriggerMode::Hold);
        s.trigger_mode = TriggerMode::Tap;
        assert_eq!(effective_trigger_mode(&s), TriggerMode::Tap);
        s.trigger_mode = TriggerMode::TapFast;
        assert_eq!(effective_trigger_mode(&s), TriggerMode::TapFast);
    }

    /// A worker that starts with buckets but fails their warm-up must end up
    /// as a warmed 15 s-only worker, not an error the caller turns into the
    /// setup error.
    #[test]
    fn a_bucket_failing_its_warm_up_falls_back_to_the_15_s_encoder() {
        let mut started = Vec::new();
        let mut warmed = Vec::new();
        let (worker, buckets) = start_resident(
            vec![2, 5, 8],
            |buckets| {
                started.push(buckets.to_vec());
                Ok(started.len())
            },
            |worker, buckets| {
                warmed.push((*worker, buckets.to_vec()));
                if buckets.is_empty() {
                    Ok(())
                } else {
                    anyhow::bail!("prediction failed on the 5 s bucket")
                }
            },
        )
        .unwrap();

        assert_eq!((worker, buckets), (2, vec![]));
        assert_eq!(started, [vec![2, 5, 8], vec![]]);
        assert_eq!(warmed, [(1, vec![2, 5, 8]), (2, vec![])]);
    }

    #[test]
    fn a_worker_that_warms_keeps_its_buckets_and_a_15_s_failure_is_an_error() {
        let (worker, buckets) =
            start_resident(vec![2, 5, 8], |_| Ok("worker"), |_, _| Ok(())).unwrap();
        assert_eq!((worker, buckets), ("worker", vec![2, 5, 8]));

        let mut attempts = 0;
        let error = start_resident(
            Vec::new(),
            |_| {
                attempts += 1;
                Ok(())
            },
            |(), _| anyhow::bail!("15 s encoder failed"),
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "15 s encoder failed");
        assert_eq!(attempts, 1);
    }

    #[test]
    fn a_reload_after_the_profile_is_removed_keeps_every_launch_tuning_choice() {
        use crate::asr_tuning::{self, HardwareFingerprint};
        use crate::coreml_worker::CoreMlComputeUnits;

        let dir = tempfile::tempdir().unwrap();
        let settings = SettingsStore::with_data_root(dir.path()).unwrap();
        let profile = asr_tuning::tests::tuned_profile(
            HardwareFingerprint::current().unwrap(),
            &model_fetch::coreml_artifact_digest(),
        );
        let path = settings.asr_tuning_profile_path();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        asr_tuning::save(&path, &profile).unwrap();

        let app = App::new(settings);
        assert!(app.tuning.window_plan.tuned);
        assert_ne!(app.tuning.window_plan.hold_window_seconds, 6.0);

        // Removed while the app runs, then a vocabulary edit rebuilds the worker.
        std::fs::remove_file(&path).unwrap();
        let (config, _) = optimized_worker_config(&app.tuning, dir.path()).unwrap();
        assert_eq!(config.short_compute_units, CoreMlComputeUnits::CpuAndGpu);
        assert_eq!(config.long_compute_units, CoreMlComputeUnits::CpuAndGpu);
    }

    #[test]
    fn announcing_idle_drains_a_reload_deferred_while_busy() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        app.fsm.set_state(DictationState::Idle);
        assert!(matches!(
            app.fsm.on_press_tap(),
            TapPressOutcome::ClaimedListening
        ));
        assert!(!app.fsm.claim_model_reload_or_defer());
        app.announce_state(DictationState::Listening);

        // A cancelled or silent session goes Listening -> Idle without
        // transcribing; announcing Idle is where the request is taken.
        let _ = app
            .fsm
            .finish_session_checked(DictationState::Idle, DictationState::Idle);
        app.announce_state(DictationState::Idle);
        assert!(
            !app.fsm.take_deferred_reload(),
            "deferred reload stranded at Idle"
        );
    }

    #[test]
    fn background_worker_panic_does_not_reset_active_dictation_fsm() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        app.fsm.set_state(DictationState::Idle);
        assert!(matches!(
            app.fsm.on_press_tap(),
            TapPressOutcome::ClaimedListening
        ));
        assert!(matches!(
            app.fsm.on_press_tap(),
            TapPressOutcome::QueuedCancel
        ));

        app.spawn_supervised("encoder-buckets", WorkerPanicPolicy::BackgroundOnly, |_| {
            panic!("synthetic encoder-bucket panic");
        })
        .join()
        .expect("supervised thread catches panic");

        assert_eq!(
            app.fsm.state(),
            DictationState::Listening,
            "background encoder-buckets panic must not reset an active Listening FSM"
        );
        let (session, signals) = crate::streamer::Session::test_stub();
        assert_eq!(
            app.fsm.install_session(session),
            InstallOutcome::Installed(Some(crate::dictation_fsm::TerminateKind::Cancel))
        );
        assert!(matches!(
            signals.recv_timeout(std::time::Duration::from_secs(1)),
            Ok(crate::streamer::TestSessionSignal::Cancel)
        ));
    }

    #[test]
    fn dictation_worker_panic_resets_active_dictation_fsm() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        app.fsm.set_state(DictationState::Idle);
        assert!(matches!(
            app.fsm.on_press_tap(),
            TapPressOutcome::ClaimedListening
        ));
        assert!(matches!(
            app.fsm.on_press_tap(),
            TapPressOutcome::QueuedCancel
        ));

        app.spawn_supervised(
            "session-starter",
            WorkerPanicPolicy::ResetDictationFsm,
            |_| {
                panic!("synthetic session-starter panic");
            },
        )
        .join()
        .expect("supervised thread catches panic");

        assert_eq!(
            app.fsm.state(),
            DictationState::ModelLoading,
            "pipeline worker panic must recover the dictation FSM back to resting state"
        );
    }

    #[test]
    fn menu_stop_finalizes_tap_mode_session_instead_of_cancelling() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        // Default settings use Tap mode.
        assert_eq!(app.settings.load().trigger_mode, TriggerMode::Tap);
        app.fsm.set_state(DictationState::Idle);
        assert!(matches!(
            app.fsm.on_press_tap(),
            TapPressOutcome::ClaimedListening
        ));
        let (session, signals) = crate::streamer::Session::test_stub();
        assert_eq!(
            app.fsm.install_session(session),
            InstallOutcome::Installed(None)
        );

        app.on_menu_stop();
        assert!(matches!(
            signals.recv_timeout(std::time::Duration::from_secs(1)),
            Ok(crate::streamer::TestSessionSignal::Finalize)
        ));
    }

    #[test]
    fn capslock_press_toggles_by_actual_fsm_state_and_ignores_busy() {
        let dir = tempfile::tempdir().unwrap();
        let store = SettingsStore::with_data_root(dir.path()).unwrap();
        let mut s = store.load();
        s.hotkey = "CapsLock".to_string();
        store.save(&s).unwrap();
        let app = Arc::new(App::new(store));

        // While Transcribing, Caps Lock must be ignored (no state change).
        app.fsm.set_state(DictationState::Transcribing);
        app.on_hotkey_press();
        assert_eq!(app.fsm.state(), DictationState::Transcribing);

        // While Listening, Caps Lock finalizes the live session directly.
        app.fsm.set_state(DictationState::Idle);
        assert!(matches!(
            app.fsm.on_press_hold(),
            HoldPressOutcome::ClaimedListening
        ));
        let (session, signals) = crate::streamer::Session::test_stub();
        assert_eq!(
            app.fsm.install_session(session),
            InstallOutcome::Installed(None)
        );
        app.on_hotkey_press();
        assert!(matches!(
            signals.recv_timeout(std::time::Duration::from_secs(1)),
            Ok(crate::streamer::TestSessionSignal::Finalize)
        ));
    }

    #[test]
    fn rewrite_model_validation_accepts_provider_slash_model_and_rejects_malformed() {
        assert_eq!(
            validate_rewrite_settings("", "").unwrap(),
            (String::new(), String::new())
        );
        assert_eq!(
            validate_rewrite_settings("  zai-coding-plan/glm-5.3-flash  ", " low ").unwrap(),
            (
                "zai-coding-plan/glm-5.3-flash".to_string(),
                "low".to_string()
            )
        );
        assert!(validate_rewrite_settings("glm-5.3-flash", "").is_err());
        assert!(validate_rewrite_settings("/glm-5.3-flash", "").is_err());
        assert!(validate_rewrite_settings("provider/", "").is_err());
        assert!(validate_rewrite_settings("a/b\nc/d", "").is_err());
        assert!(validate_rewrite_settings("a/b", "low\nhigh").is_err());
        assert!(validate_rewrite_settings("a /b", "").is_err());
    }

    #[test]
    fn k4_mode_change_mid_session_pins_release_semantics_to_starting_mode() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));

        // Case 1: Hold started -> user saves Tap before release -> release still finalizes.
        let mut s = app.settings.load();
        s.trigger_mode = TriggerMode::Hold;
        app.settings.save(&s).unwrap();
        app.fsm.set_state(DictationState::Idle);
        assert!(matches!(
            app.fsm.on_press_hold(),
            HoldPressOutcome::ClaimedListening
        ));
        s.trigger_mode = TriggerMode::Tap;
        app.apply_settings(&s).unwrap();
        app.on_hotkey_release();
        let (session, signals) = crate::streamer::Session::test_stub();
        assert_eq!(
            app.fsm.install_session(session),
            InstallOutcome::Installed(Some(crate::dictation_fsm::TerminateKind::Finalize))
        );
        assert!(matches!(
            signals.recv_timeout(std::time::Duration::from_secs(1)),
            Ok(crate::streamer::TestSessionSignal::Finalize)
        ));
        let _ = app
            .fsm
            .finish_session_checked(DictationState::Idle, DictationState::Idle);

        // Case 2: Tap started -> user saves Hold before release -> release is ignored.
        assert!(matches!(
            app.fsm.on_press_tap(),
            TapPressOutcome::ClaimedListening
        ));
        s.trigger_mode = TriggerMode::Hold;
        app.apply_settings(&s).unwrap();
        app.on_hotkey_release();
        let (session2, _signals2) = crate::streamer::Session::test_stub();
        assert_eq!(
            app.fsm.install_session(session2),
            InstallOutcome::Installed(None),
            "Tap session must ignore key-up even after switching settings to Hold"
        );
    }

    #[test]
    fn c6_late_cancel_latch_vetoes_speech_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        app.fsm.set_state(DictationState::Idle);
        assert!(matches!(
            app.fsm.on_press_tap(),
            TapPressOutcome::ClaimedListening
        ));
        let (session, _signals) = crate::streamer::Session::test_stub();
        assert_eq!(
            app.fsm.install_session(session),
            InstallOutcome::Installed(None)
        );
        // Second tap cancels live, latching cancellation in the FSM.
        assert!(matches!(
            app.fsm.on_press_tap(),
            TapPressOutcome::CancelledLive
        ));
        // Even if the watcher already queued Outcome::Speech, finish_session_checked vetoes it.
        let verdict = app
            .fsm
            .finish_session_checked(DictationState::Transcribing, DictationState::Idle);
        assert_eq!(verdict, SessionFinishVerdict::Cancelled);
        assert_eq!(app.fsm.state(), DictationState::Idle);
    }
}
