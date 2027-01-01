//! Top-level coordinator. Owns the recogniser, the active dictation session,
//! the settings store, and the menubar/hotkey wiring. Talks to AppKit only
//! through `crate::menubar` and `crate::settings_ui`; everything else is
//! plain Rust.
//!
//! There is exactly one `App` per process. It lives behind an `Arc` inside
//! the `AppHandle` global so the AppKit menu-action selectors (which can't
//! carry Rust state through the Objective-C runtime) can reach back into it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Duration;

use parking_lot::Mutex;

use crate::asr::Asr;
use crate::asr_tuning::{TuningProfile, WindowPlan};
use crate::ax_paste::{DeliveryError, FocusTarget, ProtectionStatus};
use crate::coreml_worker::{load_coreml_worker, CoreMlWorkerConfig, VocabularyLoadError};
use crate::dictation_fsm::{
    ActiveSessionMode, DictationFsm, PressOutcome, SessionFinishVerdict,
};
use crate::hotkey::{HotkeyHandle, PressTrigger};
use crate::hud;
use crate::menubar;
use crate::model_fetch::{self, Progress};
use crate::performance::PhaseTimer;
use crate::recognizer_fsm::{LoadedRecognizer, RecognizerFsm, ReloadCheck};
use crate::settings::{Settings, SettingsStore, TriggerMode};
use crate::streamer::{self, Mode as StreamerMode, Outcome, OutcomeRx, StartFailureStage, StartStageError};
use crate::vocabulary::VocabFingerprint;
use crate::{paste, rewrite, warmup};

pub use crate::dictation_fsm::DictationState;

#[derive(Clone, Debug, Eq, PartialEq)]
struct PendingRescue {
    id: u64,
    text: String,
}

#[derive(Default)]
struct RescueState {
    next_id: u64,
    pending: Option<PendingRescue>,
}

pub struct App {
    /// State machine that owns the (state, session, pending_terminate, veto,
    /// session_gen) tuple atomically. See `crate::dictation_fsm`.
    pub fsm: DictationFsm,
    pub settings: SettingsStore,
    /// Single-lock state machine owning the active recogniser, loaded inputs,
    /// loaded encoder buckets, loaded vocabulary snapshot, approved encoder
    /// buckets, save generation, and failure cooldown atomically.
    recognizer: RecognizerFsm<Arc<Asr>, BuildInputs>,
    /// Lives for the program's lifetime; held here so the Settings UI can
    /// rebind it after the user records a new hotkey combo.
    pub hotkey: Mutex<Option<HotkeyHandle>>,
    /// True once the live AppKit runtime attempted global hotkey registration.
    /// When `hotkey` is still `None` (initial startup registration failed),
    /// `apply_settings` retries registration on the main thread and rolls back
    /// the save on failure instead of silently accepting an unbacked shortcut.
    hotkey_runtime_active: AtomicBool,
    /// Versioned unsent transcript retained in volatile memory when delivery
    /// cannot auto-copy (clipboard unavailable, unverified target, or secure
    /// input interrupting mid-delivery), exposed via Retry Copy / Discard.
    rescue: Mutex<RescueState>,
    /// Serializes clipboard writes off the FSM and rescue locks so concurrent
    /// Retry Copy and delivery rescue cannot interleave pasteboard writes.
    clipboard_io: Mutex<()>,
    /// The tuning profile read at launch, and the buckets to keep and the
    /// Hold window it chose (every bucket and 6 s without one; kata 4s2q).
    tuning: RuntimeTuning,
    /// Wakes the Neural Engine at hotkey-down so the endpoint decode does not
    /// pay its idle re-wake. See `warmup::EnginePrimer`.
    engine_primer: warmup::EnginePrimer,
}

/// The inputs a recogniser was built from. Two recognisers with equal
/// `BuildInputs` decode identically, which is the whole point — it's the
/// comparison that decides whether a rebuild is needed.
#[derive(Clone, Debug, PartialEq)]
struct BuildInputs {
    vocab: VocabFingerprint,
    score: f32,
    /// `App::approved_encoder_buckets` when the build started; the build
    /// loads those of them that verify on disk.
    encoder_buckets: Vec<u32>,
}

impl BuildInputs {
    fn sample(settings: &SettingsStore, encoder_buckets: Vec<u32>) -> Self {
        let path = settings.vocabulary_path();
        let vocab = match crate::vocabulary::read_terms_with_fingerprint(&path) {
            Ok((fp, _)) => fp,
            Err(_) => VocabFingerprint::Unreadable,
        };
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
    /// Dictation pipeline worker owning `session_gen`: panicking resets the
    /// FSM ONLY if `session_gen` still owns the pipeline so a stale session-1
    /// panic can never retire session 2 (Finding R).
    ResetSession(u64),
    /// Recogniser reload worker for attempt `reload_id`: panicking aborts
    /// reload state and resets `ModelLoading` ONLY if `reload_id` still matches
    /// the active reload (Finding R).
    ResetModelReload(u64),
    /// Auxiliary background worker (e.g. encoder bucket prewarm, protection
    /// monitor): log the panic without disturbing an active dictation session.
    BackgroundOnly,
}

/// External OpenCode rewrite is permitted ONLY when BOTH the capture-time
/// focus target AND the live pre-delivery destination are positively verified
/// as `ProtectionStatus::VerifiedOrdinary` (Finding G).
fn should_run_external_rewrite(
    capture_protection: ProtectionStatus,
    pre_delivery_status: ProtectionStatus,
    rewrite_enabled: bool,
) -> bool {
    rewrite_enabled
        && capture_protection == ProtectionStatus::VerifiedOrdinary
        && pre_delivery_status == ProtectionStatus::VerifiedOrdinary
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
            recognizer: RecognizerFsm::new(),
            hotkey: Mutex::new(None),
            hotkey_runtime_active: AtomicBool::new(false),
            rescue: Mutex::new(RescueState::default()),
            clipboard_io: Mutex::new(()),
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
        let Some(asr) = self.recognizer.active_asr() else {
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
        let settings = self.settings.load();
        let trigger_mode = effective_trigger_mode(&settings);
        let mode = if is_capslock_token(&settings.hotkey) {
            ActiveSessionMode::CapsLock
        } else {
            match trigger_mode {
                TriggerMode::Tap | TriggerMode::TapFast => ActiveSessionMode::Tap,
                TriggerMode::Hold => ActiveSessionMode::Hold,
            }
        };
        self.on_hotkey_press_with_trigger(PressTrigger {
            latch_id: None,
            mode,
            trigger_mode,
            capslock_completion_gen: None,
        });
    }

    /// Hotkey-press edge carrying an atomic [`PressTrigger`] snapshotted under
    /// `HotkeyLatchFsm`'s lock at the exact moment the physical key matched,
    /// so a concurrent Settings rebind can never misclassify the starting mode
    /// or drop an active Caps Lock session's completion gesture.
    pub fn on_hotkey_press_with_trigger(self: &Arc<Self>, trigger: PressTrigger) {
        let release_unclaimed = |app: &Arc<Self>| {
            if let Some(id) = trigger.latch_id {
                if let Some(handle) = app.hotkey.lock().as_ref() {
                    handle.release_unclaimed_latch(id);
                }
            }
        };

        // Active Caps Lock completion edge survives mid-session rebinds.
        if let Some(active_gen) = trigger.capslock_completion_gen {
            let _ = self.fsm.finalize_capslock_for(active_gen);
            return;
        }

        // Reject starting a fresh dictation while macOS Secure Keyboard Entry
        // or `AXSecureTextField` is active, while still allowing a live
        // Listening session to stop or cancel cleanly.
        if self.fsm.state() == DictationState::Idle
            && crate::ax_paste::is_protected_input_active()
        {
            release_unclaimed(self);
            log::warn!("hotkey start rejected: protected input is active");
            menubar::set_notice("Secure input active — dictation withheld");
            return;
        }

        let outcome = self.fsm.on_press_for_mode(trigger.mode);
        if outcome.primes_engine() {
            self.prime_engine();
        }
        match outcome {
            PressOutcome::ClaimedListening {
                session_gen,
                mode,
                ui_seq,
            } => {
                if let Some(handle) = self.hotkey.lock().as_ref() {
                    if let Some(id) = trigger.latch_id {
                        handle.bind_latch_to_session(id, session_gen);
                    }
                    if mode == ActiveSessionMode::CapsLock {
                        handle.bind_capslock_session(session_gen);
                    }
                }
                if self.rescue.lock().pending.is_none() {
                    menubar::clear_notice();
                }
                self.announce_state_seq(DictationState::Listening, ui_seq, None);
                let (streamer_mode, policy) = match mode {
                    ActiveSessionMode::Tap => (
                        StreamerMode::VadAutoStop,
                        trigger.trigger_mode.endpoint_policy(),
                    ),
                    ActiveSessionMode::Hold | ActiveSessionMode::CapsLock => {
                        (StreamerMode::Manual, TriggerMode::Hold.endpoint_policy())
                    }
                };
                self.start_session(session_gen, streamer_mode, policy);
            }
            PressOutcome::CancelledLive
            | PressOutcome::QueuedCancel
            | PressOutcome::FinalisedLive
            | PressOutcome::QueuedFinalize => {
                release_unclaimed(self);
            }
            PressOutcome::Ignored(state) => {
                release_unclaimed(self);
                log::debug!("hotkey press ignored from state {state:?}");
            }
        }
    }

    /// Hotkey-release edge. Finalizes ONLY if the currently listening session
    /// was started in Hold mode and matches `owner_gen` (if provided).
    pub fn on_hotkey_release_for(self: &Arc<Self>, owner_gen: Option<u64>) {
        let _ = self.fsm.on_release_active_hold_for(owner_gen);
    }

    pub fn on_hotkey_release(self: &Arc<Self>) {
        self.on_hotkey_release_for(None);
    }

    /// Menu-bar "Stop Dictation" action: finalize and transcribe captured
    /// speech in EVERY mode (Tap, Tap Fast, Hold, Caps Lock), rather than
    /// cancelling and discarding Tap audio.
    pub fn on_menu_stop(self: &Arc<Self>) {
        let _ = self.fsm.on_release_hold();
    }

    /// Retry writing the last unsent transcript to the clipboard using its
    /// versioned rescue ID so completing an older Retry Copy can never erase a
    /// newer failed transcript. Rechecks protection INSIDE `self.clipboard_io`
    /// right before writing (Finding G).
    pub fn retry_copy_pending_transcript(&self) {
        self.retry_copy_pending_transcript_with(
            crate::ax_paste::is_protected_input_active,
            crate::clipboard::put,
        );
    }

    fn retry_copy_pending_transcript_with<P, F>(&self, is_protected: P, write_clipboard: F)
    where
        P: FnOnce() -> bool,
        F: FnOnce(&str) -> anyhow::Result<()>,
    {
        let Some(snapshot) = self.rescue.lock().pending.clone() else {
            menubar::set_retry_copy_available(false);
            return;
        };
        enum RetryOutcome {
            Protected,
            Copied,
            Failed(anyhow::Error),
        }
        let outcome = {
            let _io_guard = self.clipboard_io.lock();
            if is_protected() {
                RetryOutcome::Protected
            } else {
                match write_clipboard(&snapshot.text) {
                    Ok(()) => RetryOutcome::Copied,
                    Err(e) => RetryOutcome::Failed(e),
                }
            }
        };
        match outcome {
            RetryOutcome::Protected => {
                menubar::set_notice(
                    "Secure input active — retry copy after leaving password field",
                );
            }
            RetryOutcome::Copied => {
                if self.clear_pending_rescue_if(Some(snapshot.id)) {
                    menubar::set_notice("Transcript copied to clipboard (⌘V)");
                }
            }
            RetryOutcome::Failed(e) => {
                log::error!("retry clipboard copy failed: {e:#}");
                menubar::set_notice("Clipboard still unavailable — try Retry Copy again");
            }
        }
    }

    /// Explicitly discard a pending unsent transcript retained in memory.
    pub fn discard_pending_rescue(&self) {
        let _ = self.clear_pending_rescue_if(None);
        menubar::clear_notice();
    }

    fn set_pending_rescue(&self, text: String) -> u64 {
        let mut rescue = self.rescue.lock();
        rescue.next_id = rescue.next_id.wrapping_add(1).max(1);
        let id = rescue.next_id;
        rescue.pending = Some(PendingRescue { id, text });
        menubar::set_retry_copy_available(true);
        id
    }

    fn clear_pending_rescue_if(&self, expected_id: Option<u64>) -> bool {
        let mut rescue = self.rescue.lock();
        let should_clear = match (expected_id, &rescue.pending) {
            (None, _) => true,
            (Some(id), Some(cur)) => cur.id == id,
            (Some(_), None) => false,
        };
        if should_clear {
            rescue.pending = None;
            menubar::set_retry_copy_available(false);
            true
        } else {
            menubar::set_retry_copy_available(rescue.pending.is_some());
            false
        }
    }

    fn handle_delivery_error_for_capture(
        &self,
        capture_protection: ProtectionStatus,
        err: DeliveryError,
    ) {
        self.handle_delivery_error_with(
            capture_protection,
            err,
            crate::ax_paste::current_protection_status,
            crate::clipboard::put,
        );
    }

    fn handle_delivery_error_with<P, C>(
        &self,
        capture_protection: ProtectionStatus,
        err: DeliveryError,
        check_protection: P,
        write_clipboard: C,
    ) where
        P: FnOnce() -> ProtectionStatus,
        C: FnOnce(&str) -> anyhow::Result<()>,
    {
        log::error!("deliver failed: {err}");
        let Some(private_suffix) = err.private_rescue_suffix() else {
            menubar::set_notice(err.user_notice());
            return;
        };

        // Automatic clipboard copy is permitted ONLY when:
        // 1. Capture itself was verified `VerifiedOrdinary`,
        // 2. The delivery error is clipboard-eligible, AND
        // 3. Live destination protection is positively re-verified as
        //    `ProtectionStatus::VerifiedOrdinary` INSIDE `self.clipboard_io`
        //    right before writing to the pasteboard (Finding G).
        if capture_protection != ProtectionStatus::VerifiedOrdinary
            || err.unsent_for_clipboard().is_none()
        {
            self.set_pending_rescue(private_suffix.to_string());
            let notice = match err {
                DeliveryError::SecureInput { .. } | DeliveryError::UnverifiedTarget { .. } => {
                    err.user_notice()
                }
                _ => "Destination unverified — use Retry Copy in menu",
            };
            menubar::set_notice(notice);
            return;
        }

        enum ClipboardCommitOutcome {
            Aborted,
            BlockedByProtection(ProtectionStatus),
            Copied,
            Failed(anyhow::Error),
        }
        let commit_outcome = {
            let _io_guard = self.clipboard_io.lock();
            if crate::ax_paste::is_app_terminating() {
                ClipboardCommitOutcome::Aborted
            } else {
                let live_status = check_protection();
                if crate::ax_paste::is_app_terminating() {
                    ClipboardCommitOutcome::Aborted
                } else if live_status != ProtectionStatus::VerifiedOrdinary {
                    ClipboardCommitOutcome::BlockedByProtection(live_status)
                } else {
                    match write_clipboard(private_suffix) {
                        Ok(()) => ClipboardCommitOutcome::Copied,
                        Err(e) => ClipboardCommitOutcome::Failed(e),
                    }
                }
            }
        };

        match commit_outcome {
            ClipboardCommitOutcome::Aborted => {
                log::warn!("clipboard rescue aborted: app terminating");
            }
            ClipboardCommitOutcome::BlockedByProtection(status) => {
                self.set_pending_rescue(private_suffix.to_string());
                let notice = if status == ProtectionStatus::Protected {
                    "Secure input active — use Retry Copy after leaving password field"
                } else {
                    "Destination unverified — use Retry Copy in menu"
                };
                menubar::set_notice(notice);
            }
            ClipboardCommitOutcome::Copied => {
                // Leave any older retained private transcript untouched — an
                // independent auto-clipboard rescue must not destroy an older
                // uncopied transcript.
                menubar::set_notice(err.user_notice());
            }
            ClipboardCommitOutcome::Failed(e) => {
                log::error!("clipboard rescue also failed: {e:#}");
                self.set_pending_rescue(private_suffix.to_string());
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
        session_gen: u64,
        mode: StreamerMode,
        endpoint_policy: crate::endpointing::EndpointPolicy,
    ) {
        let next = self.resting_state();
        if matches!(next, DictationState::ModelLoading) {
            log::warn!("hotkey ignored: model still loading");
            if let Some(seq) = self.fsm.abort_starter_for(session_gen, next) {
                self.announce_state_seq(next, seq, Some(session_gen));
            }
            return;
        }
        let vad_path = self.settings.vad_path();
        let hold_windows = self.tuning.window_plan.hold_windows(
            self.recognizer.loaded_buckets().as_deref(),
            self.settings.load().hold_windows_enabled,
        );
        // Independent 3-state protection + focused-element monitor runs from
        // session claim through the entire Listening phase — even while
        // mic/VAD setup or blocking ASR executes — latching SecureInterrupted
        // for `session_gen` immediately and recording the verified pre-release
        // AX element so async endpoint enrichment rejects same-PID field swaps.
        let monitor_handles = self.fsm.active_session_handles(session_gen);
        self.spawn_supervised(
            "protection-monitor",
            WorkerPanicPolicy::BackgroundOnly,
            move |app| {
                while app.fsm.active_session_gen() == Some(session_gen) {
                    if monitor_handles
                        .as_ref()
                        .is_some_and(|(cutoff, _)| cutoff.is_frozen())
                    {
                        break;
                    }
                    let (status, observed) = crate::ax_paste::probe_protection_and_element(0.02);
                    match status {
                        ProtectionStatus::Protected => {
                            if app.fsm.cancel_for_secure_input_for(Some(session_gen)) {
                                log::warn!(
                                    "protection-monitor: protected input detected; interrupted session {session_gen}"
                                );
                            }
                            break;
                        }
                        ProtectionStatus::VerifiedOrdinary => {
                            if let Some((_, slot)) = monitor_handles.as_ref() {
                                if let Some(obs) = observed {
                                    slot.record_observed_field(session_gen, obs);
                                } else {
                                    slot.clear_observed_field(session_gen);
                                }
                            }
                        }
                        ProtectionStatus::Unknown => {
                            if let Some((_, slot)) = monitor_handles.as_ref() {
                                slot.clear_observed_field(session_gen);
                            }
                        }
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            },
        );
        self.spawn_supervised(
            "session-starter",
            WorkerPanicPolicy::ResetSession(session_gen),
            move |app| {
                app.start_session_blocking(
                    session_gen,
                    mode,
                    endpoint_policy,
                    vad_path,
                    hold_windows,
                );
            },
        );
    }

    fn start_session_blocking(
        self: Arc<Self>,
        session_gen: u64,
        mode: StreamerMode,
        endpoint_policy: crate::endpointing::EndpointPolicy,
        vad_path: std::path::PathBuf,
        hold_windows: crate::windows::HoldWindowConfig,
    ) {
        let Some(asr) = self.recognizer.active_asr() else {
            log::error!("start session failed: recognizer unavailable");
            let next = self.resting_state();
            if let Some(seq) = self.fsm.abort_starter_for(session_gen, next) {
                self.announce_state_seq(next, seq, Some(session_gen));
            }
            return;
        };
        let Some((cutoff, endpoint_target)) = self.fsm.active_session_handles(session_gen) else {
            log::warn!("dropping stale session start: FSM left Listening({session_gen})");
            return;
        };
        let (initial_status, initial_field) = crate::ax_paste::probe_protection_and_element(0.02);
        match initial_status {
            ProtectionStatus::Protected => {
                let _ = self.fsm.cancel_for_secure_input_for(Some(session_gen));
                let next = self.resting_state();
                if let Some(seq) = self.fsm.abort_starter_for(session_gen, next) {
                    self.announce_state_seq(next, seq, Some(session_gen));
                }
                menubar::set_notice("Secure input active — dictation withheld");
                return;
            }
            ProtectionStatus::VerifiedOrdinary => {
                if let Some(obs) = initial_field {
                    endpoint_target.record_observed_field(session_gen, obs);
                }
            }
            ProtectionStatus::Unknown => {}
        }
        let (session, outcome_rx) = match streamer::start_with_handles(
            &vad_path,
            mode,
            asr,
            endpoint_policy,
            hold_windows,
            cutoff,
            endpoint_target,
        ) {
            Ok(pair) => pair,
            Err(e) => {
                log::error!("start session failed: {e:#}");
                let notice = match e.downcast_ref::<StartStageError>().map(|s| s.stage) {
                    Some(StartFailureStage::Vad) => "Could not load speech detector — try again",
                    Some(StartFailureStage::WatcherSpawn) => {
                        "Could not start recording worker — try again"
                    }
                    Some(StartFailureStage::Microphone) | None => {
                        "Could not start microphone — check permissions"
                    }
                };
                let next = self.resting_state();
                if let Some(seq) = self.fsm.abort_starter_for(session_gen, next) {
                    self.announce_state_seq(next, seq, Some(session_gen));
                }
                menubar::set_notice(notice);
                return;
            }
        };

        match self.fsm.install_session_for(Some(session_gen), session) {
            crate::dictation_fsm::InstallOutcome::Installed(_) => {}
            crate::dictation_fsm::InstallOutcome::Rejected(state) => {
                log::warn!("dropping stale dictation session: FSM is {state:?}, not Listening({session_gen})");
                return;
            }
        }

        self.spawn_supervised(
            "session-watcher",
            WorkerPanicPolicy::ResetSession(session_gen),
            move |app| {
                let OutcomeRx(rx) = outcome_rx;
                let outcome = rx.recv().ok();

                let resting = app.resting_state();
                let speech_target = match &outcome {
                    Some(Outcome::Speech { .. }) => DictationState::Transcribing,
                    _ => resting,
                };
                let Some((verdict, final_state, ui_seq)) = app
                    .fsm
                    .finish_session_checked_for(session_gen, speech_target, resting)
                else {
                    log::warn!(
                        "dropping stale outcome for superseded session {session_gen}"
                    );
                    return;
                };
                app.announce_state_seq(final_state, ui_seq, Some(session_gen));

                match verdict {
                    SessionFinishVerdict::Cancelled => {
                        log::info!("late cancel vetoed session outcome");
                        return;
                    }
                    SessionFinishVerdict::SecureInterrupted => {
                        log::warn!("protected input interrupted active dictation session");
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
                        // Discard protected captures outright without rewrite,
                        // clipboard rescue, or private pending retention.
                        if focus_target
                            .as_ref()
                            .is_some_and(|t| t.protection == ProtectionStatus::Protected)
                        {
                            log::warn!("endpoint focus target was protected; discarding speech");
                            menubar::set_notice("Secure input active — dictation withheld");
                            app.on_session_finished(session_gen);
                            return;
                        }
                        app.transcribe_and_paste(
                            session_gen,
                            samples,
                            sample_rate,
                            early_transcript,
                            focus_target.map(|t| *t),
                            *timer,
                        );
                    }
                    Some(Outcome::Cancelled) => {}
                    Some(Outcome::SecureInterrupted) => {
                        log::warn!("capture interrupted by protected input");
                        menubar::set_notice("Secure input active — dictation withheld");
                    }
                    Some(Outcome::NoSpeech) => {
                        log::info!("VAD heard nothing; aborting session");
                    }
                    Some(Outcome::Error(e)) => {
                        log::error!("session error: {e:#}");
                        menubar::set_notice(&format!("Recording error: {e}"));
                    }
                    None => {
                        log::error!("session watcher exited without sending an outcome");
                        menubar::set_notice("Recording stopped unexpectedly — try again");
                    }
                }
            },
        );
    }

    fn transcribe_and_paste(
        self: &Arc<Self>,
        session_gen: u64,
        samples: Vec<f32>,
        sample_rate: u32,
        early_transcript: Option<String>,
        focus_target: Option<FocusTarget>,
        timer: PhaseTimer,
    ) {
        self.spawn_supervised(
            "transcribe",
            WorkerPanicPolicy::ResetSession(session_gen),
            move |app| {
                let expected_target = focus_target.clone();
                app.run_post_capture_pipeline(
                    session_gen,
                    &samples,
                    sample_rate,
                    early_transcript,
                    focus_target,
                    timer,
                    move || {
                        crate::ax_paste::current_protection_status_for_target(
                            expected_target.as_ref(),
                        )
                    },
                    || {},
                    rewrite_transcript_guarded,
                    paste::deliver_to_target,
                );
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_post_capture_pipeline<P, H, R, D>(
        self: &Arc<Self>,
        session_gen: u64,
        samples: &[f32],
        sample_rate: u32,
        early_transcript: Option<String>,
        focus_target: Option<FocusTarget>,
        mut timer: PhaseTimer,
        mut query_protection: P,
        mut before_rewrite_dispatch: H,
        mut run_rewrite: R,
        mut deliver: D,
    ) where
        P: FnMut() -> ProtectionStatus,
        H: FnMut(),
        R: FnMut(&str, &Settings, &[String], &mut dyn FnMut() -> bool) -> (String, bool),
        D: FnMut(&str, Option<&FocusTarget>) -> std::result::Result<(), DeliveryError>,
    {
        if self.fsm.current_pipeline_gen() != Some(session_gen) {
            log::warn!("transcribe: session {session_gen} lost ownership before ASR; aborting");
            return;
        }
        let capture_protection = focus_target
            .as_ref()
            .map_or(ProtectionStatus::Unknown, |t| t.protection);
        if capture_protection == ProtectionStatus::Protected {
            log::warn!("transcribe: protected capture target; discarding");
            menubar::set_notice("Secure input active — dictation withheld");
            self.on_session_finished(session_gen);
            return;
        }

        // Capture itself was already verified non-protected at endpoint.
        // Recognize locally so ordinary dictation is never silently
        // lost if the user switches into a password field during ASR;
        // external rewrite and paste are gated below.
        let raw = match early_transcript {
            Some(text) => text,
            None => {
                let Some(asr) = self.recognizer.active_asr() else {
                    log::error!("transcribe: model gone");
                    menubar::set_notice("Recognition unavailable — model not loaded");
                    self.on_session_finished(session_gen);
                    return;
                };
                timer.mark_asr_start();
                let text = match asr.recognize(samples, sample_rate) {
                    Ok(text) => text,
                    Err(e) => {
                        log::error!("recognise failed: {e:#}");
                        menubar::set_notice("Recognition failed — try again");
                        self.on_session_finished(session_gen);
                        return;
                    }
                };
                timer.mark_asr_done();
                text
            }
        };

        if self.fsm.current_pipeline_gen() != Some(session_gen) {
            log::warn!("transcribe: session {session_gen} lost ownership after ASR; aborting");
            return;
        }

        if raw.trim().is_empty() {
            log::info!("transcribe: recognizer returned empty text");
            menubar::set_notice("No text recognized");
            self.on_session_finished(session_gen);
            return;
        }

        // Re-check 3-state protection before sending text to OpenCode
        // rewrite or attempting delivery. If a protected field appeared
        // AFTER ordinary capture finished, skip OpenCode and retain the
        // ordinary transcript privately in RAM (never auto-copying to
        // the clipboard) for explicit Retry Copy once safe.
        let pre_delivery_status = query_protection();
        if pre_delivery_status == ProtectionStatus::Protected {
            log::warn!(
                "transcribe: protected input active before rewrite/delivery; retaining privately"
            );
            self.handle_delivery_error_for_capture(
                capture_protection,
                DeliveryError::SecureInput { unsent: raw },
            );
            self.on_session_finished(session_gen);
            return;
        }

        let settings = self.settings.load();
        let (text, rewrite_fell_back) = if settings.rewrite_enabled {
            // Only send to external rewrite when BOTH capture target
            // AND live destination are verified `VerifiedOrdinary` (Finding G).
            if !should_run_external_rewrite(
                capture_protection,
                pre_delivery_status,
                settings.rewrite_enabled,
            ) {
                log::warn!(
                    "transcribe: capture={capture_protection:?} live={pre_delivery_status:?}; skipping external rewrite"
                );
                (raw, false)
            } else {
                // Ownership check MUST gate rewrite and delivery (Finding R).
                let Some(seq) = self.fsm.enter_rewriting_for(session_gen) else {
                    log::warn!(
                        "transcribe: session {session_gen} lost ownership before rewrite; aborting"
                    );
                    return;
                };
                self.announce_state_seq(DictationState::Rewriting, seq, None);
                let vocab = self.recognizer.loaded_terms();
                before_rewrite_dispatch();
                // Re-verify ownership, shutdown, and live 3-state protection
                // AFTER `announce_state_seq` and `loaded_terms` AND immediately
                // before EVERY external POST (after discovery and before any
                // 404 fallback) so shutdown or focus shift to Protected/Unknown
                // never sends text out (Findings G & R).
                #[derive(Clone, Copy, PartialEq, Eq)]
                enum RewriteRevocation {
                    Aborted,
                    Protected,
                    Unverified,
                }
                let mut revocation: Option<RewriteRevocation> = None;
                let mut authorize_dispatch = || -> bool {
                    if self.fsm.current_pipeline_gen() != Some(session_gen)
                        || crate::ax_paste::is_app_terminating()
                    {
                        revocation = Some(RewriteRevocation::Aborted);
                        return false;
                    }
                    let live = query_protection();
                    if self.fsm.current_pipeline_gen() != Some(session_gen)
                        || crate::ax_paste::is_app_terminating()
                    {
                        revocation = Some(RewriteRevocation::Aborted);
                        return false;
                    }
                    if live == ProtectionStatus::Protected {
                        revocation = Some(RewriteRevocation::Protected);
                        return false;
                    }
                    if !should_run_external_rewrite(
                        capture_protection,
                        live,
                        settings.rewrite_enabled,
                    ) {
                        revocation = Some(RewriteRevocation::Unverified);
                        return false;
                    }
                    true
                };
                let rewrite_result = if authorize_dispatch() {
                    Some(run_rewrite(&raw, &settings, &vocab, &mut authorize_dispatch))
                } else {
                    None
                };
                match revocation {
                    Some(RewriteRevocation::Aborted) => {
                        log::warn!(
                            "transcribe: session {session_gen} lost ownership or app terminating before rewrite POST; aborting"
                        );
                        return;
                    }
                    Some(RewriteRevocation::Protected) => {
                        log::warn!(
                            "transcribe: protected input became active before rewrite POST; retaining privately"
                        );
                        self.handle_delivery_error_for_capture(
                            capture_protection,
                            DeliveryError::SecureInput { unsent: raw },
                        );
                        self.on_session_finished(session_gen);
                        return;
                    }
                    Some(RewriteRevocation::Unverified) => {
                        log::warn!(
                            "transcribe: destination unverified before rewrite POST; skipping external rewrite"
                        );
                        (raw, false)
                    }
                    None => rewrite_result.unwrap_or((raw, false)),
                }
            }
        } else {
            (raw, false)
        };

        if self.fsm.current_pipeline_gen() != Some(session_gen)
            || crate::ax_paste::is_app_terminating()
        {
            log::warn!(
                "transcribe: session {session_gen} lost ownership before delivery; aborting"
            );
            return;
        }
        let result = deliver(&text, focus_target.as_ref());
        timer.mark_paste_done();
        timer.emit();
        match result {
            Ok(()) => {
                // Do NOT clear an older retained private rescue slot:
                // an independent successful dictation must preserve any
                // previous unsent transcript until explicitly retried,
                // discarded, superseded by a new failure, or quit.
                if rewrite_fell_back {
                    menubar::set_notice("Rewrite unavailable — pasted local transcript");
                } else if self.rescue.lock().pending.is_none() {
                    menubar::clear_notice();
                }
            }
            Err(err) => {
                if self.fsm.current_pipeline_gen() != Some(session_gen)
                    || crate::ax_paste::is_app_terminating()
                {
                    log::warn!(
                        "transcribe: session {session_gen} lost ownership or app terminating after delivery error; skipping rescue"
                    );
                    return;
                }
                self.handle_delivery_error_for_capture(capture_protection, err);
            }
        }
        self.on_session_finished(session_gen);
    }

    fn on_session_finished(self: &Arc<Self>, session_gen: u64) {
        let resting = self.resting_state();
        if let Some(seq) = self.fsm.complete_session_for(session_gen, resting) {
            self.announce_state_seq(resting, seq, Some(session_gen));
        }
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
    /// Generation-fenced worker-thread panic recovery: resets the FSM ONLY if
    /// `session_gen` still owns the pipeline, preventing a stale session-1
    /// panic from retiring session 2 (Finding R).
    fn recover_from_session_panic(self: &Arc<Self>, session_gen: u64, source: &str, msg: &str) {
        log::warn!("recovering app state after {source} panic (gen {session_gen}): {msg}");
        let next_state = self.resting_state();
        if let Some(seq) = self.fsm.recover_for_with_seq(session_gen, next_state) {
            self.announce_state_seq(next_state, seq, Some(session_gen));
            menubar::set_notice(&format!("{source} crashed — try again"));
        } else {
            log::info!(
                "ignoring stale {source} panic for superseded session {session_gen}"
            );
        }
    }

    fn recover_from_reload_panic(self: &Arc<Self>, reload_id: u64, source: &str, msg: &str) {
        if !self.recognizer.abort_reload_panic_for(reload_id) {
            log::info!(
                "ignoring stale {source} reload panic for superseded reload {reload_id}: {msg}"
            );
            return;
        }
        log::warn!("recovering recogniser reload {reload_id} after {source} panic: {msg}");
        let next_state = self.resting_state();
        if let Some(seq) = self.fsm.recover_model_loading_with_seq(next_state) {
            self.announce_state_seq(next_state, seq, None);
            menubar::set_notice(&format!("{source} crashed — try again"));
        }
    }

    pub fn set_state(self: &Arc<Self>, new_state: DictationState) {
        if let Some(seq) = self.fsm.set_state_with_seq(new_state) {
            self.announce_state_seq(new_state, seq, None);
        }
    }

    fn resting_state(&self) -> DictationState {
        if self.recognizer.is_ready() {
            DictationState::Idle
        } else {
            DictationState::ModelLoading
        }
    }

    fn announce_state_seq(
        self: &Arc<Self>,
        state: DictationState,
        ui_seq: u64,
        finished_gen: Option<u64>,
    ) {
        self.refresh_menu_seq(ui_seq, state);
        hud::show_state_seq(ui_seq, state);
        if state == DictationState::Idle {
            if let Some(session_gen) = finished_gen {
                if let Some(handle) = self.hotkey.lock().as_ref() {
                    handle.clear_held_for_session(session_gen);
                }
            }
            if self.fsm.take_deferred_reload() {
                self.reload_asr_if_stale();
            }
        }
    }

    /// Spawn a named worker thread whose body runs inside a
    /// `catch_unwind` boundary. Depending on `policy`, panicking either
    /// resets the owning generation / reload state so the hotkey pipeline
    /// unblocks without disturbing newer sessions, or logs only.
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
                        WorkerPanicPolicy::ResetSession(session_gen) => {
                            app_for_panic.recover_from_session_panic(session_gen, name, &msg);
                        }
                        WorkerPanicPolicy::ResetModelReload(reload_id) => {
                            app_for_panic.recover_from_reload_panic(reload_id, name, &msg);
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

    fn refresh_menu_seq(&self, ui_seq: u64, state: DictationState) {
        let asr_ready = self.recognizer.is_ready();
        let s = self.settings.load();
        let shortcut = glyphs_for_shortcut(&s.hotkey);
        let is_capslock = is_capslock_token(&s.hotkey);
        // Show what we'll actually do, not what the user requested. Caps
        // Lock forces Hold-mode semantics (tap-to-start, tap-to-finish)
        // because the OS doesn't surface true press/release events for it.
        let effective_mode = effective_trigger_mode(&s);
        menubar::refresh_seq(
            ui_seq,
            state,
            asr_ready,
            &shortcut,
            effective_mode,
            is_capslock,
        );
    }

    pub fn refresh_menu(&self) {
        let (current, ui_seq) = self.fsm.state_with_seq();
        self.refresh_menu_seq(ui_seq, current);
    }

    /// Install (or retry installing) the global hotkey detector on the main
    /// thread. Marks runtime hotkey enforcement active so later Settings saves
    /// never silently accept a shortcut while no detector exists.
    pub fn register_global_hotkey(
        self: &Arc<Self>,
        spec: &str,
        trigger_mode: TriggerMode,
        mtm: objc2::MainThreadMarker,
    ) -> anyhow::Result<bool> {
        self.hotkey_runtime_active.store(true, Ordering::Release);
        let app_for_press = Arc::clone(self);
        let app_for_release = Arc::clone(self);
        let on_press: crate::hotkey::PressFn = Arc::new(move |trigger| {
            if app_for_press.fsm.state() != DictationState::Idle
                || crate::permissions::ensure_dictation_ready()
            {
                app_for_press.on_hotkey_press_with_trigger(trigger);
            } else if let Some(id) = trigger.latch_id {
                if let Some(handle) = app_for_press.hotkey.lock().as_ref() {
                    handle.release_unclaimed_latch(id);
                }
            }
        });
        let on_release: crate::hotkey::ReleaseFn =
            Arc::new(move |session_gen| app_for_release.on_hotkey_release_for(session_gen));
        let handle = crate::hotkey::register(spec, trigger_mode, on_press, on_release, mtm)?;
        let granted = handle.input_monitoring_granted_at_registration();
        *self.hotkey.lock() = Some(handle);
        Ok(granted)
    }

    /// Persist new settings AND apply runtime side-effects (rebinding the
    /// global hotkey if it changed, or retrying registration if startup
    /// detector installation previously failed).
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
        let new_effective_mode = effective_trigger_mode(new);
        self.settings.save(new)?;
        let hotkey_result = {
            let guard = self.hotkey.lock();
            if let Some(handle) = guard.as_ref() {
                if prev.hotkey != new.hotkey {
                    handle.rebind_with_mode(&new.hotkey, new_effective_mode)
                } else {
                    if effective_trigger_mode(&prev) != new_effective_mode {
                        handle.set_trigger_mode(new_effective_mode);
                    }
                    Ok(())
                }
            } else if self.hotkey_runtime_active.load(Ordering::Acquire) {
                drop(guard);
                match objc2::MainThreadMarker::new() {
                    Some(mtm) => self
                        .register_global_hotkey(&new.hotkey, new_effective_mode, mtm)
                        .map(|_| {
                            if self.rescue.lock().pending.is_none() {
                                menubar::clear_notice();
                            }
                        }),
                    None => Err(anyhow::anyhow!(
                        "global hotkey detector is unavailable; cannot register shortcut off the main thread"
                    )),
                }
            } else {
                Ok(())
            }
        };
        if let Err(e) = hotkey_result {
            // Roll back saved file on rebind/registration failure so settings
            // on disk and active binding stay aligned.
            let _ = self.settings.save(&prev);
            return Err(e);
        }
        // Advance Save generation and clear failure cooldown atomically so an
        // explicit Save during a failing reload always retries once.
        let _ = self.recognizer.note_settings_saved();
        let _ = prev;
        self.reload_asr_if_stale();
        self.refresh_menu();
        Ok(())
    }

    /// Rebuild the recogniser if the on-disk vocabulary, the configured
    /// score, or the installed encoder buckets differ from what the loaded
    /// one was built against.
    fn reload_asr_if_stale(self: &Arc<Self>) {
        for _ in 0..3 {
            let current = self.current_build_inputs();
            match self.recognizer.check_reload(&current) {
                ReloadCheck::NotReady | ReloadCheck::UpToDate => return,
                ReloadCheck::CooldownBlocked => {
                    log::debug!(
                        "skipping reload for previously failed inputs until edited or saved"
                    );
                    return;
                }
                ReloadCheck::AlreadyReloadingCurrent => {
                    log::debug!(
                        "reload for current inputs already in flight; skipping duplicate defer"
                    );
                    return;
                }
                ReloadCheck::SupersededWhileReloading => {
                    // Defer ONLY if the FSM is actually busy — NEVER claim
                    // Idle -> ModelLoading without spawning a worker. If the
                    // previous reload finished in the meantime and restored
                    // Idle, loop once to re-check against the now-Ready state.
                    if self.fsm.defer_model_reload_if_busy() {
                        return;
                    }
                }
                ReloadCheck::Needed {
                    loaded_inputs,
                    current_gen,
                } => {
                    let reason = if loaded_inputs.same_vocabulary(&current) {
                        ReloadReason::EncoderBuckets
                    } else {
                        ReloadReason::Vocabulary
                    };
                    self.reload_asr(reason, current, current_gen);
                    return;
                }
            }
        }
    }

    fn current_build_inputs(&self) -> BuildInputs {
        BuildInputs::sample(&self.settings, self.recognizer.approved_buckets())
    }

    /// Rebuild the recogniser in the background so a vocabulary edit
    /// applies without relaunching.
    fn reload_asr(self: &Arc<Self>, reason: ReloadReason, inputs: BuildInputs, attempt_gen: u64) {
        if !self.recognizer.is_ready() {
            return;
        }
        let Some(loading_seq) = self.fsm.claim_model_reload_or_defer_with_seq() else {
            log::info!(
                "{} changed but app is busy; reload deferred",
                reason.subject()
            );
            if reason == ReloadReason::Vocabulary {
                menubar::set_maintenance_notice("Vocabulary saved — applies after current dictation");
            }
            return;
        };
        let Some(reload_id) = self.recognizer.begin_reload(inputs.clone(), attempt_gen) else {
            let resting = self.resting_state();
            if let Some(seq) = self.fsm.set_state_with_seq(resting) {
                self.announce_state_seq(resting, seq, None);
            }
            return;
        };
        self.announce_state_seq(DictationState::ModelLoading, loading_seq, None);
        self.spawn_supervised(
            "asr-reload",
            WorkerPanicPolicy::ResetModelReload(reload_id),
            move |app| {
                let res = load_asr_blocking(&app.settings, &app.tuning, inputs, true);
                app.apply_reload_result(reason, res);
            },
        );
    }

    fn apply_reload_result(
        self: &Arc<Self>,
        reason: ReloadReason,
        res: std::result::Result<LoadedAsr, ReloadLoadError>,
    ) {
        match res {
            Ok(loaded) => {
                let previous = self.recognizer.finish_reload_ok(LoadedRecognizer {
                    asr: loaded.asr,
                    inputs: loaded.inputs,
                    buckets: loaded.buckets,
                    terms: loaded.terms,
                });
                // Drop the replaced recognizer outside the lock.
                drop(previous);
                log::info!("recogniser reloaded: {}", reason.applied());
                menubar::set_maintenance_notice(reason.applied());
            }
            Err(err) => {
                // Blame the actual failed revision read from disk (`err.failed_inputs`),
                // not the planned revision sampled before disk I/O (Finding V).
                log::error!(
                    "recogniser reload failed, keeping the previous one: {:#}",
                    err.error
                );
                self.recognizer.finish_reload_err_with(err.failed_inputs);
                menubar::set_maintenance_notice(reason.failed());
            }
        }
        let resting = self.resting_state();
        let seq = self.fsm.set_state_with_seq(resting);
        // Clear any deferred flag before announce_state so we do one
        // single staleness check right below instead of double-triggering.
        let _ = self.fsm.take_deferred_reload();
        if let Some(seq) = seq {
            self.announce_state_seq(resting, seq, None);
        }
        self.reload_asr_if_stale();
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
                let approved = app.recognizer.approved_buckets();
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
                if app.recognizer.set_approved_buckets(installed) {
                    app.reload_asr_if_stale();
                }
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
            self.recognizer.finish_boot_failed();
            menubar::set_status_text(&format!("VAD setup failed: {error}"));
            log::error!("VAD setup failed: {error:#}");
            return;
        }
        let settings = self.settings.clone();
        let tuning = self.tuning.clone();
        let inputs = self.current_build_inputs();
        let boot_gen = self.recognizer.save_generation();
        let result = tokio::task::spawn_blocking(move || {
            load_asr_blocking(&settings, &tuning, inputs, false)
        })
        .await;

        match result {
            Ok(Ok(loaded)) => {
                self.apply_boot_loaded(loaded, boot_gen);
                self.set_state(DictationState::Idle);
                // Pick up any vocabulary edit saved while the first load ran.
                self.reload_asr_if_stale();
                self.spawn_encoder_bucket_upgrade();
            }
            Ok(Err(e)) => {
                self.recognizer.finish_boot_failed();
                log::error!("model setup failed: {:#}", e.error);
                menubar::set_status_text(&format!("Setup failed: {}", e.error));
            }
            Err(e) => {
                self.recognizer.finish_boot_failed();
                log::error!("setup task panicked: {e}");
                menubar::set_status_text(&format!("Setup panicked: {e}"));
            }
        }
    }

    fn apply_boot_loaded(&self, loaded: LoadedAsr, boot_gen: u64) {
        // Record cooldown ONLY when boot actually fell back to unbiased
        // decoding for a specific failed revision — never infer failure
        // from fingerprint drift during concurrent A -> B -> A edits (Finding V).
        let failed_fallback = loaded
            .failed_fallback
            .map(|failed_inputs| (failed_inputs, boot_gen));
        // Drop any prior recognizer outside the lock.
        let previous = self.recognizer.finish_boot_ok(
            LoadedRecognizer {
                asr: loaded.asr,
                inputs: loaded.inputs,
                buckets: loaded.buckets,
                terms: loaded.terms,
            },
            failed_fallback,
        );
        drop(previous);
    }
}

/// Reload/boot failure carrying the actual `BuildInputs` revision read from
/// disk when failure occurred so reload cooldown blames the failed revision
/// rather than an earlier planned revision (Finding V).
struct ReloadLoadError {
    failed_inputs: Option<BuildInputs>,
    error: anyhow::Error,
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
    /// Populated ONLY when boot fell back to unbiased decoding on an actually
    /// unreadable, invalid/oversized, or worker-rejected vocabulary revision
    /// (Finding V).
    failed_fallback: Option<BuildInputs>,
}

fn load_asr_blocking(
    settings: &SettingsStore,
    tuning: &RuntimeTuning,
    mut inputs: BuildInputs,
    is_reload: bool,
) -> std::result::Result<LoadedAsr, ReloadLoadError> {
    // Read vocabulary ONCE into an immutable byte buffer so `inputs.vocab` and
    // `terms` always describe the exact same revision (never racing two reads).
    // During a reload (`is_reload == true`), an unreadable or oversized
    // vocabulary fails before spawning a worker so the previous working
    // recogniser keeps its working custom terms, and carries the *actual*
    // failed revision in `ReloadLoadError::failed_inputs` (Finding V).
    // At startup (`is_reload == false`), fall back to unbiased decoding and
    // record the exact failed revision in `failed_fallback` so the rejected
    // revision is marked failed without falsely blaming a concurrent edit.
    let mut failed_fallback: Option<BuildInputs> = None;
    let mut terms = match crate::vocabulary::read_terms_with_fingerprint(&settings.vocabulary_path())
    {
        Ok((fp, terms)) => {
            inputs.vocab = fp;
            terms
        }
        Err(error) if is_reload => {
            inputs.vocab = VocabFingerprint::Unreadable;
            return Err(ReloadLoadError {
                failed_inputs: Some(inputs),
                error: error.context("vocabulary unreadable during reload"),
            });
        }
        Err(error) => {
            log::error!("vocabulary unreadable at boot, decoding without biasing: {error:#}");
            menubar::set_maintenance_notice("Vocabulary unreadable — biasing off");
            failed_fallback = Some(BuildInputs {
                vocab: VocabFingerprint::Unreadable,
                score: inputs.score,
                encoder_buckets: inputs.encoder_buckets.clone(),
            });
            inputs.vocab = VocabFingerprint::Absent;
            Vec::new()
        }
    };

    if let Err(error) = crate::coreml_worker::validate_vocabulary_payload_size(&terms, inputs.score)
    {
        if is_reload {
            return Err(ReloadLoadError {
                failed_inputs: Some(inputs),
                error: error.context("vocabulary invalid during reload"),
            });
        }
        log::error!("vocabulary invalid at boot, decoding without biasing: {error:#}");
        menubar::set_maintenance_notice("Vocabulary invalid or over limit — biasing off");
        failed_fallback = Some(inputs.clone());
        inputs.vocab = VocabFingerprint::Absent;
        terms.clear();
    }

    let (asr, buckets) = match load_optimized_asr(
        settings,
        tuning,
        &terms,
        inputs.score,
        &inputs.encoder_buckets,
    ) {
        Ok(pair) => pair,
        Err(error)
            if !is_reload
                && !terms.is_empty()
                && error
                    .chain()
                    .any(<dyn std::error::Error + 'static>::is::<VocabularyLoadError>) =>
        {
            log::error!(
                "worker rejected vocabulary at boot, retrying once without biasing: {error:#}"
            );
            menubar::set_maintenance_notice("Vocabulary rejected by worker — biasing off");
            failed_fallback = Some(inputs.clone());
            inputs.vocab = VocabFingerprint::Absent;
            terms.clear();
            load_optimized_asr(
                settings,
                tuning,
                &terms,
                inputs.score,
                &inputs.encoder_buckets,
            )
            .map_err(|retry_err| ReloadLoadError {
                failed_inputs: Some(inputs.clone()),
                error: anyhow::anyhow!("Core ML setup failed: {retry_err:#}"),
            })?
        }
        Err(error) => {
            return Err(ReloadLoadError {
                failed_inputs: Some(inputs),
                error: anyhow::anyhow!("Core ML setup failed: {error:#}"),
            });
        }
    };
    Ok(LoadedAsr {
        asr: Arc::new(asr),
        inputs,
        buckets: Some(buckets),
        terms,
        failed_fallback,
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
    if trimmed_model.is_empty() && !trimmed_variant.is_empty() {
        return Err(
            "OpenCode variant requires a named OpenCode model (provider/model).".to_string(),
        );
    }
    if trimmed_variant.chars().any(char::is_whitespace) {
        return Err(format!(
            "OpenCode variant {trimmed_variant:?} cannot contain spaces."
        ));
    }
    Ok((trimmed_model.to_string(), trimmed_variant.to_string()))
}

/// The OpenCode rewrite of `raw`, or `raw` unchanged when no service
/// answers in time, authorization is revoked before a POST, or the answer is
/// unusable. Returns `(text, fell_back)` so the caller can prioritize delivery
/// failures over rewrite notices.
fn rewrite_transcript_guarded(
    raw: &str,
    settings: &Settings,
    vocabulary: &[String],
    can_dispatch: &mut dyn FnMut() -> bool,
) -> (String, bool) {
    let started = std::time::Instant::now();
    let model = rewrite::ModelChoice {
        key: &settings.rewrite_model,
        variant: &settings.rewrite_variant,
    };
    let outcome = rewrite::rewrite_guarded(raw, model, vocabulary, can_dispatch);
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
            crate::dictation_fsm::TapPressOutcome::ClaimedListening
        ));
        assert!(!app.fsm.claim_model_reload_or_defer());
        app.announce_state_seq(DictationState::Listening, hud::next_state_seq(), None);

        // A cancelled or silent session goes Listening -> Idle without
        // transcribing; announcing Idle is where the request is taken.
        let _ = app
            .fsm
            .finish_session_checked(DictationState::Idle, DictationState::Idle);
        app.announce_state_seq(DictationState::Idle, hud::next_state_seq(), None);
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
            crate::dictation_fsm::TapPressOutcome::ClaimedListening
        ));
        assert!(matches!(
            app.fsm.on_press_tap(),
            crate::dictation_fsm::TapPressOutcome::QueuedCancel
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
            crate::dictation_fsm::InstallOutcome::Installed(Some(crate::dictation_fsm::TerminateKind::Cancel))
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
        let PressOutcome::ClaimedListening { session_gen, .. } =
            app.fsm.on_press_for_mode(ActiveSessionMode::Tap)
        else {
            panic!("expected ClaimedListening");
        };
        assert!(matches!(
            app.fsm.on_press_tap(),
            crate::dictation_fsm::TapPressOutcome::QueuedCancel
        ));

        app.spawn_supervised(
            "session-starter",
            WorkerPanicPolicy::ResetSession(session_gen),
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
    fn stale_session_watcher_panic_cannot_retire_newer_session_gen() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        app.fsm.set_state(DictationState::Idle);
        let PressOutcome::ClaimedListening {
            session_gen: gen1, ..
        } = app.fsm.on_press_for_mode(ActiveSessionMode::Tap)
        else {
            panic!("expected gen 1");
        };
        let _ = app
            .fsm
            .finish_session_checked_for(gen1, DictationState::Idle, DictationState::Idle);

        // Session 2 is now live and listening!
        let PressOutcome::ClaimedListening {
            session_gen: gen2, ..
        } = app.fsm.on_press_for_mode(ActiveSessionMode::Hold)
        else {
            panic!("expected gen 2");
        };
        assert_ne!(gen1, gen2);

        // A stale watcher from session 1 panicking MUST NOT disturb session 2 (Finding R).
        app.spawn_supervised(
            "session-watcher",
            WorkerPanicPolicy::ResetSession(gen1),
            |_| {
                panic!("stale gen 1 watcher panic");
            },
        )
        .join()
        .expect("caught stale panic");

        assert_eq!(app.fsm.state(), DictationState::Listening);
        assert_eq!(app.fsm.active_session_gen(), Some(gen2));

        // Failed rewrite ownership check: gen1 trying to enter Rewriting while gen2 owns
        // Listening (or after shutdown) MUST return None and never transition FSM (Finding R).
        assert_eq!(app.fsm.enter_rewriting_for(gen1), None);
        assert_eq!(app.fsm.state(), DictationState::Listening);
        assert_eq!(app.fsm.active_session_gen(), Some(gen2));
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
            crate::dictation_fsm::TapPressOutcome::ClaimedListening
        ));
        let (session, signals) = crate::streamer::Session::test_stub();
        assert_eq!(
            app.fsm.install_session(session),
            crate::dictation_fsm::InstallOutcome::Installed(None)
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

        // While Listening in CapsLock mode, Caps Lock finalizes the live session directly.
        app.fsm.set_state(DictationState::Idle);
        assert!(matches!(
            app.fsm.on_press_for_mode(ActiveSessionMode::CapsLock),
            PressOutcome::ClaimedListening {
                mode: ActiveSessionMode::CapsLock,
                ..
            }
        ));
        let (session, signals) = crate::streamer::Session::test_stub();
        assert_eq!(
            app.fsm.install_session(session),
            crate::dictation_fsm::InstallOutcome::Installed(None)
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
        assert!(validate_rewrite_settings("", "low").is_err());
        assert!(validate_rewrite_settings("glm-5.3-flash", "").is_err());
        assert!(validate_rewrite_settings("/glm-5.3-flash", "").is_err());
        assert!(validate_rewrite_settings("provider/", "").is_err());
        assert!(validate_rewrite_settings("a/b\nc/d", "").is_err());
        assert!(validate_rewrite_settings("a/b", "low\nhigh").is_err());
        assert!(validate_rewrite_settings("a /b", "").is_err());
    }

    #[test]
    fn old_retry_copy_completion_cannot_erase_newer_pending_transcript() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        let _id_a = app.set_pending_rescue("old".into());

        // Simulate Retry Copy of "old" pausing mid-clipboard-write while a newer
        // failure "new" supersedes the pending rescue slot.
        let app_clone = Arc::clone(&app);
        app.retry_copy_pending_transcript_with(
            || false,
            move |copied| {
                assert_eq!(copied, "old");
                app_clone.set_pending_rescue("new".into());
                Ok(())
            },
        );

        assert_eq!(
            app.rescue.lock().pending.as_ref().map(|p| p.text.as_str()),
            Some("new")
        );
    }

    #[test]
    fn handle_delivery_error_never_auto_copies_on_unknown_or_protected_status() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        let mut copied = Vec::<String>::new();

        app.handle_delivery_error_with(
            ProtectionStatus::VerifiedOrdinary,
            DeliveryError::UnverifiedTarget {
                unsent: "private".into(),
            },
            || ProtectionStatus::VerifiedOrdinary,
            |s| {
                copied.push(s.to_string());
                Ok(())
            },
        );
        assert!(copied.is_empty());
        assert_eq!(
            app.rescue.lock().pending.as_ref().map(|p| p.text.as_str()),
            Some("private")
        );

        // Unknown capture protection refuses auto-copy EVEN IF live recheck is VerifiedOrdinary (Finding G).
        app.handle_delivery_error_with(
            ProtectionStatus::Unknown,
            DeliveryError::FocusChanged {
                unsent: "unknown-capture".into(),
            },
            || ProtectionStatus::VerifiedOrdinary,
            |s| {
                copied.push(s.to_string());
                Ok(())
            },
        );
        assert!(copied.is_empty());
        assert_eq!(
            app.rescue.lock().pending.as_ref().map(|p| p.text.as_str()),
            Some("unknown-capture")
        );

        // Even FocusChanged refuses auto-copy if live recheck returns Unknown.
        app.handle_delivery_error_with(
            ProtectionStatus::VerifiedOrdinary,
            DeliveryError::FocusChanged {
                unsent: "suffix".into(),
            },
            || ProtectionStatus::Unknown,
            |s| {
                copied.push(s.to_string());
                Ok(())
            },
        );
        assert!(copied.is_empty());
        assert_eq!(
            app.rescue.lock().pending.as_ref().map(|p| p.text.as_str()),
            Some("suffix")
        );

        // SecureInput retains exact unposted suffix privately, never auto-copies.
        app.handle_delivery_error_with(
            ProtectionStatus::VerifiedOrdinary,
            DeliveryError::SecureInput {
                unsent: "残りの文".into(),
            },
            || ProtectionStatus::Protected,
            |s| {
                copied.push(s.to_string());
                Ok(())
            },
        );
        assert!(copied.is_empty());
        assert_eq!(
            app.rescue.lock().pending.as_ref().map(|p| p.text.as_str()),
            Some("残りの文")
        );

        // Finding G: Unknown capture status MUST block external rewrite even when live status is VerifiedOrdinary.
        assert!(!should_run_external_rewrite(
            ProtectionStatus::Unknown,
            ProtectionStatus::VerifiedOrdinary,
            true
        ));
        assert!(!should_run_external_rewrite(
            ProtectionStatus::Protected,
            ProtectionStatus::VerifiedOrdinary,
            true
        ));
        assert!(!should_run_external_rewrite(
            ProtectionStatus::VerifiedOrdinary,
            ProtectionStatus::Unknown,
            true
        ));
        assert!(should_run_external_rewrite(
            ProtectionStatus::VerifiedOrdinary,
            ProtectionStatus::VerifiedOrdinary,
            true
        ));
    }

    #[test]
    fn protection_change_while_waiting_on_clipboard_lock_blocks_pasteboard_write() {
        // Reproduces Astra Finding G controlled replay:
        // Thread 1 holds `clipboard_io` while Thread 2 enters `handle_delivery_error_with`.
        // Before Thread 1 releases `clipboard_io`, protection flips to `Protected`.
        // Because `check_protection` runs INSIDE `clipboard_io.lock()`, Thread 2 MUST NOT
        // write to the clipboard and MUST retain the transcript privately instead.
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        let protection_flipped = Arc::new(AtomicBool::new(false));
        let wrote_clipboard = Arc::new(AtomicBool::new(false));

        let io_guard = app.clipboard_io.lock();
        let app_t2 = Arc::clone(&app);
        let flipped_t2 = Arc::clone(&protection_flipped);
        let wrote_t2 = Arc::clone(&wrote_clipboard);
        let t2 = std::thread::spawn(move || {
            app_t2.handle_delivery_error_with(
                ProtectionStatus::VerifiedOrdinary,
                DeliveryError::FocusChanged {
                    unsent: "secret after switch".into(),
                },
                || {
                    if flipped_t2.load(Ordering::Acquire) {
                        ProtectionStatus::Protected
                    } else {
                        ProtectionStatus::VerifiedOrdinary
                    }
                },
                |_| {
                    wrote_t2.store(true, Ordering::Release);
                    Ok(())
                },
            );
        });
        std::thread::sleep(Duration::from_millis(30));
        protection_flipped.store(true, Ordering::Release);
        drop(io_guard);
        t2.join().unwrap();

        assert!(
            !wrote_clipboard.load(Ordering::Acquire),
            "clipboard write MUST be aborted when protection changed while waiting on clipboard_io lock"
        );
        assert_eq!(
            app.rescue.lock().pending.as_ref().map(|p| p.text.as_str()),
            Some("secret after switch")
        );
    }

    #[test]
    fn a_to_b_to_a_boot_race_does_not_mark_revision_a_cooldown_blocked() {
        // Reproduces Astra Finding V:
        // Boot starts when disk has A -> disk edits to B before load reads -> load succeeds
        // on B (failed_fallback = None!) -> disk edits back to A -> check_reload(&A) MUST
        // return Needed, NOT CooldownBlocked!
        let rec: RecognizerFsm<u64, BuildInputs> = RecognizerFsm::new();
        let rev_a = BuildInputs {
            vocab: VocabFingerprint::Content([0xAA; 32]),
            score: 2.0,
            encoder_buckets: vec![],
        };
        let rev_b = BuildInputs {
            vocab: VocabFingerprint::Content([0xBB; 32]),
            score: 2.0,
            encoder_buckets: vec![],
        };
        let boot_gen = rec.save_generation();
        // Successful load of B has failed_fallback = None (no fallback occurred!).
        let failed_fallback: Option<(BuildInputs, u64)> = None;
        let _ = rec.finish_boot_ok(
            LoadedRecognizer {
                asr: 1,
                inputs: rev_b.clone(),
                buckets: Some(vec![]),
                terms: vec!["B".into()],
            },
            failed_fallback,
        );
        assert_eq!(rec.failed_attempt(), None);
        assert_eq!(
            rec.check_reload(&rev_a),
            ReloadCheck::Needed {
                loaded_inputs: rev_b,
                current_gen: boot_gen,
            }
        );
    }

    #[test]
    fn active_hold_ignores_rebound_tap_press_and_active_tap_cancels_after_switch_to_hold() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));

        // Start Hold -> rebind to Eject in Tap mode -> press Eject -> Hold MUST NOT cancel!
        let mut s = app.settings.load();
        s.trigger_mode = TriggerMode::Hold;
        app.settings.save(&s).unwrap();
        app.fsm.set_state(DictationState::Idle);
        assert!(matches!(
            app.fsm.on_press_for_mode(ActiveSessionMode::Hold),
            PressOutcome::ClaimedListening {
                mode: ActiveSessionMode::Hold,
                ..
            }
        ));
        s.hotkey = "Eject".into();
        s.trigger_mode = TriggerMode::Tap;
        app.settings.save(&s).unwrap();
        app.on_hotkey_press();
        assert_eq!(app.fsm.pending_terminate(), None);
        assert_eq!(
            app.fsm.listening_veto(),
            crate::dictation_fsm::ListeningVeto::None
        );

        // Reset to Idle -> start Tap -> switch Settings to Hold -> 2nd press MUST cancel Tap!
        app.fsm.recover(DictationState::Idle);
        s.hotkey = "CmdOrCtrl+Shift+Space".into();
        s.trigger_mode = TriggerMode::Tap;
        app.settings.save(&s).unwrap();
        assert!(matches!(
            app.fsm.on_press_for_mode(ActiveSessionMode::Tap),
            PressOutcome::ClaimedListening {
                mode: ActiveSessionMode::Tap,
                ..
            }
        ));
        s.trigger_mode = TriggerMode::Hold;
        app.settings.save(&s).unwrap();
        app.on_hotkey_press();
        assert_eq!(
            app.fsm.pending_terminate(),
            Some(crate::dictation_fsm::TerminateKind::Cancel)
        );
        assert_eq!(
            app.fsm.listening_veto(),
            crate::dictation_fsm::ListeningVeto::Cancelled
        );
    }

    #[test]
    fn build_inputs_detects_same_length_vocabulary_edit_with_preserved_mtime() {
        let dir = tempfile::tempdir().unwrap();
        let store = SettingsStore::with_data_root(dir.path()).unwrap();
        let vocab_path = store.vocabulary_path();
        std::fs::write(&vocab_path, "old\n").unwrap();
        let orig_mtime = std::fs::metadata(&vocab_path).unwrap().modified().unwrap();
        let before = BuildInputs::sample(&store, vec![]);
        std::fs::write(&vocab_path, "new\n").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&vocab_path)
            .unwrap()
            .set_modified(orig_mtime)
            .unwrap();
        assert_eq!(
            std::fs::metadata(&vocab_path).unwrap().modified().unwrap(),
            orig_mtime,
            "test must preserve exact mtime"
        );
        let after = BuildInputs::sample(&store, vec![]);
        assert_ne!(
            before.vocab, after.vocab,
            "content digest must detect same-length replacement even when mtime is preserved"
        );
    }

    #[test]
    fn superseded_reload_never_orphans_model_loading_state_when_prior_reload_finishes_first() {
        // Reproduces Astra final finding D:
        // 1. Reload of revision X is running -> 2. Save sees SupersededWhileReloading ->
        // 3. Prior reload finishes & restores Idle -> 4. Saving thread resumes and calls
        // `defer_model_reload_if_busy()` -> MUST return false and NOT leave FSM in ModelLoading!
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        app.fsm.set_state(DictationState::Idle);
        assert!(
            !app.fsm.defer_model_reload_if_busy(),
            "defer_model_reload_if_busy must not claim Idle -> ModelLoading"
        );
        assert_eq!(app.fsm.state(), DictationState::Idle);
        assert!(!app.fsm.reload_deferred());

        // When actually busy (Listening/ModelLoading), defer sets reload_deferred without changing phase.
        assert!(app.fsm.claim_model_reload_or_defer());
        assert_eq!(app.fsm.state(), DictationState::ModelLoading);
        assert!(app.fsm.defer_model_reload_if_busy());
        assert!(app.fsm.reload_deferred());
    }

    #[test]
    fn pending_rescue_survives_independent_auto_clipboard_rescue() {
        // Reproduces Astra final finding E: older pending private transcript A
        // must survive an independent auto-clipboard rescue of B.
        let dir = tempfile::tempdir().unwrap();
        let app = App::new(SettingsStore::with_data_root(dir.path()).unwrap());
        app.set_pending_rescue("older private A".into());
        app.handle_delivery_error_with(
            ProtectionStatus::VerifiedOrdinary,
            DeliveryError::FocusChanged {
                unsent: "newer ordinary B".into(),
            },
            || ProtectionStatus::VerifiedOrdinary,
            |_| Ok(()),
        );
        assert_eq!(
            app.rescue.lock().pending.as_ref().map(|p| p.text.as_str()),
            Some("older private A"),
            "independent auto-clipboard rescue of B must not erase older private transcript A"
        );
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
            crate::dictation_fsm::HoldPressOutcome::ClaimedListening
        ));
        s.trigger_mode = TriggerMode::Tap;
        app.apply_settings(&s).unwrap();
        app.on_hotkey_release();
        let (session, signals) = crate::streamer::Session::test_stub();
        assert_eq!(
            app.fsm.install_session(session),
            crate::dictation_fsm::InstallOutcome::Installed(Some(crate::dictation_fsm::TerminateKind::Finalize))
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
            crate::dictation_fsm::TapPressOutcome::ClaimedListening
        ));
        s.trigger_mode = TriggerMode::Hold;
        app.apply_settings(&s).unwrap();
        app.on_hotkey_release();
        let (session2, _signals2) = crate::streamer::Session::test_stub();
        assert_eq!(
            app.fsm.install_session(session2),
            crate::dictation_fsm::InstallOutcome::Installed(None),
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
            crate::dictation_fsm::TapPressOutcome::ClaimedListening
        ));
        let (session, _signals) = crate::streamer::Session::test_stub();
        assert_eq!(
            app.fsm.install_session(session),
            crate::dictation_fsm::InstallOutcome::Installed(None)
        );
        // Second tap cancels live, latching cancellation in the FSM.
        assert!(matches!(
            app.fsm.on_press_tap(),
            crate::dictation_fsm::TapPressOutcome::CancelledLive
        ));
        // Even if the watcher already queued Outcome::Speech, finish_session_checked vetoes it.
        let verdict = app
            .fsm
            .finish_session_checked(DictationState::Transcribing, DictationState::Idle);
        assert_eq!(verdict, SessionFinishVerdict::Cancelled);
        assert_eq!(app.fsm.state(), DictationState::Idle);
    }

    #[test]
    fn vocabulary_preflight_rejects_negative_or_non_finite_scores() {
        let terms = vec!["Parakeet".to_string()];
        assert!(crate::coreml_worker::validate_vocabulary_payload_size(&terms, 2.0).is_ok());
        assert!(crate::coreml_worker::validate_vocabulary_payload_size(&terms, 0.0).is_ok());
        assert!(crate::coreml_worker::validate_vocabulary_payload_size(&terms, -1.0).is_err());
        assert!(crate::coreml_worker::validate_vocabulary_payload_size(&terms, f32::NAN).is_err());
        assert!(
            crate::coreml_worker::validate_vocabulary_payload_size(&terms, f32::INFINITY).is_err()
        );
    }

    #[test]
    fn startup_hold_release_freezes_pre_claim_cutoff_before_session_install() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        app.fsm.set_state(DictationState::Idle);
        let PressOutcome::ClaimedListening { session_gen, .. } =
            app.fsm.on_press_for_mode(ActiveSessionMode::Hold)
        else {
            panic!("expected ClaimedListening");
        };
        let (cutoff, _target_slot) = app
            .fsm
            .active_session_handles(session_gen)
            .expect("pre-claim handles must exist immediately after claim");

        // Audio callback accepts 1,536 samples BEFORE install_session runs.
        assert!(cutoff.try_accept(1_536));
        // Hold key released BEFORE install_session runs.
        assert!(matches!(
            app.fsm.on_release_active_hold_for(Some(session_gen)),
            crate::dictation_fsm::HoldReleaseOutcome::QueuedFinalize
        ));
        // Further samples arriving before install_session MUST be rejected.
        assert!(!cutoff.try_accept(2_048));
        assert_eq!(cutoff.cutoff(), Some(1_536));
    }

    #[test]
    fn apply_settings_rolls_back_when_runtime_hotkey_registration_is_unavailable() {
        let dir = tempfile::tempdir().unwrap();
        let app = Arc::new(App::new(SettingsStore::with_data_root(dir.path()).unwrap()));
        // Simulate a runtime where startup hotkey registration failed so
        // `hotkey` is `None` while `hotkey_runtime_active` is `true`.
        app.hotkey_runtime_active.store(true, Ordering::Release);
        let original = app.settings.load();
        let mut updated = original.clone();
        updated.hotkey = "option+space".into();
        // Spawn on a worker thread (no MainThreadMarker) so registration fails
        // deterministically without touching macOS HID taps.
        let app_bg = Arc::clone(&app);
        let err = std::thread::spawn(move || app_bg.apply_settings(&updated))
            .join()
            .unwrap()
            .unwrap_err();
        assert!(
            err.to_string().contains("unavailable"),
            "expected hotkey availability error, got: {err:#}"
        );
        assert_eq!(
            app.settings.load().hotkey,
            original.hotkey,
            "failed hotkey registration must roll back saved settings"
        );
    }

    #[test]
    fn t_r_post_capture_pipeline_enforces_capture_protection_and_rewrite_ownership() {
        use crate::asr::{AsrBackend, AsrBackendMetadata, Decoded};
        use crate::performance::PhaseTimerMode;

        struct NoopAsr {
            meta: AsrBackendMetadata,
        }
        impl AsrBackend for NoopAsr {
            fn metadata(&self) -> &AsrBackendMetadata {
                &self.meta
            }
            fn transcribe(&self, _samples: &[f32], _sr: u32) -> anyhow::Result<Decoded> {
                Ok(Decoded {
                    text: "ok".into(),
                    audio_seconds: 0.1,
                    decode_seconds: 0.01,
                })
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let store = SettingsStore::with_data_root(dir.path()).unwrap();
        let mut s = store.load();
        s.rewrite_enabled = true;
        store.save(&s).unwrap();
        let app = Arc::new(App::new(store));
        let _ = app.recognizer.finish_boot_ok(
            LoadedRecognizer {
                asr: Arc::new(Asr::from_backend(Arc::new(NoopAsr {
                    meta: AsrBackendMetadata {
                        backend: "test".into(),
                        model: "test".into(),
                        quantization: "none".into(),
                        execution_provider: "cpu".into(),
                    },
                }))),
                inputs: app.current_build_inputs(),
                buckets: Some(vec![]),
                terms: vec![],
            },
            None,
        );
        app.fsm.set_state(DictationState::Idle);

        // Helper to move `app.fsm` cleanly into `Transcribing(session_gen)`.
        let start_transcribing = |app: &Arc<App>| -> u64 {
            let PressOutcome::ClaimedListening { session_gen, .. } =
                app.fsm.on_press_for_mode(ActiveSessionMode::Tap)
            else {
                panic!("expected ClaimedListening");
            };
            let (session, _signals) = crate::streamer::Session::test_stub();
            assert_eq!(
                app.fsm.install_session_for(Some(session_gen), session),
                crate::dictation_fsm::InstallOutcome::Installed(None)
            );
            let res = app.fsm.finish_session_checked_for(
                session_gen,
                DictationState::Transcribing,
                DictationState::Idle,
            );
            assert!(res.is_some());
            session_gen
        };

        // 1. Kills `bypasscapture` mutation: Unknown capture + VerifiedOrdinary live
        //    MUST skip external rewrite even when rewrite_enabled == true!
        let gen1 = start_transcribing(&app);
        let mut rewrites = 0usize;
        let mut delivered = Vec::new();
        app.run_post_capture_pipeline(
            gen1,
            &[],
            16_000,
            Some("secret local text".into()),
            Some(FocusTarget {
                pid: 100,
                bundle_id: Some("com.apple.Notes".into()),
                ax_element: None,
                ax_owner_pid: None,
                selection: None,
                protection: ProtectionStatus::Unknown,
            }),
            PhaseTimer::start(PhaseTimerMode::Bench, "t-bypasscapture".into()),
            || ProtectionStatus::VerifiedOrdinary,
            || {},
            |raw, _, _, _| {
                rewrites += 1;
                (raw.to_string(), false)
            },
            |text, _| {
                delivered.push(text.to_string());
                Ok(())
            },
        );
        assert_eq!(rewrites, 0, "Unknown capture must never invoke external rewrite");
        assert_eq!(delivered.len(), 1);
        assert_eq!(app.fsm.state(), DictationState::Idle);

        // 2. Kills `bypassowner` mutation: losing ownership BEFORE enter_rewriting_for
        //    (e.g. shutdown right inside query_protection) MUST abort before announcing
        //    Rewriting, before rewrite dispatch, and before delivery!
        let gen2 = start_transcribing(&app);
        let mut entered_rewriting_ui2 = 0usize;
        let mut rewrites2 = 0usize;
        let mut deliveries2 = 0usize;
        let app_for_drop = Arc::clone(&app);
        app.run_post_capture_pipeline(
            gen2,
            &[],
            16_000,
            Some("hello world".into()),
            Some(FocusTarget {
                pid: 100,
                bundle_id: Some("com.apple.Notes".into()),
                ax_element: None,
                ax_owner_pid: Some(100),
                selection: None,
                protection: ProtectionStatus::VerifiedOrdinary,
            }),
            PhaseTimer::start(PhaseTimerMode::Bench, "t-bypassowner".into()),
            move || {
                let _ = app_for_drop.fsm.take_for_shutdown(DictationState::Idle);
                ProtectionStatus::VerifiedOrdinary
            },
            || {
                entered_rewriting_ui2 += 1;
            },
            |raw, _, _, _| {
                rewrites2 += 1;
                (raw.to_string(), false)
            },
            |_, _| {
                deliveries2 += 1;
                Ok(())
            },
        );
        assert_eq!(
            entered_rewriting_ui2, 0,
            "lost ownership before enter_rewriting_for must never announce Rewriting or reach dispatch"
        );
        assert_eq!(rewrites2, 0, "lost ownership before enter_rewriting_for must abort rewrite");
        assert_eq!(deliveries2, 0, "lost ownership must abort delivery");

        // 3. Finding R: shutdown AFTER enter_rewriting_for and BEFORE rewrite_transcript
        //    dispatch MUST still block rewrite and delivery!
        let gen3 = start_transcribing(&app);
        let mut rewrites3 = 0usize;
        let mut deliveries3 = 0usize;
        let app_for_mid = Arc::clone(&app);
        app.run_post_capture_pipeline(
            gen3,
            &[],
            16_000,
            Some("hello again".into()),
            Some(FocusTarget {
                pid: 100,
                bundle_id: Some("com.apple.Notes".into()),
                ax_element: None,
                ax_owner_pid: Some(100),
                selection: None,
                protection: ProtectionStatus::VerifiedOrdinary,
            }),
            PhaseTimer::start(PhaseTimerMode::Bench, "t-shutdown-pre-rewrite".into()),
            || ProtectionStatus::VerifiedOrdinary,
            move || {
                assert_eq!(app_for_mid.fsm.state(), DictationState::Rewriting);
                let _ = app_for_mid.fsm.take_for_shutdown(DictationState::Idle);
            },
            |raw, _, _, _| {
                rewrites3 += 1;
                (raw.to_string(), false)
            },
            |_, _| {
                deliveries3 += 1;
                Ok(())
            },
        );
        assert_eq!(
            rewrites3, 0,
            "shutdown between enter_rewriting_for and dispatch must block rewrite_transcript"
        );
        assert_eq!(deliveries3, 0);

        // 4. Finding G: switching focus to Protected AFTER the precheck (e.g.
        //    during announce_state_seq or loaded_terms) MUST block rewrite
        //    dispatch, retain privately in RAM without clipboard copy, and return Idle.
        let gen4 = start_transcribing(&app);
        let protection_phase4 = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let protection_phase4_q = Arc::clone(&protection_phase4);
        let protection_phase4_h = Arc::clone(&protection_phase4);
        let mut rewrites4 = 0usize;
        let mut deliveries4 = 0usize;
        app.run_post_capture_pipeline(
            gen4,
            &[],
            16_000,
            Some("ordinary text before password switch".into()),
            Some(FocusTarget {
                pid: 100,
                bundle_id: Some("com.apple.Notes".into()),
                ax_element: None,
                ax_owner_pid: Some(100),
                selection: None,
                protection: ProtectionStatus::VerifiedOrdinary,
            }),
            PhaseTimer::start(PhaseTimerMode::Bench, "t-secure-before-rewrite".into()),
            move || {
                if protection_phase4_q.load(Ordering::Acquire) == 0 {
                    ProtectionStatus::VerifiedOrdinary
                } else {
                    ProtectionStatus::Protected
                }
            },
            move || {
                protection_phase4_h.store(1, Ordering::Release);
            },
            |raw, _, _, _| {
                rewrites4 += 1;
                (raw.to_string(), false)
            },
            |_, _| {
                deliveries4 += 1;
                Ok(())
            },
        );
        assert_eq!(
            rewrites4, 0,
            "Protected focus before rewrite dispatch must block external rewrite"
        );
        assert_eq!(deliveries4, 0);
        assert_eq!(
            app.rescue.lock().pending.as_ref().map(|p| p.text.as_str()),
            Some("ordinary text before password switch")
        );
        assert_eq!(app.fsm.state(), DictationState::Idle);
        app.rescue.lock().pending = None;

        // 5. Finding G: switching focus to Unknown AFTER the precheck MUST skip
        //    external rewrite and deliver local transcript directly.
        let gen5 = start_transcribing(&app);
        let protection_phase5 = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let protection_phase5_q = Arc::clone(&protection_phase5);
        let protection_phase5_h = Arc::clone(&protection_phase5);
        let mut rewrites5 = 0usize;
        let mut delivered5 = Vec::new();
        app.run_post_capture_pipeline(
            gen5,
            &[],
            16_000,
            Some("local text after unknown switch".into()),
            Some(FocusTarget {
                pid: 100,
                bundle_id: Some("com.apple.Notes".into()),
                ax_element: None,
                ax_owner_pid: Some(100),
                selection: None,
                protection: ProtectionStatus::VerifiedOrdinary,
            }),
            PhaseTimer::start(PhaseTimerMode::Bench, "t-unknown-before-rewrite".into()),
            move || {
                if protection_phase5_q.load(Ordering::Acquire) == 0 {
                    ProtectionStatus::VerifiedOrdinary
                } else {
                    ProtectionStatus::Unknown
                }
            },
            move || {
                protection_phase5_h.store(1, Ordering::Release);
            },
            |raw, _, _, _| {
                rewrites5 += 1;
                (raw.to_string(), false)
            },
            |text, _| {
                delivered5.push(text.to_string());
                Ok(())
            },
        );
        assert_eq!(
            rewrites5, 0,
            "Unknown focus before rewrite dispatch must skip external rewrite"
        );
        assert_eq!(delivered5, vec!["local text after unknown switch"]);
        assert_eq!(app.fsm.state(), DictationState::Idle);

        // 6. Finding G (reverify4): focus switching to Protected DURING service
        //    discovery (inside run_rewrite before the POST guard fires) MUST
        //    revoke dispatch, retain privately, and skip delivery.
        let gen6 = start_transcribing(&app);
        let phase6 = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let phase6_q = Arc::clone(&phase6);
        let phase6_r = Arc::clone(&phase6);
        let mut posts6 = 0usize;
        let mut deliveries6 = 0usize;
        app.run_post_capture_pipeline(
            gen6,
            &[],
            16_000,
            Some("secret during discovery".into()),
            Some(FocusTarget {
                pid: 100,
                bundle_id: Some("com.apple.Notes".into()),
                ax_element: None,
                ax_owner_pid: Some(100),
                selection: None,
                protection: ProtectionStatus::VerifiedOrdinary,
            }),
            PhaseTimer::start(PhaseTimerMode::Bench, "t-secure-during-discovery".into()),
            move || {
                if phase6_q.load(Ordering::Acquire) == 0 {
                    ProtectionStatus::VerifiedOrdinary
                } else {
                    ProtectionStatus::Protected
                }
            },
            || {},
            move |raw, _, _, can_dispatch| {
                // Simulate protection flipping during GET /api/info discovery
                phase6_r.store(1, Ordering::Release);
                if can_dispatch() {
                    posts6 += 1;
                    (raw.to_string(), false)
                } else {
                    (raw.to_string(), true)
                }
            },
            |_, _| {
                deliveries6 += 1;
                Ok(())
            },
        );
        assert_eq!(posts6, 0, "Protected switch during discovery must block POST");
        assert_eq!(deliveries6, 0);
        assert_eq!(
            app.rescue.lock().pending.as_ref().map(|p| p.text.as_str()),
            Some("secret during discovery")
        );
        assert_eq!(app.fsm.state(), DictationState::Idle);
        app.rescue.lock().pending = None;
    }

    #[test]
    fn r_stale_reload_panic_cannot_abort_newer_reload_and_v_blames_actual_failed_revision() {
        use crate::asr::{AsrBackend, AsrBackendMetadata, Decoded};

        struct StubAsrBackend {
            meta: AsrBackendMetadata,
        }
        impl AsrBackend for StubAsrBackend {
            fn metadata(&self) -> &AsrBackendMetadata {
                &self.meta
            }
            fn transcribe(&self, _samples: &[f32], _sr: u32) -> anyhow::Result<Decoded> {
                Ok(Decoded {
                    text: "ok".into(),
                    audio_seconds: 0.1,
                    decode_seconds: 0.01,
                })
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let store = SettingsStore::with_data_root(dir.path()).unwrap();
        let app = Arc::new(App::new(store));
        let stub_asr = || {
            Arc::new(Asr::from_backend(Arc::new(StubAsrBackend {
                meta: AsrBackendMetadata {
                    backend: "test".into(),
                    model: "test".into(),
                    quantization: "none".into(),
                    execution_provider: "cpu".into(),
                },
            })))
        };

        let rev_a = BuildInputs {
            vocab: VocabFingerprint::Content([1; 32]),
            score: 2.0,
            encoder_buckets: vec![],
        };
        let rev_b = BuildInputs {
            vocab: VocabFingerprint::Content([2; 32]),
            score: 2.0,
            encoder_buckets: vec![],
        };
        let rev_c = BuildInputs {
            vocab: VocabFingerprint::Content([3; 32]),
            score: 2.0,
            encoder_buckets: vec![],
        };

        // 1. Kills `bootdrift` mutation (src/app.rs): during boot, disk edited A -> B
        //    while boot loaded A cleanly (`failed_fallback == None`), then disk edited
        //    back B -> A: `apply_boot_loaded` MUST NOT mark B as CooldownBlocked!
        std::fs::write(app.settings.vocabulary_path(), "Bravo\n").unwrap();
        let disk_b = app.current_build_inputs();
        app.apply_boot_loaded(
            LoadedAsr {
                asr: stub_asr(),
                inputs: rev_a.clone(),
                buckets: Some(vec![]),
                terms: vec!["Alpha".into()],
                failed_fallback: None,
            },
            0,
        );
        assert!(
            matches!(
                app.recognizer.check_reload(&disk_b),
                ReloadCheck::Needed { .. }
            ),
            "clean boot with concurrent disk edit to B must NOT mark B CooldownBlocked"
        );

        // 2. Finding V: active = Charlie; reload planned for Alpha; disk changed to Bravo
        //    which failed -> Bravo is CooldownBlocked while restored Alpha is STILL Needed!
        let _ = app.recognizer.finish_boot_ok(
            LoadedRecognizer {
                asr: stub_asr(),
                inputs: rev_c.clone(),
                buckets: Some(vec![]),
                terms: vec!["Charlie".into()],
            },
            None,
        );
        app.fsm.set_state(DictationState::Idle);
        let reload1 = app
            .recognizer
            .begin_reload(rev_a.clone(), 0)
            .expect("begin reload 1");
        app.recognizer.finish_reload_err_with(Some(rev_b.clone()));
        assert_eq!(
            app.recognizer.check_reload(&rev_b),
            ReloadCheck::CooldownBlocked,
            "actual failed revision Bravo must be CooldownBlocked"
        );
        assert!(
            matches!(
                app.recognizer.check_reload(&rev_a),
                ReloadCheck::Needed { .. }
            ),
            "planned-but-unfailed revision Alpha must NOT be blamed or CooldownBlocked"
        );

        // 3. Finding R: reload 2 starts; stale reload 1 panic recovery MUST NOT abort reload 2!
        let reload2 = app
            .recognizer
            .begin_reload(rev_a.clone(), 0)
            .expect("begin reload 2");
        assert_ne!(reload1, reload2);
        app.fsm.set_state(DictationState::ModelLoading);
        app.recover_from_reload_panic(reload1, "asr-reload", "stale panic");
        assert_eq!(
            app.recognizer.phase(),
            crate::recognizer_fsm::RecognizerPhaseName::Reloading,
            "stale reload 1 panic MUST NOT abort active reload 2"
        );
        assert_eq!(app.fsm.state(), DictationState::ModelLoading);
        // Active reload 2 panic DOES recover cleanly!
        app.recover_from_reload_panic(reload2, "asr-reload", "live panic");
        assert_eq!(
            app.recognizer.phase(),
            crate::recognizer_fsm::RecognizerPhaseName::Ready
        );
        assert_eq!(app.fsm.state(), DictationState::Idle);
    }
}
