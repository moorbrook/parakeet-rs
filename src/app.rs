//! Top-level coordinator. Owns the recogniser, the active dictation session,
//! the settings store, and the menubar/hotkey wiring. Talks to AppKit only
//! through `crate::menubar` and `crate::settings_ui`; everything else is
//! plain Rust.
//!
//! There is exactly one `App` per process. It lives behind an `Arc` inside
//! the `AppHandle` global so the AppKit menu-action selectors (which can't
//! carry Rust state through the Objective-C runtime) can reach back into it.

use std::sync::Arc;
use std::sync::OnceLock;

use parking_lot::Mutex;

use crate::asr::Asr;
use crate::asr_tuning::{TuningProfile, WindowPlan};
use crate::coreml_worker::{load_coreml_worker, CoreMlWorkerConfig};
use crate::dictation_fsm::{DictationFsm, HoldPressOutcome, InstallOutcome, TapPressOutcome};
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
        let mode = effective_trigger_mode(&self.settings.load());
        match mode {
            TriggerMode::Tap | TriggerMode::TapFast => {
                let outcome = self.fsm.on_press_tap();
                // Gated on the outcome, and dispatched before the session
                // starter so the wake overlaps the mic open. A press the FSM
                // ignored lands while a decode is in flight, and the prime
                // would queue in front of it on the worker's single pipe.
                if outcome.primes_engine() {
                    self.prime_engine();
                }
                match outcome {
                    TapPressOutcome::ClaimedListening => {
                        self.announce_state(DictationState::Listening);
                        self.start_session(StreamerMode::VadAutoStop, mode.endpoint_policy());
                    }
                    TapPressOutcome::CancelledLive | TapPressOutcome::QueuedCancel => {
                        // The FSM already routed the cancel; nothing
                        // further to do. The session-watcher (live case)
                        // or starter (gap case) will resolve state.
                    }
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

    /// Hotkey-release edge. Only meaningful in Hold mode; in Tap mode the
    /// auto-key-repeat or release noise doesn't change anything.
    pub fn on_hotkey_release(self: &Arc<Self>) {
        if effective_trigger_mode(&self.settings.load()) != TriggerMode::Hold {
            return;
        }
        // FSM decides finalise-vs-queue under one lock so the starter
        // can't slip an install/drain in between.
        let _ = self.fsm.on_release_hold();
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
                let target_state = match &outcome {
                    Some(Outcome::Speech { .. }) => DictationState::Transcribing,
                    _ => app.resting_state(),
                };
                app.fsm.finish_session(target_state);
                // Menu + HUD refresh outside the FSM lock (AppKit calls
                // can be slow / re-entrant; never hold a Mutex across
                // them).
                app.announce_state(target_state);

                match outcome {
                    Some(Outcome::Speech {
                        samples,
                        sample_rate,
                        early_transcript,
                        timer,
                    }) => {
                        app.transcribe_and_paste(samples, sample_rate, early_transcript, timer);
                    }
                    Some(Outcome::Cancelled) => {}
                    Some(Outcome::NoSpeech) => {
                        log::info!("VAD heard nothing; aborting session");
                    }
                    Some(Outcome::Error(e)) => {
                        log::error!("session error: {e:#}");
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
        mut timer: PhaseTimer,
    ) {
        self.spawn_supervised(
            "transcribe",
            WorkerPanicPolicy::ResetDictationFsm,
            move |app| {
                let raw = match early_transcript {
                    Some(text) => text,
                    None => {
                        let Some(asr) = app.asr.lock().clone() else {
                            log::error!("transcribe: model gone");
                            app.on_session_finished();
                            return;
                        };
                        timer.mark_asr_start();
                        let text = match asr.recognize(&samples, sample_rate) {
                            Ok(text) => text,
                            Err(e) => {
                                log::error!("recognise failed: {e:#}");
                                app.on_session_finished();
                                return;
                            }
                        };
                        timer.mark_asr_done();
                        text
                    }
                };

                let settings = app.settings.load();
                let text = if settings.rewrite_enabled {
                    app.set_state(DictationState::Rewriting);
                    rewrite_transcript(&raw, &settings, &app.settings)
                } else {
                    raw
                };
                let result = paste::deliver(&text).map_err(|e| DeliveryFailure::unsent(e, &text));
                timer.mark_paste_done();
                timer.emit();
                if let Err(failure) = result {
                    rescue_to_clipboard(&failure, "Paste blocked — transcript on clipboard (⌘V)");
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
        menubar::set_status_text(&format!("{source} crashed — try again"));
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
        if state == DictationState::Idle && self.fsm.take_deferred_reload() {
            self.reload_asr_if_stale();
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
        // Show what we'll actually do, not what the user requested. Caps
        // Lock forces Hold-mode semantics (tap-to-start, tap-to-stop)
        // because the OS doesn't surface true press/release events for it.
        let effective_mode = effective_trigger_mode(&s);
        menubar::refresh(current, asr_ready, &shortcut, effective_mode);
    }

    /// Persist new settings AND apply runtime side-effects (rebinding the
    /// global hotkey if it changed).
    pub fn apply_settings(self: &Arc<Self>, new: &Settings) -> anyhow::Result<()> {
        // Refuse to persist an empty / unparseable hotkey. The Settings
        // UI also validates before calling us, but this is the canonical
        // chokepoint — any future caller (CLI flag, scripted import)
        // can't bypass it.
        if new.hotkey.trim().is_empty() {
            anyhow::bail!("refusing to save an empty hotkey");
        }
        crate::hotkey::parse(&new.hotkey)
            .map_err(|e| anyhow::anyhow!("hotkey {:?} is not parseable: {e}", new.hotkey))?;

        let prev = self.settings.load();
        self.settings.save(new)?;
        if prev.hotkey != new.hotkey {
            if let Some(handle) = self.hotkey.lock().as_ref() {
                handle.rebind(&new.hotkey)?;
            }
        }
        // Contextual biasing is baked into the recogniser at
        // construction time, so a changed vocabulary (or boost) only
        // takes effect after a rebuild. Users edit `vocabulary.txt` in
        // an external editor and come back to Settings, so Save is the
        // natural place to notice.
        //
        // Compared against what's actually LOADED, not against `prev`:
        // if an earlier rebuild failed, `prev == new` but the running
        // recogniser is still stale, and a `prev`-based check would
        // never retry it.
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
            // Boot hasn't produced a recogniser yet; it will read the
            // current vocabulary itself when it builds one.
            return;
        };
        let current = self.current_build_inputs();
        if loaded == current {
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
    ///
    /// Deferred (not dropped) when the app is busy: mid-session or
    /// mid-transcribe the in-flight worker holds an `Arc<Asr>` clone,
    /// and swapping the slot would neither help it nor be safe to
    /// interleave with. The FSM records the deferral under the lock that
    /// saw the app busy, and the next return to `Idle` takes it
    /// (`announce_state`), so the edit lands as soon as the app is idle
    /// rather than waiting for another Settings Save.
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
                menubar::set_status_text("Vocabulary saved — applies after the current dictation");
            }
            return;
        }
        self.announce_state(DictationState::ModelLoading);
        self.spawn_supervised(
            "asr-reload",
            WorkerPanicPolicy::ResetDictationFsm,
            move |app| {
                // `warm = false`: the CoreML graph was compiled by the boot
                // load and is cached per-process, so the dummy decode would
                // cost ~400 ms for nothing here.
                let inputs = app.current_build_inputs();
                match load_asr_blocking(&app.settings, &app.tuning, inputs) {
                    Ok((asr, inputs, buckets)) => {
                        // Take the old recognizer out under the guard and drop it
                        // after the guard is released. Dropping in place would run
                        // `WorkerProcess::drop` — kill() plus wait() on the Core ML
                        // child — while still holding `asr`, and a hotkey press
                        // taking that same lock on the main thread would block the
                        // AppKit run loop on a child reap.
                        let previous = app.asr.lock().replace(asr);
                        drop(previous);
                        *app.loaded_encoder_buckets.lock() = buckets;
                        // Record what this build actually read, sampled
                        // before it started. An edit that landed mid-build
                        // therefore still compares unequal and gets picked
                        // up by the staleness re-check below.
                        *app.loaded_inputs.lock() = Some(inputs);
                        log::info!("recogniser reloaded: {}", reason.applied());
                        menubar::set_status_text(reason.applied());
                    }
                    Err(e) => {
                        // The previous recogniser is still in `app.asr` and
                        // still works — we only ever replace it on success,
                        // so a bad vocabulary can't leave the user unable
                        // to dictate. `loaded_inputs` is deliberately NOT
                        // updated, so the retry path still sees a mismatch.
                        log::error!("recogniser reload failed, keeping the previous one: {e:#}");
                        menubar::set_status_text(reason.failed());
                    }
                }
                app.set_state(app.resting_state());
                // The vocabulary may have changed again while we were
                // building. Re-check rather than assuming we're current.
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
        let result =
            tokio::task::spawn_blocking(move || load_asr_blocking(&settings, &tuning, inputs))
                .await;

        match result {
            Ok(Ok((asr, inputs, buckets))) => {
                // Same reason as the reload path: never drop the old
                // recognizer while the lock the press path takes is held.
                let previous = self.asr.lock().replace(asr);
                drop(previous);
                *self.loaded_encoder_buckets.lock() = buckets;
                *self.loaded_inputs.lock() = Some(inputs);
                self.set_state(DictationState::Idle);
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
fn load_asr_blocking(
    settings: &SettingsStore,
    tuning: &RuntimeTuning,
    inputs: BuildInputs,
) -> anyhow::Result<(Arc<Asr>, BuildInputs, Option<Vec<u32>>)> {
    // `inputs` is sampled by the caller BEFORE the vocabulary is read, so
    // the recorded fingerprint can never be newer than the bytes this build
    // actually consumed.

    // A vocabulary that can't be read costs the user their custom terms, not
    // their backend: the worker biases toward whatever we hand it, and an empty
    // list is the unbiased path the quality gate measures. It is still said out
    // loud — the app's log goes nowhere the user will look, and silently
    // dictating unbiased is exactly the failure this whole module exists to
    // avoid.
    let terms = match crate::vocabulary::terms(&settings.vocabulary_path()) {
        Ok(terms) => terms,
        Err(error) => {
            log::error!("vocabulary unreadable, decoding without biasing: {error:#}");
            menubar::set_status_text("Vocabulary unreadable — biasing off");
            Vec::new()
        }
    };

    let (asr, buckets) = load_optimized_asr(
        settings,
        tuning,
        &terms,
        inputs.score,
        &inputs.encoder_buckets,
    )
    .map_err(|error| anyhow::anyhow!("Core ML setup failed: {error:#}"))?;
    Ok((Arc::new(asr), inputs, Some(buckets)))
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

/// The OpenCode rewrite of `raw`, or `raw` unchanged when no service
/// answers in time or the answer is unusable. Never fails: the dictation is
/// pasted either way. See `crate::rewrite`.
fn rewrite_transcript(raw: &str, settings: &Settings, store: &SettingsStore) -> String {
    let vocabulary = crate::vocabulary::terms(&store.vocabulary_path()).unwrap_or_default();
    let started = std::time::Instant::now();
    let model = rewrite::ModelChoice {
        key: &settings.rewrite_model,
        variant: &settings.rewrite_variant,
    };
    let outcome = rewrite::rewrite(raw, model, &vocabulary);
    let elapsed_ms = started.elapsed().as_millis();
    match &outcome {
        rewrite::Outcome::Rewritten(text) => {
            log::info!(
                "rewrite: OpenCode rewrote {} chars to {} chars in {elapsed_ms} ms",
                raw.len(),
                text.len()
            );
        }
        rewrite::Outcome::Raw(reason) => {
            log::warn!("rewrite: pasting the raw transcript after {elapsed_ms} ms: {reason}");
            menubar::set_status_text("Rewrite unavailable — pasted the local transcript");
        }
    }
    outcome.text(raw)
}

/// A delivery attempt that failed, carrying **the text that never
/// reached the focused app** alongside the error.
///
/// The `unsent` field is the whole point: `ax_paste::insert_text` can
/// fail (Accessibility revoked mid-session, `CGEventSource::new`
/// refused, the event tap disabled by timeout), and until this existed
/// the failure path just logged and dropped the transcript on the
/// floor. The user had spoken, seen nothing appear, and had no way to
/// recover the words. Now the caller puts `unsent` on the clipboard.
///
/// Which text lands here depends on how far delivery got — the raw
/// transcript when nothing was inserted, or just the trailing fragment
/// when streaming already committed the earlier words. Rescuing more
/// than was actually lost would make the clipboard paste duplicate
/// what's already on screen.
struct DeliveryFailure {
    err: anyhow::Error,
    unsent: String,
}

impl DeliveryFailure {
    fn unsent(err: anyhow::Error, text: &str) -> Self {
        Self {
            err,
            unsent: text.to_string(),
        }
    }
}

/// Put text that never made it to the focused app on the clipboard, and
/// say so in the menu bar. Best-effort: if the pasteboard write ALSO
/// fails there is nowhere left to put the transcript, and the status
/// text says that plainly rather than implying a recovery that didn't
/// happen.
fn rescue_to_clipboard(failure: &DeliveryFailure, ok_status: &str) {
    log::error!("deliver failed: {:#}", failure.err);
    if failure.unsent.is_empty() {
        // Nothing was lost (empty transcript); no rescue to perform.
        return;
    }
    match crate::clipboard::put(&failure.unsent) {
        Ok(()) => {
            menubar::set_status_text(ok_status);
        }
        Err(e) => {
            log::error!("clipboard rescue also failed: {e:#}");
            menubar::set_status_text("Paste failed and clipboard write failed — transcript lost");
        }
    }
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
        app.fsm.set_state(DictationState::Listening);
        assert!(!app.fsm.claim_model_reload_or_defer());
        app.announce_state(DictationState::Listening);

        // A cancelled or silent session goes Listening -> Idle without
        // transcribing; announcing Idle is where the request is taken.
        app.fsm.set_state(DictationState::Idle);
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
        app.fsm.set_state(DictationState::Listening);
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
        app.fsm.set_state(DictationState::Listening);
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
}
