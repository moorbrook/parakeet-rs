//! Atomic state machine that coordinates the dictation pipeline's three
//! co-varying pieces: the user-facing `DictationState`, the active
//! `Session` slot, and the cold-start `pending_terminate` queue.
//!
//! ## Why one type
//!
//! Before this module landed these were three separate `Mutex`es on
//! `App`. The lock order (`session → current_state → pending_terminate`)
//! was a *comment-only* invariant, and at least three TOCTOU bugs got
//! reintroduced over time:
//!
//! - "state=Listening ∧ session=None ∧ no starter in flight": queue
//!   writes leaked into the next session.
//! - "state=Idle ∧ session=Some": hotkey claims a slot the old watcher
//!   is about to clear; the watcher then cancels the new session.
//! - Tap-cancel during the cold-start gap dropped the edge because the
//!   queue write raced with the starter populating the slot.
//!
//! [`DictationFsm`] folds all three into one `parking_lot::Mutex` and
//! exposes typed transitions. Every transition is the single source of
//! truth for the lock order — adding a new state edge means changing
//! one method here, not re-deriving the protocol at every call site.
//!
//! ## Scope
//!
//! The FSM owns the state ↔ session ↔ pending-terminate triple. It
//! does NOT own:
//!
//! - The recogniser (`Asr`) — it has monotonic
//!   "ready or not" semantics and doesn't interact with session state.
//!   Callers pass `asr_ready: bool` (or a precomputed next state) on
//!   transitions where it matters.
//! - UI side-effects (`menubar::refresh`, `hud::show_state`). Callers
//!   are responsible for invoking those *outside* the FSM lock, since
//!   AppKit calls can re-enter Rust and must not be held under a
//!   `Mutex`.

use parking_lot::Mutex;

use crate::streamer::Session;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DictationState {
    /// Model still downloading / loading.
    ModelLoading,
    /// Ready, no active session.
    Idle,
    /// Currently capturing audio.
    Listening,
    /// Capture stopped, ASR running.
    Transcribing,
    /// ASR done; the OpenCode rewrite is running.
    Rewriting,
}

/// Pre-populated stop edge — fired during the gap between the FSM
/// claiming `Listening` and the starter worker populating the session
/// slot. Without this queue a fast hold-release or tap-cancel during
/// the cold-start window is silently dropped and recording runs to the
/// 30 s VAD cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminateKind {
    /// Tap-mode 2nd press during the cold-start gap.
    Cancel,
    /// Hold-mode release during the cold-start gap.
    Finalize,
}

/// Outcome of [`DictationFsm::on_press_tap`].
#[derive(Debug)]
pub enum TapPressOutcome {
    /// State transitioned Idle → Listening. Caller MUST spawn the
    /// session starter — no other caller will.
    ClaimedListening,
    /// We were already listening with a live session; the FSM sent
    /// Cancel through it.
    CancelledLive,
    /// We were already listening but in the cold-start gap (no session
    /// slot yet); Cancel queued for the starter to drain.
    QueuedCancel,
    /// Wrong state for a tap press; nothing happened.
    Ignored(DictationState),
}

impl TapPressOutcome {
    /// Whether this press should wake the Neural Engine.
    ///
    /// Every outcome that changed the FSM does: the user who just started a
    /// session is about to speak into it, and the one who cancelled is usually
    /// about to press again. `Ignored` does not. A press the FSM refused
    /// arrives while a decode is already running — a final decode in
    /// `Transcribing`, or a Hold tail window — and the Core ML worker
    /// serializes on one pipe, so a prime spawned there queues in front of the
    /// transcript the user is waiting for.
    pub fn primes_engine(&self) -> bool {
        match self {
            Self::ClaimedListening | Self::CancelledLive | Self::QueuedCancel => true,
            Self::Ignored(_) => false,
        }
    }
}

/// Outcome of [`DictationFsm::on_press_hold`].
#[derive(Debug)]
pub enum HoldPressOutcome {
    /// State transitioned Idle → Listening. Caller MUST spawn the
    /// session starter.
    ClaimedListening,
    /// Wrong state for a hold press; nothing happened.
    Ignored(DictationState),
}

impl HoldPressOutcome {
    /// Whether this press should wake the Neural Engine. See
    /// [`TapPressOutcome::primes_engine`] for why `Ignored` must not.
    pub fn primes_engine(&self) -> bool {
        match self {
            Self::ClaimedListening => true,
            Self::Ignored(_) => false,
        }
    }
}

/// Outcome of [`DictationFsm::on_release_hold`].
#[derive(Debug)]
pub enum HoldReleaseOutcome {
    /// Live session was finalised.
    Finalised,
    /// Release fired in the cold-start gap; Finalize queued for the
    /// starter to drain.
    QueuedFinalize,
    /// Release fired outside a listening window — no-op.
    Ignored,
}

/// Outcome of [`DictationFsm::install_session`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallOutcome {
    /// Session was installed into the FSM's `Listening` slot. Carries any
    /// cold-start terminate edge drained atomically at install time.
    Installed(Option<TerminateKind>),
    /// FSM had left `Listening` (or already held a live session) before the
    /// starter finished; the supplied session was cancelled and dropped.
    Rejected(DictationState),
}

pub struct DictationFsm {
    inner: Mutex<Inner>,
}

/// Which trigger mode owns the currently listening session. Pinned at
/// session start so changing Settings mid-Hold or mid-Tap never loses a
/// Hold release or injects a spurious Finalize into a Tap session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveSessionMode {
    Tap,
    Hold,
}

/// Atomic verdict returned by [`DictationFsm::finish_session_checked`] when a
/// session watcher delivers its outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionFinishVerdict {
    /// No late cancellation or secure-input interruption won; proceed with the
    /// session outcome.
    Accepted,
    /// A late Tap cancel raced with speech end; veto `Outcome::Speech`.
    Cancelled,
    /// Secure Keyboard Entry interrupted the session; veto `Outcome::Speech`
    /// and surface a protected-input notice.
    SecureInterrupted,
}

struct Inner {
    state: DictationState,
    session: Option<Session>,
    pending_terminate: Option<TerminateKind>,
    active_mode: Option<ActiveSessionMode>,
    cancel_latched: bool,
    secure_interrupted: bool,
    /// A recogniser reload was requested while the app was busy. Set by the
    /// failed claim under this lock and taken under it at the next `Idle`,
    /// so no return to `Idle` can run between "busy" and "recorded".
    reload_deferred: bool,
}

impl DictationFsm {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Inner {
                state: DictationState::ModelLoading,
                session: None,
                pending_terminate: None,
                active_mode: None,
                cancel_latched: false,
                secure_interrupted: false,
                reload_deferred: false,
            }),
        }
    }

    /// Snapshot the current user-facing state. Used by the menubar
    /// refresh path that has to render a state label.
    pub fn state(&self) -> DictationState {
        self.inner.lock().state
    }

    /// True iff a live session slot is populated. Doesn't mean the
    /// session is healthy — only that some watcher hasn't cleared it
    /// yet.
    pub fn has_live_session(&self) -> bool {
        self.inner.lock().session.is_some()
    }

    /// Force-set the state without touching session/pending_terminate.
    /// Used by:
    /// - Boot transition `ModelLoading → Idle` once the ASR is warm.
    /// - `Transcribing → Rewriting` while the OpenCode rewrite runs (no
    ///   session involved at that point).
    /// - `on_session_finished` to return to Idle/ModelLoading after
    ///   the transcribe worker completes.
    pub fn set_state(&self, new_state: DictationState) {
        self.inner.lock().state = new_state;
    }

    /// Atomically take the app out of `Idle` and into `ModelLoading` so
    /// the recogniser can be swapped (vocabulary change → rebuild with
    /// new contextual biasing).
    ///
    /// From any other state it returns `false` and records the request,
    /// in the same critical section that saw the app busy, for
    /// [`Self::take_deferred_reload`] at the next `Idle`. Recording it
    /// after the lock was released let a session return to `Idle` and
    /// drain in between, stranding the reload. A successful claim
    /// subsumes any earlier deferred request.
    ///
    /// The claim has to be atomic against `on_press_tap` /
    /// `on_press_hold`, which both gate on `state == Idle`: a
    /// check-then-set would let a hotkey press start a session against
    /// the recogniser we're about to drop.
    pub fn claim_model_reload_or_defer(&self) -> bool {
        let mut inner = self.inner.lock();
        if inner.state != DictationState::Idle {
            inner.reload_deferred = true;
            return false;
        }
        inner.state = DictationState::ModelLoading;
        inner.reload_deferred = false;
        true
    }

    /// Take a deferred reload request, only while `Idle`. Returns `true`
    /// at most once per request; from any other state it leaves the
    /// request for a later `Idle`.
    pub fn take_deferred_reload(&self) -> bool {
        let mut inner = self.inner.lock();
        if inner.state == DictationState::Idle && inner.reload_deferred {
            inner.reload_deferred = false;
            return true;
        }
        false
    }

    /// Tap-mode press handler. Atomically observes both `session` and
    /// `state` so the cancel-vs-claim decision can't race with the
    /// watcher clearing the slot.
    ///
    /// Returns the action the caller now needs to take (spawn the
    /// starter, or nothing).
    pub fn on_press_tap(&self) -> TapPressOutcome {
        let mut inner = self.inner.lock();
        if inner.state == DictationState::Listening {
            inner.cancel_latched = true;
            if inner.session.is_some() {
                // SAFETY: just checked is_some. Send Cancel through
                // the live session under the FSM lock so a concurrent
                // hotkey edge sees a consistent view.
                if let Some(s) = inner.session.as_ref() {
                    s.cancel();
                }
                return TapPressOutcome::CancelledLive;
            }
            inner.pending_terminate = Some(TerminateKind::Cancel);
            return TapPressOutcome::QueuedCancel;
        }
        if inner.state != DictationState::Idle {
            return TapPressOutcome::Ignored(inner.state);
        }
        inner.state = DictationState::Listening;
        inner.active_mode = Some(ActiveSessionMode::Tap);
        inner.cancel_latched = false;
        inner.secure_interrupted = false;
        TapPressOutcome::ClaimedListening
    }

    /// Hold-mode press handler. Only ever claims a fresh session —
    /// release is the commit edge, not a second press.
    pub fn on_press_hold(&self) -> HoldPressOutcome {
        let mut inner = self.inner.lock();
        if inner.state != DictationState::Idle {
            return HoldPressOutcome::Ignored(inner.state);
        }
        inner.state = DictationState::Listening;
        inner.active_mode = Some(ActiveSessionMode::Hold);
        inner.cancel_latched = false;
        inner.secure_interrupted = false;
        HoldPressOutcome::ClaimedListening
    }

    /// Release handler for hotkey key-up: only finalizes when the active
    /// session was started in Hold mode, immune to mid-session Settings edits.
    pub fn on_release_active_hold(&self) -> HoldReleaseOutcome {
        let mut inner = self.inner.lock();
        if inner.active_mode != Some(ActiveSessionMode::Hold) {
            return HoldReleaseOutcome::Ignored;
        }
        if let Some(s) = inner.session.as_ref() {
            s.finalize();
            return HoldReleaseOutcome::Finalised;
        }
        if inner.state == DictationState::Listening {
            inner.pending_terminate = Some(TerminateKind::Finalize);
            return HoldReleaseOutcome::QueuedFinalize;
        }
        HoldReleaseOutcome::Ignored
    }

    /// Cancel an active or starting session because macOS Secure Keyboard
    /// Entry became active. Latches interruption so any racing Speech outcome
    /// is vetoed atomically.
    pub fn cancel_for_secure_input(&self) -> bool {
        let mut inner = self.inner.lock();
        if inner.state != DictationState::Listening {
            return false;
        }
        inner.cancel_latched = true;
        inner.secure_interrupted = true;
        if let Some(s) = inner.session.as_ref() {
            s.cancel();
        } else {
            inner.pending_terminate = Some(TerminateKind::Cancel);
        }
        true
    }

    /// Hold-mode release handler (also used by menu Stop Dictation to finalize
    /// any mode). Finalises a live session or queues the edge for the starter
    /// if we're in the cold-start gap.
    pub fn on_release_hold(&self) -> HoldReleaseOutcome {
        let mut inner = self.inner.lock();
        if let Some(s) = inner.session.as_ref() {
            s.finalize();
            return HoldReleaseOutcome::Finalised;
        }
        if inner.state == DictationState::Listening {
            inner.pending_terminate = Some(TerminateKind::Finalize);
            return HoldReleaseOutcome::QueuedFinalize;
        }
        HoldReleaseOutcome::Ignored
    }

    /// The starter worker finished creating the session. Atomically
    /// installs it in the slot AND drains any terminate edge that
    /// arrived during the cold-start gap, sending the drained edge
    /// straight through the freshly-installed session under the same
    /// lock. No window opens between install and drain.
    ///
    /// Rejects (and cancels) the session if the FSM left `Listening` or
    /// already holds a live session before the starter finished.
    pub fn install_session(&self, session: Session) -> InstallOutcome {
        let mut inner = self.inner.lock();
        if inner.state != DictationState::Listening || inner.session.is_some() {
            let state = inner.state;
            drop(inner);
            session.cancel();
            return InstallOutcome::Rejected(state);
        }
        inner.session = Some(session);
        let drained = inner.pending_terminate.take();
        if let (Some(kind), Some(s)) = (drained, inner.session.as_ref()) {
            match kind {
                TerminateKind::Cancel => s.cancel(),
                TerminateKind::Finalize => s.finalize(),
            }
        }
        InstallOutcome::Installed(drained)
    }

    /// The starter worker failed before it could install the session
    /// (e.g. cpal couldn't open the mic, Silero VAD failed to load).
    /// Reset state to the post-boot baseline and clear any queued
    /// terminate so the next session doesn't inherit it.
    pub fn abort_starter(&self, next_state: DictationState) {
        let mut inner = self.inner.lock();
        inner.pending_terminate = None;
        inner.active_mode = None;
        inner.cancel_latched = false;
        inner.secure_interrupted = false;
        inner.state = next_state;
    }

    /// The watcher received the session outcome. Atomically transitions
    /// state out of Listening AND clears the session slot under one
    /// lock so a concurrent hotkey claim can't observe "state=Idle ∧
    /// session=Some".
    pub fn finish_session(&self, next_state: DictationState) {
        let mut inner = self.inner.lock();
        inner.state = next_state;
        inner.session = None;
        inner.active_mode = None;
        inner.cancel_latched = false;
        inner.secure_interrupted = false;
    }

    /// Atomically finalize a session while checking whether a late Tap cancel
    /// or Secure Input interruption won the race against `Outcome::Speech`.
    pub fn finish_session_checked(
        &self,
        speech_target_state: DictationState,
        resting_state: DictationState,
    ) -> SessionFinishVerdict {
        let mut inner = self.inner.lock();
        let secure_interrupted = inner.secure_interrupted;
        let cancel_latched = inner.cancel_latched;
        inner.session = None;
        inner.pending_terminate = None;
        inner.active_mode = None;
        inner.cancel_latched = false;
        inner.secure_interrupted = false;
        if secure_interrupted {
            inner.state = resting_state;
            SessionFinishVerdict::SecureInterrupted
        } else if cancel_latched {
            inner.state = resting_state;
            SessionFinishVerdict::Cancelled
        } else {
            inner.state = speech_target_state;
            SessionFinishVerdict::Accepted
        }
    }

    /// Worker-thread panic recovery. Clears all pieces of state
    /// under one lock so the next hotkey press sees a clean baseline.
    pub fn recover(&self, next_state: DictationState) {
        let mut inner = self.inner.lock();
        inner.state = next_state;
        inner.session = None;
        inner.pending_terminate = None;
        inner.active_mode = None;
        inner.cancel_latched = false;
        inner.secure_interrupted = false;
    }
}

impl Default for DictationFsm {
    fn default() -> Self {
        Self::new()
    }
}

// DictationFsm transitions, concurrency invariants, and TLA+ trace conformance are
// verified by `state_machine_pbt` (`dictation_state_machine_pbt`,
// `dictation_randomized_traces_conform_to_tla_spec`).
