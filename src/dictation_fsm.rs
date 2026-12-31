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

/// Slot ownership while in `DictationPhase::Listening`.
///
/// Encoding the cold-start `pending_terminate` queue strictly inside `Starting`
/// and the live [`Session`] strictly inside `Live` makes it unrepresentable to
/// hold a session outside `Listening` or retain a stale terminate edge after
/// install.
enum ListeningSlot {
    Starting {
        pending_terminate: Option<TerminateKind>,
    },
    Live(Session),
}

/// Latched veto that can race with `Outcome::Speech` while `Listening`.
/// `SecureInterrupted` strictly dominates `Cancelled`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListeningVeto {
    None,
    Cancelled,
    SecureInterrupted,
}

enum DictationPhase {
    ModelLoading,
    Idle,
    Listening {
        mode: ActiveSessionMode,
        slot: ListeningSlot,
        veto: ListeningVeto,
    },
    Transcribing,
    Rewriting,
}

impl DictationPhase {
    fn as_state(&self) -> DictationState {
        match self {
            Self::ModelLoading => DictationState::ModelLoading,
            Self::Idle => DictationState::Idle,
            Self::Listening { .. } => DictationState::Listening,
            Self::Transcribing => DictationState::Transcribing,
            Self::Rewriting => DictationState::Rewriting,
        }
    }

    fn from_non_listening(state: DictationState) -> Self {
        match state {
            DictationState::ModelLoading => Self::ModelLoading,
            DictationState::Idle => Self::Idle,
            DictationState::Transcribing => Self::Transcribing,
            DictationState::Rewriting => Self::Rewriting,
            DictationState::Listening => {
                unreachable!("Listening must be entered via on_press_tap or on_press_hold")
            }
        }
    }
}

struct Inner {
    phase: DictationPhase,
    /// A recogniser reload was requested while the app was busy. Set by the
    /// failed claim under this lock and taken under it at the next `Idle`,
    /// so no return to `Idle` can run between "busy" and "recorded".
    reload_deferred: bool,
}

impl DictationFsm {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Inner {
                phase: DictationPhase::ModelLoading,
                reload_deferred: false,
            }),
        }
    }

    /// Snapshot the current user-facing state. Used by the menubar
    /// refresh path that has to render a state label.
    pub fn state(&self) -> DictationState {
        self.inner.lock().phase.as_state()
    }

    /// True iff a live session slot is populated. Doesn't mean the
    /// session is healthy — only that some watcher hasn't cleared it
    /// yet.
    pub fn has_live_session(&self) -> bool {
        matches!(
            self.inner.lock().phase,
            DictationPhase::Listening {
                slot: ListeningSlot::Live(_),
                ..
            }
        )
    }

    /// Active trigger mode pinned to the current `Listening` session, if any.
    pub fn active_mode(&self) -> Option<ActiveSessionMode> {
        match self.inner.lock().phase {
            DictationPhase::Listening { mode, .. } => Some(mode),
            _ => None,
        }
    }

    /// Cold-start terminate edge queued before `install_session`, if any.
    pub fn pending_terminate(&self) -> Option<TerminateKind> {
        match self.inner.lock().phase {
            DictationPhase::Listening {
                slot: ListeningSlot::Starting { pending_terminate },
                ..
            } => pending_terminate,
            _ => None,
        }
    }

    /// Current veto latch while `Listening`, or `ListeningVeto::None` outside.
    pub fn listening_veto(&self) -> ListeningVeto {
        match self.inner.lock().phase {
            DictationPhase::Listening { veto, .. } => veto,
            _ => ListeningVeto::None,
        }
    }

    /// Whether a deferred recognizer reload is currently recorded.
    pub fn reload_deferred(&self) -> bool {
        self.inner.lock().reload_deferred
    }

    /// Transition between non-listening phases (`ModelLoading`, `Idle`,
    /// `Transcribing`, `Rewriting`). Refuses to enter `Listening` directly
    /// (which requires an explicit `on_press_tap` / `on_press_hold` mode).
    pub fn set_state(&self, new_state: DictationState) {
        debug_assert!(
            !matches!(new_state, DictationState::Listening),
            "DictationFsm::set_state cannot enter Listening directly"
        );
        if matches!(new_state, DictationState::Listening) {
            return;
        }
        let mut inner = self.inner.lock();
        if matches!(inner.phase, DictationPhase::Listening { .. }) {
            // Never silently leak a live session if called unexpectedly.
            return;
        }
        inner.phase = DictationPhase::from_non_listening(new_state);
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
        if !matches!(inner.phase, DictationPhase::Idle) {
            inner.reload_deferred = true;
            return false;
        }
        inner.phase = DictationPhase::ModelLoading;
        inner.reload_deferred = false;
        true
    }

    /// Take a deferred reload request, only while `Idle`. Returns `true`
    /// at most once per request; from any other state it leaves the
    /// request for a later `Idle`.
    pub fn take_deferred_reload(&self) -> bool {
        let mut inner = self.inner.lock();
        if matches!(inner.phase, DictationPhase::Idle) && inner.reload_deferred {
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
        match &mut inner.phase {
            DictationPhase::Listening { slot, veto, .. } => {
                if *veto == ListeningVeto::None {
                    *veto = ListeningVeto::Cancelled;
                }
                match slot {
                    ListeningSlot::Live(s) => {
                        s.cancel();
                        TapPressOutcome::CancelledLive
                    }
                    ListeningSlot::Starting { pending_terminate } => {
                        *pending_terminate = Some(TerminateKind::Cancel);
                        TapPressOutcome::QueuedCancel
                    }
                }
            }
            DictationPhase::Idle => {
                inner.phase = DictationPhase::Listening {
                    mode: ActiveSessionMode::Tap,
                    slot: ListeningSlot::Starting {
                        pending_terminate: None,
                    },
                    veto: ListeningVeto::None,
                };
                TapPressOutcome::ClaimedListening
            }
            other => TapPressOutcome::Ignored(other.as_state()),
        }
    }

    /// Hold-mode press handler. Only ever claims a fresh session —
    /// release is the commit edge, not a second press.
    pub fn on_press_hold(&self) -> HoldPressOutcome {
        let mut inner = self.inner.lock();
        match inner.phase {
            DictationPhase::Idle => {
                inner.phase = DictationPhase::Listening {
                    mode: ActiveSessionMode::Hold,
                    slot: ListeningSlot::Starting {
                        pending_terminate: None,
                    },
                    veto: ListeningVeto::None,
                };
                HoldPressOutcome::ClaimedListening
            }
            ref other => HoldPressOutcome::Ignored(other.as_state()),
        }
    }

    /// Release handler for hotkey key-up: only finalizes when the active
    /// session was started in Hold mode, immune to mid-session Settings edits.
    pub fn on_release_active_hold(&self) -> HoldReleaseOutcome {
        let mut inner = self.inner.lock();
        let DictationPhase::Listening { mode, slot, veto } = &mut inner.phase else {
            return HoldReleaseOutcome::Ignored;
        };
        if *mode != ActiveSessionMode::Hold {
            return HoldReleaseOutcome::Ignored;
        }
        Self::finalize_listening_slot(slot, *veto)
    }

    /// Cancel an active or starting session because macOS Secure Keyboard
    /// Entry became active. Latches interruption so any racing Speech outcome
    /// is vetoed atomically.
    pub fn cancel_for_secure_input(&self) -> bool {
        let mut inner = self.inner.lock();
        let DictationPhase::Listening { slot, veto, .. } = &mut inner.phase else {
            return false;
        };
        *veto = ListeningVeto::SecureInterrupted;
        match slot {
            ListeningSlot::Live(s) => s.cancel(),
            ListeningSlot::Starting { pending_terminate } => {
                *pending_terminate = Some(TerminateKind::Cancel);
            }
        }
        true
    }

    /// Hold-mode release handler (also used by menu Stop Dictation to finalize
    /// any mode). Finalises a live session or queues the edge for the starter
    /// if we're in the cold-start gap.
    pub fn on_release_hold(&self) -> HoldReleaseOutcome {
        let mut inner = self.inner.lock();
        let DictationPhase::Listening { slot, veto, .. } = &mut inner.phase else {
            return HoldReleaseOutcome::Ignored;
        };
        Self::finalize_listening_slot(slot, *veto)
    }

    fn finalize_listening_slot(slot: &mut ListeningSlot, veto: ListeningVeto) -> HoldReleaseOutcome {
        // Cancel / SecureInterrupted strictly dominates Finalize.
        if veto != ListeningVeto::None {
            return HoldReleaseOutcome::Ignored;
        }
        match slot {
            ListeningSlot::Live(s) => {
                s.finalize();
                HoldReleaseOutcome::Finalised
            }
            ListeningSlot::Starting { pending_terminate } => {
                if *pending_terminate != Some(TerminateKind::Cancel) {
                    *pending_terminate = Some(TerminateKind::Finalize);
                }
                HoldReleaseOutcome::QueuedFinalize
            }
        }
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
        let DictationPhase::Listening { slot, .. } = &mut inner.phase else {
            let state = inner.phase.as_state();
            drop(inner);
            session.cancel();
            return InstallOutcome::Rejected(state);
        };
        let drained = match slot {
            ListeningSlot::Starting { pending_terminate } => *pending_terminate,
            ListeningSlot::Live(_) => {
                drop(inner);
                session.cancel();
                return InstallOutcome::Rejected(DictationState::Listening);
            }
        };
        if let Some(kind) = drained {
            match kind {
                TerminateKind::Cancel => session.cancel(),
                TerminateKind::Finalize => session.finalize(),
            }
        }
        *slot = ListeningSlot::Live(session);
        InstallOutcome::Installed(drained)
    }

    /// The starter worker failed before it could install the session
    /// (e.g. cpal couldn't open the mic, Silero VAD failed to load).
    /// Reset state to the post-boot baseline and clear any queued
    /// terminate so the next session doesn't inherit it.
    pub fn abort_starter(&self, next_state: DictationState) {
        let mut inner = self.inner.lock();
        inner.phase = DictationPhase::from_non_listening(next_state);
    }

    /// Atomically finalize a session while checking whether a late Tap cancel
    /// or Secure Input interruption won the race against `Outcome::Speech`.
    pub fn finish_session_checked(
        &self,
        speech_target_state: DictationState,
        resting_state: DictationState,
    ) -> SessionFinishVerdict {
        let mut inner = self.inner.lock();
        let veto = match inner.phase {
            DictationPhase::Listening { veto, .. } => veto,
            _ => ListeningVeto::None,
        };
        match veto {
            ListeningVeto::SecureInterrupted => {
                inner.phase = DictationPhase::from_non_listening(resting_state);
                SessionFinishVerdict::SecureInterrupted
            }
            ListeningVeto::Cancelled => {
                inner.phase = DictationPhase::from_non_listening(resting_state);
                SessionFinishVerdict::Cancelled
            }
            ListeningVeto::None => {
                inner.phase = DictationPhase::from_non_listening(speech_target_state);
                SessionFinishVerdict::Accepted
            }
        }
    }

    /// Worker-thread panic recovery. Clears all pieces of state
    /// under one lock so the next hotkey press sees a clean baseline.
    pub fn recover(&self, next_state: DictationState) {
        let mut inner = self.inner.lock();
        inner.phase = DictationPhase::from_non_listening(next_state);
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
